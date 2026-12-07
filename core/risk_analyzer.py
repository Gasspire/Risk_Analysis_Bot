from concurrent.futures import ThreadPoolExecutor
import logging
import re
import statistics as stat
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from tenacity import Retrying, stop_after_attempt, wait_exponential, wait_none

import config
import models
from models import (
    ImpactOutput,
    LikelihoodOutput,
    SynthesisOutput,
    ThreatRecord,
    TypeOfMeasures,
)
import prompt
from core.llm_chains import LLMChainFactory
from core.rag_engine import RAGEngine

logger = logging.getLogger(__name__)


class RiskEvaluationError(RuntimeError):
    """Sollevata quando la valutazione LLM di Likelihood o Impact fallisce dopo i retry."""


class RiskAnalyzer:
    def __init__(
        self,
        chain_factory: LLMChainFactory,
        rag_engine: RAGEngine,
        max_retries: int = 2,
        retry_wait_seconds: float = 0.5,
        parallel_enabled: Optional[bool] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        self.chain_factory = chain_factory
        self.rag_engine = rag_engine
        self.max_retries: int = max(1, max_retries)
        self.retry_wait_seconds: float = max(0.0, retry_wait_seconds)
        self.parallel_enabled: bool = (
            getattr(config, "LLM_PARALLEL_ENABLED", False)
            if parallel_enabled is None
            else parallel_enabled
        )
        configured_workers = (
            getattr(config, "LLM_MAX_WORKERS", 2)
            if max_workers is None
            else max_workers
        )
        self.max_workers: int = max(1, configured_workers)

        self.classification_chain = self.chain_factory.get_classification_chain()
        self.likelihood_chain = self.chain_factory.get_likelihood_chain()
        self.impact_chain = self.chain_factory.get_impact_chain()
        self.synthesis_chain = self.chain_factory.get_synthesis_chain()

    def _invoke_with_retry(self, chain: Any, payload: Dict[str, Any]) -> Any:
        """Invoca una catena LLM con retry automatico su errori transitori."""
        wait_strategy = (
            wait_exponential(
                multiplier=self.retry_wait_seconds,
                min=self.retry_wait_seconds,
                max=max(self.retry_wait_seconds * 4, 0.1),
            )
            if self.retry_wait_seconds > 0
            else wait_none()
        )
        retrying = Retrying(
            stop=stop_after_attempt(max(1, self.max_retries)),
            wait=wait_strategy,
            reraise=True,
        )
        for attempt in retrying:
            with attempt:
                res = chain.invoke(payload)
                if res is None:
                    raise ValueError("LLM returned empty structured output (None).")
                return res

    @staticmethod
    def _select_conservative_mode(scores: List[int]) -> int:
        """Restituisce la moda conservativa (il valore più alto in caso di pareggio)."""
        if not scores:
            raise ValueError("Cannot compute conservative mode of an empty score list.")
        modes = stat.multimode(scores)
        return max(modes)

    def _consolidate_dimension(
        self,
        threat: str,
        dimension_name: str,
        scores: List[int],
        reasonings: List[str],
    ) -> Tuple[int, str]:
        """Consolida punteggi e motivazioni di una dimensione di rischio."""
        if not scores:
            raise ValueError(
                f"No scores available to consolidate for {dimension_name} of '{threat}'."
            )
        if len(scores) == 1:
            return scores[0], reasonings[0]
        final_score = self._select_conservative_mode(scores)
        valid_reasons = [r for r, s in zip(reasonings, scores) if s == final_score]
        if len(valid_reasons) == 1:
            return final_score, valid_reasons[0]
        final_reasoning = self.synthesize_reasoning(
            threat, dimension_name, final_score, valid_reasons
        )
        return final_score, final_reasoning

    @staticmethod
    def _measure_matches(measure_name: str, measures_lower: str) -> bool:
        """Verifica se una misura classificata corrisponde all'input (substring, acronimo o >=60% token)."""
        cleaned = measure_name.strip().lower()
        if not cleaned:
            return False
        if cleaned in measures_lower:
            return True
        words = re.findall(r"\w+", cleaned)
        if len(words) >= 2:
            acronym = "".join(w[0] for w in words)
            if len(acronym) >= 2 and re.search(
                rf"\b{re.escape(acronym)}\b", measures_lower
            ):
                return True
        tokens = re.findall(r"\w{3,}", cleaned)
        if not tokens:
            return False
        matched = sum(1 for tok in tokens if tok in measures_lower)
        return (matched / len(tokens)) >= 0.6

    def classify_security_measures(
        self, threat: str, assets: str, measures: str
    ) -> Tuple[str, str]:
        """Classifica le misure di sicurezza in preventive e mitigative."""
        if measures.strip().lower() in ("", "none", "n/d", "n/a", "nessuna"):
            return "None", "None"

        query_class = f"Security Measures: {measures} | Threat: {threat}"
        rag_context = self.rag_engine.retrieve_context(query_class)

        sanitize = getattr(prompt, "sanitize_xml_content", lambda txt, **kw: txt)
        try:
            res_class = cast(
                TypeOfMeasures,
                self._invoke_with_retry(
                    self.classification_chain,
                    {
                        "rag_context": sanitize(rag_context),
                        "threat": sanitize(threat),
                        "affected_assets": sanitize(assets),
                        "security_measures": sanitize(measures),
                    },
                ),
            )
            measures_lower = measures.lower()
            valid_measures = [
                m
                for m in res_class.measures
                if m.measure_name
                and self._measure_matches(m.measure_name, measures_lower)
            ]
            if not valid_measures:
                logger.warning(
                    "Nessuna misura valida estratta per '%s' nonostante input valorizzato; fallback conservativo.",
                    threat,
                )
                return measures, measures

            prev_list = [m.measure_name for m in valid_measures if m.is_preventive]
            mit_list = [m.measure_name for m in valid_measures if m.is_mitigative]

            preventive_str = ", ".join(prev_list) if prev_list else "None"
            mitigative_str = ", ".join(mit_list) if mit_list else "None"
            return preventive_str, mitigative_str
        except Exception as e:
            logger.warning(
                "Errore nella classificazione delle misure per '%s': %s", threat, e
            )
            return measures, measures

    def evaluate_likelihood(
        self,
        threat: str,
        assets: str,
        preventive_measures: str,
        rag_context: str,
        rules_l: str,
        general_context: str,
    ) -> LikelihoodOutput:
        sanitize = getattr(prompt, "sanitize_xml_content", lambda txt, **kw: txt)
        try:
            res = self._invoke_with_retry(
                self.likelihood_chain,
                {
                    "general_context": sanitize(general_context),
                    "rag_context": sanitize(rag_context),
                    "threat": sanitize(threat),
                    "affected_assets": sanitize(assets),
                    "security_measures": sanitize(preventive_measures),
                    "analyst_custom_rules": sanitize(rules_l),
                },
            )
            if not isinstance(res, LikelihoodOutput):
                raise TypeError(
                    f"Unexpected LikelihoodOutput type: {type(res).__name__}"
                )
            return res
        except Exception as e:
            logger.error("Errore calcolo Likelihood per '%s': %s", threat, e)
            raise RiskEvaluationError(
                f"Failed to evaluate likelihood for '{threat}': {e}"
            ) from e

    def evaluate_impact(
        self,
        threat: str,
        assets: str,
        mitigative_measures: str,
        rag_context: str,
        rules_i: str,
        general_context: str,
    ) -> ImpactOutput:
        sanitize = getattr(prompt, "sanitize_xml_content", lambda txt, **kw: txt)
        try:
            res = self._invoke_with_retry(
                self.impact_chain,
                {
                    "general_context": sanitize(general_context),
                    "rag_context": sanitize(rag_context),
                    "threat": sanitize(threat),
                    "affected_assets": sanitize(assets),
                    "security_measures": sanitize(mitigative_measures),
                    "analyst_custom_rules": sanitize(rules_i),
                },
            )
            if not isinstance(res, ImpactOutput):
                raise TypeError(f"Unexpected ImpactOutput type: {type(res).__name__}")
            return res
        except Exception as e:
            logger.error("Errore calcolo Impact per '%s': %s", threat, e)
            raise RiskEvaluationError(
                f"Failed to evaluate impact for '{threat}': {e}"
            ) from e

    def synthesize_reasoning(
        self, threat: str, type_score: str, final_score: int, reasonings: List[str]
    ) -> str:
        sanitize = getattr(prompt, "sanitize_xml_content", lambda txt, **kw: txt)
        formatted_reasonings = "\n".join(f"- {sanitize(r)}" for r in reasonings)
        try:
            res = cast(
                SynthesisOutput,
                self._invoke_with_retry(
                    self.synthesis_chain,
                    {
                        "threat": sanitize(threat),
                        "type": type_score,
                        "final_score": final_score,
                        "reasonings": formatted_reasonings,
                    },
                ),
            )
            return res.synthesized_reasoning
        except Exception as e:
            logger.warning("Errore sintesi reasoning per '%s': %s", threat, e)
            return reasonings[0] if reasonings else "Errore di calcolo nella sintesi."

    def evaluate_single_threat(
        self,
        record: ThreatRecord,
        general_context: str,
        rules_l: str,
        rules_i: str,
        num_iterations: int = 1,
        reclassify_measures: bool = True,
        eval_likelihood: bool = True,
        eval_impact: bool = True,
        raise_on_error: bool = False,
    ) -> ThreatRecord:
        """Valuta una singola minaccia aggiornando e restituendo un oggetto ThreatRecord."""
        orig_l, orig_i, orig_rf = record.likelihood, record.impact, record.risk_factor
        orig_l_reasoning = record.likelihood_reasoning
        orig_i_reasoning = record.impact_reasoning

        if reclassify_measures:
            prev_str, mit_str = self.classify_security_measures(
                record.threat, record.affected_assets, record.security_measures
            )
        else:
            prev_str = record.preventive_measures
            mit_str = record.mitigative_measures

        rag_context_l = (
            self.rag_engine.retrieve_context(
                f"Threat: {record.threat} | Assets: {record.affected_assets} | Preventive Measures: {prev_str}",
                k=6,
            )
            if eval_likelihood
            else ""
        )
        rag_context_i = (
            self.rag_engine.retrieve_context(
                f"Threat: {record.threat} | Assets: {record.affected_assets} | Mitigative Measures: {mit_str}",
                k=6,
            )
            if eval_impact
            else ""
        )

        l_scores: List[int] = []
        l_reasons: List[str] = []
        i_scores: List[int] = []
        i_reasons: List[str] = []
        failed_dimension: Optional[str] = None

        try:
            if (
                self.parallel_enabled
                and self.max_workers > 1
                and eval_likelihood
                and eval_impact
            ):
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    l_futures = [
                        executor.submit(
                            self.evaluate_likelihood,
                            record.threat,
                            record.affected_assets,
                            prev_str,
                            rag_context_l,
                            rules_l,
                            general_context,
                        )
                        for _ in range(num_iterations)
                    ]
                    i_futures = [
                        executor.submit(
                            self.evaluate_impact,
                            record.threat,
                            record.affected_assets,
                            mit_str,
                            rag_context_i,
                            rules_i,
                            general_context,
                        )
                        for _ in range(num_iterations)
                    ]
                    for l_fut in l_futures:
                        failed_dimension = "likelihood"
                        res_l = l_fut.result()
                        l_scores.append(res_l.likelihood_score)
                        l_reasons.append(res_l.likelihood_reasoning)
                    for i_fut in i_futures:
                        failed_dimension = "impact"
                        res_i = i_fut.result()
                        i_scores.append(res_i.impact_score)
                        i_reasons.append(res_i.impact_reasoning)
            else:
                for _ in range(num_iterations):
                    if eval_likelihood:
                        failed_dimension = "likelihood"
                        res_l = self.evaluate_likelihood(
                            record.threat,
                            record.affected_assets,
                            prev_str,
                            rag_context_l,
                            rules_l,
                            general_context,
                        )
                        l_scores.append(res_l.likelihood_score)
                        l_reasons.append(res_l.likelihood_reasoning)

                    if eval_impact:
                        failed_dimension = "impact"
                        res_i = self.evaluate_impact(
                            record.threat,
                            record.affected_assets,
                            mit_str,
                            rag_context_i,
                            rules_i,
                            general_context,
                        )
                        i_scores.append(res_i.impact_score)
                        i_reasons.append(res_i.impact_reasoning)
        except RiskEvaluationError as err:
            if raise_on_error:
                raise
            logger.error(
                "Valutazione LLM fallita per '%s' (%s); punteggi originali preservati: %s",
                record.threat,
                failed_dimension or "unknown",
                err,
            )
            record.likelihood = orig_l
            record.impact = orig_i
            record.risk_factor = orig_rf
            error_reasoning = f"[ERRORE VALUTAZIONE LLM] {err}"

            def _should_replace_reasoning(existing: Optional[str]) -> bool:
                return not existing or existing.strip() in ("", "Da valutare.")

            if failed_dimension == "likelihood":
                if _should_replace_reasoning(orig_l_reasoning):
                    record.likelihood_reasoning = error_reasoning
                else:
                    record.likelihood_reasoning = orig_l_reasoning
            elif failed_dimension == "impact":
                if _should_replace_reasoning(orig_i_reasoning):
                    record.impact_reasoning = error_reasoning
                else:
                    record.impact_reasoning = orig_i_reasoning
            else:
                if eval_likelihood and _should_replace_reasoning(orig_l_reasoning):
                    record.likelihood_reasoning = error_reasoning
                if eval_impact and _should_replace_reasoning(orig_i_reasoning):
                    record.impact_reasoning = error_reasoning

            if hasattr(record, "status"):
                eval_status_enum = getattr(models, "EvaluationStatus", None)
                record.status = (
                    getattr(eval_status_enum, "ERROR", "ERROR")
                    if eval_status_enum is not None
                    else "ERROR"
                )
            if hasattr(record, "error_message"):
                record.error_message = str(err)
            return record

        if eval_likelihood:
            final_l_score, final_l_reasoning = self._consolidate_dimension(
                record.threat, "Likelihood", l_scores, l_reasons
            )
            record.likelihood = final_l_score
            record.likelihood_reasoning = final_l_reasoning

        if eval_impact:
            final_i_score, final_i_reasoning = self._consolidate_dimension(
                record.threat, "Impact", i_scores, i_reasons
            )
            record.impact = final_i_score
            record.impact_reasoning = final_i_reasoning

        record.risk_factor = record.likelihood * record.impact
        record.preventive_measures = prev_str
        record.mitigative_measures = mit_str

        if hasattr(record, "status"):
            eval_status_enum = getattr(models, "EvaluationStatus", None)
            record.status = (
                getattr(eval_status_enum, "EVALUATED", "EVALUATED")
                if eval_status_enum is not None
                else "EVALUATED"
            )
        if hasattr(record, "error_message"):
            record.error_message = None

        return record

    def evaluate_list_of_threats(
        self,
        threat_list: List[ThreatRecord],
        general_context: str,
        rules_l: str,
        rules_i: str,
        num_iterations: int = 1,
        raise_on_error: bool = False,
        progress_callback: Optional[Callable[[int, int, ThreatRecord], None]] = None,
    ) -> List[ThreatRecord]:
        """Valuta una lista completa di oggetti ThreatRecord."""
        total = len(threat_list)
        results: List[ThreatRecord] = []
        for idx, record in enumerate(threat_list):
            evaluated_record = self.evaluate_single_threat(
                record=record,
                general_context=general_context,
                rules_l=rules_l,
                rules_i=rules_i,
                num_iterations=num_iterations,
                raise_on_error=raise_on_error,
            )
            results.append(evaluated_record)
            if progress_callback is not None:
                progress_callback(idx + 1, total, evaluated_record)
        return results
