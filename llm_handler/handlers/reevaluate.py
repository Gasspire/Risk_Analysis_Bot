import re
from typing import Any, Dict, List, Optional, Tuple

import prompt
from core.llm_chains import LLMChainFactory
from core.risk_analyzer import RiskAnalyzer
from llm_handler.formatting import get_risk_indicator
from llm_handler.handlers.common import clean_optional_str, invoke_structured_prompt
from llm_handler.handlers.schemas import ReevaluateExtractionSchema
from models import EvaluationStatus, SessionStateData, ThreatRecord

_NUMERIC_FILTER_PATTERN = re.compile(
    r"\b(impact|impatto|likelihood|probabilit[aà]|verosimiglianza|risk_factor|risk\s+factor|fattore\s+di\s+rischio|rischio)"
    r"(?:\s+(?:score|punteggio|level|livello))?"
    r"\s*(>=|<=|==|=|>|<)\s*(\d+)",
    flags=re.IGNORECASE,
)

_FILTER_STOPWORDS = {
    "di",
    "da",
    "in",
    "su",
    "il",
    "la",
    "le",
    "lo",
    "un",
    "con",
    "per",
    "del",
    "dei",
    "delle",
    "dello",
    "degli",
    "nel",
    "sul",
    "all",
    "tutti",
    "tutte",
    "solo",
    "che",
    "una",
    "uno",
    "sono",
    "of",
    "to",
    "on",
    "at",
    "by",
    "or",
    "an",
    "is",
    "and",
    "the",
    "for",
    "with",
    "from",
    "that",
    "this",
    "only",
}

_METRIC_NOISE_WORDS = {
    "impact",
    "impatto",
    "likelihood",
    "probabilita",
    "probabilità",
    "verosimiglianza",
    "risk",
    "rischio",
    "factor",
    "fattore",
    "score",
    "punteggio",
    "minacce",
    "minaccia",
    "threats",
    "threat",
}

_KNOWN_FILTER_FIELDS = {
    "affected_assets",
    "threat",
    "security_measures",
    "impact",
    "likelihood",
    "risk_factor",
}


def filter_threats_by_condition(
    records: List[ThreatRecord], condition: str
) -> List[ThreatRecord]:
    """Filtra i ThreatRecord in base a una o più condizioni numeriche su impact, likelihood o risk_factor."""
    if not condition:
        return []

    matches = list(_NUMERIC_FILTER_PATTERN.finditer(condition))
    if not matches:
        return []

    predicates = []
    for match in matches:
        raw_field, operator, raw_threshold = match.groups()
        field_key = raw_field.lower().strip()
        threshold = int(raw_threshold)

        if field_key in ("impact", "impatto"):
            attr = "impact"
        elif field_key in (
            "likelihood",
            "probabilita",
            "probabilità",
            "verosimiglianza",
        ):
            attr = "likelihood"
        else:
            attr = "risk_factor"

        predicates.append((attr, operator, threshold))

    def _matches_all(record: ThreatRecord) -> bool:
        for attr, operator, threshold in predicates:
            val = getattr(record, attr)
            if operator == ">=" and not (val >= threshold):
                return False
            if operator == "<=" and not (val <= threshold):
                return False
            if operator in ("==", "=") and not (val == threshold):
                return False
            if operator == ">" and not (val > threshold):
                return False
            if operator == "<" and not (val < threshold):
                return False
        return True

    return [r for r in records if _matches_all(r)]


def _resolve_filter_keyword(
    entities: Dict[str, Any], extracted_filter_kw: Optional[str]
) -> str:
    raw_filter_target = clean_optional_str(entities.get("filter_target"))
    target_as_keyword = (
        raw_filter_target
        if raw_filter_target and raw_filter_target.lower() not in _KNOWN_FILTER_FIELDS
        else None
    )
    return (
        clean_optional_str(entities.get("filter_value"))
        or clean_optional_str(entities.get("affected_assets"))
        or clean_optional_str(entities.get("target_filter"))
        or target_as_keyword
        or extracted_filter_kw
        or ""
    )


def handle_reevaluate_filtered(
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
    entities: Dict[str, Any],
    user_input: str = "",
    chain_factory: Optional[LLMChainFactory] = None,
) -> Tuple[str, SessionStateData]:
    """Rivaluta solo il sottoinsieme di minacce che soddisfa i filtri specificati."""
    if not state.assessment_results:
        return (
            "No threats present in the assessment report to evaluate. Please load a threat file before proceeding.",
            state,
        )

    extracted_rules: Optional[ReevaluateExtractionSchema] = None
    if chain_factory and user_input:
        extracted_rules = invoke_structured_prompt(
            chain_factory=chain_factory,
            system_prompt=prompt.REEVALUATE_EXTRACTOR_PROMPT,
            payload={"input": user_input, "entities": entities},
            schema_cls=ReevaluateExtractionSchema,
        )

    extracted_filter_kw = extracted_rules.filter_keyword if extracted_rules else None
    add_rule_l = extracted_rules.additional_rule_l if extracted_rules else None
    add_rule_i = extracted_rules.additional_rule_i if extracted_rules else None
    gen_obs = extracted_rules.general_observation if extracted_rules else None

    filter_value = _resolve_filter_keyword(entities, extracted_filter_kw)
    filter_condition = clean_optional_str(entities.get("filter_condition")) or ""

    numeric_expr = ""
    if filter_condition:
        numeric_expr = filter_condition
    elif user_input and _NUMERIC_FILTER_PATTERN.search(user_input):
        numeric_expr = user_input

    keywords: List[str] = []
    if filter_value:
        for raw_k in filter_value.replace(",", " ").split():
            cleaned_k = raw_k.strip(" '\".,;:!?()[]{}").lower()
            if (
                len(cleaned_k) >= 2
                and cleaned_k not in _FILTER_STOPWORDS
                and not (numeric_expr and cleaned_k in _METRIC_NOISE_WORDS)
            ):
                keywords.append(cleaned_k)

    raw_filter_target = clean_optional_str(entities.get("filter_target"))
    target_field = (
        raw_filter_target.lower()
        if raw_filter_target
        and raw_filter_target.lower()
        in {"affected_assets", "threat", "security_measures"}
        else None
    )

    def _keyword_matches_record(kw: str, record: ThreatRecord) -> bool:
        if target_field is not None:
            haystack = str(getattr(record, target_field, "")).lower()
        else:
            haystack = f"{record.affected_assets} {record.threat} {record.security_measures}".lower()

        def _match_token(tok: str) -> bool:
            if len(tok) <= 4:
                return bool(re.search(rf"\b{re.escape(tok)}\b", haystack))
            return tok in haystack

        if _match_token(kw):
            return True
        if kw.endswith("s") and len(kw) >= 5 and _match_token(kw[:-1]):
            return True
        return False

    matched_records: List[ThreatRecord] = []

    if keywords:
        keyword_matches = [
            r
            for r in state.assessment_results
            if any(_keyword_matches_record(k, r) for k in keywords)
        ]
        matched_records = (
            filter_threats_by_condition(keyword_matches, numeric_expr)
            if numeric_expr
            else keyword_matches
        )
    elif numeric_expr:
        matched_records = filter_threats_by_condition(
            state.assessment_results, numeric_expr
        )
    elif user_input:
        user_lower = user_input.lower()
        for record in state.assessment_results:
            if (
                record.threat.lower() in user_lower
                or record.affected_assets.lower() in user_lower
            ):
                matched_records.append(record)

    if not matched_records:
        return (
            "No threats in the assessment report matched the specified filter criteria. "
            "Please refine your filter or run a full batch assessment.",
            state,
        )

    temp_general_context = (
        f"{state.general_context}\n{gen_obs}".strip()
        if gen_obs
        else state.general_context
    )
    temp_rules_l = (
        f"{state.custom_rules_likelihood}\n{add_rule_l}".strip()
        if add_rule_l
        else state.custom_rules_likelihood
    )
    temp_rules_i = (
        f"{state.custom_rules_impact}\n{add_rule_i}".strip()
        if add_rule_i
        else state.custom_rules_impact
    )

    updated_subset = risk_analyzer.evaluate_list_of_threats(
        threat_list=matched_records,
        general_context=temp_general_context,
        rules_l=temp_rules_l,
        rules_i=temp_rules_i,
        num_iterations=state.num_iterations,
    )

    subset_map = {r.id: r for r in updated_subset}
    state.assessment_results = [
        subset_map.get(r.id, r) for r in state.assessment_results
    ]

    summary_lines = [
        f"### Re-evaluation Completed ({len(updated_subset)} threats re-assessed)\n"
    ]
    for record in updated_subset:
        if getattr(record, "status", None) == EvaluationStatus.ERROR:
            err_detail = getattr(record, "error_message", None)
            detail_suffix = f" — {err_detail}" if err_detail else ""
            summary_lines.append(
                f"- ⚠️ **{record.threat}** | Status: **ERROR**{detail_suffix}"
            )
            continue

        icon, label = get_risk_indicator(record.risk_factor)
        summary_lines.append(
            f"- {icon} **{record.threat}** | Likelihood: {record.likelihood}/5 | Impact: {record.impact}/5 | **Risk Factor: {record.risk_factor}/25 ({label})**"
        )
    return "\n".join(summary_lines), state
