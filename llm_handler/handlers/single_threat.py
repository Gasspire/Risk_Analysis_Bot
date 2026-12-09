import uuid
from typing import Any, Dict, Optional, Tuple

import prompt
from core.llm_chains import LLMChainFactory
from core.risk_analyzer import RiskAnalyzer
from llm_handler.formatting import get_risk_indicator
from llm_handler.handlers.common import clean_optional_str, invoke_structured_prompt
from llm_handler.handlers.schemas import StateExtractionSchema
from models import BotStateEnum, EvaluationStatus, SessionStateData, ThreatRecord

_NO_MEASURES_PHRASES = {
    "none",
    "no",
    "no measures",
    "no security measures",
    "no controls",
    "nothing",
    "n/a",
    "nessuna",
    "nessuno",
    "nessuna misura",
    "nessuna misura di sicurezza",
    "niente",
    "non ce ne sono",
    "non ci sono",
    "non ci sono misure",
    "non ne abbiamo",
    "senza misure",
    "zero",
}

_CONFIRM_PHRASES = {
    "confirm",
    "conferma",
    "confermo",
    "yes",
    "si",
    "sì",
    "ok",
    "proceed",
    "procedi",
    "avvia",
    "start",
    "go",
    "vai",
}


def _normalize_phrase(user_input: str) -> str:
    return user_input.strip().lstrip("/").rstrip(".,;:!?").strip().lower()


def _is_explicit_no_measures(
    user_input: str,
) -> bool:  # Funziona anche se non è in _no_measures_phrases
    return _normalize_phrase(user_input) in _NO_MEASURES_PHRASES


def _is_confirm_command(
    user_input: str,
) -> bool:  # Funziona solo con le parole precise in confirm_phrases
    return _normalize_phrase(user_input) in _CONFIRM_PHRASES


def _format_missing_parameters_message(
    threat: Optional[str],
    assets: Optional[str],
    measures: Optional[str],
) -> str:
    missing_fields = []
    if not threat:
        missing_fields.append("threat (`threat`)")
    if not assets:
        missing_fields.append("affected assets (`affected_assets`)")
    if not measures:
        missing_fields.append("security measures (`security_measures`)")

    missing_str = ", ".join(missing_fields)
    return (
        "To proceed with the threat analysis, additional details are required.\n\n"
        "**Current Parameters:**\n"
        f"- **Threat:** {threat or '*(missing)*'}\n"
        f"- **Affected Assets:** {assets or '*(missing)*'}\n"
        f"- **Security Measures:** {measures or '*(missing)*'}\n\n"
        f"Please specify the following missing parameter(s): **{missing_str}**.\n"
        "*(Reply `None` / `nessuna` if no security measures are in place, or type `cancel` / `annulla` to abort.)*"
    )


def _format_confirmation_recap(
    threat: str,
    assets: str,
    measures: str,
    updated: bool = False,
) -> str:
    header = (
        "### Updated Threat Parameters — Please Confirm"
        if updated
        else "### Threat Analysis Recap — Please Confirm"
    )
    return (
        f"{header}\n\n"
        f"- **Threat:** {threat}\n"
        f"- **Affected Assets:** {assets}\n"
        f"- **Security Measures:** {measures}\n\n"
        "Reply `confirm` / `conferma` to start the risk analysis, specify any changes to the parameters above, "
        "or type `cancel` / `annulla` to abort."
    )


def _execute_single_threat_analysis(
    threat: str,
    assets: str,
    measures: str,
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
) -> Tuple[str, SessionStateData]:
    state.pending_threat = None
    state.bot_state = BotStateEnum.IDLE

    record = ThreatRecord(
        id=str(uuid.uuid4()),
        threat=threat,
        affected_assets=assets,
        security_measures=measures,
    )

    evaluated_record = risk_analyzer.evaluate_single_threat(
        record=record,
        general_context=state.general_context,
        rules_l=state.custom_rules_likelihood,
        rules_i=state.custom_rules_impact,
        num_iterations=state.num_iterations,
    )
    state.assessment_results.append(evaluated_record)

    if getattr(evaluated_record, "status", None) == EvaluationStatus.ERROR:
        err_detail = (
            getattr(evaluated_record, "error_message", None)
            or "Unknown evaluation error."
        )
        report = (
            f"### Threat Analysis Failed\n\n"
            f"- **Threat:** {evaluated_record.threat}\n"
            f"- **Affected Assets:** {evaluated_record.affected_assets}\n"
            f"- **Security Measures:** {evaluated_record.security_measures}\n"
            f"- **Status:** ⚠️ **ERROR**\n"
            f"- **Error Details:** {err_detail}\n\n"
            f"The threat evaluation encountered an error and could not be completed."
        )
        return report, state

    icon, label = get_risk_indicator(evaluated_record.risk_factor)
    report = (
        f"### Threat Analysis Completed\n\n"
        f"- **Threat:** {evaluated_record.threat}\n"
        f"- **Affected Assets:** {evaluated_record.affected_assets}\n"
        f"- **Security Measures:** {evaluated_record.security_measures}\n\n"
        f"---\n\n"
        f"**Evaluation Results:**\n"
        f"- 🛡️ **Preventive Measures:** {evaluated_record.preventive_measures}\n"
        f"- 🩹 **Mitigative Measures:** {evaluated_record.mitigative_measures}\n"
        f"- 📈 **Likelihood Score:** {evaluated_record.likelihood}/5\n"
        f"  - *Reasoning:* {evaluated_record.likelihood_reasoning}\n"
        f"- 💥 **Impact Score:** {evaluated_record.impact}/5\n"
        f"  - *Reasoning:* {evaluated_record.impact_reasoning}\n\n"
        f"**Final Risk Factor:** {icon} {evaluated_record.risk_factor}/25 ({label})\n\n"
        f"The threat has been successfully analyzed and added to the assessment report."
    )
    return report, state


def _extract_parameters(
    user_input: str,
    current_threat: Optional[str],
    current_assets: Optional[str],
    current_measures: Optional[str],
    chain_factory: LLMChainFactory,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    extracted = invoke_structured_prompt(
        chain_factory=chain_factory,
        system_prompt=prompt.STATE_EXTRACTOR_PROMPT,
        payload={
            "current_threat": current_threat or "null",
            "current_assets": current_assets or "null",
            "current_measures": current_measures or "null",
            "input": user_input,
        },
        schema_cls=StateExtractionSchema,
    )
    threat = (extracted.threat if extracted else None) or current_threat
    assets = (extracted.affected_assets if extracted else None) or current_assets
    measures = (extracted.security_measures if extracted else None) or current_measures
    return threat, assets, measures


def handle_single_threat_analysis(
    user_input: str,
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
    chain_factory: LLMChainFactory,
    entities: Dict[str, Any],
) -> Tuple[str, SessionStateData]:
    """Gestisce raccolta parametri, recap/conferma e valutazione di una singola minaccia."""
    pending = state.pending_threat or {}

    current_threat = clean_optional_str(
        pending.get("threat") or entities.get("threat") or entities.get("threat_name")
    )
    current_assets = clean_optional_str(
        pending.get("affected_assets")
        or entities.get("affected_assets")
        or entities.get("assets")
    )
    current_measures = clean_optional_str(
        pending.get("security_measures")
        or entities.get("security_measures")
        or entities.get("measures"),
        allow_none_literal=True,
    )

    if (
        state.bot_state == BotStateEnum.AWAITING_THREAT_CONFIRMATION
        and current_threat
        and current_assets
        and current_measures
    ):
        if _is_confirm_command(user_input):
            return _execute_single_threat_analysis(
                threat=current_threat,
                assets=current_assets,
                measures=current_measures,
                state=state,
                risk_analyzer=risk_analyzer,
            )

        if _is_explicit_no_measures(user_input):
            threat, assets, measures = current_threat, current_assets, "None"
        else:
            threat, assets, measures = _extract_parameters(
                user_input=user_input,
                current_threat=current_threat,
                current_assets=current_assets,
                current_measures=current_measures,
                chain_factory=chain_factory,
            )

        threat = threat or current_threat
        assets = assets or current_assets
        measures = measures or current_measures
        state.pending_threat = {
            "threat": threat,
            "affected_assets": assets,
            "security_measures": measures,
        }
        state.bot_state = BotStateEnum.AWAITING_THREAT_CONFIRMATION
        return (
            _format_confirmation_recap(threat, assets, measures, updated=True),
            state,
        )

    if (
        current_threat
        and current_assets
        and not current_measures
        and _is_explicit_no_measures(user_input)
    ):
        threat, assets, measures = current_threat, current_assets, "None"
    elif (
        not state.pending_threat
        and current_threat
        and current_assets
        and current_measures
    ):
        threat, assets, measures = current_threat, current_assets, current_measures
    else:
        threat, assets, measures = _extract_parameters(
            user_input=user_input,
            current_threat=current_threat,
            current_assets=current_assets,
            current_measures=current_measures,
            chain_factory=chain_factory,
        )
        if not measures and _is_explicit_no_measures(user_input):
            measures = "None"

    state.pending_threat = {
        "threat": threat,
        "affected_assets": assets,
        "security_measures": measures,
    }

    if not threat or not assets or not measures:
        state.bot_state = BotStateEnum.AWAITING_THREAT_DETAILS
        return _format_missing_parameters_message(threat, assets, measures), state

    state.bot_state = BotStateEnum.AWAITING_THREAT_CONFIRMATION
    return _format_confirmation_recap(threat, assets, measures), state
