from typing import Tuple

from core.risk_analyzer import RiskAnalyzer
from llm_handler.formatting import get_risk_indicator
from models import SessionStateData


def handle_batch_assessment(
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
) -> Tuple[str, SessionStateData]:
    """Esegue la valutazione batch di tutte le minacce presenti nello stato."""
    if not state.assessment_results:
        return (
            "No threats present in the assessment report to evaluate. Please load a threat file before proceeding.",
            state,
        )

    state.assessment_results = risk_analyzer.evaluate_list_of_threats(
        threat_list=state.assessment_results,
        general_context=state.general_context,
        rules_l=state.custom_rules_likelihood,
        rules_i=state.custom_rules_impact,
        num_iterations=state.num_iterations,
    )

    summary_lines = [
        f"### Batch Assessment Completed ({len(state.assessment_results)} threats processed)\n"
    ]

    sorted_threats = sorted(
        state.assessment_results, key=lambda x: x.risk_factor, reverse=True
    )

    for record in sorted_threats:
        if getattr(record, "status", None) == "ERROR":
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
