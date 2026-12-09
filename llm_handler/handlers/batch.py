from typing import Tuple

from llm_handler.formatting import format_assessment_summary_list
from llm_handler.handlers.base import IntentRequest
from models import SessionStateData
from protocols import RiskAnalyzerProtocol


def handle_batch_assessment(
    state: SessionStateData,
    risk_analyzer: RiskAnalyzerProtocol,
) -> Tuple[str, SessionStateData]:
    """Run batch risk evaluation across all threats currently loaded in state."""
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

    return (
        format_assessment_summary_list(
            records=state.assessment_results,
            header=f"Batch Assessment Completed ({len(state.assessment_results)} threats processed)",
            sort_by_risk=True,
        ),
        state,
    )


class BatchAssessmentHandler:
    """IntentHandler adapter for batch threat evaluation."""

    def __init__(self, risk_analyzer: RiskAnalyzerProtocol) -> None:
        self.risk_analyzer = risk_analyzer

    def handle(self, request: IntentRequest) -> Tuple[str, SessionStateData]:
        return handle_batch_assessment(
            state=request.state,
            risk_analyzer=self.risk_analyzer,
        )
