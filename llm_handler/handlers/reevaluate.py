"""Conversational handler for filtered re-evaluation of a subset of threats."""

from typing import Any, Dict, Optional, Tuple

import prompt
from llm_handler.formatting import format_assessment_summary_list
from llm_handler.handlers.base import IntentRequest
from llm_handler.handlers.common import (
    invoke_structured_prompt,
    merge_temporary_evaluation_context,
)
from core.schemas import ReevaluateExtractionSchema
from llm_handler.handlers.threat_filter import (
    filter_threats_by_condition,
    match_threats_for_reevaluation,
)
from models import SessionStateData
from protocols import LLMChainFactoryProtocol, RiskAnalyzerProtocol

__all__ = [
    "ReevaluateFilteredHandler",
    "filter_threats_by_condition",
    "handle_reevaluate_filtered",
]


def handle_reevaluate_filtered(
    state: SessionStateData,
    risk_analyzer: RiskAnalyzerProtocol,
    entities: Dict[str, Any],
    user_input: str = "",
    chain_factory: Optional[LLMChainFactoryProtocol] = None,
) -> Tuple[str, SessionStateData]:
    """Re-evaluate only the subset of threats matching the specified filters."""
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

    matched_records = match_threats_for_reevaluation(
        records=state.assessment_results,
        entities=entities,
        extracted_filter_kw=extracted_filter_kw,
        user_input=user_input,
    )

    if not matched_records:
        return (
            "No threats in the assessment report matched the specified filter criteria. "
            "Please refine your filter or run a full batch assessment.",
            state,
        )

    temp_general_context, temp_rules_l, temp_rules_i = (
        merge_temporary_evaluation_context(
            state=state,
            observation=gen_obs,
            extra_rule_l=add_rule_l,
            extra_rule_i=add_rule_i,
        )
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

    return (
        format_assessment_summary_list(
            records=updated_subset,
            header=f"Re-evaluation Completed ({len(updated_subset)} threats re-assessed)",
            sort_by_risk=False,
        ),
        state,
    )


class ReevaluateFilteredHandler:
    """IntentHandler adapter for filtered threat re-evaluation."""

    def __init__(
        self,
        risk_analyzer: RiskAnalyzerProtocol,
        chain_factory: Optional[LLMChainFactoryProtocol] = None,
    ) -> None:
        self.risk_analyzer = risk_analyzer
        self.chain_factory = chain_factory

    def handle(self, request: IntentRequest) -> Tuple[str, SessionStateData]:
        return handle_reevaluate_filtered(
            state=request.state,
            risk_analyzer=self.risk_analyzer,
            entities=request.entities,
            user_input=request.user_input,
            chain_factory=self.chain_factory,
        )
