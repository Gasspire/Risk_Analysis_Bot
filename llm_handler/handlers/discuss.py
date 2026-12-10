"""Conversational handler for interactive threat discussion, disambiguation, and modification."""

from typing import Any, Dict, Optional, Tuple

import prompt
from llm_handler.formatting import (
    format_final_discussion_summary,
    format_threat_state,
    get_risk_indicator,
)
from llm_handler.handlers.base import IntentRequest
from llm_handler.handlers.change_applier import apply_discussion_changes
from llm_handler.handlers.common import (
    format_recent_history,
    invoke_structured_prompt,
    normalize_command_phrase,
)
from core.schemas import DiscussModifySchema
from llm_handler.handlers.threat_resolver import resolve_discussion_target
from models import BotStateEnum, EvaluationStatus, SessionStateData
from protocols import LLMChainFactoryProtocol, RiskAnalyzerProtocol

_CLOSE_PHRASES = {
    "confirm",
    "close",
    "close discussion",
    "save",
    "save and close",
    "done",
    "finish",
    "finished",
    "that's all",
    "thats all",
    "no further changes",
}

_CONTINUE_FOOTER = (
    "*(Type `confirm` to save and exit, or `cancel` to discard changes.)*"
)


def _is_direct_close_command(user_input: str) -> bool:
    return normalize_command_phrase(user_input) in _CLOSE_PHRASES


def handle_discuss_modify(
    user_input: str,
    state: SessionStateData,
    chain_factory: LLMChainFactoryProtocol,
    entities: Dict[str, Any],
    risk_analyzer: Optional[RiskAnalyzerProtocol] = None,
) -> Tuple[str, SessionStateData]:
    """Handle interactive threat discussion, disambiguation, and modification."""
    target_record, effective_input, entered_new, early_msg = resolve_discussion_target(
        user_input, state, entities
    )
    if early_msg is not None or target_record is None:
        return early_msg or "The requested threat could not be resolved.", state

    if not entered_new and _is_direct_close_command(effective_input):
        backup_record = state.active_threat_backup
        state.active_threat_id = None
        state.active_threat_backup = None
        state.bot_state = BotStateEnum.IDLE
        return format_final_discussion_summary(target_record, backup_record), state

    _, label = get_risk_indicator(target_record.risk_factor)
    prompt_input = effective_input
    if not entered_new and state.chat_history:
        history_block = format_recent_history(state.chat_history)
        if history_block:
            prompt_input = (
                f"Recent Conversation History:\n{history_block}\n\n"
                f"Current Message:\n{effective_input}"
            )

    parsed = invoke_structured_prompt(
        chain_factory=chain_factory,
        system_prompt=prompt.DISCUSS_MODIFY_PROMPT,
        payload={
            "threat": prompt.sanitize_xml_content(target_record.threat),
            "affected_assets": prompt.sanitize_xml_content(
                target_record.affected_assets
            ),
            "security_measures": prompt.sanitize_xml_content(
                target_record.security_measures
            ),
            "preventive_measures": prompt.sanitize_xml_content(
                target_record.preventive_measures
            ),
            "mitigative_measures": prompt.sanitize_xml_content(
                target_record.mitigative_measures
            ),
            "likelihood": target_record.likelihood,
            "likelihood_reasoning": prompt.sanitize_xml_content(
                target_record.likelihood_reasoning
            ),
            "impact": target_record.impact,
            "impact_reasoning": prompt.sanitize_xml_content(
                target_record.impact_reasoning
            ),
            "risk_factor": target_record.risk_factor,
            "risk_label": label,
            "input": prompt_input,
        },
        schema_cls=DiscussModifySchema,
    )
    if parsed is None:
        return (
            "Unable to process your request due to an LLM error. "
            "Please try again or type `cancel` to abort.",
            state,
        )

    response_text = apply_discussion_changes(
        target_record=target_record,
        parsed=parsed,
        state=state,
        entities=entities,
        risk_analyzer=risk_analyzer,
    )

    if parsed.is_finished:
        if (
            target_record.status == EvaluationStatus.ERROR
            and "Re-evaluation failed due to an LLM error" in response_text
        ):
            return response_text, state
        backup_record = state.active_threat_backup
        state.active_threat_id = None
        state.active_threat_backup = None
        state.bot_state = BotStateEnum.IDLE
        return (
            format_final_discussion_summary(
                record=target_record,
                backup=backup_record,
                explanation=response_text,
            ),
            state,
        )

    if entered_new or parsed.show_current_state:
        state_block = format_threat_state(
            target_record, title_prefix="Current Assessment for"
        )
        follow_up = (
            response_text.strip()
            if response_text and response_text.strip()
            else "Would you like to make any modifications or ask further questions about this analysis?"
        )
        return f"{state_block}\n\n{follow_up}\n\n{_CONTINUE_FOOTER}", state

    if not response_text:
        state_block = format_threat_state(target_record)
        return (
            f"{state_block}\n\n"
            f"Would you like to make any modifications or ask further questions about this analysis?\n\n"
            f"{_CONTINUE_FOOTER}",
            state,
        )

    return response_text, state


class DiscussModifyHandler:
    """IntentHandler adapter for interactive threat discussion and modification."""

    def __init__(
        self,
        chain_factory: LLMChainFactoryProtocol,
        risk_analyzer: Optional[RiskAnalyzerProtocol] = None,
    ) -> None:
        self.chain_factory = chain_factory
        self.risk_analyzer = risk_analyzer

    def handle(self, request: IntentRequest) -> Tuple[str, SessionStateData]:
        return handle_discuss_modify(
            user_input=request.user_input,
            state=request.state,
            chain_factory=self.chain_factory,
            entities=request.entities,
            risk_analyzer=self.risk_analyzer,
        )
