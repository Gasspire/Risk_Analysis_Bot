import logging
from typing import Dict, Mapping, Optional, Tuple, cast

import prompt
from llm_handler.handlers import (
    AssetExtractHandler,
    BatchAssessmentHandler,
    DiscussModifyHandler,
    IntentHandler,
    IntentRequest,
    RagInfoHandler,
    ReevaluateFilteredHandler,
    SingleThreatHandler,
)
from llm_handler.handlers.common import normalize_command_phrase
from models import BotStateEnum, IntentOutput, IntentType, SessionStateData
from protocols import (
    AssetExtractionServiceProtocol,
    KnowledgeBaseProtocol,
    LLMChainFactoryProtocol,
    RiskAnalyzerProtocol,
)

logger = logging.getLogger(__name__)


CANCEL_PHRASES = {
    "cancel",
    "cancel all",
    "cancel analysis",
    "cancel changes",
    "exit",
    "abort",
    "quit",
    "stop",
    "nevermind",
    "never mind",
}


def is_cancel_command(user_input: str) -> bool:
    """Return True if the message matches a known cancellation/exit phrase."""
    return normalize_command_phrase(user_input) in CANCEL_PHRASES


def cancel_active_flow(state: SessionStateData) -> Tuple[str, SessionStateData]:
    """Cancel any pending flow or active discussion, restoring backed-up threat state."""
    messages = []

    if state.pending_threat is not None:
        state.pending_threat = None
        messages.append(
            "Pending threat analysis cancelled and temporary data discarded."
        )

    if state.pending_discussion_candidates:
        state.pending_discussion_candidates = None
        state.pending_discussion_input = None
        messages.append("Threat selection cancelled.")

    if state.active_threat_id is not None:
        restored_name = None
        if state.active_threat_backup is not None:
            for idx, rec in enumerate(state.assessment_results):
                if rec.id == state.active_threat_id:
                    state.assessment_results[idx] = (
                        state.active_threat_backup.model_copy(deep=True)
                    )
                    restored_name = state.active_threat_backup.threat
                    break
        state.active_threat_id = None
        state.active_threat_backup = None
        if restored_name:
            messages.append(
                f"Discussion cancelled. Any modifications to **{restored_name}** have been discarded."
            )
        else:
            messages.append("Discussion cancelled.")

    state.bot_state = BotStateEnum.IDLE
    return " ".join(messages) if messages else "Operation cancelled.", state


class RiskAgentExecutor:
    """Pure conversational orchestrator dispatching IntentType via a handler registry."""

    def __init__(
        self,
        chain_factory: LLMChainFactoryProtocol,
        handlers: Mapping[IntentType, IntentHandler],
    ) -> None:
        self.chain_factory = chain_factory
        self._handlers: Dict[IntentType, IntentHandler] = dict(handlers)
        self.intent_chain = self.chain_factory.get_intent_chain()

    def register_handler(self, intent: IntentType, handler: IntentHandler) -> None:
        """Register or replace an IntentHandler for a given IntentType."""
        self._handlers[intent] = handler

    def process_message(
        self, user_input: str, state: SessionStateData
    ) -> Tuple[str, SessionStateData]:
        active_intent = state.active_intent()

        if active_intent is not None and is_cancel_command(user_input):
            output_text, updated_state = cancel_active_flow(state)
            updated_state.chat_history.append({"role": "user", "content": user_input})
            updated_state.chat_history.append(
                {"role": "assistant", "content": output_text}
            )
            return output_text, updated_state

        if active_intent is not None:
            intent = active_intent
            entities: dict = {}
        else:
            try:
                intent_res: IntentOutput = cast(
                    IntentOutput,
                    self.intent_chain.invoke(
                        {"input": prompt.sanitize_xml_content(user_input)}
                    ),
                )
                intent = intent_res.intent
                entities = intent_res.extracted_entities or {}
            except Exception as e:
                logger.error("Routing error: %s", e)
                intent = IntentType.UNKNOWN
                entities = {}

        handler = self._handlers.get(intent)
        if handler is None:
            output_text = "Intent not recognized. Please reformulate your request."
            updated_state = state
        else:
            request = IntentRequest(
                user_input=user_input, state=state, entities=entities
            )
            output_text, updated_state = handler.handle(request)

        updated_state.chat_history.append({"role": "user", "content": user_input})
        updated_state.chat_history.append({"role": "assistant", "content": output_text})

        return output_text, updated_state


def build_default_executor(
    chain_factory: LLMChainFactoryProtocol,
    rag_engine: KnowledgeBaseProtocol,
    risk_analyzer: RiskAnalyzerProtocol,
    asset_extractor: Optional[AssetExtractionServiceProtocol] = None,
) -> RiskAgentExecutor:
    """Build a RiskAgentExecutor wired with the standard conversational intent handlers."""
    handlers: Dict[IntentType, IntentHandler] = {
        IntentType.SINGLE_THREAT_ANALYSIS: SingleThreatHandler(
            risk_analyzer=risk_analyzer, chain_factory=chain_factory
        ),
        IntentType.RAG_INFO: RagInfoHandler(
            rag_engine=rag_engine, chain_factory=chain_factory
        ),
        IntentType.BATCH_ASSESSMENT: BatchAssessmentHandler(
            risk_analyzer=risk_analyzer
        ),
        IntentType.REEVALUATE_FILTERED: ReevaluateFilteredHandler(
            risk_analyzer=risk_analyzer, chain_factory=chain_factory
        ),
        IntentType.DISCUSS_MODIFY: DiscussModifyHandler(
            chain_factory=chain_factory, risk_analyzer=risk_analyzer
        ),
    }
    if asset_extractor is not None:
        handlers[IntentType.ASSET_EXTRACT] = AssetExtractHandler(
            asset_extractor=asset_extractor
        )
    return RiskAgentExecutor(chain_factory=chain_factory, handlers=handlers)
