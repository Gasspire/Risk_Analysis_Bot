import logging
from typing import Tuple

from core.llm_utils import invoke_with_retry
from llm_handler.handlers.base import IntentRequest
from llm_handler.handlers.common import format_recent_history
from models import SessionStateData
import prompt
from protocols import KnowledgeBaseProtocol, LLMChainFactoryProtocol

logger = logging.getLogger(__name__)


def handle_rag_info(
    user_input: str,
    state: SessionStateData,
    rag_engine: KnowledgeBaseProtocol,
    chain_factory: LLMChainFactoryProtocol,
) -> Tuple[str, SessionStateData]:
    """Answer general or documentation questions using RAG context and recent chat history."""
    rag_context = rag_engine.retrieve_context(user_input, k=4)
    chain = chain_factory.get_rag_info_chain()

    history_block = format_recent_history(state.chat_history)
    effective_input = (
        f"Recent Conversation History:\n{history_block}\n\nCurrent Question:\n{user_input}"
        if history_block
        else user_input
    )

    try:
        response = invoke_with_retry(
            chain=chain,
            payload={
                "general_context": prompt.sanitize_xml_content(
                    state.general_context or "None provided."
                ),
                "rag_context": prompt.sanitize_xml_content(rag_context),
                "user_input": prompt.sanitize_xml_content(effective_input),
            },
            max_retries=2,
            retry_wait_seconds=0.0,
        )
        return str(response.content), state
    except Exception as exc:
        logger.error("RAG info query failed: %s", exc)
        return f"An error occurred while querying the knowledge base: {exc}", state


class RagInfoHandler:
    """IntentHandler adapter for RAG Q&A queries."""

    def __init__(
        self,
        rag_engine: KnowledgeBaseProtocol,
        chain_factory: LLMChainFactoryProtocol,
    ) -> None:
        self.rag_engine = rag_engine
        self.chain_factory = chain_factory

    def handle(self, request: IntentRequest) -> Tuple[str, SessionStateData]:
        return handle_rag_info(
            user_input=request.user_input,
            state=request.state,
            rag_engine=self.rag_engine,
            chain_factory=self.chain_factory,
        )
