import logging
from typing import Tuple

from core.llm_chains import LLMChainFactory
from core.rag_engine import RAGEngine
from llm_handler.handlers.common import format_recent_history
from models import SessionStateData
import prompt

logger = logging.getLogger(__name__)


def handle_rag_info(
    user_input: str,
    state: SessionStateData,
    rag_engine: RAGEngine,
    chain_factory: LLMChainFactory,
) -> Tuple[str, SessionStateData]:
    """Risponde a domande generali o sulla documentazione usando RAG e cronologia recente."""
    rag_context = rag_engine.retrieve_context(user_input, k=4)
    chain = chain_factory.get_rag_info_chain()

    history_block = format_recent_history(state.chat_history)
    effective_input = (
        f"Recent Conversation History:\n{history_block}\n\nCurrent Question:\n{user_input}"
        if history_block
        else user_input
    )

    try:
        sanitize = getattr(prompt, "sanitize_xml_content", lambda txt, **kw: txt)
        response = chain.invoke(
            {
                "general_context": sanitize(state.general_context or "None provided."),
                "rag_context": sanitize(rag_context),
                "user_input": sanitize(effective_input),
            }
        )
        return str(response.content), state
    except Exception as exc:
        logger.error("RAG info query failed: %s", exc)
        return f"An error occurred while querying the knowledge base: {exc}", state
