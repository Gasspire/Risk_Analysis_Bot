"""Verify all concrete implementations satisfy their runtime_checkable Protocols."""

from unittest.mock import MagicMock, patch

from core.asset_extraction import SystemDocumentStore
from core.asset_extractor import AssetExtractor
from core.llm_chains import LLMChainFactory
from core.rag_engine import RAGEngine
from core.risk_analyzer import RiskAnalyzer
from llm_handler.executor import build_default_executor
from protocols import (
    AgentExecutorProtocol,
    AssetExtractionServiceProtocol,
    ChatStoreProtocol,
    KnowledgeBaseProtocol,
    LLMChainFactoryProtocol,
    RiskAnalyzerProtocol,
    SessionStoreProtocol,
    SystemDocumentStoreProtocol,
)
from storage.chat_repository import ChatRepository
from storage.session_repository import SessionRepository


def test_concrete_services_satisfy_protocols(tmp_path):
    session_repo = SessionRepository(filepath=str(tmp_path / "session.json"))
    chat_repo = ChatRepository(chats_dir=str(tmp_path / "chats"))
    doc_store = SystemDocumentStore(docs_dir=str(tmp_path / "sys_docs"))

    assert isinstance(session_repo, SessionStoreProtocol)
    assert isinstance(chat_repo, ChatStoreProtocol)
    assert isinstance(doc_store, SystemDocumentStoreProtocol)

    with (
        patch("core.rag_engine.OllamaEmbeddings"),
        patch("core.asset_extractor.OllamaEmbeddings"),
    ):
        chain_factory = LLMChainFactory()
        rag_engine = RAGEngine(
            persist_dir=str(tmp_path / "chroma"),
            core_kb_dir=str(tmp_path / "kb"),
        )
        risk_analyzer = RiskAnalyzer(chain_factory=chain_factory, rag_engine=rag_engine)
        asset_extractor = AssetExtractor(
            chain_factory=chain_factory, docs_dir=str(tmp_path / "sys_docs")
        )
        executor = build_default_executor(
            chain_factory=chain_factory,
            rag_engine=rag_engine,
            risk_analyzer=risk_analyzer,
            asset_extractor=asset_extractor,
        )

    assert isinstance(chain_factory, LLMChainFactoryProtocol)
    assert isinstance(rag_engine, KnowledgeBaseProtocol)
    assert isinstance(risk_analyzer, RiskAnalyzerProtocol)
    assert isinstance(asset_extractor, SystemDocumentStoreProtocol)
    assert isinstance(asset_extractor, AssetExtractionServiceProtocol)
    assert isinstance(executor, AgentExecutorProtocol)

    # Also verify MagicMock with spec passes protocol checks cleanly
    assert isinstance(MagicMock(spec=LLMChainFactory), LLMChainFactoryProtocol)
