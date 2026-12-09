"""Optional live integration tests against a running Ollama server and real ChromaDB.

Run explicitly with:
    pytest -m integration -v
"""

import pytest

from core.asset_extraction import AssetDeduplicator, ContextualAssetStrategy
from core.llm_chains import LLMChainFactory
from core.rag_engine import RAGEngine
from core.risk_analyzer import RiskAnalyzer
from llm_handler.executor import build_default_executor
from models import EvaluationStatus, SessionStateData, ThreatRecord

pytestmark = pytest.mark.integration


def test_integration_rag_engine_real_chroma(tmp_path):
    rag = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "kb"),
    )
    added = rag.add_and_persist_documents(
        [
            {
                "source_name": "access_policy.txt",
                "content": "All administrative access to the EHR database requires hardware MFA.",
            }
        ]
    )
    assert added >= 1
    assert "access_policy.txt" in rag.list_sources()

    ctx = rag.retrieve_context("administrative access EHR hardware MFA", k=2)
    assert "MFA" in ctx


def test_integration_risk_analyzer_real_ollama(tmp_path):
    factory = LLMChainFactory()
    rag = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "kb"),
    )
    analyzer = RiskAnalyzer(chain_factory=factory, rag_engine=rag, max_retries=1)
    record = ThreatRecord(
        id="int-1",
        threat="Credential Stuffing",
        affected_assets="Patient Portal",
        security_measures="Hardware MFA, Rate Limiting",
    )
    evaluated = analyzer.evaluate_single_threat(
        record=record,
        general_context="Hospital web portal exposed to external patients.",
        rules_l="",
        rules_i="",
        num_iterations=1,
    )
    assert evaluated.status == EvaluationStatus.EVALUATED
    assert 1 <= evaluated.likelihood <= 5
    assert 1 <= evaluated.impact <= 5
    assert evaluated.risk_factor == evaluated.likelihood * evaluated.impact


def test_integration_contextual_asset_strategy_real_ollama(tmp_path):
    factory = LLMChainFactory()
    rag = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "kb"),
    )
    deduplicator = AssetDeduplicator(
        compute_embeddings_fn=rag.embeddings.embed_documents
    )
    strategy = ContextualAssetStrategy(chain_factory=factory, deduplicator=deduplicator)

    res = strategy.extract(
        full_text=(
            "The PACS Server stores diagnostic DICOM images inside the Clinical VLAN "
            "protected by a Perimeter Firewall."
        ),
        general_context="Hospital imaging architecture.",
    )
    assert len(res.described_assets) >= 1


def test_integration_executor_end_to_end_real_ollama(tmp_path):
    factory = LLMChainFactory()
    rag = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "kb"),
    )
    rag.add_documents_from_texts(
        [
            {
                "source_name": "backup_policy.txt",
                "content": "Critical databases are backed up daily to immutable offline storage.",
            }
        ]
    )
    analyzer = RiskAnalyzer(chain_factory=factory, rag_engine=rag, max_retries=1)
    executor = build_default_executor(
        chain_factory=factory,
        rag_engine=rag,
        risk_analyzer=analyzer,
    )
    reply, updated = executor.process_message(
        "What does our backup policy say about critical databases?",
        SessionStateData(),
    )
    assert len(reply.strip()) > 0
    assert len(updated.chat_history) == 2
