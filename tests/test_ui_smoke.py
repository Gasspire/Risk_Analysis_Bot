"""Streamlit AppTest smoke tests verifying end-to-end UI rendering without runtime exceptions."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from models import ExtractedAssetRecord, SessionStateData, ThreatRecord
from storage.session_repository import SessionRepository
from ui.helpers import get_workspace_paths, reset_workspace_ui_state


def _make_mock_services():
    chain_factory = MagicMock()
    rag_engine = MagicMock()
    rag_engine.list_sources.return_value = ["iso27005_policy.txt"]
    rag_engine.add_and_persist_documents.return_value = 0

    risk_analyzer = MagicMock()

    doc_store = MagicMock()
    doc_store.list_documents.return_value = ["architecture.md"]
    asset_extractor = MagicMock()
    asset_extractor.document_store = doc_store
    asset_extractor.list_documents.return_value = ["architecture.md"]

    executor = MagicMock()
    executor.process_message.side_effect = lambda user_input, state: (
        f"Echo: {user_input}",
        state,
    )
    return chain_factory, rag_engine, risk_analyzer, asset_extractor, executor


def test_app_smoke_renders_all_tabs_and_workspace_switching(tmp_path):
    workspaces_dir = str(tmp_path / "workspaces")
    ws1_paths = get_workspace_paths("ws-smoke1", workspaces_dir)
    seed_state = SessionStateData(
        general_context="Smoke test hospital context",
        assessment_results=[
            ThreatRecord(
                id="t1",
                threat="Unauthorized Access",
                affected_assets="API Gateway",
                security_measures="MFA",
                likelihood=3,
                impact=4,
            )
        ],
        extracted_assets=[
            ExtractedAssetRecord(
                name="API Gateway",
                description="Handles external authenticated traffic.",
            )
        ],
    )
    SessionRepository(filepath=ws1_paths["session_file"]).save(seed_state)

    chain_factory, rag_engine, risk_analyzer, asset_extractor, executor = (
        _make_mock_services()
    )

    with (
        patch("config.WORKSPACES_DIR", workspaces_dir),
        patch("core.llm_chains.LLMChainFactory", return_value=chain_factory),
        patch("core.rag_engine.RAGEngine", return_value=rag_engine),
        patch("core.risk_analyzer.RiskAnalyzer", return_value=risk_analyzer),
        patch("core.asset_extractor.AssetExtractor", return_value=asset_extractor),
        patch("llm_handler.executor.build_default_executor", return_value=executor),
        patch(
            "ui.helpers.check_ollama_health",
            return_value=(True, "Ollama attivo (mock)"),
        ),
        patch(
            "ui.sidebar.check_ollama_health",
            return_value=(True, "Ollama attivo (mock)"),
        ),
    ):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.query_params["workspace"] = "ws-smoke1"
        at.run()

        assert not at.exception
        assert at.title[0].value == "Risk Assessment Copilot"
        assert [t.label for t in at.tabs] == [
            "Assistente Analisi (Chat)",
            "Report Minacce",
            "Asset Estratti",
        ]
        assert at.session_state["workspace_id"] == "ws-smoke1"
        assert len(at.session_state["state_data"].assessment_results) == 1
        assert len(at.session_state["state_data"].extracted_assets) == 1

        # Switch workspace via query_params -> resets workspace UI keys cleanly
        at.session_state["l_t1"] = 3
        at.session_state["manual_new_asset_input"] = "Temp Asset"
        at.query_params["workspace"] = "ws-smoke2"
        at.run()

        assert not at.exception
        assert at.session_state["workspace_id"] == "ws-smoke2"
        assert "l_t1" not in at.session_state
        assert at.session_state["manual_new_asset_input"] == ""
        assert len(at.session_state["state_data"].assessment_results) == 0


def test_reset_workspace_ui_state_clears_report_and_workspace_keys():
    fake_state = {
        "l_t1": 3,
        "i_t1": 4,
        "asset_extraction_mode_selector": "clustering",
        "chat_select_box": "Chat_1",
        "current_chat": "Chat_1",
        "workspace_id": "ws-keep",
    }
    reset_workspace_ui_state(fake_state)

    assert "l_t1" not in fake_state
    assert "i_t1" not in fake_state
    assert "asset_extraction_mode_selector" not in fake_state
    assert "chat_select_box" not in fake_state
    assert "current_chat" not in fake_state
    assert fake_state["workspace_id"] == "ws-keep"
