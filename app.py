"""Thin Streamlit entrypoint orchestrating per-workspace state and modular UI views."""

import uuid

import streamlit as st

import config
from core.asset_extractor import AssetExtractor
from core.llm_chains import LLMChainFactory
from core.rag_engine import RAGEngine
from core.risk_analyzer import RiskAnalyzer
from llm_handler.executor import RiskAgentExecutor
from models import SessionStateData
from storage.chat_repository import ChatRepository
from storage.session_repository import SessionRepository
from ui import sidebar, tab_assets, tab_chat, tab_report
from ui.helpers import (
    clear_report_widget_keys,
    get_workspace_paths,
    refresh_conversational_context,
    sanitize_workspace_id,
)

if hasattr(config, "configure_logging"):
    config.configure_logging()

st.set_page_config(page_title="Risk Assessment Copilot", layout="wide")


@st.cache_resource
def get_core_services():
    return LLMChainFactory()


@st.cache_resource(max_entries=16, ttl=3600)
def get_workspace_services(_chain_factory: LLMChainFactory, ws_id: str):
    ws_paths = get_workspace_paths(
        ws_id, getattr(config, "WORKSPACES_DIR", "./workspaces")
    )
    rag_engine = RAGEngine(
        persist_dir=ws_paths["chroma_dir"],
        core_kb_dir=ws_paths["rag_documents_dir"],
    )
    risk_analyzer = RiskAnalyzer(chain_factory=_chain_factory, rag_engine=rag_engine)
    asset_extractor = AssetExtractor(
        chain_factory=_chain_factory,
        docs_dir=ws_paths["system_documents_dir"],
    )
    agent_executor = RiskAgentExecutor(
        chain_factory=_chain_factory,
        rag_engine=rag_engine,
        risk_analyzer=risk_analyzer,
        asset_extractor=asset_extractor,
    )
    return rag_engine, risk_analyzer, asset_extractor, agent_executor


chain_factory = get_core_services()
raw_ws = st.query_params.get("workspace")
valid_ws = sanitize_workspace_id(raw_ws if isinstance(raw_ws, str) else None)
workspace_id: str = (
    valid_ws or st.session_state.get("workspace_id") or f"ws-{uuid.uuid4().hex[:8]}"
)
st.session_state.workspace_id = workspace_id
if st.query_params.get("workspace") != workspace_id:
    st.query_params["workspace"] = workspace_id

ws_paths = get_workspace_paths(
    workspace_id, getattr(config, "WORKSPACES_DIR", "./workspaces")
)
rag, analyzer, extractor, executor = get_workspace_services(chain_factory, workspace_id)

repo = SessionRepository(filepath=ws_paths["session_file"])
chat_repo = ChatRepository(chats_dir=ws_paths["chats_dir"])

if st.session_state.get("loaded_workspace_id") != workspace_id:
    clear_report_widget_keys(st.session_state)
    for _key in (
        "asset_extraction_mode_selector",
        "rag_sources_cache",
        "chat_select_box",
        "rename_chat_title_input",
        "new_chat_name_input",
        "manual_new_asset_input",
        "manual_new_asset_desc",
        "ollama_health",
    ):
        st.session_state.pop(_key, None)
    st.session_state.state_data = repo.load(config.DEFAULT_CONTEXT)
    st.session_state.loaded_workspace_id = workspace_id
    st.session_state.pop("current_chat", None)

state: SessionStateData = st.session_state.state_data
chats = chat_repo.list_chats()
if not chats:
    name = "Chat_Iniziale" if state.chat_history else chat_repo.create_chat("Chat_1")
    if state.chat_history:
        chat_repo.save_chat(name, state.chat_history)
    chats = [name]

if st.session_state.get("current_chat") not in chats:
    had_active_chat = st.session_state.get("current_chat") is not None
    st.session_state.current_chat = chats[0]
    state.chat_history = chat_repo.load_chat(st.session_state.current_chat)
    if had_active_chat:
        refresh_conversational_context(state)
        repo.save(state)

st.title("Risk Assessment Copilot")
sidebar.render_sidebar(state, repo, chat_repo, rag, extractor, chats, workspace_id)

t_chat, t_report, t_assets = st.tabs(
    ["Assistente Analisi (Chat)", "Report Minacce", "Asset Estratti"]
)
with t_chat:
    tab_chat.render_chat_tab(state, repo, chat_repo, executor)
with t_report:
    tab_report.render_report_tab(state, repo, analyzer)
with t_assets:
    tab_assets.render_assets_tab(state, repo, extractor)
