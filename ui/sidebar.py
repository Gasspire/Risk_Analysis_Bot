"""Sidebar component: system status, workspace info, chat sessions, and assessment setup."""

import logging
from typing import List, Optional

import streamlit as st

from config import BASE_URL, EMBEDDING_MODEL, MODEL_NAME
from models import SessionStateData
from protocols import (
    ChatStoreProtocol,
    KnowledgeBaseProtocol,
    SessionStoreProtocol,
    SystemDocumentStoreProtocol,
)
from ui.helpers import (
    check_ollama_health,
    clear_report_widget_keys,
    decode_uploaded_text,
    parse_and_validate_threats_json,
    refresh_conversational_context,
)

logger = logging.getLogger(__name__)


def _render_ollama_status() -> None:
    """Render cached Ollama healthcheck indicator with manual refresh button."""
    st.subheader("Stato Sistema (Ollama)")

    if "ollama_health" not in st.session_state:
        st.session_state.ollama_health = check_ollama_health(
            BASE_URL, [MODEL_NAME, EMBEDDING_MODEL], timeout=1.5
        )

    is_healthy, status_msg = st.session_state.ollama_health
    if is_healthy:
        st.success(status_msg)
    else:
        st.error(status_msg)

    if st.button("Verifica Ollama", key="refresh_ollama_health_btn"):
        st.session_state.ollama_health = check_ollama_health(
            BASE_URL, [MODEL_NAME, EMBEDDING_MODEL], timeout=1.5
        )
        st.rerun()


def _render_workspace_info(workspace_id: Optional[str]) -> None:
    """Display the active isolated workspace ID and shareable query parameter."""
    if not workspace_id:
        return
    st.caption("**Workspace / Sessione Isolata**")
    st.code(f"?workspace={workspace_id}", language=None)


def _render_chat_sessions(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    chat_repository: ChatStoreProtocol,
    available_chats: List[str],
) -> None:
    """Render chat session selector, rename, create, and delete controls."""
    st.header("Sessioni Chat")

    current_chat_index = (
        available_chats.index(st.session_state.current_chat)
        if st.session_state.current_chat in available_chats
        else 0
    )

    selected_chat = st.selectbox(
        "Seleziona Chat:",
        options=available_chats,
        index=current_chat_index,
        key="chat_select_box",
    )

    if selected_chat != st.session_state.current_chat:
        st.session_state.current_chat = selected_chat
        state.chat_history = chat_repository.load_chat(selected_chat)
        refresh_conversational_context(state)
        repository.save(state)
        st.rerun()

    with st.expander("Rinomina chat corrente"):
        rename_col1, rename_col2 = st.columns([3, 1])
        with rename_col1:
            new_chat_title = st.text_input(
                "Nuovo nome chat:",
                value=st.session_state.current_chat,
                label_visibility="collapsed",
                key="rename_chat_title_input",
            )
        with rename_col2:
            if st.button("Salva", help="Salva il nuovo nome per questa chat"):
                if (
                    new_chat_title.strip()
                    and new_chat_title.strip() != st.session_state.current_chat
                ):
                    ok, res = chat_repository.rename_chat(
                        st.session_state.current_chat, new_chat_title.strip()
                    )
                    if ok:
                        st.session_state.current_chat = res
                        st.rerun()
                    else:
                        st.error(res)

    st.markdown("**Nuova Conversazione:**")
    new_chat_col1, new_chat_col2 = st.columns([3, 1])
    with new_chat_col1:
        new_chat_name_input = st.text_input(
            "Nome Chat",
            placeholder="es. Analisi_Cloud",
            label_visibility="collapsed",
            key="new_chat_name_input",
        )
    with new_chat_col2:
        if st.button("Crea", help="Crea una nuova chat e refresha il contesto"):
            new_name = chat_repository.create_chat(
                new_chat_name_input.strip() if new_chat_name_input else None
            )
            st.session_state.current_chat = new_name
            state.chat_history = []
            refresh_conversational_context(state)
            repository.save(state)
            st.rerun()

    if len(available_chats) > 1:
        if st.button(
            "Elimina Chat Selezionata",
            help=f"Elimina definitivamente '{st.session_state.current_chat}'",
        ):
            chat_repository.delete_chat(st.session_state.current_chat)
            remaining = chat_repository.list_chats()
            if not remaining:
                new_name = chat_repository.create_chat("Chat_1")
                remaining = [new_name]
            st.session_state.current_chat = remaining[0]
            state.chat_history = chat_repository.load_chat(remaining[0])
            refresh_conversational_context(state)
            repository.save(state)
            st.rerun()


def _render_threats_importer(
    state: SessionStateData, repository: SessionStoreProtocol
) -> None:
    """Render JSON threats upload and validated import with feedback persistence."""
    feedback = st.session_state.pop("threats_import_feedback", None)
    if feedback:
        imported_count, import_errors = feedback
        if imported_count > 0:
            st.success(f"Importate {imported_count} minacce con successo.")
        if import_errors:
            preview = "\n".join(f"- {err}" for err in import_errors[:5])
            extra = (
                f"\n... e altri {len(import_errors) - 5} errori."
                if len(import_errors) > 5
                else ""
            )
            if imported_count > 0:
                st.warning(
                    f"Alcuni record sono stati scartati ({len(import_errors)}):\n{preview}{extra}"
                )
            else:
                st.error(f"Impossibile importare il file JSON:\n{preview}{extra}")

    uploaded_threats = st.file_uploader("Carica file JSON delle minacce", type=["json"])
    if uploaded_threats is not None and st.button("Importa Minacce"):
        imported_records, import_errors = parse_and_validate_threats_json(
            uploaded_threats.getvalue()
        )
        if imported_records:
            state.assessment_results = imported_records
            refresh_conversational_context(state)
            clear_report_widget_keys(st.session_state)
            repository.save(state)
            st.session_state["threats_import_feedback"] = (
                len(imported_records),
                import_errors,
            )
            st.rerun()
        else:
            preview = "\n".join(f"- {err}" for err in import_errors[:5])
            st.error(
                f"Nessuna minaccia valida trovata nel file JSON.\n{preview}"
                if preview
                else "Nessuna minaccia trovata nel file JSON."
            )


def _render_system_documents_manager(
    asset_extractor: SystemDocumentStoreProtocol,
) -> None:
    """Render upload and deletion controls for system_documents."""
    uploaded_sys_docs = st.file_uploader(
        "Carica documenti di sistema per Estrazione Asset",
        accept_multiple_files=True,
        type=["txt", "md"],
    )
    if st.button("Salva Documenti Sistema"):
        if uploaded_sys_docs:
            sys_sources = [
                {
                    "content": decode_uploaded_text(f.read()),
                    "source_name": f.name,
                }
                for f in uploaded_sys_docs
            ]
            saved_files = asset_extractor.save_uploaded_documents(sys_sources)
            if saved_files > 0:
                st.success(f"Salvati {saved_files} documenti in system_documents/.")
            else:
                st.warning("Nessun documento valido trovato.")
        else:
            st.warning("Seleziona almeno un file prima di salvare.")

    existing_sys_docs = asset_extractor.list_documents()
    if not existing_sys_docs:
        return

    with st.expander(f"Documenti sistema attivi ({len(existing_sys_docs)})"):
        for idx, doc_name in enumerate(existing_sys_docs):
            doc_col1, doc_col2 = st.columns([8, 2])
            with doc_col1:
                st.caption(doc_name)
            with doc_col2:
                if st.button(
                    "X",
                    key=f"del_sys_doc_{idx}_{doc_name}",
                    help=f"Elimina '{doc_name}'",
                ):
                    if asset_extractor.delete_document(doc_name):
                        logger.info("Documento di sistema eliminato: %s", doc_name)
                        st.rerun()
                    else:
                        st.error(f"Impossibile eliminare '{doc_name}'.")


def _render_rag_manager(rag_engine: KnowledgeBaseProtocol) -> None:
    """Render RAG document uploader and active knowledge base sources."""
    uploaded_rag = st.file_uploader(
        "Carica documenti (Policy/Standard) per RAG",
        accept_multiple_files=True,
        type=["txt", "md"],
    )
    if st.button("Aggiorna Contesto RAG"):
        if uploaded_rag:
            with st.spinner("Indicizzazione..."):
                text_sources = [
                    {
                        "content": decode_uploaded_text(f.read()),
                        "source_name": f.name,
                    }
                    for f in uploaded_rag
                ]
                added = rag_engine.add_and_persist_documents(text_sources)
                if added > 0:
                    st.success(f"Aggiunti {added} segmenti al RAG del workspace.")
                else:
                    st.warning("Nessun documento processato.")
        else:
            st.warning("Seleziona almeno un documento prima di aggiornare il RAG.")

    rag_sources = rag_engine.list_sources()
    if rag_sources:
        with st.expander(f"Fonti RAG attive ({len(rag_sources)})"):
            for src_name in rag_sources:
                st.caption(src_name)


def _render_assessment_setup(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    rag_engine: KnowledgeBaseProtocol,
    asset_extractor: SystemDocumentStoreProtocol,
) -> None:
    """Render general context, threat JSON importer, RAG documents, and system documents."""
    st.header("Configurazione Assessment")
    st.subheader("1. Setup Iniziale")

    new_context = st.text_area(
        "Contesto Generale:", value=state.general_context, height=150
    )
    if new_context != state.general_context:
        state.general_context = new_context
        repository.save(state)

    _render_threats_importer(state, repository)
    _render_rag_manager(rag_engine)
    _render_system_documents_manager(asset_extractor)


def _render_evaluation_rules(
    state: SessionStateData, repository: SessionStoreProtocol
) -> None:
    """Render custom Likelihood and Impact evaluation rules."""
    st.subheader("2. Regole di Valutazione")
    new_rules_l = st.text_area(
        "Regole Likelihood:", value=state.custom_rules_likelihood, height=100
    )
    if new_rules_l != state.custom_rules_likelihood:
        state.custom_rules_likelihood = new_rules_l
        repository.save(state)

    new_rules_i = st.text_area(
        "Regole Impact:", value=state.custom_rules_impact, height=100
    )
    if new_rules_i != state.custom_rules_impact:
        state.custom_rules_impact = new_rules_i
        repository.save(state)


def _render_llm_parameters(
    state: SessionStateData, repository: SessionStoreProtocol
) -> None:
    """Render LLM iteration count configuration."""
    st.subheader("3. Parametri Calcolo LLM")
    new_iters = int(
        st.number_input(
            "Numero Iterazioni per Minaccia (Moda/Sintesi):",
            min_value=1,
            max_value=10,
            value=int(state.num_iterations),
            help="Se >1 calcola la moda statistica dei punteggi.",
        )
    )
    if new_iters != state.num_iterations:
        state.num_iterations = new_iters
        repository.save(state)


def render_sidebar(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    chat_repository: ChatStoreProtocol,
    rag_engine: KnowledgeBaseProtocol,
    asset_extractor: SystemDocumentStoreProtocol,
    available_chats: List[str],
    workspace_id: Optional[str] = None,
) -> None:
    """Render the complete Streamlit sidebar."""
    with st.sidebar:
        _render_ollama_status()
        _render_workspace_info(workspace_id)

        st.divider()
        _render_chat_sessions(state, repository, chat_repository, available_chats)

        st.divider()
        _render_assessment_setup(state, repository, rag_engine, asset_extractor)

        st.divider()
        _render_evaluation_rules(state, repository)

        st.divider()
        _render_llm_parameters(state, repository)
