"""Chat tab component: interactive Risk Assessment Copilot conversation view."""

import logging

import streamlit as st

from models import SessionStateData
from protocols import (
    AgentExecutorProtocol,
    ChatStoreProtocol,
    SessionStoreProtocol,
)
from ui.helpers import clear_report_widget_keys, refresh_conversational_context

logger = logging.getLogger(__name__)


def render_chat_tab(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    chat_repository: ChatStoreProtocol,
    agent_executor: AgentExecutorProtocol,
) -> None:
    """Render the conversational assistant tab."""
    col_info1, col_info2 = st.columns([8, 2])
    with col_info1:
        st.caption(
            f"Chat attiva: **{st.session_state.current_chat}** ({len(state.chat_history)} messaggi)"
        )
    with col_info2:
        if st.button(
            "Svuota Chat",
            help="Svuota i messaggi della chat attiva e refresha lo stato conversazionale",
        ):
            state.chat_history = []
            refresh_conversational_context(state)
            chat_repository.save_chat(st.session_state.current_chat, [])
            repository.save(state)
            st.rerun()

    for message in state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt_input := st.chat_input("Invia un comando all'assistente..."):
        with st.chat_message("user"):
            st.markdown(prompt_input)

        with st.chat_message("assistant"):
            with st.spinner("Elaborazione in corso..."):
                output_text, updated_state = agent_executor.process_message(
                    user_input=prompt_input, state=state
                )
                st.session_state.state_data = updated_state
                clear_report_widget_keys(st.session_state)
                chat_repository.save_chat(
                    st.session_state.current_chat, updated_state.chat_history
                )
                repository.save(updated_state)
                st.markdown(output_text)

        st.rerun()
