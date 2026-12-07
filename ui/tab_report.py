"""Report tab component: batch LLM evaluation with progress bar, exports, and manual override."""

import logging
from typing import Any, List

import streamlit as st

from llm_handler.formatting import get_risk_indicator
from models import EvaluationStatus, SessionStateData, ThreatRecord
from ui.helpers import (
    clear_report_widget_keys,
    export_threats_to_csv,
    export_threats_to_json,
    supports_kwarg,
)

logger = logging.getLogger(__name__)


def _is_error_record(record: ThreatRecord) -> bool:
    """Check whether a ThreatRecord is marked with ERROR evaluation status."""
    status = getattr(record, "status", None)
    if status is None:
        return False
    status_value = getattr(status, "value", str(status))
    return str(status_value).upper() == "ERROR"


def _run_batch_evaluation(
    state: SessionStateData,
    repository: Any,
    risk_analyzer: Any,
) -> None:
    """Execute batch threat evaluation with live Streamlit progress feedback."""
    total = len(state.assessment_results)
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def _on_progress(done: int, total_count: int, record: ThreatRecord) -> None:
        ratio = min(max(done / total_count, 0.0), 1.0) if total_count > 0 else 1.0
        progress_bar.progress(ratio)
        status_text.text(f"Valutazione {done}/{total_count}: {record.threat}")

    status_text.text(f"Avvio valutazione su {total} minacce...")

    if supports_kwarg(risk_analyzer.evaluate_list_of_threats, "progress_callback"):
        state.assessment_results = risk_analyzer.evaluate_list_of_threats(
            threat_list=state.assessment_results,
            general_context=state.general_context,
            rules_l=state.custom_rules_likelihood,
            rules_i=state.custom_rules_impact,
            num_iterations=state.num_iterations,
            progress_callback=_on_progress,
        )
    else:
        updated_records: List[ThreatRecord] = []
        for idx, record in enumerate(state.assessment_results):
            evaluated = risk_analyzer.evaluate_single_threat(
                record=record,
                general_context=state.general_context,
                rules_l=state.custom_rules_likelihood,
                rules_i=state.custom_rules_impact,
                num_iterations=state.num_iterations,
            )
            updated_records.append(evaluated)
            _on_progress(idx + 1, total, evaluated)
        state.assessment_results = updated_records

    repository.save(state)
    clear_report_widget_keys(st.session_state)
    progress_bar.progress(1.0)
    status_text.empty()
    st.session_state["report_flash_success"] = "Valutazione completata."
    st.rerun()


def render_report_tab(
    state: SessionStateData,
    repository: Any,
    risk_analyzer: Any,
) -> None:
    """Render the threat assessment report tab."""
    flash_success = st.session_state.pop("report_flash_success", None)
    if flash_success:
        st.success(flash_success)
    if not state.assessment_results:
        st.info("Nessuna minaccia caricata.")
        return

    act_col1, act_col2, act_col3 = st.columns([5, 2.5, 2.5])
    with act_col1:
        run_batch = st.button("Esegui Valutazione Automatica (LLM) su tutte le minacce")
    with act_col2:
        st.download_button(
            label="Esporta Report JSON",
            data=export_threats_to_json(state.assessment_results),
            file_name="risk_assessment_report.json",
            mime="application/json",
            key="export_threats_json_btn",
        )
    with act_col3:
        st.download_button(
            label="Esporta Report CSV",
            data=export_threats_to_csv(state.assessment_results),
            file_name="risk_assessment_report.csv",
            mime="text/csv",
            key="export_threats_csv_btn",
        )

    if run_batch:
        _run_batch_evaluation(state, repository, risk_analyzer)

    st.subheader("Elenco Minacce e Valutazioni")

    with st.form("manual_override_form"):
        submitted = st.form_submit_button("Salva e applica modifiche manuali")

        sorted_threats = sorted(
            state.assessment_results, key=lambda rec: rec.risk_factor, reverse=True
        )

        for record in sorted_threats:
            _, label = get_risk_indicator(record.risk_factor)
            has_error = _is_error_record(record)
            error_suffix = " | Errore di valutazione LLM" if has_error else ""
            header_title = (
                f"{record.threat} | {label} "
                f"(Risk Factor: {record.risk_factor}){error_suffix}"
            )

            with st.expander(header_title):
                if has_error:
                    err_detail = getattr(record, "error_message", None)
                    st.error(
                        f"Errore di valutazione LLM: {err_detail}"
                        if err_detail
                        else "Errore di valutazione LLM: i punteggi potrebbero non essere aggiornati."
                    )

                col1, col2 = st.columns([7, 3])
                with col1:
                    st.markdown(f"**Asset Coinvolti:** {record.affected_assets}")
                    st.markdown(
                        f"**Misure di Sicurezza Totali:** {record.security_measures}"
                    )
                    st.markdown(
                        f"- **Misure Preventive:** {record.preventive_measures}"
                    )
                    st.markdown(
                        f"- **Misure Mitigative:** {record.mitigative_measures}"
                    )
                    st.markdown("---")
                    st.markdown("**Ragionamento Likelihood:**")
                    st.write(record.likelihood_reasoning)
                    st.markdown("**Ragionamento Impact:**")
                    st.write(record.impact_reasoning)
                with col2:
                    st.markdown("**Punteggi (Modificabili)**")
                    new_l = st.number_input(
                        "Likelihood (1-5)",
                        min_value=1,
                        max_value=5,
                        value=int(record.likelihood),
                        key=f"l_{record.id}",
                    )
                    new_i = st.number_input(
                        "Impact (1-5)",
                        min_value=1,
                        max_value=5,
                        value=int(record.impact),
                        key=f"i_{record.id}",
                    )
                    if submitted:
                        new_l_int = int(new_l)
                        new_i_int = int(new_i)
                        if new_l_int != record.likelihood or new_i_int != record.impact:
                            record.update_scores(
                                likelihood=new_l_int,
                                impact=new_i_int,
                                status=EvaluationStatus.EVALUATED,
                                clear_error=True,
                            )

        if submitted:
            repository.save(state)
            st.session_state["report_flash_success"] = "Modifiche salvate con successo."
            st.rerun()
