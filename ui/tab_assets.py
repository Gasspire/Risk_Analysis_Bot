"""Assets tab component: dual-mode asset extraction, exports, and manual inventory management."""

import logging
from typing import Any, Dict

import streamlit as st

from models import ExtractedAssetRecord, SessionStateData
from ui.helpers import (
    export_assets_to_csv,
    export_assets_to_json,
    merge_extracted_assets,
    supports_kwarg,
)

logger = logging.getLogger(__name__)

_EXTRACTION_MODE_LABELS: Dict[str, str] = {
    "contextual": "Estrazione Contestuale LLM (Consigliata - Multilingua)",
    "clustering": "Pipeline Ibrida NLP (spaCy + K-Means)",
}


def render_assets_tab(
    state: SessionStateData,
    repository: Any,
    asset_extractor: Any,
) -> None:
    """Render the extracted assets inventory and extraction controls tab."""
    st.subheader("Lista Globale degli Asset Estratti")
    flash_success = st.session_state.pop("assets_flash_success", None)
    if flash_success:
        st.success(flash_success)

    mode_supported = supports_kwarg(asset_extractor.extract_assets_pipeline, "mode")
    mode_options = ["contextual", "clustering"]
    current_mode = (
        state.asset_extraction_mode
        if state.asset_extraction_mode in mode_options
        else "contextual"
    )
    selected_mode = current_mode
    if mode_supported:
        selected_mode = st.radio(
            "Modalità di Estrazione Asset:",
            options=mode_options,
            index=mode_options.index(current_mode),
            format_func=lambda m: _EXTRACTION_MODE_LABELS.get(m, m),
            horizontal=True,
            key="asset_extraction_mode_selector",
        )
        if selected_mode != state.asset_extraction_mode:
            state.asset_extraction_mode = selected_mode  # type: ignore[assignment]
            repository.save(state)

    col_act1, col_act2, col_act3, col_act4 = st.columns([4, 2, 2, 2])
    with col_act1:
        if st.button("Estrai Asset dai Documenti di Sistema"):
            spinner_label = (
                "Estrazione contestuale LLM in corso..."
                if selected_mode == "contextual"
                else "Estrazione asset e generazione descrizioni in corso (spaCy + K-Means + LLM)..."
            )
            with st.spinner(spinner_label):
                try:
                    has_docs = bool(
                        hasattr(asset_extractor, "list_documents")
                        and asset_extractor.list_documents()
                    )
                    kwargs: Dict[str, Any] = {
                        "extra_text": "" if has_docs else state.general_context,
                        "general_context": state.general_context,
                    }
                    if mode_supported:
                        kwargs["mode"] = selected_mode

                    res = asset_extractor.extract_assets_pipeline(**kwargs)
                    if res.described_assets:
                        merged_assets, added_count = merge_extracted_assets(
                            state.extracted_assets, res.described_assets
                        )
                        state.extracted_assets = merged_assets
                        repository.save(state)
                        st.session_state["assets_flash_success"] = (
                            f"Estrazione completata: {len(res.described_assets)} asset individuati "
                            f"({added_count} nuovi aggiunti alla lista globale)."
                        )
                        st.rerun()
                    elif getattr(res, "failed_chunks", 0) > 0:
                        st.error(
                            f"Errore LLM durante l'estrazione su {res.failed_chunks} segmenti: "
                            f"{getattr(res, 'last_error', 'errore sconosciuto')}"
                        )
                    else:
                        st.warning(
                            "Nessun asset rilevato nei documenti o nel contesto generale."
                        )
                except Exception as exc:
                    logger.error("Errore durante l'estrazione asset: %s", exc)
                    st.error(f"Errore durante l'estrazione: {exc}")

    with col_act2:
        if state.extracted_assets:
            st.download_button(
                label="Esporta Asset JSON",
                data=export_assets_to_json(state.extracted_assets),
                file_name="extracted_assets.json",
                mime="application/json",
                key="export_assets_json_btn",
            )

    with col_act3:
        if state.extracted_assets:
            st.download_button(
                label="Esporta Asset CSV",
                data=export_assets_to_csv(state.extracted_assets),
                file_name="extracted_assets.csv",
                mime="text/csv",
                key="export_assets_csv_btn",
            )

    with col_act4:
        if state.extracted_assets:
            if st.button("Svuota Lista Asset"):
                state.extracted_assets = []
                repository.save(state)
                st.rerun()

    st.divider()

    add_col1, add_col2, add_col3 = st.columns([3, 5, 2])
    with add_col1:
        new_asset_input = st.text_input(
            "Nome Asset:",
            placeholder="Nome asset (es. Domain Controller)",
            label_visibility="collapsed",
            key="manual_new_asset_input",
        )
    with add_col2:
        new_asset_desc = st.text_input(
            "Descrizione Asset:",
            placeholder="Descrizione (opzionale)",
            label_visibility="collapsed",
            key="manual_new_asset_desc",
        )
    with add_col3:
        if st.button("Aggiungi Asset"):
            clean_new = new_asset_input.strip() if new_asset_input else ""
            clean_desc = (
                new_asset_desc.strip()
                if new_asset_desc
                else "Aggiunto manualmente dall'analista."
            )
            if clean_new:
                if clean_new.lower() not in {
                    a.name.lower() for a in state.extracted_assets
                }:
                    state.extracted_assets.append(
                        ExtractedAssetRecord(name=clean_new, description=clean_desc)
                    )
                    repository.save(state)
                    st.rerun()
                else:
                    st.warning("Questo asset è già presente nella lista.")

    if not state.extracted_assets:
        st.info(
            "Nessun asset presente nella lista globale. "
            "Puoi estrarli chiedendolo in chat all'assistente oppure cliccando il pulsante qui sopra."
        )
        return

    st.caption(f"Totale asset censiti: **{len(state.extracted_assets)}**")

    for idx, asset_rec in enumerate(state.extracted_assets):
        row_col1, row_col2 = st.columns([9, 1])
        with row_col1:
            st.markdown(f"**{idx + 1}. `{asset_rec.name}`** — {asset_rec.description}")
        with row_col2:
            if st.button(
                "X", key=f"del_asset_{idx}", help=f"Rimuovi '{asset_rec.name}'"
            ):
                state.extracted_assets.pop(idx)
                repository.save(state)
                st.rerun()
