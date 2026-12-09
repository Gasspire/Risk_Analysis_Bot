import logging
from typing import Tuple

from core.asset_extraction.deduplicator import merge_asset_records
from llm_handler.handlers.base import IntentRequest
from models import SessionStateData
from protocols import AssetExtractionServiceProtocol

logger = logging.getLogger(__name__)


def handle_asset_extract(
    state: SessionStateData,
    asset_extractor: AssetExtractionServiceProtocol,
) -> Tuple[str, SessionStateData]:
    """Extract protectable assets from system documentation and merge them into state without duplicates."""
    selected_mode = getattr(state, "asset_extraction_mode", "contextual")
    has_docs = bool(asset_extractor.list_documents())
    extra_text = "" if has_docs else state.general_context
    try:
        res = asset_extractor.extract_assets_pipeline(
            extra_text=extra_text,
            general_context=state.general_context,
            mode=selected_mode,
        )
    except Exception as exc:
        logger.error("Asset extraction failed: %s", exc)
        return f"An error occurred during asset extraction: {exc}", state

    if res.candidate_terms_count == 0:
        if getattr(res, "failed_chunks", 0) > 0:
            return (
                f"Asset extraction failed: all {res.failed_chunks} document chunk(s) "
                f"encountered LLM errors ({getattr(res, 'last_error', 'unknown error')}).",
                state,
            )
        return (
            "No system documents or general context found to extract assets from. "
            "Please add system description files in `system_documents/` or fill in the General Context.",
            state,
        )

    if not res.final_assets:
        return (
            f"Processed **{res.candidate_terms_count}** candidate terms across **{res.clusters_after_merge}** "
            f"semantic clusters, but no protectable assets were selected.",
            state,
        )

    state.extracted_assets, _ = merge_asset_records(
        state.extracted_assets, res.described_assets
    )

    assets_bullets = "\n".join(
        f"- **{item.name}**: {item.description}" for item in res.described_assets
    )
    extraction_mode = getattr(res, "extraction_mode", selected_mode)
    if extraction_mode == "contextual":
        summary_block = (
            f"**Pipeline Summary (Contextual LLM):**\n"
            f"- **Document Chunks Processed:** {res.clusters_after_merge}\n"
            f"- **Raw Asset Candidates Extracted:** {res.candidate_terms_count}\n"
            f"- **Unique Protectable Assets Identified:** {len(res.described_assets)}\n\n"
        )
    else:
        summary_block = (
            f"**Pipeline Summary (NLP + Clustering):**\n"
            f"- **Candidate Nouns (spaCy):** {res.candidate_terms_count}\n"
            f"- **Optimal K-Means Clusters:** {res.optimal_k} *(Silhouette Score: {res.best_silhouette_score:.3f})*\n"
            f"- **Clusters after Cohesion & Merge:** {res.clusters_after_merge} *(Selected by LLM: {len(res.selected_clusters)})*\n"
            f"- **Unique Protectable Assets Identified:** {len(res.described_assets)}\n\n"
        )

    report = (
        f"### Asset Extraction Completed\n\n"
        f"{summary_block}"
        f"---\n\n"
        f"**Extracted Assets:**\n"
        f"{assets_bullets}"
    )
    return report, state


class AssetExtractHandler:
    """IntentHandler adapter for system asset extraction."""

    def __init__(self, asset_extractor: AssetExtractionServiceProtocol) -> None:
        self.asset_extractor = asset_extractor

    def handle(self, request: IntentRequest) -> Tuple[str, SessionStateData]:
        return handle_asset_extract(
            state=request.state,
            asset_extractor=self.asset_extractor,
        )
