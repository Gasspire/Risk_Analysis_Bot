import logging
from typing import Any, List, Optional, cast

from langchain_text_splitters import RecursiveCharacterTextSplitter

import prompt
from core.asset_extraction import AssetExtractionPipelineResult
from core.asset_extraction.deduplicator import AssetDeduplicator
from core.llm_utils import invoke_with_retry
from models import AssetDescriptionsOutput, ExtractedAssetRecord
from protocols import LLMChainFactoryProtocol

logger = logging.getLogger(__name__)


class ContextualAssetStrategy:
    """Contextual extraction strategy directly over document chunks via structured LLM."""

    def __init__(
        self,
        chain_factory: LLMChainFactoryProtocol,
        deduplicator: AssetDeduplicator,
        chunk_size: int = 2500,
        chunk_overlap: int = 300,
        max_retries: int = 2,
    ):
        self.chain_factory = chain_factory
        self.deduplicator = deduplicator
        self.max_retries = max(1, max_retries)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def _build_chain(self) -> Any:
        return self.chain_factory.get_contextual_asset_extraction_chain()

    def extract(
        self,
        full_text: str,
        general_context: str = "",
        dedup_similarity_threshold: float = 0.86,
        **_unused: Any,
    ) -> AssetExtractionPipelineResult:
        """Estrae asset proteggibili e relative descrizioni direttamente dai chunk del testo."""
        result = AssetExtractionPipelineResult(extraction_mode="contextual")
        if not full_text or not full_text.strip():
            return result

        chunks = [c.strip() for c in self.splitter.split_text(full_text) if c.strip()]
        if not chunks:
            return result

        chain = self._build_chain()
        raw_extracted_records: List[ExtractedAssetRecord] = []

        for idx, chunk in enumerate(chunks):
            response: Optional[AssetDescriptionsOutput] = None
            try:
                response = cast(
                    Optional[AssetDescriptionsOutput],
                    invoke_with_retry(
                        chain=chain,
                        payload={
                            "general_context": prompt.sanitize_xml_content(
                                general_context or "None provided."
                            ),
                            "document_context": prompt.sanitize_xml_content(chunk),
                        },
                        max_retries=self.max_retries,
                        retry_wait_seconds=0.5,
                    ),
                )
            except Exception as exc:
                result.failed_chunks += 1
                result.last_error = str(exc)
                logger.warning(
                    "LLM error during contextual extraction on chunk %d/%d: %s",
                    idx + 1,
                    len(chunks),
                    exc,
                )
                continue

            if response and response.assets:
                raw_extracted_records.extend(response.assets)

        deduped_records = self.deduplicator.deduplicate_records(
            raw_extracted_records,
            semantic_threshold=dedup_similarity_threshold,
            use_spacy=False,
        )

        result.candidate_terms_count = len(raw_extracted_records)
        result.clusters_after_merge = len(chunks)
        result.described_assets = deduped_records
        result.final_assets = [rec.name for rec in deduped_records]
        return result
