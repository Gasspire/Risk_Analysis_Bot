import logging
from typing import Any, List, Optional, cast

from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

import prompt
from core.asset_extraction import AssetExtractionPipelineResult
from core.asset_extraction.deduplicator import AssetDeduplicator
from core.llm_chains import LLMChainFactory
from models import AssetDescriptionsOutput, ExtractedAssetRecord

logger = logging.getLogger(__name__)

_FALLBACK_SYSTEM_PROMPT = """You are a cybersecurity and system architecture analyst.
Analyze the provided document excerpt in any language (Italian, English, or multilingual)
and identify ALL concrete protectable assets:
- IT/OT/IoT hardware and network appliances (servers, workstations, PLCs, sensors, firewalls, routers, gateways)
- Software, cloud platforms, APIs, and databases
- Sensitive data, records, cryptographic keys, and credentials
- Critical physical facilities and network segments (data centers, server rooms, VLANs, DMZ)

Discard abstract concepts, policies, regulations, generic verbs, and vague single words.
For each identified asset, return its canonical name (in the document language) and a concise
1-2 sentence description strictly grounded in the excerpt."""

_FALLBACK_HUMAN_PROMPT = """GENERAL SYSTEM CONTEXT:
<general_context>
{general_context}
</general_context>

DOCUMENT EXCERPT TO ANALYZE:
<document_context>
{document_context}
</document_context>"""


class ContextualAssetStrategy:
    """Strategia di estrazione contestuale multilingua direttamente sui chunk via LLM strutturato."""

    def __init__(
        self,
        chain_factory: LLMChainFactory,
        deduplicator: AssetDeduplicator,
        chunk_size: int = 2500,
        chunk_overlap: int = 300,
    ):
        self.chain_factory = chain_factory
        self.deduplicator = deduplicator
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def _build_chain(self) -> Any:
        system_prompt = (
            getattr(prompt, "CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT", None)
            or _FALLBACK_SYSTEM_PROMPT
        )
        human_prompt = (
            getattr(prompt, "HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION", None)
            or _FALLBACK_HUMAN_PROMPT
        )
        tmpl = ChatPromptTemplate.from_messages(
            [("system", system_prompt), ("human", human_prompt)]
        )
        if "{contextual_asset_examples}" in system_prompt:
            examples = getattr(prompt, "CONTEXTUAL_ASSET_EXAMPLES", "")
            tmpl = tmpl.partial(contextual_asset_examples=examples)

        llm = self.chain_factory.get_llm(num_predict=2048, temperature=0.0, seed=42)
        return tmpl | llm.with_structured_output(AssetDescriptionsOutput)

    def extract(
        self,
        full_text: str,
        general_context: str = "",
        dedup_similarity_threshold: float = 0.86,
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
            try:
                response = cast(
                    Optional[AssetDescriptionsOutput],
                    chain.invoke(
                        {
                            "general_context": general_context or "None provided.",
                            "document_context": chunk,
                        }
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "Errore LLM nell'estrazione contestuale sul chunk %d/%d: %s",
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
