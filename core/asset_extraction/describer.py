"""LLM-based cluster asset selection and contextual asset description generation."""

import logging
import re
from typing import Dict, List, Optional, Tuple, cast

import prompt
from core.asset_extraction import SemanticCluster
from core.llm_utils import invoke_with_retry
from core.schemas import (
    AssetDescriptionsOutput,
    AssetExtractionOutput,
    ClusterAssetEvaluation,
)
from models import ExtractedAssetRecord
from protocols import LLMChainFactoryProtocol

logger = logging.getLogger(__name__)


class AssetDescriptionGenerator:
    """Select clusters containing protectable assets and generate their descriptions via LLM."""

    def __init__(
        self,
        chain_factory: LLMChainFactoryProtocol,
        max_retries: int = 2,
        retry_wait_seconds: float = 0.5,
    ) -> None:
        self.chain_factory = chain_factory
        self.max_retries = max_retries
        self.retry_wait_seconds = retry_wait_seconds

    def select_asset_clusters_with_llm(
        self,
        clusters: List[SemanticCluster],
        general_context: str = "",
        clusters_batch_size: int = 8,
    ) -> Tuple[List[str], List[ClusterAssetEvaluation]]:
        """Send semantic clusters to the LLM in batches to select protectable asset clusters."""
        if not clusters:
            return [], []

        chain = self.chain_factory.get_asset_extraction_chain()
        raw_assets: List[str] = []
        selected_evals: List[ClusterAssetEvaluation] = []

        for i in range(0, len(clusters), clusters_batch_size):
            batch = clusters[i : i + clusters_batch_size]
            clusters_text = "\n".join(
                f"Cluster {c.cluster_id}: [{', '.join(c.terms)}]" for c in batch
            )
            try:
                res = cast(
                    Optional[AssetExtractionOutput],
                    invoke_with_retry(
                        chain=chain,
                        payload={
                            "general_context": prompt.sanitize_xml_content(
                                general_context or "None provided."
                            ),
                            "clusters_text": prompt.sanitize_xml_content(clusters_text),
                        },
                        max_retries=self.max_retries,
                        retry_wait_seconds=self.retry_wait_seconds,
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "LLM error on cluster batch %d..%d: %s",
                    i,
                    i + len(batch) - 1,
                    exc,
                )
                continue

            if res and res.clusters_evaluation:
                for ev in res.clusters_evaluation:
                    if ev.contains_protectable_assets and ev.extracted_assets:
                        selected_evals.append(ev)
                        raw_assets.extend(ev.extracted_assets)

        return raw_assets, selected_evals

    @staticmethod
    def extract_relevant_snippets(
        full_text: str, batch_assets: List[str], max_chars: int = 6000
    ) -> str:
        """Extract the most relevant paragraphs from full_text for the given asset batch."""
        if not full_text:
            return "No document text provided."

        paragraphs = [p.strip() for p in re.split(r"\n+", full_text) if p.strip()]
        keywords: set[str] = set()
        for asset in batch_assets:
            lowered = asset.lower()
            keywords.add(lowered)
            keywords.update(w for w in lowered.split() if len(w) > 3)

        scored = sorted(
            (
                (sum(1 for kw in keywords if kw in p.lower()), p)
                for p in paragraphs
                if any(kw in p.lower() for kw in keywords)
            ),
            key=lambda item: item[0],
            reverse=True,
        )

        selected: List[str] = []
        total_len = 0
        for _, paragraph in scored:
            if total_len + len(paragraph) > max_chars:
                continue
            selected.append(paragraph)
            total_len += len(paragraph)

        if not selected and scored:
            return scored[0][1][:max_chars]

        return "\n".join(selected) if selected else full_text[:max_chars]

    def generate_asset_descriptions(
        self,
        assets: List[str],
        full_text: str,
        general_context: str = "",
        batch_size: int = 15,
    ) -> List[ExtractedAssetRecord]:
        """Generate a concise 1-2 sentence description for each asset from system documents."""
        if not assets:
            return []

        chain = self.chain_factory.get_asset_description_chain()
        described_map: Dict[str, str] = {}

        for i in range(0, len(assets), batch_size):
            batch = assets[i : i + batch_size]
            snippets = self.extract_relevant_snippets(full_text, batch)
            assets_list_str = "\n".join(f"- {a}" for a in batch)
            try:
                res = cast(
                    Optional[AssetDescriptionsOutput],
                    invoke_with_retry(
                        chain=chain,
                        payload={
                            "general_context": prompt.sanitize_xml_content(
                                general_context or "None provided."
                            ),
                            "document_context": prompt.sanitize_xml_content(snippets),
                            "assets_list": prompt.sanitize_xml_content(assets_list_str),
                        },
                        max_retries=self.max_retries,
                        retry_wait_seconds=self.retry_wait_seconds,
                    ),
                )
                if res and res.assets:
                    for item in res.assets:
                        if item.name and item.description:
                            described_map[item.name.strip().lower()] = (
                                item.description.strip()
                            )
            except Exception as exc:
                logger.warning(
                    "Error generating descriptions for batch %d..%d: %s",
                    i,
                    i + len(batch) - 1,
                    exc,
                )

        records: List[ExtractedAssetRecord] = []
        for asset_name in assets:
            asset_lower = asset_name.lower()
            desc = described_map.get(asset_lower)
            if not desc:
                desc = next(
                    (
                        v
                        for k, v in described_map.items()
                        if len(k) >= 4
                        and len(asset_lower) >= 4
                        and (asset_lower in k or k in asset_lower)
                        and min(len(k), len(asset_lower))
                        / max(len(k), len(asset_lower))
                        >= 0.5
                    ),
                    "Asset identified within the system architecture documentation.",
                )
            records.append(ExtractedAssetRecord(name=asset_name, description=desc))
        return records
