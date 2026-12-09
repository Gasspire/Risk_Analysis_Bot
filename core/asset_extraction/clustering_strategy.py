"""Coordinating strategy for hybrid spaCy + Spherical K-Means + LLM asset extraction."""

from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from core.asset_extraction import AssetExtractionPipelineResult, SemanticCluster
from core.asset_extraction.clusterer import SphericalSemanticClusterer
from core.asset_extraction.deduplicator import AssetDeduplicator
from core.asset_extraction.describer import AssetDescriptionGenerator
from core.asset_extraction.noun_extractor import SpacyNounExtractor
from models import ClusterAssetEvaluation, ExtractedAssetRecord
from protocols import LLMChainFactoryProtocol


class ClusteringAssetStrategy:
    """Pipeline ibrida spaCy + Spherical K-Means + filtro coesione + selezione/descrizione LLM."""

    def __init__(
        self,
        chain_factory: LLMChainFactoryProtocol,
        nlp_loader: Callable[[], Any],
        compute_embeddings_fn: Callable[[List[str]], np.ndarray],
        deduplicator: AssetDeduplicator,
    ):
        self.chain_factory = chain_factory
        self.nlp_loader = nlp_loader
        self.compute_embeddings_fn = compute_embeddings_fn
        self.deduplicator = deduplicator
        self.noun_extractor = SpacyNounExtractor(nlp_loader=nlp_loader)
        self.clusterer = SphericalSemanticClusterer()
        self.describer = AssetDescriptionGenerator(chain_factory=chain_factory)

    def extract_candidate_nouns(
        self, text: str, include_noun_chunks: bool = True, min_length: int = 2
    ) -> List[str]:
        return self.noun_extractor.extract_candidate_nouns(
            text=text, include_noun_chunks=include_noun_chunks, min_length=min_length
        )

    @staticmethod
    def _spherical_kmeans(
        embeddings: np.ndarray,
        n_clusters: int,
        n_init: int = 10,
        max_iter: int = 100,
        random_state: int = 42,
    ) -> np.ndarray:
        return SphericalSemanticClusterer.spherical_kmeans(
            embeddings=embeddings,
            n_clusters=n_clusters,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        )

    def cluster_kmeans_optimal(
        self,
        terms: List[str],
        embeddings: np.ndarray,
        k_min: int = 2,
        k_max: Optional[int] = None,
        silhouette_threshold: Optional[float] = 0.22,
        random_state: int = 42,
    ) -> Tuple[List[SemanticCluster], float]:
        return self.clusterer.cluster_kmeans_optimal(
            terms=terms,
            embeddings=embeddings,
            k_min=k_min,
            k_max=k_max,
            silhouette_threshold=silhouette_threshold,
            random_state=random_state,
        )

    @staticmethod
    def _compute_internal_cohesion(embeddings: np.ndarray) -> float:
        return SphericalSemanticClusterer.compute_internal_cohesion(embeddings)

    def filter_clusters_by_cohesion(
        self,
        clusters: List[SemanticCluster],
        min_cohesion: float = 0.48,
        min_cluster_size: int = 2,
    ) -> List[SemanticCluster]:
        return self.clusterer.filter_clusters_by_cohesion(
            clusters=clusters,
            min_cohesion=min_cohesion,
            min_cluster_size=min_cluster_size,
        )

    def merge_similar_clusters(
        self,
        clusters: List[SemanticCluster],
        max_centroid_similarity: float = 0.86,
        max_merged_terms: int = 35,
    ) -> List[SemanticCluster]:
        return self.clusterer.merge_similar_clusters(
            clusters=clusters,
            max_centroid_similarity=max_centroid_similarity,
            max_merged_terms=max_merged_terms,
        )

    def select_asset_clusters_with_llm(
        self,
        clusters: List[SemanticCluster],
        general_context: str = "",
        clusters_batch_size: int = 8,
    ) -> Tuple[List[str], List[ClusterAssetEvaluation]]:
        return self.describer.select_asset_clusters_with_llm(
            clusters=clusters,
            general_context=general_context,
            clusters_batch_size=clusters_batch_size,
        )

    @staticmethod
    def _extract_relevant_snippets(
        full_text: str, batch_assets: List[str], max_chars: int = 6000
    ) -> str:
        return AssetDescriptionGenerator.extract_relevant_snippets(
            full_text=full_text, batch_assets=batch_assets, max_chars=max_chars
        )

    def generate_asset_descriptions(
        self,
        assets: List[str],
        full_text: str,
        general_context: str = "",
        batch_size: int = 15,
    ) -> List[ExtractedAssetRecord]:
        return self.describer.generate_asset_descriptions(
            assets=assets,
            full_text=full_text,
            general_context=general_context,
            batch_size=batch_size,
        )

    def extract(
        self,
        full_text: str,
        general_context: str = "",
        k_min: int = 2,
        k_max: Optional[int] = None,
        silhouette_threshold: Optional[float] = 0.22,
        min_cohesion: float = 0.48,
        max_centroid_similarity: float = 0.86,
        dedup_similarity_threshold: float = 0.86,
        **_unused: Any,
    ) -> AssetExtractionPipelineResult:
        """Run the full asset extraction pipeline based on semantic clustering."""
        result = AssetExtractionPipelineResult(extraction_mode="clustering")
        if not full_text or not full_text.strip():
            return result

        candidate_terms = self.extract_candidate_nouns(full_text)
        result.candidate_terms_count = len(candidate_terms)
        if not candidate_terms:
            return result

        embeddings = self.compute_embeddings_fn(candidate_terms)
        clusters, best_sil = self.cluster_kmeans_optimal(
            terms=candidate_terms,
            embeddings=embeddings,
            k_min=k_min,
            k_max=k_max,
            silhouette_threshold=silhouette_threshold,
        )
        result.optimal_k = len(clusters)
        result.best_silhouette_score = best_sil

        cohesive_clusters = self.filter_clusters_by_cohesion(
            clusters=clusters, min_cohesion=min_cohesion
        )
        if not cohesive_clusters and clusters:
            cohesive_clusters = clusters
        result.clusters_after_cohesion = len(cohesive_clusters)

        merged_clusters = self.merge_similar_clusters(
            clusters=cohesive_clusters, max_centroid_similarity=max_centroid_similarity
        )
        result.clusters_after_merge = len(merged_clusters)

        raw_assets, selected_evals = self.select_asset_clusters_with_llm(
            clusters=merged_clusters, general_context=general_context
        )
        result.selected_clusters = selected_evals

        result.final_assets = self.deduplicator.deduplicate_names(
            assets=raw_assets, semantic_threshold=dedup_similarity_threshold
        )
        result.described_assets = self.generate_asset_descriptions(
            assets=result.final_assets,
            full_text=full_text,
            general_context=general_context,
        )
        return result
