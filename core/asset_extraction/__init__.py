from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from models import ClusterAssetEvaluation, ExtractedAssetRecord


@dataclass
class SemanticCluster:
    """Rappresenta un cluster semantico di termini candidati con embedding e centroide L2."""

    cluster_id: int
    terms: List[str]
    embeddings: np.ndarray
    centroid: np.ndarray
    cohesion_score: float = 1.0


@dataclass
class AssetExtractionPipelineResult:
    """Risultati completi e metriche intermedie della pipeline di estrazione asset."""

    candidate_terms_count: int = 0
    optimal_k: int = 0
    best_silhouette_score: float = 0.0
    clusters_after_cohesion: int = 0
    clusters_after_merge: int = 0
    selected_clusters: List[ClusterAssetEvaluation] = field(default_factory=list)
    final_assets: List[str] = field(default_factory=list)
    described_assets: List[ExtractedAssetRecord] = field(default_factory=list)
    extraction_mode: str = "clustering"
    failed_chunks: int = 0
    last_error: Optional[str] = None


from core.asset_extraction.clustering_strategy import (
    ClusteringAssetStrategy,
)  # noqa: E402
from core.asset_extraction.contextual_strategy import (
    ContextualAssetStrategy,
)  # noqa: E402
from core.asset_extraction.deduplicator import AssetDeduplicator  # noqa: E402
from core.asset_extraction.document_store import SystemDocumentStore  # noqa: E402

__all__ = [
    "SemanticCluster",
    "AssetExtractionPipelineResult",
    "SystemDocumentStore",
    "AssetDeduplicator",
    "ContextualAssetStrategy",
    "ClusteringAssetStrategy",
]
