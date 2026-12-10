import logging
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import spacy
from langchain_ollama import OllamaEmbeddings
from sklearn.preprocessing import normalize
from spacy.language import Language

from config import ASSET_DOCS_DIR, BASE_URL, EMBEDDING_MODEL, LLM_REQUEST_TIMEOUT
from core.asset_extraction import (
    AssetDeduplicator,
    AssetExtractionPipelineResult,
    AssetExtractionStrategy,
    ClusteringAssetStrategy,
    ContextualAssetStrategy,
    SemanticCluster,
    SystemDocumentStore,
)
from core.llm_chains import LLMChainFactory
from models import ClusterAssetEvaluation, ExtractedAssetRecord
from protocols import LLMChainFactoryProtocol

logger = logging.getLogger(__name__)

__all__ = [
    "SemanticCluster",
    "AssetExtractionPipelineResult",
    "AssetExtractor",
]


class AssetExtractor:
    """
    Backward-compatible facade for the system document asset extraction pipeline.
    Supports both the hybrid clustering strategy (`clustering`) and contextual LLM extraction (`contextual`).
    """

    VALID_MODES = ("clustering", "contextual")
    _SHARED_NLP_CACHE: Dict[str, Language] = {}
    _SHARED_NLP_LOCK = threading.RLock()

    def __init__(
        self,
        chain_factory: Optional[LLMChainFactoryProtocol] = None,
        docs_dir: str = ASSET_DOCS_DIR,
        spacy_model: str = "en_core_web_sm",
        embedding_model: str = EMBEDDING_MODEL,
        base_url: str = BASE_URL,
        default_mode: str = "clustering",
        request_timeout: float = LLM_REQUEST_TIMEOUT,
        workspace_id: Optional[str] = None,
    ):
        self.chain_factory = chain_factory or LLMChainFactory(
            base_url=base_url, request_timeout=request_timeout
        )
        self.docs_dir = docs_dir
        self.workspace_id = workspace_id
        self.spacy_model = spacy_model
        self._nlp: Optional[Language] = None
        self._nlp_lock = threading.RLock()
        self.request_timeout = request_timeout
        self.embedder = OllamaEmbeddings(
            model=embedding_model,
            base_url=base_url,
            client_kwargs={"timeout": request_timeout},
        )
        self.default_mode = default_mode

        self.document_store = SystemDocumentStore(
            docs_dir=self.docs_dir, workspace_id=workspace_id
        )
        self.deduplicator = AssetDeduplicator(
            compute_embeddings_fn=self.compute_embeddings,
            nlp_loader=self._get_nlp,
        )
        self.clustering_strategy = ClusteringAssetStrategy(
            chain_factory=self.chain_factory,
            nlp_loader=self._get_nlp,
            compute_embeddings_fn=self.compute_embeddings,
            deduplicator=self.deduplicator,
        )
        self.contextual_strategy = ContextualAssetStrategy(
            chain_factory=self.chain_factory,
            deduplicator=self.deduplicator,
        )
        self.strategies: Dict[str, AssetExtractionStrategy] = {
            "clustering": self.clustering_strategy,
            "contextual": self.contextual_strategy,
        }

    def _get_nlp(self) -> Language:
        """Lazily load the configured spaCy model and share it across workspaces."""
        with self._nlp_lock:
            if self._nlp is not None:
                return self._nlp
            with AssetExtractor._SHARED_NLP_LOCK:
                cached = AssetExtractor._SHARED_NLP_CACHE.get(self.spacy_model)
                if cached is None:
                    try:
                        cached = spacy.load(self.spacy_model)
                    except OSError as exc:
                        raise RuntimeError(
                            f"spaCy model '{self.spacy_model}' not found. "
                            f"Run: python -m spacy download {self.spacy_model}"
                        ) from exc
                    AssetExtractor._SHARED_NLP_CACHE[self.spacy_model] = cached
                self._nlp = cached
                return self._nlp

    def save_uploaded_documents(self, text_sources: List[Dict[str, str]]) -> int:
        """Save uploaded documents into the system documents directory."""
        return self.document_store.save_uploaded_documents(text_sources)

    def list_documents(self) -> List[str]:
        """Return the sorted list of .txt/.md files in docs_dir."""
        return self.document_store.list_documents()

    def delete_document(self, filename: str) -> bool:
        """Elimina un documento esistente in docs_dir in modo sicuro."""
        return self.document_store.delete_document(filename)

    def load_documents_text(self, extra_text: str = "") -> str:
        """Legge i file in docs_dir e li concatena con eventuale testo aggiuntivo."""
        return self.document_store.load_documents_text(extra_text=extra_text)

    def extract_candidate_nouns(
        self,
        text: str,
        include_noun_chunks: bool = True,
        min_length: int = 2,
    ) -> List[str]:
        """Estrae sostantivi e sintagmi nominali candidati tramite spaCy."""
        return self.clustering_strategy.extract_candidate_nouns(
            text=text,
            include_noun_chunks=include_noun_chunks,
            min_length=min_length,
        )

    def compute_embeddings(self, terms: List[str], batch_size: int = 64) -> np.ndarray:
        """Converte i termini in vettori di embedding normalizzati L2 a blocchi."""
        if not terms:
            return np.empty((0, 0), dtype=np.float32)

        all_vectors: List[List[float]] = []
        for i in range(0, len(terms), batch_size):
            batch = terms[i : i + batch_size]
            all_vectors.extend(self.embedder.embed_documents(batch))

        matrix = np.asarray(all_vectors, dtype=np.float32)
        return normalize(matrix, norm="l2", axis=1)

    @staticmethod
    def _spherical_kmeans(
        embeddings: np.ndarray,
        n_clusters: int,
        n_init: int = 10,
        max_iter: int = 100,
        random_state: int = 42,
    ) -> np.ndarray:
        return ClusteringAssetStrategy._spherical_kmeans(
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
        """Applica Spherical K-Means selezionando k ottimale tramite Silhouette Score."""
        return self.clustering_strategy.cluster_kmeans_optimal(
            terms=terms,
            embeddings=embeddings,
            k_min=k_min,
            k_max=k_max,
            silhouette_threshold=silhouette_threshold,
            random_state=random_state,
        )

    @staticmethod
    def _compute_internal_cohesion(embeddings: np.ndarray) -> float:
        return ClusteringAssetStrategy._compute_internal_cohesion(embeddings)

    def filter_clusters_by_cohesion(
        self,
        clusters: List[SemanticCluster],
        min_cohesion: float = 0.48,
        min_cluster_size: int = 2,
    ) -> List[SemanticCluster]:
        """Filtra i cluster per coesione interna riassorbendo eventuali singleton affini."""
        return self.clustering_strategy.filter_clusters_by_cohesion(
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
        """Fonde i cluster con centroidi oltre la soglia di cosine similarity."""
        return self.clustering_strategy.merge_similar_clusters(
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
        """Invia i cluster all'LLM per selezionare gli asset proteggibili."""
        return self.clustering_strategy.select_asset_clusters_with_llm(
            clusters=clusters,
            general_context=general_context,
            clusters_batch_size=clusters_batch_size,
        )

    def deduplicate_assets(
        self,
        assets: List[str],
        semantic_threshold: float = 0.88,
    ) -> List[str]:
        """Rimuove duplicati lessicali e semantici dalla lista di nomi di asset."""
        return self.deduplicator.deduplicate_names(
            assets=assets,
            semantic_threshold=semantic_threshold,
            use_spacy=True,
        )

    @staticmethod
    def _extract_relevant_snippets(
        full_text: str,
        batch_assets: List[str],
        max_chars: int = 6000,
    ) -> str:
        return ClusteringAssetStrategy._extract_relevant_snippets(
            full_text=full_text,
            batch_assets=batch_assets,
            max_chars=max_chars,
        )

    def generate_asset_descriptions(
        self,
        assets: List[str],
        full_text: str,
        general_context: str = "",
        batch_size: int = 15,
    ) -> List[ExtractedAssetRecord]:
        """Genera descrizioni concise e contestualizzate per ciascun asset estratto."""
        return self.clustering_strategy.generate_asset_descriptions(
            assets=assets,
            full_text=full_text,
            general_context=general_context,
            batch_size=batch_size,
        )

    def extract_assets_pipeline(
        self,
        extra_text: str = "",
        general_context: str = "",
        k_min: int = 2,
        k_max: Optional[int] = None,
        silhouette_threshold: Optional[float] = 0.22,
        min_cohesion: float = 0.48,
        max_centroid_similarity: float = 0.86,
        dedup_similarity_threshold: float = 0.86,
        mode: Optional[str] = None,
    ) -> AssetExtractionPipelineResult:
        """
        Run the asset extraction pipeline using the selected strategy:
        - `clustering` (default): hybrid spaCy + Spherical K-Means + LLM pipeline
        - `contextual`: direct contextual LLM extraction over document chunks
        """
        selected_mode = (mode or self.default_mode).lower()
        strategy = self.strategies.get(selected_mode)
        if strategy is None:
            raise ValueError(
                f"Invalid extraction mode: '{selected_mode}'. "
                f"Allowed values: {', '.join(self.strategies.keys())}."
            )

        full_text = self.load_documents_text(extra_text=extra_text)
        if not full_text:
            return AssetExtractionPipelineResult(extraction_mode=selected_mode)

        return strategy.extract(
            full_text=full_text,
            general_context=general_context,
            k_min=k_min,
            k_max=k_max,
            silhouette_threshold=silhouette_threshold,
            min_cohesion=min_cohesion,
            max_centroid_similarity=max_centroid_similarity,
            dedup_similarity_threshold=dedup_similarity_threshold,
        )
