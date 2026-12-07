import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from core.asset_extraction import AssetExtractionPipelineResult, SemanticCluster
from core.asset_extraction.deduplicator import AssetDeduplicator
from core.llm_chains import LLMChainFactory
from models import (
    AssetDescriptionsOutput,
    AssetExtractionOutput,
    ClusterAssetEvaluation,
    ExtractedAssetRecord,
)

logger = logging.getLogger(__name__)

_VERB_FALSE_POSITIVES = {
    "hosts",
    "provides",
    "ensures",
    "maintains",
    "includes",
    "supports",
    "enables",
    "allows",
    "leverages",
    "forms",
    "acts",
}


class ClusteringAssetStrategy:
    """Pipeline ibrida spaCy + Spherical K-Means + filtro coesione + selezione/descrizione LLM."""

    def __init__(
        self,
        chain_factory: LLMChainFactory,
        nlp_loader: Callable[[], Any],
        compute_embeddings_fn: Callable[[List[str]], np.ndarray],
        deduplicator: AssetDeduplicator,
    ):
        self.chain_factory = chain_factory
        self.nlp_loader = nlp_loader
        self.compute_embeddings_fn = compute_embeddings_fn
        self.deduplicator = deduplicator

    @staticmethod
    def _is_uppercase_acronym(token: Any) -> bool:
        raw = token.text.strip()
        return raw.isupper() and raw.isalpha() and len(raw) >= 2

    @classmethod
    def _clean_lemma(cls, token: Any) -> str:
        raw_text = token.text.strip()
        if cls._is_uppercase_acronym(token):
            return raw_text.lower()
        raw_lower = raw_text.lower()
        lemma = token.lemma_.strip().lower()
        if raw_lower == "data" or lemma == "datum":
            return "data"
        return lemma

    @staticmethod
    def _split_chunk_subphrases(chunk: Any, doc: Any) -> List[List[Any]]:
        """Separa parti tra parentesi e delimitatori (/ - – —) all'interno di un noun chunk."""
        outer_tokens: List[Any] = []
        inner_groups: List[List[Any]] = []
        current_inner: List[Any] = []
        in_parens = False

        for token in chunk:
            if token.text in ("(", "[", "{"):
                in_parens = True
                current_inner = []
                continue
            if token.text in (")", "]", "}"):
                in_parens = False
                if current_inner:
                    inner_groups.append(current_inner)
                    current_inner = []
                continue
            (current_inner if in_parens else outer_tokens).append(token)

        if current_inner:
            inner_groups.append(current_inner)

        sub_phrases: List[List[Any]] = []
        for group in [outer_tokens] + inner_groups:
            current_sub: List[Any] = []
            for token in group:
                is_sep = token.text in ("/", "–", "—") or (
                    token.text == "-"
                    and (
                        token.whitespace_
                        or (token.i > 0 and doc[token.i - 1].whitespace_)
                    )
                )
                if is_sep:
                    if current_sub:
                        sub_phrases.append(current_sub)
                        current_sub = []
                else:
                    current_sub.append(token)
            if current_sub:
                sub_phrases.append(current_sub)
        return sub_phrases

    def extract_candidate_nouns(
        self, text: str, include_noun_chunks: bool = True, min_length: int = 2
    ) -> List[str]:
        """Estrae sostantivi e sintagmi nominali lemmatizzati dal testo tramite spaCy."""
        if not text or not text.strip():
            return []

        doc = self.nlp_loader()(text)
        candidates: List[str] = []
        seen: set[str] = set()

        def _add_candidate(raw_term: str) -> None:
            cleaned = (
                re.sub(r"\s+", " ", raw_term).strip(" -_.,;:!?()[]{}\"'/\\").lower()
            )
            if (
                len(cleaned) >= min_length
                and not cleaned.isdigit()
                and cleaned not in seen
            ):
                seen.add(cleaned)
                candidates.append(cleaned)

        chunk_words: set[str] = set()
        if include_noun_chunks:
            for chunk in doc.noun_chunks:
                for sub_tokens in self._split_chunk_subphrases(chunk, doc):
                    raw_tokens = [
                        t
                        for t in sub_tokens
                        if t.pos_ in ("NOUN", "PROPN", "ADJ")
                        and (not t.is_stop or self._is_uppercase_acronym(t))
                        and not t.is_punct
                        and not t.is_space
                        and not t.like_num
                    ]
                    if len(raw_tokens) >= 2 and (
                        (
                            raw_tokens[0].tag_ == "NNS"
                            and not self._is_uppercase_acronym(raw_tokens[0])
                        )
                        or raw_tokens[0].text.lower() in _VERB_FALSE_POSITIVES
                    ):
                        raw_tokens = raw_tokens[1:]

                    content_tokens = [self._clean_lemma(t) for t in raw_tokens]
                    if (
                        2 <= len(content_tokens) <= 4
                        and raw_tokens
                        and raw_tokens[-1].pos_ in ("NOUN", "PROPN")
                    ):
                        _add_candidate(" ".join(content_tokens))
                        chunk_words.update(content_tokens)

        for token in doc:
            if (
                token.pos_ in ("NOUN", "PROPN")
                and (not token.is_stop or self._is_uppercase_acronym(token))
                and not token.is_punct
                and not token.is_space
                and not token.like_num
                and token.text.lower() not in _VERB_FALSE_POSITIVES
            ):
                lemma = self._clean_lemma(token)
                if (
                    len(lemma) <= 3
                    and lemma in chunk_words
                    and not self._is_uppercase_acronym(token)
                ):
                    continue
                _add_candidate(lemma)

        return candidates

    @staticmethod
    def _spherical_kmeans(
        embeddings: np.ndarray,
        n_clusters: int,
        n_init: int = 10,
        max_iter: int = 100,
        random_state: int = 42,
    ) -> np.ndarray:
        """Esegue Spherical K-Means (basato su cosine similarity) su vettori normalizzati L2."""
        n_samples = embeddings.shape[0]
        best_inertia = float("inf")
        best_labels: Optional[np.ndarray] = None

        for run_idx in range(n_init):
            centroids, _ = kmeans_plusplus(
                embeddings, n_clusters=n_clusters, random_state=random_state + run_idx
            )
            centroids = normalize(centroids, norm="l2", axis=1)
            labels = np.full(n_samples, -1, dtype=np.int32)

            for _ in range(max_iter):
                sim_matrix = embeddings @ centroids.T
                new_labels = np.argmax(sim_matrix, axis=1).astype(np.int32)
                if np.array_equal(new_labels, labels):
                    break
                labels = new_labels

                max_sims = np.max(sim_matrix, axis=1)
                sorted_farthest = np.argsort(max_sims)
                reassigned_indices: set[int] = set()

                for cid in range(n_clusters):
                    mask = labels == cid
                    if np.any(mask):
                        centroids[cid] = normalize(
                            embeddings[mask].mean(axis=0, keepdims=True), norm="l2"
                        )[0]
                    else:
                        farthest_idx = int(sorted_farthest[0])
                        for cand_idx in sorted_farthest:
                            idx_int = int(cand_idx)
                            if idx_int not in reassigned_indices:
                                farthest_idx = idx_int
                                break
                        reassigned_indices.add(farthest_idx)
                        centroids[cid] = embeddings[farthest_idx]

            cosine_inertia = float(
                np.sum(1.0 - np.max(embeddings @ centroids.T, axis=1))
            )
            if cosine_inertia < best_inertia or best_labels is None:
                best_inertia = cosine_inertia
                best_labels = labels.copy()

        if best_labels is None:
            raise RuntimeError("Spherical K-Means failed to produce labels.")
        return best_labels

    def cluster_kmeans_optimal(
        self,
        terms: List[str],
        embeddings: np.ndarray,
        k_min: int = 2,
        k_max: Optional[int] = None,
        silhouette_threshold: Optional[float] = 0.22,
        random_state: int = 42,
    ) -> Tuple[List[SemanticCluster], float]:
        """Seleziona il numero ottimale di cluster k tramite Spherical K-Means e Silhouette Score."""
        n_samples = len(terms)
        if n_samples == 0 or embeddings.size == 0:
            return [], 0.0

        if n_samples < 3:
            centroid = normalize(embeddings.mean(axis=0, keepdims=True), norm="l2")[0]
            return [SemanticCluster(0, list(terms), embeddings, centroid)], 1.0

        adaptive_k_min = max(k_min, min(10, n_samples // 30))
        if k_max is None:
            k_max = min(30, max(adaptive_k_min + 1, n_samples // 15))
        k_max = min(k_max, n_samples - 1)
        effective_k_min = max(2, min(adaptive_k_min, k_max))

        best_k, best_score = effective_k_min, -1.0
        best_labels: Optional[np.ndarray] = None

        for k in range(effective_k_min, k_max + 1):
            labels = self._spherical_kmeans(
                embeddings, n_clusters=k, n_init=10, random_state=random_state
            )
            if len(set(labels)) < 2:
                continue

            score = float(silhouette_score(embeddings, labels, metric="cosine"))
            if score > best_score:
                best_score, best_k, best_labels = score, k, labels
            if silhouette_threshold is not None and score >= silhouette_threshold:
                best_score, best_k, best_labels = score, k, labels
                break

        if best_labels is None:
            best_labels = self._spherical_kmeans(
                embeddings, n_clusters=best_k, n_init=10, random_state=random_state
            )

        clusters: List[SemanticCluster] = []
        for cid in range(best_k):
            mask = best_labels == cid
            if not np.any(mask):
                continue
            cluster_terms = [terms[i] for i in np.where(mask)[0]]
            cluster_embs = embeddings[mask]
            centroid = normalize(cluster_embs.mean(axis=0, keepdims=True), norm="l2")[0]
            clusters.append(
                SemanticCluster(len(clusters), cluster_terms, cluster_embs, centroid)
            )

        return clusters, best_score

    @staticmethod
    def _compute_internal_cohesion(embeddings: np.ndarray) -> float:
        """Calcola la coesione interna come media della cosine similarity tra coppie distinte."""
        n = embeddings.shape[0]
        if n < 2:
            return 0.0
        sim_matrix = cosine_similarity(embeddings)
        pairwise_sims = sim_matrix[np.triu_indices(n, k=1)]
        return float(np.mean(pairwise_sims)) if pairwise_sims.size > 0 else 0.0

    def filter_clusters_by_cohesion(
        self,
        clusters: List[SemanticCluster],
        min_cohesion: float = 0.48,
        min_cluster_size: int = 2,
    ) -> List[SemanticCluster]:
        """Riassorbe singleton affini ed elimina i cluster sotto la soglia minima di coesione."""
        if not clusters:
            return []

        multi = [
            SemanticCluster(
                cluster_id=c.cluster_id,
                terms=list(c.terms),
                embeddings=c.embeddings.copy(),
                centroid=c.centroid.copy(),
                cohesion_score=c.cohesion_score,
            )
            for c in clusters
            if len(c.terms) >= min_cluster_size
        ]
        singletons = [c for c in clusters if len(c.terms) < min_cluster_size]

        if multi and singletons:
            for singleton in singletons:
                if singleton.embeddings.size == 0:
                    continue
                centroids = np.vstack([mc.centroid for mc in multi])
                sims = (singleton.embeddings[0:1] @ centroids.T)[0]
                best_idx = int(np.argmax(sims))
                if float(sims[best_idx]) >= min_cohesion:
                    target = multi[best_idx]
                    for t_idx, term in enumerate(singleton.terms):
                        if term not in target.terms:
                            target.terms.append(term)
                            target.embeddings = np.vstack(
                                [
                                    target.embeddings,
                                    singleton.embeddings[t_idx : t_idx + 1],
                                ]
                            )
                    target.centroid = normalize(
                        target.embeddings.mean(axis=0, keepdims=True), norm="l2"
                    )[0]

        filtered: List[SemanticCluster] = []
        for cluster in multi:
            cohesion = self._compute_internal_cohesion(cluster.embeddings)
            if cohesion >= min_cohesion:
                cluster.cohesion_score = cohesion
                cluster.cluster_id = len(filtered)
                filtered.append(cluster)
        return filtered

    def merge_similar_clusters(
        self,
        clusters: List[SemanticCluster],
        max_centroid_similarity: float = 0.86,
        max_merged_terms: int = 35,
    ) -> List[SemanticCluster]:
        """Fonde iterativamente coppie di cluster con centroidi oltre la soglia di similarità."""
        if len(clusters) < 2:
            return clusters

        current = list(clusters)
        while len(current) >= 2:
            centroids = np.vstack([c.centroid for c in current])
            sim_matrix = cosine_similarity(centroids)
            np.fill_diagonal(sim_matrix, -1.0)

            for r in range(len(current)):
                for c in range(r + 1, len(current)):
                    if len(current[r].terms) + len(current[c].terms) > max_merged_terms:
                        sim_matrix[r, c] = sim_matrix[c, r] = -1.0

            i, j = divmod(int(np.argmax(sim_matrix)), len(current))
            if float(sim_matrix[i, j]) < max_centroid_similarity:
                break

            if i > j:
                i, j = j, i
            c1, c2 = current[i], current[j]
            merged_terms = c1.terms + [t for t in c2.terms if t not in c1.terms]
            merged_embs = np.vstack([c1.embeddings, c2.embeddings])
            merged_centroid = normalize(
                merged_embs.mean(axis=0, keepdims=True), norm="l2"
            )[0]
            current[i] = SemanticCluster(
                cluster_id=i,
                terms=merged_terms,
                embeddings=merged_embs,
                centroid=merged_centroid,
                cohesion_score=self._compute_internal_cohesion(merged_embs),
            )
            current.pop(j)

        for idx, cluster in enumerate(current):
            cluster.cluster_id = idx
        return current

    def select_asset_clusters_with_llm(
        self,
        clusters: List[SemanticCluster],
        general_context: str = "",
        clusters_batch_size: int = 8,
    ) -> Tuple[List[str], List[ClusterAssetEvaluation]]:
        """Invia i cluster all'LLM in batch per selezionare i cluster con asset proteggibili."""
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
                    chain.invoke(
                        {
                            "general_context": general_context or "None provided.",
                            "clusters_text": clusters_text,
                        }
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "Errore LLM su batch cluster %d..%d: %s",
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
    def _extract_relevant_snippets(
        full_text: str, batch_assets: List[str], max_chars: int = 6000
    ) -> str:
        """Estrae dal testo completo i paragrafi più rilevanti per gli asset del batch."""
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
        """Genera una descrizione concisa (1-2 frasi) per ciascun asset dai documenti."""
        if not assets:
            return []

        chain = self.chain_factory.get_asset_description_chain()
        described_map: Dict[str, str] = {}

        for i in range(0, len(assets), batch_size):
            batch = assets[i : i + batch_size]
            snippets = self._extract_relevant_snippets(full_text, batch)
            assets_list_str = "\n".join(f"- {a}" for a in batch)
            try:
                res = cast(
                    Optional[AssetDescriptionsOutput],
                    chain.invoke(
                        {
                            "general_context": general_context or "None provided.",
                            "document_context": snippets,
                            "assets_list": assets_list_str,
                        }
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
                    "Errore generazione descrizioni batch %d..%d: %s",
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
    ) -> AssetExtractionPipelineResult:
        """Esegue l'intera pipeline di estrazione basata su clustering semantico."""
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
