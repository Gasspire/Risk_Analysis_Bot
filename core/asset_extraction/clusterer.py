"""Spherical K-Means semantic clustering, cohesion filtering, and cluster merging."""

from typing import List, Optional, Tuple

import numpy as np
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from core.asset_extraction import SemanticCluster


class SphericalSemanticClusterer:
    """Esegue clustering semantico L2-normalizzato con filtro di coesione e fusione affini."""

    @staticmethod
    def spherical_kmeans(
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
            labels = self.spherical_kmeans(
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
            best_labels = self.spherical_kmeans(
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
    def compute_internal_cohesion(embeddings: np.ndarray) -> float:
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
            cohesion = self.compute_internal_cohesion(cluster.embeddings)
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
                cohesion_score=self.compute_internal_cohesion(merged_embs),
            )
            current.pop(j)

        for idx, cluster in enumerate(current):
            cluster.cluster_id = idx
        return current
