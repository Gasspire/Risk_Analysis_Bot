import logging
import re
from typing import Any, Callable, List, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from models import ExtractedAssetRecord

logger = logging.getLogger(__name__)

_PLACEHOLDER_DESCRIPTIONS = {
    "",
    "descrizione non disponibile.",
    "asset identified within the system architecture documentation.",
}

_LIGHTWEIGHT_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "il",
    "lo",
    "la",
    "i",
    "gli",
    "le",
    "un",
    "uno",
    "una",
    "di",
    "del",
    "dello",
    "della",
    "dei",
    "degli",
    "delle",
}


class AssetDeduplicator:
    """Deduplicatore lessicale e semantico per nomi e record di asset (con fallback no-spaCy)."""

    def __init__(
        self,
        compute_embeddings_fn: Callable[[List[str]], np.ndarray],
        nlp_loader: Optional[Callable[[], Any]] = None,
    ):
        self.compute_embeddings_fn = compute_embeddings_fn
        self.nlp_loader = nlp_loader

    @staticmethod
    def _clean_name(name: str) -> str:
        return re.sub(r"\s+", " ", name).strip(" -_.,;:!?()[]{}\"'/\\")

    @staticmethod
    def _singularize_token(token: str) -> str:
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith(("sses", "shes", "ches", "xes", "zes")):
            return token[:-2]
        if (
            len(token) > 3
            and token.endswith("s")
            and not token.endswith(("ss", "us", "is"))
        ):
            return token[:-1]
        return token

    @classmethod
    def _lightweight_key(cls, cleaned: str) -> str:
        """Normalizzazione multilingua leggera: lowercase, rimozione punteggiatura e singolarizzazione."""
        normalized = re.sub(r"[^\w\s]", " ", cleaned.lower())
        tokens = [
            cls._singularize_token(tok)
            for tok in normalized.split()
            if tok and tok not in _LIGHTWEIGHT_STOPWORDS
        ]
        return " ".join(tokens).strip() or cleaned.lower()

    def _lexical_key(self, cleaned: str, use_spacy: bool = True) -> str:
        if use_spacy and self.nlp_loader is not None:
            try:
                nlp = self.nlp_loader()
                doc = nlp(cleaned.lower())
                lemma_key = " ".join(
                    token.lemma_.lower()
                    for token in doc
                    if not token.is_punct and not token.is_space and not token.is_stop
                ).strip()
                return lemma_key or cleaned.lower()
            except Exception as exc:
                logger.debug(
                    "Fallback a normalizzazione leggera per '%s' (spaCy non disponibile: %s)",
                    cleaned,
                    exc,
                )
        return self._lightweight_key(cleaned)

    @staticmethod
    def _description_score(description: str) -> int:
        stripped = (description or "").strip()
        if stripped.lower() in _PLACEHOLDER_DESCRIPTIONS:
            return 0
        return len(stripped)

    @classmethod
    def _select_better_record(
        cls, current: ExtractedAssetRecord, candidate: ExtractedAssetRecord
    ) -> ExtractedAssetRecord:
        """Mantiene il record con la descrizione più completa evitando placeholder."""
        if cls._description_score(candidate.description) > cls._description_score(
            current.description
        ):
            return ExtractedAssetRecord(
                name=current.name, description=candidate.description.strip()
            )
        return current

    def deduplicate_names(
        self,
        assets: List[str],
        semantic_threshold: float = 0.88,
        use_spacy: bool = True,
    ) -> List[str]:
        """Rimuove duplicati lessicali e semantici da una lista di nomi di asset."""
        if not assets:
            return []

        unique_assets: List[str] = []
        seen_keys: set[str] = set()

        for asset in assets:
            cleaned = self._clean_name(asset)
            if not cleaned:
                continue
            key = self._lexical_key(cleaned, use_spacy=use_spacy)
            if key not in seen_keys:
                seen_keys.add(key)
                unique_assets.append(cleaned)

        if len(unique_assets) < 2:
            return unique_assets

        try:
            embeddings = self.compute_embeddings_fn(unique_assets)
        except Exception as exc:
            logger.warning(
                "Errore nel calcolo embedding per deduplica nomi; uso solo deduplica lessicale: %s",
                exc,
            )
            return unique_assets
        if embeddings.size == 0 or embeddings.shape[0] != len(unique_assets):
            return unique_assets

        sim_matrix = cosine_similarity(embeddings)
        final_assets: List[str] = []
        kept_indices: List[int] = []

        for idx, asset_name in enumerate(unique_assets):
            if any(
                sim_matrix[idx, kept_idx] >= semantic_threshold
                for kept_idx in kept_indices
            ):
                continue
            kept_indices.append(idx)
            final_assets.append(asset_name)

        return final_assets

    def deduplicate_records(
        self,
        records: List[ExtractedAssetRecord],
        semantic_threshold: float = 0.88,
        use_spacy: bool = False,
    ) -> List[ExtractedAssetRecord]:
        """
        Deduplica record di asset preservando, in caso di duplicato lessicale o semantico,
        la descrizione più completa e informativa.
        """
        if not records:
            return []

        lexical_records: List[ExtractedAssetRecord] = []
        key_to_idx: dict[str, int] = {}

        for record in records:
            cleaned_name = self._clean_name(record.name)
            if not cleaned_name:
                continue
            cleaned_record = ExtractedAssetRecord(
                name=cleaned_name, description=record.description.strip()
            )
            key = self._lexical_key(cleaned_name, use_spacy=use_spacy)
            if key in key_to_idx:
                idx = key_to_idx[key]
                lexical_records[idx] = self._select_better_record(
                    lexical_records[idx], cleaned_record
                )
            else:
                key_to_idx[key] = len(lexical_records)
                lexical_records.append(cleaned_record)

        if len(lexical_records) < 2:
            return lexical_records

        names = [rec.name for rec in lexical_records]
        try:
            embeddings = self.compute_embeddings_fn(names)
        except Exception as exc:
            logger.warning(
                "Errore nel calcolo embedding per deduplica record; uso solo deduplica lessicale: %s",
                exc,
            )
            return lexical_records
        if embeddings.size == 0 or embeddings.shape[0] != len(lexical_records):
            return lexical_records

        sim_matrix = cosine_similarity(embeddings)
        final_records: List[ExtractedAssetRecord] = []
        kept_indices: List[int] = []

        for idx, rec in enumerate(lexical_records):
            matched_pos: Optional[int] = None
            for pos, kept_idx in enumerate(kept_indices):
                if sim_matrix[idx, kept_idx] >= semantic_threshold:
                    matched_pos = pos
                    break
            if matched_pos is not None:
                final_records[matched_pos] = self._select_better_record(
                    final_records[matched_pos], rec
                )
            else:
                kept_indices.append(idx)
                final_records.append(rec)

        return final_records
