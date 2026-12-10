"""spaCy-based candidate noun and noun-phrase extraction for asset discovery."""

import re
from typing import Any, Callable, List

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


class SpacyNounExtractor:
    """Estrae sostantivi e sintagmi nominali lemmatizzati tramite spaCy."""

    def __init__(self, nlp_loader: Callable[[], Any]) -> None:
        self.nlp_loader = nlp_loader

    @staticmethod
    def is_uppercase_acronym(token: Any) -> bool:
        raw = token.text.strip()
        return raw.isupper() and raw.isalpha() and len(raw) >= 2

    @classmethod
    def clean_lemma(cls, token: Any) -> str:
        raw_text = token.text.strip()
        if cls.is_uppercase_acronym(token):
            return raw_text.lower()
        raw_lower = raw_text.lower()
        lemma = token.lemma_.strip().lower()
        if raw_lower == "data" or lemma == "datum":
            return "data"
        return lemma

    @staticmethod
    def split_chunk_subphrases(chunk: Any, doc: Any) -> List[List[Any]]:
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
                for sub_tokens in self.split_chunk_subphrases(chunk, doc):
                    raw_tokens = [
                        t
                        for t in sub_tokens
                        if t.pos_ in ("NOUN", "PROPN", "ADJ")
                        and (not t.is_stop or self.is_uppercase_acronym(t))
                        and not t.is_punct
                        and not t.is_space
                        and not t.like_num
                    ]
                    if len(raw_tokens) >= 2 and (
                        (
                            raw_tokens[0].tag_ == "NNS"
                            and not self.is_uppercase_acronym(raw_tokens[0])
                        )
                        or raw_tokens[0].text.lower() in _VERB_FALSE_POSITIVES
                    ):
                        raw_tokens = raw_tokens[1:]

                    content_tokens = [self.clean_lemma(t) for t in raw_tokens]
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
                and (not token.is_stop or self.is_uppercase_acronym(token))
                and not token.is_punct
                and not token.is_space
                and not token.like_num
                and token.text.lower() not in _VERB_FALSE_POSITIVES
            ):
                lemma = self.clean_lemma(token)
                if (
                    len(lemma) <= 3
                    and lemma in chunk_words
                    and not self.is_uppercase_acronym(token)
                ):
                    continue
                _add_candidate(lemma)

        return candidates
