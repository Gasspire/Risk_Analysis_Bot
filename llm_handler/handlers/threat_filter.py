"""Numeric condition parsing and keyword matching for filtered threat re-evaluation."""

import re
from typing import Any, Dict, List, Optional

from llm_handler.handlers.common import clean_optional_str, term_matches_text
from models import ThreatRecord

_NUMERIC_FILTER_PATTERN = re.compile(
    r"\b(impact|likelihood|risk_factor|risk\s+factor)"
    r"(?:\s+(?:score|level))?"
    r"\s*(>=|<=|==|=|>|<)\s*(\d+)",
    flags=re.IGNORECASE,
)

_FILTER_STOPWORDS = {
    "of",
    "to",
    "on",
    "at",
    "by",
    "or",
    "an",
    "is",
    "and",
    "the",
    "for",
    "with",
    "from",
    "that",
    "this",
    "only",
}

_METRIC_NOISE_WORDS = {
    "impact",
    "likelihood",
    "risk",
    "factor",
    "score",
    "threats",
    "threat",
}

_KNOWN_FILTER_FIELDS = {
    "affected_assets",
    "threat",
    "security_measures",
    "impact",
    "likelihood",
    "risk_factor",
}


def filter_threats_by_condition(
    records: List[ThreatRecord], condition: str
) -> List[ThreatRecord]:
    """Filter ThreatRecords by one or more numeric conditions on impact, likelihood, or risk_factor."""
    if not condition:
        return []

    matches = list(_NUMERIC_FILTER_PATTERN.finditer(condition))
    if not matches:
        return []

    predicates = []
    for match in matches:
        raw_field, operator, raw_threshold = match.groups()
        field_key = raw_field.lower().strip()
        threshold = int(raw_threshold)

        if field_key == "impact":
            attr = "impact"
        elif field_key == "likelihood":
            attr = "likelihood"
        else:
            attr = "risk_factor"

        predicates.append((attr, operator, threshold))

    def _matches_all(record: ThreatRecord) -> bool:
        for attr, operator, threshold in predicates:
            val = getattr(record, attr)
            if operator == ">=" and not (val >= threshold):
                return False
            if operator == "<=" and not (val <= threshold):
                return False
            if operator in ("==", "=") and not (val == threshold):
                return False
            if operator == ">" and not (val > threshold):
                return False
            if operator == "<" and not (val < threshold):
                return False
        return True

    return [r for r in records if _matches_all(r)]


def resolve_filter_keyword(
    entities: Dict[str, Any], extracted_filter_kw: Optional[str]
) -> str:
    """Resolve the filter keyword from intent entities or LLM extraction."""
    raw_filter_target = clean_optional_str(entities.get("filter_target"))
    target_as_keyword = (
        raw_filter_target
        if raw_filter_target and raw_filter_target.lower() not in _KNOWN_FILTER_FIELDS
        else None
    )
    return (
        clean_optional_str(entities.get("filter_value"))
        or clean_optional_str(entities.get("affected_assets"))
        or clean_optional_str(entities.get("target_filter"))
        or target_as_keyword
        or extracted_filter_kw
        or ""
    )


def match_threats_for_reevaluation(
    records: List[ThreatRecord],
    entities: Dict[str, Any],
    extracted_filter_kw: Optional[str],
    user_input: str = "",
) -> List[ThreatRecord]:
    """Select the subset of ThreatRecords matching the textual and/or numeric filters."""
    filter_value = resolve_filter_keyword(entities, extracted_filter_kw)
    filter_condition = clean_optional_str(entities.get("filter_condition")) or ""

    numeric_expr = ""
    if filter_condition:
        numeric_expr = filter_condition
    elif user_input and _NUMERIC_FILTER_PATTERN.search(user_input):
        numeric_expr = user_input

    keywords: List[str] = []
    if filter_value:
        for raw_k in filter_value.replace(",", " ").split():
            cleaned_k = raw_k.strip(" '\".,;:!?()[]{}").lower()
            if (
                len(cleaned_k) >= 2
                and cleaned_k not in _FILTER_STOPWORDS
                and not (numeric_expr and cleaned_k in _METRIC_NOISE_WORDS)
            ):
                keywords.append(cleaned_k)

    raw_filter_target = clean_optional_str(entities.get("filter_target"))
    target_field = (
        raw_filter_target.lower()
        if raw_filter_target
        and raw_filter_target.lower()
        in {"affected_assets", "threat", "security_measures"}
        else None
    )

    def _keyword_matches_record(kw: str, record: ThreatRecord) -> bool:
        if target_field is not None:
            haystack = str(getattr(record, target_field, "")).lower()
        else:
            haystack = f"{record.affected_assets} {record.threat} {record.security_measures}".lower()
        return term_matches_text(kw, haystack, allow_plural_s=True)

    if keywords:
        keyword_matches = [
            r for r in records if any(_keyword_matches_record(k, r) for k in keywords)
        ]
        return (
            filter_threats_by_condition(keyword_matches, numeric_expr)
            if numeric_expr
            else keyword_matches
        )

    if numeric_expr:
        return filter_threats_by_condition(records, numeric_expr)

    if user_input:
        user_lower = user_input.lower()
        return [
            record
            for record in records
            if record.threat.lower() in user_lower
            or record.affected_assets.lower() in user_lower
        ]

    return []
