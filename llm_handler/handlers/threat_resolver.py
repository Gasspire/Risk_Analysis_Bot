"""Threat search, candidate disambiguation, and target resolution for discussions."""

from typing import Any, Dict, List, Optional, Tuple

from llm_handler.formatting import format_candidate_selection_prompt
from llm_handler.handlers.common import term_matches_text
from models import BotStateEnum, SessionStateData, ThreatRecord

_THREAT_STOP_WORDS = {"threat", "attack", "risk"}


def _dedupe_records(records: List[ThreatRecord]) -> List[ThreatRecord]:
    seen: set[str] = set()
    unique: List[ThreatRecord] = []
    for rec in records:
        if rec.id not in seen:
            seen.add(rec.id)
            unique.append(rec)
    return unique


def find_matching_threats(
    user_input: str,
    entities: Dict[str, Any],
    assessment_results: List[ThreatRecord],
) -> List[ThreatRecord]:
    """Find all ThreatRecords matching the user's search query."""
    search_term = (
        entities.get("threat_name")
        or entities.get("threat")
        or entities.get("target_threat")
        or entities.get("target_record")
        or ""
    )
    clean_term = (
        search_term.strip(" '\".,;:!?").lower() if isinstance(search_term, str) else ""
    )

    if clean_term:
        exact = [r for r in assessment_results if r.threat.lower() == clean_term]
        if exact:
            return _dedupe_records(exact)

        substr = [
            r
            for r in assessment_results
            if term_matches_text(clean_term, r.threat.lower())
            or term_matches_text(r.threat.lower(), clean_term)
        ]
        if substr:
            return _dedupe_records(substr)

        sig_words = [
            w for w in clean_term.split() if len(w) > 3 and w not in _THREAT_STOP_WORDS
        ]
        if sig_words:
            word_matches = [
                r
                for r in assessment_results
                if any(term_matches_text(w, r.threat.lower()) for w in sig_words)
            ]
            if word_matches:
                return _dedupe_records(word_matches)

        return []

    user_lower = user_input.lower()
    input_substr = [
        r for r in assessment_results if term_matches_text(r.threat.lower(), user_lower)
    ]
    if input_substr:
        return _dedupe_records(input_substr)

    input_word_matches = [
        r
        for r in assessment_results
        if any(
            term_matches_text(w, user_lower)
            for w in r.threat.lower().split()
            if len(w) > 3 and w not in _THREAT_STOP_WORDS
        )
    ]
    return _dedupe_records(input_word_matches)


def resolve_candidate_selection(
    user_input: str, candidates: List[ThreatRecord]
) -> Optional[ThreatRecord]:
    """Resolve the user's choice among candidate threats (by index or name)."""
    cleaned = user_input.strip().lstrip("#").rstrip(".,;:!?").strip()
    if cleaned.isdigit():
        idx = int(cleaned) - 1
        if 0 <= idx < len(candidates):
            return candidates[idx]

    lowered = cleaned.lower()
    if not lowered:
        return None

    exact = [c for c in candidates if c.threat.lower() == lowered]
    if len(exact) == 1:
        return exact[0]

    substr = [
        c
        for c in candidates
        if lowered in c.threat.lower() or c.threat.lower() in lowered
    ]
    return substr[0] if len(substr) == 1 else None


def resolve_discussion_target(
    user_input: str,
    state: SessionStateData,
    entities: Dict[str, Any],
) -> Tuple[Optional[ThreatRecord], str, bool, Optional[str]]:
    """Resolve the active ThreatRecord or handle candidate selection and initial lookup."""
    if state.active_threat_id:
        active = next(
            (r for r in state.assessment_results if r.id == state.active_threat_id),
            None,
        )
        if active is not None:
            return active, user_input, False, None
        state.active_threat_id = None
        state.active_threat_backup = None
        state.bot_state = BotStateEnum.IDLE
        return (
            None,
            user_input,
            False,
            "The active threat being discussed is no longer available in the assessment report. "
            "The discussion has been reset.",
        )

    if state.pending_discussion_candidates:
        candidates = [
            r
            for r in state.assessment_results
            if r.id in state.pending_discussion_candidates
        ]
        if not candidates:
            state.pending_discussion_candidates = None
            state.pending_discussion_input = None
            state.bot_state = BotStateEnum.IDLE
            return (
                None,
                user_input,
                False,
                "The matching threats are no longer available in the assessment report.",
            )

        selected = resolve_candidate_selection(user_input, candidates)
        if not selected:
            return (
                None,
                user_input,
                False,
                format_candidate_selection_prompt(candidates, invalid_choice=True),
            )

        effective_input = state.pending_discussion_input or user_input
        state.pending_discussion_candidates = None
        state.pending_discussion_input = None
        state.active_threat_id = selected.id
        state.active_threat_backup = selected.model_copy(deep=True)
        state.bot_state = BotStateEnum.DISCUSSING_THREAT
        return selected, effective_input, True, None

    if not state.assessment_results:
        return (
            None,
            user_input,
            False,
            "No evaluated threats are present in the assessment report. Please load or evaluate threats first before discussing them.",
        )

    matches = find_matching_threats(user_input, entities, state.assessment_results)
    if not matches:
        return (
            None,
            user_input,
            False,
            "The requested threat is not present in the assessment report.",
        )

    if len(matches) > 1:
        state.pending_discussion_candidates = [r.id for r in matches]
        state.pending_discussion_input = user_input
        state.bot_state = BotStateEnum.AWAITING_THREAT_SELECTION
        return None, user_input, False, format_candidate_selection_prompt(matches)

    target = matches[0]
    state.active_threat_id = target.id
    state.active_threat_backup = target.model_copy(deep=True)
    state.bot_state = BotStateEnum.DISCUSSING_THREAT
    return target, user_input, True, None
