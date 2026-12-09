import re
from typing import Any, Dict, List, Optional, Tuple

import prompt
from core.llm_chains import LLMChainFactory
from core.risk_analyzer import RiskAnalyzer
from llm_handler.formatting import get_risk_indicator
from llm_handler.handlers.common import format_recent_history, invoke_structured_prompt
from llm_handler.handlers.schemas import DiscussModifySchema
from models import BotStateEnum, EvaluationStatus, SessionStateData, ThreatRecord

_THREAT_STOP_WORDS = {
    "threat",
    "attack",
    "risk",
    "minaccia",
    "attacco",
}  # Parole eliminate nella ricerca di una minaccia, per renderla più specifica

_CLOSE_PHRASES = {  # Scorciatoia per chiudere la conversazione senza LLM
    "chiudi",
    "chiudi discussione",
    "conferma",
    "confermo",
    "confirm",
    "salva",
    "salva e chiudi",
    "fine",
    "fatto",
    "basta così",
    "basta cosi",
    "va bene così",
    "va bene cosi",
    "perfetto così",
    "perfetto cosi",
    "close",
    "close discussion",
    "save",
    "save and close",
    "done",
    "finish",
    "finished",
    "that's all",
    "thats all",
    "no further changes",
}

_CONTINUE_FOOTER = "*(Type `confirm`/`conferma` to save and exit, or `annulla`/`cancel` to discard changes.)*"


def _is_direct_close_command(user_input: str) -> bool:
    normalized = user_input.strip().lstrip("/").rstrip(".,;:!?").strip().lower()
    return normalized in _CLOSE_PHRASES


def _dedupe_records(records: List[ThreatRecord]) -> List[ThreatRecord]:
    seen = set()
    unique: List[ThreatRecord] = []
    for rec in records:
        if rec.id not in seen:
            seen.add(rec.id)
            unique.append(rec)
    return unique


def _term_in_text(term: str, text: str) -> bool:
    if len(term) <= 4:
        return bool(re.search(rf"\b{re.escape(term)}\b", text))
    return term in text


def _find_matching_threats(
    user_input: str,
    entities: Dict[str, Any],
    assessment_results: List[ThreatRecord],
) -> List[ThreatRecord]:
    """Trova tutti i ThreatRecord che corrispondono alla ricerca dell'utente."""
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
            if _term_in_text(clean_term, r.threat.lower())
            or _term_in_text(r.threat.lower(), clean_term)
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
                if any(_term_in_text(w, r.threat.lower()) for w in sig_words)
            ]
            if word_matches:
                return _dedupe_records(word_matches)

        return []

    user_lower = user_input.lower()
    input_substr = [
        r for r in assessment_results if _term_in_text(r.threat.lower(), user_lower)
    ]
    if input_substr:
        return _dedupe_records(input_substr)

    input_word_matches = [
        r
        for r in assessment_results
        if any(
            _term_in_text(w, user_lower)
            for w in r.threat.lower().split()
            if len(w) > 3 and w not in _THREAT_STOP_WORDS
        )
    ]
    return _dedupe_records(input_word_matches)


def _resolve_candidate_selection(
    user_input: str, candidates: List[ThreatRecord]
) -> Optional[ThreatRecord]:
    """Risolve la scelta dell'utente tra più minacce candidate (per indice o nome)."""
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


def _format_candidate_selection_prompt(
    candidates: List[ThreatRecord], invalid_choice: bool = False
) -> str:
    header = (
        "Invalid selection. Please reply with the number or name of one of the matching threats:\n\n"
        if invalid_choice
        else "Multiple threats match your request. Please select which one you want to discuss:\n\n"
    )
    lines = [
        f"{idx}. **{rec.threat}** (Assets: {rec.affected_assets})"
        for idx, rec in enumerate(candidates, start=1)
    ]
    return (
        header
        + "\n".join(lines)
        + "\n\n*(Reply with the number or threat name, or type `annulla` / `cancel` to abort.)*"
    )


def _format_threat_state(
    record: ThreatRecord, title_prefix: str = "Assessment for"
) -> str:
    """Formatta lo stato completo di una minaccia in Markdown."""
    icon, label = get_risk_indicator(record.risk_factor)
    error_notice = ""
    if getattr(record, "status", None) == EvaluationStatus.ERROR:
        err_msg = record.error_message or "LLM evaluation failed."
        error_notice = f"\n\n> **Evaluation Error:** {err_msg}"
    return (
        f"### {title_prefix}: **{record.threat}**\n\n"
        f"- **Affected Assets:** {record.affected_assets}\n"
        f"- **Security Measures:** {record.security_measures}\n"
        f"- 🛡️ **Preventive Measures:** {record.preventive_measures}\n"
        f"- 🩹 **Mitigative Measures:** {record.mitigative_measures}\n"
        f"- 📈 **Likelihood Score:** {record.likelihood}/5\n"
        f"  - *Reasoning:* {record.likelihood_reasoning}\n"
        f"- 💥 **Impact Score:** {record.impact}/5\n"
        f"  - *Reasoning:* {record.impact_reasoning}\n\n"
        f"**Risk Factor:** {icon} {record.risk_factor}/25 ({label})"
        f"{error_notice}"
    )


def _format_final_discussion_summary(
    record: ThreatRecord,
    backup: Optional[ThreatRecord],
    explanation: str = "",
) -> str:
    """Formatta il messaggio finale con il nuovo stato della minaccia e il riepilogo delle modifiche."""
    state_block = _format_threat_state(record, title_prefix="Updated Assessment for")
    changes: List[str] = []
    if backup is not None:
        field_diffs = [
            ("Affected Assets", backup.affected_assets, record.affected_assets),
            ("Security Measures", backup.security_measures, record.security_measures),
            (
                "Preventive Measures",
                backup.preventive_measures,
                record.preventive_measures,
            ),
            (
                "Mitigative Measures",
                backup.mitigative_measures,
                record.mitigative_measures,
            ),
            ("Likelihood Score", f"{backup.likelihood}/5", f"{record.likelihood}/5"),
            (
                "Likelihood Reasoning",
                backup.likelihood_reasoning,
                record.likelihood_reasoning,
            ),
            ("Impact Score", f"{backup.impact}/5", f"{record.impact}/5"),
            ("Impact Reasoning", backup.impact_reasoning, record.impact_reasoning),
            ("Risk Factor", f"{backup.risk_factor}/25", f"{record.risk_factor}/25"),
        ]
        for label, old_val, new_val in field_diffs:
            if old_val != new_val:
                changes.append(f"- **{label}:** `{old_val}` → `{new_val}`")

    changes_block = (
        "\n".join(changes)
        if changes
        else "- No modifications were made to the threat assessment."
    )
    parts = [state_block, f"### Modifications Applied\n\n{changes_block}"]
    if explanation and explanation.strip():
        parts.append(f"**Explanation:** {explanation.strip()}")
    parts.append(
        f"The modifications for **{record.threat}** have been saved. Discussion closed."
    )
    return "\n\n".join(parts)


def _resolve_discussion_target(
    user_input: str,
    state: SessionStateData,
    entities: Dict[str, Any],
) -> Tuple[Optional[ThreatRecord], str, bool, Optional[str]]:
    """Risolve il ThreatRecord attivo o gestisce selezione candidati e ricerca iniziale."""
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

        selected = _resolve_candidate_selection(user_input, candidates)
        if not selected:
            return (
                None,
                user_input,
                False,
                _format_candidate_selection_prompt(candidates, invalid_choice=True),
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

    matches = _find_matching_threats(user_input, entities, state.assessment_results)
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
        return None, user_input, False, _format_candidate_selection_prompt(matches)

    target = matches[0]
    state.active_threat_id = target.id
    state.active_threat_backup = target.model_copy(deep=True)
    state.bot_state = BotStateEnum.DISCUSSING_THREAT
    return target, user_input, True, None


def _apply_discussion_changes(
    target_record: ThreatRecord,
    parsed: DiscussModifySchema,
    state: SessionStateData,
    entities: Dict[str, Any],
    risk_analyzer: Optional[RiskAnalyzer],
) -> str:
    """Applica modifiche, ricalcoli selettivi e override al ThreatRecord e restituisce response_text."""
    response_text = parsed.response_text
    assets_changed = False
    all_measures_changed = False
    prev_changed = False
    mit_changed = False

    if (
        parsed.updated_affected_assets is not None
        and parsed.updated_affected_assets != target_record.affected_assets
    ):
        target_record.affected_assets = parsed.updated_affected_assets
        assets_changed = True

    if (
        parsed.updated_security_measures is not None
        and parsed.updated_security_measures != target_record.security_measures
    ):
        target_record.security_measures = parsed.updated_security_measures
        all_measures_changed = True

    if not all_measures_changed:
        if (
            parsed.updated_preventive_measures is not None
            and parsed.updated_preventive_measures != target_record.preventive_measures
        ):
            target_record.preventive_measures = parsed.updated_preventive_measures
            prev_changed = True
        if (
            parsed.updated_mitigative_measures is not None
            and parsed.updated_mitigative_measures != target_record.mitigative_measures
        ):
            target_record.mitigative_measures = parsed.updated_mitigative_measures
            mit_changed = True

    specific_measures_changed = prev_changed or mit_changed
    needs_reeval = (
        assets_changed
        or all_measures_changed
        or specific_measures_changed
        or bool(
            parsed.additional_rule_l
            or parsed.additional_rule_i
            or parsed.general_observation
        )
    )

    reevaluated = False
    if risk_analyzer is not None and needs_reeval:
        reclassify = (all_measures_changed and not specific_measures_changed) or (
            target_record.preventive_measures == "Non ancora classificate"
            or target_record.mitigative_measures == "Non ancora classificate"
        )
        if assets_changed or all_measures_changed or parsed.general_observation:
            eval_l = (parsed.updated_likelihood is None) and (
                not parsed.keep_likelihood_unchanged
            )
            eval_i = (parsed.updated_impact is None) and (
                not parsed.keep_impact_unchanged
            )
        else:
            eval_l = (
                (prev_changed or bool(parsed.additional_rule_l))
                and (parsed.updated_likelihood is None)
                and (not parsed.keep_likelihood_unchanged)
            )
            eval_i = (
                (mit_changed or bool(parsed.additional_rule_i))
                and (parsed.updated_impact is None)
                and (not parsed.keep_impact_unchanged)
            )

        if eval_l or eval_i:
            temp_ctx = (
                f"{state.general_context}\n{parsed.general_observation}".strip()
                if parsed.general_observation
                else state.general_context
            )
            temp_rules_l = (
                f"{state.custom_rules_likelihood}\n{parsed.additional_rule_l}".strip()
                if parsed.additional_rule_l
                else state.custom_rules_likelihood
            )
            temp_rules_i = (
                f"{state.custom_rules_impact}\n{parsed.additional_rule_i}".strip()
                if parsed.additional_rule_i
                else state.custom_rules_impact
            )
            risk_analyzer.evaluate_single_threat(
                record=target_record,
                general_context=temp_ctx,
                rules_l=temp_rules_l,
                rules_i=temp_rules_i,
                num_iterations=state.num_iterations,
                reclassify_measures=reclassify,
                eval_likelihood=eval_l,
                eval_impact=eval_i,
            )
            reevaluated = True
            if getattr(target_record, "status", None) == EvaluationStatus.ERROR:
                response_text = (
                    f"Re-evaluation failed due to an LLM error ({target_record.error_message or 'unknown error'}). "
                    "Previous scores have been preserved."
                )
            else:
                response_text = ""
        elif reclassify:
            prev_str, mit_str = risk_analyzer.classify_security_measures(
                target_record.threat,
                target_record.affected_assets,
                target_record.security_measures,
            )
            target_record.preventive_measures = prev_str
            target_record.mitigative_measures = mit_str

    updated_l = parsed.updated_likelihood
    updated_i = parsed.updated_impact
    if not reevaluated:
        if (
            updated_l is None
            and not parsed.keep_likelihood_unchanged
            and entities.get("target_parameter") == "likelihood"
        ):
            val = entities.get("suggested_score")
            if isinstance(val, int) and 1 <= val <= 5:
                updated_l = val
        if (
            updated_i is None
            and not parsed.keep_impact_unchanged
            and entities.get("target_parameter") == "impact"
        ):
            val = entities.get("suggested_score")
            if isinstance(val, int) and 1 <= val <= 5:
                updated_i = val

    if updated_l is not None or updated_i is not None:
        target_record.update_scores(
            likelihood=updated_l,
            impact=updated_i,
            status=EvaluationStatus.EVALUATED,
            clear_error=True,
        )

    if parsed.updated_likelihood_reasoning:
        target_record.likelihood_reasoning = parsed.updated_likelihood_reasoning
    if parsed.updated_impact_reasoning:
        target_record.impact_reasoning = parsed.updated_impact_reasoning

    return response_text


def handle_discuss_modify(
    user_input: str,
    state: SessionStateData,
    chain_factory: LLMChainFactory,
    entities: Dict[str, Any],
    risk_analyzer: Optional[RiskAnalyzer] = None,
) -> Tuple[str, SessionStateData]:
    """Gestisce la discussione, disambiguazione e modifica interattiva di una minaccia."""
    target_record, effective_input, entered_new, early_msg = _resolve_discussion_target(
        user_input, state, entities
    )
    if early_msg is not None or target_record is None:
        return early_msg or "The requested threat could not be resolved.", state

    if not entered_new and _is_direct_close_command(effective_input):
        backup_record = state.active_threat_backup
        state.active_threat_id = None
        state.active_threat_backup = None
        state.bot_state = BotStateEnum.IDLE
        return _format_final_discussion_summary(target_record, backup_record), state

    _, label = get_risk_indicator(target_record.risk_factor)
    prompt_input = effective_input
    if not entered_new and state.chat_history:
        history_block = format_recent_history(state.chat_history)
        if history_block:
            prompt_input = (
                f"Recent Conversation History:\n{history_block}\n\n"
                f"Current Message:\n{effective_input}"
            )

    sanitize = getattr(prompt, "sanitize_xml_content", lambda txt, **kw: txt)
    parsed = invoke_structured_prompt(
        chain_factory=chain_factory,
        system_prompt=prompt.DISCUSS_MODIFY_PROMPT,
        payload={
            "threat": sanitize(target_record.threat),
            "affected_assets": sanitize(target_record.affected_assets),
            "security_measures": sanitize(target_record.security_measures),
            "preventive_measures": sanitize(target_record.preventive_measures),
            "mitigative_measures": sanitize(target_record.mitigative_measures),
            "likelihood": target_record.likelihood,
            "likelihood_reasoning": sanitize(target_record.likelihood_reasoning),
            "impact": target_record.impact,
            "impact_reasoning": sanitize(target_record.impact_reasoning),
            "risk_factor": target_record.risk_factor,
            "risk_label": label,
            "input": prompt_input,
        },
        schema_cls=DiscussModifySchema,
    )
    if parsed is None:
        return (
            "Unable to process your request due to an LLM error. "
            "Please try again or type `cancel` / `annulla` to abort.",
            state,
        )

    response_text = _apply_discussion_changes(
        target_record=target_record,
        parsed=parsed,
        state=state,
        entities=entities,
        risk_analyzer=risk_analyzer,
    )

    if parsed.is_finished:
        if (
            getattr(target_record, "status", None) == EvaluationStatus.ERROR
            and "Re-evaluation failed due to an LLM error" in response_text
        ):
            return response_text, state
        backup_record = state.active_threat_backup
        state.active_threat_id = None
        state.active_threat_backup = None
        state.bot_state = BotStateEnum.IDLE
        return (
            _format_final_discussion_summary(
                record=target_record,
                backup=backup_record,
                explanation=response_text,
            ),
            state,
        )

    if entered_new:
        state_block = _format_threat_state(
            target_record, title_prefix="Current Assessment for"
        )
        follow_up = (
            response_text.strip()
            if response_text and response_text.strip()
            else "Would you like to make any modifications or ask further questions about this analysis?"
        )
        return f"{state_block}\n\n{follow_up}\n\n{_CONTINUE_FOOTER}", state

    if parsed.show_current_state:
        state_block = _format_threat_state(
            target_record, title_prefix="Current Assessment for"
        )
        follow_up = (
            response_text.strip()
            if response_text and response_text.strip()
            else "Would you like to make any modifications or ask further questions about this analysis?"
        )
        return (
            f"{state_block}\n\n{follow_up}\n\n{_CONTINUE_FOOTER}",
            state,
        )

    if not response_text:
        state_block = _format_threat_state(target_record)
        return (
            f"{state_block}\n\n"
            f"Would you like to make any modifications or ask further questions about this analysis?\n\n"
            f"{_CONTINUE_FOOTER}",
            state,
        )

    return response_text, state
