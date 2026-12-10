"""Apply interactive discussion updates, selective re-evaluations, and score overrides."""

from typing import Any, Dict, Optional, Tuple

from core.schemas import DiscussModifySchema
from llm_handler.handlers.common import merge_temporary_evaluation_context
from models import EvaluationStatus, SessionStateData, ThreatRecord
from protocols import RiskAnalyzerProtocol


def _apply_field_updates(
    target_record: ThreatRecord,
    parsed: DiscussModifySchema,
) -> Tuple[bool, bool, bool, bool]:
    """Apply asset and measure updates to the record and return change flags."""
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

    return assets_changed, all_measures_changed, prev_changed, mit_changed


def _resolve_reeval_flags(
    target_record: ThreatRecord,
    parsed: DiscussModifySchema,
    assets_changed: bool,
    all_measures_changed: bool,
    prev_changed: bool,
    mit_changed: bool,
) -> Tuple[bool, bool, bool]:
    """Determine whether measures need reclassification and which L/I dimensions to re-evaluate."""
    specific_measures_changed = prev_changed or mit_changed
    reclassify = (
        all_measures_changed and not specific_measures_changed
    ) or not target_record.has_classified_measures()
    if assets_changed or all_measures_changed or parsed.general_observation:
        eval_l = (parsed.updated_likelihood is None) and (
            not parsed.keep_likelihood_unchanged
        )
        eval_i = (parsed.updated_impact is None) and (not parsed.keep_impact_unchanged)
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
    return reclassify, eval_l, eval_i


def _apply_manual_score_overrides(
    target_record: ThreatRecord,
    parsed: DiscussModifySchema,
    entities: Dict[str, Any],
    reevaluated: bool,
) -> None:
    """Apply explicit score overrides (from schema or intent entities) and updated reasonings."""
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


def apply_discussion_changes(
    target_record: ThreatRecord,
    parsed: DiscussModifySchema,
    state: SessionStateData,
    entities: Dict[str, Any],
    risk_analyzer: Optional[RiskAnalyzerProtocol],
) -> str:
    """Apply modifications, selective re-evaluations, and score overrides, returning response_text."""
    response_text = parsed.response_text
    assets_changed, all_measures_changed, prev_changed, mit_changed = (
        _apply_field_updates(target_record, parsed)
    )

    needs_reeval = (
        assets_changed
        or all_measures_changed
        or prev_changed
        or mit_changed
        or bool(
            parsed.additional_rule_l
            or parsed.additional_rule_i
            or parsed.general_observation
        )
    )

    reevaluated = False
    if risk_analyzer is not None and needs_reeval:
        reclassify, eval_l, eval_i = _resolve_reeval_flags(
            target_record=target_record,
            parsed=parsed,
            assets_changed=assets_changed,
            all_measures_changed=all_measures_changed,
            prev_changed=prev_changed,
            mit_changed=mit_changed,
        )
        if eval_l or eval_i:
            temp_ctx, temp_rules_l, temp_rules_i = merge_temporary_evaluation_context(
                state=state,
                observation=parsed.general_observation,
                extra_rule_l=parsed.additional_rule_l,
                extra_rule_i=parsed.additional_rule_i,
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
            if target_record.status == EvaluationStatus.ERROR:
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

    _apply_manual_score_overrides(target_record, parsed, entities, reevaluated)
    return response_text
