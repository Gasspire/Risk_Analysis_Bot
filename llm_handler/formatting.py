"""Deterministic Markdown formatting and risk-band visual indicators."""

from typing import List, Optional, Sequence

from models import EvaluationStatus, ThreatRecord


def get_risk_indicator(risk_factor: int) -> tuple[str, str]:
    """Map a risk factor (1-25) to its visual icon and severity label."""
    if risk_factor <= 3:
        return "🟢", "Very low"
    elif risk_factor <= 6:
        return "🟡", "Low"
    elif risk_factor <= 12:
        return "🟠", "Medium"
    elif risk_factor <= 16:
        return "🔴", "High"
    else:
        return "🚨", "Very high"


def format_threat_state(
    record: ThreatRecord, title_prefix: str = "Assessment for"
) -> str:
    """Format the full state of a threat record as Markdown."""
    icon, label = get_risk_indicator(record.risk_factor)
    error_notice = ""
    if record.status == EvaluationStatus.ERROR:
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


def format_single_threat_result(record: ThreatRecord) -> str:
    """Format the final evaluation or error report for a single threat."""
    if record.status == EvaluationStatus.ERROR:
        err_detail = record.error_message or "Unknown evaluation error."
        return (
            f"### Threat Analysis Failed\n\n"
            f"- **Threat:** {record.threat}\n"
            f"- **Affected Assets:** {record.affected_assets}\n"
            f"- **Security Measures:** {record.security_measures}\n"
            f"- **Status:** ⚠️ **ERROR**\n"
            f"- **Error Details:** {err_detail}\n\n"
            f"The threat evaluation encountered an error and could not be completed."
        )

    icon, label = get_risk_indicator(record.risk_factor)
    return (
        f"### Threat Analysis Completed\n\n"
        f"- **Threat:** {record.threat}\n"
        f"- **Affected Assets:** {record.affected_assets}\n"
        f"- **Security Measures:** {record.security_measures}\n\n"
        f"---\n\n"
        f"**Evaluation Results:**\n"
        f"- 🛡️ **Preventive Measures:** {record.preventive_measures}\n"
        f"- 🩹 **Mitigative Measures:** {record.mitigative_measures}\n"
        f"- 📈 **Likelihood Score:** {record.likelihood}/5\n"
        f"  - *Reasoning:* {record.likelihood_reasoning}\n"
        f"- 💥 **Impact Score:** {record.impact}/5\n"
        f"  - *Reasoning:* {record.impact_reasoning}\n\n"
        f"**Final Risk Factor:** {icon} {record.risk_factor}/25 ({label})\n\n"
        f"The threat has been successfully analyzed and added to the assessment report."
    )


def format_assessment_summary_list(
    records: Sequence[ThreatRecord],
    header: str,
    sort_by_risk: bool = False,
) -> str:
    """Format a Markdown summary list of evaluated or errored ThreatRecords."""
    ordered = (
        sorted(records, key=lambda rec: rec.risk_factor, reverse=True)
        if sort_by_risk
        else list(records)
    )
    lines: List[str] = [f"### {header}\n"]
    for record in ordered:
        if record.status == EvaluationStatus.ERROR:
            err_detail = record.error_message
            detail_suffix = f" — {err_detail}" if err_detail else ""
            lines.append(f"- ⚠️ **{record.threat}** | Status: **ERROR**{detail_suffix}")
            continue

        icon, label = get_risk_indicator(record.risk_factor)
        lines.append(
            f"- {icon} **{record.threat}** | Likelihood: {record.likelihood}/5 | "
            f"Impact: {record.impact}/5 | **Risk Factor: {record.risk_factor}/25 ({label})**"
        )
    return "\n".join(lines)


def format_candidate_selection_prompt(
    candidates: Sequence[ThreatRecord], invalid_choice: bool = False
) -> str:
    """Format the disambiguation prompt when multiple threats match a search query."""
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
        + "\n\n*(Reply with the number or threat name, or type `cancel` to abort.)*"
    )


def format_final_discussion_summary(
    record: ThreatRecord,
    backup: Optional[ThreatRecord],
    explanation: str = "",
) -> str:
    """Format the final discussion summary showing field diffs against the initial backup."""
    state_block = format_threat_state(record, title_prefix="Updated Assessment for")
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
