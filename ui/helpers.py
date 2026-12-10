"""Pure-Python UI helper utilities (zero Streamlit dependencies)."""

import csv
import inspect
import io
import json
import logging
import os
import re
import shutil
import uuid
from typing import Any, Dict, List, MutableMapping, Optional, Tuple

import requests
from pydantic import ValidationError

from core.asset_extraction.deduplicator import merge_asset_records
from models import (
    BotStateEnum,
    DEFAULT_PENDING_REASONING,
    DEFAULT_UNCLASSIFIED_MEASURES,
    ExtractedAssetRecord,
    SessionStateData,
    ThreatRecord,
)
from storage.file_utils import decode_text_bytes, ensure_safe_path

logger = logging.getLogger(__name__)

_UNSAFE_WORKSPACE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]")
_MIN_WORKSPACE_ID_LEN = 3
_MAX_WORKSPACE_ID_LEN = 64

_THREAT_EXPORT_FIELDS: Tuple[str, ...] = (
    "id",
    "threat",
    "affected_assets",
    "security_measures",
    "preventive_measures",
    "mitigative_measures",
    "likelihood",
    "impact",
    "risk_factor",
    "status",
    "likelihood_reasoning",
    "impact_reasoning",
)

_ASSET_EXPORT_FIELDS: Tuple[str, ...] = ("name", "description")
_CSV_FORMULA_PREFIXES: Tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(value: Any) -> Any:
    """Prefix spreadsheet formula trigger characters with a single quote."""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def decode_uploaded_text(raw_bytes: bytes) -> str:
    """Decode uploaded text bytes trying UTF-8 (with/without BOM), cp1252, and latin-1."""
    return decode_text_bytes(raw_bytes) or ""


def sanitize_workspace_id(raw_id: Optional[str]) -> Optional[str]:
    """Sanitize a workspace/session identifier to safe alphanumeric/hyphen/underscore chars (3..64)."""
    if not isinstance(raw_id, str):
        return None

    cleaned = _UNSAFE_WORKSPACE_CHARS_RE.sub("", raw_id.strip())
    if len(cleaned) < _MIN_WORKSPACE_ID_LEN or len(cleaned) > _MAX_WORKSPACE_ID_LEN:
        return None
    return cleaned


_WORKSPACE_UI_KEYS: Tuple[str, ...] = (
    "asset_extraction_mode_selector",
    "chat_select_box",
    "rename_chat_title_input",
    "new_chat_name_input",
    "manual_new_asset_input",
    "manual_new_asset_desc",
    "ollama_health",
    "current_chat",
)


def clear_report_widget_keys(session_state: MutableMapping[str, Any]) -> None:
    """Remove cached ThreatRecord score widget keys (l_*, i_*) from session_state."""
    for key in [
        k
        for k in list(session_state.keys())
        if isinstance(k, str) and k.startswith(("l_", "i_"))
    ]:
        session_state.pop(key, None)


def reset_workspace_ui_state(session_state: MutableMapping[str, Any]) -> None:
    """Clear all workspace-scoped UI widget keys when switching workspaces."""
    clear_report_widget_keys(session_state)
    for key in _WORKSPACE_UI_KEYS:
        session_state.pop(key, None)


def refresh_conversational_context(target_state: SessionStateData) -> None:
    """Reset transient conversational state when switching or clearing a chat."""
    target_state.pending_threat = None
    target_state.pending_discussion_candidates = None
    target_state.pending_discussion_input = None
    target_state.active_threat_id = None
    target_state.active_threat_backup = None
    target_state.bot_state = BotStateEnum.IDLE


def parse_and_validate_threats_json(
    raw_bytes: bytes,
) -> Tuple[List[ThreatRecord], List[str]]:
    """Decode and validate a JSON file of threats, isolating per-record validation errors."""
    try:
        decoded = raw_bytes.decode("utf-8-sig")
        parsed = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Errore nel parsing del file JSON minacce: %s", exc)
        return [], [f"File JSON non valido: {exc}"]

    if isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict) and isinstance(parsed.get("threats"), list):
        raw_items = parsed["threats"]
    else:
        return [], [
            "Formato JSON non supportato: atteso un array di minacce oppure un oggetto con chiave 'threats'."
        ]

    valid_records: List[ThreatRecord] = []
    errors: List[str] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            errors.append(
                f"Elemento #{idx + 1}: formato non valido (atteso un oggetto JSON)."
            )
            continue

        raw_id = item.get("id")
        record_id = (
            str(raw_id).strip()
            if raw_id not in (None, "") and str(raw_id).strip()
            else str(uuid.uuid4())
        )
        if record_id in seen_ids:
            new_id = str(uuid.uuid4())
            while new_id in seen_ids:
                new_id = str(uuid.uuid4())
            logger.warning(
                "ID minaccia duplicato '%s' all'elemento #%d: riassegnato a '%s'.",
                record_id,
                idx + 1,
                new_id,
            )
            errors.append(
                f"Elemento #{idx + 1}: ID duplicato '{record_id}' sostituito con '{new_id}'."
            )
            record_id = new_id
        seen_ids.add(record_id)

        payload: Dict[str, Any] = {
            "id": record_id,
            "threat": item.get("threat", ""),
            "affected_assets": (
                item["affected_assets"] if "affected_assets" in item else "N/D"
            ),
            "security_measures": (
                item["security_measures"] if "security_measures" in item else "N/D"
            ),
            "preventive_measures": (
                item["preventive_measures"]
                if item.get("preventive_measures") is not None
                else DEFAULT_UNCLASSIFIED_MEASURES
            ),
            "mitigative_measures": (
                item["mitigative_measures"]
                if item.get("mitigative_measures") is not None
                else DEFAULT_UNCLASSIFIED_MEASURES
            ),
            "likelihood": (
                item["likelihood"] if item.get("likelihood") is not None else 1
            ),
            "impact": item["impact"] if item.get("impact") is not None else 1,
            "risk_factor": (
                item["risk_factor"] if item.get("risk_factor") is not None else 1
            ),
            "likelihood_reasoning": (
                item["likelihood_reasoning"]
                if item.get("likelihood_reasoning") is not None
                else DEFAULT_PENDING_REASONING
            ),
            "impact_reasoning": (
                item["impact_reasoning"]
                if item.get("impact_reasoning") is not None
                else DEFAULT_PENDING_REASONING
            ),
        }

        if item.get("status") is not None:
            payload["status"] = item["status"]
        if "error_message" in item:
            payload["error_message"] = item["error_message"]

        try:
            record = ThreatRecord.model_validate(payload)
            valid_records.append(record)
        except (ValidationError, TypeError, ValueError) as exc:
            logger.warning("Record minaccia #%d non valido: %s", idx + 1, exc)
            errors.append(f"Elemento #{idx + 1}: validazione fallita ({exc})")

    return valid_records, errors


def merge_extracted_assets(
    existing: List[ExtractedAssetRecord],
    new_items: List[ExtractedAssetRecord],
) -> Tuple[List[ExtractedAssetRecord], int]:
    """Merge extracted assets case-insensitively and enrich missing descriptions."""
    return merge_asset_records(existing, new_items)


def _serialize_threat_row(record: ThreatRecord) -> Dict[str, Any]:
    """Convert a ThreatRecord into a flat serializable dictionary."""
    row: Dict[str, Any] = {
        "id": record.id,
        "threat": record.threat,
        "affected_assets": record.affected_assets,
        "security_measures": record.security_measures,
        "preventive_measures": record.preventive_measures,
        "mitigative_measures": record.mitigative_measures,
        "likelihood": record.likelihood,
        "impact": record.impact,
        "risk_factor": record.risk_factor,
        "likelihood_reasoning": record.likelihood_reasoning,
        "impact_reasoning": record.impact_reasoning,
    }
    raw_status = getattr(record, "status", None)
    if raw_status is not None:
        row["status"] = getattr(raw_status, "value", str(raw_status))
    else:
        row["status"] = ""
    return {field: row[field] for field in _THREAT_EXPORT_FIELDS}


def export_threats_to_json(records: List[ThreatRecord]) -> str:
    """Export threat records sorted by descending risk_factor as formatted JSON."""
    sorted_records = sorted(records, key=lambda rec: rec.risk_factor, reverse=True)
    rows = [_serialize_threat_row(rec) for rec in sorted_records]
    return json.dumps(rows, ensure_ascii=False, indent=2)


def export_threats_to_csv(records: List[ThreatRecord]) -> str:
    """Export threat records sorted by descending risk_factor as CSV."""
    sorted_records = sorted(records, key=lambda rec: rec.risk_factor, reverse=True)
    rows = [
        {k: _sanitize_csv_cell(v) for k, v in _serialize_threat_row(rec).items()}
        for rec in sorted_records
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(_THREAT_EXPORT_FIELDS))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def export_assets_to_json(assets: List[ExtractedAssetRecord]) -> str:
    """Export extracted assets as formatted JSON."""
    rows = [{"name": asset.name, "description": asset.description} for asset in assets]
    return json.dumps(rows, ensure_ascii=False, indent=2)


def export_assets_to_csv(assets: List[ExtractedAssetRecord]) -> str:
    """Export extracted assets as CSV."""
    rows = [
        {
            "name": _sanitize_csv_cell(asset.name),
            "description": _sanitize_csv_cell(asset.description),
        }
        for asset in assets
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(_ASSET_EXPORT_FIELDS))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def check_ollama_health(
    base_url: str,
    expected_models: Optional[List[str]] = None,
    timeout: float = 3.0,
) -> Tuple[bool, str]:
    """Check Ollama server reachability and verify that expected models are installed."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        logger.warning("Healthcheck Ollama fallito su %s: %s", url, exc)
        return False, f"Server Ollama non raggiungibile ({base_url}): {exc}"

    if response.status_code != 200:
        return (
            False,
            f"Server Ollama non raggiungibile (HTTP {response.status_code}).",
        )

    try:
        payload = response.json()
    except ValueError as exc:
        return False, f"Risposta non valida dal server Ollama: {exc}"

    installed_entries = payload.get("models", []) if isinstance(payload, dict) else []
    installed_names: List[str] = []
    available_normalized = set()

    for entry in installed_entries:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        installed_names.append(name)
        available_normalized.add(name.lower())
        available_normalized.add(name.split(":", 1)[0].lower())

    if expected_models:
        missing: List[str] = []
        for expected in expected_models:
            cleaned_expected = expected.strip()
            if not cleaned_expected:
                continue
            expected_lower = cleaned_expected.lower()
            expected_base = expected_lower.split(":", 1)[0]
            if (
                expected_lower not in available_normalized
                and expected_base not in available_normalized
            ):
                missing.append(cleaned_expected)

        if missing:
            return (
                False,
                f"Connesso, ma modelli mancanti: {', '.join(missing)}",
            )

    return True, f"Ollama Online ({len(installed_names)} modelli disponibili)"


def supports_kwarg(callable_obj: Any, param_name: str) -> bool:
    """Inspect a callable signature to check whether it accepts a given keyword argument."""
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False

    if param_name in signature.parameters:
        return True

    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )


def get_workspace_paths(
    workspace_id: str,
    base_workspaces_dir: str = "./workspaces",
) -> Dict[str, str]:
    """Return confined directory and file paths for a single isolated workspace."""
    safe_ws = sanitize_workspace_id(workspace_id)
    if not safe_ws:
        raise ValueError("Invalid workspace_id.")

    base_real = os.path.realpath(base_workspaces_dir)
    root_real = os.path.realpath(os.path.join(base_real, safe_ws))
    if (
        os.path.commonpath([base_real, root_real]) != base_real
        or root_real == base_real
    ):
        raise ValueError("Unsafe workspace path.")

    return {
        "root": root_real,
        "session_file": os.path.join(root_real, "session.json"),
        "chats_dir": os.path.join(root_real, "chats"),
        "system_documents_dir": os.path.join(root_real, "system_documents"),
        "rag_documents_dir": os.path.join(root_real, "documents_rag"),
        "chroma_dir": os.path.join(root_real, "chroma_db"),
    }


def save_workspace_rag_documents(
    rag_docs_dir: str,
    text_sources: List[Dict[str, str]],
) -> int:
    """Persist uploaded RAG source files safely inside the workspace's documents_rag folder."""
    from core.rag_engine import RAGEngine

    return RAGEngine.save_source_documents(rag_docs_dir, text_sources)


def seed_workspace_rag_documents(
    rag_docs_dir: str,
    chroma_dir: str,
    base_rag_dir: str,
) -> int:
    """Seed a brand-new workspace's documents_rag folder from base_rag_dir (if present)."""
    if os.path.exists(rag_docs_dir) or os.path.exists(chroma_dir):
        return 0
    if not base_rag_dir or not os.path.isdir(base_rag_dir):
        return 0

    os.makedirs(rag_docs_dir, exist_ok=True)
    base_real = os.path.realpath(base_rag_dir)
    target_dir_real = os.path.realpath(rag_docs_dir)
    copied = 0

    for fname in sorted(os.listdir(base_real)):
        if not fname.lower().endswith((".txt", ".md")):
            continue
        src_path = os.path.realpath(os.path.join(base_real, fname))
        if not os.path.isfile(src_path):
            continue
        try:
            dst_path = ensure_safe_path(
                target_dir_real, os.path.join(target_dir_real, fname)
            )
        except ValueError:
            continue
        shutil.copy2(src_path, dst_path)
        copied += 1

    return copied
