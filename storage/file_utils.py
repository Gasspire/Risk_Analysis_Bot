"""Thread-safe atomic JSON I/O, path confinement, and filename sanitization utilities."""

from datetime import datetime
import json
import logging
import os
import re
import tempfile
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, threading.RLock] = {}

_ILLEGAL_CHARS_RE = re.compile(r'[\\/*?:"<>|\x00-\x1f]')
_DOT_RUNS_RE = re.compile(r"\.{2,}")


def get_path_lock(filepath: str) -> threading.RLock:
    """Return a re-entrant lock bound to the normalized real path."""
    key = os.path.realpath(filepath)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def strict_sanitize_name(
    name: str,
    max_length: int = 100,
) -> Optional[str]:
    """Sanitize a user-supplied name into a safe filesystem component, or return None if empty."""
    cleaned = _ILLEGAL_CHARS_RE.sub("", name)
    cleaned = _DOT_RUNS_RE.sub("", cleaned)
    cleaned = cleaned.strip(" .")
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].strip(" .")
    return cleaned or None


def sanitize_safe_name(
    name: str,
    fallback_prefix: str = "chat",
    max_length: int = 100,
) -> str:
    """Sanitize a user-supplied name into a safe filesystem component."""
    cleaned = strict_sanitize_name(name, max_length=max_length)
    if not cleaned:
        return f"{fallback_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return cleaned


def ensure_safe_path(base_dir: str, candidate_path: str) -> str:
    """Verify that candidate_path resolves strictly inside base_dir.

    Raises ValueError if the resolved path escapes base_dir or equals base_dir.
    """
    real_base = os.path.realpath(base_dir)
    real_target = os.path.realpath(candidate_path)
    try:
        common = os.path.commonpath([real_base, real_target])
    except ValueError as exc:
        raise ValueError(
            f"Unsafe path outside base directory: {candidate_path}"
        ) from exc

    if common != real_base or real_target == real_base:
        raise ValueError(f"Unsafe path outside base directory: {candidate_path}")

    return real_target


def atomic_write_json(filepath: str, data: Any, indent: int = 2) -> None:
    """Atomically write JSON data to filepath using temp file, fsync, and os.replace."""
    lock = get_path_lock(filepath)
    abs_path = os.path.abspath(filepath)
    parent_dir = os.path.dirname(abs_path) or "."

    with lock:
        os.makedirs(parent_dir, exist_ok=True)
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent_dir,
                prefix=".tmp_",
                suffix=".json",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                json.dump(data, tmp_file, indent=indent, ensure_ascii=False)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, abs_path)
        except Exception:
            logger.exception("Failed atomic JSON write to '%s'.", abs_path)
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    logger.warning(
                        "Unable to remove temporary file '%s' after failed write.",
                        tmp_path,
                    )
            raise
