"""Thread-safe atomic JSON I/O, path confinement, and filename sanitization utilities."""

from datetime import datetime
import json
import logging
import os
import re
import tempfile
import threading
from typing import IO, Any, Callable, Dict, List, Optional, Tuple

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


def _atomic_write(
    filepath: str,
    writer_fn: Callable[[IO[str]], None],
    suffix: str = ".tmp",
) -> None:
    """Atomically write text content via temp file, flush, fsync, and os.replace."""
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
                suffix=suffix,
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                writer_fn(tmp_file)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, abs_path)
        except Exception:
            logger.exception("Failed atomic write to '%s'.", abs_path)
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    logger.warning(
                        "Unable to remove temporary file '%s' after failed write.",
                        tmp_path,
                    )
            raise


def atomic_write_json(filepath: str, data: Any, indent: int = 2) -> None:
    """Atomically write JSON data to filepath using temp file, fsync, and os.replace."""
    _atomic_write(
        filepath,
        lambda handle: json.dump(data, handle, indent=indent, ensure_ascii=False),
        suffix=".json",
    )


def atomic_write_text(filepath: str, content: str) -> None:
    """Atomically write UTF-8 text to filepath using temp file, fsync, and os.replace."""
    _atomic_write(
        filepath,
        lambda handle: handle.write(content),
        suffix=".txt",
    )


def decode_text_bytes(
    raw_bytes: bytes,
    encodings: Tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1"),
    fallback_errors: Optional[str] = "replace",
) -> Optional[str]:
    """Decode bytes trying encodings in order; optionally fall back or return None."""
    for encoding in encodings:
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    if fallback_errors is not None:
        return raw_bytes.decode(encodings[-1], errors=fallback_errors)
    return None


def read_text_with_fallback(
    filepath: str,
    encodings: Tuple[str, ...] = ("utf-8-sig", "cp1252"),
    fallback_errors: Optional[str] = None,
) -> Optional[str]:
    """Read a text file trying encodings in order, returning None on I/O or decode failure."""
    try:
        with open(filepath, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        logger.warning("Failed to read file '%s': %s", filepath, exc)
        return None

    decoded = decode_text_bytes(
        raw, encodings=encodings, fallback_errors=fallback_errors
    )
    if decoded is None:
        logger.warning(
            "Skipping unreadable file '%s': unsupported text encoding.", filepath
        )
    return decoded


def save_text_documents_confined(
    target_dir: str,
    text_sources: List[Dict[str, str]],
    allowed_extensions: Tuple[str, ...] = (".txt", ".md"),
) -> int:
    """Safely sanitize filenames, enforce path confinement, and atomically write text sources."""
    if not text_sources or not target_dir:
        return 0

    os.makedirs(target_dir, exist_ok=True)
    base_real = os.path.realpath(target_dir)
    saved_count = 0

    for src in text_sources:
        content = (src.get("content") or "").strip()
        if not content:
            continue

        raw_name = src.get("source_name") or "document.txt"
        safe_name = os.path.basename(raw_name.strip()) or "document.txt"
        if not safe_name.lower().endswith(allowed_extensions):
            safe_name += ".txt"

        try:
            target_real = ensure_safe_path(
                base_real, os.path.join(base_real, safe_name)
            )
        except ValueError:
            logger.warning(
                "Blocked save attempt outside allowed directory: %s",
                raw_name,
            )
            continue

        atomic_write_text(target_real, content)
        saved_count += 1

    return saved_count
