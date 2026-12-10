import logging
import os
import re
import threading
from typing import Dict, List, Optional

from storage.file_utils import (
    ensure_safe_path,
    read_text_with_fallback,
    save_text_documents_confined,
)

logger = logging.getLogger(__name__)


class SystemDocumentStore:
    """Manage safe storage, listing, reading, and deletion of system documents."""

    ALLOWED_EXTENSIONS = (".txt", ".md")

    def __init__(self, docs_dir: str, workspace_id: Optional[str] = None):
        self._lock = threading.RLock()
        self.workspace_id = workspace_id
        if workspace_id is not None and workspace_id.strip():
            sanitized_ws = re.sub(r"[^a-zA-Z0-9._-]", "_", workspace_id.strip()).strip(
                "._-"
            )
            if not sanitized_ws:
                raise ValueError("Invalid workspace_id.")
            base_real = os.path.realpath(docs_dir)
            self.docs_dir = ensure_safe_path(
                base_real, os.path.join(base_real, sanitized_ws)
            )
        else:
            self.docs_dir = docs_dir
        os.makedirs(self.docs_dir, exist_ok=True)

    def _resolve_confined_path(self, safe_filename: str) -> Optional[str]:
        """Risolve il percorso reale verificando che resti strettamente dentro docs_dir."""
        try:
            return ensure_safe_path(
                self.docs_dir, os.path.join(self.docs_dir, safe_filename)
            )
        except ValueError:
            return None

    def save_uploaded_documents(self, text_sources: List[Dict[str, str]]) -> int:
        """Save uploaded documents into docs_dir and return the number of files written."""
        with self._lock:
            return save_text_documents_confined(
                target_dir=self.docs_dir,
                text_sources=text_sources,
                allowed_extensions=self.ALLOWED_EXTENSIONS,
            )

    def list_documents(self) -> List[str]:
        """Return the sorted list of .txt/.md files in docs_dir."""
        with self._lock:
            if not os.path.exists(self.docs_dir):
                return []
            return sorted(
                fname
                for fname in os.listdir(self.docs_dir)
                if fname.lower().endswith(self.ALLOWED_EXTENSIONS)
                and os.path.isfile(os.path.join(self.docs_dir, fname))
            )

    def delete_document(self, filename: str) -> bool:
        """
        Safely delete an existing document in docs_dir.
        Blocks path traversal or filenames containing path separators.
        """
        if not filename or not filename.strip():
            return False

        stripped = filename.strip()
        safe_name = os.path.basename(stripped)
        if safe_name != stripped or safe_name in (".", ".."):
            logger.warning(
                "Blocked deletion attempt with invalid path: %s",
                filename,
            )
            return False

        with self._lock:
            target_path = self._resolve_confined_path(safe_name)
            if not target_path or not os.path.isfile(target_path):
                return False

            os.remove(target_path)
            logger.info("Deleted document from docs_dir: %s", safe_name)
            return True

    @staticmethod
    def _read_text_file(fpath: str) -> str:
        """Legge un file di testo provando UTF-8 (con BOM) e fallback CP1252."""
        return (
            read_text_with_fallback(
                fpath, encodings=("utf-8-sig", "cp1252"), fallback_errors="replace"
            )
            or ""
        )

    def load_documents_text(self, extra_text: str = "") -> str:
        """
        Legge tutti i file .txt e .md in docs_dir e li concatena
        con eventuale testo aggiuntivo.
        """
        texts: List[str] = []

        if extra_text and extra_text.strip():
            texts.append(extra_text.strip())

        with self._lock:
            if os.path.exists(self.docs_dir):
                for fname in sorted(os.listdir(self.docs_dir)):
                    if not fname.lower().endswith(self.ALLOWED_EXTENSIONS):
                        continue
                    fpath = self._resolve_confined_path(fname)
                    if fpath and os.path.isfile(fpath):
                        content = self._read_text_file(fpath).strip()
                        if content:
                            texts.append(content)

        return "\n\n".join(texts)
