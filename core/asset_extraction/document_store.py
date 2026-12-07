import logging
import os
import re
import tempfile
import threading
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class SystemDocumentStore:
    """Gestisce salvataggio, elenco, lettura ed eliminazione sicura dei documenti di sistema."""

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
            ws_real = os.path.realpath(os.path.join(base_real, sanitized_ws))
            try:
                common = os.path.commonpath([base_real, ws_real])
            except ValueError as exc:
                raise ValueError("Invalid workspace_id path.") from exc
            if common != base_real or ws_real == base_real:
                raise ValueError("Invalid workspace_id path.")
            self.docs_dir = ws_real
        else:
            self.docs_dir = docs_dir
        os.makedirs(self.docs_dir, exist_ok=True)

    def _resolve_confined_path(self, safe_filename: str) -> Optional[str]:
        """Risolve il percorso reale verificando che resti strettamente dentro docs_dir."""
        base_real = os.path.realpath(self.docs_dir)
        target_real = os.path.realpath(os.path.join(base_real, safe_filename))
        try:
            common = os.path.commonpath([base_real, target_real])
        except ValueError:
            return None
        if common != base_real or target_real == base_real:
            return None
        return target_real

    def save_uploaded_documents(self, text_sources: List[Dict[str, str]]) -> int:
        """
        Salva i documenti caricati nella directory docs_dir.
        Ogni elemento ha formato {"content": str, "source_name": str}.
        Restituisce il numero di file salvati.
        """
        if not text_sources:
            return 0

        with self._lock:
            os.makedirs(self.docs_dir, exist_ok=True)
            saved_count = 0

            for src in text_sources:
                content = src.get("content", "").strip()
                if not content:
                    continue

                raw_name = src.get("source_name", "document.txt")
                safe_name = os.path.basename(raw_name.strip()) or "document.txt"
                if not safe_name.lower().endswith(self.ALLOWED_EXTENSIONS):
                    safe_name += ".txt"

                target_path = self._resolve_confined_path(safe_name)
                if not target_path:
                    logger.warning(
                        "Tentativo di salvataggio fuori dalla directory consentita bloccato: %s",
                        raw_name,
                    )
                    continue

                tmp_path: Optional[str] = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        dir=self.docs_dir,
                        delete=False,
                        prefix=".tmp_",
                    ) as handle:
                        tmp_path = handle.name
                        handle.write(content)
                    os.replace(tmp_path, target_path)
                except Exception:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    raise
                saved_count += 1

            return saved_count

    def list_documents(self) -> List[str]:
        """Restituisce l'elenco ordinato dei file .txt/.md presenti in docs_dir."""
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
        Elimina un documento esistente in docs_dir in modo sicuro.
        Blocca path traversal o nomi contenenti separatori di percorso.
        """
        if not filename or not filename.strip():
            return False

        stripped = filename.strip()
        safe_name = os.path.basename(stripped)
        if safe_name != stripped or safe_name in (".", ".."):
            logger.warning(
                "Tentativo di eliminazione con percorso non valido bloccato: %s",
                filename,
            )
            return False

        with self._lock:
            target_path = self._resolve_confined_path(safe_name)
            if not target_path or not os.path.isfile(target_path):
                return False

            os.remove(target_path)
            logger.info("Documento eliminato da docs_dir: %s", safe_name)
            return True

    @staticmethod
    def _read_text_file(fpath: str) -> str:
        """Legge un file di testo provando UTF-8 (con BOM) e fallback CP1252."""
        with open(fpath, "rb") as handle:
            raw = handle.read()
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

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
