"""Persistent storage repository for chat conversations."""

from datetime import datetime
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

from config import CHATS_DIR
from storage.file_utils import (
    atomic_write_json,
    ensure_safe_path,
    get_path_lock,
    sanitize_safe_name,
    strict_sanitize_name,
)

logger = logging.getLogger(__name__)


class ChatRepository:
    """Manage chat JSON files with atomic writes, path confinement, and optional session isolation."""

    def __init__(
        self,
        chats_dir: str = CHATS_DIR,
        session_id: Optional[str] = None,
    ) -> None:
        self.session_id: Optional[str] = None
        if session_id is None:
            self.chats_dir = chats_dir
        else:
            safe_session_id = sanitize_safe_name(session_id, fallback_prefix="session")
            candidate_dir = os.path.join(chats_dir, safe_session_id)
            self.chats_dir = ensure_safe_path(chats_dir, candidate_dir)
            self.session_id = safe_session_id

        os.makedirs(self.chats_dir, exist_ok=True)

    def _sanitize_filename(self, name: str) -> str:
        """Rimuove caratteri non validi per i filesystem Windows/Linux."""
        return sanitize_safe_name(name, fallback_prefix="chat")

    def _get_path(self, name: str) -> str:
        sanitized = self._sanitize_filename(name)
        if not sanitized.endswith(".json"):
            sanitized += ".json"
        candidate = os.path.join(self.chats_dir, sanitized)
        return ensure_safe_path(self.chats_dir, candidate)

    def list_chats(self) -> List[str]:
        """
        Restituisce l'elenco dei nomi delle chat disponibili (senza estensione .json),
        ordinati per data di ultima modifica (dal più recente al più vecchio).
        """
        if not os.path.exists(self.chats_dir):
            return []

        entries: List[Tuple[str, float]] = []
        for filename in os.listdir(self.chats_dir):
            if not filename.endswith(".json") or filename.startswith(".tmp_"):
                continue
            full_path = os.path.join(self.chats_dir, filename)
            try:
                if os.path.isfile(full_path):
                    entries.append((filename, os.path.getmtime(full_path)))
            except OSError:
                continue

        # Ordina per tempo di ultima modifica decrescente
        entries.sort(key=lambda item: item[1], reverse=True)

        return [os.path.splitext(filename)[0] for filename, _ in entries]

    def load_chat(self, name: str) -> List[Dict[str, str]]:
        """Carica la cronologia messaggi dal file corrispondente."""
        filepath = self._get_path(name)
        with get_path_lock(filepath):
            if not os.path.exists(filepath):
                return []

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
                    if isinstance(data, dict) and "messages" in data:
                        return data.get("messages", [])
            except Exception as exc:
                logger.warning(
                    "Errore durante il caricamento della chat '%s': %s", name, exc
                )

        return []

    def save_chat(self, name: str, messages: List[Dict[str, str]]) -> None:
        """Salva la cronologia messaggi nel file specificato."""
        filepath = self._get_path(name)
        try:
            atomic_write_json(filepath, messages, indent=2)
        except Exception as exc:
            logger.error("Errore durante il salvataggio della chat '%s': %s", name, exc)

    def create_chat(self, custom_name: Optional[str] = None) -> str:
        """
        Crea un nuovo file di chat vuoto. Se il nome non è specificato,
        usa una convenzione temporale (es. Chat_2026-11-02_11-50-00).
        Restituisce il nome assegnato (senza estensione).
        """
        if custom_name and custom_name.strip():
            base_name = self._sanitize_filename(custom_name.strip())
        else:
            base_name = f"Chat_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

        with get_path_lock(self.chats_dir):
            final_name = base_name
            counter = 1
            while os.path.exists(self._get_path(final_name)):
                final_name = f"{base_name}_{counter}"
                counter += 1

            self.save_chat(final_name, [])
            return final_name

    def delete_chat(self, name: str) -> bool:
        """Elimina il file della chat specificata."""
        filepath = self._get_path(name)
        with get_path_lock(filepath):
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                    return True
                except Exception as exc:
                    logger.error(
                        "Errore durante l'eliminazione della chat '%s': %s", name, exc
                    )
        return False

    def rename_chat(self, old_name: str, new_name: str) -> Tuple[bool, str]:
        """
        Rinomina una chat esistente.
        Restituisce una tupla (successo: bool, nome_finale_o_errore: str).
        """
        clean_new = strict_sanitize_name(new_name)
        if clean_new is None:
            return (
                False,
                "Il nuovo nome non è valido o contiene solo caratteri non ammessi.",
            )

        old_path = self._get_path(old_name)
        new_path = self._get_path(clean_new)

        lock_paths = sorted({os.path.abspath(old_path), os.path.abspath(new_path)})
        first_lock = get_path_lock(lock_paths[0])
        second_lock = get_path_lock(lock_paths[1]) if len(lock_paths) > 1 else None

        with first_lock:
            if second_lock is not None:
                second_lock.acquire()
            try:
                if not os.path.exists(old_path):
                    return False, f"La chat '{old_name}' non esiste."

                if os.path.abspath(old_path) == os.path.abspath(new_path):
                    return True, clean_new

                if os.path.exists(new_path):
                    return False, f"Esiste già una chat con il nome '{clean_new}'."

                try:
                    os.replace(old_path, new_path)
                    return True, clean_new
                except Exception as exc:
                    logger.error(
                        "Errore durante la rinomina della chat '%s' -> '%s': %s",
                        old_name,
                        clean_new,
                        exc,
                    )
                    return False, f"Errore durante la rinomina del file: {exc}"
            finally:
                if second_lock is not None:
                    second_lock.release()
