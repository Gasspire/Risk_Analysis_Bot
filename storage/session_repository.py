"""Persistent storage repository for Risk Analysis Bot session state."""

import json
import logging
import os
from typing import Optional

import config
from config import SESSION_FILE
from models import SessionStateData
from storage.file_utils import (
    atomic_write_json,
    ensure_safe_path,
    get_path_lock,
    sanitize_safe_name,
)

logger = logging.getLogger(__name__)


class SessionRepository:
    """Persist and restore SessionStateData with atomic writes and optional tenant isolation."""

    def __init__(
        self,
        filepath: str = SESSION_FILE,
        session_id: Optional[str] = None,
        sessions_dir: Optional[str] = None,
    ) -> None:
        self.session_id: Optional[str] = None
        if session_id is None:
            self.filepath = filepath
        else:
            base_sessions_dir = sessions_dir or getattr(
                config, "SESSIONS_DIR", "./sessions"
            )
            safe_session_id = sanitize_safe_name(session_id, fallback_prefix="session")
            candidate = os.path.join(base_sessions_dir, safe_session_id, "session.json")
            self.filepath = ensure_safe_path(base_sessions_dir, candidate)
            self.session_id = safe_session_id

    def save(self, state: SessionStateData) -> None:
        """Serializza l'intero oggetto di stato (inclusa la chat history e lo stato del bot) su disco."""
        atomic_write_json(self.filepath, state.model_dump(), indent=4)

    def load(self, default_context: str = "") -> SessionStateData:
        """Deserializza lo stato dal disco, se presente. Altrimenti restituisce uno stato predefinito."""
        with get_path_lock(self.filepath):
            if os.path.exists(self.filepath):
                try:
                    with open(self.filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        return SessionStateData.model_validate(data)
                except Exception as exc:
                    logger.warning(
                        "Errore durante il caricamento della sessione salvata '%s': %s",
                        self.filepath,
                        exc,
                    )
                    corrupt_path = f"{self.filepath}.corrupt"
                    try:
                        os.replace(self.filepath, corrupt_path)
                        logger.warning(
                            "File di sessione corrotto spostato in '%s'.",
                            corrupt_path,
                        )
                    except OSError as rename_exc:
                        logger.warning(
                            "Impossibile spostare il file corrotto '%s' in '%s': %s",
                            self.filepath,
                            corrupt_path,
                            rename_exc,
                        )

        return SessionStateData(general_context=default_context)
