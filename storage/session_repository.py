"""Persistent storage repository for Risk Analysis Bot session state."""

import json
import logging
import os

from config import SESSION_FILE
from models import SessionStateData
from storage.file_utils import (
    atomic_write_json,
    get_path_lock,
)

logger = logging.getLogger(__name__)


class SessionRepository:
    """Persist and restore SessionStateData with atomic JSON writes."""

    def __init__(self, filepath: str = SESSION_FILE) -> None:
        self.filepath = filepath

    def save(self, state: SessionStateData) -> None:
        """Serializza l'intero oggetto di stato (inclusa la chat history e lo stato del bot) su disco."""
        atomic_write_json(self.filepath, state.model_dump(), indent=4)

    def load(self, default_context: str = "") -> SessionStateData:
        """Deserialize state from disk if present; otherwise return a default state."""
        with get_path_lock(self.filepath):
            if os.path.exists(self.filepath):
                try:
                    with open(self.filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        return SessionStateData.model_validate(data)
                except Exception as exc:
                    logger.warning(
                        "Error loading saved session '%s': %s",
                        self.filepath,
                        exc,
                    )
                    corrupt_path = f"{self.filepath}.corrupt"
                    try:
                        os.replace(self.filepath, corrupt_path)
                        logger.warning(
                            "Moved corrupt session file to '%s'.",
                            corrupt_path,
                        )
                    except OSError as rename_exc:
                        logger.warning(
                            "Unable to move corrupt file '%s' to '%s': %s",
                            self.filepath,
                            corrupt_path,
                            rename_exc,
                        )

        return SessionStateData(general_context=default_context)
