"""Centralized configuration and logging setup for Risk Analysis Bot."""

import logging
import os
from typing import Literal, Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_VALID_LOG_LEVELS: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.FATAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}


def _resolve_kb_dir(configured_dir: str) -> str:
    """Resolve the core KB path with automatic fallback between ./documents_rag and ./knowledge_base."""
    if os.path.exists(configured_dir):
        return configured_dir

    stripped = configured_dir.strip()
    normalized = os.path.normpath(stripped) if stripped else ""

    if normalized == os.path.normpath("./documents_rag") and os.path.exists(
        "./knowledge_base"
    ):
        logger.warning(
            "Configured KB directory '%s' not found; falling back to './knowledge_base'.",
            configured_dir,
        )
        return "./knowledge_base"

    if normalized == os.path.normpath("./knowledge_base") and os.path.exists(
        "./documents_rag"
    ):
        logger.warning(
            "Configured KB directory '%s' not found; falling back to './documents_rag'.",
            configured_dir,
        )
        return "./documents_rag"

    return configured_dir


class Settings(BaseSettings):
    """Validated application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    base_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("OLLAMA_BASE_URL", "BASE_URL"),
    )
    model_name: str = Field(
        default="llama3.1",
        validation_alias=AliasChoices("OLLAMA_MODEL", "MODEL_NAME"),
    )
    embedding_model: str = Field(
        default="nomic-embed-text",
        validation_alias=AliasChoices("EMBEDDING_MODEL", "OLLAMA_EMBEDDING_MODEL"),
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        validation_alias=AliasChoices("LLM_TEMPERATURE", "TEMPERATURE"),
    )
    llm_num_ctx: int = Field(
        default=8192,
        ge=2048,
        validation_alias=AliasChoices("LLM_NUM_CTX", "NUM_CTX"),
    )
    llm_request_timeout: float = Field(
        default=120.0,
        gt=0.0,
        validation_alias=AliasChoices("LLM_REQUEST_TIMEOUT"),
    )
    llm_parallel_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("LLM_PARALLEL_ENABLED"),
    )
    llm_max_workers: int = Field(
        default=2,
        ge=1,
        le=16,
        validation_alias=AliasChoices("LLM_MAX_WORKERS"),
    )
    core_kb_dir: str = Field(
        default="./documents_rag",
        validation_alias=AliasChoices("CORE_KB_DIR"),
        validate_default=True,
    )
    asset_docs_dir: str = Field(
        default="./system_documents",
        validation_alias=AliasChoices("ASSET_DOCS_DIR"),
    )
    chroma_persist_dir: str = Field(
        default="./chroma_db",
        validation_alias=AliasChoices("CHROMA_PERSIST_DIR"),
    )
    session_file: str = Field(
        default="session_backup.json",
        validation_alias=AliasChoices("SESSION_FILE"),
    )
    sessions_dir: str = Field(
        default="./sessions",
        validation_alias=AliasChoices("SESSIONS_DIR"),
    )
    chats_dir: str = Field(
        default="./chats",
        validation_alias=AliasChoices("CHATS_DIR"),
    )
    default_context: str = Field(
        default="",
        validation_alias=AliasChoices("DEFAULT_CONTEXT"),
    )
    rag_score_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("RAG_SCORE_THRESHOLD"),
    )
    asset_extraction_mode: Literal["clustering", "contextual"] = Field(
        default="clustering",
        validation_alias=AliasChoices("ASSET_EXTRACTION_MODE"),
    )
    log_level: str = Field(
        default="INFO",
        validation_alias=AliasChoices("LOG_LEVEL"),
    )

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Normalize base_url and ensure HTTP/HTTPS scheme."""
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'")
        return cleaned

    @field_validator("core_kb_dir")
    @classmethod
    def validate_core_kb_dir(cls, value: str) -> str:
        """Resolve knowledge base path with legacy directory fallback."""
        return _resolve_kb_dir(value)


def get_settings() -> Settings:
    """Instantiate and return validated application settings."""
    return Settings()


settings: Settings = get_settings()


def configure_logging(level: Optional[str] = None) -> None:
    """Configure root logging idempotently, falling back to INFO on invalid level names."""
    effective_name = (
        (level if level is not None and level.strip() else settings.log_level)
        .strip()
        .upper()
    )
    numeric_level = _VALID_LOG_LEVELS.get(effective_name, logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logging.getLogger().setLevel(numeric_level)
    if effective_name not in _VALID_LOG_LEVELS:
        logger.warning(
            "Invalid log level '%s' provided; falling back to INFO.",
            effective_name,
        )


# Historical module-level constants (backward-compatible exports)
BASE_URL: str = settings.base_url
MODEL_NAME: str = settings.model_name
EMBEDDING_MODEL: str = settings.embedding_model
TEMPERATURE: float = settings.temperature
CORE_KB_DIR: str = settings.core_kb_dir
ASSET_DOCS_DIR: str = settings.asset_docs_dir
CHROMA_PERSIST_DIR: str = settings.chroma_persist_dir
SESSION_FILE: str = settings.session_file
CHATS_DIR: str = settings.chats_dir
DEFAULT_CONTEXT: str = settings.default_context

# Operational & RAG module-level constants
LLM_NUM_CTX: int = settings.llm_num_ctx
LLM_REQUEST_TIMEOUT: float = settings.llm_request_timeout
LLM_PARALLEL_ENABLED: bool = settings.llm_parallel_enabled
LLM_MAX_WORKERS: int = settings.llm_max_workers
SESSIONS_DIR: str = settings.sessions_dir
RAG_SCORE_THRESHOLD: float = settings.rag_score_threshold
ASSET_EXTRACTION_MODE: Literal["clustering", "contextual"] = (
    settings.asset_extraction_mode
)
LOG_LEVEL: str = settings.log_level
