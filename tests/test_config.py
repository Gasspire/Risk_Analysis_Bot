"""Unit tests for centralized configuration, environment aliases, KB resolution, and logging."""

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

import config
from config import Settings, _resolve_kb_dir, configure_logging, get_settings

_ALL_CONFIG_ENV_KEYS: tuple[str, ...] = (
    "OLLAMA_BASE_URL",
    "BASE_URL",
    "OLLAMA_MODEL",
    "MODEL_NAME",
    "EMBEDDING_MODEL",
    "OLLAMA_EMBEDDING_MODEL",
    "LLM_TEMPERATURE",
    "TEMPERATURE",
    "LLM_NUM_CTX",
    "NUM_CTX",
    "LLM_REQUEST_TIMEOUT",
    "LLM_PARALLEL_ENABLED",
    "LLM_MAX_WORKERS",
    "CORE_KB_DIR",
    "ASSET_DOCS_DIR",
    "CHROMA_PERSIST_DIR",
    "SESSION_FILE",
    "SESSIONS_DIR",
    "CHATS_DIR",
    "DEFAULT_CONTEXT",
    "RAG_SCORE_THRESHOLD",
    "ASSET_EXTRACTION_MODE",
    "LOG_LEVEL",
)


def _clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all configuration environment variables for deterministic testing."""
    for key in _ALL_CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_settings_safe_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify safe defaults when no .env or environment overrides are present."""
    _clear_config_env(monkeypatch)

    cfg = Settings(_env_file=None)

    assert cfg.base_url == "http://localhost:11434"
    assert cfg.model_name == "llama3.1"
    assert cfg.embedding_model == "nomic-embed-text"
    assert cfg.temperature == 0.1
    assert cfg.llm_num_ctx == 8192
    assert cfg.llm_request_timeout == 120.0
    assert cfg.llm_parallel_enabled is False
    assert cfg.llm_max_workers == 2
    assert cfg.core_kb_dir == "./documents_rag"
    assert cfg.asset_docs_dir == "./system_documents"
    assert cfg.chroma_persist_dir == "./chroma_db"
    assert cfg.session_file == "session_backup.json"
    assert cfg.sessions_dir == "./sessions"
    assert cfg.chats_dir == "./chats"
    assert cfg.default_context == ""
    assert cfg.rag_score_threshold == 0.35
    assert cfg.asset_extraction_mode == "clustering"
    assert cfg.log_level == "INFO"


def test_settings_env_overrides_modern_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variable overrides using modern canonical names."""
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_BASE_URL", "  https://ollama.example.local:11434/// ")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:14b")
    monkeypatch.setenv("EMBEDDING_MODEL", "mxbai-embed-large")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_NUM_CTX", "16384")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "240.5")
    monkeypatch.setenv("LLM_PARALLEL_ENABLED", "true")
    monkeypatch.setenv("LLM_MAX_WORKERS", "4")
    monkeypatch.setenv("RAG_SCORE_THRESHOLD", "0.55")
    monkeypatch.setenv("ASSET_EXTRACTION_MODE", "contextual")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    cfg = Settings(_env_file=None)

    assert cfg.base_url == "https://ollama.example.local:11434"
    assert cfg.model_name == "qwen2.5:14b"
    assert cfg.embedding_model == "mxbai-embed-large"
    assert cfg.temperature == 0.7
    assert cfg.llm_num_ctx == 16384
    assert cfg.llm_request_timeout == 240.5
    assert cfg.llm_parallel_enabled is True
    assert cfg.llm_max_workers == 4
    assert cfg.rag_score_threshold == 0.55
    assert cfg.asset_extraction_mode == "contextual"
    assert cfg.log_level == "DEBUG"


def test_settings_env_overrides_legacy_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify backward compatibility with legacy environment variable aliases."""
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("MODEL_NAME", "mistral-nemo")
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "all-minilm")
    monkeypatch.setenv("TEMPERATURE", "0.3")
    monkeypatch.setenv("NUM_CTX", "4096")

    cfg = Settings(_env_file=None)

    assert cfg.base_url == "http://127.0.0.1:11434"
    assert cfg.model_name == "mistral-nemo"
    assert cfg.embedding_model == "all-minilm"
    assert cfg.temperature == 0.3
    assert cfg.llm_num_ctx == 4096


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"base_url": "ftp://invalid"},
        {"base_url": "localhost:11434"},
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"llm_num_ctx": 1024},
        {"llm_request_timeout": 0.0},
        {"llm_max_workers": 0},
        {"llm_max_workers": 32},
        {"rag_score_threshold": 1.5},
        {"rag_score_threshold": -0.2},
        {"asset_extraction_mode": "invalid"},
    ],
)
def test_settings_validation_errors(
    monkeypatch: pytest.MonkeyPatch, invalid_kwargs: dict[str, object]
) -> None:
    """Verify Pydantic raises ValidationError on out-of-range or malformed fields."""
    _clear_config_env(monkeypatch)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **invalid_kwargs)  # type: ignore[arg-type]


def test_resolve_kb_dir_fallback_to_knowledge_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback to ./knowledge_base when ./documents_rag is missing and ./knowledge_base exists."""
    _clear_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "knowledge_base").mkdir()

    assert _resolve_kb_dir("./documents_rag") == "./knowledge_base"
    cfg = Settings(_env_file=None)
    assert cfg.core_kb_dir == "./knowledge_base"


def test_resolve_kb_dir_fallback_to_documents_rag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback to ./documents_rag when ./knowledge_base is missing and ./documents_rag exists."""
    _clear_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "documents_rag").mkdir()

    assert _resolve_kb_dir("./knowledge_base") == "./documents_rag"
    monkeypatch.setenv("CORE_KB_DIR", "./knowledge_base")
    cfg = Settings(_env_file=None)
    assert cfg.core_kb_dir == "./documents_rag"


def test_resolve_kb_dir_preserves_existing_or_custom_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve configured directory when it exists or when no fallback target exists."""
    monkeypatch.chdir(tmp_path)

    # Neither directory exists -> keep configured path
    assert _resolve_kb_dir("./documents_rag") == "./documents_rag"
    assert _resolve_kb_dir("./custom_kb") == "./custom_kb"
    assert _resolve_kb_dir("") == ""

    # Both exist -> keep explicitly configured path
    (tmp_path / "documents_rag").mkdir()
    (tmp_path / "knowledge_base").mkdir()
    assert _resolve_kb_dir("./knowledge_base") == "./knowledge_base"
    assert _resolve_kb_dir("./documents_rag") == "./documents_rag"


def test_configure_logging_and_module_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify idempotent logging configuration, invalid level fallback, and all module exports."""
    root_logger = logging.getLogger()
    previous_level = root_logger.level

    try:
        configure_logging("DEBUG")
        assert root_logger.level == logging.DEBUG

        configure_logging("NOT_A_LEVEL")
        assert root_logger.level == logging.INFO

        configure_logging()
        assert root_logger.level == logging.INFO
    finally:
        root_logger.setLevel(previous_level)

    _clear_config_env(monkeypatch)
    fresh = get_settings()
    assert isinstance(fresh, Settings)

    expected_exports = (
        "BASE_URL",
        "MODEL_NAME",
        "EMBEDDING_MODEL",
        "TEMPERATURE",
        "CORE_KB_DIR",
        "ASSET_DOCS_DIR",
        "CHROMA_PERSIST_DIR",
        "SESSION_FILE",
        "CHATS_DIR",
        "DEFAULT_CONTEXT",
        "LLM_NUM_CTX",
        "LLM_REQUEST_TIMEOUT",
        "LLM_PARALLEL_ENABLED",
        "LLM_MAX_WORKERS",
        "SESSIONS_DIR",
        "RAG_SCORE_THRESHOLD",
        "ASSET_EXTRACTION_MODE",
        "LOG_LEVEL",
    )
    for attr in expected_exports:
        assert hasattr(config, attr), f"Missing required export: {attr}"
