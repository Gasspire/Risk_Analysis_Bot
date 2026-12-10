from unittest.mock import MagicMock, patch
import pytest
import models
from core.llm_chains import LLMChainFactory
from core.llm_utils import invoke_with_retry


@patch("core.llm_chains.ChatOllama")
def test_get_llm_options(mock_chat_ollama):
    factory = LLMChainFactory(
        model_name="llama3.1", temperature=0.2, base_url="http://localhost:11434"
    )

    factory.get_llm()
    mock_chat_ollama.assert_called_with(
        model="llama3.1",
        temperature=0.2,
        base_url="http://localhost:11434",
        num_ctx=8192,
        num_predict=800,
        client_kwargs={"timeout": 120.0},
    )

    factory.get_llm(num_predict=1024, json_format=True, temperature=0.0, seed=42)
    mock_chat_ollama.assert_called_with(
        model="llama3.1",
        temperature=0.0,
        base_url="http://localhost:11434",
        num_ctx=8192,
        num_predict=1024,
        client_kwargs={"timeout": 120.0},
        format="json",
        seed=42,
    )


@patch("core.llm_chains.ChatOllama")
def test_num_ctx_custom_factory_and_override(mock_chat_ollama):
    factory = LLMChainFactory(
        model_name="llama3.1",
        temperature=0.1,
        base_url="http://localhost:11434",
        num_ctx=16384,
        request_timeout=45.0,
    )
    assert factory.num_ctx == 16384
    assert factory.request_timeout == 45.0

    factory.get_llm()
    mock_chat_ollama.assert_called_with(
        model="llama3.1",
        temperature=0.1,
        base_url="http://localhost:11434",
        num_ctx=16384,
        num_predict=800,
        client_kwargs={"timeout": 45.0},
    )

    factory.get_llm(num_ctx=12288)
    mock_chat_ollama.assert_called_with(
        model="llama3.1",
        temperature=0.1,
        base_url="http://localhost:11434",
        num_ctx=12288,
        num_predict=800,
        client_kwargs={"timeout": 45.0},
    )


@patch("core.llm_chains.ChatOllama")
def test_asset_chains_enforce_minimum_num_ctx_8192(mock_chat_ollama):
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = MagicMock()
    mock_chat_ollama.return_value = mock_llm

    small_ctx_factory = LLMChainFactory(num_ctx=4096)
    small_ctx_factory.get_asset_extraction_chain()
    assert mock_chat_ollama.call_args.kwargs["num_ctx"] == 8192

    small_ctx_factory.get_asset_description_chain()
    assert mock_chat_ollama.call_args.kwargs["num_ctx"] == 8192

    large_ctx_factory = LLMChainFactory(num_ctx=16384)
    large_ctx_factory.get_asset_extraction_chain()
    assert mock_chat_ollama.call_args.kwargs["num_ctx"] == 16384


@patch("core.llm_chains.ChatOllama")
def test_get_contextual_asset_extraction_chain(mock_chat_ollama):
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = MagicMock()
    mock_chat_ollama.return_value = mock_llm

    small_ctx_factory = LLMChainFactory(num_ctx=4096, temperature=0.4)
    chain = small_ctx_factory.get_contextual_asset_extraction_chain()
    assert chain is not None
    assert mock_chat_ollama.call_args.kwargs["num_ctx"] >= 8192
    assert mock_chat_ollama.call_args.kwargs["num_ctx"] == 8192
    assert mock_chat_ollama.call_args.kwargs["temperature"] == 0.0
    assert mock_chat_ollama.call_args.kwargs["seed"] == 42
    assert mock_chat_ollama.call_args.kwargs["num_predict"] == 2048
    mock_llm.with_structured_output.assert_called_with(models.AssetDescriptionsOutput)

    large_ctx_factory = LLMChainFactory(num_ctx=16384)
    large_ctx_factory.get_contextual_asset_extraction_chain()
    assert mock_chat_ollama.call_args.kwargs["num_ctx"] == 16384


@patch("core.llm_chains.ChatOllama")
def test_chain_builders(mock_chat_ollama):
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = MagicMock()
    mock_chat_ollama.return_value = mock_llm

    factory = LLMChainFactory()

    assert factory.get_classification_chain() is not None
    assert factory.get_likelihood_chain() is not None
    assert factory.get_impact_chain() is not None
    assert factory.get_synthesis_chain() is not None
    assert factory.get_intent_chain() is not None
    assert factory.get_rag_info_chain() is not None
    assert factory.get_asset_extraction_chain() is not None
    assert factory.get_asset_description_chain() is not None
    assert factory.get_contextual_asset_extraction_chain() is not None

    assert mock_llm.with_structured_output.call_count == 8


def test_invoke_with_retry_handles_transient_error_and_none():
    chain = MagicMock()
    chain.invoke.side_effect = [RuntimeError("Transient"), "ok"]
    assert invoke_with_retry(chain, {"k": "v"}, max_retries=2) == "ok"
    assert chain.invoke.call_count == 2

    chain_none = MagicMock()
    chain_none.invoke.return_value = None
    with pytest.raises(ValueError, match="empty structured output"):
        invoke_with_retry(chain_none, {}, max_retries=1)
    assert invoke_with_retry(chain_none, {}, max_retries=1, allow_none=True) is None
