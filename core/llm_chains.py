from typing import Any, Dict, Optional, Type

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from pydantic import BaseModel

import config
from config import BASE_URL, MODEL_NAME, TEMPERATURE
from core import schemas as core_schemas
import prompt


class LLMChainFactory:
    """Factory for modular initialization of LangChain chains and LLM clients."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        temperature: float = TEMPERATURE,
        base_url: str = BASE_URL,
        num_ctx: Optional[int] = None,
        request_timeout: Optional[float] = None,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.base_url = base_url
        self.num_ctx: int = (
            num_ctx if num_ctx is not None else getattr(config, "LLM_NUM_CTX", 8192)
        )
        self.request_timeout: float = (
            request_timeout
            if request_timeout is not None
            else getattr(config, "LLM_REQUEST_TIMEOUT", 120.0)
        )

    def get_llm(
        self,
        num_predict: int = 800,
        json_format: bool = False,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> ChatOllama:
        """Crea un'istanza di ChatOllama configurata."""
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature if temperature is None else temperature,
            "base_url": self.base_url,
            "num_ctx": self.num_ctx if num_ctx is None else num_ctx,
            "num_predict": num_predict,
            "client_kwargs": {"timeout": self.request_timeout},
        }
        if json_format:
            kwargs["format"] = "json"
        if seed is not None:
            kwargs["seed"] = seed

        return ChatOllama(**kwargs)

    def _build_chain(
        self,
        system_prompt: str,
        human_prompt: str,
        schema_cls: Optional[Type[BaseModel]] = None,
        partials: Optional[Dict[str, Any]] = None,
        **llm_kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Build a ChatPromptTemplate | ChatOllama runnable with optional partials and structured output."""
        llm = self.get_llm(**llm_kwargs)
        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", human_prompt),
            ]
        )
        if partials:
            tmpl = tmpl.partial(**partials)
        if schema_cls is not None:
            return tmpl | llm.with_structured_output(schema_cls)
        return tmpl | llm

    def get_classification_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.CLASSIFICATION_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_CLASSIFICATION,
            schema_cls=core_schemas.TypeOfMeasures,
            partials={"classification_examples": prompt.CLASSIFICATION_EXAMPLES},
        )

    def get_likelihood_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.LIKELIHOOD_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_LIKELIHOOD,
            schema_cls=core_schemas.LikelihoodOutput,
            partials={"likelihood_examples": prompt.LIKELIHOOD_EXAMPLES},
        )

    def get_impact_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.IMPACT_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_IMPACT,
            schema_cls=core_schemas.ImpactOutput,
            partials={"impact_examples": prompt.IMPACT_EXAMPLES},
        )

    def get_synthesis_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.SYNTHESIS_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_SYNTHESIS,
            schema_cls=core_schemas.SynthesisOutput,
        )

    def get_intent_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.INTENT_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_USER_INPUT,
            schema_cls=core_schemas.IntentOutput,
            partials={"intent_examples": prompt.INTENT_EXAMPLES},
            num_predict=300,
        )

    def get_rag_info_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.RAG_INFO_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_RAG_INFO,
        )

    def get_asset_extraction_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.ASSET_EXTRACTION_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_ASSET_EXTRACTION,
            schema_cls=core_schemas.AssetExtractionOutput,
            partials={"asset_extraction_examples": prompt.ASSET_EXTRACTION_EXAMPLES},
            num_predict=2048,
            temperature=0.0,
            seed=42,
            num_ctx=max(self.num_ctx, 8192),
        )

    def get_asset_description_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.ASSET_DESCRIPTION_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_ASSET_DESCRIPTION,
            schema_cls=core_schemas.AssetDescriptionsOutput,
            partials={"asset_description_examples": prompt.ASSET_DESCRIPTION_EXAMPLES},
            num_predict=2048,
            temperature=0.0,
            seed=42,
            num_ctx=max(self.num_ctx, 8192),
        )

    def get_contextual_asset_extraction_chain(self) -> Runnable[Any, Any]:
        return self._build_chain(
            system_prompt=prompt.CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT,
            human_prompt=prompt.HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION,
            schema_cls=core_schemas.AssetDescriptionsOutput,
            partials={"contextual_asset_examples": prompt.CONTEXTUAL_ASSET_EXAMPLES},
            num_predict=2048,
            temperature=0.0,
            seed=42,
            num_ctx=max(self.num_ctx, 8192),
        )
