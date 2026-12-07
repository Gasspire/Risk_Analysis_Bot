from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama

import config
from config import BASE_URL, MODEL_NAME, TEMPERATURE
import models
import prompt


class LLMChainFactory:
    """
    Fabbrica per l'inizializzazione modulare delle catene LangChain e dei client LLM.
    Evita istanziazioni globali incontrollate e consente la riconfigurazione dinamica.
    """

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

    def get_classification_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm()

        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.CLASSIFICATION_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_CLASSIFICATION),
            ]
        ).partial(classification_examples=prompt.CLASSIFICATION_EXAMPLES)

        return tmpl | llm.with_structured_output(models.TypeOfMeasures)

    def get_likelihood_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm()

        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.LIKELIHOOD_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_LIKELIHOOD),
            ]
        ).partial(likelihood_examples=prompt.LIKELIHOOD_EXAMPLES)
        return tmpl | llm.with_structured_output(models.LikelihoodOutput)

    def get_impact_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm()

        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.IMPACT_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_IMPACT),
            ]
        ).partial(impact_examples=prompt.IMPACT_EXAMPLES)
        return tmpl | llm.with_structured_output(models.ImpactOutput)

    def get_synthesis_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm()

        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.SYNTHESIS_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_SYNTHESIS),
            ]
        )
        return tmpl | llm.with_structured_output(models.SynthesisOutput)

    def get_intent_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm(num_predict=300)
        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.INTENT_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_USER_INPUT),
            ]
        ).partial(intent_examples=prompt.INTENT_EXAMPLES)
        return tmpl | llm.with_structured_output(models.IntentOutput)

    def get_rag_info_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm()
        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.RAG_INFO_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_RAG_INFO),
            ]
        )
        return tmpl | llm

    def get_asset_extraction_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm(
            num_predict=2048,
            temperature=0.0,
            seed=42,
            num_ctx=max(self.num_ctx, 8192),
        )
        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.ASSET_EXTRACTION_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_ASSET_EXTRACTION),
            ]
        ).partial(asset_extraction_examples=prompt.ASSET_EXTRACTION_EXAMPLES)
        return tmpl | llm.with_structured_output(models.AssetExtractionOutput)

    def get_asset_description_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm(
            num_predict=2048,
            temperature=0.0,
            seed=42,
            num_ctx=max(self.num_ctx, 8192),
        )
        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.ASSET_DESCRIPTION_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_ASSET_DESCRIPTION),
            ]
        ).partial(asset_description_examples=prompt.ASSET_DESCRIPTION_EXAMPLES)
        return tmpl | llm.with_structured_output(models.AssetDescriptionsOutput)

    def get_contextual_asset_extraction_chain(self) -> Runnable[Any, Any]:
        llm = self.get_llm(
            num_predict=2048,
            temperature=0.0,
            seed=42,
            num_ctx=max(self.num_ctx, 8192),
        )
        tmpl = ChatPromptTemplate.from_messages(
            [
                ("system", prompt.CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT),
                ("human", prompt.HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION),
            ]
        ).partial(contextual_asset_examples=prompt.CONTEXTUAL_ASSET_EXAMPLES)
        return tmpl | llm.with_structured_output(models.AssetDescriptionsOutput)
