"""Segregated typing.Protocol contracts enforcing Dependency Inversion across layers."""

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

from langchain_core.runnables import Runnable

from models import SessionStateData, ThreatRecord

if TYPE_CHECKING:
    from core.asset_extraction import AssetExtractionPipelineResult


@runtime_checkable
class SessionStoreProtocol(Protocol):
    """Contract for session state persistence repositories."""

    def load(self, default_context: str = "") -> SessionStateData: ...

    def save(self, state: SessionStateData) -> None: ...


@runtime_checkable
class ChatStoreProtocol(Protocol):
    """Contract for multi-chat history persistence repositories."""

    def list_chats(self) -> List[str]: ...

    def load_chat(self, name: str) -> List[Dict[str, str]]: ...

    def save_chat(self, name: str, messages: List[Dict[str, str]]) -> None: ...

    def create_chat(self, custom_name: Optional[str] = None) -> str: ...

    def delete_chat(self, name: str) -> bool: ...

    def rename_chat(self, old_name: str, new_name: str) -> Tuple[bool, str]: ...


@runtime_checkable
class KnowledgeBaseProtocol(Protocol):
    """Contract for workspace-isolated RAG vector stores."""

    def retrieve_context(
        self,
        query: str,
        k: int = 3,
        score_threshold: Optional[float] = None,
        include_sources: bool = True,
    ) -> str: ...

    def add_documents_from_texts(self, text_sources: List[Dict[str, str]]) -> int: ...

    def add_and_persist_documents(self, text_sources: List[Dict[str, str]]) -> int: ...

    def list_sources(self) -> List[str]: ...


@runtime_checkable
class RiskAnalyzerProtocol(Protocol):
    """Contract for threat measure classification and risk scoring."""

    def classify_security_measures(
        self, threat: str, assets: str, measures: str
    ) -> Tuple[str, str]: ...

    def evaluate_single_threat(
        self,
        record: ThreatRecord,
        general_context: str,
        rules_l: str,
        rules_i: str,
        num_iterations: int = 1,
        reclassify_measures: bool = True,
        eval_likelihood: bool = True,
        eval_impact: bool = True,
        raise_on_error: bool = False,
    ) -> ThreatRecord: ...

    def evaluate_list_of_threats(
        self,
        threat_list: List[ThreatRecord],
        general_context: str,
        rules_l: str,
        rules_i: str,
        num_iterations: int = 1,
        raise_on_error: bool = False,
        progress_callback: Optional[Callable[[int, int, ThreatRecord], None]] = None,
    ) -> List[ThreatRecord]: ...


@runtime_checkable
class SystemDocumentStoreProtocol(Protocol):
    """Contract for managing uploaded system architecture documents."""

    def save_uploaded_documents(self, text_sources: List[Dict[str, str]]) -> int: ...

    def list_documents(self) -> List[str]: ...

    def delete_document(self, filename: str) -> bool: ...

    def load_documents_text(self, extra_text: str = "") -> str: ...


@runtime_checkable
class AssetExtractionServiceProtocol(SystemDocumentStoreProtocol, Protocol):
    """Contract for asset extraction pipelines and document management."""

    def extract_assets_pipeline(
        self,
        extra_text: str = "",
        general_context: str = "",
        k_min: int = 2,
        k_max: Optional[int] = None,
        silhouette_threshold: Optional[float] = 0.22,
        min_cohesion: float = 0.48,
        max_centroid_similarity: float = 0.86,
        dedup_similarity_threshold: float = 0.86,
        mode: Optional[str] = None,
    ) -> "AssetExtractionPipelineResult": ...


@runtime_checkable
class AgentExecutorProtocol(Protocol):
    """Contract for the conversational risk assessment orchestrator."""

    def process_message(
        self, user_input: str, state: SessionStateData
    ) -> Tuple[str, SessionStateData]: ...


@runtime_checkable
class LLMChainFactoryProtocol(Protocol):
    """Contract for building configured LLM clients and LangChain runnables."""

    def get_llm(
        self,
        num_predict: int = 800,
        json_format: bool = False,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Any: ...

    def get_classification_chain(self) -> Runnable[Any, Any]: ...

    def get_likelihood_chain(self) -> Runnable[Any, Any]: ...

    def get_impact_chain(self) -> Runnable[Any, Any]: ...

    def get_synthesis_chain(self) -> Runnable[Any, Any]: ...

    def get_intent_chain(self) -> Runnable[Any, Any]: ...

    def get_rag_info_chain(self) -> Runnable[Any, Any]: ...

    def get_asset_extraction_chain(self) -> Runnable[Any, Any]: ...

    def get_asset_description_chain(self) -> Runnable[Any, Any]: ...

    def get_contextual_asset_extraction_chain(self) -> Runnable[Any, Any]: ...
