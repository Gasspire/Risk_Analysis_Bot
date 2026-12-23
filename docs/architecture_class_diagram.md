# Architettura e Diagramma delle Classi — Risk Analysis Bot

Il progetto **Risk Analysis Bot** è costruito seguendo i principi **SOLID** (in particolare **Dependency Inversion** e **Interface Segregation** tramite `typing.Protocol`, e **Open/Closed** tramite Strategy e Handler Registry) con una netta separazione tra:
- **UI (`ui/`, `app.py`)**: vista Streamlit sottile e *Composition Root*.
- **Orchestrazione (`llm_handler/`)**: state machine conversazionale e dispatcher degli intenti.
- **Dominio Core (`core/`)**: motore RAG, analizzatore di rischio, factory delle chain LLM e pipeline di estrazione asset.
- **Persistenza (`storage/`)**: repository atomici su JSON con path confinement.
- **Contratti & Modelli (`protocols.py`, `models.py`, `config.py`)**: interfacce strutturali, modelli Pydantic ed Enum.

> [!NOTE]
> In Python il progetto usa **structural subtyping** (`@runtime_checkable class ... (Protocol)`) anziché eredità nominale dalle interfacce: le classi concrete (`RAGEngine`, `RiskAnalyzer`, `ChatRepository`, ecc.) soddisfano i contratti implementandone i metodi senza ereditare esplicitamente dai `Protocol`. Nei diagrammi sotto, questa relazione è rappresentata con `<|..` (*realizes*). L'eredità nominale (`<|--`) è invece usata per i modelli dati (`BaseModel`, `BaseSettings`, `Enum`, `RuntimeError`) e per la specializzazione tra protocolli (`SystemDocumentStoreProtocol <|-- AssetExtractionServiceProtocol`).

---

## 1. Contratti (`protocols.py`) e Implementazioni Concrete

```mermaid
classDiagram
    direction TB

    class SessionStoreProtocol {
        <<Protocol>>
        +load(default_context: str) SessionStateData
        +save(state: SessionStateData) None
    }

    class ChatStoreProtocol {
        <<Protocol>>
        +list_chats() List~str~
        +load_chat(name: str) List~Dict~
        +save_chat(name: str, messages: List) None
        +create_chat(custom_name: Optional~str~) str
        +delete_chat(name: str) bool
        +rename_chat(old_name: str, new_name: str) Tuple~bool, str~
    }

    class KnowledgeBaseProtocol {
        <<Protocol>>
        +retrieve_context(query: str, k: int, score_threshold: Optional~float~, include_sources: bool) str
        +add_documents_from_texts(text_sources: List~Dict~) int
        +add_and_persist_documents(text_sources: List~Dict~) int
        +list_sources() List~str~
    }

    class RiskAnalyzerProtocol {
        <<Protocol>>
        +classify_security_measures(threat: str, assets: str, measures: str) Tuple~str, str~
        +evaluate_single_threat(record: ThreatRecord, ...) ThreatRecord
        +evaluate_list_of_threats(threat_list: List~ThreatRecord~, ...) List~ThreatRecord~
    }

    class SystemDocumentStoreProtocol {
        <<Protocol>>
        +save_uploaded_documents(text_sources: List~Dict~) int
        +list_documents() List~str~
        +delete_document(filename: str) bool
        +load_documents_text(extra_text: str) str
    }

    class AssetExtractionServiceProtocol {
        <<Protocol>>
        +extract_assets_pipeline(extra_text: str, general_context: str, ...) AssetExtractionPipelineResult
    }

    class AgentExecutorProtocol {
        <<Protocol>>
        +process_message(user_input: str, state: SessionStateData) Tuple~str, SessionStateData~
    }

    class LLMChainFactoryProtocol {
        <<Protocol>>
        +get_llm(...) Any
        +get_classification_chain() Runnable
        +get_likelihood_chain() Runnable
        +get_impact_chain() Runnable
        +get_synthesis_chain() Runnable
        +get_intent_chain() Runnable
        +get_rag_info_chain() Runnable
        +get_asset_extraction_chain() Runnable
        +get_asset_description_chain() Runnable
        +get_contextual_asset_extraction_chain() Runnable
    }

    SystemDocumentStoreProtocol <|-- AssetExtractionServiceProtocol

    class SessionRepository {
        +filepath: str
        +load(default_context: str) SessionStateData
        +save(state: SessionStateData) None
    }

    class ChatRepository {
        +chats_dir: str
        +list_chats() List~str~
        +load_chat(name: str) List~Dict~
        +save_chat(name: str, messages: List) None
        +create_chat(custom_name: Optional~str~) str
        +delete_chat(name: str) bool
        +rename_chat(old_name: str, new_name: str) Tuple~bool, str~
    }

    class RAGEngine {
        +persist_dir: str
        +core_kb_dir: str
        +embeddings: OllamaEmbeddings
        -_vectorstore: Optional~Chroma~
        -_lock: RLock
        +get_vectorstore() Chroma
        +retrieve_context(...) str
        +add_documents_from_texts(...) int
        +add_and_persist_documents(...) int
        +list_sources() List~str~
    }

    class RiskAnalyzer {
        +chain_factory: LLMChainFactoryProtocol
        +rag_engine: KnowledgeBaseProtocol
        +max_retries: int
        +parallel_enabled: bool
        +max_workers: int
        +classify_security_measures(...) Tuple~str, str~
        +evaluate_likelihood(...) LikelihoodOutput
        +evaluate_impact(...) ImpactOutput
        +synthesize_reasoning(...) str
        +evaluate_single_threat(...) ThreatRecord
        +evaluate_list_of_threats(...) List~ThreatRecord~
    }

    class SystemDocumentStore {
        +docs_dir: str
        +workspace_id: Optional~str~
        +ALLOWED_EXTENSIONS: Tuple
        -_lock: RLock
        +save_uploaded_documents(...) int
        +list_documents() List~str~
        +delete_document(filename: str) bool
        +load_documents_text(extra_text: str) str
    }

    class AssetExtractor {
        +chain_factory: LLMChainFactoryProtocol
        +document_store: SystemDocumentStore
        +deduplicator: AssetDeduplicator
        +strategies: Dict~str, AssetExtractionStrategy~
        +default_mode: str
        +extract_assets_pipeline(...) AssetExtractionPipelineResult
    }

    class RiskAgentExecutor {
        +chain_factory: LLMChainFactoryProtocol
        -_handlers: Dict~IntentType, IntentHandler~
        +intent_chain: Runnable
        +register_handler(intent: IntentType, handler: IntentHandler) None
        +process_message(user_input: str, state: SessionStateData) Tuple~str, SessionStateData~
    }

    class LLMChainFactory {
        +model_name: str
        +temperature: float
        +base_url: str
        +num_ctx: int
        +request_timeout: float
        +get_llm(...) ChatOllama
        -_build_chain(...) Runnable
    }

    class RuntimeError
    class RiskEvaluationError

    RuntimeError <|-- RiskEvaluationError

    SessionStoreProtocol <|.. SessionRepository
    ChatStoreProtocol <|.. ChatRepository
    KnowledgeBaseProtocol <|.. RAGEngine
    RiskAnalyzerProtocol <|.. RiskAnalyzer
    SystemDocumentStoreProtocol <|.. SystemDocumentStore
    AssetExtractionServiceProtocol <|.. AssetExtractor
    AgentExecutorProtocol <|.. RiskAgentExecutor
    LLMChainFactoryProtocol <|.. LLMChainFactory

    RiskAnalyzer o-- LLMChainFactoryProtocol
    RiskAnalyzer o-- KnowledgeBaseProtocol
    RiskAnalyzer ..> RiskEvaluationError : raises
    AssetExtractor *-- SystemDocumentStore
    AssetExtractor o-- LLMChainFactoryProtocol
    RiskAgentExecutor o-- LLMChainFactoryProtocol
```

---

## 2. Orchestrazione Conversazionale (`llm_handler/`)

`RiskAgentExecutor` implementa un **Handler Registry** aperto all'estensione: ogni `IntentType` è mappato a un'istanza che soddisfa `IntentHandler`.

```mermaid
classDiagram
    direction LR

    class IntentRequest {
        <<dataclass frozen>>
        +user_input: str
        +state: SessionStateData
        +entities: Dict~str, Any~
    }

    class IntentHandler {
        <<Protocol>>
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    class RiskAgentExecutor {
        +chain_factory: LLMChainFactoryProtocol
        -_handlers: Dict~IntentType, IntentHandler~
        +intent_chain: Runnable
        +register_handler(intent: IntentType, handler: IntentHandler) None
        +process_message(user_input: str, state: SessionStateData) Tuple~str, SessionStateData~
    }

    class SingleThreatHandler {
        +risk_analyzer: RiskAnalyzerProtocol
        +chain_factory: LLMChainFactoryProtocol
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    class RagInfoHandler {
        +rag_engine: KnowledgeBaseProtocol
        +chain_factory: LLMChainFactoryProtocol
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    class BatchAssessmentHandler {
        +risk_analyzer: RiskAnalyzerProtocol
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    class ReevaluateFilteredHandler {
        +risk_analyzer: RiskAnalyzerProtocol
        +chain_factory: Optional~LLMChainFactoryProtocol~
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    class DiscussModifyHandler {
        +chain_factory: LLMChainFactoryProtocol
        +risk_analyzer: Optional~RiskAnalyzerProtocol~
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    class AssetExtractHandler {
        +asset_extractor: AssetExtractionServiceProtocol
        +handle(request: IntentRequest) Tuple~str, SessionStateData~
    }

    IntentHandler <|.. SingleThreatHandler
    IntentHandler <|.. RagInfoHandler
    IntentHandler <|.. BatchAssessmentHandler
    IntentHandler <|.. ReevaluateFilteredHandler
    IntentHandler <|.. DiscussModifyHandler
    IntentHandler <|.. AssetExtractHandler

    RiskAgentExecutor o-- IntentHandler : dispatches by IntentType
    RiskAgentExecutor ..> IntentRequest : creates
    IntentHandler ..> IntentRequest : receives
```

---

## 3. Pipeline di Asset Extraction (`core/asset_extractor.py` & `core/asset_extraction/`)

`AssetExtractor` funge da **Facade** retrocompatibile e seleziona dinamicamente una delle due strategie (`contextual` o `clustering`) tramite `AssetExtractionStrategy`.

```mermaid
classDiagram
    direction TB

    class AssetExtractionStrategy {
        <<Protocol>>
        +extract(full_text: str, general_context: str, **options) AssetExtractionPipelineResult
    }

    class AssetExtractor {
        <<Facade>>
        +VALID_MODES: Tuple
        +default_mode: str
        +document_store: SystemDocumentStore
        +deduplicator: AssetDeduplicator
        +clustering_strategy: ClusteringAssetStrategy
        +contextual_strategy: ContextualAssetStrategy
        +strategies: Dict~str, AssetExtractionStrategy~
        +extract_assets_pipeline(...) AssetExtractionPipelineResult
    }

    class ClusteringAssetStrategy {
        +chain_factory: LLMChainFactoryProtocol
        +deduplicator: AssetDeduplicator
        +noun_extractor: SpacyNounExtractor
        +clusterer: SphericalSemanticClusterer
        +describer: AssetDescriptionGenerator
        +extract(full_text: str, general_context: str, ...) AssetExtractionPipelineResult
    }

    class ContextualAssetStrategy {
        +chain_factory: LLMChainFactoryProtocol
        +deduplicator: AssetDeduplicator
        +splitter: RecursiveCharacterTextSplitter
        +max_retries: int
        +extract(full_text: str, general_context: str, ...) AssetExtractionPipelineResult
    }

    class SystemDocumentStore {
        +docs_dir: str
        +save_uploaded_documents(...) int
        +list_documents() List~str~
        +delete_document(filename: str) bool
        +load_documents_text(extra_text: str) str
    }

    class SpacyNounExtractor {
        +nlp_loader: Callable
        +extract_candidate_nouns(text: str, ...) List~str~
    }

    class SphericalSemanticClusterer {
        +spherical_kmeans(...) ndarray
        +cluster_kmeans_optimal(...) Tuple~List~SemanticCluster~, float~
        +filter_clusters_by_cohesion(...) List~SemanticCluster~
        +merge_similar_clusters(...) List~SemanticCluster~
    }

    class AssetDescriptionGenerator {
        +chain_factory: LLMChainFactoryProtocol
        +select_asset_clusters_with_llm(...) Tuple~List~str~, List~ClusterAssetEvaluation~~
        +generate_asset_descriptions(...) List~ExtractedAssetRecord~
    }

    class AssetDeduplicator {
        +compute_embeddings_fn: Callable
        +nlp_loader: Optional~Callable~
        +deduplicate_names(...) List~str~
        +deduplicate_records(...) List~ExtractedAssetRecord~
    }

    class SemanticCluster {
        <<dataclass>>
        +cluster_id: int
        +terms: List~str~
        +embeddings: ndarray
        +centroid: ndarray
        +cohesion_score: float
    }

    class AssetExtractionPipelineResult {
        <<dataclass>>
        +candidate_terms_count: int
        +optimal_k: int
        +best_silhouette_score: float
        +clusters_after_cohesion: int
        +clusters_after_merge: int
        +selected_clusters: List~ClusterAssetEvaluation~
        +final_assets: List~str~
        +described_assets: List~ExtractedAssetRecord~
        +extraction_mode: str
        +failed_chunks: int
        +last_error: Optional~str~
    }

    AssetExtractionStrategy <|.. ClusteringAssetStrategy
    AssetExtractionStrategy <|.. ContextualAssetStrategy

    AssetExtractor *-- SystemDocumentStore
    AssetExtractor *-- AssetDeduplicator
    AssetExtractor *-- ClusteringAssetStrategy
    AssetExtractor *-- ContextualAssetStrategy

    ClusteringAssetStrategy *-- SpacyNounExtractor
    ClusteringAssetStrategy *-- SphericalSemanticClusterer
    ClusteringAssetStrategy *-- AssetDescriptionGenerator
    ClusteringAssetStrategy o-- AssetDeduplicator
    ContextualAssetStrategy o-- AssetDeduplicator

    ClusteringAssetStrategy ..> SemanticCluster : produces
    AssetExtractionStrategy ..> AssetExtractionPipelineResult : returns
```

---

## 4. Modelli di Dominio, Configurazione e Schemi LLM (`models.py`, `config.py`, `core/schemas.py`)

Tutte le entità di dominio, gli schemi di output strutturato LLM e la configurazione ereditano da **Pydantic** (`BaseModel`, `BaseSettings`) o da **`(str, Enum)`**.

```mermaid
classDiagram
    direction TB

    class BaseModel
    class BaseSettings
    class Enum

    class Settings {
        <<BaseSettings>>
        +base_url: str
        +model_name: str
        +embedding_model: str
        +temperature: float
        +llm_num_ctx: int
        +llm_request_timeout: float
        +llm_parallel_enabled: bool
        +llm_max_workers: int
        +core_kb_dir: str
        +asset_docs_dir: str
        +chroma_persist_dir: str
        +session_file: str
        +workspaces_dir: str
        +chats_dir: str
        +rag_score_threshold: float
        +log_level: str
    }

    class BotStateEnum {
        <<enumeration>>
        IDLE
        AWAITING_THREAT_DETAILS
        AWAITING_THREAT_CONFIRMATION
        AWAITING_THREAT_SELECTION
        DISCUSSING_THREAT
    }

    class EvaluationStatus {
        <<enumeration>>
        PENDING
        EVALUATED
        ERROR
    }

    class IntentType {
        <<enumeration>>
        RAG_INFO
        SINGLE_THREAT_ANALYSIS
        BATCH_ASSESSMENT
        REEVALUATE_FILTERED
        DISCUSS_MODIFY
        ASSET_EXTRACT
        UNKNOWN
    }

    class ThreatRecord {
        <<BaseModel>>
        +id: NonEmptyStr
        +threat: NonEmptyStr
        +affected_assets: NonEmptyStr
        +security_measures: NonEmptyStr
        +preventive_measures: str
        +mitigative_measures: str
        +likelihood: int
        +impact: int
        +risk_factor: int
        +likelihood_reasoning: str
        +impact_reasoning: str
        +status: EvaluationStatus
        +error_message: Optional~str~
        +has_classified_measures() bool
        +has_reasoning(dimension) bool
        +update_scores(...) ThreatRecord
    }

    class ExtractedAssetRecord {
        <<BaseModel>>
        +name: NonEmptyStr
        +description: str
    }

    class SessionStateData {
        <<BaseModel>>
        +bot_state: BotStateEnum
        +pending_threat: Optional~Dict~
        +pending_discussion_candidates: Optional~List~str~~
        +pending_discussion_input: Optional~str~
        +active_threat_id: Optional~str~
        +active_threat_backup: Optional~ThreatRecord~
        +assessment_results: List~ThreatRecord~
        +extracted_assets: List~ExtractedAssetRecord~
        +chat_history: List~Dict~
        +general_context: str
        +custom_rules_likelihood: str
        +custom_rules_impact: str
        +num_iterations: int
        +asset_extraction_mode: Literal
        +active_intent() Optional~IntentType~
    }

    BaseSettings <|-- Settings
    Enum <|-- BotStateEnum
    Enum <|-- EvaluationStatus
    Enum <|-- IntentType

    BaseModel <|-- ThreatRecord
    BaseModel <|-- ExtractedAssetRecord
    BaseModel <|-- SessionStateData

    SessionStateData *-- ThreatRecord : assessment_results / backup
    SessionStateData *-- ExtractedAssetRecord : extracted_assets
    SessionStateData --> BotStateEnum : bot_state
    SessionStateData ..> IntentType : active_intent()
    ThreatRecord --> EvaluationStatus : status
```

### Schemi di Output Strutturato LLM (`core/schemas.py`)

Tutti ereditano da `pydantic.BaseModel` e vengono passati a `llm.with_structured_output(schema_cls)` in `LLMChainFactory` o a `invoke_structured_prompt(...)` negli handler:

| Classe (`BaseModel`) | Scopo |
| :--- | :--- |
| `IntentOutput` | Classificazione dell'intento (`IntentType`) ed entità estratte |
| `MeasureAnalysis` / `TypeOfMeasures` | Classificazione delle misure di sicurezza in preventive e mitigative |
| `LikelihoodOutput` | Valutazione strutturata della Likelihood (1–5) con analisi e reasoning |
| `ImpactOutput` | Valutazione strutturata dell'Impact (1–5) con worst-case, controlli e reasoning |
| `SynthesisOutput` | Sintesi coerente di più iterazioni di valutazione in un singolo reasoning |
| `ClusterAssetEvaluation` / `AssetExtractionOutput` | Selezione LLM dei cluster semantici contenenti asset proteggibili |
| `AssetDescriptionsOutput` | Lista di `ExtractedAssetRecord` con nome canonico e descrizione |
| `StateExtractionSchema` | Estrazione dei 3 parametri mancanti (`threat`, `affected_assets`, `security_measures`) |
| `ReevaluateExtractionSchema` | Estrazione di `filter_keyword` e regole temporanee (`additional_rule_l/i`) |
| `DiscussModifySchema` | Schema a 16 campi per la modifica interattiva di una minaccia |

---

## 5. Come vengono gestite le cose (Architettura & Flussi Operativi)

1. **Composition Root & Dependency Injection ([app.py](../app.py))**:
   - `app.py` istanzia `LLMChainFactory` come risorsa globale (`@st.cache_resource`), mentre `RAGEngine`, `RiskAnalyzer`, `AssetExtractor` e `RiskAgentExecutor` (via `build_default_executor`) vengono istanziati **per singolo workspace** (`ws_id`) e cachati con `@st.cache_resource(max_entries=16, ttl=3600)`.
   - Ogni vista UI (`sidebar.py`, `tab_chat.py`, `tab_report.py`, `tab_assets.py`) riceve solo i **Protocol** di cui ha bisogno (Interface Segregation), senza dipendere direttamente dalle implementazioni concrete.

2. **Isolamento Multi-Workspace ([ui/helpers.py](../ui/helpers.py))**:
   - Ogni workspace (`?workspace=<id>` sanitizzato da `sanitize_workspace_id`) dispone di directory separate sotto `workspaces/<ws_id>/` per: `session_backup.json`, `chats/`, `chroma_db/`, `rag_documents/` (seeding iniziale da `base_rag_documents/`) e `system_documents/`.
   - Al cambio di workspace, `reset_workspace_ui_state` ripulisce le chiavi Streamlit locali.

3. **State Machine Conversazionale ([models.py](../models.py) & [llm_handler/executor.py](../llm_handler/executor.py))**:
   - `SessionStateData` mantiene lo stato della conversazione tramite `BotStateEnum` (`IDLE`, `AWAITING_THREAT_DETAILS`, `AWAITING_THREAT_CONFIRMATION`, `AWAITING_THREAT_SELECTION`, `DISCUSSING_THREAT`).
   - Se `state.active_intent()` restituisce un intento attivo (flusso multi-turno in corso), `RiskAgentExecutor.process_message` bypassa il classificatore LLM (`intent_chain`) e instrada direttamente all'handler del flusso attivo — oppure esegue `cancel_active_flow(state)` se l'utente invia un comando di annullamento (`CANCEL_PHRASES`), ripristinando `active_threat_backup` in caso di modifica in corso.

4. **Valutazione del Rischio & Resilienza LLM ([core/risk_analyzer.py](../core/risk_analyzer.py))**:
   - `ThreatRecord` impone l'invariante `risk_factor == likelihood * impact` tramite `@model_validator` e `update_scores()`.
   - Per ogni minaccia, `RiskAnalyzer` classifica prima le misure (`preventive` vs `mitigative`), poi recupera il contesto dal `RAGEngine`, e infine esegue `num_iterations` valutazioni di Likelihood e Impact (anche in parallelo con `ThreadPoolExecutor` se `LLM_PARALLEL_ENABLED=True`), consolidando i punteggi tramite **moda conservativa** (`max(multimode(scores))`) e sintetizzando le motivazioni discordanti.
   - Tutte le invocazioni usano `invoke_with_retry` ([core/llm_utils.py](../core/llm_utils.py)) e sanitizzazione XML (`prompt.sanitize_xml_content`) per prevenire prompt injection.

5. **Persistenza Atomica e Concorrenza ([storage/](../storage/file_utils.py))**:
   - `SessionRepository` e `ChatRepository` usano `atomic_write_json` (scrittura su file temporaneo + `os.replace`) e lock per percorso (`get_path_lock`) per evitare corruzioni.
   - `ChatRepository` e `SystemDocumentStore` applicano `ensure_safe_path` per bloccare path traversal; `SessionRepository.load` sposta eventuali file corrotti in `.corrupt` invece di bloccare l'avvio.
   - `RAGEngine` usa `threading.RLock` e ID deterministici SHA-256 per chunk (`_compute_chunk_id`) garantendo indicizzazione idempotente su ChromaDB.
