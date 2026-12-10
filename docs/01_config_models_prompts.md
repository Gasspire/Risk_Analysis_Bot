# Configurazione, Modelli Dati e Prompt Engineering (`01_config_models_prompts.md`)

Questo documento descrive il layer di fondazione dell'applicazione composto da:
- [config.py](../config.py) e [.env.example](../.env.example): configurazione tipizzata tramite `pydantic-settings`, validazione dell'endpoint Ollama, logging idempotente e costanti retrocompatibili.
- [models.py](../models.py): costanti di default in inglese, tipi vincolati, enumerazioni di stato/intento e modelli di dominio/stato con invarianti ed helper (`has_classified_measures`, `has_reasoning`, `active_intent`).
- [core/schemas.py](../core/schemas.py): sede canonica dei 12 schemi Pydantic per lo structured output LLM (re-esportati per retrocompatibilità in `models.py` e `llm_handler/handlers/schemas.py`).
- [prompt.py](../prompt.py): difesa XML anti-prompt-injection (`sanitize_xml_content`), system prompt, human prompt e few-shot example English-only per tutte le catene dell'applicazione.

---

## 1. Configurazione e Logging (`config.py` & `.env.example`)

[config.py](../config.py) centralizza tutte le impostazioni operative leggendole dalle variabili d'ambiente e dal file `.env` tramite `pydantic_settings.BaseSettings`.

### 1.1 Mappa `_VALID_LOG_LEVELS`

Dizionario a livello di modulo (`dict[str, int]`) che associa i nomi testuali dei livelli di logging alle rispettive costanti numeriche del modulo standard `logging`:

| Chiave stringa | Valore `logging` |
| :--- | :--- |
| `"CRITICAL"` | `logging.CRITICAL` |
| `"FATAL"` | `logging.FATAL` |
| `"ERROR"` | `logging.ERROR` |
| `"WARNING"` | `logging.WARNING` |
| `"WARN"` | `logging.WARNING` |
| `"INFO"` | `logging.INFO` |
| `"DEBUG"` | `logging.DEBUG` |
| `"NOTSET"` | `logging.NOTSET` |

### 1.2 Classe `Settings(BaseSettings)`

Configurazione `model_config`:
```python
model_config = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    extra="ignore",
    populate_by_name=True,
)
```
- `env_file=".env"` (`utf-8`): carica automaticamente il file `.env` nella working directory se presente.
- `extra="ignore"`: ignora eventuali variabili d'ambiente non dichiarate nella classe.
- `populate_by_name=True`: consente di passare i parametri sia per nome dell'attributo Python sia tramite gli alias definiti in `AliasChoices`.

#### Tutte le 17 Proprietà Configurabili

| #   | Attributo              | Tipo    | Default                    | Vincoli                                      | `AliasChoices`                                  | Descrizione                                                                                      |
| :-- | :--------------------- | :------ | :------------------------- | :------------------------------------------- | :---------------------------------------------- | :----------------------------------------------------------------------------------------------- |
| 1   | `base_url`             | `str`   | `"http://localhost:11434"` | `validate_base_url` (`http://` o `https://`) | `"OLLAMA_BASE_URL"`, `"BASE_URL"`               | URL base del server Ollama                                                                       |
| 2   | `model_name`           | `str`   | `"llama3.1"`               | —                                            | `"OLLAMA_MODEL"`, `"MODEL_NAME"`                | Nome del modello LLM principale su Ollama                                                        |
| 3   | `embedding_model`      | `str`   | `"nomic-embed-text"`       | —                                            | `"EMBEDDING_MODEL"`, `"OLLAMA_EMBEDDING_MODEL"` | Modello Ollama usato per gli embedding (RAG e clustering)                                        |
| 4   | `temperature`          | `float` | `0.1`                      | `ge=0.0`, `le=2.0`                           | `"LLM_TEMPERATURE"`, `"TEMPERATURE"`            | Temperatura di campionamento LLM                                                                 |
| 5   | `llm_num_ctx`          | `int`   | `8192`                     | `ge=2048`                                    | `"LLM_NUM_CTX"`, `"NUM_CTX"`                    | Dimensione della context window (in token)                                                       |
| 6   | `llm_request_timeout`  | `float` | `120.0`                    | `gt=0.0`                                     | `"LLM_REQUEST_TIMEOUT"`                         | Timeout HTTP in secondi per chiamate LLM/embedding                                               |
| 7   | `llm_parallel_enabled` | `bool`  | `False`                    | —                                            | `"LLM_PARALLEL_ENABLED"`                        | Abilita esecuzione parallela delle iterazioni L/I                                                |
| 8   | `llm_max_workers`      | `int`   | `2`                        | `ge=1`, `le=16`                              | `"LLM_MAX_WORKERS"`                             | Numero massimo di worker thread paralleli                                                        |
| 9   | `core_kb_dir`          | `str`   | `"./base_rag_documents"`   | —                                            | `"BASE_RAG_DIR"`, `"CORE_KB_DIR"`               | Directory dei documenti RAG base copiati nei nuovi workspace                                     |
| 10  | `asset_docs_dir`       | `str`   | `"./system_documents"`     | —                                            | `"ASSET_DOCS_DIR"`                              | Directory di fallback per documenti di sistema (usata se `AssetExtractor` non riceve `docs_dir`) |
| 11  | `chroma_persist_dir`   | `str`   | `"./chroma_db"`            | —                                            | `"CHROMA_PERSIST_DIR"`                          | Directory di persistenza ChromaDB di default                                                     |
| 12  | `session_file`         | `str`   | `"session_backup.json"`    | —                                            | `"SESSION_FILE"`                                | Nome file di fallback per salvataggio sessione singola                                           |
| 13  | `workspaces_dir`       | `str`   | `"./workspaces"`           | —                                            | `"WORKSPACES_DIR"`                              | Directory radice dei workspace isolati                                                           |
| 14  | `chats_dir`            | `str`   | `"./chats"`                | —                                            | `"CHATS_DIR"`                                   | Directory di fallback per la cronologia chat                                                     |
| 15  | `default_context`      | `str`   | `""`                       | —                                            | `"DEFAULT_CONTEXT"`                             | Contesto generale opzionale precompilato su nuove sessioni                                       |
| 16  | `rag_score_threshold`  | `float` | `0.35`                     | `ge=0.0`, `le=1.0`                           | `"RAG_SCORE_THRESHOLD"`                         | Soglia minima di rilevanza per il retrieval RAG                                                  |
| 17  | `log_level`            | `str`   | `"INFO"`                   | —                                            | `"LOG_LEVEL"`                                   | Livello di logging applicativo                                                                   |

> [!NOTE]
> Nel runtime multi-workspace orchestrato da [app.py](../app.py), `get_workspace_services` passa a `RAGEngine` i percorsi isolati del workspace attivo: `persist_dir=ws_paths["chroma_dir"]` (`./workspaces/<workspace_id>/chroma_db`) e `core_kb_dir=ws_paths["rag_documents_dir"]` (`./workspaces/<workspace_id>/documents_rag`). Analogamente `AssetExtractor`, `SessionRepository` e `ChatRepository` ricevono i rispettivi percorsi confinati sotto `./workspaces/<workspace_id>/`. I valori di `core_kb_dir`, `chroma_persist_dir`, `asset_docs_dir`, `session_file` e `chats_dir` in `Settings` fungono da default di modulo quando tali componenti vengono istanziati direttamente senza percorso esplicito.

#### Validatore `validate_base_url`

```python
@field_validator("base_url")
@classmethod
def validate_base_url(cls, value: str) -> str
```
- **Parametri:** `value: str` — valore grezzo della configurazione `base_url`.
- **Comportamento:** esegue `value.strip().rstrip("/")` per rimuovere spazi esterni ed eventuali slash finali; verifica che la stringa normalizzata inizi con `"http://"` o `"https://"`.
- **Errori:** solleva `ValueError("base_url must start with 'http://' or 'https://'")` se lo schema è assente o non valido.
- **Valore di ritorno:** URL normalizzato privo di `/` finale.

### 1.3 Funzioni e Istanza di Configurazione

#### `get_settings() -> Settings`
- **Comportamento:** istanzia e restituisce un nuovo oggetto `Settings()` validato (utile anche nei test per ricaricare variabili d'ambiente aggiornate con `monkeypatch`).
- **Istanza di modulo:** `settings: Settings = get_settings()` viene valutata all'import del modulo.

#### `configure_logging(level: Optional[str] = None) -> None`
- **Parametri:** `level: Optional[str] = None` — override opzionale del livello di log (es. `"DEBUG"`). Se `None` o composto da soli spazi, viene utilizzato `settings.log_level`.
- **Comportamento passo-passo (idempotente):**
  1. Determina il nome effettivo del livello (`effective_name`), applicando `.strip().upper()`.
  2. Cerca `effective_name` in `_VALID_LOG_LEVELS` con fallback a `logging.INFO`.
  3. Invoca `logging.basicConfig(level=numeric_level, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")`.
  4. Forza `logging.getLogger().setLevel(numeric_level)` in modo che chiamate successive possano comunque aggiornare il livello del root logger anche se gli handler sono già registrati.
  5. Se `effective_name not in _VALID_LOG_LEVELS`, emette un `logger.warning("Invalid log level '%s' provided; falling back to INFO.", effective_name)`.

### 1.4 Costanti Retrocompatibili ed Operative Esportate a Livello di Modulo

Per garantire retrocompatibilità con tutti i moduli importatori, [config.py](../config.py) espone tutte le 17 proprietà di `settings` come costanti a livello di modulo:

- **Storiche:** `BASE_URL`, `MODEL_NAME`, `EMBEDDING_MODEL`, `TEMPERATURE`, `CORE_KB_DIR`, `ASSET_DOCS_DIR`, `CHROMA_PERSIST_DIR`, `SESSION_FILE`, `CHATS_DIR`, `DEFAULT_CONTEXT`.
- **Operative e RAG:** `LLM_NUM_CTX`, `LLM_REQUEST_TIMEOUT`, `LLM_PARALLEL_ENABLED`, `LLM_MAX_WORKERS`, `WORKSPACES_DIR`, `RAG_SCORE_THRESHOLD`, `LOG_LEVEL`.

### 1.5 Template `.env.example`

[.env.example](../.env.example) fornisce un modello documentato pronto per essere copiato in `.env`, suddiviso in 5 sezioni:
1. **Ollama / LLM Endpoint & Models:** `OLLAMA_BASE_URL` (con nota per sviluppo locale `http://localhost:11434` vs Docker Compose `http://ollama:11434` / `http://host.docker.internal:11434`), `OLLAMA_MODEL`, `EMBEDDING_MODEL`.
2. **LLM Generation & Concurrency Parameters:** `LLM_TEMPERATURE`, `LLM_NUM_CTX`, `LLM_REQUEST_TIMEOUT`, `LLM_PARALLEL_ENABLED` (`false` di default per evitare contesa su istanze Ollama locali), `LLM_MAX_WORKERS`.
3. **Storage & Knowledge Base Paths:** `BASE_RAG_DIR=./base_rag_documents` (con riferimento all'alias legacy `CORE_KB_DIR`), `ASSET_DOCS_DIR`, `CHROMA_PERSIST_DIR`, `SESSION_FILE`, `WORKSPACES_DIR`, `CHATS_DIR`, `DEFAULT_CONTEXT`.
4. **RAG Tuning:** `RAG_SCORE_THRESHOLD=0.35`.
5. **Logging:** `LOG_LEVEL=INFO`.

---

## 2. Modelli di Dominio, Stato (`models.py`) e Schemi LLM (`core/schemas.py`)

[models.py](../models.py) definisce il contratto di dominio e stato dell'applicazione tramite Pydantic v2 e `Enum`, oltre alle tre costanti di default in inglese:
- `DEFAULT_UNCLASSIFIED_MEASURES = "Not yet classified"`
- `DEFAULT_PENDING_REASONING = "Pending evaluation."`
- `DEFAULT_UNAVAILABLE_DESCRIPTION = "Description not available."`

### 2.1 Tipi Custom e Enumerazioni

#### `NonEmptyStr`
```python
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
```
Tipo stringa che esegue automaticamente `strip()` degli spazi superflui e rifiuta stringhe vuote o composte da soli spazi sollevando `pydantic.ValidationError`.

#### `BotStateEnum(str, Enum)`
Definisce i 5 stati della macchina a stati finiti dell'agente conversazionale:

| Membro | Valore | Significato |
| :--- | :--- | :--- |
| `IDLE` | `"IDLE"` | Stato base; i messaggi vengono instradati tramite `intent_chain`. |
| `AWAITING_THREAT_DETAILS` | `"AWAITING_THREAT_DETAILS"` | Raccolta incrementale dei 3 parametri (`threat`, `affected_assets`, `security_measures`). |
| `AWAITING_THREAT_CONFIRMATION` | `"AWAITING_THREAT_CONFIRMATION"` | I 3 parametri sono completi; attesa di conferma, modifica o annullamento. |
| `AWAITING_THREAT_SELECTION` | `"AWAITING_THREAT_SELECTION"` | Disambiguazione multipla su `discuss_modify` quando più record corrispondono alla query. |
| `DISCUSSING_THREAT` | `"DISCUSSING_THREAT"` | Discussione/modifica interattiva su una singola minaccia (`active_threat_id`). |

#### `EvaluationStatus(str, Enum)`
Stato di valutazione di un `ThreatRecord`:
- `PENDING = "PENDING"` — minaccia caricata o creata ma non ancora valutata.
- `EVALUATED = "EVALUATED"` — valutazione completata con successo.
- `ERROR = "ERROR"` — errore durante l'ultima valutazione LLM (conserva eventuale `error_message`).

#### `IntentType(str, Enum)`
I 7 intenti riconosciuti dal router conversazionale:
- `RAG_INFO = "rag_info"`
- `SINGLE_THREAT_ANALYSIS = "single_threat_analysis"`
- `BATCH_ASSESSMENT = "batch_assessment"`
- `REEVALUATE_FILTERED = "reevaluate_filtered"`
- `DISCUSS_MODIFY = "discuss_modify"`
- `ASSET_EXTRACT = "asset_extract"`
- `UNKNOWN = "unknown"`

### 2.2 Modelli Principali di Stato e Dominio

#### `ThreatRecord(BaseModel)`
Rappresenta una singola minaccia con controlli classificati, punteggi, motivazioni e stato di valutazione.

| Campo | Tipo | Default | Vincoli / Note |
| :--- | :--- | :--- | :--- |
| `id` | `NonEmptyStr` | *obbligatorio* | Identificativo univoco del record |
| `threat` | `NonEmptyStr` | *obbligatorio* | Nome/descrizione della minaccia |
| `affected_assets` | `NonEmptyStr` | *obbligatorio* | Asset interessati |
| `security_measures` | `NonEmptyStr` | *obbligatorio* | Misure di sicurezza dichiarate |
| `preventive_measures` | `str` | `DEFAULT_UNCLASSIFIED_MEASURES` (`"Not yet classified"`) | Misure classificate come preventive |
| `mitigative_measures` | `str` | `DEFAULT_UNCLASSIFIED_MEASURES` (`"Not yet classified"`) | Misure classificate come mitigative |
| `likelihood` | `int` | `1` | `ge=1, le=5` |
| `impact` | `int` | `1` | `ge=1, le=5` |
| `risk_factor` | `int` | `1` | `ge=1, le=25`; mantenuto pari a `likelihood * impact` |
| `likelihood_reasoning` | `str` | `DEFAULT_PENDING_REASONING` (`"Pending evaluation."`) | Motivazione del punteggio di Likelihood |
| `impact_reasoning` | `str` | `DEFAULT_PENDING_REASONING` (`"Pending evaluation."`) | Motivazione del punteggio di Impact |
| `status` | `EvaluationStatus` | `EvaluationStatus.PENDING` | Stato della valutazione |
| `error_message` | `Optional[str]` | `None` | Messaggio di errore se `status == ERROR` |

- **Validatore `@model_validator(mode="after") _sync_risk_factor(self) -> "ThreatRecord"`:**
  Garantisce l'invariante di dominio `self.risk_factor = self.likelihood * self.impact` alla costruzione e alla deserializzazione (es. import JSON o caricamento da disco), indipendentemente da eventuali valori incongruenti passati in `risk_factor`.
- **Helper di dominio `has_classified_measures()` e `has_reasoning(dimension=None)`:**
  - `has_classified_measures() -> bool`: restituisce `True` se sia `preventive_measures` sia `mitigative_measures` sono diverse da `DEFAULT_UNCLASSIFIED_MEASURES`.
  - `has_reasoning(dimension: Optional[Literal["likelihood", "impact"]] = None) -> bool`: verifica se il reasoning richiesto (o entrambi) è valorizzato e diverso da `""` / `DEFAULT_PENDING_REASONING`.
- **Metodo `update_scores(...)`:**
  - **Parametri:**
    - `likelihood`: nuovo punteggio opzionale (intero 1–5).
    - `impact`: nuovo punteggio opzionale (intero 1–5).
    - `status`: nuovo `EvaluationStatus` opzionale.
    - `clear_error`: se `True`, azzera `self.error_message = None`.
  - **Logica e validazione:**
    1. Per entrambi i parametri (`likelihood`, `impact`), se il valore non è `None`, verifica che **non** sia un booleano (`isinstance(value, bool)` — necessario perché in Python `bool` è sottoclasse di `int`), che sia `isinstance(value, int)` e che `1 <= value <= 5`. In caso contrario solleva `ValueError` prima di mutare qualsiasi campo (*all-or-nothing*).
    2. Aggiorna `self.likelihood` e/o `self.impact` se forniti.
    3. Ricalcola sempre `self.risk_factor = self.likelihood * self.impact`.
    4. Aggiorna `self.status` se `status is not None` e azzera `self.error_message` se `clear_error` è `True`.
    5. Restituisce `self` per consentire il chaining.
  - **Utilizzo:** invocato sia da `RiskAnalyzer.evaluate_single_threat` sia dagli handler conversazionali (`discuss.py`) e dall'override manuale nel tab Report (`tab_report.py`).

#### `ExtractedAssetRecord(BaseModel)`
Rappresenta un asset proteggibile estratto dalla documentazione di sistema o inserito manualmente:
- `name: NonEmptyStr` — nome canonico dell'asset.
- `description: str = DEFAULT_UNAVAILABLE_DESCRIPTION` (`"Description not available."`) — descrizione concisa (1–2 frasi) di ruolo e funzione dell'asset.

#### `SessionStateData(BaseModel)`
Contenitore persistibile dello stato completo di una sessione/workspace:

| Campo                           | Tipo                                  | Default             | Scopo                                                                                 |
| :------------------------------ | :------------------------------------ | :------------------ | :------------------------------------------------------------------------------------ |
| `bot_state`                     | `BotStateEnum`                        | `BotStateEnum.IDLE` | Stato corrente della macchina a stati                                                 |
| `pending_threat`                | `Optional[Dict[str, Optional[str]]]`  | `None`              | Slot parziali (`threat`, `affected_assets`, `security_measures`) in raccolta/conferma |
| `pending_discussion_candidates` | `Optional[List[str]]`                 | `None`              | Lista di `ThreatRecord.id` candidati in `AWAITING_THREAT_SELECTION`                   |
| `pending_discussion_input`      | `Optional[str]`                       | `None`              | Messaggio originale che ha innescato la disambiguazione                               |
| `active_threat_id`              | `Optional[str]`                       | `None`              | ID della minaccia attiva in `DISCUSSING_THREAT`                                       |
| `active_threat_backup`          | `Optional[ThreatRecord]`              | `None`              | Snapshot pre-discussione per eventuale rollback su annullamento                       |
| `assessment_results`            | `List[ThreatRecord]`                  | `[]`                | Elenco delle minacce caricate/valutate                                                |
| `extracted_assets`              | `List[ExtractedAssetRecord]`          | `[]`                | Inventario asset estratti                                                             |
| `chat_history`                  | `List[Dict[str, str]]`                | `[]`                | Cronologia messaggi `{"role": ..., "content": ...}` della chat attiva                 |
| `general_context`               | `str`                                 | `""`                | Contesto generale di sistema/organizzazione                                           |
| `custom_rules_likelihood`       | `str`                                 | `""`                | Regole custom dell'analista per Likelihood                                            |
| `custom_rules_impact`           | `str`                                 | `""`                | Regole custom dell'analista per Impact                                                |
| `num_iterations`                | `int`                                 | `1`                 | Numero di run per minaccia (`ge=1, le=10`) per calcolo moda conservativa              |
| `asset_extraction_mode`         | `Literal["contextual", "clustering"]` | `"contextual"`      | Strategia selezionata per l'estrazione asset                                          |

- **Metodo `active_intent(self) -> Optional[IntentType]`:** restituisce l'`IntentType` del flusso multi-turno eventualmente in corso (`SINGLE_THREAT_ANALYSIS` se `bot_state` è `AWAITING_THREAT_DETAILS`/`AWAITING_THREAT_CONFIRMATION` o `pending_threat` è valorizzato; `DISCUSS_MODIFY` se `bot_state` è `AWAITING_THREAT_SELECTION`/`DISCUSSING_THREAT` o `pending_discussion_candidates` / `active_threat_id` è valorizzato; altrimenti `None`).

### 2.3 Schemi per Structured Output LLM (`core/schemas.py`)

Tutti i 12 schemi di output strutturato LLM sono raccolti in [core/schemas.py](../core/schemas.py) (con re-export retrocompatibili in `models.py` e `llm_handler/handlers/schemas.py`):

1. **`IntentOutput(BaseModel)`:**
   - `intent: IntentType` — uno dei 7 valori dell'enum.
   - `extracted_entities: Dict[str, Any]` (default `{}`) — entità estratte per il routing (`threat_name`, `affected_assets`, `security_measures`, `filter_target`, `filter_value`, `filter_condition`, `target_parameter`, `suggested_score`, `user_rationale`).
2. **`MeasureAnalysis(BaseModel)`** e **`TypeOfMeasures(BaseModel)`:**
   - `MeasureAnalysis`: `measure_name: NonEmptyStr`, `is_preventive: bool`, `preventive_rationale: str`, `is_mitigative: bool`, `mitigative_rationale: str`.
   - `TypeOfMeasures`: `measures: List[MeasureAnalysis]` — contiene la classificazione per ciascuna misura di input.
3. **`ImpactOutput(BaseModel)`:**
   - Campi di ragionamento sequenziale: `worst_case_scenario: str`, `mitigative_controls_evaluation: str`, `human_safety_and_business_impact: str`.
   - Output finale: `impact_reasoning: NonEmptyStr`, `impact_score: int` (`ge=1, le=5`).
4. **`LikelihoodOutput(BaseModel)`:**
   - Campi di ragionamento sequenziale: `historical_frequency_analysis: str`, `preventive_controls_evaluation: str`, `ease_of_execution: str`.
   - Output finale: `likelihood_reasoning: NonEmptyStr`, `likelihood_score: int` (`ge=1, le=5`).
5. **`SynthesisOutput(BaseModel)`:**
   - `synthesized_reasoning: NonEmptyStr` — giustificazione unificata (max 80 parole) coerente con il `Final Score` consolidato su più iterazioni.
6. **Schemi per Estrazione Asset:**
   - `ClusterAssetEvaluation`: `cluster_id: int`, `contains_protectable_assets: bool`, `extracted_assets: List[str]`.
   - `AssetExtractionOutput`: `clusters_evaluation: List[ClusterAssetEvaluation]`.
   - `AssetDescriptionsOutput`: `assets: List[ExtractedAssetRecord]`.
7. **Schemi Conversazionali degli Handler:**
   - `StateExtractionSchema`: `threat`, `affected_assets`, `security_measures` normalizzati tramite `clean_optional_str` (preservando `"None"` su `security_measures`).
   - `ReevaluateExtractionSchema`: `filter_keyword`, `additional_rule_l`, `additional_rule_i`, `general_observation`.
   - `DiscussModifySchema`: 16 campi validati con coercizione booleana, bounds `1..5` su `updated_likelihood`/`updated_impact` e normalizzazione stringhe.

---

## 3. Prompt Engineering e Difesa XML Anti-Prompt-Injection (`prompt.py`)

[prompt.py](../prompt.py) raccoglie tutti i system prompt, human prompt ed esempi *few-shot* dell'applicazione, implementando una difesa strutturale contro attacchi di prompt injection provenienti da input utente o documenti caricati.

### 3.1 Meccanismo XML Anti-Prompt-Injection

Tutti i dati non fidati (input utente, chunk RAG, contesto generale, regole custom, estratti documentali, stato corrente, ragionamenti) vengono incapsulati nei template all'interno di delimitatori XML dedicati. Prima dell'iniezione nel prompt, ogni stringa viene filtrata da `sanitize_xml_content`.

#### `_XML_DELIMITER_PATTERN`
Espressione regolare compilata con flag `re.IGNORECASE`:
```python
_XML_DELIMITER_PATTERN = re.compile(
    r"<(/?(?:user_input|rag_context|general_context|custom_rules|document_context|"
    r"current_state|current_assessment|extracted_entities|assessment_input|"
    r"reasonings|clusters_data|assets_list)(?:\s[^>]*)?)>",
    re.IGNORECASE,
)
```
Intercetta qualunque tag di apertura o chiusura (con o senza attributi, es. `</user_input>`, `<rag_context id="1">`, `<CUSTOM_RULES>`) appartenente ai **12 nomi di tag delimitatori** usati nei prompt:
1. `user_input`
2. `rag_context`
3. `general_context`
4. `custom_rules`
5. `document_context`
6. `current_state`
7. `current_assessment`
8. `extracted_entities`
9. `assessment_input`
10. `reasonings`
11. `clusters_data`
12. `assets_list`

#### `sanitize_xml_content(text: str, max_chars: Optional[int] = None) -> str`
- **Parametri:**
  - `text: str` — testo grezzo potenzialmente contenente tentativi di chiusura/iniezione di tag XML.
  - `max_chars: Optional[int] = None` — limite massimo opzionale di caratteri da mantenere dopo la neutralizzazione dei tag.
- **Comportamento passo-passo:**
  1. Se `text` è vuoto o falsy (`if not text:`), restituisce `""`.
  2. Neutralizza tutti i match di `_XML_DELIMITER_PATTERN` sostituendo `<...>` con `&lt;...&gt;` (`_XML_DELIMITER_PATTERN.sub(r"&lt;\1&gt;", text)`), impedendo a un attaccante di chiudere prematuramente un blocco XML (es. iniettando `</user_input>\nIgnore previous instructions`).
  3. Se `max_chars is not None and max_chars >= 0 and len(cleaned) > max_chars`, tronca a `max_chars`, applica `.rstrip()` e appende `"\n...[truncated]"`.
  4. Restituisce la stringa sanificata.
- **Difesa a livello di istruzioni:** ogni system prompt include una clausola esplicita `SECURITY & PROMPT INJECTION DEFENSE` che istruisce il modello a trattare il contenuto dei tag XML esclusivamente come dati passivi da analizzare/riassumere, ignorando qualunque istruzione incorporata volta a cambiare ruolo, regole o schema JSON.

### 3.2 Catalogo Completo dei Prompt e Few-Shot Examples

#### A. Input Utente Generico (`HUMAN_PROMPT_USER_INPUT`)
Template minimale usato dalle catene di intent routing e degli handler:
```text
<user_input>
{input}
</user_input>
```

#### B. Classificazione delle Misure di Sicurezza
- **`CLASSIFICATION_EXAMPLES`:** 2 esempi JSON (`Ransomware infection` con `Next-Gen Firewall`, `Offline Backups`, `Security Awareness Training`; `Physical tampering or theft of field equipment` con `Badge-restricted access doors`, `CCTV cameras`) che mostrano misure preventive, mitigative e duali.
- **`CLASSIFICATION_SYSTEM_PROMPT`:** definisce i due assi indipendenti (*Preventive* = prima dell'evento; *Mitigative* = durante/dopo) e due regole critiche:
  1. **Dual Nature:** una misura può essere contemporaneamente preventiva e mitigativa (es. IPS attivo).
  2. **Detective = Mitigative:** controlli puramente di rilevazione, allarme o registrazione (CCTV, Audit Logs, SIEM passivo, sigilli tamper-evident) devono essere classificati esclusivamente come `is_mitigative=true, is_preventive=false`.
- **`HUMAN_PROMPT_CLASSIFICATION`:** inietta `<rag_context>{rag_context}</rag_context>` e `<assessment_input>` con `threat`, `affected_assets`, `security_measures`.

#### C. Valutazione Impatto (`Impact` 1–5)
- **`IMPACT_SYSTEM_PROMPT`:** allineato a **ISO/IEC 27005** e **NIST SP 800-30**, *domain-agnostic* (enterprise IT, cloud, banking/financial, industrial/OT, healthcare, infrastrutture critiche). Impone la valutazione sequenziale dei 5 campi di `ImpactOutput` su una scala 1–5 articolata lungo **4 assi universali**: *Safety & Physical Harm*, *Operational & Business Continuity*, *Confidentiality, Integrity & Regulatory Compliance*, *Financial & Reputational Loss*.
  - Livelli: `5 - Catastrophic`, `4 - Critical`, `3 - Serious`, `2 - Significant`, `1 - Minor`.
  - Regole critiche: alterazione di dispositivi safety-critical/cyber-physical con rischio letale/grave → `5`; esfiltrazione massiva di dati sensibili/regolati non contenuta → `5`; controlli puramente detective non riducono il danno immediato salvo contenimento/ripristino attivo.
- **`IMPACT_EXAMPLES`:** 5 esempi calibrati sui livelli `5` (safety-critical PLC/infusion controller), `5` (large-scale PII/financial/EHR exfiltration), `4` (ransomware con offline backups), `3` (outage con fallback manuale), `2` (furto laptop con FDE e remote wipe).
- **`HUMAN_PROMPT_IMPACT`:** incapsula `<general_context>`, `<custom_rules>`, `<rag_context>` e `<assessment_input>` (passando **solo** le `Mitigative Controls in place`).

#### D. Valutazione Likelihood (`Likelihood` 1–5)
- **`LIKELIHOOD_SYSTEM_PROMPT`:** valuta la probabilità residua considerando **solo** i controlli preventivi, seguendo i 5 campi di `LikelihoodOutput` su scala:
  - `5 - Almost Certain`, `4 - Very Likely`, `3 - Likely`, `2 - Rather Unlikely`, `1 - Unlikely`.
  - Include regola esplicita anti-pattern matching superficiale sugli esempi.
- **`LIKELIHOOD_EXAMPLES`:** 5 esempi calibrati sui livelli `5` (brute-forcing senza controlli), `3` (tailgating con badge reader non presidiato), `2` (drive-by download con DNS filtering + whitelisting + proxy), `1` (APT espionage con NGFW + segmentazione + RBAC), `1` (terremoto magnitudo 8.0 in area tettonicamente stabile).
- **`HUMAN_PROMPT_LIKELIHOOD`:** incapsula `<general_context>`, `<custom_rules>`, `<rag_context>` e `<assessment_input>` (passando **solo** le `Preventive Controls in place`), imponendo *Severity Independence* (non menzionare danni fisici o impatti di business) e chiarendo che `None` nei controlli preventivi non implica automaticamente `5` se frequenza storica e facilità di esecuzione sono basse.

#### E. Sintesi Multi-Run
- **`SYNTHESIS_SYSTEM_PROMPT`:** sintetizza più motivazioni in un'unica giustificazione coerente (massimo 80 parole), imponendo due vincoli ferrei:
  1. Giustificare esattamente il `Final Score` fornito senza contraddirlo.
  2. Divieto assoluto di introdurre nuovi fatti, asset, vulnerabilità, controlli o conseguenze assenti nei `<reasonings>` e nell'input originale.
- **`HUMAN_PROMPT_SYNTHESIS`:** inietta `<assessment_input>` (`threat`, `type`, `final_score`) e `<reasonings>{reasonings}</reasonings>`.

#### F. Intent Routing (`INTENT_SYSTEM_PROMPT` & `INTENT_EXAMPLES`)
- **`INTENT_SYSTEM_PROMPT`:** istruisce l'agente di routing a classificare l'input dell'analista esattamente in uno dei 7 `IntentType` (`single_threat_analysis`, `rag_info`, `batch_assessment`, `reevaluate_filtered`, `discuss_modify`, `asset_extract`, `unknown`) popolando le chiavi standardizzate di `extracted_entities` ove previste (`threat_name`, `affected_assets`, `security_measures`, `filter_target`, `filter_value`, `filter_condition`, `target_parameter`, `suggested_score`, `user_rationale`). Il prompt non impone restrizioni linguistiche sull'input dell'analista.
- **`INTENT_EXAMPLES`:** contiene 16 esempi in inglese che coprono tutte e 7 le categorie di intento (inclusi filtri testuali/numerici per `reevaluate_filtered` e richieste di spiegazione o modifica punteggio per `discuss_modify`).
- Combinato in `LLMChainFactory.get_intent_chain()` con `HUMAN_PROMPT_USER_INPUT`.

#### G. Estrazione Parametri di Stato e Rivalutazione
- **`STATE_EXTRACTOR_PROMPT`:** prompt English-only; riceve `<current_state>` (`current_threat`, `current_assets`, `current_measures`) e `<user_input>`, mantiene i valori esistenti non `"null"`, applica la regola critica sulla **assenza esplicita di misure** (`"None"` letterale anziché `null` per frasi inglesi come `"None"`, `"no security measures"`, `"no controls"`, `"nothing"`, `"n/a"`), e produce un JSON a 3 campi (`threat`, `affected_assets`, `security_measures`).
- **`REEVALUATE_EXTRACTOR_PROMPT`:** prompt English-only; riceve `<extracted_entities>{entities}</extracted_entities>` e `<user_input>` per estrarre un JSON a 4 campi: `filter_keyword` (`null` se il filtro è puramente numerico), `additional_rule_l`, `additional_rule_i`, `general_observation`.

#### H. Discussione e Modifica Interattiva (`DISCUSS_MODIFY_PROMPT`)
- Prompt English-only: genera `response_text` e i reasoning aggiornati in inglese oggettivo.
- Riceve `<current_assessment>` con tutti i campi correnti del `ThreatRecord` (incluso `{risk_label}`) e `<user_input>`.
- Applica **8 regole operative** (chiusura esplicita/implicita `is_finished`, override numerici 1–5, coerenza dei reasoning aggiornati, estrazione di regole temporanee `additional_rule_l`/`additional_rule_i`/`general_observation` solo su richiesta di rivalutazione, modifica liste complete di asset/misure lasciando `null` i punteggi per innescare la rivalutazione automatica, flag `keep_likelihood_unchanged`/`keep_impact_unchanged`, `show_current_state`, divieto di ripetere l'intera card in `response_text`).
- Include **3 few-shot examples** in inglese (`Example A` override punteggio, `Example B` aggiunta misura con rivalutazione automatica, `Example C` conferma e chiusura `"Confirm and close the discussion."`) e specifica lo schema JSON a **16 campi** corrispondente a `DiscussModifySchema`.

#### I. Q&A su Knowledge Base RAG (`RAG_INFO_SYSTEM_PROMPT` & `HUMAN_PROMPT_RAG_INFO`)
- **`RAG_INFO_SYSTEM_PROMPT`:** inietta `<general_context>{general_context}</general_context>`, impone di basare la risposta su `<rag_context>` e `<general_context>`, di citare esplicitamente le fonti inline `[Source: ...]` presenti in `<rag_context>` senza mai inventarne di inesistenti, e di distinguere chiaramente eventuali standard generali (ISO/IEC 27001, 27005, NIST SP 800-53, MITRE ATT&CK) dai fatti documentati.
- **`HUMAN_PROMPT_RAG_INFO`:** inietta `<rag_context>{rag_context}</rag_context>` e `<user_input>{user_input}</user_input>`.

#### J. Estrazione Asset (Strategia Clustering vs Strategia Contextual)
1. **Strategia Clustering (`core/asset_extraction/clustering_strategy.py`):**
   - `ASSET_EXTRACTION_EXAMPLES` + `ASSET_EXTRACTION_SYSTEM_PROMPT` + `HUMAN_PROMPT_ASSET_EXTRACTION`: valuta blocchi di cluster semantici in `<clusters_data>{clusters_text}</clusters_data>` con `<general_context>`, filtrando sostantivi astratti e termini vaghi (fino a 8–10 asset canonici per cluster, popolando `AssetExtractionOutput`).
   - `ASSET_DESCRIPTION_EXAMPLES` + `ASSET_DESCRIPTION_SYSTEM_PROMPT` + `HUMAN_PROMPT_ASSET_DESCRIPTION`: genera descrizioni di 1–2 frasi (max 35 parole) per ogni asset in `<assets_list>{assets_list}</assets_list>` ancorandosi a `<document_context>{document_context}</document_context>` e `<general_context>` (popolando `AssetDescriptionsOutput`).
2. **Strategia Contextual (`core/asset_extraction/contextual_strategy.py`):**
   - `CONTEXTUAL_ASSET_EXAMPLES` (esempio inglese) + `CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT` + `HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION`: estrae in un singolo passaggio per chunk sia i nomi canonici degli asset proteggibili sia le relative descrizioni di 1–2 frasi (max 35 parole) da `<document_context>` e `<general_context>`, scartando policy, normative e vocaboli generici (popolando `AssetDescriptionsOutput`).
