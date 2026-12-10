# 09 — Strategia di Test, Qualità del Codice e Pipeline CI

Questo documento descrive l'architettura della suite di test unitari di **Risk Assessment Copilot (`Risk_Analysis_Bot`)**, le tecniche adottate per eseguire tutti i test in completo isolamento da un server Ollama live, la configurazione di `pytest`, `coverage` e `black` in [`pyproject.toml`](../pyproject.toml), le dipendenze di runtime/sviluppo e il funzionamento della pipeline di Continuous Integration definita in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

---

## Indice

1. [Strategia di Testing senza Server Ollama Live](#1-strategia-di-testing-senza-server-ollama-live)
2. [Fixture Condivise (`tests/conftest.py`)](#2-fixture-condivise-testsconftestpy)
3. [Mappa Dettagliata dei 15 File di Test (`tests/test_*.py`)](#3-mappa-dettagliata-dei-15-file-di-test-teststest_py)
4. [Configurazione di Progetto, Coverage e Formattazione (`pyproject.toml`)](#4-configurazione-di-progetto-coverage-e-formattazione-pyprojecttoml)
5. [Dipendenze di Runtime e Sviluppo](#5-dipendenze-di-runtime-e-sviluppo)
6. [Note Operative per l'Esecuzione Locale](#6-note-operative-per-lesecuzione-locale)
7. [Pipeline GitHub Actions (`.github/workflows/ci.yml`)](#7-pipeline-github-actions-githubworkflowsciyml)

---

## 1. Strategia di Testing senza Server Ollama Live

L'intera suite unitaria in [`tests/`](../tests) è progettata per essere **deterministica, veloce ed eseguibile offline** senza avviare un demone Ollama né effettuare chiamate HTTP verso endpoint esterni.

L'isolamento dai servizi esterni e dall'ambiente locale viene garantito attraverso cinque meccanismi combinati:

1. **Mocking del layer LLM e delle catene LangChain:**
   - Nei test di `LLMChainFactory` (`tests/test_llm_chains.py`), la classe `core.llm_chains.ChatOllama` viene sostituita tramite `@patch("core.llm_chains.ChatOllama")`, verificando i parametri costruttore (`model`, `temperature`, `base_url`, `num_ctx`, `num_predict`, `client_kwargs`, `format`, `seed`) e le chiamate a `with_structured_output(...)` senza istanziare client HTTP reali.
   - Nei test di `RiskAnalyzer`, `RiskAgentExecutor`, degli handler conversazionali e di `AssetExtractor`, `LLMChainFactory` e le singole catene restituite (`get_classification_chain()`, `get_likelihood_chain()`, `get_impact_chain()`, `get_synthesis_chain()`, `get_intent_chain()`, `get_rag_info_chain()`, `get_asset_extraction_chain()`, `get_asset_description_chain()`, `get_contextual_asset_extraction_chain()`) sono sostituiti con `unittest.mock.MagicMock`.
   - Gli output strutturati vengono simulati restituendo direttamente istanze Pydantic di `models.py` oppure tramite `side_effect` per testare errori transitori, retry di Tenacity, `None` in output e rollback.
2. **Mocking degli embedding e di ChromaDB:**
   - Nei test di `RAGEngine` (`tests/test_rag_engine.py`) e di `AssetExtractor` (`tests/test_asset_extractor.py`), `OllamaEmbeddings` e `Chroma` vengono patchati tramite `@patch("core.rag_engine.OllamaEmbeddings")`, `@patch("core.rag_engine.Chroma")` e `@patch("core.asset_extractor.OllamaEmbeddings")`.
   - Per il clustering matematico e la deduplica semantica in `test_asset_extractor.py`, `embed_documents` restituisce vettori `float` sintetici controllati (per calcolare norme L2, similarità coseno, silhouette score e fusione di cluster in modo deterministico).
3. **Mocking dei trasporti HTTP e delle dipendenze opzionali:**
   - `check_ollama_health` in `tests/test_ui_helpers.py` viene testato patchando `ui.helpers.requests.get` per simulare risposte `HTTP 200`, `HTTP 500`, `requests.ConnectionError` e JSON malformati.
   - Per i test NLP in `test_asset_extractor.py`, il modello spaCy reale `en_core_web_sm` viene usato nei test di estrazione sintagmi (`extract_candidate_nouns`), mentre i test di thread-safety e fallback leggero usano rispettivamente `@patch("core.asset_extractor.spacy.load")` e una callback `nlp_loader` che solleva `RuntimeError`.
4. **Isolamento del filesystem e delle variabili d'ambiente:**
   - Tutte le operazioni su disco (sessioni JSON, chat, documenti di sistema, directory `chroma_db` fittizie, `core_kb_dir`) usano la fixture built-in `tmp_path` di `pytest`.
   - Tutti i test di configurazione (`tests/test_config.py`) azzerano esplicitamente le variabili d'ambiente tramite `monkeypatch.delenv(..., raising=False)` e passano `_env_file=None` a `Settings(...)` per non leggere eventuali `.env` locali.
5. **Separazione della logica UI pure-Python dai widget Streamlit:**
   - I file strettamente legati al runtime Streamlit (`app.py`, `ui/sidebar.py`, `ui/tab_chat.py`, `ui/tab_report.py`, `ui/tab_assets.py`) sono esclusi dal calcolo della coverage in `pyproject.toml`, mentre tutta la logica pura è concentrata in `ui/helpers.py` ed è coperta da `tests/test_ui_helpers.py`, che verifica anche tramite analisi AST che `streamlit` non venga mai importato.

---

## 2. Fixture Condivise (`tests/conftest.py`)

Il file [`tests/conftest.py`](../tests/conftest.py) definisce 3 fixture condivise automaticamente disponibili in tutta la suite di test, costruite con dati sintetici completamente agnostici rispetto al dominio.

### `sample_threat_factory`

```python
@pytest.fixture
def sample_threat_factory():
```

- **Scopo:** Factory fixture per costruire istanze `ThreatRecord` (`models.py`) con valori di default validi e personalizzabili per singolo test.
- **Funzione interna restituita:**
  ```python
  def _make(
      threat_id: str = "t-1",
      threat: str = "Unauthorized Access",
      affected_assets: str = "Core API",
      security_measures: str = "MFA, Firewall",
      likelihood: int = 2,
      impact: int = 3,
      risk_factor: int = 6,
  ) -> ThreatRecord
  ```
- **Comportamento:** Istanzia e restituisce un `ThreatRecord` popolando `id=threat_id` e gli altri campi dai parametri passati (sfruttando i validatori Pydantic di `ThreatRecord`, incluso `_sync_risk_factor` e i valori di default per `status`, `preventive_measures`, `mitigative_measures`, `likelihood_reasoning`, `impact_reasoning`).
- **Utilizzo nella suite:** Impiegata in `test_risk_analyzer.py`, `test_executor.py`, `test_handlers.py` e `test_storage.py`.

### `sample_session_state`

```python
@pytest.fixture
def sample_session_state(sample_threat_factory) -> SessionStateData:
```

- **Dipendenze:** Richiede `sample_threat_factory`.
- **Valore di ritorno:** Un'istanza `SessionStateData` autonoma con:
  - `general_context = "Synthetic web platform handling user authentication and billing."`
  - `assessment_results` contenente 2 `ThreatRecord`:
    1. `id="t-1"`, `threat="Credential Stuffing"`, `affected_assets="Auth Gateway"`, `security_measures="MFA, Rate Limiting"`, `likelihood=3`, `impact=4`, `risk_factor=12`.
    2. `id="t-2"`, `threat="Service Disruption"`, `affected_assets="Billing Database"`, `security_measures="Daily Backup"`, `likelihood=2`, `impact=2`, `risk_factor=4`.
- **Utilizzo nella suite:** Impiegata nei test di filtraggio e rivalutazione mirata in `test_handlers.py`.

### `mock_rag_engine`

```python
@pytest.fixture
def mock_rag_engine():
```

- **Comportamento:** Crea un `unittest.mock.MagicMock()` impostando `rag.retrieve_context.return_value = "Synthetic reference policy context."`.
- **Valore di ritorno:** Oggetto `MagicMock` utilizzabile come drop-in replacement di `RAGEngine` nei test di `RiskAnalyzer`, `RiskAgentExecutor` e `handle_rag_info`.

---

## 3. Mappa Dettagliata dei 15 File di Test (`tests/test_*.py`)

La tabella seguente riassume i 15 moduli di test presenti in [`tests/`](../tests) (14 unit/smoke + 1 live integration), i componenti applicativi verificati e le tecniche di mocking adottate.

| File di Test | Modulo / Package Sotto Test | Tecniche di Isolamento / Mock |
| :--- | :--- | :--- |
| [`tests/test_config.py`](../tests/test_config.py) | `config.py` | `monkeypatch.delenv` / `monkeypatch.setenv`, `Settings(_env_file=None)` |
| [`tests/test_models.py`](../tests/test_models.py) | `models.py` | Validazione pura Pydantic senza mock |
| [`tests/test_protocols.py`](../tests/test_protocols.py) | `protocols.py` | Verifica `@runtime_checkable` `Protocol` sulle implementazioni concrete (con `@patch` su `OllamaEmbeddings`) |
| [`tests/test_prompts.py`](../tests/test_prompts.py) | `prompt.py`, contratti con `models.py` | Compilazione locale `ChatPromptTemplate` senza chiamate LLM |
| [`tests/test_llm_chains.py`](../tests/test_llm_chains.py) | `core/llm_chains.py` | `@patch("core.llm_chains.ChatOllama")` |
| [`tests/test_rag_engine.py`](../tests/test_rag_engine.py) | `core/rag_engine.py` | `@patch` su `Chroma`, `OllamaEmbeddings`, `DirectoryLoader`, `tmp_path` |
| [`tests/test_risk_analyzer.py`](../tests/test_risk_analyzer.py) | `core/risk_analyzer.py` | Mock `LLMChainFactory` + `mock_rag_engine` + `@patch("core.risk_analyzer.ThreadPoolExecutor")` |
| [`tests/test_asset_extractor.py`](../tests/test_asset_extractor.py) | `core/asset_extractor.py`, `core/asset_extraction/*` | `@patch` su `OllamaEmbeddings`, `spacy.load`, mock `LLMChainFactory`, `tmp_path` |
| [`tests/test_formatting.py`](../tests/test_formatting.py) | `llm_handler/formatting.py` | Funzione pura parametrizzata senza mock |
| [`tests/test_executor.py`](../tests/test_executor.py) | `llm_handler/executor.py` | `@patch` su tutti i 6 handler, mock `intent_chain`, `mock_rag_engine` |
| [`tests/test_handlers.py`](../tests/test_handlers.py) | `llm_handler/handlers/*` | `@patch("llm_handler.handlers.common.ChatPromptTemplate")`, mock `analyzer`/`extractor`/`factory` |
| [`tests/test_storage.py`](../tests/test_storage.py) | `storage/*` | `tmp_path`, `ThreadPoolExecutor` reale per concorrenza su disco |
| [`tests/test_ui_helpers.py`](../tests/test_ui_helpers.py) | `ui/helpers.py` | Analisi AST import, `@patch("ui.helpers.requests.get")`, `tmp_path` |
| [`tests/test_ui_smoke.py`](../tests/test_ui_smoke.py) | `app.py`, `ui/*` | `streamlit.testing.v1.AppTest`, `@patch` sui servizi AI/RAG e `tmp_path` |
| [`tests/test_integration_ollama.py`](../tests/test_integration_ollama.py) | E2E live (`RAGEngine`, `RiskAnalyzer`, `ContextualAssetStrategy`, `RiskAgentExecutor`) | Marker `@pytest.mark.integration` (escluso di default in CI), Ollama + `Chroma` reali |

---

### 3.1 `tests/test_config.py` (`config.py`)

Verifica il caricamento tipizzato delle impostazioni tramite `Settings(BaseSettings)`, gli alias retrocompatibili (`AliasChoices`), i validatori Pydantic, la configurazione idempotente del logging e tutti gli export di modulo.

- **Helper interno `_clear_config_env(monkeypatch)`:** Rimuove tutte le 23 chiavi elencate in `_ALL_CONFIG_ENV_KEYS` (`OLLAMA_BASE_URL`, `BASE_URL`, `OLLAMA_MODEL`, `MODEL_NAME`, `EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_MODEL`, `LLM_TEMPERATURE`, `TEMPERATURE`, `LLM_NUM_CTX`, `NUM_CTX`, `LLM_REQUEST_TIMEOUT`, `LLM_PARALLEL_ENABLED`, `LLM_MAX_WORKERS`, `BASE_RAG_DIR`, `CORE_KB_DIR`, `ASSET_DOCS_DIR`, `CHROMA_PERSIST_DIR`, `SESSION_FILE`, `WORKSPACES_DIR`, `CHATS_DIR`, `DEFAULT_CONTEXT`, `RAG_SCORE_THRESHOLD`, `LOG_LEVEL`) per garantire test deterministici.
- **`test_settings_safe_defaults(monkeypatch)`:** Verifica i 17 valori di default sicuri istanziando `Settings(_env_file=None)` (inclusi `base_url == "http://localhost:11434"`, `model_name == "llama3.1"`, `embedding_model == "nomic-embed-text"`, `temperature == 0.1`, `llm_num_ctx == 8192`, `llm_request_timeout == 120.0`, `llm_parallel_enabled is False`, `llm_max_workers == 2`, `core_kb_dir == "./base_rag_documents"`, `rag_score_threshold == 0.35`, `log_level == "INFO"`).
- **`test_settings_env_overrides_modern_names(monkeypatch)`:** Verifica l'override tramite i nomi canonici (`OLLAMA_BASE_URL` con normalizzazione degli spazi e rimozione degli slash finali, `OLLAMA_MODEL`, `EMBEDDING_MODEL`, `LLM_TEMPERATURE`, `LLM_NUM_CTX`, `LLM_REQUEST_TIMEOUT`, `LLM_PARALLEL_ENABLED`, `LLM_MAX_WORKERS`, `BASE_RAG_DIR`, `RAG_SCORE_THRESHOLD`, `LOG_LEVEL`).
- **`test_settings_env_overrides_legacy_aliases(monkeypatch)`:** Verifica la retrocompatibilità con gli alias legacy (`BASE_URL`, `MODEL_NAME`, `OLLAMA_EMBEDDING_MODEL`, `TEMPERATURE`, `NUM_CTX`, `CORE_KB_DIR`).
- **`test_settings_validation_errors(monkeypatch, invalid_kwargs)`:** Parametrizzato su 10 casi non validi (`base_url` con schema `ftp://` o senza schema, `temperature` fuori da `[0.0, 2.0]`, `llm_num_ctx` sotto il minimo, `llm_request_timeout <= 0`, `llm_max_workers` fuori intervallo `0` o `32`, `rag_score_threshold` fuori da `[0.0, 1.0]`) e verifica il sollevamento di `ValidationError`.
- **`test_configure_logging_and_module_exports(monkeypatch)`:** Verifica `configure_logging("DEBUG")`, il fallback a `INFO` per livelli invalidi (`"NOT_A_LEVEL"`) o omessi, ripristinando poi il livello precedente del root logger; verifica inoltre `get_settings()` e la presenza di tutti i 17 attributi esportati a livello di modulo in `config`.

---

### 3.2 `tests/test_models.py` (`models.py`)

Verifica tutti gli `Enum`, i modelli di stato e dominio, i validatori custom, gli invarianti di calcolo e gli schemi per structured output LLM.

- **`test_enums_values()`:** Controlla i valori stringa esatti di `BotStateEnum` (5 stati: `IDLE`, `AWAITING_THREAT_DETAILS`, `AWAITING_THREAT_CONFIRMATION`, `AWAITING_THREAT_SELECTION`, `DISCUSSING_THREAT`) e `IntentType` (7 intenti).
- **`test_threat_record_and_session_state_defaults()`:** Verifica i valori di default in inglese di `ThreatRecord` (`likelihood=1`, `impact=1`, `risk_factor=1`, `preventive_measures="Not yet classified"`, `mitigative_measures="Not yet classified"`), `ExtractedAssetRecord` (`description="Description not available."`) e `SessionStateData` (`bot_state=IDLE`, liste vuote, `num_iterations=1`), oltre agli helper `has_classified_measures()` e `has_reasoning()`.
- **`test_llm_output_models()`:** Istanzia e valida tutti i modelli di structured output: `IntentOutput`, `MeasureAnalysis`, `TypeOfMeasures`, `ImpactOutput`, `LikelihoodOutput`, `SynthesisOutput`, `ClusterAssetEvaluation`, `AssetExtractionOutput`, `AssetDescriptionsOutput`.
- **`test_evaluation_status_and_threat_record_defaults()`:** Controlla `EvaluationStatus` (`PENDING`, `EVALUATED`, `ERROR`), lo stripping automatico dei campi `NonEmptyStr` di `ThreatRecord` (`id`, `threat`, `affected_assets`, `security_measures`), i default `status=PENDING`, `error_message=None`, i reasoning di default e la valorizzazione esplicita di stato `ERROR` con `error_message`.
- **`test_threat_record_validation_errors(invalid_kwargs)`:** Parametrizzato su 12 casi invalidi (`likelihood` `0`/`6`, `impact` `0`/`-1`/`6`, `risk_factor` `0`/`26`, stringhe vuote o di soli spazi per `threat`/`id`/`affected_assets`/`security_measures`, `affected_assets=None`).
- **`test_threat_record_risk_factor_auto_sync()`:** Verifica il model validator `_sync_risk_factor` sia quando `risk_factor` è omesso sia quando viene passato un `risk_factor` incoerente (ricalcolato automaticamente come `likelihood * impact`).
- **`test_impact_and_likelihood_score_bounds(bad_score)`:** Parametrizzato su `[0, 6]` per `ImpactOutput.impact_score` e `LikelihoodOutput.likelihood_score`.
- **`test_llm_and_asset_string_validators()`:** Verifica che stringhe vuote o di soli spazi sollevino `ValidationError` in `ImpactOutput.impact_reasoning`, `LikelihoodOutput.likelihood_reasoning`, `SynthesisOutput.synthesized_reasoning`, `ExtractedAssetRecord.name` e `MeasureAnalysis.measure_name`.
- **`test_session_state_num_iterations_bounds(bad_iterations)`:** Verifica i limiti `[1, 10]` per `SessionStateData.num_iterations` (`0` e `11` rifiutati, `10` accettato).
- **`test_session_state_legacy_json_backward_compatibility()`:** Valida tramite `SessionStateData.model_validate(...)` un payload JSON legacy privo di `status`, `error_message` e `description`, verificando l'applicazione corretta dei default retrocompatibili.
- **`test_threat_record_update_scores_valid_and_clear_error()`:** Testa `ThreatRecord.update_scores(...)` con aggiornamento completo (`likelihood`, `impact`, `status=EVALUATED`, `clear_error=True`), valore di ritorno fluent (`returned is record`), ricalcolo `risk_factor` e aggiornamento parziale di un solo punteggio.
- **`test_threat_record_update_scores_invalid_values(bad_kwargs)`:** Parametrizzato su 6 input invalidi (`0`, `6`, `9`, booleano `True`, stringa `"4"`) verificando il sollevamento di `ValueError` e l'atomicità (i valori originali del record non vengono mutati).

---

### 3.3 `tests/test_prompts.py` (`prompt.py`)

Verifica l'integrità sintattica dei template LangChain, i contratti delle variabili di input, la validità JSON degli esempi few-shot rispetto agli schemi Pydantic e le difese XML contro la prompt injection.

- **Costante `PROMPT_CHAIN_CONTRACTS` & `test_prompt_templates_compile_format_and_match_input_variables(...)`:** Test parametrizzato su tutti i 12 contratti prompt del progetto (`classification`, `impact`, `likelihood`, `synthesis`, `intent`, `rag_info`, `state_extractor`, `reevaluate_extractor`, `discuss_modify`, `asset_extraction`, `asset_description`, `contextual_asset_extraction`). Verifica che `ChatPromptTemplate.from_messages(...)` con eventuali `.partial(...)` esponga esattamente le `input_variables` attese, che `.format_messages(...)` produca esattamente 2 messaggi (`system` e `human`), che tutti i valori del payload compaiano nel testo renderizzato e che non restino placeholder `{var_name}` non risolti.
- **`test_likelihood_prompt_schema_alignment()`:** Verifica che `LIKELIHOOD_SYSTEM_PROMPT` contenga tutti i campi di `models.LikelihoodOutput.model_fields` (e non il campo obsoleto `final_reasoning`).
- **`test_impact_prompt_domain_agnostic_axes_and_rules()`:** Verifica i 4 assi domain-agnostic (`Safety & Physical Harm`, `Operational & Business Continuity`, `Confidentiality, Integrity & Regulatory Compliance`, `Financial & Reputational Loss`), tutti i campi di `models.ImpactOutput` e il parsing di tutti e 5 gli esempi JSON in `IMPACT_EXAMPLES` (punteggi `[5, 5, 4, 3, 2]`).
- **`test_xml_anti_prompt_injection_tags_and_defenses()`:** Verifica la presenza dei tag XML strutturali (`<general_context>`, `<custom_rules>`, `<rag_context>`, `<user_input>`, `<document_context>`), le istruzioni `[Source:` in `RAG_INFO_SYSTEM_PROMPT` e la presenza dell'avviso `PROMPT INJECTION` in tutti e 12 i system prompt.
- **`test_discuss_modify_rendered_contains_valid_16_key_json_examples()`:** Renderizza `DISCUSS_MODIFY_PROMPT` + `HUMAN_PROMPT_USER_INPUT`, verifica le tag `<current_assessment>` / `<user_input>`, la presenza di tutte le 16 chiavi del contratto JSON e la validità strutturale dei 3 esempi few-shot (override punteggio, aggiornamento misure con punteggi `null`, chiusura `is_finished: True`).
- **`test_intent_and_contextual_asset_examples_schema_validity()`:** Estrae e valida via Pydantic i blocchi JSON di `INTENT_EXAMPLES` (`>= 12` blocchi validati su `IntentOutput`), `CLASSIFICATION_EXAMPLES` (`TypeOfMeasures`), `LIKELIHOOD_EXAMPLES` (`LikelihoodOutput`), `ASSET_EXTRACTION_EXAMPLES` (`AssetExtractionOutput`), `ASSET_DESCRIPTION_EXAMPLES` (`AssetDescriptionsOutput`) e `CONTEXTUAL_ASSET_EXAMPLES` (1 esempio JSON valido in inglese per `AssetDescriptionsOutput`).
- **`test_state_extractor_prompt_documents_none_security_measures_rule()`:** Verifica le 4 variabili di `STATE_EXTRACTOR_PROMPT` e la documentazione esplicita della regola `"security_measures": "None"` (per input come `"no security measures"`).
- **`test_user_input_rendered_once_exclusively_in_human_xml(sys_prompt, payload)`:** Parametrizzato su `STATE_EXTRACTOR_PROMPT`, `REEVALUATE_EXTRACTOR_PROMPT` e `DISCUSS_MODIFY_PROMPT`, verifica che `{input}` non sia mai nel system prompt e che l'input utente venga renderizzato esattamente una volta dentro `<user_input>\n...\n</user_input>`.
- **`test_sanitize_xml_content_neutralizes_delimiters_and_truncates()`:** Verifica l'escape di tag delimitatori (es. `</user_input>`, `<user_input>`, `</RAG_CONTEXT>`, `<rag_context>`) in entità `&lt;...&gt;`, la preservazione di tag non riservati (`<other_tag>`) e testo vuoto, e il troncamento con suffisso `"\n...[truncated]"` quando `max_chars` è impostato.

---

### 3.4 `tests/test_llm_chains.py` (`core/llm_chains.py`)

Verifica la configurazione di `ChatOllama` e la costruzione di tutte le 9 catene LCEL esposte da `LLMChainFactory`.

- **`test_get_llm_options(mock_chat_ollama)`:** Verifica i parametri predefiniti passati a `ChatOllama` (`num_ctx=8192`, `num_predict=800`, `client_kwargs={"timeout": 120.0}`) e gli override espliciti (`num_predict=1024`, `json_format=True` → `format="json"`, `temperature=0.0`, `seed=42`).
- **`test_num_ctx_custom_factory_and_override(mock_chat_ollama)`:** Verifica l'impostazione personalizzata di `num_ctx=16384` e `request_timeout=45.0` a livello di factory e l'override per-chiamata `get_llm(num_ctx=12288)`.
- **`test_asset_chains_enforce_minimum_num_ctx_8192(mock_chat_ollama)`:** Verifica che `get_asset_extraction_chain()` e `get_asset_description_chain()` impongano un minimo di `num_ctx=8192` quando la factory è configurata con `num_ctx=4096`, mantenendo invece `16384` quando superiore.
- **`test_get_contextual_asset_extraction_chain(mock_chat_ollama)`:** Verifica che `get_contextual_asset_extraction_chain()` forzi `num_ctx >= 8192`, `temperature=0.0`, `seed=42`, `num_predict=2048` e colleghi `with_structured_output(core_schemas.AssetDescriptionsOutput)`.
- **`test_chain_builders(mock_chat_ollama)`:** Verifica l'istanziazione non nulla di tutte e 9 le catene (`get_classification_chain`, `get_likelihood_chain`, `get_impact_chain`, `get_synthesis_chain`, `get_intent_chain`, `get_rag_info_chain`, `get_asset_extraction_chain`, `get_asset_description_chain`, `get_contextual_asset_extraction_chain`) e che `with_structured_output` venga chiamato esattamente 8 volte (tutte tranne `get_rag_info_chain`).
- **`test_invoke_with_retry_handles_transient_error_and_none()`:** Verifica `core.llm_utils.invoke_with_retry` sul recupero dopo errore transitorio e sul controllo `allow_none=False` / `True`.

---

### 3.5 `tests/test_rag_engine.py` (`core/rag_engine.py`)

Verifica inizializzazione lazy e thread-safe del vector store, indicizzazione idempotente con hashing SHA-256, caricamento resiliente UTF-8/CP1252, filtraggio per soglia di rilevanza e isolamento multi-workspace.

- **`test_get_vectorstore_existing_and_cached`:** Verifica il riuso di una persistenza esistente (`chroma.sqlite3`) e la memorizzazione in cache (due chiamate a `get_vectorstore()` invocano `Chroma(...)` una sola volta).
- **`test_get_vectorstore_initializes_from_core_kb`:** Verifica il popolamento iniziale automatico via `DirectoryLoader` quando `persist_dir` è vuoto e `core_kb_dir` contiene documenti.
- **`test_add_documents_from_texts_and_retrieve_context`:** Verifica i casi limite di lista vuota o contenuto vuoto (`0`), l'inserimento di testo valido, il recupero via `as_retriever` (`retrieve_context`) e il messaggio di fallback `"No additional context available."` su risultati vuoti.
- **`test_deterministic_sha256_ids_and_intra_batch_deduplication`:** Verifica la deduplica intra-batch di contenuti uguali con path diversi (`/docs/policy.txt` vs `policy.txt`), la lunghezza a 64 caratteri degli ID SHA-256 e il determinismo dell'ID al reinserimento.
- **`test_compute_chunk_id_and_add_splits_edge_cases`:** Verifica la normalizzazione della sorgente in `_compute_chunk_id` (`""`, `"unknown"`, `"/"` generano lo stesso hash) e il contatore per-source in `_add_splits_idempotent` quando `chunk_index` manca nei metadata.
- **`test_get_vectorstore_loads_txt_and_md_utf8`:** Verifica il caricamento reale da filesystem (anche in sottodirectory annidate) di file `.txt` e `.md` UTF-8.
- **`test_get_vectorstore_handles_loader_and_indexing_errors`:** Verifica che errori del loader (`RuntimeError`) o dell'indicizzazione (`add_documents` in errore) non blocchino la restituzione del vector store.
- **`test_retrieve_context_source_formatting`:** Verifica la formattazione `[Source: <basename>]\n...` con `include_sources=True` rispetto a `include_sources=False`.
- **`test_retrieve_context_score_threshold_and_fallback`:** Verifica il filtraggio tramite `similarity_search_with_relevance_scores`, l'override per-chiamata di `score_threshold` e il fallback automatico ad `as_retriever` su vector store che non espongono punteggi reali.
- **`test_retrieve_context_empty_query_and_exception_resilience`:** Verifica che query vuote o di soli spazi non attivino `Chroma` e che eccezioni in retrieval o inserimento degradino in modo sicuro (`"No additional context available."` / `0`).
- **`test_list_sources_and_reset_vectorstore`:** Verifica `list_sources()` (deduplica basename e ordinamento, gestione metadata vuoti ed eccezioni) e `reset_vectorstore()` (via `reset_collection`, no-op su `_vectorstore is None`, e doppio fallback su `delete_collection`).
- **`test_get_vectorstore_thread_safety_concurrent_calls`:** Lancia 6 thread concorrenti sincronizzati con `threading.Barrier` verificando che `Chroma(...)` venga inizializzato esattamente una volta sotto `RLock`.
- **`test_get_vectorstore_loads_core_kb_when_collection_count_is_zero`:** Verifica che, anche se `chroma.sqlite3` esiste già su disco, un conteggio `count() == 0` attivi il caricamento da `core_kb_dir` con metadato `source`.
- **`test_get_vectorstore_resilient_fallback_on_cp1252_and_corrupt_files`:** Verifica la lettura resiliente di file `cp1252`, il salto dei file binari non decodificabili e il caricamento dei file `.md` validi.
- **`test_stale_chunk_cleanup_retrieve_threshold_and_list_sources`:** Verifica la cancellazione preventiva dei chunk obsoleti (`where={"source": ...}`) al re-upload, il retrieval con soglia di rilevanza (`similarity_search_with_relevance_scores`) e il fallback `as_retriever`, oltre a `list_sources()` con deduplica e ordinamento basename.

---

### 3.6 `tests/test_risk_analyzer.py` (`core/risk_analyzer.py`)

Verifica classificazione delle misure di sicurezza, valutazione di Likelihood e Impact con retry, consolidamento multi-run conservativo, esecuzione sequenziale/parallela e gestione degli errori con rollback.

- **Helper `_make_analyzer(...)`:** Costruisce un `RiskAnalyzer` con `LLMChainFactory` e le 4 catene (`cls_chain`, `l_chain`, `i_chain`, `s_chain`) completamente mockate.
- **`test_classify_security_measures_success_and_fallback`:** Verifica la separazione in `preventive_measures` e `mitigative_measures`, il filtraggio anti-allucinazione delle misure non presenti nell'input, il caso `"None"` e il fallback conservativo (entrambe le categorie ricevono tutte le misure) su errore LLM.
- **`test_evaluate_likelihood_and_impact_success_and_error`:** Verifica la restituzione di `LikelihoodOutput` / `ImpactOutput` e il sollevamento di `RiskEvaluationError` dopo esaurimento di `max_retries=2`.
- **`test_evaluate_likelihood_retries_transient_error`:** Verifica il recupero trasparente al secondo tentativo quando il primo solleva un `RuntimeError` transitorio.
- **`test_synthesize_reasoning_success_and_fallback`:** Verifica la sintesi tramite `s_chain`, il fallback al primo reasoning disponibile su errore della catena e il messaggio di fallback su lista vuota.
- **`test_evaluate_single_threat_preserves_scores_on_error`:** Verifica che, con `raise_on_error=False`, un fallimento su Likelihood o su Impact mantenga inalterati i punteggi originali (`likelihood`, `impact`, `risk_factor`), marchi il record con `EvaluationStatus.ERROR`, valorizzi `error_message` e inserisca il marcatore `[LLM EVALUATION ERROR]` nel reasoning di default (`"Pending evaluation."`).
- **`test_evaluate_single_threat_raise_on_error_true`:** Verifica che `raise_on_error=True` propaghi `RiskEvaluationError`.
- **`test_conservative_mode_selects_highest_on_tie`:** Verifica su `num_iterations=2` che, in caso di parità modale (es. `[2, 4]` e `[2, 5]`), venga selezionato il punteggio più alto (`4` e `5`, `risk_factor=20`), e che `_select_conservative_mode([])` sollevi `ValueError`.
- **`test_evaluate_list_of_threats_invokes_progress_callback`:** Verifica la chiamata ordinata di `progress_callback(current, total, record)` su una lista di minacce.
- **`test_evaluate_single_threat_sequential_vs_parallel_modes`:** Verifica che con `parallel_enabled=False` `ThreadPoolExecutor` non venga istanziato, mentre con `parallel_enabled=True` l'esecuzione parallela produca il risultato atteso.
- **`test_evaluate_single_and_list_of_threats_single_and_multi_iterations`:** Verifica sia `num_iterations=1` (senza chiamata di sintesi) sia `num_iterations=3` (con sintesi applicata).
- **`test_classify_security_measures_fast_path_and_flexible_matching`:** Verifica il fast-path senza chiamate LLM né RAG per valori vuoti (`""`, `"None"`, `"N/D"`, `"n/a"`) e il matching flessibile (`"Next-Generation Firewall"` vs `"Next-Gen Firewall"`) scartando i controlli allucinati.
- **`test_consolidate_dimension_skips_synthesis_for_single_valid_reason`:** Verifica che, quando alla moda statistica scelta corrisponde una sola motivazione (es. punteggi `[2, 3, 4]` su 3 run), la sintesi LLM venga saltata per quella dimensione mantenendo direttamente la motivazione del punteggio vincente.
- **`test_evaluate_single_threat_rollback_preserves_valid_reasoning`:** Verifica che in caso di errore durante una rivalutazione di un record già analizzato in precedenza, oltre ai punteggi vengano preservati i `likelihood_reasoning` e `impact_reasoning` validi preesistenti.
- **`test_none_structured_output_raises_risk_evaluation_error_and_acronym_matching`:** Verifica che un output strutturato `None` sollevi `RiskEvaluationError` (`"empty structured output"`) e testa `_measure_matches` su acronimi (`"Multi-Factor Authentication"` vs `"mfa, firewall"`) e caratteri accentati.

---

### 3.7 `tests/test_asset_extractor.py` (`core/asset_extractor.py`, `core/asset_extraction/*`)

Verifica sia la façade `AssetExtractor` sia i sotto-componenti modulari (`SystemDocumentStore`, `AssetDeduplicator`, `ContextualAssetStrategy`, `ClusteringAssetStrategy`) per entrambe le modalità (`clustering` e `contextual`).

- **Helper `_make_extractor(tmp_path, mock_emb_cls)`:** Istanzia `AssetExtractor` con `OllamaEmbeddings` e `LLMChainFactory` mockati e `docs_dir` temporaneo.
- **`test_document_management_and_text_loading`:** Verifica `save_uploaded_documents` (inclusa aggiunta estensione `.txt` e filtro contenuti vuoti), `list_documents` e `load_documents_text(extra_text=...)`.
- **`test_get_nlp_missing_model_raises`:** Verifica il sollevamento di `RuntimeError` quando il modello spaCy configurato non è installato.
- **`test_extract_candidate_nouns_spacy`:** Esegue spaCy reale (`en_core_web_sm`) su testo tecnico con sigle e sintagmi (`API`, `VPN`, `DNS`, `telemetry node`), verificando l'esclusione dei falsi positivi verbali e il flag `include_noun_chunks=False`.
- **`test_compute_embeddings_and_clustering`:** Verifica il batching e la normalizzazione L2 in `compute_embeddings`, i casi limite (`[]`, `< 3` termini con `silhouette=1.0`) e la scelta automatica di `k` in `cluster_kmeans_optimal`.
- **`test_cohesion_filtering_and_merging`:** Verifica `_compute_internal_cohesion`, `filter_clusters_by_cohesion` (scarto dei cluster a bassa coesione e riassorbimento singleton affini) e `merge_similar_clusters`.
- **`test_select_dedup_snippets_descriptions_and_pipeline`:** Copre l'intera pipeline `clustering`: `select_asset_clusters_with_llm`, `deduplicate_assets`, `_extract_relevant_snippets` (con fallback se nessuna keyword corrisponde), `generate_asset_descriptions` (con fallback su asset non descritti dall'LLM) ed esecuzione end-to-end di `extract_assets_pipeline`.
- **`test_delete_document_and_path_security`:** Verifica eliminazione, gestione file inesistenti e protezione anti path-traversal (`../outside.txt`, path assoluti esterni, `../../escaped_name.md` in `SystemDocumentStore`).
- **`test_contextual_mode_end_to_end_italian`:** Verifica `mode="contextual"` su testo italiano con deduplica lessicale e semantica (`server PACS` / `Server PACS`, `firewall perimetrale` / `Perimetral Firewall`) preservando le descrizioni più informative.
- **`test_contextual_mode_empty_text_and_llm_error_resilience`:** Verifica gestione testo vuoto e resilienza su `RuntimeError` LLM nella strategia `contextual`.
- **`test_extract_assets_pipeline_invalid_mode_raises`:** Verifica il sollevamento di `ValueError` per `mode="unknown_mode"`.
- **`test_asset_deduplicator_fallback_without_spacy_and_semantic_records`:** Verifica `AssetDeduplicator` quando `nlp_loader` fallisce (fallback lightweight) sia per `deduplicate_names` sia per `deduplicate_records` (scelta della descrizione migliore).
- **`test_workspace_isolation_and_cp1252_decoding`:** Verifica l'isolamento tra due `SystemDocumentStore` (`ws-alpha` vs `ws-beta`), l'impossibilità di cancellazione cross-workspace, la decodifica `cp1252` e l'integrazione via `AssetExtractor(..., workspace_id=...)`.
- **`test_extract_relevant_snippets_skips_oversized_first_paragraph`:** Verifica che un paragrafo iniziale più lungo di `max_chars` venga saltato selezionando il paragrafo successivo pertinente.
- **`test_get_nlp_thread_safety`:** Verifica tramite `ThreadPoolExecutor(max_workers=4)` che `_SHARED_NLP_CACHE` e `_SHARED_NLP_LOCK` carichino il modello `spacy.load` una sola volta su 8 chiamate concorrenti.
- **`test_contextual_strategy_uses_factory_chain_and_retries`:** Verifica che `ContextualAssetStrategy` usi `chain_factory.get_contextual_asset_extraction_chain()` e ritenti in caso di errore transitorio al primo chunk.

---

### 3.8 `tests/test_formatting.py` (`llm_handler/formatting.py`)

Verifica la mappatura dei punteggi di rischio sulle 5 bande cromatiche ed etichette testuali.

- **`test_get_risk_indicator_bands(risk_factor, expected)`:** Test parametrizzato sui valori limite di tutte le 5 fasce di `get_risk_indicator`:
  - `1`, `3` → `("🟢", "Very low")`
  - `4`, `6` → `("🟡", "Low")`
  - `7`, `12` → `("🟠", "Medium")`
  - `13`, `16` → `("🔴", "High")`
  - `17`, `25` → `("🚨", "Very high")`

---

### 3.9 `tests/test_executor.py` (`llm_handler/executor.py`)

Verifica il riconoscimento dei comandi di annullamento inglesi, `SessionStateData.active_intent()`, il ripristino dello stato conversazionale e il routing tramite registry (`IntentHandler` / `build_default_executor`) in `RiskAgentExecutor`.

- **`test_is_cancel_command()`:** Verifica la normalizzazione e il matching per comandi di annullamento inglesi (`"cancel"`, `" /Cancel! "`, `"never mind."`, `"abort"`) e il rifiuto di parole italiane (`"annulla"` -> `False`) o comandi operativi (`"analyze threat alpha"`).
- **`test_cancel_active_flow(sample_threat_factory)`:** Verifica la pulizia completa di `pending_threat`, `active_threat_id`, `active_threat_backup`, il ritorno a `BotStateEnum.IDLE`, il rollback delle modifiche su `assessment_results` usando `active_threat_backup`, e il messaggio neutro `"Operation cancelled."` quando lo stato è già `IDLE`.
- **`test_session_state_active_intent()`:** Verifica la mappatura `SessionStateData.active_intent()` verso `SINGLE_THREAT_ANALYSIS`, `DISCUSS_MODIFY` o `None`.
- **`test_executor_registry_routing_and_overrides()`:** Inietta un registry `Dict[IntentType, IntentHandler]` mockato e verifica:
  1. Intercettazione di `"cancel"` quando è presente un `pending_threat`, con salvataggio di 2 messaggi in `chat_history`.
  2. Dispatch corretto per tutti e 6 i valori di `IntentType` in stato `IDLE` passando `IntentRequest`.
  3. Fallback `"Intent not recognized"` su errore di `intent_chain.invoke`.
  4. **Cortocircuito del router (`intent_chain.invoke.assert_not_called()`):** verifica che `intent_chain` non venga invocata negli stati attivi `AWAITING_THREAT_DETAILS`, `AWAITING_THREAT_CONFIRMATION` (sia `"confirm"` sia `"cancel"`), `DISCUSSING_THREAT` e `AWAITING_THREAT_SELECTION`.
- **`test_build_default_executor_wires_registry_and_supports_registration()`:** Verifica che `build_default_executor(...)` registri tutti e 6 gli `IntentHandler` e che `register_handler(...)` permetta l'estensione OCP senza modificare `RiskAgentExecutor`.

---

### 3.10 `tests/test_handlers.py` (`llm_handler/handlers/*`)

È il file di test più esteso della suite (1135 righe) e verifica gli helper comuni (`common.py`), gli schemi Pydantic con validatori custom (`schemas.py`) e tutti e 6 gli handler conversazionali (`single_threat.py`, `batch.py`, `reevaluate.py`, `discuss.py`, `rag_info.py`, `asset_extract.py`).

- **`test_common_helpers_and_schemas()`:** Verifica `clean_optional_str` (con e senza `allow_none_literal=True`), `format_recent_history` (troncamento a 500 caratteri), e la validazione/normalizzazione di `StateExtractionSchema`, `ReevaluateExtractionSchema` e `DiscussModifySchema` (inclusi punteggi fuori range `99` → `None` e valori `None` su booleani/stringhe).
- **`test_invoke_structured_prompt_direct_and_fallback`:** Verifica il doppio percorso di `invoke_structured_prompt`: esecuzione primaria via `with_structured_output` e fallback automatico a `JsonOutputParser` quando il percorso primario solleva eccezione.
- **`test_invoke_structured_prompt_primary_without_json_format_and_xml_wrapping`:** Verifica che la chiamata primaria usi `factory.get_llm()` senza `json_format=True` e incapsuli `{input}` nei tag `<user_input>` nel messaggio `human`.
- **`test_handle_rag_info_success_history_and_error`:** Verifica Q&A via `rag_info_chain`, inclusione di `Recent Conversation History:` quando `chat_history` è popolata, retry automatico su errore transitorio e messaggio di errore controllato su fallimento persistente.
- **`test_handle_single_threat_full_flow_missing_none_recap_modify_confirm`:** Simula una conversazione completa multi-turno (`IDLE` → `AWAITING_THREAT_DETAILS` → fast-path `"none"` senza chiamare LLM → `AWAITING_THREAT_CONFIRMATION` → modifica misure in conferma → `"confirm"` → `evaluate_single_threat` → `IDLE`).
- **`test_handle_single_threat_fast_path_complete_first_message`:** Verifica il passaggio diretto a `AWAITING_THREAT_CONFIRMATION` quando tutti e 3 i parametri arrivano già dalle entità dell'intento al primo messaggio, seguito da conferma `"confirm"`.
- **`test_handle_single_threat_error_status_report`:** Verifica il formato del report quando `evaluate_single_threat` restituisce `EvaluationStatus.ERROR` (`"Threat Analysis Failed"`, `"ERROR"`, `error_message`).
- **`test_handle_batch_assessment`:** Verifica il caso report vuoto, l'ordinamento decrescente per `risk_factor` e l'evidenziazione dei record in stato `EvaluationStatus.ERROR`.
- **`test_handle_reevaluate_filtered_variants`:** Verifica l'estrazione di regole temporanee via `ReevaluateExtractionSchema` e la rivalutazione selettiva del solo sottoinsieme corrispondente (`"Auth"`), lasciando invariate le altre minacce.
- **`test_handle_reevaluate_filtered_zero_matches_does_not_reevaluate`:** Verifica che con zero corrispondenze `evaluate_list_of_threats` non venga invocato.
- **`test_handle_reevaluate_filtered_numeric_operators`:** Testa `filter_threats_by_condition` con operatori `>=`, `<=`, `>`, `==` sui campi inglesi (`impact`, `likelihood`, `risk_factor`, `risk factor`).
- **`test_handle_reevaluate_filtered_short_keywords_and_intersection_and_rischio_and_error`:** Verifica il filtro `"risk factor >= 12"`, keyword corte a 2 caratteri (`"AI"`), intersezione AND tra filtro testuale e filtro numerico, e resa degli errori nel riepilogo.
- **`test_handle_asset_extract_branches`:** Verifica gestione eccezioni, caso `candidate_terms_count == 0`, caso nessun asset selezionato e merge con arricchimento descrizioni al completamento.
- **`test_handle_asset_extract_avoids_duplicate_general_context`:** Verifica che `extra_text` venga lasciato vuoto quando `list_documents()` non è vuoto (evitando duplicazione di `general_context`) e popolato con `general_context` quando non ci sono documenti su disco.
- **`test_handle_discuss_modify_flows`:** Verifica report vuoto, minaccia non trovata, ingresso in `DISCUSSING_THREAT`, modifica punteggio, inclusione `chat_history` nel follow-up, rivalutazione selettiva di sola Likelihood (`eval_likelihood=True, eval_impact=False, reclassify_measures=False`) e chiusura.
- **`test_handle_discuss_modify_disambiguation`:** Verifica il passaggio a `AWAITING_THREAT_SELECTION` con più candidati, la gestione della selezione invalida (`"99"`) e la selezione valida (`"2"`).
- **`test_handle_discuss_modify_first_message_includes_state`:** Verifica che il primo messaggio di discussione includa il riepilogo `Current Assessment for: ...`.
- **`test_handle_discuss_modify_final_message_includes_new_state_and_diff`:** Verifica che alla chiusura vengano mostrati `Updated Assessment for: ...` e la sezione `### Modifications Applied` con diff prima/dopo.
- **`test_handle_discuss_modify_direct_close_command`:** Verifica la chiusura immediata su `"confirm"` senza invocare l'LLM.
- **`test_handle_discuss_modify_assets_and_measures_reassessment`:** Verifica tutti i 6 casi di modifica in discussione: cambio asset, cambio `security_measures` (con riclassificazione), cambio `preventive_measures` + `mitigative_measures` (senza riclassificazione), cambio solo `mitigative_measures` (solo Impact ricalcolato), cambio `security_measures` con punteggi espliciti bloccati (solo riclassificazione) e flag `keep_likelihood_unchanged` / `keep_impact_unchanged`.
- **`test_handle_discuss_modify_orphan_active_threat_id_resets_state`:** Verifica il reset sicuro a `IDLE` se `active_threat_id` non esiste più in `assessment_results`.
- **`test_handle_discuss_modify_word_boundary_show_state_override_and_reeval_priority`:** Verifica il matching con word-boundary (`"AI"` non matcha `"email"`), `show_current_state=True`, pulizia `error_message` e stato `EVALUATED` su override manuale, e priorità del punteggio ricalcolato rispetto a `suggested_score` con scarto del `response_text` pre-rivalutazione.

---

### 3.11 `tests/test_storage.py` (`storage/*`)

Verifica persistenza atomica, confinamento path anti-traversal, lock thread-safe per percorso, quarantena di file corrotti e isolamento multi-sessione.

- **`test_session_repository_save_load_and_missing(tmp_path, sample_threat_factory)`:** Verifica `load()` con file assente (restituisce `SessionStateData` con `default_context`), `save()` e successivo `load()` completo.
- **`test_session_repository_corrupted_json(tmp_path)`:** Verifica che un `session.json` sintatticamente corrotto venga spostato in `<filepath>.corrupt` restituendo uno stato pulito di fallback.
- **`test_chat_repository_crud_and_sorting(tmp_path)`:** Copre l'intero ciclo CRUD di `ChatRepository`: `list_chats()` vuoto e ordinato per `mtime` decrescente, `create_chat()` con sanitizzazione e suffisso numerico (`_1`) e prefisso `Chat_`, caricamento formato lista e formato dict legacy `{"messages": [...]}`, gestione JSON corrotto, validazione `rename_chat` (nomi invalidi, inesistenti, identici, collisioni, rinomina valida) e `delete_chat`.
- **`test_session_repository_multithreaded_concurrency(tmp_path)`:** 8 worker concorrenti eseguono 25 cicli `save` + `load` ciascuno verificando integrità del JSON finale e assenza di file temporanei `.tmp_*` residui.
- **`test_chat_repository_multithreaded_concurrency(tmp_path)`:** 8 worker concorrenti eseguono 25 cicli `save_chat` + `load_chat` sulla stessa chat verificando validità JSON e assenza di `.tmp_*`.
- **`test_multi_workspace_isolation(tmp_path)`:** Verifica l'isolamento completo su disco tra i workspace `alice` e `bob` (`workspaces/alice` vs `workspaces/bob`) sia per `SessionRepository` sia per `ChatRepository`.
- **`test_chat_repository_path_traversal_and_edge_case_names(tmp_path)`:** Testa input malevoli (`".."`, `"."`, `"..."`, `"../../etc/passwd"`, `".hidden_file"`, `"a" * 250`) verificando confinamento dentro `chats_dir`, assenza di file nascosti e lunghezza controllata.
- **`test_ensure_safe_path_rejects_escape_and_base_dir(tmp_path)`:** Verifica che `ensure_safe_path` rifiuti sia i path esterni (`../outside.json`) sia la directory base stessa, accettando solo path interni.
- **`test_atomic_write_json_cleans_up_temp_file_on_error(tmp_path)`:** Verifica che un errore di serializzazione JSON (`TypeError` su `object()`) non crei il file target e rimuova il file `.tmp_*`.
- **`test_sanitize_safe_name_edge_cases()` & `test_strict_sanitize_name()`:** Verificano troncamento, rimozione `..`, prefisso di fallback in `sanitize_safe_name` e restituzione `None` per nomi illegali in `strict_sanitize_name`.
- **`test_atomic_write_text_and_read_text_with_fallback(tmp_path)`:** Verifica `atomic_write_text`, `read_text_with_fallback` (`cp1252`, file corrotti con `fallback_errors=None` vs `"replace"`, file mancanti) e `decode_text_bytes`.
- **`test_get_path_lock_normalizes_symlinks_via_realpath(tmp_path)`:** Verifica che symlink e file reale condividano lo stesso `RLock` in `get_path_lock` (con `pytest.skip` se l'OS non supporta la creazione di symlink senza privilegi).

---

### 3.12 `tests/test_ui_helpers.py` (`ui/helpers.py`)

Verifica tutte le funzioni pure di supporto all'interfaccia Streamlit senza dipendenze dal runtime di Streamlit.

- **`test_ui_helpers_has_zero_streamlit_imports()`:** Verifica tramite l'AST sorgente di `ui/helpers.py` che non esistano import diretti o indiretti di `streamlit` (in modo indipendente dall'ordine di esecuzione rispetto a `tests/test_ui_smoke.py`).
- **`TestSanitizeWorkspaceId`:** Testa `sanitize_workspace_id` su ID validi, con whitespace o caratteri rimossi (`test_valid_and_cleaned_ids`) e su input invalidi (`None`, stringhe vuote, lunghezza `< 3` o `> 64`, `../../`, interi) che devono restituire `None` (`test_invalid_ids_return_none`).
- **`test_refresh_conversational_context_resets_state()`:** Verifica l'azzeramento di `bot_state`, `pending_threat`, `pending_discussion_candidates`, `pending_discussion_input`, `active_threat_id` e `active_threat_backup`.
- **`TestParseAndValidateThreatsJson`:** Verifica parsing di array JSON `[...]` (`test_valid_json_array`), oggetti `{"threats": [...]}` (`test_valid_json_object_with_threats_key`), JSON/UTF-8 corrotti (`test_corrupted_json_and_non_utf8_bytes`), struttura radice non supportata (`test_unsupported_root_structure`), isolamento errori per singolo elemento in liste miste (`test_mixed_valid_and_invalid_items`) e riassegnazione con warning degli ID duplicati (`test_duplicate_ids_are_reassigned_with_warning`).
- **`TestMergeExtractedAssets`:** `test_merge_dedup_and_enrich_description` verifica la fusione case-insensitive degli asset estratti con sostituzione delle descrizioni placeholder `"Descrizione non disponibile."` quando un nuovo record porta una descrizione valida.
- **`TestExportHelpers`:** Verifica ordinamento decrescente per `risk_factor` in `export_threats_to_json` e `export_threats_to_csv` (incluse intestazioni CSV), `export_assets_to_json` / `export_assets_to_csv` e la protezione contro CSV Formula Injection (prefisso `'` davanti a `=`, `+`, `-`, `@`, `\t`, `\r`) sia per minacce sia per asset (`test_csv_formula_injection_sanitized_for_threats_and_assets`).
- **`TestDecodeUploadedText`:** Verifica `decode_uploaded_text` su `utf-8-sig`, `utf-8` e `cp1252`.
- **`TestCheckOllamaHealth`:** Verifica tutti i rami di `check_ollama_health` patchando `requests.get`: successo con modelli presenti (anche con suffisso `:latest`), modello atteso mancante, `HTTP 500`, `requests.ConnectionError` e JSON non valido.
- **`TestSupportsKwarg`:** Verifica la funzione utility `supports_kwarg` in `ui/helpers.py` su funzioni con parametro esplicito, senza parametro, con `**kwargs` e su oggetti non callable (`123`).
- **`TestWorkspaceDirectoryLayout`:** Verifica `get_workspace_paths` (sottodirectory `session.json`, `chats`, `system_documents`, `documents_rag`, `chroma_db` in modo cross-platform tramite `os.path.join` e rifiuto di ID invalidi con `ValueError`), `save_workspace_rag_documents` (sanitizzazione path, estensione `.txt` di fallback, filtro vuoti), `seed_workspace_rag_documents` (seeding dei soli nuovi workspace senza ripopolare quelli esistenti) e `clear_report_widget_keys` (rimozione selettiva di `l_*` e `i_*` preservando le altre chiavi di stato).

### 3.13 `tests/test_ui_smoke.py` (`app.py`, `ui/*`)

Smoke test end-to-end basati su `streamlit.testing.v1.AppTest` (con servizi AI/RAG mockati e filesystem temporaneo `tmp_path`):
- **`test_app_smoke_renders_all_tabs_and_workspace_switching`:** Verifica avvio senza eccezioni, titolo `"Risk Assessment Copilot"`, rendering di tutti e 3 i tab (`Assistente Analisi (Chat)`, `Report Minacce`, `Asset Estratti`), caricamento via `?workspace=ws-smoke1` e pulizia pulita delle chiavi widget/stato al cambio a `?workspace=ws-smoke2`.
- **`test_reset_workspace_ui_state_clears_report_and_workspace_keys`:** Verifica la rimozione delle chiavi `l_*`, `i_*` e `_WORKSPACE_UI_KEYS`.

### 3.14 `tests/test_integration_ollama.py` (`@pytest.mark.integration`)

Suite opzionale di 4 test live (`pytestmark = pytest.mark.integration`, esclusi di default in CI tramite `addopts = "-m 'not integration'"`, eseguibili manualmente con `pytest -m integration -v` quando Ollama è attivo):
- `test_integration_rag_engine_real_chroma` (con `Chroma` reale su `tmp_path`)
- `test_integration_risk_analyzer_real_ollama`
- `test_integration_contextual_asset_strategy_real_ollama`
- `test_integration_executor_end_to_end_real_ollama`

---

## 4. Configurazione di Progetto, Coverage e Formattazione (`pyproject.toml`)

Il file [`pyproject.toml`](../pyproject.toml) centralizza i metadati di progetto e le configurazioni di `pytest`, `coverage` e `black`.

### Metadati `[project]`

- `name = "risk-analysis-bot"`
- `version = "0.2.0"`
- `description = "Interactive Cyber & Physical Risk Assessment Copilot (ISO/IEC 27005)"`
- `readme = "README.md"`
- `requires-python = ">=3.10"`

### Opzioni `pytest` (`[tool.pytest.ini_options]`)

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "-m 'not integration'"
markers = [
    "integration: live end-to-end tests requiring a running Ollama server and models",
]
```

- `testpaths = ["tests"]`: limita la discovery predefinita alla sola cartella `tests/` quando `pytest` viene eseguito senza argomenti posizionali.
- `pythonpath = ["."]`: aggiunge la root del repository al `sys.path` in fase di test, permettendo import assoluti diretti (`from config import ...`, `from core.rag_engine import ...`, `from ui.helpers import ...`).
- `addopts = "-m 'not integration'"`: esclude di default i 4 test live in `tests/test_integration_ollama.py` (eseguibili localmente con `pytest -m integration -v`); la suite unitaria + UI smoke attuale conta **205 passed, 1 skipped, 4 deselected**.

### Regole `coverage` (`[tool.coverage.run]` e `[tool.coverage.report]`)

```toml
[tool.coverage.run]
source = ["."]
omit = [
    "app.py",
    "tests/*",
    "ui/__init__.py",
    "ui/sidebar.py",
    "ui/tab_*.py",
    ".venv/*",
    "venv/*",
    "setup.py",
]

[tool.coverage.report]
show_missing = true
```

- `source = ["."]` misura la copertura sull'intero codebase Python del progetto.
- `omit` esclude:
  - I file dell'interfaccia Streamlit runtime (`app.py`, `ui/__init__.py`, `ui/sidebar.py`, `ui/tab_*.py`), la cui logica di business/helper è invece estratta e testata in `ui/helpers.py`.
  - I file di test stessi (`tests/*`), gli ambienti virtuali (`.venv/*`, `venv/*`) e l'eventuale `setup.py`.
- `show_missing = true` stampa in console i numeri di riga non coperti per ciascun modulo al termine dell'esecuzione con `--cov`.

### Regole `black` (`[tool.black]`)

```toml
[tool.black]
extend-exclude = '''
/(
    Lib
  | Scripts
  | Include
  | etc
  | share
  | chroma_db
  | \.venv
  | venv
)/
'''
```

- `extend-exclude` impedisce a `black` (incluso `black --check .` in CI) di analizzare o riformattare directory di virtual environment presenti sia in sottocartelle (`.venv`, `venv`) sia direttamente nella root del repository (`Lib`, `Scripts`, `Include`, `etc`, `share`), oltre alla persistenza locale `chroma_db`.

---

## 5. Dipendenze di Runtime e Sviluppo

### Dipendenze di Runtime (`requirements.txt`)

Definite in [`requirements.txt`](../requirements.txt):

| Categoria | Pacchetto | Vincolo Versione | Ruolo nel Progetto |
| :--- | :--- | :--- | :--- |
| **Web UI** | `streamlit` | `>=1.40,<2.0` | Rendering interfaccia web, stato di sessione e cache |
| **Validazione & Config** | `pydantic` | `>=2.10,<3.0` | Schemi di dominio, validazione record e structured output |
| **Validazione & Config** | `pydantic-settings` | `>=2.6,<3.0` | Caricamento tipizzato `Settings` da env / `.env` |
| **Validazione & Config** | `python-dotenv` | `>=1.0,<2.0` | Supporto lettura file `.env` |
| **LLM & RAG** | `langchain` | `>=0.3.20,<0.4` | Orchestrazione catene e utility RAG |
| **LLM & RAG** | `langchain-core` | `>=0.3.40,<0.4` | `ChatPromptTemplate`, `Document`, parser e runnable LCEL |
| **LLM & RAG** | `langchain-community` | `>=0.3.20,<0.4` | `DirectoryLoader`, `TextLoader` |
| **LLM & RAG** | `langchain-ollama` | `>=0.3.0,<0.4` | Integrazione `ChatOllama` e `OllamaEmbeddings` |
| **LLM & RAG** | `langchain-chroma` | `>=0.2.0,<0.3` | Wrapper vector store `Chroma` |
| **LLM & RAG** | `langchain-text-splitters` | `>=0.3.0,<0.4` | `RecursiveCharacterTextSplitter` per chunking RAG e asset |
| **LLM & RAG** | `chromadb` | `>=1.0,<2.0` | Database vettoriale persistente locale |
| **LLM & RAG** | `ollama` | `>=0.4,<1.0` | Client Python sottostante a `langchain-ollama` |
| **NLP & Clustering** | `spacy` | `>=3.8,<3.9` | Estrazione sintagmi/lemmi e deduplica lessicale asset |
| **NLP & Clustering** | `scikit-learn` | `>=1.5,<2.0` | `silhouette_score` nella strategia clustering |
| **NLP & Clustering** | `numpy` | `>=2.0,<3.0` | Calcolo vettoriale, k-means sferico e similarità coseno |
| **Resilienza & HTTP** | `tenacity` | `>=9.0,<10.0` | Policy di retry esponenziale in `RiskAnalyzer` e strategia contextual |
| **Resilienza & HTTP** | `requests` | `>=2.32,<3.0` | Healthcheck `/api/tags` verso il server Ollama |

### Dipendenze di Sviluppo (`requirements-dev.txt`)

Definite in [`requirements-dev.txt`](../requirements-dev.txt) (eredita `-r requirements.txt`):

| Pacchetto | Vincolo Versione | Ruolo nel Progetto |
| :--- | :--- | :--- |
| `pytest` | `>=8.0,<9.0` | Runner dei test unitari |
| `pytest-cov` | `>=5.0,<7.0` | Misurazione coverage e enforcement `--cov-fail-under=80` |
| `black` | `>=24.0,<26.0` | Verifica e formattazione uniforme del codice |
| `ruff` | `>=0.6,<1.0` | Linting statico veloce (in CI con `--select F,E9`) |

---

## 6. Note Operative per l'Esecuzione Locale

### Setup dell'ambiente di sviluppo

```bash
pip install -r requirements-dev.txt
python -m spacy download en_core_web_sm
```

Il download di `en_core_web_sm` è obbligatorio prima di lanciare i test: `tests/test_asset_extractor.py` (`test_extract_candidate_nouns_spacy`) carica effettivamente il modello spaCy per verificare la tokenizzazione, l'estrazione dei `noun_chunks` e la lemmatizzazione.

### Comandi consigliati in locale

```bash
# Eseguire tutta la suite usando testpaths = ["tests"] da pyproject.toml
pytest

# Eseguire la suite con report di coverage e soglia minima dell'80% (come in CI)
pytest --cov --cov-fail-under=80

# Eseguire linting e controllo formattazione (come in CI)
ruff check --select F,E9 .
black --check .
```

> [!WARNING]
> **Evitare `pytest .` nella root del repository:** se nell'ambiente locale il virtualenv risiede direttamente nella directory principale del progetto (con cartelle quali `Lib/`, `Scripts/`, `Include/`, `etc/`, `share/` oltre a `.venv/`), passare esplicitamente `.` come target a `pytest` scavalca `testpaths = ["tests"]` configurato in `pyproject.toml` e spinge pytest a raccogliere eventuali file di test presenti all'interno dei pacchetti di terze parti installati nel virtualenv. Utilizzare sempre `pytest` (senza argomento path) oppure `pytest tests/`.

---

## 7. Pipeline GitHub Actions (`.github/workflows/ci.yml`)

La pipeline di integrazione continua è definita in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) con nome workflow `CI`.

### Trigger, Permessi e Concorrenza

- **Eventi trigger:**
  - `push` sui branch `master`, `main` e su qualsiasi branch con prefisso `"branch-*"`.
  - `pull_request` verso `master` e `main`.
- **Permessi:** `permissions: contents: read` (principio del privilegio minimo).
- **Concorrenza:** `group: ${{ github.workflow }}-${{ github.ref }}` con `cancel-in-progress: true`, per annullare automaticamente esecuzioni obsolete sullo stesso branch o PR.

### Matrice e Step del Job `test`

- **Runner:** `ubuntu-24.04`
- **Strategia:** `fail-fast: false` su matrice `python-version: ["3.10", "3.11"]`.
- **Sequenza degli step:**
  1. **Checkout repository:** `actions/checkout@v4`.
  2. **Set up Python:** `actions/setup-python@v5` con `cache: "pip"` e `cache-dependency-path: "requirements*.txt"`.
  3. **Install dependencies:**
     - `python -m pip install --upgrade pip setuptools wheel`
     - `pip install -r requirements-dev.txt`
     - `python -m spacy download en_core_web_sm`
  4. **Lint code with Ruff:** `ruff check --select F,E9 .` (verifica errori di sintassi `E9` e regole Pyflakes `F`, come variabili non usate o import mancanti).
  5. **Check code formatting with Black:** `black --check .` (verifica conformità alla formattazione senza modificare i file, rispettando `extend-exclude` in `pyproject.toml`).
  6. **Run unit tests with coverage:** `pytest --cov --cov-fail-under=80` (esegue tutti i test in `tests/` usando `pyproject.toml` e fallisce la build se la copertura globale sui moduli inclusi scende sotto l'80%).

### Diagramma della Pipeline CI

```mermaid
flowchart LR
    T["Trigger: push (master, main, branch-*) o pull_request (master, main)"] --> C["Checkout repository (actions/checkout@v4)"]
    C --> P["Setup Python 3.10 / 3.11 + pip cache (actions/setup-python@v5)"]
    P --> D["Install requirements-dev.txt + spacy download en_core_web_sm"]
    D --> R["Ruff lint: ruff check --select F,E9 ."]
    R --> B["Black format check: black --check ."]
    B --> UT["Pytest + Coverage gate: pytest --cov --cov-fail-under=80"]
```
