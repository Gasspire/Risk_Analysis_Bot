# Panoramica Architetturale e Bootstrap (`00_overview.md`)

**Risk Assessment Copilot** è un'applicazione modulare e *domain-agnostic* per l'analisi dei rischi di sicurezza informatica e operativi, allineata agli standard **ISO/IEC 27005** e **NIST SP 800-30**. Il sistema combina modelli LLM eseguiti localmente tramite **Ollama**, un motore di **Retrieval-Augmented Generation (RAG)** basato su **ChromaDB**, una pipeline dual-mode di estrazione degli asset e un agente conversazionale a stati finiti esposto attraverso un'interfaccia **Streamlit** multi-workspace.

---

## 1. Architettura a Layer e Mappa delle Dipendenze

Il progetto è strutturato in cinque layer principali con separazione netta delle responsabilità, supportati da un layer trasversale di configurazione, modelli dati e prompt:

1. **Entrypoint (`app.py`)**: gestisce la richiesta a Streamlit, il caching globale e per workspace, il routing via query parameter `?workspace=<id>`, il reset controllato dello stato UI e la composizione delle viste.
2. **Presentation Layer (`ui/`)**:
   - `ui/sidebar.py`, `ui/tab_chat.py`, `ui/tab_report.py`, `ui/tab_assets.py`: componenti grafici Streamlit.
   - `ui/helpers.py`: utility in Python prive di dipendenze Streamlit per effettuare: sanificazione CSV/ID, validazione JSON, export, healthcheck Ollama, risoluzione path di workspace.
3. **Conversational Orchestration Layer (`llm_handler/`)**:
   - `llm_handler/executor.py`: orchestratore che interroga `state.active_intent()` per instradare direttamente i flussi multi-turno già attivi oppure eseguire l'*intent routing* in `IDLE`, gestisce l'intercettazione dei comandi di annullamento inglesi (`cancel_active_flow`, con rollback su `active_threat_backup` e reset a `IDLE`), esegue il dispatch tramite registry `Dict[IntentType, IntentHandler]` (assemblato da `build_default_executor(...)`) e aggiorna `chat_history`.
   - `llm_handler/handlers/`: contratto uniforme `base.py` (`IntentRequest`, `IntentHandler`), handler/adapter specializzati per ogni intento (`single_threat.py`, `batch.py`, `reevaluate.py`, `discuss.py`, `rag_info.py`, `asset_extract.py`), moduli estratti di supporto (`threat_resolver.py`, `change_applier.py`, `threat_filter.py`), helper condivisi (`common.py`) e `schemas.py` (re-export retrocompatibile di `core/schemas.py`); le transizioni effettive tra gli stati di `BotStateEnum` sono gestite da `single_threat.py` e `discuss.py`/`threat_resolver.py`.
   - `llm_handler/formatting.py`: formattazione Markdown deterministica (`format_threat_state`, `format_single_threat_result`, `format_assessment_summary_list`, `format_candidate_selection_prompt`, `format_final_discussion_summary`) e mappatura del `risk_factor` su indicatori visivi (`get_risk_indicator`).
4. **Core Domain & AI Layer (`core/`)**:
   - `core/llm_chains.py` & `core/llm_utils.py`: factory centralizzata `LLMChainFactory` (con builder generico `_build_chain`) per istanze `ChatOllama` e catene LangChain con structured output, più `invoke_with_retry` e `clean_optional_str` condivisi.
   - `core/schemas.py`: sede canonica dei 12 schemi Pydantic usati per lo structured output LLM (`IntentOutput`, `TypeOfMeasures`, `LikelihoodOutput`, `ImpactOutput`, `SynthesisOutput`, `AssetExtractionOutput`, `AssetDescriptionsOutput`, `StateExtractionSchema`, `ReevaluateExtractionSchema`, `DiscussModifySchema`, ecc.).
   - `core/risk_analyzer.py`: motore di classificazione controlli (Preventive/Mitigative) e valutazione *Likelihood*, *Impact* e *Risk Factor* con supporto multi-run e retry on failure.
   - `core/rag_engine.py`: motore `RAGEngine` su ChromaDB con indicizzazione incrementale idempotente e persistenza sicura su disco (`add_and_persist_documents` / `save_source_documents`) di documenti `.txt`/`.md` isolata per workspace.
   - `core/asset_extractor.py` & `core/asset_extraction/`: façade con registry di strategie (`AssetExtractionStrategy`), strategie (`contextual` e `clustering` scomposta in `noun_extractor.py`, `clusterer.py`, `describer.py`), deduplica/merge (`deduplicator.py`) e store documenti (`document_store.py`).
5. **Persistence Layer (`storage/`)**:
   - `storage/file_utils.py`: locking per percorso (`RLock`), *path confinement* e scrittura JSON atomica (`os.replace`).
   - `storage/session_repository.py`: persistenza dello stato `SessionStateData` con quarantena automatica dei file corrotti.
   - `storage/chat_repository.py`: gestione CRUD multi-chat con salvataggio atomico.
6. **Foundation Layer (`config.py`, `models.py`, `protocols.py`, `prompt.py`)**: impostazioni tipizzate Pydantic (`Settings`), modelli di dominio/stato e costanti di default inglesi in `models.py` (con re-export retrocompatibili degli schemi LLM), contratti `@runtime_checkable` `Protocol` per Dependency Inversion e Interface Segregation tra layer, template dei prompt English-only con difesa XML anti-prompt-injection.

> [!NOTE]
> Nessun modulo del layer `core/`, `llm_handler/`, `storage/` o `ui/helpers.py` importa `streamlit`. Questo isolamento consente l'esecuzione completa della suite di test unitari in modalità *headless* senza dipendere dal runtime web.

---

## 2. Bootstrap dell'Applicazione (`app.py`)

[app.py](../app.py) è un entrypoint sottile (*thin entrypoint*) progettato per essere rieseguito a ogni interazione utente secondo il modello reattivo di Streamlit, delegando il caching dei servizi ai decoratori `@st.cache_resource` e la logica applicativa ai layer sottostanti.

### 2.1 Inizializzazione Logging e Configurazione Pagina

All'avvio del modulo, prima di qualsiasi componente UI:

1. Verifica `if hasattr(config, "configure_logging"):` e invoca `config.configure_logging()`, configurando il root logger con il livello definito in `Settings.log_level` (default `INFO`).
2. Chiama `st.set_page_config(page_title="Risk Assessment Copilot", layout="wide")` per impostare il titolo del tab browser e il layout a tutta larghezza.

### 2.2 Caching dei Servizi Globali e per Workspace

#### `get_core_services()`
- **Decoratore:** `@st.cache_resource`
- **Comportamento:** istanzia e restituisce un'unica istanza condivisa di `LLMChainFactory` per l'intero processo server Streamlit. Non mantiene stato per-utente o per-workspace, incapsulando esclusivamente i parametri di connessione Ollama e la costruzione delle catene LangChain.

#### `get_workspace_services(_chain_factory: LLMChainFactory, ws_id: str)`
- **Decoratore:** `@st.cache_resource(max_entries=16, ttl=3600)`
- **Parametri:**
  - `_chain_factory: LLMChainFactory` — prefissato con `_` affinché Streamlit lo escluda dall'hashing della chiave di cache, effettuando il caching esclusivamente su `ws_id`.
  - `ws_id: str` — identificativo sanificato del workspace attivo.
- **Valore di ritorno:** tupla `(rag_engine, risk_analyzer, asset_extractor, agent_executor)`.
- **Logica interna passo-passo:**
  1. Calcola i percorsi isolati del workspace tramite `get_workspace_paths(ws_id, getattr(config, "WORKSPACES_DIR", "./workspaces"))`.
  2. Se il workspace è nuovo (`documents_rag/` e `chroma_db/` non esistono ancora), popola automaticamente `ws_paths["rag_documents_dir"]` dai file `.txt`/`.md` presenti in `BASE_RAG_DIR` (`config.CORE_KB_DIR`) tramite `seed_workspace_rag_documents(...)`.
  3. Istanzia `RAGEngine(persist_dir=ws_paths["chroma_dir"], core_kb_dir=ws_paths["rag_documents_dir"])`: sia il database vettoriale ChromaDB (`chroma_db/`) sia la directory sorgente dei documenti RAG del workspace (`documents_rag/`) sono quindi confinati all'interno del workspace specifico.
  4. Istanzia `RiskAnalyzer(chain_factory=_chain_factory, rag_engine=rag_engine)`.
  5. Istanzia `AssetExtractor(chain_factory=_chain_factory, docs_dir=ws_paths["system_documents_dir"])`.
  6. Istanzia `build_default_executor(chain_factory=_chain_factory, rag_engine=rag_engine, risk_analyzer=risk_analyzer, asset_extractor=asset_extractor)` che restituisce il `RiskAgentExecutor` configurato con il registry dei 6 `IntentHandler`.
- **Politica di eviction:** la cache conserva fino a **16** workspace attivi contemporaneamente (`max_entries=16`) con scadenza dopo **3600 secondi** (`ttl=3600`) di inattività.

### 2.3 Risoluzione e Sincronizzazione di `?workspace=<id>`

L'isolamento multi-workspace si basa sul query parameter URL `?workspace=<id>`:

1. Legge `raw_ws = st.query_params.get("workspace")`.
2. Valida e sanifica il valore tramite `sanitize_workspace_id(raw_ws if isinstance(raw_ws, str) else None)` (definita in [ui/helpers.py](../ui/helpers.py)): accetta esclusivamente stringhe di lunghezza compresa tra 3 e 64 caratteri contenenti `[A-Za-z0-9_-]`. Eventuali caratteri non validi vengono rimossi e, se il risultato non rispetta la lunghezza minima/massima, restituisce `None`.
3. Risolve `workspace_id`:
   ```python
   workspace_id: str = (
       valid_ws or st.session_state.get("workspace_id") or f"ws-{uuid.uuid4().hex[:8]}"
   )
   ```
4. Aggiorna `st.session_state.workspace_id = workspace_id` e, se `st.query_params.get("workspace") != workspace_id`, riscrive `st.query_params["workspace"] = workspace_id` affinché l'URL nel browser risulti sempre condivisibile e bookmarkabile.

### 2.4 Struttura su Disco del Workspace e Repository

Una volta determinato `workspace_id`, `app.py` risolve nuovamente `ws_paths` e ottiene i servizi tramite `get_workspace_services(chain_factory, workspace_id)`, quindi inizializza i due repository di persistenza:

- `repo = SessionRepository(filepath=ws_paths["session_file"])` → `./workspaces/<workspace_id>/session.json`
- `chat_repo = ChatRepository(chats_dir=ws_paths["chats_dir"])` → `./workspaces/<workspace_id>/chats/`

Ogni workspace dispone della seguente struttura isolata su disco (approfondita in [06_storage_and_workspaces.md](./06_storage_and_workspaces.md)):

```text
workspaces/
└── <workspace_id>/
    ├── session.json         # SessionStateData serializzato atomicamente
    ├── chats/               # File JSON per singola conversazione
    ├── system_documents/    # Documenti architetturali per estrazione asset
    ├── documents_rag/       # Documenti .txt/.md caricati dall'utente per il RAG
    └── chroma_db/           # Vector store ChromaDB persistente del workspace
```

### 2.5 Pulizia della Memoria UI (`st.session_state`) al Cambio Workspace

In Streamlit, la memoria temporanea `st.session_state` è legata alla **scheda del browser**, non al singolo workspace. Se nella stessa scheda passi da un workspace a un altro (cambiando `?workspace=...` nell'URL), i vecchi valori dei campi di testo, delle tendine e dei punteggi resterebbero altrimenti in memoria.

Per evitarlo, `app.py` confronta l'ultimo workspace caricato (`loaded_workspace_id`) con quello attuale (`workspace_id`). Se sono diversi (o alla prima apertura della pagina):

1. **Pulizia centralizzata via `reset_workspace_ui_state(st.session_state)`:** chiama `clear_report_widget_keys(st.session_state)` (dimenticando i punteggi `l_*` e `i_*`) e rimuove le chiavi UI attive del workspace (`"asset_extraction_mode_selector"`, `"chat_select_box"`, `"rename_chat_title_input"`, `"new_chat_name_input"`, `"manual_new_asset_input"`, `"manual_new_asset_desc"`, `"ollama_health"`, `"current_chat"`).
2. **Carica il nuovo workspace da disco:** legge `session.json` tramite `repo.load(config.DEFAULT_CONTEXT)` e lo salva in `st.session_state.state_data`.
3. **Aggiorna il riferimento della scheda:** imposta `loaded_workspace_id = workspace_id` (così ai refresh successivi sullo stesso workspace non ripete la pulizia); avendo rimosso `"current_chat"`, al passo successivo apre automaticamente la chat più recente del nuovo workspace.

### 2.6 Bootstrap Iniziale delle Chat e Sincronizzazione del Contesto Conversazionale

Dopo aver recuperato `state: SessionStateData = st.session_state.state_data`, `app.py` gestisce la lista delle conversazioni (`chats = chat_repo.list_chats()`):

- **Nessuna chat presente su disco (`if not chats:`):**
  - Se `state.chat_history` contiene già messaggi (es. migrazione da un `session.json` con cronologia preesistente), assegna `name = "Chat_Iniziale"` e salva la cronologia su file con `chat_repo.save_chat(name, state.chat_history)`.
  - Altrimenti crea una nuova chat vuota chiamando `name = chat_repo.create_chat("Chat_1")`.
  - Imposta `chats = [name]`.
- **Sincronizzazione della chat attiva (`if st.session_state.get("current_chat") not in chats:`):**
  - Verifica se era già attiva una chat precedente: `had_active_chat = st.session_state.get("current_chat") is not None`.
  - Seleziona la chat più recente: `st.session_state.current_chat = chats[0]`.
  - Carica i messaggi dal repository: `state.chat_history = chat_repo.load_chat(st.session_state.current_chat)`.
  - Se `had_active_chat` è `True` (ad esempio la chat attiva è stata appena eliminata e il sistema ripiega su `chats[0]`), chiama `refresh_conversational_context(state)` (riportando `bot_state` a `BotStateEnum.IDLE` e azzerando i campi transitori `pending_threat`, `pending_discussion_candidates`, `pending_discussion_input`, `active_threat_id`, `active_threat_backup`) e persiste lo stato con `repo.save(state)`.

### 2.7 Rendering della Sidebar e dei Tab Principali

Infine `app.py` renderizza l'intestazione e delega il rendering ai moduli di `ui/`:

1. `st.title("Risk Assessment Copilot")`
2. `sidebar.render_sidebar(state, repo, chat_repo, rag, extractor.document_store, chats, workspace_id)` (passando direttamente il `SystemDocumentStore` in conformità a `SystemDocumentStoreProtocol`)
3. Crea tre tab tramite `st.tabs(["Assistente Analisi (Chat)", "Report Minacce", "Asset Estratti"])`:
   - `t_chat`: `tab_chat.render_chat_tab(state, repo, chat_repo, executor)`
   - `t_report`: `tab_report.render_report_tab(state, repo, analyzer)`
   - `t_assets`: `tab_assets.render_assets_tab(state, repo, extractor)`

### Sequenza Completa di Bootstrap (`app.py`)

```mermaid
sequenceDiagram
    actor User as Analista
    participant App as "app.py"
    participant Helpers as "ui/helpers.py"
    participant Storage as "SessionRepository & ChatRepository"
    participant Core as "get_core_services / get_workspace_services"
    participant UI as "sidebar & tab_*"

    User->>App: Richiesta pagina (?workspace=...)
    App->>App: configure_logging() & st.set_page_config()
    App->>Core: chain_factory = get_core_services()
    App->>Helpers: sanitize_workspace_id(st.query_params.get("workspace"))
    App->>App: Risolvi workspace_id (URL -> session_state -> ws-<hex>)
    App->>Helpers: get_workspace_paths(workspace_id, WORKSPACES_DIR)
    App->>Core: get_workspace_services(chain_factory, workspace_id)
    Core-->>App: (rag, analyzer, extractor, executor)
    App->>Storage: Istanzia SessionRepository & ChatRepository

    alt Cambio o primo caricamento workspace
        App->>Helpers: reset_workspace_ui_state(st.session_state)
        App->>Storage: state_data = repo.load(config.DEFAULT_CONTEXT)
    end

    App->>Storage: chats = chat_repo.list_chats()
    alt Nessuna chat su disco
        App->>Storage: Crea "Chat_Iniziale" o "Chat_1"
    end
    alt current_chat non valida
        App->>Storage: Carica chat_repo.load_chat(chats[0])
        opt had_active_chat == True
            App->>Helpers: refresh_conversational_context(state)
            App->>Storage: repo.save(state)
        end
    end

    App->>UI: sidebar.render_sidebar(...)
    App->>UI: render_chat_tab / render_report_tab / render_assets_tab
```

---

## 3. Indice Navigabile della Documentazione

| # | Documento | Contenuto Principale | Moduli Coperti |
| :--- | :--- | :--- | :--- |
| **00** | **[00_overview.md](./00_overview.md)** *(questo file)* | Panoramica architetturale, mappa dipendenze e bootstrap | [app.py](../app.py) |
| **01** | **[01_config_models_prompts.md](./01_config_models_prompts.md)** | Configurazione tipizzata, modelli di dominio/LLM e sicurezza prompt | [config.py](../config.py), [.env.example](../.env.example), [models.py](../models.py), [prompt.py](../prompt.py) |
| **02** | **[02_llm_chains_and_risk_analyzer.md](./02_llm_chains_and_risk_analyzer.md)** | Factory LangChain, classificazione misure, calcolo L/I e Risk Factor | [core/llm_chains.py](../core/llm_chains.py), [core/risk_analyzer.py](../core/risk_analyzer.py), [llm_handler/formatting.py](../llm_handler/formatting.py) |
| **03** | **[03_rag_engine.md](./03_rag_engine.md)** | Indicizzazione incrementale su ChromaDB e retrieval filtrato per workspace | [core/rag_engine.py](../core/rag_engine.py) |
| **04** | **[04_asset_extraction.md](./04_asset_extraction.md)** | Pipeline dual-mode di estrazione asset (`contextual` vs `clustering`), deduplica e store documenti | [core/asset_extractor.py](../core/asset_extractor.py), `core/asset_extraction/*` |
| **05** | **[05_conversational_agent_and_handlers.md](./05_conversational_agent_and_handlers.md)** | Macchina a stati finiti (`BotStateEnum`), intent routing e i 6 handler conversazionali | [llm_handler/executor.py](../llm_handler/executor.py), `llm_handler/handlers/*` |
| **06** | **[06_storage_and_workspaces.md](./06_storage_and_workspaces.md)** | Scrittura atomica, path confinement, repository sessioni/chat e layout workspace | `storage/*` |
| **07** | **[07_ui_streamlit.md](./07_ui_streamlit.md)** | Viste Streamlit e utility *pure-Python* | `ui/*` |
| **08** | **[08_workflows_end_to_end.md](./08_workflows_end_to_end.md)** | Catalogo dei workflow operativi end-to-end (UI + Chat) con diagrammi di sequenza | Flussi trasversali |
| **09** | **[09_testing_and_ci.md](./09_testing_and_ci.md)** | Suite di test unitari senza Ollama live, coverage, linting e CI/CD GitHub Actions | `tests/*`, [pyproject.toml](../pyproject.toml), `.github/workflows/ci.yml` |
