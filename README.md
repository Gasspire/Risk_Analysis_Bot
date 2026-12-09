# Risk Assessment Copilot (Risk Analysis Bot)

**Risk Assessment Copilot** è una piattaforma modulare e *domain-agnostic* per l'analisi e la gestione del rischio cyber e fisico/operativo, sviluppata con **Streamlit**, **LangChain**, **Ollama** e **ChromaDB**.

Il sistema è allineato agli standard **ISO/IEC 27005** e **NIST SP 800-30** e supporta la valutazione dei rischi sulla riservatezza, integrità e resilienza dei dati secondo i principi **GDPR**. Combina un **motore RAG (Retrieval-Augmented Generation)** con un **agente conversazionale basato su macchina a stati finiti** per guidare gli analisti nella valutazione delle minacce, nella classificazione dei controlli e nella prioritizzazione del rischio.

---

## Caratteristiche Principali

- **Orchestrazione Conversazionale e Macchina a Stati (`llm_handler/`):**
  - `RiskAgentExecutor` ([`llm_handler/executor.py`](llm_handler/executor.py)) ispeziona lo stato della sessione (`SessionStateData` / `BotStateEnum`) per instradare direttamente i flussi multi-turno già attivi oppure classificare i messaggi in `IDLE` tramite *intent routing* (`rag_info`, `single_threat_analysis`, `batch_assessment`, `reevaluate_filtered`, `discuss_modify`, `asset_extract`, `unknown`).
  - Macchina a stati finiti a 5 stati (`IDLE`, `AWAITING_THREAT_DETAILS`, `AWAITING_THREAT_CONFIRMATION`, `AWAITING_THREAT_SELECTION`, `DISCUSSING_THREAT`), le cui transizioni multi-stato sono gestite dagli handler `single_threat.py` e `discuss.py`:
    - raccoglie proattivamente i parametri mancanti (`threat`, `affected_assets`, `security_measures`);
    - richiede **conferma esplicita prima di avviare la valutazione di una singola minaccia** (con riepilogo e possibilità di modifica o annullamento);
    - disambigua la selezione quando più minacce corrispondono a una richiesta di discussione e conserva uno snapshot (`active_threat_backup`) per il rollback in caso di annullamento.

- **Doppia Modalità di Estrazione Asset (`core/asset_extractor.py`):**
  - **Estrazione Contestuale LLM (`contextual` — Predefinita in UI, Consigliata, Multilingua):** suddivide i documenti architetturali in chunk (`2500`/`300`), estrae gli asset proteggibili e le relative descrizioni direttamente tramite LLM con retry per chunk e deduplicazione lessicale/semantica.
  - **Pipeline Ibrida NLP + Clustering Semantico (`clustering`):** estrazione linguistica tramite **spaCy** (`noun_chunks`, sostantivi, nomi propri, acronimi), vettorizzazione L2-normalizzata, **Spherical K-Means** con selezione adattiva di $K$ via **Silhouette Score**, filtro di coesione interna, fusione dei cluster affini, selezione via LLM e generazione delle descrizioni contestualizzate.

- **Metodologia di Risk Assessment (`core/risk_analyzer.py`):**
  - **Classificazione Controlli di Sicurezza:** suddivisione automatica delle misure fornite in **Preventive** (riducono la probabilità prima dell'evento) e **Mitigative** (riducono l'impatto o supportano rilevamento/risposta/ripristino), con filtro anti-allucinazione sui nomi delle misure.
  - **Calcolo Likelihood (1–5):** valutazione su frequenza storica, efficacia dei controlli preventivi e facilità di esecuzione.
  - **Calcolo Impact (1–5):** valutazione dello scenario peggiore (*worst-case*), impatto su sicurezza fisica/umana, continuità operativa, conformità/dati e controlli mitigativi.
  - **Risk Factor (1–25):** calcolo della matrice $P \times I$ con indicatore visivo (`Very low`, `Low`, `Medium`, `High`, `Very high`) e tracciamento esplicito dello stato di valutazione (`PENDING`, `EVALUATED`, `ERROR`) con rollback sicuro dei punteggi precedenti in caso di errore LLM.

- **Valutazione Multi-Run, Moda Conservativa e Parallelismo Opzionale:**
  - Supporto per esecuzioni multiple per minaccia (1–10 iterazioni) con salvataggio persistente in sessione.
  - Calcolo della **moda statistica conservativa** (in caso di parità prevale il punteggio più alto) e sintesi coerente delle motivazioni tramite LLM.
  - Esecuzione parallela opzionale configurabile tramite `LLM_PARALLEL_ENABLED` e `LLM_MAX_WORKERS` (disabilitata di default per istanze Ollama locali).

- **Motore RAG con ChromaDB (`core/rag_engine.py`):**
  - Vector store isolato per workspace (`./workspaces/<workspace_id>/chroma_db`) e alimentato dai documenti `.txt`/`.md` caricati dall'utente nella sidebar (salvati in `./workspaces/<workspace_id>/documents_rag`).
  - Indicizzazione incrementale idempotente basata su hash SHA-256 deterministici, pulizia dei chunk obsoleti su re-upload, filtraggio per soglia di rilevanza (`RAG_SCORE_THRESHOLD`) e citazione delle fonti (`[Source: ...]`).

- **Valutazioni Batch, Progress Bar ed Export Sicuri (CSV / JSON):**
  - Importazione validata di inventari minacce da file JSON (`[...]` o `{"threats": [...]}`) con isolamento degli errori per singolo record e riassegnazione di eventuali ID duplicati.
  - Esecuzione batch con **barra di avanzamento in tempo reale** (`st.progress`) e segnalazione puntuale di eventuali errori LLM su singole minacce.
  - **Export in JSON e CSV** (protetto da *CSV Formula Injection*) sia del Report Minacce (ordinato per `risk_factor` decrescente) sia dell'Inventario Asset Estratti.

- **Isolamento Multi-Workspace, Healthcheck Ollama e Persistenza Atomica (`storage/`):**
  - Ogni sessione browser riceve un workspace isolato sincronizzato via query parameter `?workspace=<id>` sotto `./workspaces/<workspace_id>/` (`session.json`, `chats/`, `system_documents/`, `documents_rag/`, `chroma_db/`).
  - Scrittura JSON atomica (`NamedTemporaryFile` + `os.fsync` + `os.replace`), lock re-entranti per percorso, *path confinement* e quarantena automatica dei file di sessione corrotti (`.corrupt`).
  - Indicatore di stato Ollama in sidebar, override manuale dei punteggi nel tab Report (*Human-in-the-Loop*) e gestione completa dei documenti caricati in `system_documents/`.

---

## Documentazione Tecnica (`docs/`)

La documentazione dettagliata di ogni modulo, funzione, schema e workflow è disponibile nella cartella [`docs/`](docs/00_overview.md):

| Documento | Contenuto |
| :--- | :--- |
| [docs/00_overview.md](docs/00_overview.md) | Panoramica architetturale, mappa delle dipendenze, bootstrap `app.py` e indice |
| [docs/01_config_models_prompts.md](docs/01_config_models_prompts.md) | Configurazione `.env`/`Settings`, modelli Pydantic (`models.py`) e prompt + difesa XML (`prompt.py`) |
| [docs/02_llm_chains_and_risk_analyzer.md](docs/02_llm_chains_and_risk_analyzer.md) | `LLMChainFactory`, `RiskAnalyzer` e indicatori di rischio (`formatting.py`) |
| [docs/03_rag_engine.md](docs/03_rag_engine.md) | `RAGEngine`, chunking SHA-256, isolamento per workspace e retrieval su ChromaDB |
| [docs/04_asset_extraction.md](docs/04_asset_extraction.md) | `AssetExtractor` e strategie `contextual` / `clustering`, deduplica e `SystemDocumentStore` |
| [docs/05_conversational_agent_and_handlers.md](docs/05_conversational_agent_and_handlers.md) | Macchina a stati `BotStateEnum`, `RiskAgentExecutor`, `common.py`, `schemas.py` e i 6 handler |
| [docs/06_storage_and_workspaces.md](docs/06_storage_and_workspaces.md) | Persistenza atomica, sicurezza I/O (`file_utils.py`), repository e layout workspace |
| [docs/07_ui_streamlit.md](docs/07_ui_streamlit.md) | Helper *pure-Python* (`ui/helpers.py`) e componenti UI Streamlit |
| [docs/08_workflows_end_to_end.md](docs/08_workflows_end_to_end.md) | Tutti i 9 workflow operativi end-to-end con diagrammi di sequenza |
| [docs/09_testing_and_ci.md](docs/09_testing_and_ci.md) | Strategia di test offline, mappa dei 12 moduli `pytest`, `pyproject.toml` e CI |

---

## Architettura del Progetto

```text
Risk_Analysis_Bot/
│
├── app.py                              # Entrypoint Streamlit, caching per workspace e orchestrazione viste
├── config.py                           # Configurazione tipizzata Pydantic Settings (.env) e logging
├── models.py                           # Modelli Pydantic v2, Enums di stato/intento/valutazione e schemi LLM
├── prompt.py                           # Template dei prompt, few-shot examples e sanificazione XML
├── .env.example                        # Template delle variabili d'ambiente configurabili
├── requirements.txt                    # Dipendenze Python di runtime
├── requirements-dev.txt                # Dipendenze di sviluppo, test e linting
├── pyproject.toml                      # Configurazione pytest, coverage e black
│
├── docs/                               # Documentazione tecnica dettagliata (00_overview .. 09_testing_and_ci)
│
├── ui/                                 # Interfaccia utente Streamlit modulare
│   ├── __init__.py                     # Esportazioni del package UI
│   ├── helpers.py                      # Helper pure-Python (zero Streamlit): validazione JSON, export CSV/JSON, healthcheck
│   ├── sidebar.py                      # Stato Ollama, workspace, sessioni chat e setup assessment
│   ├── tab_chat.py                     # Tab conversazionale con l'assistente
│   ├── tab_report.py                   # Tab report minacce, valutazione batch con progress bar, export e override
│   └── tab_assets.py                   # Tab inventario asset, selettore strategia (contextual/clustering) ed export
│
├── core/                               # Motore logico di AI, RAG, Asset Extraction e Risk Assessment
│   ├── asset_extractor.py              # Façade retrocompatibile per le strategie di estrazione asset
│   ├── asset_extraction/               # Package modulare di estrazione asset
│   │   ├── __init__.py                 # Dataclass SemanticCluster e AssetExtractionPipelineResult
│   │   ├── contextual_strategy.py      # Estrazione contestuale multilingua via LLM
│   │   ├── clustering_strategy.py      # Pipeline ibrida spaCy + Spherical K-Means + LLM
│   │   ├── deduplicator.py             # Deduplicazione lessicale e semantica degli asset
│   │   └── document_store.py           # Gestione sicura dei file in system_documents/
│   ├── llm_chains.py                   # Factory per la creazione delle catene LangChain strutturate
│   ├── rag_engine.py                   # Gestione ChromaDB, chunking SHA-256, embeddings e retrieval con soglia
│   └── risk_analyzer.py                # Calcolo del rischio, retry, iterazioni, moda conservativa e progress callback
│
├── llm_handler/                        # Orchestrazione del dialogo e gestione comandi
│   ├── executor.py                     # RiskAgentExecutor: routing stati/intenti, annullamento e chat history
│   ├── formatting.py                   # Formattazione indicatori visivi/testuali di rischio
│   └── handlers/                       # Handler modulari per ciascun intento conversazionale
│       ├── __init__.py                 # Re-export pubblico dei 6 handler
│       ├── asset_extract.py            # Handler estrazione asset via chat
│       ├── batch.py                    # Handler valutazione batch
│       ├── common.py                   # Utility condivise e invoke_structured_prompt con fallback JSON
│       ├── discuss.py                  # Handler discussione, disambiguazione e modifica minacce
│       ├── rag_info.py                 # Handler domande su documenti RAG
│       ├── reevaluate.py               # Handler rivalutazione mirata/filtrata
│       ├── schemas.py                  # Schemi Pydantic tolleranti per estrazione entità, filtri e modifica
│       └── single_threat.py            # Handler analisi singola minaccia con flusso di conferma
│
├── storage/                            # Persistenza atomica e sicurezza I/O
│   ├── file_utils.py                   # Scrittura atomica, lock per percorso, path confinement e sanitizzazione
│   ├── chat_repository.py              # Gestione salvataggio, rinomina e caricamento sessioni di chat
│   └── session_repository.py           # Serializzazione/deserializzazione sicura dello stato di sessione
│
├── tests/                              # Suite di test unitari pytest (12 moduli + conftest.py)
└── workspaces/                         # Workspace isolati per sessione (session.json, chats/, system_documents/, documents_rag/, chroma_db/)
```

---

## Prerequisiti

1. **Python 3.10+** (consigliato Python 3.10 o 3.11, come configurato in CI).
2. **Ollama**:
   - Assicurarsi che il server Ollama sia raggiungibile in locale (`http://localhost:11434`) o su un endpoint configurato in `.env`.
   - Scaricare i modelli necessari:
     ```bash
     ollama pull llama3.1
     ollama pull nomic-embed-text
     ```

---

## Installazione e Configurazione Locale

### 1. Posizionati nella cartella di progetto
```bash
cd Risk_Analysis_Bot
```

### 2. Crea e attiva un ambiente virtuale
- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```

### 3. Installa le dipendenze e il modello linguistico spaCy
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
*(Per sviluppo e test: `pip install -r requirements-dev.txt`.)*

### 4. Configura l'ambiente tramite `.env`
Copia `.env.example` in `.env` e personalizza i parametri secondo le tue esigenze:
```bash
cp .env.example .env
```

Principali variabili disponibili in `.env`:

| Variabile | Default | Descrizione |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Indirizzo del server Ollama (alias legacy: `BASE_URL`) |
| `OLLAMA_MODEL` | `llama3.1` | Modello LLM per analisi, estrazione asset e chat (alias legacy: `MODEL_NAME`) |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Modello di embedding per ChromaDB e deduplica/clustering (alias legacy: `OLLAMA_EMBEDDING_MODEL`) |
| `LLM_TEMPERATURE` | `0.1` | Temperatura di generazione (`0.0`–`2.0`, alias legacy: `TEMPERATURE`) |
| `LLM_NUM_CTX` | `8192` | Finestra di contesto LLM in token (min `2048`, alias legacy: `NUM_CTX`) |
| `LLM_REQUEST_TIMEOUT` | `120` | Timeout HTTP (secondi) per le chiamate LLM |
| `LLM_PARALLEL_ENABLED` | `false` | Abilita la valutazione parallela via thread (`true`/`false`) |
| `LLM_MAX_WORKERS` | `2` | Numero massimo di worker concorrenti (`1`–`16`) |
| `BASE_RAG_DIR` | `./base_rag_documents` | Directory base di fallback per `RAGEngine` standalone (alias legacy: `CORE_KB_DIR`; l'app Streamlit usa `workspaces/<id>/documents_rag`) |
| `ASSET_DOCS_DIR` | `./system_documents` | Directory di default dei documenti architetturali per `AssetExtractor` standalone |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Directory di default di persistenza ChromaDB per `RAGEngine` standalone |
| `SESSION_FILE` | `session_backup.json` | Nome file di fallback per `SessionRepository` standalone |
| `SESSIONS_DIR` | `./sessions` | Directory per modalità isolata `session_id` di `SessionRepository` |
| `WORKSPACES_DIR` | `./workspaces` | Directory unificata usata dall'app Streamlit per i workspace isolati |
| `CHATS_DIR` | `./chats` | Directory di default per `ChatRepository` standalone |
| `DEFAULT_CONTEXT` | `""` | Contesto organizzativo iniziale precompilato nelle nuove sessioni |
| `RAG_SCORE_THRESHOLD` | `0.35` | Soglia minima di rilevanza semantica (`0.0`–`1.0`) per i risultati RAG |
| `LOG_LEVEL` | `INFO` | Livello di logging applicativo (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |

---

## Avvio dell'Applicazione

Avvia l'applicazione Streamlit in locale utilizzando l'ambiente virtuale:
```bash
streamlit run app.py
```
*(Su Windows PowerShell senza attivare il virtualenv: `.\.venv\Scripts\streamlit.exe run app.py`.)*

L'interfaccia web si aprirà su `http://localhost:8501` e assegnerà automaticamente un parametro `?workspace=<id>` nell'URL per mantenere isolata e persistente la tua sessione anche dopo un refresh della pagina.

---

## Guida all'Utilizzo

### 1. Sidebar — Stato Sistema, Workspace e Configurazione
- **Stato Sistema (Ollama):** verifica la raggiungibilità del server Ollama e la presenza dei modelli richiesti, con pulsante **"Verifica Ollama"**.
- **Workspace / Sessione Isolata:** mostra il query parameter `?workspace=<id>` corrente per ritrovare la propria sessione o lavorare su più assessment separati.
- **Sessioni Chat:** crea, seleziona, rinomina o elimina singole conversazioni.
- **Contesto Generale & Regole di Valutazione:** inserisci il contesto organizzativo e le regole personalizzate per Likelihood e Impact (salvataggio atomico su disco).
- **Importa Minacce (JSON):** carica un file JSON di minacce con validazione per singolo record e segnalazione chiara di eventuali righe scartate.
- **Documenti RAG e Documenti di Sistema:** carica file `.txt` o `.md` per il contesto RAG del workspace oppure in `system_documents/` (con elenco dei file attivi ed eliminazione puntuale).
- **Numero Iterazioni per Minaccia:** imposta da 1 a 10 iterazioni per attivare la moda statistica conservativa e la sintesi motivazionale.

### 2. Assistente Analisi (Chat)
Puoi interagire con l'assistente per:
- **Analisi di una singola minaccia (con conferma esplicita):**
  > *"Analyze the threat: Ransomware attack on the core application servers with immutable offline backups and EDR."*
  Se mancano parametri obbligatori, l'agente li richiede (`AWAITING_THREAT_DETAILS`); prima di avviare la valutazione LLM presenta un riepilogo strutturato e attende conferma (`AWAITING_THREAT_CONFIRMATION`).
- **Estrazione Automatica degli Asset:**
  > *"Extract all protectable assets from the system documentation."*
- **Domande sui Documenti RAG caricati:**
  > *"What are the backup retention and recovery requirements documented in our policies?"*
- **Esecuzione Batch:**
  > *"Evaluate all loaded threats."*
- **Rivalutazione Mirata:**
  > *"Re-evaluate only threats with impact >= 4."*
- **Discussione e Modifica di una Minaccia Esistente:**
  > *"Let's discuss the threat 'Ransomware attack'. Set likelihood to 2 because hardware MFA is enforced."*

### 3. Report Minacce
- Avvia la valutazione massiva di tutte le minacce caricate monitorando l'avanzamento tramite **progress bar** in tempo reale.
- Consulta l'elenco ordinato per **Risk Factor** decrescente con misure preventive/mitigative separate, motivazioni analitiche e segnalazione di eventuali errori (`Errore di valutazione LLM`).
- **Export Report:** scarica l'intero report ordinato in formato **JSON** o **CSV**.
- **Override Manuale:** modifica puntualmente Likelihood e Impact e premi **"Salva e applica modifiche manuali"**.

### 4. Asset Estratti
- Scegli la strategia di estrazione desiderata:
  - **Estrazione Contestuale LLM (Consigliata - Multilingua)** *(preselezionata di default)*;
  - **Pipeline Ibrida NLP (spaCy + K-Means)**.
- Avvia l'estrazione dai documenti di sistema del workspace (o dal contesto generale come fallback); i nuovi asset vengono fusi automaticamente senza duplicati case-insensitive arricchendo eventuali descrizioni mancanti.
- **Export Inventario Asset:** scarica la lista completa degli asset censiti in **JSON** o **CSV**.
- Aggiungi manualmente nuovi asset, rimuovi singole voci o svuota l'intera lista.

---

## Formato File JSON Minacce

Il caricamento delle minacce accetta sia un array JSON `[...]` sia un oggetto `{"threats": [...]}` contenente i campi fondamentali `threat`, `affected_assets` e `security_measures`:

```json
{
  "threats": [
    {
      "id": "T-001",
      "threat": "Ransomware infection via phishing",
      "affected_assets": "Core Application Servers, Backup Storage, Staff Workstations",
      "security_measures": "Next-Gen Firewall, Daily Immutable Offline Backups, EDR Agent, MFA on VPN"
    },
    {
      "id": "T-002",
      "threat": "SQL Injection on public portal",
      "affected_assets": "Customer Portal Database, API Gateway",
      "security_measures": "WAF, Parameterized Queries, Input Validation"
    },
    {
      "id": "T-003",
      "threat": "HVAC failure and thermal overload",
      "affected_assets": "Primary Data Center Racks, On-Premise Storage Arrays",
      "security_measures": "Dual Redundant Cooling Units, Environmental Heat Sensors, Automatic Alerting"
    }
  ]
}
```

---

## Test e Qualità del Codice

Per verificare la suite di test e i controlli di qualità in locale (eseguire `pytest` **senza** passare `.` come argomento, così da rispettare `testpaths = ["tests"]` in `pyproject.toml`):

- **Linux / macOS:**
  ```bash
  pytest --cov --cov-fail-under=80
  black --check .
  ruff check --select F,E9 .
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\pytest.exe --cov --cov-fail-under=80
  .\.venv\Scripts\black.exe --check .
  .\.venv\Scripts\ruff.exe check --select F,E9 .
  ```

---

## Tecnologie Utilizzate

- **[Streamlit](https://streamlit.io/)**: Interfaccia utente web reattiva e modulare.
- **[LangChain](https://www.langchain.com/)**: Catene prompt/LLM e orchestrazione con output strutturato Pydantic.
- **[Ollama](https://ollama.com/)**: Runtime locale/privato per l'inferenza di modelli open weights a garanzia di privacy e controllo dei dati.
- **[ChromaDB](https://www.trychroma.com/)**: Vector store open-source per la memorizzazione e il recupero semantico dei documenti RAG.
- **[spaCy](https://spacy.io/)**: Libreria NLP per l'analisi morfosintattica, lemmatizzazione ed estrazione dei sintagmi nominali nella pipeline di clustering.
- **[scikit-learn](https://scikit-learn.org/) & [NumPy](https://numpy.org/)**: Normalizzazione L2, Spherical K-Means++, cosine similarity e Silhouette Score.
- **[Pydantic v2](https://docs.pydantic.dev/) & [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)**: Validazione rigorosa dei dati, degli schemi LLM e della configurazione `.env`.
- **[Tenacity](https://tenacity.readthedocs.io/)**: Retry automatici con backoff esponenziale sulle chiamate LLM transitorie.
