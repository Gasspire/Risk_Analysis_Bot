# Risk Assessment Copilot (Risk Analysis Bot)

**Risk Assessment Copilot** è una piattaforma interattiva per l'analisi e la gestione del rischio cyber e fisico, sviluppata con **Streamlit**, **LangChain**, **Ollama** e **ChromaDB**.

Il sistema è allineato con la metodologia dello standard internazionale **ISO/IEC 27005** e con i principi di sicurezza, integrità e resilienza previsti dal **GDPR**. Combina un **motore RAG (Retrieval-Augmented Generation)** con un **agente conversazionale a stati finiti** per guidare gli analisti di sicurezza nella valutazione oggettiva delle minacce, nella classificazione dei controlli e nella prioritizzazione del rischio.

---

## Scenario di Test e Validazione: Smart Hospital (ENISA)

Il sistema è stato testato su uno scenario ad alta criticità: la protezione delle infrastrutture sanitarie connesse, prendendo come riferimento lo studio ufficiale dell'Agenzia dell'Unione europea per la cybersecurity (ENISA):

> **ENISA Publication:** [Cyber Security and Resilience for Smart Hospitals](https://www.enisa.europa.eu/publications/cyber-security-and-resilience-for-smart-hospitals)

### Dati e Contesto di Test
- **Asset sanitari e IoT medicale (IoMT):** Dispositivi medici connessi (infusion pumps, monitor multiparametrici), server PACS/RIS, sistemi EHR/cartella clinica elettronica, sottostazioni di rete e sistemi BMS (*Building Management Systems*).
- **Vettori di minaccia analizzati:** Attacchi ransomware con blocco dei servizi di emergenza, compromissione dell'integrità dei dati diagnostici, accessi non autorizzati da remoto, interruzioni della continuità operativa e guasti fisici/ambientali.
- **Misure di sicurezza indicizzate:** Segmentazione di rete (VLAN sanitarie), sistemi EDR/MDR, backup immutabili offline, autenticazione a più fattori (MFA), protocolli di disaster recovery e ridondanza elettrica.

---

## Caratteristiche Principali

- **Assistente Conversazionale a Stati (Risk Agent Executor):**
  - Routing intelligente degli intenti tramite LLM (`rag_info`, `single_threat_analysis`, `batch_assessment`, `reevaluate_filtered`, `discuss_modify`, `asset_extract`).
  - Macchina a stati (`IDLE`, `AWAITING_THREAT_DETAILS`, `AWAITING_THREAT_CONFIRMATION`, `AWAITING_THREAT_SELECTION`, `DISCUSSING_THREAT`):
    - raccoglie proattivamente i dettagli mancanti (minaccia, asset, contromisure);
    - richiede **conferma esplicita prima di avviare la valutazione di una singola minaccia** (con riepilogo e possibilità di modificare o annullare);
    - disambigua la selezione quando più minacce corrispondono a una richiesta di discussione.
  - Possibilità di discutere, rifinire e calibrare le valutazioni direttamente via chat in linguaggio naturale.

- **Doppia Modalità di Estrazione Asset:**
  - **Estrazione Contestuale LLM (`contextual` — Predefinita in UI, Consigliata, Multilingua):** suddivide i documenti architetturali in chunk contestuali, estrae gli asset proteggibili e le relative descrizioni direttamente tramite LLM con deduplicazione semantica e lessicale, supportando documenti in italiano, inglese e multilingua.
  - **Pipeline Ibrida NLP + Clustering Semantico (`clustering`):** estrazione linguistica tramite **spaCy** (`noun_chunks`, sostantivi, nomi propri, acronimi), vettorizzazione normalizzata L2, **Spherical K-Means** dinamico con scelta adattiva di $K$ via **Silhouette Score**, filtro di coesione interna, fusione dei cluster affini e valutazione finale via LLM.

- **Metodologia di Risk Assessment Rigorosa:**
  - **Classificazione Controlli di Sicurezza:** Suddivisione automatica delle misure fornite in **Preventive** (riducono la probabilità prima dell'evento) e **Mitigative** (riducono l'impatto o agevolano la risposta/ripristino).
  - **Calcolo Likelihood (1 - 5):** Valutazione basata su frequenza storica, facilità di esecuzione e controlli preventivi.
  - **Calcolo Impact (1 - 5):** Valutazione dello scenario peggiore (*worst-case*), impatto sulla vita umana, continuità dei servizi essenziali, riservatezza dei dati e controlli mitigativi.
  - **Risk Factor (1 - 25):** Calcolo della matrice di rischio $P \times I$ con indicazione visiva del livello (Very Low, Low, Medium, High, Critical) e tracciamento esplicito dello stato di valutazione (`PENDING`, `EVALUATED`, `ERROR`).

- **Valutazione Multi-Run, Moda Conservativa e Parallelismo Opzionale:**
  - Supporto per esecuzioni multiple per minaccia (1–10 iterazioni) con salvataggio persistente del parametro.
  - Calcolo della **moda statistica conservativa** (in caso di parità prevale il punteggio di rischio più alto) e sintesi motivazionale coerente via LLM.
  - Esecuzione parallela opzionale configurabile tramite `LLM_PARALLEL_ENABLED` e `LLM_MAX_WORKERS` (disabilitata di default per istanze Ollama locali).

- **Motore RAG con ChromaDB:**
  - Caricamento automatico della documentazione da `./documents_rag` (con fallback automatico su `./knowledge_base`) e upload dinamico di file `.txt` / `.md` direttamente dall'interfaccia.
  - Indicizzazione incrementale con deduplicazione, filtraggio per soglia di rilevanza (`RAG_SCORE_THRESHOLD`) e ricerca semantica tramite `nomic-embed-text`.

- **Valutazioni Batch, Progress Bar ed Export Report (CSV / JSON):**
  - Importazione validata di inventari minacce da file JSON (array `[...]` o oggetto `{"threats": [...]}`) con isolamento degli errori per singolo record.
  - Esecuzione batch con **barra di avanzamento in tempo reale** (`st.progress`) e badge visivo `⚠️ Errore di valutazione LLM` in caso di fallimento su singole minacce.
  - **Export immediato in JSON e CSV** sia del Report Minacce (ordinato per `risk_factor` decrescente) sia dell'Inventario Asset Estratti.

- **Isolamento Sessioni Browser, Healthcheck Ollama e Persistenza Sicura:**
  - Ogni sessione browser riceve un workspace isolato sincronizzato via query parameter `?workspace=<id>` (con salvataggio atomico su disco in `./sessions/<workspace>/session.json` e `./chats/<workspace>/`).
  - Indicatore semaforico in sidebar (`🟢` / `🔴`) per verificare la raggiungibilità del server Ollama e la presenza dei modelli richiesti, con pulsante di controllo manuale.
  - Override manuale dei punteggi nel pannello Report (*Human-in-the-Loop*) e gestione completa dei documenti caricati in `system_documents/` (inclusa l'eliminazione di singoli file).

---

## Architettura del Progetto

```text
Risk_Analysis_Bot/
│
├── app.py                              # Entrypoint snello Streamlit (<100 righe), isolamento workspace e orchestrazione
├── config.py                           # Configurazione tipizzata Pydantic Settings (.env) e logging centralizzato
├── models.py                           # Modelli Pydantic v2, Enums di stato/intento/valutazione e schemi LLM
├── prompt.py                           # Template dei prompt di sistema, few-shot examples e schemi
├── .env.example                        # Template delle variabili d'ambiente configurabili
├── requirements.txt                    # Dipendenze Python del progetto
├── pyproject.toml                      # Configurazione pytest, coverage e black
│
├── ui/                                 # Interfaccia utente Streamlit modulare
│   ├── __init__.py                     # Esportazioni del package UI
│   ├── helpers.py                      # Helper puri Python (zero Streamlit): validazione JSON, export CSV/JSON, healthcheck
│   ├── sidebar.py                      # Stato Ollama, workspace, sessioni chat e setup assessment
│   ├── tab_chat.py                     # Tab conversazionale con l'assistente
│   ├── tab_report.py                   # Tab report minacce, valutazione batch con progress bar, export e override
│   └── tab_assets.py                   # Tab inventario asset, selettore strategia (contextual/clustering) ed export
│
├── core/                               # Motore logico di AI, RAG, Asset Extraction e Risk Assessment
│   ├── asset_extractor.py              # Façade retrocompatibile per le strategie di estrazione asset
│   ├── asset_extraction/               # Package modulare di estrazione asset
│   │   ├── contextual_strategy.py      # Estrazione contestuale multilingua via LLM
│   │   ├── clustering_strategy.py      # Pipeline ibrida spaCy + Spherical K-Means + LLM
│   │   ├── deduplicator.py             # Deduplicazione lessicale e semantica degli asset
│   │   └── document_store.py           # Gestione sicura dei file in system_documents/
│   ├── llm_chains.py                   # Factory per la creazione delle catene LangChain strutturate
│   ├── rag_engine.py                   # Gestione ChromaDB, chunking, embeddings e retrieval con soglia
│   └── risk_analyzer.py                # Calcolo del rischio, retry, iterazioni, moda conservativa e progress callback
│
├── llm_handler/                        # Orchestrazione del dialogo e gestione comandi
│   ├── executor.py                     # RiskAgentExecutor: routing degli intenti e macchina a stati
│   ├── formatting.py                   # Formattazione report testuali e indicatori visivi di rischio
│   └── handlers/                       # Handler modulari per ciascun intento conversazionale
│       ├── asset_extract.py            # Handler estrazione asset via chat
│       ├── batch.py                    # Handler valutazione batch
│       ├── common.py                   # Utilità condivise tra handler
│       ├── discuss.py                  # Handler discussione, disambiguazione e modifica minacce
│       ├── rag_info.py                 # Handler domande su Knowledge Base RAG
│       ├── reevaluate.py               # Handler rivalutazione mirata/filtrata
│       ├── schemas.py                  # Schemi Pydantic per estrazione entità e filtri
│       └── single_threat.py            # Handler analisi singola minaccia con flusso di conferma
│
├── storage/                            # Persistenza atomica e isolamento per workspace
│   ├── file_utils.py                   # Scrittura atomica, lock per percorso, path confinement e sanitizzazione
│   ├── chat_repository.py              # Gestione salvataggio, rinomina e caricamento sessioni di chat
│   └── session_repository.py           # Serializzazione/deserializzazione sicura dello stato di sessione
│
├── tests/                              # Suite di test unitari pytest (coverage > 80%)
├── sessions/                           # Stati di sessione isolati per workspace (generata a runtime)
├── chats/                              # Cronologie conversazionali salvate per workspace (.json)
├── system_documents/                   # Documenti di sistema e architettura per l'estrazione asset (.txt, .md)
├── documents_rag/                      # Knowledge Base: tassonomie NIST, scenari e policy Smart Hospital (.txt)
└── chroma_db/                          # Database vettoriale locale persistente generato da ChromaDB
```

---

## Prerequisiti

1. **Python 3.10+** (consigliato Python 3.10 o 3.11).
2. **Ollama**:
   - Assicurarsi che l'istanza di Ollama sia raggiungibile in locale (`http://localhost:11434`) o su un server remoto configurato in `.env`.
   - Scaricare i modelli necessari:
     ```bash
     ollama pull llama3.1
     ollama pull nomic-embed-text
     ```

---

## Installazione e Configurazione Locale

### 1. Clona il repository e posizionati nella cartella di progetto
```bash
cd Risk_Analysis_Bot
```

### 2. Crea ed attiva un ambiente virtuale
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

### 4. Configura l'ambiente tramite `.env`
Copia il file di esempio `.env.example` in `.env` e personalizza i parametri secondo le tue esigenze:
```bash
cp .env.example .env
```

Principali variabili disponibili in `.env`:

| Variabile | Default | Descrizione |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Indirizzo del server Ollama |
| `OLLAMA_MODEL` | `llama3.1` | Modello LLM per analisi, estrazione asset e chat |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Modello di embedding per ChromaDB e deduplicazione/clustering |
| `LLM_TEMPERATURE` | `0.1` | Temperatura di generazione (`0.0` – `2.0`) |
| `LLM_NUM_CTX` | `8192` | Finestra di contesto LLM in token |
| `LLM_REQUEST_TIMEOUT` | `120` | Timeout HTTP (secondi) per le chiamate LLM |
| `LLM_PARALLEL_ENABLED` | `false` | Abilita la valutazione parallela via thread (`true`/`false`) |
| `LLM_MAX_WORKERS` | `2` | Numero massimo di worker concorrenti quando il parallelismo è attivo |
| `CORE_KB_DIR` | `./documents_rag` | Directory Knowledge Base iniziale (fallback automatico su `./knowledge_base`) |
| `ASSET_DOCS_DIR` | `./system_documents` | Directory dei documenti architetturali di sistema |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Cartella di persistenza del vector store ChromaDB |
| `SESSIONS_DIR` | `./sessions` | Directory per il salvataggio delle sessioni isolate per workspace |
| `CHATS_DIR` | `./chats` | Directory per il salvataggio delle cronologie chat |
| `RAG_SCORE_THRESHOLD` | `0.35` | Soglia minima di rilevanza semantica per i risultati RAG |
| `ASSET_EXTRACTION_MODE` | `clustering` | Strategia backend di fallback (`contextual` o `clustering`); in UI è preselezionata `contextual` |
| `LOG_LEVEL` | `INFO` | Livello di logging applicativo (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Avvio dell'Applicazione

Avvia l'applicazione Streamlit in locale utilizzando l'ambiente virtuale:
```bash
.venv/bin/streamlit run app.py
```
*(In alternativa, se il virtualenv è già attivo: `streamlit run app.py`.)*

L'interfaccia web si aprirà nel browser all'indirizzo `http://localhost:8501` e assegnerà automaticamente un parametro `?workspace=<id>` nell'URL per mantenere isolata e persistente la tua sessione anche dopo un refresh della pagina.

---

## Guida all'Utilizzo

### 1. Sidebar — Stato Sistema, Workspace e Configurazione
- **Stato Sistema (Ollama):** verifica in tempo reale la raggiungibilità del server Ollama e la disponibilità dei modelli configurati (`🟢` / `🔴`), con pulsante **"🔄 Verifica Ollama"**.
- **Workspace / Sessione Isolata:** mostra il query parameter `?workspace=<id>` corrente per ritrovare la propria sessione o lavorare in parallelo su più assessment separati.
- **Sessioni Chat:** crea, seleziona, rinomina o elimina singole conversazioni.
- **Contesto Generale & Regole di Valutazione:** inserisci il contesto organizzativo e le regole personalizzate per Likelihood e Impact (salvataggio automatico su disco).
- **Importa Minacce (JSON):** carica un file JSON di minacce con validazione per singolo record e segnalazione chiara di eventuali righe scartate.
- **Documenti RAG e Documenti di Sistema:** carica file `.txt` o `.md` per la Knowledge Base RAG oppure in `system_documents/` (con elenco dei file attivi ed eliminazione puntuale).
- **Numero Iterazioni per Minaccia:** imposta da 1 a 10 iterazioni per attivare la moda statistica conservativa e la sintesi motivazionale (salvato automaticamente nella sessione).

### 2. Assistente Analisi (Chat)
Puoi interagire in linguaggio naturale con l'assistente per:
- **Analisi di una singola minaccia (con conferma esplicita):**
  > *"Analyze the threat: Ransomware attack on the electronic health record (EHR) server with daily offline backups and perimeter next-gen firewall."*
  Se mancano campi necessari, l'agente li richiede; prima di avviare la valutazione LLM presenta un riepilogo strutturato e chiede conferma esplicita all'analista.
- **Estrazione Automatica degli Asset:**
  > *"Extract all protectable assets from the system documentation."*
- **Domande sulla Knowledge Base (RAG):**
  > *"What are the internal recovery procedures and resilience requirements in case of a power blackout in the ICU?"*
- **Esecuzione Batch:**
  > *"Evaluate all uploaded threats."*
- **Rivalutazione Mirata:**
  > *"Re-evaluate only threats with an impact score greater than or equal to 4."*
- **Discussione e Modifica di una Minaccia Esistente:**
  > *"Let's discuss the threat 'Fire in server room'. I'd like to lower the likelihood to 1 because we installed certified optical-thermal smoke detectors."*

### 3. Report Minacce
- Avvia la valutazione massiva di tutte le minacce caricate monitorando l'avanzamento tramite **progress bar** in tempo reale.
- Consulta l'elenco ordinato per **Risk Factor** decrescente con misure preventive/mitigative separate, motivazioni analitiche e badge di errore (`⚠️ Errore di valutazione LLM`) in caso di problemi su singole voci.
- **Export Report:** scarica l'intero report ordinato in formato **JSON** o **CSV** con un click.
- **Override Manuale:** modifica puntualmente Likelihood e Impact e premi **"💾 Salva e applica modifiche manuali"**.

### 4. Asset Estratti
- Scegli la strategia di estrazione desiderata:
  - **Estrazione Contestuale LLM (Consigliata - Multilingua)** *(preselezionata di default)*;
  - **Pipeline Ibrida NLP (spaCy + K-Means)**.
- Avvia l'estrazione dai documenti di sistema e dal contesto generale; i nuovi asset vengono fusi automaticamente senza duplicati case-insensitive arricchendo eventuali descrizioni mancanti.
- **Export Inventario Asset:** scarica la lista completa degli asset censiti in **JSON** o **CSV**.
- Aggiungi manualmente nuovi asset, rimuovi singole voci o svuota l'intera lista.

---

## Formato File JSON Minacce

Il caricamento delle minacce accetta sia un array JSON `[...]` sia un oggetto `{"threats": [...]}` contenente i campi fondamentali `threat`, `affected_assets` e `security_measures`:

```json
[
  {
    "threat": "Ransomware infection via phishing",
    "affected_assets": "EHR Server, PACS Database, Medical Workstations",
    "security_measures": "Next-Gen Firewall, Daily Immutable Backups, EDR Agent, MFA on VPN"
  },
  {
    "threat": "Unauthorized physical access to server room",
    "affected_assets": "Core Switches, Telemetry Gateway, Patient Monitoring Unit",
    "security_measures": "Biometric Access Control, CCTV Monitoring, Intrusion Detection Alarm"
  },
  {
    "threat": "HVAC failure and thermal overload",
    "affected_assets": "Datacenter Racks, On-premise Storage Arrays",
    "security_measures": "Dual Redundant Cooling Units, Environmental Heat Sensors, Automatic Alerting"
  }
]
```

---

## Test e Qualità del Codice

Per verificare la suite di test e la copertura del codice in locale:
```bash
.venv/bin/pytest --cov --cov-fail-under=80
.venv/bin/black --check .
```

---

## Tecnologie Utilizzate

- **[Streamlit](https://streamlit.io/)**: Interfaccia utente web reattiva e modulare.
- **[LangChain](https://www.langchain.com/)**: Catene prompt/LLM e orchestrazione con output strutturato Pydantic.
- **[Ollama](https://ollama.com/)**: Runtime locale/privato per l'inferenza di modelli open weights (LLaMA 3.1) a garanzia di sovranità e privacy dei dati (GDPR-compliant).
- **[ChromaDB](https://www.trychroma.com/)**: Vector store open-source per la memorizzazione e il recupero semantico della Knowledge Base.
- **[spaCy](https://spacy.io/)**: Libreria NLP per l'analisi morfosintattica, lemmatizzazione ed estrazione dei sintagmi nominali nella pipeline di clustering.
- **[scikit-learn](https://scikit-learn.org/) & [NumPy](https://numpy.org/)**: Normalizzazione L2, Spherical K-Means++, cosine similarity e Silhouette Score.
- **[Pydantic v2](https://docs.pydantic.dev/) & [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)**: Validazione rigorosa dei dati, degli schemi LLM e della configurazione `.env`.
