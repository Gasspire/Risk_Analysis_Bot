# Workflow End-to-End (`08_workflows_end_to_end.md`)

Questo documento descrive in modo completo e **domain-agnostic** i **9 workflow end-to-end** supportati da **Risk Assessment Copilot**. Ogni flusso integra interfaccia Streamlit ([`ui/`](./07_ui_streamlit.md)), agente conversazionale ([`llm_handler/`](./05_conversational_agent_and_handlers.md)), motori core ([`core/`](./02_llm_chains_and_risk_analyzer.md)) e persistenza atomica isolata per workspace ([`storage/`](./06_storage_and_workspaces.md)).

---

## Mappa Riepilogativa dei 9 Workflow

| # | Workflow | Entrypoint Principale | Stati `BotStateEnum` Coinvolti |
| :--- | :--- | :--- | :--- |
| 1 | Bootstrap & Isolamento Multi-Workspace | `app.py`, `ui/sidebar.py` | `IDLE` (o ripristino stato salvato) |
| 2 | Setup dell'Assessment | `ui/sidebar.py` | `IDLE` (reset a `IDLE` su import JSON) |
| 3 | Analisi Singola Minaccia via Chat | `ui/tab_chat.py` → `RiskAgentExecutor` | `IDLE` ↔ `AWAITING_THREAT_DETAILS` → `AWAITING_THREAT_CONFIRMATION` → `IDLE` |
| 4 | Valutazione Batch (UI vs Chat) | `ui/tab_report.py` / `handle_batch_assessment` | Invariato (`IDLE`) |
| 5 | Rivalutazione Mirata/Filtrata via Chat | `ui/tab_chat.py` → `handle_reevaluate_filtered` | Invariato (`IDLE`) |
| 6 | Discussione, Disambiguazione e Modifica Interattiva | `ui/tab_chat.py` → `handle_discuss_modify` | `IDLE` → (`AWAITING_THREAT_SELECTION`) → `DISCUSSING_THREAT` → `IDLE` |
| 7 | Consultazione Documenti via RAG (RAG Q&A) | `ui/tab_chat.py` → `handle_rag_info` | Invariato (`IDLE`) |
| 8 | Estrazione Asset (`contextual` vs `clustering`) | `ui/tab_assets.py` / `handle_asset_extract` | Invariato (`IDLE`) |
| 9 | Human-in-the-Loop Override ed Export JSON/CSV | `ui/tab_report.py`, `ui/tab_assets.py` | Invariato |

---

## Workflow 1 — Bootstrap & Isolamento Multi-Workspace

Garantisce che ogni utente o progetto operi in una sandbox completamente isolata su disco e in memoria (`session.json`, `chats/`, `system_documents/`, `documents_rag/`, `chroma_db/`), risolvendo l'identificativo tramite URL query parameter `?workspace=<id>`.

### Prerequisiti
- Server Ollama avviato e raggiungibile su `BASE_URL` (default `http://localhost:11434`) con i modelli configurati (`MODEL_NAME`, `EMBEDDING_MODEL`).
- Directory radice `WORKSPACES_DIR` scrivibile (default `./workspaces`).

### Moduli e Funzioni Coinvolte
- [`app.py`](../app.py): `config.configure_logging()`, `get_core_services()`, `get_workspace_services(_chain_factory, ws_id)`.
- [`ui/helpers.py`](../ui/helpers.py): `sanitize_workspace_id`, `get_workspace_paths`, `clear_report_widget_keys`, `refresh_conversational_context`, `check_ollama_health`.
- [`storage/session_repository.py`](../storage/session_repository.py) & [`storage/chat_repository.py`](../storage/chat_repository.py): `SessionRepository.load`, `ChatRepository.list_chats`, `ChatRepository.create_chat`, `ChatRepository.load_chat`.
- [`ui/sidebar.py`](../ui/sidebar.py): `_render_ollama_status`, `_render_workspace_info`.

### Passaggi Passo-Passo
1. **Inizializzazione logging e servizio LLM condiviso:** `app.py` configura il logging e ottiene una singola istanza globale di `LLMChainFactory` tramite `@st.cache_resource` (`get_core_services()`).
2. **Risoluzione del `workspace_id`:** legge `st.query_params.get("workspace")` e lo valida con `sanitize_workspace_id` (`[A-Za-z0-9_-]`, lunghezza `3..64`). Se assente o non valido, riutilizza `st.session_state.get("workspace_id")` oppure genera un nuovo ID `ws-<8_hex_chars>` tramite `uuid.uuid4().hex[:8]`, sincronizzando infine `st.query_params["workspace"]`.
3. **Istanziazione dei servizi isolati:** `get_workspace_services(chain_factory, workspace_id)` (cached per `ws_id` con `max_entries=16, ttl=3600`) calcola i path confinati tramite `get_workspace_paths` e istanzia `RAGEngine(persist_dir=ws_paths["chroma_dir"], core_kb_dir=ws_paths["rag_documents_dir"])`, `RiskAnalyzer`, `AssetExtractor(docs_dir=ws_paths["system_documents_dir"])` e `RiskAgentExecutor`.
4. **Reset controllato al cambio workspace:** se `st.session_state.get("loaded_workspace_id") != workspace_id`, `app.py` esegue `reset_workspace_ui_state(st.session_state)` (che pulisce `l_*`/`i_*` e le chiavi UI attive `asset_extraction_mode_selector`, `chat_select_box`, `ollama_health`, `current_chat`, ecc.) e carica `SessionStateData` da `SessionRepository(ws_paths["session_file"]).load(config.DEFAULT_CONTEXT)`.
5. **Bootstrap della chat attiva:** `chat_repo.list_chats()` elenca le conversazioni ordinate per `mtime` decrescente. Se non esistono chat, crea `"Chat_Iniziale"` (se `state.chat_history` non è vuota) oppure `"Chat_1"`. Al cambio di chat attiva in questa fase, chiama `refresh_conversational_context(state)` e salva.
6. **Healthcheck Ollama:** nella sidebar, `_render_ollama_status()` verifica `GET <BASE_URL>/api/tags` con `check_ollama_health` controllando la presenza di `MODEL_NAME` e `EMBEDDING_MODEL`.

### Stati `BotStateEnum` Attraversati
- Nuova sessione: inizializzato a `BotStateEnum.IDLE`.
- Ripristino di una sessione esistente: mantiene il `bot_state` salvato in `session.json`, a meno che `current_chat` non cambi (in tal caso `refresh_conversational_context` riporta a `BotStateEnum.IDLE`).

### Esempio Generico
- Apertura di una nuova sessione: `http://localhost:8501` → reindirizzamento automatico a `http://localhost:8501/?workspace=ws-a1b2c3d4`.
- Condivisione o riapertura di un workspace specifico: `http://localhost:8501/?workspace=audit-q1` → ripristina interamente minacce, asset, regole, documenti e chat di `workspaces/audit-q1/`.

```mermaid
sequenceDiagram
    participant Browser as Browser Utente
    participant App as app.py
    participant Helpers as ui/helpers.py
    participant Services as get_workspace_services
    participant Storage as SessionRepository / ChatRepository
    participant Sidebar as ui/sidebar.py

    Browser->>App: GET /?workspace=audit-q1
    App->>Helpers: sanitize_workspace_id("audit-q1")
    Helpers-->>App: "audit-q1"
    App->>Helpers: get_workspace_paths("audit-q1")
    Helpers-->>App: ws_paths (session_file, chats_dir, chroma_dir, ...)
    App->>Services: get_workspace_services(chain_factory, "audit-q1")
    Services-->>App: rag, analyzer, extractor, executor
    App->>Storage: repo.load(DEFAULT_CONTEXT) e chat_repo.list_chats()
    Storage-->>App: SessionStateData e elenco chat
    App->>Sidebar: render_sidebar(...)
    Sidebar->>Helpers: check_ollama_health(BASE_URL, [MODEL, EMBEDDING])
    Helpers-->>Sidebar: (True, "Ollama Online (...)")
    Sidebar-->>Browser: Sidebar + Tabs pronti
```

---

## Workflow 2 — Setup dell'Assessment

Consente all'analista di configurare il contesto organizzativo, le regole custom di valutazione, i documenti RAG del workspace, i documenti architetturali di sistema e l'elenco iniziale delle minacce da un file JSON.

### Prerequisiti
- Workspace attivo inizializzato (Workflow 1).

### Moduli e Funzioni Coinvolte
- [`ui/sidebar.py`](../ui/sidebar.py): `render_sidebar`, `_render_threats_importer`, `_render_system_documents_manager`.
- [`ui/helpers.py`](../ui/helpers.py): `decode_uploaded_text`, `parse_and_validate_threats_json`, `refresh_conversational_context`, `clear_report_widget_keys`.
- [`core/rag_engine.py`](../core/rag_engine.py): `RAGEngine.add_and_persist_documents`, `RAGEngine.save_source_documents`, `RAGEngine.list_sources`.
- [`core/asset_extractor.py`](../core/asset_extractor.py): `AssetExtractor.save_uploaded_documents`, `AssetExtractor.list_documents`.
- [`storage/session_repository.py`](../storage/session_repository.py): `SessionRepository.save`.

### Passaggi Passo-Passo
1. **Contesto Generale e Regole Custom:** l'analista compila nella sidebar `Contesto Generale:`, `Regole Likelihood:` e `Regole Impact:`, oltre al `Numero Iterazioni per Minaccia` (`1..10`). Ogni modifica aggiorna `SessionStateData` e invoca `repository.save(state)`.
2. **Importazione JSON Minacce:** l'analista carica un file `.json` (array `[...]` oppure oggetto `{"threats": [...]}`) e preme `"Importa Minacce"`. `parse_and_validate_threats_json` valida ogni singolo elemento isolando eventuali record invalidi e riassegnando ID duplicati tramite UUID. In caso di successo sostituisce `state.assessment_results`, chiama `refresh_conversational_context(state)` e `clear_report_widget_keys(st.session_state)`, salva e riesegue `st.rerun()`.
3. **Caricamento Documenti RAG (`.txt`, `.md`):** l'analista seleziona uno o più file di policy/standard/procedure e preme `"Aggiorna Contesto RAG"`. I byte vengono decodificati con `decode_uploaded_text` e passati a `rag_engine.add_and_persist_documents(text_sources)`, che indicizza i chunk nel vector store ChromaDB del workspace (rimuovendo prima eventuali chunk obsoleti della stessa sorgente) e salva i file sorgente su disco in `ws_paths["rag_documents_dir"]` tramite `RAGEngine.save_source_documents`.
4. **Caricamento Documenti di Sistema (`.txt`, `.md`):** tramite `_render_system_documents_manager`, i file vengono salvati atomicamente in `ws_paths["system_documents_dir"]` con `asset_extractor.save_uploaded_documents(sys_sources)`.

### Stati `BotStateEnum` Attraversati
- Configurazione testo, regole, RAG e documenti di sistema: `BotStateEnum` resta invariato.
- Importazione minacce JSON: `refresh_conversational_context(state)` forza il ritorno a `BotStateEnum.IDLE`.

### Esempio Generico di Payload JSON Minacce
```json
{
  "threats": [
    {
      "id": "T-001",
      "threat": "Ransomware attack",
      "affected_assets": "Core Application Servers, Backup Storage",
      "security_measures": "EDR, Immutable Offline Backups, Network Segmentation"
    },
    {
      "threat": "SQL Injection",
      "affected_assets": "Customer Portal Database",
      "security_measures": "WAF, Parameterized Queries"
    }
  ]
}
```

```mermaid
sequenceDiagram
    participant Analyst as Analista (Sidebar UI)
    participant Helpers as ui/helpers.py
    participant RAG as RAGEngine
    participant Extractor as AssetExtractor
    participant Repo as SessionRepository

    Analyst->>Helpers: Upload JSON minacce + click "Importa Minacce"
    Helpers->>Helpers: parse_and_validate_threats_json(raw_bytes)
    Helpers-->>Analyst: (valid_records, errors)
    Analyst->>Repo: refresh_conversational_context + save(state)

    Analyst->>Helpers: Upload .txt/.md RAG + click "Aggiorna Contesto RAG"
    Helpers->>Helpers: decode_uploaded_text(bytes)
    Analyst->>RAG: add_and_persist_documents(text_sources)
    RAG-->>Analyst: numero chunk indicizzati + file salvati in documents_rag

    Analyst->>Extractor: Upload .txt/.md + save_uploaded_documents(sys_sources)
    Extractor-->>Analyst: numero file salvati in system_documents/
```

---

## Workflow 3 — Analisi Singola Minaccia via Chat

Permette di valutare una nuova minaccia da zero in modo guidato tramite conversazione multi-turno, raccogliendo i 3 parametri obbligatori (`threat`, `affected_assets`, `security_measures`), chiedendo conferma esplicita all'utente, eseguendo classificazione e valutazione L/I e aggiungendo il risultato a `state.assessment_results`.

### Prerequisiti
- Server Ollama online con `MODEL_NAME` ed `EMBEDDING_MODEL` disponibili.

### Moduli e Funzioni Coinvolte
- [`ui/tab_chat.py`](../ui/tab_chat.py): `render_chat_tab`.
- [`llm_handler/executor.py`](../llm_handler/executor.py): `RiskAgentExecutor.process_message`, `is_cancel_command`, `cancel_active_flow`.
- [`llm_handler/handlers/single_threat.py`](../llm_handler/handlers/single_threat.py): `handle_single_threat_analysis`, `_extract_parameters`, `_is_explicit_no_measures`, `_is_confirm_command`, `_format_missing_parameters_message`, `_format_confirmation_recap`, `_execute_single_threat_analysis`.
- [`core/risk_analyzer.py`](../core/risk_analyzer.py): `RiskAnalyzer.evaluate_single_threat`.

### Passaggi Passo-Passo
1. **Avvio dal stato `IDLE`:** l'analista invia un messaggio (es. `"Could we analyze Disclosure of Information?"`). `intent_chain` classifica l'intento come `IntentType.SINGLE_THREAT_ANALYSIS` ed estrae eventuali entità iniziali (`threat_name`, `affected_assets`, `security_measures`).
2. **Raccolta parametri mancanti (`AWAITING_THREAT_DETAILS`):** se uno o più dei 3 campi mancano, `handle_single_threat_analysis` invoca `STATE_EXTRACTOR_PROMPT` (`StateExtractionSchema`) e salva i valori parziali in `state.pending_threat`. Imposta `state.bot_state = BotStateEnum.AWAITING_THREAT_DETAILS` e restituisce l'elenco dei parametri mancanti. Nei turni successivi `RiskAgentExecutor` rileva `state.active_intent() == IntentType.SINGLE_THREAT_ANALYSIS` e instrada direttamente a `SingleThreatHandler` senza chiamare `intent_chain`.
   - Se l'utente dichiara l'assenza di misure (es. `"None"`, `"no security measures"`), `_is_explicit_no_measures` valorizza `security_measures = "None"`.
   - Se l'utente invia un comando di annullamento (`CANCEL_PHRASES`), `cancel_active_flow(state)` scarta `pending_threat` e torna a `IDLE`.
3. **Riepilogo e conferma (`AWAITING_THREAT_CONFIRMATION`):** appena tutti e 3 i parametri sono presenti, lo stato passa ad `AWAITING_THREAT_CONFIRMATION` e mostra `_format_confirmation_recap`.
   - Se l'utente modifica un parametro (es. cambiando le misure), `_extract_parameters` aggiorna `state.pending_threat` e mostra un recap aggiornato rimanendo in `AWAITING_THREAT_CONFIRMATION`.
   - Se l'utente conferma (`_is_confirm_command`, es. `"confirm"`, `"yes"`, `"ok"`), viene chiamato `_execute_single_threat_analysis`.
4. **Valutazione e persistenza:** `_execute_single_threat_analysis` azzera `pending_threat`, riporta `bot_state` a `IDLE`, crea un nuovo `ThreatRecord` con UUID e chiama `risk_analyzer.evaluate_single_threat(...)`. Il record valutato viene accodato a `state.assessment_results`. `tab_chat.py` pulisce `l_*`/`i_*`, salva chat e sessione.

### Stati `BotStateEnum` Attraversati
`IDLE` → `AWAITING_THREAT_DETAILS` (finché i parametri sono incompleti) → `AWAITING_THREAT_CONFIRMATION` (recap ed eventuali modifiche) → `IDLE` (dopo esecuzione o `cancel_active_flow`).

### Esempio Generico di Dialogo
- Turno 1: `"Analyze the threat 'SQL Injection' on the customer database protected by WAF"` → `AWAITING_THREAT_CONFIRMATION` (tutti e 3 i campi estratti al primo colpo).
- Oppure multi-turno:
  - Turno 1: `"Could we analyze Disclosure of Information?"` → `AWAITING_THREAT_DETAILS`
  - Turno 2: `"Customer portal database and API gateway"` → `AWAITING_THREAT_DETAILS`
  - Turno 3: `"TLS 1.3 and RBAC"` → `AWAITING_THREAT_CONFIRMATION`
  - Turno 4: `"confirm"` → esecuzione analisi → `IDLE`

```mermaid
sequenceDiagram
    participant User as Analista
    participant Exec as RiskAgentExecutor
    participant Handler as single_threat.py
    participant Analyzer as RiskAnalyzer

    User->>Exec: "Could we analyze Disclosure of Information?"
    Exec->>Exec: intent_chain -> single_threat_analysis
    Exec->>Handler: handle_single_threat_analysis(entities)
    Handler-->>User: Richiesta campi mancanti (bot_state = AWAITING_THREAT_DETAILS)

    User->>Exec: "Customer database, protected by TLS and RBAC"
    Exec->>Exec: active_intent=SINGLE_THREAT_ANALYSIS (bypassa intent_chain)
    Exec->>Handler: _extract_parameters(STATE_EXTRACTOR_PROMPT)
    Handler-->>User: Recap parametri e richiesta conferma (bot_state = AWAITING_THREAT_CONFIRMATION)

    User->>Exec: "confirm"
    Exec->>Handler: _is_confirm_command -> _execute_single_threat_analysis
    Handler->>Analyzer: evaluate_single_threat(record, context, rules, num_iterations)
    Analyzer-->>Handler: ThreatRecord valutato (EVALUATED o ERROR)
    Handler-->>User: Report finale e ritorno a bot_state = IDLE
```

---

## Workflow 4 — Valutazione Batch (UI Progress Bar vs Chat)

Esegue la valutazione automatica su tutte le minacce presenti in `state.assessment_results`, supportando sia la modalità interattiva con barra di avanzamento live nella UI sia il comando conversazionale in chat, includendo l'esecuzione multi-run (`num_iterations`) con moda conservativa, sintesi LLM ed isolamento degli errori.

### Prerequisiti
- `state.assessment_results` non vuoto (importato da JSON nel Workflow 2 o popolato da analisi precedenti).
- Server Ollama disponibile.

### Moduli e Funzioni Coinvolte
- **Via UI:** [`ui/tab_report.py`](../ui/tab_report.py) (`render_report_tab`, `_run_batch_evaluation`), [`ui/helpers.py`](../ui/helpers.py) (`clear_report_widget_keys`).
- **Via Chat:** [`llm_handler/executor.py`](../llm_handler/executor.py) (`IntentType.BATCH_ASSESSMENT`), [`llm_handler/handlers/batch.py`](../llm_handler/handlers/batch.py) (`handle_batch_assessment`).
- **Core:** [`core/risk_analyzer.py`](../core/risk_analyzer.py) (`evaluate_list_of_threats`, `evaluate_single_threat`, `classify_security_measures`, `evaluate_likelihood`, `evaluate_impact`, `_consolidate_dimension`, `_select_conservative_mode`, `synthesize_reasoning`).

### Passaggi Passo-Passo
1. **Trigger del Batch:**
   - *Via UI (`ui/tab_report.py`):* l'analista preme `"Esegui Valutazione Automatica (LLM) su tutte le minacce"`. `_run_batch_evaluation` crea `st.progress(0.0)` e `status_text` e invoca `risk_analyzer.evaluate_list_of_threats(..., progress_callback=_on_progress)` (garantito da `RiskAnalyzerProtocol`).
   - *Via Chat (`llm_handler/handlers/batch.py`):* `intent_chain` riconosce `BATCH_ASSESSMENT` e `handle_batch_assessment` invoca `evaluate_list_of_threats(...)` senza callback UI.
2. **Pipeline per ogni `ThreatRecord` in `evaluate_single_threat`:**
   - **Classificazione misure:** `classify_security_measures` interroga il RAG (`retrieve_context`) e invoca `classification_chain`, validando contro allucinazioni tramite `_measure_matches` (substring, acronimo o >=60% token match). In assenza di misure restituisce `("None", "None")`; su errore usa fallback conservativo `(measures, measures)`.
   - **Retrieval RAG separato:** esegue `retrieve_context(..., k=6)` separatamente per Likelihood (usando `preventive_measures`) e per Impact (usando `mitigative_measures`).
   - **Multi-run (`num_iterations` 1–10):** se `parallel_enabled` e `max_workers > 1` ed entrambe le dimensioni sono attive, usa `ThreadPoolExecutor`; altrimenti esegue sequenzialmente `num_iterations` chiamate a `evaluate_likelihood` e `evaluate_impact` (protette da retry `tenacity` via `_invoke_with_retry`).
   - **Moda conservativa e sintesi:** se `num_iterations > 1`, `_consolidate_dimension` calcola `_select_conservative_mode(scores)` (`max(statistics.multimode(scores))`) e, se più run hanno prodotto quel punteggio, chiama `synthesize_reasoning` (`SYNTHESIS_SYSTEM_PROMPT`).
   - **Aggiornamento record o gestione `ERROR`:** in caso di successo imposta `risk_factor = likelihood * impact`, `status = EvaluationStatus.EVALUATED` e `error_message = None`. Se `RiskEvaluationError` si verifica dopo i retry, preserva i punteggi precedenti (`orig_l`, `orig_i`, `orig_rf`), imposta `status = EvaluationStatus.ERROR`, valorizza `error_message` e non interrompe le minacce successive.
3. **Finalizzazione:**
   - *UI:* salva `state`, chiama `clear_report_widget_keys`, porta la progress bar a `1.0`, imposta `report_flash_success` ed esegue `st.rerun()`.
   - *Chat:* ordina i record per `risk_factor` decrescente e formatta il riepilogo Markdown segnalando eventuali record in stato `ERROR`.

### Stati `BotStateEnum` Attraversati
- Invariato (`IDLE`).

### Esempio Generico di Comando Chat
- `"Run the risk assessment on all loaded threats from the file."`
- `"Re-evaluate all threats with the updated rules."`

```mermaid
sequenceDiagram
    participant User as Analista
    participant UI_or_Chat as tab_report.py / batch.py
    participant Analyzer as RiskAnalyzer
    participant RAG as RAGEngine
    participant Chains as LLM Chains (Ollama)

    User->>UI_or_Chat: Avvia Batch Assessment
    UI_or_Chat->>Analyzer: evaluate_list_of_threats(threat_list, num_iterations, progress_callback)
    loop Per ogni ThreatRecord
        Analyzer->>RAG: retrieve_context (classificazione)
        Analyzer->>Chains: classification_chain -> Preventive / Mitigative
        Analyzer->>RAG: retrieve_context(k=6) per Likelihood e Impact
        loop num_iterations volte (sequenziale o ThreadPoolExecutor)
            Analyzer->>Chains: evaluate_likelihood & evaluate_impact (con retry)
        end
        alt num_iterations > 1
            Analyzer->>Analyzer: _select_conservative_mode (max multimode)
            Analyzer->>Chains: synthesis_chain -> synthesized_reasoning
        end
        alt Errore dopo retry
            Analyzer->>Analyzer: Preserva punteggi originali, status = ERROR
        else Successo
            Analyzer->>Analyzer: Calcola risk_factor = L * I, status = EVALUATED
        end
        Analyzer-->>UI_or_Chat: progress_callback(done, total, record)
    end
    UI_or_Chat-->>User: Report aggiornato e salvato
```

---

## Workflow 5 — Rivalutazione Mirata/Filtrata via Chat

Consente di rieseguire la valutazione LLM solo su un sottoinsieme di `state.assessment_results` filtrato per parole chiave (su asset, minaccia o misure) e/o per condizioni numeriche (`impact`, `likelihood`, `risk_factor`), applicando eventualmente regole o osservazioni **temporanee** senza alterare la configurazione globale della sessione.

### Prerequisiti
- `state.assessment_results` non vuoto.

### Moduli e Funzioni Coinvolte
- [`llm_handler/executor.py`](../llm_handler/executor.py): `RiskAgentExecutor.process_message` (`IntentType.REEVALUATE_FILTERED`).
- [`llm_handler/handlers/reevaluate.py`](../llm_handler/handlers/reevaluate.py) & [`llm_handler/handlers/threat_filter.py`](../llm_handler/handlers/threat_filter.py): `handle_reevaluate_filtered`, `resolve_filter_keyword`, `filter_threats_by_condition`, `match_threats_for_reevaluation`, `_NUMERIC_FILTER_PATTERN`.
- [`core/schemas.py`](../core/schemas.py): `ReevaluateExtractionSchema` (re-esportato anche in `llm_handler/handlers/schemas.py`).
- [`core/risk_analyzer.py`](../core/risk_analyzer.py): `RiskAnalyzer.evaluate_list_of_threats`.

### Passaggi Passo-Passo
1. **Routing ed estrazione regole temporanee:** `intent_chain` classifica la richiesta come `REEVALUATE_FILTERED` estraendo eventuali `filter_target`, `filter_value`, `filter_condition` o `affected_assets`. Successivamente `handle_reevaluate_filtered` invoca `REEVALUATE_EXTRACTOR_PROMPT` (`ReevaluateExtractionSchema`) per estrarre `filter_keyword`, `additional_rule_l`, `additional_rule_i` e `general_observation`.
2. **Costruzione ed esecuzione dei filtri:**
   - **Filtro testuale:** `resolve_filter_keyword` (`threat_filter.py`) ricava le keyword, scartando stopword (`_FILTER_STOPWORDS`) e termini metrici di disturbo (`_METRIC_NOISE_WORDS`) se presente anche un filtro numerico. Ogni keyword viene cercata nel campo `target_field` (se limitato a `affected_assets`, `threat` o `security_measures`) oppure nella concatenazione di tutti e tre, con word-boundary per token brevi (`<= 4` caratteri) e gestione del plurale inglese (`-s`).
   - **Filtro numerico:** `filter_threats_by_condition` applica `_NUMERIC_FILTER_PATTERN` supportando gli operatori `>=`, `<=`, `==`, `=`, `>`, `<` su `impact`, `likelihood` e `risk_factor`/`risk factor` (in logica AND se presenti più condizioni).
   - Se presenti entrambi i filtri (keyword + condizione numerica), i due criteri vengono combinati in intersezione.
   - Se nessun record soddisfa i criteri, viene restituito un messaggio informativo senza eseguire chiamate LLM.
3. **Valutazione con regole temporanee:** costruisce `temp_general_context`, `temp_rules_l` e `temp_rules_i` concatenando alle regole permanenti dello stato le eventuali osservazioni/regole estratte (senza modificare `state.general_context` o `state.custom_rules_*`).
4. **Merge selettivo in `state.assessment_results`:** chiama `risk_analyzer.evaluate_list_of_threats` sui soli `matched_records` e sostituisce i record corrispondenti per `r.id` preservando posizione e valori di tutte le altre minacce.

### Stati `BotStateEnum` Attraversati
- Invariato (`IDLE`).

### Esempi Generici di Comandi Chat
- Filtro per asset: `"Re-evaluate only threats affecting the Cloud Database or Servers."`
- Filtro numerico: `"Re-assess all threats where risk_factor >= 12."`
- Filtro combinato con regola temporanea: `"Re-evaluate threats with impact >= 4 assuming offline backups were recently compromised."`

```mermaid
sequenceDiagram
    participant User as Analista
    participant Exec as RiskAgentExecutor
    participant Reeval as reevaluate.py
    participant Analyzer as RiskAnalyzer

    User->>Exec: "Re-assess all threats where risk_factor >= 12"
    Exec->>Exec: intent_chain -> reevaluate_filtered
    Exec->>Reeval: handle_reevaluate_filtered(state, entities, user_input)
    Reeval->>Reeval: REEVALUATE_EXTRACTOR_PROMPT -> ReevaluateExtractionSchema
    Reeval->>Reeval: Matching keyword e/o filter_threats_by_condition
    alt Nessuna minaccia corrisponde
        Reeval-->>User: Messaggio nessun match trovato
    else Almeno 1 match
        Reeval->>Analyzer: evaluate_list_of_threats(matched_records, temp_ctx, temp_rules_l, temp_rules_i)
        Analyzer-->>Reeval: updated_subset
        Reeval->>Reeval: Aggiorna solo gli ID rivalutati in state.assessment_results
        Reeval-->>User: Riepilogo minacce rivalutate
    end
```

---

## Workflow 6 — Discussione, Disambiguazione e Modifica Interattiva

Permette all'analista di aprire una sessione di discussione dedicata a una specifica minaccia del report, disambiguando eventuali corrispondenze multiple, modificando asset, misure, punteggi o ragionamenti (con ricalcolo selettivo automatico o override manuale), fino al salvataggio finale con diff oppure al rollback completo tramite backup.

### Prerequisiti
- Almeno un `ThreatRecord` presente in `state.assessment_results`.

### Moduli e Funzioni Coinvolte
- [`llm_handler/executor.py`](../llm_handler/executor.py): `RiskAgentExecutor.process_message`, `is_cancel_command`, `cancel_active_flow`.
- [`llm_handler/handlers/discuss.py`](../llm_handler/handlers/discuss.py), [`llm_handler/handlers/threat_resolver.py`](../llm_handler/handlers/threat_resolver.py), [`llm_handler/handlers/change_applier.py`](../llm_handler/handlers/change_applier.py), [`llm_handler/formatting.py`](../llm_handler/formatting.py): `handle_discuss_modify`, `resolve_discussion_target`, `find_matching_threats`, `resolve_candidate_selection`, `_is_direct_close_command`, `apply_discussion_changes`, `format_threat_state`, `format_final_discussion_summary`.
- [`core/schemas.py`](../core/schemas.py): `DiscussModifySchema` (16 campi; re-esportato anche in `llm_handler/handlers/schemas.py`).
- [`core/risk_analyzer.py`](../core/risk_analyzer.py): `RiskAnalyzer.evaluate_single_threat`, `RiskAnalyzer.classify_security_measures`.
- [`models.py`](../models.py): `ThreatRecord.update_scores`.

### Passaggi Passo-Passo
1. **Ricerca e disambiguazione (`resolve_discussion_target` in `threat_resolver.py`):**
   - Partendo da `IDLE`, `find_matching_threats` cerca la minaccia in `state.assessment_results` con priorità: corrispondenza esatta → substring → parole significative (>3 caratteri, escludendo `_THREAT_STOP_WORDS`).
   - **Più match (`len(matches) > 1`):** salva gli ID in `state.pending_discussion_candidates` e la richiesta originale in `state.pending_discussion_input`, passa allo stato `BotStateEnum.AWAITING_THREAT_SELECTION` e presenta l'elenco numerato all'utente. Al turno successivo (`state.active_intent() == IntentType.DISCUSS_MODIFY`), `resolve_candidate_selection` risolve la scelta per indice (`1`, `#2`) o per nome, quindi promuove il record selezionato riutilizzando `pending_discussion_input`.
   - **Match singolo:** imposta `state.active_threat_id = target.id`, salva una copia profonda in `state.active_threat_backup = target.model_copy(deep=True)` e transita in `BotStateEnum.DISCUSSING_THREAT`.
2. **Ciclo di discussione e modifica (`DISCUSSING_THREAT`):**
   - A ogni turno successivo (`state.active_intent() == IntentType.DISCUSS_MODIFY`), `RiskAgentExecutor` instrada direttamente a `DiscussModifyHandler` saltando `intent_chain`.
   - **Chiusura diretta (`_is_direct_close_command`):** se l'utente invia una frase di chiusura (es. `"confirm"`, `"close"`, `"save"`, `"done"`, `"finish"`), chiude la discussione, azzera `active_threat_id`/`active_threat_backup`, torna a `IDLE` e mostra `format_final_discussion_summary` (`formatting.py`) con il diff rispetto al backup.
   - **Annullamento e rollback (`is_cancel_command`):** se l'utente digita `"cancel"`, `"abort"`, `"exit"`, ecc., `RiskAgentExecutor` intercetta prima dell'handler e chiama `cancel_active_flow(state)`, che ripristina `state.active_threat_backup.model_copy(deep=True)` nella lista `assessment_results`, scarta le modifiche intermedie e riporta `bot_state` a `IDLE`.
   - **Elaborazione modifiche (`DISCUSS_MODIFY_PROMPT` → `apply_discussion_changes` in `change_applier.py`):**
     - L'LLM restituisce un oggetto `DiscussModifySchema` a 16 campi.
     - Se vengono modificati `affected_assets`, `security_measures`, `preventive_measures`, `mitigative_measures` o fornite `additional_rule_l`/`additional_rule_i`/`general_observation` (e non viene imposto un punteggio manuale in conflitto), `apply_discussion_changes` invoca `risk_analyzer.evaluate_single_threat` **selettivamente** solo per le dimensioni impattate (`eval_likelihood` e/o `eval_impact`) e riclassifica le misure solo se necessario (`reclassify_measures`).
     - Se l'utente specifica un punteggio manuale (`updated_likelihood` / `updated_impact`, o fallback da `entities["target_parameter"]` + `entities["suggested_score"]` quando non c'è stato ricalcolo), chiama `target_record.update_scores(..., status=EvaluationStatus.EVALUATED, clear_error=True)`.
     - Aggiorna opzionalmente `likelihood_reasoning` / `impact_reasoning`.
     - Se `parsed.is_finished` è `True` (e non si è verificato un errore di rivalutazione LLM), salva e chiude la discussione tornando a `IDLE`.

### Stati `BotStateEnum` Attraversati
- Senza ambiguità: `IDLE` → `DISCUSSING_THREAT` → `IDLE` (salvataggio o rollback).
- Con ambiguità: `IDLE` → `AWAITING_THREAT_SELECTION` → `DISCUSSING_THREAT` → `IDLE`.

### Esempi Generici di Comandi Chat
- Avvio con modifica manuale: `"I disagree with the likelihood score for 'Ransomware attack', it should be 2 because our staff is well trained."`
- Richiesta spiegazione: `"Why was the impact of Denial of Service evaluated as 4? Explain the reasoning."`
- Aggiunta misura in discussione: `"Add MFA to the security measures and re-evaluate"`
- Salvataggio / Annullamento: `"confirm"` / `"cancel"`

```mermaid
sequenceDiagram
    participant User as Analista
    participant Exec as RiskAgentExecutor
    participant Discuss as discuss.py
    participant Analyzer as RiskAnalyzer

    User->>Exec: "Change the impact score to 3 for 'Credential theft'"
    Exec->>Discuss: handle_discuss_modify
    Discuss->>Discuss: find_matching_threats
    alt Più minacce trovate
        Discuss-->>User: Elenco numerato (bot_state = AWAITING_THREAT_SELECTION)
        User->>Exec: "1"
        Exec->>Discuss: resolve_candidate_selection -> crea active_threat_backup (bot_state = DISCUSSING_THREAT)
    else Match unico
        Discuss->>Discuss: Crea active_threat_backup (bot_state = DISCUSSING_THREAT)
    end
    Discuss->>Discuss: DISCUSS_MODIFY_PROMPT -> DiscussModifySchema
    Discuss->>Discuss: apply_discussion_changes (ricalcolo selettivo o update_scores)
    Discuss-->>User: Stato aggiornato + footer confirm/cancel

    alt Analista conferma ("confirm")
        User->>Exec: "confirm"
        Exec->>Discuss: _is_direct_close_command -> format_final_discussion_summary(diff)
        Discuss-->>User: Riepilogo modifiche applicate (bot_state = IDLE)
    else Analista annulla ("cancel")
        User->>Exec: "cancel"
        Exec->>Exec: cancel_active_flow -> ripristina active_threat_backup
        Exec-->>User: Modifiche scartate, rollback completato (bot_state = IDLE)
    end
```

---

## Workflow 7 — Consultazione Documenti via RAG (RAG Q&A)

Permette all'analista di porre domande su policy, standard o documentazione tecnica precedentemente caricata nel vector store del workspace, ottenendo risposte ancorate alle fonti recuperate con citazione esplicita `[Source: <filename>]` e consapevolezza della cronologia recente.

### Prerequisiti
- Documenti `.txt`/`.md` indicizzati nel vector store ChromaDB del workspace (via upload nella sidebar nel Workflow 2 o presenti nella directory configurata `core_kb_dir` del workspace).

### Moduli e Funzioni Coinvolte
- [`llm_handler/executor.py`](../llm_handler/executor.py): `RiskAgentExecutor.process_message` (`IntentType.RAG_INFO`).
- [`llm_handler/handlers/rag_info.py`](../llm_handler/handlers/rag_info.py): `handle_rag_info`.
- [`llm_handler/handlers/common.py`](../llm_handler/handlers/common.py): `format_recent_history`.
- [`core/rag_engine.py`](../core/rag_engine.py): `RAGEngine.retrieve_context`.
- [`core/llm_chains.py`](../core/llm_chains.py): `LLMChainFactory.get_rag_info_chain` (`RAG_INFO_SYSTEM_PROMPT`, `HUMAN_PROMPT_RAG_INFO`).

### Passaggi Passo-Passo
1. **Routing:** da `IDLE`, `intent_chain` riconosce la domanda informativa come `IntentType.RAG_INFO`.
2. **Retrieval semantico:** `handle_rag_info` invoca `rag_engine.retrieve_context(user_input, k=4)`. Il motore RAG esegue `similarity_search_with_relevance_scores` su ChromaDB applicando la soglia configurata `RAG_SCORE_THRESHOLD` (default `0.35`) e formatta ogni chunk rilevante come `[Source: <basename>]\n<page_content>`. Se nessun chunk supera la soglia, restituisce `"No additional context available."`.
3. **Costruzione contesto conversazionale:** `format_recent_history(state.chat_history)` formatta gli ultimi 6 messaggi della chat corrente così da supportare domande di follow-up.
4. **Generazione risposta:** `rag_info_chain.invoke(...)` riceve `general_context`, `rag_context` e `user_input` (sanificati tramite `sanitize_xml_content`) e produce una risposta che cita le fonti tramite `[Source: ...]`.

### Stati `BotStateEnum` Attraversati
- Invariato (`IDLE`).

### Esempi Generici di Domande Chat
- `"What is the difference between MITRE ATT&CK tactics and techniques?"`
- `"How does network segmentation mitigate lateral movement in OT environments?"`
- `"What backup retention policy is specified in our uploaded security policy?"`

```mermaid
sequenceDiagram
    participant User as Analista
    participant Exec as RiskAgentExecutor
    participant RagHandler as rag_info.py
    participant RAG as RAGEngine (ChromaDB)
    participant Chain as rag_info_chain (Ollama)

    User->>Exec: "How does network segmentation mitigate lateral movement?"
    Exec->>Exec: intent_chain -> rag_info
    Exec->>RagHandler: handle_rag_info(user_input, state, rag_engine, chain_factory)
    RagHandler->>RAG: retrieve_context(user_input, k=4)
    RAG-->>RagHandler: Chunk filtrati (>= RAG_SCORE_THRESHOLD) con "[Source: ...]"
    RagHandler->>RagHandler: format_recent_history(state.chat_history)
    RagHandler->>Chain: invoke(general_context, rag_context, effective_input)
    Chain-->>RagHandler: Risposta con citazioni [Source: ...]
    RagHandler-->>User: Risposta formattata in chat
```

---

## Workflow 8 — Estrazione Asset (`contextual` vs `clustering`)

Consente di estrarre automaticamente un inventario normalizzato e deduplicato di asset proteggibili (`ExtractedAssetRecord`) dai documenti in `system_documents/` del workspace (o, in assenza di file, dal `general_context` come fallback), scegliendo tra la strategia contestuale multilingua (`contextual`) e la pipeline ibrida NLP + clustering (`clustering`).

### Prerequisiti
- Almeno un file `.txt`/`.md` caricato in `system_documents/` **oppure** campo `Contesto Generale:` valorizzato.
- Server Ollama online (`MODEL_NAME`; per la modalità `clustering` e per la deduplica semantica anche `EMBEDDING_MODEL` e il modello spaCy `en_core_web_sm`).

### Moduli e Funzioni Coinvolte
- **Via UI:** [`ui/tab_assets.py`](../ui/tab_assets.py) (`render_assets_tab`), [`ui/helpers.py`](../ui/helpers.py) (`merge_extracted_assets`).
- **Via Chat:** [`llm_handler/executor.py`](../llm_handler/executor.py) (`IntentType.ASSET_EXTRACT`), [`llm_handler/handlers/asset_extract.py`](../llm_handler/handlers/asset_extract.py) (`handle_asset_extract`).
- **Core:** [`core/asset_extractor.py`](../core/asset_extractor.py) (`AssetExtractor.extract_assets_pipeline`), [`core/asset_extraction/contextual_strategy.py`](../core/asset_extraction/contextual_strategy.py), [`core/asset_extraction/clustering_strategy.py`](../core/asset_extraction/clustering_strategy.py), [`core/asset_extraction/deduplicator.py`](../core/asset_extraction/deduplicator.py).

### Passaggi Passo-Passo
1. **Selezione della strategia:** l'analista sceglie nel tab `"Asset Estratti"` tra `"contextual"` (default in `SessionStateData.asset_extraction_mode`) e `"clustering"`; la scelta è salvata in `state.asset_extraction_mode` e utilizzata sia dal pulsante UI sia dal comando chat (`"Extract the assets from the system documentation."`).
2. **Risoluzione sorgente testuale:** se `asset_extractor.list_documents()` è non vuoto, `extract_assets_pipeline` legge e concatena i documenti di `system_documents/` (`extra_text=""`); se è vuoto, utilizza `state.general_context` come `extra_text`.
3. **Esecuzione della strategia scelta:**
   - **Modalità `contextual` (`ContextualAssetStrategy`):** suddivide il testo in chunk (`chunk_size=2500`, `chunk_overlap=300`), invoca l'LLM su ogni chunk con retry `tenacity` per estrarre direttamente nomi canonici e descrizioni contestuali (supportando documenti in qualsiasi lingua), traccia eventuali `failed_chunks`, e infine applica `AssetDeduplicator.deduplicate_records` (normalizzazione lessicale + similarità coseno `0.86`).
   - **Modalità `clustering` (`ClusteringAssetStrategy`):** estrae sostantivi e sintagmi nominali candidati tramite spaCy (`extract_candidate_nouns`), calcola embedding L2-normalizzati, applica Spherical K-Means selezionando `k` ottimale tramite Silhouette Score (`cluster_kmeans_optimal`), filtra per coesione interna (`filter_clusters_by_cohesion`), fonde cluster simili (`merge_similar_clusters`), seleziona gli asset proteggibili tramite LLM (`select_asset_clusters_with_llm`), deduplica i nomi (`deduplicate_names`) e genera le descrizioni contestuali (`generate_asset_descriptions`).
4. **Merge nell'inventario di sessione:** sia `handle_asset_extract` sia `merge_extracted_assets` (`ui/helpers.py`) delegano a `merge_asset_records` (`core/asset_extraction/deduplicator.py`) per unire gli asset case-insensitively ed arricchire eventuali descrizioni segnaposto (`_PLACEHOLDER_DESCRIPTIONS`, inclusa `DEFAULT_UNAVAILABLE_DESCRIPTION`).
5. **Persistenza e report:** in UI il risultato viene salvato via `repository.save(state)` e mostrato con banner di riepilogo; in chat viene stampato il riepilogo metrico specifico della strategia eseguita.

### Stati `BotStateEnum` Attraversati
- Invariato (`IDLE`).

### Esempio Generico di Comando Chat
- `"Extract the assets from the system documentation."`

```mermaid
sequenceDiagram
    participant User as Analista
    participant Entry as tab_assets.py / asset_extract.py
    participant Ext as AssetExtractor
    participant Strat as ContextualStrategy o ClusteringStrategy
    participant Dedup as AssetDeduplicator

    User->>Entry: Avvia estrazione (mode = state.asset_extraction_mode)
    Entry->>Ext: list_documents()
    Ext-->>Entry: Lista file (o vuota -> fallback general_context)
    Entry->>Ext: extract_assets_pipeline(extra_text, general_context, mode)
    Ext->>Ext: load_documents_text(extra_text)
    alt mode == "contextual"
        Ext->>Strat: ContextualAssetStrategy.extract(...)
        Strat->>Strat: Split 2500/300 + LLM per chunk (con retry)
        Strat->>Dedup: deduplicate_records(threshold=0.86)
    else mode == "clustering"
        Ext->>Strat: ClusteringAssetStrategy.extract(...)
        Strat->>Strat: spaCy -> Embeddings -> Spherical K-Means -> Cohesion/Merge -> LLM select
        Strat->>Dedup: deduplicate_names(raw_assets, semantic_threshold=0.86)
        Strat->>Strat: generate_asset_descriptions(final_assets, full_text, general_context)
    end
    Strat-->>Ext: AssetExtractionPipelineResult
    Ext-->>Entry: described_assets + metriche
    Entry->>Entry: Merge case-insensitive in state.extracted_assets + save
    Entry-->>User: Lista asset aggiornata e riepilogo
```

---

## Workflow 9 — Human-in-the-Loop Override ed Export JSON/CSV

Garantisce il controllo finale dell'analista umano sui punteggi generati dall'LLM (anche per correggere record rimasti in stato `EvaluationStatus.ERROR`) e consente l'esportazione sicura dei deliverable di assessment (`risk_assessment_report` ed `extracted_assets`) in formato JSON e CSV protetto da formula injection.

### Prerequisiti
- Per l'override e l'export minacce: almeno un `ThreatRecord` in `state.assessment_results`.
- Per l'export asset: almeno un `ExtractedAssetRecord` in `state.extracted_assets`.

### Moduli e Funzioni Coinvolte
- [`ui/tab_report.py`](../ui/tab_report.py): `render_report_tab` (form `"manual_override_form"`).
- [`ui/tab_assets.py`](../ui/tab_assets.py): `render_assets_tab` (gestione manuale inventario + bottoni export).
- [`models.py`](../models.py): `ThreatRecord.update_scores`.
- [`ui/helpers.py`](../ui/helpers.py): `_serialize_threat_row`, `_sanitize_csv_cell`, `export_threats_to_json`, `export_threats_to_csv`, `export_assets_to_json`, `export_assets_to_csv`.
- [`storage/session_repository.py`](../storage/session_repository.py): `SessionRepository.save`.

### Passaggi Passo-Passo
1. **Revisione e Override nel Tab Report (`ui/tab_report.py`):**
   - Le minacce vengono ordinate per `risk_factor` decrescente. Eventuali record con `record.status == EvaluationStatus.ERROR` mostrano un avviso visivo `"| Errore di valutazione LLM"` e un box `st.error` con `error_message`.
   - Dentro `st.form("manual_override_form")`, l'analista modifica i campi `Likelihood (1-5)` (`key=f"l_{record.id}"`) e `Impact (1-5)` (`key=f"i_{record.id}"`) di uno o più record.
   - Al click su `"Salva e applica modifiche manuali"`, per ogni record modificato viene invocato:
     `record.update_scores(likelihood=new_l_int, impact=new_i_int, status=EvaluationStatus.EVALUATED, clear_error=True)`.
   - Questo ricalcola automaticamente `risk_factor = likelihood * impact`, promuove lo stato ad `EVALUATED` e azzera eventuali `error_message`. `repository.save(state)` persiste atomicamente le modifiche su disco.
2. **Gestione manuale nel Tab Asset (`ui/tab_assets.py`):**
   - L'analista può aggiungere manualmente nuovi asset (verifica unicità case-insensitive) o eliminare singoli asset esistenti tramite il pulsante `"X"`, persistendo subito su `SessionRepository`.
3. **Export Report Minacce e Inventario Asset:**
   - **Report JSON (`export_threats_to_json`):** ordina i `ThreatRecord` per `risk_factor` decrescente, li appiattisce con `_serialize_threat_row` (12 campi standard, inclusi `preventive_measures`, `mitigative_measures`, `status` e reasoning) e scarica `risk_assessment_report.json`.
   - **Report CSV (`export_threats_to_csv`):** ordina per `risk_factor` decrescente e passa ogni cella attraverso `_sanitize_csv_cell` (prefissando con `'` eventuali stringhe che iniziano con `=`, `+`, `-`, `@`, `\t`, `\r`) prima di generare `risk_assessment_report.csv`.
   - **Asset JSON/CSV (`export_assets_to_json`, `export_assets_to_csv`):** esportano `extracted_assets.json` ed `extracted_assets.csv` (anch'esso sanitizzato con `_sanitize_csv_cell`).

### Stati `BotStateEnum` Attraversati
- Nessuna transizione (`BotStateEnum` invariato).

### Esempio Generico di Record Esportato (JSON)
```json
[
  {
    "id": "T-001",
    "threat": "Ransomware attack",
    "affected_assets": "Core Application Servers, Backup Storage",
    "security_measures": "EDR, Immutable Offline Backups, Network Segmentation",
    "preventive_measures": "EDR, Network Segmentation",
    "mitigative_measures": "Immutable Offline Backups, EDR",
    "likelihood": 2,
    "impact": 4,
    "risk_factor": 8,
    "status": "EVALUATED",
    "likelihood_reasoning": "Layered preventive controls reduce execution probability.",
    "impact_reasoning": "Immutable offline backups limit long-term data loss and recovery time."
  }
]
```

```mermaid
sequenceDiagram
    participant Analyst as Analista
    participant ReportTab as ui/tab_report.py
    participant Model as ThreatRecord (models.py)
    participant Helpers as ui/helpers.py
    participant Repo as SessionRepository

    Analyst->>ReportTab: Modifica l_<id> / i_<id> e invia manual_override_form
    ReportTab->>Model: update_scores(likelihood, impact, status=EVALUATED, clear_error=True)
    Model-->>ReportTab: risk_factor ricalcolato (L * I), error_message=None
    ReportTab->>Repo: save(state)
    Repo-->>ReportTab: Scrittura atomica session.json
    ReportTab-->>Analyst: st.rerun() + banner "Modifiche salvate con successo."

    Analyst->>ReportTab: Click "Esporta Report CSV" o "Esporta Report JSON"
    ReportTab->>Helpers: export_threats_to_csv / export_threats_to_json
    Helpers->>Helpers: Ordinamento risk_factor DESC + _sanitize_csv_cell (se CSV)
    Helpers-->>Analyst: Download file sicuro
```
