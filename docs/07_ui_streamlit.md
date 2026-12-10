# Interfaccia Utente Streamlit e Helper Pure-Python (`ui/`)

Il layer `ui/` implementa l'interfaccia web di **Risk Assessment Copilot** sopra Streamlit, mantenendo una separazione netta tra:

- **Logica pure-Python riutilizzabile e testabile senza runtime Streamlit** in [`ui/helpers.py`](../ui/helpers.py) (re-esportata selettivamente in [`ui/__init__.py`](../ui/__init__.py)).
- **Componenti di presentazione e binding degli eventi** in [`ui/sidebar.py`](../ui/sidebar.py), [`ui/tab_chat.py`](../ui/tab_chat.py), [`ui/tab_report.py`](../ui/tab_report.py) e [`ui/tab_assets.py`](../ui/tab_assets.py), orchestrati dall'entrypoint [`app.py`](../app.py).

Questa suddivisione permette di testare in isolamento validazioni JSON, export CSV/JSON, healthcheck HTTP, path confinement dei workspace e gestione dello stato conversazionale senza dover avviare un server Streamlit nei test unitari (si veda [09_testing_and_ci.md](./09_testing_and_ci.md)).

---

## Architettura del Package `ui/` e Flusso di Aggiornamento Stato

[`ui/__init__.py`](../ui/__init__.py) espone tramite `__all__` le 10 API pubbliche principali di [`ui/helpers.py`](../ui/helpers.py) (`check_ollama_health`, `export_assets_to_csv`, `export_assets_to_json`, `export_threats_to_csv`, `export_threats_to_json`, `merge_extracted_assets`, `parse_and_validate_threats_json`, `refresh_conversational_context`, `sanitize_workspace_id`, `supports_kwarg`).

```mermaid
flowchart TD
    App["app.py (Orchestratore Streamlit)"] --> Sidebar["ui/sidebar.py (render_sidebar)"]
    App --> Chat["ui/tab_chat.py (render_chat_tab)"]
    App --> Report["ui/tab_report.py (render_report_tab)"]
    App --> Assets["ui/tab_assets.py (render_assets_tab)"]

    Sidebar --> Helpers["ui/helpers.py (Logica Pure-Python)"]
    Chat --> Helpers
    Report --> Helpers
    Assets --> Helpers

    Chat --> Exec["llm_handler/executor.py (RiskAgentExecutor)"]
    Report --> Analyzer["core/risk_analyzer.py (RiskAnalyzer)"]
    Assets --> Extractor["core/asset_extractor.py (AssetExtractor)"]
    Sidebar --> RAG["core/rag_engine.py (RAGEngine)"]
    Sidebar --> Extractor

    Sidebar --> Repo["storage/session_repository.py e storage/chat_repository.py"]
    Chat --> Repo
    Report --> Repo
    Assets --> Repo
```

---

## Reference Completo di `ui/helpers.py`

Il modulo [`ui/helpers.py`](../ui/helpers.py) ha **zero dipendenze da `streamlit`** ed utilizza esclusivamente la libreria standard Python (`csv`, `inspect`, `io`, `json`, `logging`, `os`, `re`, `uuid`), `requests` e `pydantic` (`ValidationError`), oltre ai modelli di dominio definiti in [`models.py`](../models.py).

### Costanti di Modulo

| Costante | Valore / Definizione | Ruolo |
| :--- | :--- | :--- |
| `_UNSAFE_WORKSPACE_CHARS_RE` | `re.compile(r"[^A-Za-z0-9_-]")` | Pattern dei caratteri rimossi nella sanificazione dell'identificativo di workspace. |
| `_MIN_WORKSPACE_ID_LEN` | `3` | Lunghezza minima ammessa per un `workspace_id` valido dopo la sanificazione. |
| `_MAX_WORKSPACE_ID_LEN` | `64` | Lunghezza massima ammessa per un `workspace_id` valido dopo la sanificazione. |
| `_THREAT_EXPORT_FIELDS` | `("id", "threat", "affected_assets", "security_measures", "preventive_measures", "mitigative_measures", "likelihood", "impact", "risk_factor", "status", "likelihood_reasoning", "impact_reasoning")` | Ordine esatto delle colonne nell'export CSV e delle chiavi nella serializzazione JSON dei `ThreatRecord`. |
| `_ASSET_EXPORT_FIELDS` | `("name", "description")` | Ordine delle colonne nell'export CSV degli `ExtractedAssetRecord`. |
| `_CSV_FORMULA_PREFIXES` | `("=", "+", "-", "@", "\t", "\r")` | Prefissi considerati potenziali trigger di CSV Formula Injection. |

---

### `_sanitize_csv_cell`

```python
def _sanitize_csv_cell(value: Any) -> Any
```

- **Parametri:**
  - `value` (`Any`): valore della cella destinata alla scrittura in un file CSV.
- **Valore di ritorno:** `Any` — se `value` è una stringa che inizia con uno dei caratteri in `_CSV_FORMULA_PREFIXES`, restituisce `f"'{value}"`; altrimenti restituisce `value` inalterato.
- **Comportamento interno:**
  1. Verifica `isinstance(value, str)` e `value.startswith(_CSV_FORMULA_PREFIXES)`.
  2. In caso affermativo antepone un apice singolo (`'`) per neutralizzare l'interpretazione come formula da parte di fogli di calcolo (Excel, LibreOffice Calc, Google Sheets) — prevenzione di *CSV Formula Injection* (DDE/formula execution).
  3. Non altera numeri interi (`likelihood`, `impact`, `risk_factor`) né stringhe prive di prefissi pericolosi.
- **Chiamanti:** `export_threats_to_csv`, `export_assets_to_csv`.

---

### `decode_uploaded_text`

```python
def decode_uploaded_text(raw_bytes: bytes) -> str
```

- **Parametri:**
  - `raw_bytes` (`bytes`): contenuto binario grezzo letto da un file testuale caricato dall'utente.
- **Valore di ritorno:** `str` — testo decodificato.
- **Comportamento interno:**
  1. Tenta in ordine sequenziale la decodifica con `("utf-8-sig", "utf-8", "cp1252", "latin-1")`.
  2. L'uso prioritario di `utf-8-sig` rimuove automaticamente eventuali BOM UTF-8.
  3. Nel caso limite in cui tutte le decodifiche strette sollevassero `UnicodeDecodeError`, esegue il fallback `raw_bytes.decode("latin-1", errors="replace")` (garantendo l'assenza di eccezioni).
- **Chiamanti:** [`ui/sidebar.py`](../ui/sidebar.py) durante il salvataggio dei documenti di sistema (`_render_system_documents_manager`) e il caricamento dei documenti RAG (`_render_rag_manager`).

---

### `sanitize_workspace_id`

```python
def sanitize_workspace_id(raw_id: Optional[str]) -> Optional[str]
```

- **Parametri:**
  - `raw_id` (`Optional[str]`): stringa grezza proveniente ad esempio dal query parameter `?workspace=<id>` o da input esterno.
- **Valore di ritorno:** `Optional[str]` — identificativo pulito se valido, altrimenti `None`.
- **Comportamento interno:**
  1. Controlla `isinstance(raw_id, str)`; se falso (es. `None` o tipo non stringa) restituisce `None`.
  2. Esegue `raw_id.strip()` e rimuove ogni carattere non appartenente a `[A-Za-z0-9_-]` tramite `_UNSAFE_WORKSPACE_CHARS_RE.sub("", ...)`.
  3. Verifica che `3 <= len(cleaned) <= 64` (`_MIN_WORKSPACE_ID_LEN`..`_MAX_WORKSPACE_ID_LEN`). Se fuori intervallo restituisce `None`.
- **Sicurezza ed edge case:** impedisce sequenze di path traversal (`/`, `\`, `..`, spazi, caratteri speciali) prima ancora che l'ID venga passato a `get_workspace_paths`.
- **Chiamanti:** [`app.py`](../app.py) al bootstrap e `get_workspace_paths`.

---

### `clear_report_widget_keys` e `reset_workspace_ui_state`

```python
def clear_report_widget_keys(session_state: MutableMapping[str, Any]) -> None
def reset_workspace_ui_state(session_state: MutableMapping[str, Any]) -> None
```

- `clear_report_widget_keys`: rimuove da `session_state` le chiavi `l_*` e `i_*` dei widget `st.number_input` del tab Report.
- `reset_workspace_ui_state`: invoca `clear_report_widget_keys(session_state)` e azzera le chiavi UI attive del workspace elencate in `_WORKSPACE_UI_KEYS` (`"asset_extraction_mode_selector"`, `"chat_select_box"`, `"rename_chat_title_input"`, `"new_chat_name_input"`, `"manual_new_asset_input"`, `"manual_new_asset_desc"`, `"ollama_health"`, `"current_chat"`).
- **Chiamanti:** [`app.py`](../app.py) (cambio workspace via `reset_workspace_ui_state`), [`ui/sidebar.py`](../ui/sidebar.py), [`ui/tab_chat.py`](../ui/tab_chat.py), [`ui/tab_report.py`](../ui/tab_report.py).

---

### `refresh_conversational_context`

```python
def refresh_conversational_context(target_state: SessionStateData) -> None
```

- **Parametri:**
  - `target_state` (`SessionStateData`): istanza di stato di sessione da ripulire.
- **Valore di ritorno:** `None` (mutazione in-place di `target_state`).
- **Comportamento interno:**
  1. Azzera tutti i campi transitori legati a flussi multi-turno in corso:
     - `pending_threat = None`
     - `pending_discussion_candidates = None`
     - `pending_discussion_input = None`
     - `active_threat_id = None`
     - `active_threat_backup = None`
  2. Riporta `target_state.bot_state = BotStateEnum.IDLE`.
- **Invarianti:** preserva `assessment_results`, `extracted_assets`, `general_context`, `custom_rules_likelihood`, `custom_rules_impact`, `num_iterations`, `asset_extraction_mode` e `chat_history` (che viene gestita separatamente dal chiamante).
- **Chiamanti:** [`app.py`](../app.py) (cambio chat attiva), [`ui/sidebar.py`](../ui/sidebar.py) (cambio/creazione/eliminazione chat e import minacce), [`ui/tab_chat.py`](../ui/tab_chat.py) (pulsante `"Svuota Chat"`).

---

### `parse_and_validate_threats_json`

```python
def parse_and_validate_threats_json(
    raw_bytes: bytes,
) -> Tuple[List[ThreatRecord], List[str]]
```

- **Parametri:**
  - `raw_bytes` (`bytes`): payload binario del file JSON caricato.
- **Valore di ritorno:** `Tuple[List[ThreatRecord], List[str]]` — coppia `(valid_records, errors)` contenente i record validati e i messaggi di errore/avviso raccolti.
- **Comportamento interno:**
  1. **Decodifica e parsing JSON:** decodifica `raw_bytes` con `"utf-8-sig"` e chiama `json.loads(...)`. In caso di `UnicodeDecodeError` o `json.JSONDecodeError`, logga un warning e restituisce `([], ["File JSON non valido: ..."])`.
  2. **Riconoscimento formato radice:** supporta sia una lista JSON di oggetti (`[...]`) sia un dizionario con chiave `"threats"` contenente una lista (`{"threats": [...]}`). Qualsiasi altra struttura restituisce `([], ["Formato JSON non supportato: ..."])`.
  3. **Validazione isolata per record:** per ciascun elemento `(idx, item)` in `raw_items`:
     - Se `item` non è un `dict`, registra un errore per `Elemento #<idx+1>` e prosegue al record successivo.
     - **Gestione ID e deduplicazione:** estrae `item.get("id")`. Se assente o vuoto dopo `.strip()`, genera un nuovo `str(uuid.uuid4())`. Se l'ID è già presente in `seen_ids`, genera un UUID univoco non ancora visto, logga un warning, registra un messaggio di sostituzione in `errors` e usa il nuovo ID.
     - **Costruzione payload con default sicuri:** mappa i campi con fallback espliciti:
       - `"threat"`: `item.get("threat", "")` (se vuoto fallirà la validazione `NonEmptyStr` di `ThreatRecord`).
       - `"affected_assets"`: presente in `item` oppure `"N/D"`.
       - `"security_measures"`: presente in `item` oppure `"N/D"`.
       - `"preventive_measures"` / `"mitigative_measures"`: valore se non `None`, altrimenti `DEFAULT_UNCLASSIFIED_MEASURES` (`"Not yet classified"`).
       - `"likelihood"`, `"impact"`, `"risk_factor"`: valore se non `None`, altrimenti `1`.
       - `"likelihood_reasoning"`, `"impact_reasoning"`: valore se non `None`, altrimenti `DEFAULT_PENDING_REASONING` (`"Pending evaluation."`).
       - Campi opzionali `"status"` (se non `None`) ed `"error_message"` (se presente in `item`).
     - **Validazione Pydantic:** chiama `ThreatRecord.model_validate(payload)` (che applica anche `_sync_risk_factor` garantendo `risk_factor == likelihood * impact`). In caso di `ValidationError`, `TypeError` o `ValueError`, isola l'errore in `errors` e non blocca i record validi rimanenti.
- **Chiamanti:** [`ui/sidebar.py`](../ui/sidebar.py) (`_render_threats_importer`).

---

### `merge_extracted_assets`

```python
def merge_extracted_assets(
    existing: List[ExtractedAssetRecord],
    new_items: List[ExtractedAssetRecord],
) -> Tuple[List[ExtractedAssetRecord], int]
```

- **Parametri:**
  - `existing` (`List[ExtractedAssetRecord]`): lista attuale degli asset nello stato di sessione.
  - `new_items` (`List[ExtractedAssetRecord]`): nuovi asset estratti da unire.
- **Valore di ritorno:** `Tuple[List[ExtractedAssetRecord], int]` — nuova lista unificata (`merged`) e conteggio dei soli nuovi asset aggiunti (`added_count`).
- **Comportamento interno:** delega direttamente a `merge_asset_records(existing, new_items)` ([`core/asset_extraction/deduplicator.py`](../core/asset_extraction/deduplicator.py)), che clona i record, unisce gli asset case-insensitively ed arricchisce eventuali descrizioni segnaposto (`_PLACEHOLDER_DESCRIPTIONS`, inclusa `DEFAULT_UNAVAILABLE_DESCRIPTION`).
- **Chiamanti:** [`ui/tab_assets.py`](../ui/tab_assets.py) (`render_assets_tab`); anche `handle_asset_extract` ([`llm_handler/handlers/asset_extract.py`](../llm_handler/handlers/asset_extract.py)) invoca direttamente `merge_asset_records`.

---

### `_serialize_threat_row`

```python
def _serialize_threat_row(record: ThreatRecord) -> Dict[str, Any]
```

- **Parametri:**
  - `record` (`ThreatRecord`): record di minaccia da appiattire.
- **Valore di ritorno:** `Dict[str, Any]` — dizionario piatto contenente esattamente e nell'ordine le chiavi di `_THREAT_EXPORT_FIELDS`.
- **Comportamento interno:**
  1. Estrae tutti i campi scalari di `ThreatRecord`.
  2. Legge `status` con `getattr(record, "status", None)` e ne estrae `.value` se è un `Enum` (`EvaluationStatus`), oppure `str(raw_status)` o `""` se `None`.
  3. Ricostruisce il dizionario seguendo rigorosamente l'ordine di `_THREAT_EXPORT_FIELDS`. (Nota: `error_message` non fa parte delle colonne di export standard.)
- **Chiamanti:** `export_threats_to_json`, `export_threats_to_csv`.

---

### `export_threats_to_json` e `export_threats_to_csv`

```python
def export_threats_to_json(records: List[ThreatRecord]) -> str
def export_threats_to_csv(records: List[ThreatRecord]) -> str
```

- **Parametri:**
  - `records` (`List[ThreatRecord]`): lista delle minacce da esportare.
- **Valore di ritorno:** `str` — contenuto formattato pronto per il download.
- **Comportamento interno:**
  - Entrambe le funzioni ordinano i record per `risk_factor` decrescente (`sorted(records, key=lambda rec: rec.risk_factor, reverse=True)`).
  - `export_threats_to_json`: serializza `[_serialize_threat_row(rec) for rec in sorted_records]` con `json.dumps(..., ensure_ascii=False, indent=2)`.
  - `export_threats_to_csv`: applica `_sanitize_csv_cell` a ogni valore di ogni riga serializzata e scrive su `io.StringIO()` tramite `csv.DictWriter(..., fieldnames=list(_THREAT_EXPORT_FIELDS))` con header incluso.
- **Chiamanti:** [`ui/tab_report.py`](../ui/tab_report.py).

---

### `export_assets_to_json` e `export_assets_to_csv`

```python
def export_assets_to_json(assets: List[ExtractedAssetRecord]) -> str
def export_assets_to_csv(assets: List[ExtractedAssetRecord]) -> str
```

- **Parametri:**
  - `assets` (`List[ExtractedAssetRecord]`): lista degli asset da esportare.
- **Valore di ritorno:** `str` — contenuto JSON (indentato a 2 spazi, `ensure_ascii=False`) o CSV con colonne `("name", "description")`.
- **Comportamento interno:**
  - Preserva l'ordine della lista `assets`.
  - `export_assets_to_csv` applica `_sanitize_csv_cell` sia a `asset.name` sia a `asset.description` prima della scrittura con `csv.DictWriter`.
- **Chiamanti:** [`ui/tab_assets.py`](../ui/tab_assets.py).

---

### `check_ollama_health`

```python
def check_ollama_health(
    base_url: str,
    expected_models: Optional[List[str]] = None,
    timeout: float = 3.0,
) -> Tuple[bool, str]
```

- **Parametri:**
  - `base_url` (`str`): URL base del server Ollama (es. `http://localhost:11434`).
  - `expected_models` (`Optional[List[str]]`, default `None`): lista opzionale di nomi modello richiesti (tipicamente `[MODEL_NAME, EMBEDDING_MODEL]`).
  - `timeout` (`float`, default `3.0`): timeout HTTP in secondi.
- **Valore di ritorno:** `Tuple[bool, str]` — `(is_healthy, status_message)`.
- **Comportamento interno:**
  1. Esegue una `requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)`.
  2. Gestisce errori di rete (`requests.RequestException`), codici HTTP diversi da `200` e JSON malformato (`ValueError`) restituendo `(False, <messaggio diagnostico>)`.
  3. Estrae `payload.get("models", [])` e popola un insieme `available_normalized` con il nome completo in minuscolo (`"llama3.1:latest"`) e il prefisso senza tag (`"llama3.1"`).
  4. Se `expected_models` è valorizzato, controlla per ciascun modello atteso (ignorando stringhe vuote) che il nome completo o il nome base prima di `:` sia presente in `available_normalized`. Se mancano modelli, restituisce `(False, "Connesso, ma modelli mancanti: ...")`.
  5. Altrimenti restituisce `(True, f"Ollama Online ({len(installed_names)} modelli disponibili)")`.
- **Chiamanti:** [`ui/sidebar.py`](../ui/sidebar.py) (`_render_ollama_status`, con `timeout=1.5`).

---

### `supports_kwarg`

```python
def supports_kwarg(callable_obj: Any, param_name: str) -> bool
```

- **Parametri:**
  - `callable_obj` (`Any`): funzione o metodo da ispezionare.
  - `param_name` (`str`): nome del parametro keyword ricercato.
- **Valore di ritorno:** `bool` — `True` se `callable_obj` accetta esplicitamente `param_name` oppure dichiara un parametro `**kwargs` (`inspect.Parameter.VAR_KEYWORD`); `False` altrimenti (anche se `inspect.signature` solleva `TypeError` o `ValueError`).
- **Scopo:** garantisce retrocompatibilità verso eventuali mock o implementazioni alternative nei test/estensioni senza rompere la firma delle chiamate UI.
- **Chiamanti:** utility pure-Python mantenuta in `ui/helpers.py` / `ui/__init__.py` (con l'introduzione dei `Protocol`, `tab_report.py` e `tab_assets.py` invocano direttamente `evaluate_list_of_threats(..., progress_callback=...)` ed `extract_assets_pipeline(..., mode=...)`).

---

### `get_workspace_paths`

```python
def get_workspace_paths(
    workspace_id: str,
    base_workspaces_dir: str = "./workspaces",
) -> Dict[str, str]
```

- **Parametri:**
  - `workspace_id` (`str`): identificativo del workspace.
  - `base_workspaces_dir` (`str`, default `"./workspaces"`): directory radice che ospita tutti i workspace isolati.
- **Valore di ritorno:** `Dict[str, str]` con le 6 chiavi:
  - `"root"`: `<base_real>/<safe_ws>`
  - `"session_file"`: `<root>/session.json`
  - `"chats_dir"`: `<root>/chats`
  - `"system_documents_dir"`: `<root>/system_documents`
  - `"rag_documents_dir"`: `<root>/documents_rag`
  - `"chroma_dir"`: `<root>/chroma_db`
- **Comportamento interno e sicurezza:**
  1. Sanifica `workspace_id` tramite `sanitize_workspace_id(workspace_id)`. Se `None`, solleva `ValueError("Invalid workspace_id.")`.
  2. Calcola `base_real = os.path.realpath(base_workspaces_dir)` e `root_real = os.path.realpath(os.path.join(base_real, safe_ws))`.
  3. Verifica il confinement tramite `os.path.commonpath([base_real, root_real]) == base_real` e `root_real != base_real`; in caso contrario solleva `ValueError("Unsafe workspace path.")`.
- **Chiamanti:** [`app.py`](../app.py) (`get_workspace_services` e bootstrap principale) e [`ui/sidebar.py`](../ui/sidebar.py) (`render_sidebar`).

---

### `save_workspace_rag_documents`

```python
def save_workspace_rag_documents(
    rag_docs_dir: str,
    text_sources: List[Dict[str, str]],
) -> int
```

- **Parametri:**
  - `rag_docs_dir` (`str`): directory `documents_rag` del workspace attivo.
  - `text_sources` (`List[Dict[str, str]]`): lista di dizionari con chiavi `"content"` e `"source_name"`.
- **Valore di ritorno:** `int` — numero di file effettivamente scritti su disco.
- **Comportamento interno e sicurezza:**
  1. Se `text_sources` è vuoto, restituisce `0` senza creare directory.
  2. Crea `rag_docs_dir` con `os.makedirs(rag_docs_dir, exist_ok=True)` e risolve `base_real = os.path.realpath(rag_docs_dir)`.
  3. Per ogni elemento `src`:
     - Estrae `content = (src.get("content") or "").strip()` e `raw_name = src.get("source_name") or "document.txt"`.
     - Applica `os.path.basename(raw_name.strip())` per eliminare componenti di directory. Se vuoto, salta.
     - Se l'estensione non è `.txt` o `.md` (case-insensitive), aggiunge `.txt`.
     - Verifica path confinement tramite `os.path.realpath` e `os.path.commonpath`: se `target_real` esce da `base_real` o coincide con `base_real`, salta.
     - Se `content` non è vuoto, scrive il file in UTF-8 e incrementa `saved`.
- **Comportamento interno:** wrapper retrocompatibile che delega a `RAGEngine.save_source_documents(rag_docs_dir, text_sources)`.
- **Chiamanti:** test unitari retrocompatibili (la UI chiama direttamente `rag_engine.add_and_persist_documents`).

---

### `seed_workspace_rag_documents`

```python
def seed_workspace_rag_documents(
    rag_docs_dir: str,
    chroma_dir: str,
    base_rag_dir: str,
) -> int
```

- **Parametri:**
  - `rag_docs_dir` (`str`): directory `documents_rag` del workspace attivo.
  - `chroma_dir` (`str`): directory `chroma_db` del workspace attivo.
  - `base_rag_dir` (`str`): directory sorgente dei documenti RAG base (`BASE_RAG_DIR` / `config.CORE_KB_DIR`).
- **Valore di ritorno:** `int` — numero di file `.txt`/`.md` copiati nel nuovo workspace.
- **Comportamento interno:**
  1. Se `rag_docs_dir` o `chroma_dir` esistono già su disco, restituisce `0` (non ripopola mai workspace esistenti).
  2. Se `base_rag_dir` non esiste o non è una directory, restituisce `0`.
  3. Crea `rag_docs_dir` e copia in ordine alfabetico i file `.txt`/`.md` presenti in `base_rag_dir` verificando che il percorso di destinazione resti confinato dentro `rag_docs_dir`.
- **Chiamanti:** [`app.py`](../app.py) (`get_workspace_services`) prima di istanziare `RAGEngine`.

---

## Componenti Modulari della UI Streamlit

### `ui/sidebar.py` — Barra Laterale di Stato, Sessioni e Configurazione

[`ui/sidebar.py`](../ui/sidebar.py) raggruppa tutte le configurazioni globali del workspace e le operazioni preliminari all'assessment.

#### Helper Interni di `ui/sidebar.py`

1. **`_render_ollama_status() -> None`**
   - Memorizza in `st.session_state.ollama_health` il risultato di `check_ollama_health(BASE_URL, [MODEL_NAME, EMBEDDING_MODEL], timeout=1.5)` alla prima renderizzazione (evitando chiamate HTTP a ogni rerun Streamlit).
   - Mostra un banner `st.success` o `st.error`.
   - Fornisce il pulsante `"Verifica Ollama"` (`key="refresh_ollama_health_btn"`) per forzare un nuovo check e invocare `st.rerun()`.

2. **`_render_workspace_info(workspace_id: Optional[str]) -> None`**
   - Se `workspace_id` è valorizzato, mostra l'URL parameter condivisibile `?workspace=<workspace_id>` tramite `st.code(..., language=None)`.

3. **`_render_chat_sessions(state, repository, chat_repository, available_chats) -> None`**
   - **Selezione chat (`st.selectbox`, `key="chat_select_box"`):** al cambio di selezione aggiorna `st.session_state.current_chat`, carica la cronologia via `chat_repository.load_chat(selected_chat)`, esegue `refresh_conversational_context(state)`, salva con `repository.save(state)` e chiama `st.rerun()`.
   - **Rinomina (`st.expander("Rinomina chat corrente")`):** text input `key="rename_chat_title_input"` e bottone `"Salva"`; invoca `chat_repository.rename_chat(current, new_name)` e aggiorna `st.session_state.current_chat` se `ok` è `True`, altrimenti mostra `st.error`.
   - **Nuova chat (`new_chat_name_input` + bottone `"Crea"`):** chiama `chat_repository.create_chat(...)`, imposta la nuova chat come attiva, svuota `state.chat_history`, chiama `refresh_conversational_context(state)`, salva `state` e riesegue `st.rerun()`.
   - **Elimina chat:** visibile solo quando `len(available_chats) > 1`; chiama `chat_repository.delete_chat(...)`, rilegge `chat_repository.list_chats()` (creando `"Chat_1"` di fallback se necessario), attiva la prima chat rimasta, esegue `refresh_conversational_context(state)`, salva e riesegue `st.rerun()`.

4. **`_render_threats_importer(state, repository) -> None`**
   - Recupera e consuma `st.session_state.pop("threats_import_feedback", None)` per mostrare il risultato dell'importazione dopo `st.rerun()`.
   - Widget `st.file_uploader("Carica file JSON delle minacce", type=["json"])` + bottone `"Importa Minacce"`.
   - Al click esegue `parse_and_validate_threats_json(uploaded_threats.getvalue())`.
   - Se `imported_records` non è vuoto:
     1. Sostituisce `state.assessment_results = imported_records`.
     2. Chiama `refresh_conversational_context(state)` e `clear_report_widget_keys(st.session_state)`.
     3. Persiste con `repository.save(state)`, salva `(len(imported_records), import_errors)` in `threats_import_feedback` e invoca `st.rerun()`.
   - Se `imported_records` è vuoto, mostra un errore dettagliato (fino ai primi 5 errori di validazione).

5. **`_render_system_documents_manager(asset_extractor) -> None`**
   - Uploader multiplo per file `.txt` e `.md` (`"Carica documenti di sistema per Estrazione Asset"`).
   - Al click su `"Salva Documenti Sistema"`, decodifica ogni file con `decode_uploaded_text` e invoca `asset_extractor.save_uploaded_documents(sys_sources)` (salvataggio atomico in `system_documents/` del workspace).
   - Elenca i file restituiti da `asset_extractor.list_documents()` e renderizza un expander `"Documenti sistema attivi (N)"` con un pulsante `"X"` per ciascun file (`key=f"del_sys_doc_{idx}_{doc_name}"`) che chiama `asset_extractor.delete_document(doc_name)` e `st.rerun()`.

#### Funzione Pubblica `render_sidebar` e Sotto-Componenti Coesi

```python
def render_sidebar(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    chat_repository: ChatStoreProtocol,
    rag_engine: KnowledgeBaseProtocol,
    asset_extractor: SystemDocumentStoreProtocol,
    available_chats: List[str],
    workspace_id: Optional[str] = None,
) -> None
```

`render_sidebar` orchestra i sotto-componenti coesi della sidebar:
- **`_render_ollama_status`**, **`_render_workspace_info`**, **`_render_chat_sessions`**
- **`_render_assessment_setup(state, repository, rag_engine, asset_extractor)`:** renderizza Contesto Generale (con `repository.save`), `_render_threats_importer`, `_render_rag_manager` e `_render_system_documents_manager`.
- **`_render_rag_manager(rag_engine)`:**
  1. Decodifica i file `.txt`/`.md` caricati con `decode_uploaded_text`.
  2. Chiama `rag_engine.add_and_persist_documents(text_sources)`, delegando a `RAGEngine` sia l'indicizzazione sia la persistenza su disco in `documents_rag` (nessun I/O diretto su filesystem in `ui/sidebar.py`).
  3. Mostra l'expander `"Fonti RAG attive (N)"` con i risultati di `rag_engine.list_sources()`.
- **`_render_evaluation_rules(state, repository)`:** due `st.text_area` per `state.custom_rules_likelihood` e `state.custom_rules_impact` con salvataggio automatico.
- **`_render_llm_parameters(state, repository)`:** `st.number_input` (`min_value=1`, `max_value=10`) legato a `state.num_iterations`, con salvataggio automatico.

---

### `ui/tab_chat.py` — Tab Assistente Conversazionale

```python
def render_chat_tab(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    chat_repository: ChatStoreProtocol,
    agent_executor: AgentExecutorProtocol,
) -> None
```

- **Intestazione e reset conversazione:**
  - Mostra il nome della chat attiva (`st.session_state.current_chat`) e il numero di messaggi (`len(state.chat_history)`).
  - Il pulsante `"Svuota Chat"` azzera `state.chat_history = []`, invoca `refresh_conversational_context(state)` per riportare la macchina a stati a `BotStateEnum.IDLE`, salva la chat vuota via `chat_repository.save_chat(...)`, salva lo stato via `repository.save(state)` ed esegue `st.rerun()`.
- **Rendering cronologia e input:**
  - Itera su `state.chat_history` renderizzando ogni turno tramite `st.chat_message(message["role"])`.
  - Alla ricezione di un messaggio in `st.chat_input("Invia un comando all'assistente...")`:
    1. Visualizza immediatamente il messaggio dell'utente.
    2. Sotto `st.spinner("Elaborazione in corso...")` invoca `agent_executor.process_message(user_input=prompt_input, state=state)` ottenendo `(output_text, updated_state)`.
    3. Aggiorna `st.session_state.state_data = updated_state`.
    4. Chiama `clear_report_widget_keys(st.session_state)` affinché eventuali modifiche a punteggi effettuate via chat (analisi singola, batch, rivalutazione filtrata o discussione interattiva) siano immediatamente visibili nel tab Report.
    5. Persiste atomicamente sia la cronologia della chat (`chat_repository.save_chat(...)`) sia l'intero stato di sessione (`repository.save(updated_state)`).
    6. Mostra `output_text` ed esegue `st.rerun()`.

---

### `ui/tab_report.py` — Tab Report Minacce, Batch Evaluation ed Override Manuale

#### `_run_batch_evaluation`

```python
def _run_batch_evaluation(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    risk_analyzer: RiskAnalyzerProtocol,
) -> None
```

- **Comportamento interno:**
  1. Istanzia una barra di avanzamento `st.progress(0.0)` e un segnaposto `status_text = st.empty()`.
  2. Definisce la callback `_on_progress(done, total_count, record)` che calcola il rapporto clampato in `[0.0, 1.0]`, aggiorna la progress bar e stampa `"Valutazione {done}/{total_count}: {record.threat}"`.
  3. Invoca direttamente `risk_analyzer.evaluate_list_of_threats(..., progress_callback=_on_progress)` (garantito da `RiskAnalyzerProtocol`).
  4. Persiste `state` con `repository.save(state)`, invalida le chiavi widget tramite `clear_report_widget_keys(st.session_state)`, porta la barra a `1.0`, svuota `status_text`, imposta `st.session_state["report_flash_success"] = "Valutazione completata."` e lancia `st.rerun()`.

#### `render_report_tab`

```python
def render_report_tab(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    risk_analyzer: RiskAnalyzerProtocol,
) -> None
```

- **Comportamento interno:**
  1. Consuma e mostra eventuale messaggio flash `report_flash_success`.
  2. Se `state.assessment_results` è vuoto, mostra `"Nessuna minaccia caricata."` e termina.
  3. **Barra azioni superiori (3 colonne):**
     - Pulsante `"Esegui Valutazione Automatica (LLM) su tutte le minacce"` → invoca `_run_batch_evaluation`.
     - Download `"Esporta Report JSON"` (`export_threats_to_json`, `risk_assessment_report.json`).
     - Download `"Esporta Report CSV"` (`export_threats_to_csv`, `risk_assessment_report.csv`).
  4. **Form di visualizzazione e override Human-in-the-Loop (`st.form("manual_override_form")`):**
     - Ordina i record per `risk_factor` decrescente.
     - Per ciascun `record`:
       - Calcola l'etichetta qualitativa tramite `get_risk_indicator(record.risk_factor)` e verifica `record.status == EvaluationStatus.ERROR`.
       - Renderizza un `st.expander` il cui titolo include minaccia, etichetta rischio, `Risk Factor` ed eventuale suffisso `" | Errore di valutazione LLM"`.
       - Se il record è in stato `ERROR`, mostra un box `st.error` con `record.error_message` (o messaggio generico se assente).
       - Colonna sinistra (`[7]`): asset coinvolti, misure totali, preventive, mitigative, `likelihood_reasoning` e `impact_reasoning`.
       - Colonna destra (`[3]`): due `st.number_input` (`1..5`) con chiavi `f"l_{record.id}"` e `f"i_{record.id}"`.
       - Quando il form viene inviato (`submitted`), per ogni record in cui `new_l_int != record.likelihood` o `new_i_int != record.impact`, invoca:
         ```python
         record.update_scores(
             likelihood=new_l_int,
             impact=new_i_int,
             status=EvaluationStatus.EVALUATED,
             clear_error=True,
         )
         ```
         garantendo il ricalcolo di `risk_factor`, il passaggio a `EVALUATED` e la pulizia di `error_message`.
     - Al termine del ciclo, se `submitted` è `True`, salva con `repository.save(state)`, chiama `clear_report_widget_keys(st.session_state)` per sincronizzare i widget al rerun, imposta `report_flash_success = "Modifiche salvate con successo."` e invoca `st.rerun()`.

---

### `ui/tab_assets.py` — Tab Inventario ed Estrazione Asset

#### Costante `_EXTRACTION_MODE_LABELS`

Mappa i due identificativi interni di strategia alle etichette leggibili nella UI:
- `"contextual"`: `"Estrazione Contestuale LLM (Consigliata - Multilingua)"`
- `"clustering"`: `"Pipeline Ibrida NLP (spaCy + K-Means)"`

#### `render_assets_tab`

```python
def render_assets_tab(
    state: SessionStateData,
    repository: SessionStoreProtocol,
    asset_extractor: AssetExtractionServiceProtocol,
) -> None
```

- **Comportamento interno:**
  1. Consuma e mostra eventuale `assets_flash_success`.
  2. Renderizza il selettore `st.radio` orizzontale (`key="asset_extraction_mode_selector"`) per scegliere tra `"contextual"` e `"clustering"`, inizializzato da `state.asset_extraction_mode` (fallback `"contextual"`). Ogni cambiamento viene salvato in `state.asset_extraction_mode` e persistito con `repository.save(state)`.
  3. **Barra azioni (4 colonne):**
     - **Estrazione (`"Estrai Asset dai Documenti di Sistema"`):**
       - Determina se `system_documents/` contiene file tramite `asset_extractor.list_documents()`. Se è vuota, passa `extra_text=state.general_context`; se contiene file, passa `extra_text=""` (evitando duplicazione, lasciando comunque `general_context` come contesto guida).
       - Invoca `asset_extractor.extract_assets_pipeline(extra_text=..., general_context=state.general_context, mode=selected_mode)`.
       - Se `res.described_assets` non è vuoto: fonde gli asset tramite `merge_extracted_assets(state.extracted_assets, res.described_assets)`, salva lo stato, imposta `assets_flash_success` con il totale individuato e `added_count`, e chiama `st.rerun()`.
       - Se non ci sono asset ma `res.failed_chunks > 0`, mostra `st.error` con `res.last_error`.
       - Se entrambi sono vuoti, mostra `st.warning`.
       - Cattura ogni eccezione residua loggandola e mostrandola con `st.error`.
     - **Export JSON/CSV:** visibili se `state.extracted_assets` non è vuoto (`export_assets_to_json` / `export_assets_to_csv`).
     - **Svuota Lista Asset:** visibile se `state.extracted_assets` non è vuoto; azzera `state.extracted_assets = []`, salva ed esegue `st.rerun()`.
  4. **Aggiunta manuale singolo asset:** due campi di input (`manual_new_asset_input`, `manual_new_asset_desc`) e pulsante `"Aggiungi Asset"`. Verifica l'unicità case-insensitive rispetto a `{a.name.lower() for a in state.extracted_assets}`; se la descrizione è omessa usa `"Aggiunto manualmente dall'analista."`, crea `ExtractedAssetRecord`, salva e fa `st.rerun()`.
  5. **Lista inventario ed eliminazione puntuale:** mostra il conteggio totale e per ogni asset alla posizione `idx` renderizza nome, descrizione e pulsante `"X"` (`key=f"del_asset_{idx}"`) che esegue `state.extracted_assets.pop(idx)`, salva ed esegue `st.rerun()`.

---

## Ciclo di Vita della Sincronizzazione UI ↔ Stato Persistito

```mermaid
sequenceDiagram
    participant User as Analista (Browser)
    participant Tab as ui/tab_*.py o ui/sidebar.py
    participant Helpers as ui/helpers.py
    participant Backend as Backend (Executor / Analyzer / Extractor)
    participant Repo as SessionRepository / ChatRepository

    User->>Tab: Azione UI (es. messaggio chat, batch, import, override)
    Tab->>Backend: Invoca operazione (process_message / evaluate / extract)
    Backend-->>Tab: Restituisce stato o record aggiornati
    Tab->>Helpers: clear_report_widget_keys(st.session_state)
    Helpers-->>Tab: Chiavi l_* e i_* rimosse
    Tab->>Repo: save(state) / save_chat(...)
    Repo-->>Tab: Scrittura atomica completata
    Tab->>User: st.rerun() e rendering aggiornato
```
