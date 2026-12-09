# 06 — Persistenza Atomica, Sicurezza I/O e Isolamento Workspace

Questo documento descrive il layer [`storage/`](../storage/file_utils.py) e l'architettura di isolamento multi-workspace su disco usata da `Risk_Analysis_Bot`, confrontandola con la modalità legacy a sessione singola o per `session_id`.

---

## Indice

1. [Panoramica del Layer `storage/`](#panoramica-del-layer-storage)
2. [Primitive di Sicurezza I/O (`storage/file_utils.py`)](#primitive-di-sicurezza-io-storagefile_utilspy)
3. [Persistenza Stato Sessione (`SessionRepository`)](#persistenza-stato-sessione-sessionrepository)
4. [Persistenza Cronologie Chat (`ChatRepository`)](#persistenza-cronologie-chat-chatrepository)
5. [Layout su Disco dei Workspace Isolati (`./workspaces/<workspace_id>/`)](#layout-su-disco-dei-workspace-isolati-workspacesworkspace_id)
6. [Modalità Legacy e Modalità `session_id`](#modalità-legacy-e-modalità-session_id)

---

## Panoramica del Layer `storage/`

Il layer di persistenza garantisce tre proprietà fondamentali per un'applicazione Streamlit multi-tab e multi-utente:

1. **Atomicità su disco:** nessuna scrittura parziale può corrompere i file JSON di sessione o delle chat in caso di crash o interruzione improvvisa (`NamedTemporaryFile` + `flush()` + `os.fsync()` + `os.replace()`).
2. **Thread-safety e assenza di deadlock:** ogni percorso file è protetto da un `threading.RLock` univoco legato al path reale canonico; le operazioni multi-file (come `rename_chat`) acquisiscono i lock in ordine lessicografico globale.
3. **Path Confinement e Sanitizzazione:** ogni identificativo fornito dall'utente (nome chat, `session_id`, `workspace_id`) viene sanitizzato e verificato tramite `os.path.realpath` e `os.path.commonpath` per impedire attacchi di *path traversal*.

| Modulo | Simboli Principali | Responsabilità |
| :--- | :--- | :--- |
| [`storage/file_utils.py`](../storage/file_utils.py) | `get_path_lock`, `strict_sanitize_name`, `sanitize_safe_name`, `ensure_safe_path`, `atomic_write_json` | Lock per-path, sanitizzazione nomi file, confinamento directory, scrittura JSON atomica |
| [`storage/session_repository.py`](../storage/session_repository.py) | `SessionRepository` | Salvataggio e caricamento validato di `SessionStateData` con quarantena file corrotti |
| [`storage/chat_repository.py`](../storage/chat_repository.py) | `ChatRepository` | CRUD completo delle conversazioni JSON (`list`, `load`, `save`, `create`, `delete`, `rename`) |
| [`ui/helpers.py`](../ui/helpers.py) | `sanitize_workspace_id`, `get_workspace_paths`, `save_workspace_rag_documents` | Risoluzione e confinamento dell'albero di directory per singolo workspace |

---

## Primitive di Sicurezza I/O (`storage/file_utils.py`)

### Variabili e Pattern di Modulo

- `_PATH_LOCKS_GUARD = threading.Lock()`: mutex globale che protegge esclusivamente la lookup/inserimento nel dizionario `_PATH_LOCKS`.
- `_PATH_LOCKS: Dict[str, threading.RLock] = {}`: registro dei lock rientranti associati al `realpath` dei file o delle directory.
- `_ILLEGAL_CHARS_RE = re.compile(r'[\\/*?:"<>|\x00-\x1f]')`: caratteri illegali sui filesystem Windows/Linux e caratteri di controllo ASCII.
- `_DOT_RUNS_RE = re.compile(r"\.{2,}")`: sequenze di due o più punti consecutivi (es. `..`), rimosse per prevenire traversal.

### `get_path_lock`

```python
def get_path_lock(filepath: str) -> threading.RLock
```

- **Parametri:** `filepath` — percorso relativo o assoluto del file o della directory da proteggere.
- **Valore di ritorno:** istanza condivisa di `threading.RLock`.
- **Comportamento interno:** normalizza il percorso con `key = os.path.realpath(filepath)` in modo che percorsi relativi equivalenti o symlink puntino allo stesso lock. Sotto `_PATH_LOCKS_GUARD`, restituisce il lock esistente o ne crea uno nuovo. Essendo un `RLock`, lo stesso thread può acquisirlo più volte in modo annidato (ad esempio `SessionRepository.load` o `ChatRepository.create_chat` che chiama `save_chat` -> `atomic_write_json`).

### `strict_sanitize_name`

```python
def strict_sanitize_name(
    name: str,
    max_length: int = 100,
) -> Optional[str]
```

- **Parametri:**
  - `name`: stringa grezza fornita dall'utente.
  - `max_length`: lunghezza massima consentita dopo la pulizia (default `100`).
- **Valore di ritorno:** stringa sanitizzata pronta per essere usata come componente di nome file, oppure `None` se dopo la pulizia non resta alcun carattere valido.
- **Comportamento interno:**
  1. Rimuove tutti i caratteri corrispondenti a `_ILLEGAL_CHARS_RE`.
  2. Rimuove le sequenze di punti `_DOT_RUNS_RE` (`..`, `...`, ecc.).
  3. Esegue `.strip(" .")` per eliminare spazi e punti iniziali/finali (problematici su Windows).
  4. Se `max_length > 0` e la stringa supera `max_length`, tronca a `max_length` e riesegue `.strip(" .")`.
  5. Restituisce `cleaned or None`.

### `sanitize_safe_name`

```python
def sanitize_safe_name(
    name: str,
    fallback_prefix: str = "chat",
    max_length: int = 100,
) -> str
```

- **Parametri:** `name`, `fallback_prefix` (default `"chat"`), `max_length` (default `100`).
- **Valore di ritorno:** stringa non vuota garantita.
- **Comportamento interno:** delega a `strict_sanitize_name(name, max_length=max_length)`; se quest'ultima restituisce `None`, genera automaticamente un nome di fallback temporale nel formato `f"{fallback_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"`.

### `ensure_safe_path`

```python
def ensure_safe_path(base_dir: str, candidate_path: str) -> str
```

- **Parametri:** `base_dir` (directory radice consentita), `candidate_path` (percorso candidato da validare).
- **Valore di ritorno:** percorso canonico reale (`real_target`) confermato strettamente interno a `base_dir`.
- **Comportamento interno e gestione errori:**
  1. Calcola `real_base = os.path.realpath(base_dir)` e `real_target = os.path.realpath(candidate_path)`.
  2. Invoca `os.path.commonpath([real_base, real_target])`. Se `commonpath` solleva `ValueError` (es. unità diverse su Windows), converte e rilancia `ValueError(f"Unsafe path outside base directory: {candidate_path}")`.
  3. Verifica che `common == real_base` e che `real_target != real_base` (impedendo anche di sovrascrivere o eliminare la directory radice stessa); in caso contrario solleva `ValueError`.

### `atomic_write_json`

```python
def atomic_write_json(filepath: str, data: Any, indent: int = 2) -> None
```

- **Parametri:** `filepath` (destinazione finale), `data` (struttura serializzabile in JSON), `indent` (indentazione JSON, default `2`).
- **Comportamento interno:**
  1. Acquisisce `get_path_lock(filepath)` e calcola `abs_path = os.path.abspath(filepath)` e `parent_dir = os.path.dirname(abs_path) or "."`.
  2. Garantisce la creazione della directory padre con `os.makedirs(parent_dir, exist_ok=True)`.
  3. Apre un file temporaneo **nella stessa directory** (`dir=parent_dir`) tramite `tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent_dir, prefix=".tmp_", suffix=".json", delete=False)`. Crearlo nella stessa directory garantisce che il rename successivo avvenga sullo stesso filesystem.
  4. Serializza `data` con `json.dump(data, tmp_file, indent=indent, ensure_ascii=False)`, chiama `tmp_file.flush()` e forza il trasferimento su disco fisico con `os.fsync(tmp_file.fileno())`.
  5. Esegue lo swap atomico `os.replace(tmp_path, abs_path)`.
- **Gestione errori:** in caso di eccezione, registra il traceback con `logger.exception(...)`, tenta di rimuovere l'eventuale file temporaneo residuo (`os.remove(tmp_path)`, gestendo eventuali `OSError` con un warning) e rilancia l'eccezione originale.

```mermaid
sequenceDiagram
    participant Caller as "Chiamante (Repo)"
    participant Lock as "get_path_lock(filepath)"
    participant Tmp as "NamedTemporaryFile (.tmp_*.json)"
    participant FS as "Filesystem (abs_path)"

    Caller->>Lock: "Acquisisce RLock su realpath"
    Lock->>Tmp: "json.dump(..., ensure_ascii=False)"
    Tmp->>Tmp: "flush() + os.fsync(fd)"
    Tmp->>FS: "os.replace(tmp_path, abs_path)"
    Note over Tmp,FS: "In caso di errore: remove(tmp_path) e reraise"
    Lock-->>Caller: "Rilascia RLock"
```

---

## Persistenza Stato Sessione (`SessionRepository`)

Implementato in [`storage/session_repository.py`](../storage/session_repository.py), gestisce la serializzazione e il ripristino di `SessionStateData` ([`models.py`](../models.py)).

### `__init__`

```python
def __init__(
    self,
    filepath: str = SESSION_FILE,
    session_id: Optional[str] = None,
    sessions_dir: Optional[str] = None,
) -> None
```

Supporta due modalità di risoluzione del percorso:
- **Modalità percorso diretto (`session_id is None`):** usa direttamente `self.filepath = filepath` (default `config.SESSION_FILE`, ossia `"session_backup.json"`). È la modalità usata da `app.py` nei workspace isolati, passando `filepath=ws_paths["session_file"]`.
- **Modalità multi-sessione tramite `session_id`:** risolve `base_sessions_dir = sessions_dir or getattr(config, "SESSIONS_DIR", "./sessions")`, sanitizza `session_id` con `sanitize_safe_name(session_id, fallback_prefix="session")`, costruisce `<base_sessions_dir>/<safe_session_id>/session.json` e lo valida con `ensure_safe_path(base_sessions_dir, candidate)`. Imposta `self.session_id = safe_session_id`.

### `save`

```python
def save(self, state: SessionStateData) -> None
```

Serializza l'intero stato Pydantic (`state.model_dump()`) e lo salva tramite `atomic_write_json(self.filepath, state.model_dump(), indent=4)`.

### `load`

```python
def load(self, default_context: str = "") -> SessionStateData
```

- **Parametri:** `default_context` — testo iniziale assegnato a `general_context` quando non esiste un file di sessione valido (default `""`).
- **Valore di ritorno:** istanza validata di `SessionStateData`.
- **Comportamento interno e gestione file corrotti:**
  1. Acquisisce `with get_path_lock(self.filepath):`.
  2. Se `os.path.exists(self.filepath)` è `True`, apre il file in UTF-8, esegue `json.load(f)` e valida la struttura tramite `SessionStateData.model_validate(data)`.
  3. **Quarantena automatica (`.corrupt`):** se `json.load`, l'apertura o la validazione Pydantic sollevano un'eccezione, registra un `logger.warning`, costruisce `corrupt_path = f"{self.filepath}.corrupt"` e tenta `os.replace(self.filepath, corrupt_path)` (gestendo eventuali `OSError` durante lo spostamento con un ulteriore warning). Questo evita che un file corrotto continui a bloccare i successivi avvii dell'applicazione, conservandolo comunque per eventuale diagnostica.
  4. Se il file non esiste o è stato messo in quarantena, restituisce uno stato pulito `SessionStateData(general_context=default_context)`.

---

## Persistenza Cronologie Chat (`ChatRepository`)

Implementato in [`storage/chat_repository.py`](../storage/chat_repository.py), gestisce i file `.json` delle singole conversazioni in una directory dedicata.

### `__init__`

```python
def __init__(
    self,
    chats_dir: str = CHATS_DIR,
    session_id: Optional[str] = None,
) -> None
```

- Se `session_id is None` (usato anche da `app.py` con `chats_dir=ws_paths["chats_dir"]`), imposta `self.chats_dir = chats_dir`.
- Se `session_id` è fornito, lo sanitizza con `sanitize_safe_name(session_id, fallback_prefix="session")`, costruisce `os.path.join(chats_dir, safe_session_id)` e verifica il path confinement tramite `ensure_safe_path(chats_dir, candidate_dir)`.
- Garantisce in ogni caso la creazione della directory tramite `os.makedirs(self.chats_dir, exist_ok=True)`.

### Helper Interni: `_sanitize_filename` e `_get_path`

- **`_sanitize_filename(self, name: str) -> str`**: delega a `sanitize_safe_name(name, fallback_prefix="chat")`.
- **`_get_path(self, name: str) -> str`**: sanitizza `name`, aggiunge l'estensione `.json` se assente, costruisce `os.path.join(self.chats_dir, sanitized)` e applica `ensure_safe_path(self.chats_dir, candidate)`.

### `list_chats`

```python
def list_chats(self) -> List[str]
```

- Se `self.chats_dir` non esiste, restituisce `[]`.
- Scansiona `os.listdir(self.chats_dir)` includendo solo i file regolari che terminano con `.json` ed escludendo eventuali file temporanei `.tmp_*`.
- Legge `os.path.getmtime(full_path)` (ignorando file che dovessero sollevare `OSError` durante la scansione concorrente), ordina per timestamp decrescente (dalla chat più recente alla più vecchia) e restituisce i nomi privi di estensione `.json`.

### `load_chat`

```python
def load_chat(self, name: str) -> List[Dict[str, str]]
```

- Risolve `filepath = self._get_path(name)` e acquisisce `get_path_lock(filepath)`.
- Se il file non esiste, restituisce `[]`.
- Legge il JSON in UTF-8 supportando due formati:
  - **Formato standard:** lista diretta di dizionari (`[{"role": ..., "content": ...}, ...]`).
  - **Formato legacy:** dizionario `{"messages": [...]}` da cui estrae `data.get("messages", [])`.
- In caso di errore di I/O o parsing, registra un `logger.warning` e restituisce `[]`.

### `save_chat`

```python
def save_chat(self, name: str, messages: List[Dict[str, str]]) -> None
```

Risolve `filepath = self._get_path(name)` e salva `messages` con `atomic_write_json(filepath, messages, indent=2)`. Eventuali eccezioni vengono loggate tramite `logger.error` senza propagarsi alla UI.

### `create_chat`

```python
def create_chat(self, custom_name: Optional[str] = None) -> str
```

- Determina `base_name`: se `custom_name` è non vuoto usa `self._sanitize_filename(custom_name.strip())`; altrimenti genera `f"Chat_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"`.
- Acquisisce il lock sulla directory `get_path_lock(self.chats_dir)` per rendere atomica la ricerca di un nome libero e la creazione iniziale:
  - Se `_get_path(final_name)` esiste già, prova progressivamente `f"{base_name}_1"`, `f"{base_name}_2"`, ecc.
  - Scrive la lista vuota `[]` tramite `self.save_chat(final_name, [])` e restituisce `final_name`.

### `delete_chat`

```python
def delete_chat(self, name: str) -> bool
```

Risolve `filepath = self._get_path(name)` e sotto `get_path_lock(filepath)`, se il file esiste, lo rimuove con `os.remove(filepath)` restituendo `True`. Se il file non esiste o `os.remove` fallisce (loggato con `logger.error`), restituisce `False`.

### `rename_chat`

```python
def rename_chat(self, old_name: str, new_name: str) -> Tuple[bool, str]
```

- **Parametri:** `old_name` (nome attuale della chat), `new_name` (nuovo nome proposto dall'utente).
- **Valore di ritorno:** tupla `(successo: bool, nome_finale_o_errore: str)`.
- **Comportamento interno e prevenzione deadlock:**
  1. Sanitizza `new_name` con `strict_sanitize_name(new_name)`. A differenza di `create_chat`, una stringa composta solo da caratteri illegali o vuota viene rifiutata (`(False, "Il nuovo nome non è valido o contiene solo caratteri non ammessi.")`) anziché generare un timestamp automatico.
  2. Calcola `old_path = self._get_path(old_name)` e `new_path = self._get_path(clean_new)`.
  3. **Ordinamento lock anti-deadlock:** costruisce `lock_paths = sorted({os.path.abspath(old_path), os.path.abspath(new_path)})`, quindi acquisisce `first_lock = get_path_lock(lock_paths[0])` e, se i due percorsi sono distinti, `second_lock = get_path_lock(lock_paths[1])`. Acquisire sempre i lock in ordine lessicografico globale garantisce l'assenza di deadlock anche se due thread rinominano contemporaneamente `A -> B` e `B -> A`.
  4. Nel blocco protetto (con rilascio garantito di `second_lock` in `finally`):
     - Se `old_path` non esiste -> `(False, f"La chat '{old_name}' non esiste.")`.
     - Se `os.path.abspath(old_path) == os.path.abspath(new_path)` -> no-op, restituisce `(True, clean_new)`.
     - Se `new_path` esiste già -> `(False, f"Esiste già una chat con il nome '{clean_new}'.")`.
     - Esegue `os.replace(old_path, new_path)` e restituisce `(True, clean_new)` (oppure `(False, ...)` in caso di eccezione).

---

## Layout su Disco dei Workspace Isolati (`./workspaces/<workspace_id>/`)

L'isolamento multi-workspace è orchestrato da [`app.py`](../app.py) in combinazione con le funzioni pure-Python definite in [`ui/helpers.py`](../ui/helpers.py).

### Validazione e Risoluzione Percorsi (`ui/helpers.py`)

#### `sanitize_workspace_id`

```python
def sanitize_workspace_id(raw_id: Optional[str]) -> Optional[str]
```

- Rimuove gli spazi esterni e qualsiasi carattere che non corrisponda a `[A-Za-z0-9_-]`.
- Accetta l'identificativo solo se la lunghezza risultante è compresa tra `_MIN_WORKSPACE_ID_LEN = 3` e `_MAX_WORKSPACE_ID_LEN = 64`; in caso contrario restituisce `None`.

#### `get_workspace_paths`

```python
def get_workspace_paths(
    workspace_id: str,
    base_workspaces_dir: str = "./workspaces",
) -> Dict[str, str]
```

1. Valida `workspace_id` tramite `sanitize_workspace_id(workspace_id)`; se invalido solleva `ValueError("Invalid workspace_id.")`.
2. Risolve `base_real = os.path.realpath(base_workspaces_dir)` e `root_real = os.path.realpath(os.path.join(base_real, safe_ws))`.
3. Verifica con `os.path.commonpath([base_real, root_real]) == base_real` e `root_real != base_real` (altrimenti solleva `ValueError("Unsafe workspace path.")`).
4. Restituisce la mappa canonica dei 6 percorsi del workspace:

| Chiave Restituita | Percorso Relativo nel Workspace | Gestore / Servizio Associato |
| :--- | :--- | :--- |
| `"root"` | `./workspaces/<workspace_id>/` | Directory radice isolata del workspace |
| `"session_file"` | `./workspaces/<workspace_id>/session.json` | `SessionRepository(filepath=ws_paths["session_file"])` |
| `"chats_dir"` | `./workspaces/<workspace_id>/chats/` | `ChatRepository(chats_dir=ws_paths["chats_dir"])` |
| `"system_documents_dir"` | `./workspaces/<workspace_id>/system_documents/` | `AssetExtractor(docs_dir=ws_paths["system_documents_dir"])` (`SystemDocumentStore`) |
| `"rag_documents_dir"` | `./workspaces/<workspace_id>/documents_rag/` | `save_workspace_rag_documents(...)` e `RAGEngine(core_kb_dir=ws_paths["rag_documents_dir"])` |
| `"chroma_dir"` | `./workspaces/<workspace_id>/chroma_db/` | `RAGEngine(persist_dir=ws_paths["chroma_dir"])` |

### Albero delle Directory su Disco

```text
./workspaces/
└── <workspace_id>/                 # es. ws-a1b2c3d4 o identificativo personalizzato (?workspace=<id>)
    ├── session.json                # Stato SessionStateData (minacce, asset, regole, iterazioni, bot_state)
    ├── session.json.corrupt        # Creato solo se session.json precedente risulta corrotto al caricamento
    ├── chats/                      # Cronologie conversazionali per singola chat
    │   ├── Chat_1.json
    │   └── ...
    ├── system_documents/           # File .txt/.md caricati per l'estrazione degli asset
    │   └── ...
    ├── documents_rag/              # File .txt/.md caricati per la Knowledge Base RAG del workspace
    │   └── ...
    └── chroma_db/                  # Indice vettoriale ChromaDB persistente del workspace
        └── ...
```

### Flusso di Isolamento tra `app.py`, Repository e Servizi Core

```mermaid
flowchart TD
    QP["Query Param '?workspace=ID' o fallback 'ws-HEX'"] --> SAN["sanitize_workspace_id"]
    SAN --> GWP["get_workspace_paths(workspace_id, WORKSPACES_DIR)"]
    GWP --> SF["SessionRepository(filepath=session_file)"]
    GWP --> CD["ChatRepository(chats_dir=chats_dir)"]
    GWP --> SD["AssetExtractor(docs_dir=system_documents_dir)"]
    GWP --> RAG["RAGEngine(persist_dir=chroma_dir, core_kb_dir=rag_documents_dir)"]
```

> **Nota sui file RAG di workspace:** quando l'utente carica documenti RAG dalla sidebar, `ui/sidebar.py` li salva nella cartella `ws_paths["rag_documents_dir"]` tramite `save_workspace_rag_documents(rag_docs_dir, text_sources)` (con verifica `os.path.realpath` + `os.path.commonpath` e supporto `.txt`/`.md`) e li indicizza immediatamente nel `RAGEngine` isolato tramite `add_documents_from_texts`.

---

## Modalità Legacy e Modalità `session_id`

Oltre all'albero `./workspaces/<workspace_id>/` introdotto per l'entrypoint `app.py`, i moduli di configurazione e storage mantengono la piena retrocompatibilità con due modalità alternative (utilizzate anche nei test unitari o in integrazioni programmatiche):

1. **Modalità Legacy (directory globali di `config.py`):**
   - `SESSION_FILE` (`session_backup.json` nella directory di lavoro) tramite `SessionRepository()` senza argomenti.
   - `CHATS_DIR` (`./chats`) tramite `ChatRepository()` senza argomenti.
   - `ASSET_DOCS_DIR` (`./system_documents`) tramite `AssetExtractor()` / `SystemDocumentStore`.
   - `CORE_KB_DIR` (`./base_rag_documents`, con alias `BASE_RAG_DIR` / `CORE_KB_DIR`) e `CHROMA_PERSIST_DIR` (`./chroma_db`) per `RAGEngine`.
2. **Modalità Tenant/Sessione tramite `session_id`:**
   - `SessionRepository(session_id="...", sessions_dir="./sessions")` salva lo stato in `./sessions/<safe_session_id>/session.json`.
   - `ChatRepository(chats_dir="./chats", session_id="...")` salva le chat in `./chats/<safe_session_id>/`.
   - `SystemDocumentStore(docs_dir="./system_documents", workspace_id="...")` salva i documenti in `./system_documents/<sanitized_ws>/`.
   - Tutti i percorsi derivati da `session_id` o `workspace_id` applicano sanitizzazione e confinamento tramite `ensure_safe_path` o `os.path.commonpath`.
