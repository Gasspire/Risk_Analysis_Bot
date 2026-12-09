# Motore RAG e Gestione Vector Store ChromaDB (`core/rag_engine.py`)

Questo documento descrive il funzionamento completo di `RAGEngine` ([`core/rag_engine.py`](../core/rag_engine.py)), il componente responsabile dell'indicizzazione incrementale su ChromaDB, del calcolo deterministico degli ID dei chunk, dell'isolamento tramite `scope` e `workspace_id`, e del recupero semantico filtrato per soglia di rilevanza.

**Riferimenti correlati:**
- Configurazione embedding, directory e soglia RAG: [`01_config_models_prompts.md`](./01_config_models_prompts.md) ([`config.py`](../config.py))
- Utilizzo nel Risk Assessment: [`02_llm_chains_and_risk_analyzer.md`](./02_llm_chains_and_risk_analyzer.md) ([`core/risk_analyzer.py`](../core/risk_analyzer.py))
- Bootstrap per workspace e upload da sidebar: [`app.py`](../app.py), [`ui/sidebar.py`](../ui/sidebar.py), [`ui/helpers.py`](../ui/helpers.py), [`llm_handler/handlers/rag_info.py`](../llm_handler/handlers/rag_info.py)

---

## 1. Architettura e Gestione dei Documenti RAG (Domain-Agnostic)

`RAGEngine` è completamente disaccoppiato da Streamlit e da qualsiasi framework di interfaccia grafica. È progettato per indicizzare e interrogare qualsiasi corpus testuale in formato `.txt` o `.md` fornito dall'utente (ad esempio policy di sicurezza, standard normativi, procedure operative, manuali tecnici o linee guida di dominio), senza imporre una Knowledge Base predefinita legata a uno specifico settore.

### Percorsi in `app.py` vs Default di Fallback (`CORE_KB_DIR` / `BASE_RAG_DIR`)

Il collegamento tra configurazione globale, workspace isolati e `RAGEngine` avviene su due livelli:

1. **Default di fallback in [`config.py`](../config.py):**
   - `Settings.core_kb_dir` ha valore predefinito `"./base_rag_documents"` ed è associato a `validation_alias=AliasChoices("BASE_RAG_DIR", "CORE_KB_DIR")` (esportato anche come costante `CORE_KB_DIR`).
   - `Settings.chroma_persist_dir` ha valore predefinito `"./chroma_db"` (`CHROMA_PERSIST_DIR`).
   - Questi default entrano in gioco quando `RAGEngine()` viene istanziato senza passare esplicitamente `persist_dir` e `core_kb_dir` (ad esempio in esecuzioni standalone, script CLI o test unitari).
2. **Isolamento per workspace in [`app.py`](../app.py):**
   - La funzione cachata `get_workspace_services(_chain_factory, ws_id)` calcola `ws_paths = get_workspace_paths(ws_id, ...)` (definita in [`ui/helpers.py`](../ui/helpers.py)) e istanzia `RAGEngine` passando esplicitamente:
     - `persist_dir=ws_paths["chroma_dir"]` (`./workspaces/<workspace_id>/chroma_db`)
     - `core_kb_dir=ws_paths["rag_documents_dir"]` (`./workspaces/<workspace_id>/documents_rag`)
   - Quando l'utente carica nuovi file `.txt` o `.md` dalla sidebar ([`ui/sidebar.py`](../ui/sidebar.py)) e clicca `"Aggiorna Contesto RAG"`, la UI:
     1. Decodifica i byte con `decode_uploaded_text(...)` e chiama `rag_engine.add_documents_from_texts(text_sources)` per indicizzare immediatamente i chunk nel vector store del workspace.
     2. Salva una copia su disco dei file nella cartella `ws_paths["rag_documents_dir"]` tramite `save_workspace_rag_documents(...)`, garantendo che un eventuale reset o ricreazione di `chroma_db` possa re-indicizzare automaticamente i documenti presenti nella directory del workspace alla prima chiamata a `get_vectorstore()`.

---

## 2. Isolamento Logico tramite `scope` e `workspace_id`

Oltre all'isolamento fisico su directory separate gestito da `app.py`, `RAGEngine` supporta l'isolamento multi-tenant logico all'interno di una stessa collezione ChromaDB attraverso i metadati `scope` e `workspace_id` associati a ciascun `Document`:

| Provenienza / Parametro `workspace_id` | Valore metadato `scope` | Valore metadato `workspace_id` | Visibilità nei filtri di ricerca |
| :--- | :--- | :--- | :--- |
| Documenti caricati da `core_kb_dir` (`_load_core_kb_documents`, `_load_files_resilient`) | `"core"` | `"__core__"` | Sempre visibili quando `workspace_id` è `None` oppure tramite `$or` con qualunque `workspace_id` |
| `add_documents_from_texts(..., workspace_id=None)` | `"core"` | `"__core__"` | Visibili a tutte le query (globale nella collezione) |
| `add_documents_from_texts(..., workspace_id="<id>")` | `"workspace"` | `"<id>"` | Visibili alle query con `workspace_id=None` o `workspace_id="<id>"`, isolati rispetto ad altri workspace |

Quando `retrieve_context(...)` o `list_sources(...)` ricevono un `workspace_id` non vuoto, costruiscono il filtro Chroma:

```python
{"$or": [{"workspace_id": "__core__"}, {"workspace_id": workspace_id}]}
```

In questo modo le interrogazioni di uno specifico workspace possono attingere sia ai documenti comuni `"__core__"` sia ai documenti privati di quel `workspace_id`, escludendo quelli appartenenti ad altri workspace. Quando `workspace_id` è `None`, non viene applicato alcun filtro `where` (comportamento utilizzato anche nei workspace fisicamente isolati di `app.py`).

---

## 3. Reference Completo di `RAGEngine`

### 3.1 Costruttore `__init__`

```python
class RAGEngine:
    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
        core_kb_dir: str = CORE_KB_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        base_url: str = BASE_URL,
        score_threshold: Optional[float] = RAG_SCORE_THRESHOLD,
        request_timeout: float = LLM_REQUEST_TIMEOUT,
    ) -> None
```

- **Parametri:**
  - `persist_dir`: directory di persistenza di ChromaDB (default `config.CHROMA_PERSIST_DIR`).
  - `core_kb_dir`: directory dei documenti `.txt`/`.md` da auto-indicizzare se la collezione risulta vuota (default `config.CORE_KB_DIR`, ovvero `./base_rag_documents` se non sovrascritto da `BASE_RAG_DIR`/`CORE_KB_DIR` o da `app.py`).
  - `embedding_model`: nome del modello di embedding Ollama (default `config.EMBEDDING_MODEL`, es. `nomic-embed-text`).
  - `base_url`: URL base del server Ollama (default `config.BASE_URL`).
  - `score_threshold`: soglia minima di rilevanza nell'intervallo `0.0`–`1.0` per filtrare i chunk recuperati (default `config.RAG_SCORE_THRESHOLD`, ovvero `0.35`; `None` disabilita il filtro a soglia).
  - `request_timeout`: timeout HTTP in secondi per il client `OllamaEmbeddings` (default `config.LLM_REQUEST_TIMEOUT`).
- **Stato interno:**
  - Istanzia `self.embeddings = OllamaEmbeddings(model=embedding_model, base_url=base_url, client_kwargs={"timeout": request_timeout})`.
  - Imposta `self._vectorstore: Optional[Chroma] = None` (lazy initialization).
  - Crea `self._lock = threading.RLock()` per rendere thread-safe inizializzazione, indicizzazione, query, listing e reset anche in presenza di esecuzione parallela (`ThreadPoolExecutor` in `RiskAnalyzer`).

---

### 3.2 `_compute_chunk_id`

```python
@staticmethod
def _compute_chunk_id(
    source: str,
    chunk_index: int,
    content: str,
    workspace_id: Optional[str] = None,
) -> str
```

- **Parametri:** `source` (nome/percorso sorgente), `chunk_index` (indice intero del chunk dentro il documento), `content` (testo del chunk), `workspace_id` (opzionale).
- **Valore di ritorno:** digest esadecimale SHA-256 (64 caratteri).
- **Logica:**
  1. Estrae il solo nome file tramite `os.path.basename(source.strip())`, usando `"unknown"` se vuoto o mancante.
  2. Normalizza `effective_workspace_id = workspace_id or "__core__"`.
  3. Compone il payload `f"{effective_workspace_id}::{clean_source}::{chunk_index}::{content.strip()}"` e ne calcola `hashlib.sha256(payload.encode("utf-8")).hexdigest()`.
- **Invariante:** garantisce ID deterministici e univoci per `(workspace_id, source, chunk_index, content)`, abilitando l'idempotenza degli inserimenti ed evitando collisioni tra workspace diversi con file omonimi.

---

### 3.3 `_split_documents_with_indices`

```python
@staticmethod
def _split_documents_with_indices(docs: List[Document]) -> List[Document]
```

- **Parametri:** `docs` — lista di `langchain_core.documents.Document`.
- **Valore di ritorno:** lista piatta di chunk `Document` ciascuno arricchito con `metadata["chunk_index"]`.
- **Logica:**
  1. Istanzia `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
  2. Splitta ciascun `doc` singolarmente (`text_splitter.split_documents([doc])`) invece di passare l'intera lista in blocco, così da numerare `chunk_index` a partire da `0` per ogni singolo documento sorgente.
  3. Copia i metadati del chunk (`dict(split.metadata)`) e assegna `split.metadata["chunk_index"] = idx`.

---

### 3.4 `_add_splits_idempotent`

```python
def _add_splits_idempotent(
    self, vectorstore: Chroma, splits: List[Document]
) -> int
```

- **Parametri:** `vectorstore` (istanza `Chroma`), `splits` (lista di `Document` già splittati).
- **Valore di ritorno:** numero intero di chunk effettivamente passati a `vectorstore.add_documents(...)` dopo la deduplicazione intra-batch.
- **Logica passo-passo:**
  1. Se `splits` è vuota, ritorna `0`.
  2. Per ogni `split`:
     - Normalizza `clean_source` estraendo `os.path.basename` di `metadata.get("source")` (fallback `"unknown"`).
     - Legge `chunk_index` da `split.metadata["chunk_index"]` se presente; in caso contrario mantiene un contatore incrementale locale `source_counters[clean_source]` (supporto anche a chunk non prodotti da `_split_documents_with_indices`).
     - Estrae `ws_id = str(split.metadata.get("workspace_id") or "__core__")`.
     - Calcola `chunk_id = self._compute_chunk_id(source=clean_source, chunk_index=chunk_index, content=split.page_content, workspace_id=ws_id)`.
     - Se `chunk_id` è già presente in `seen_ids`, salta il duplicato.
  3. Se `unique_splits` non è vuota, invoca `vectorstore.add_documents(documents=unique_splits, ids=unique_ids)`.
  4. Ritorna `len(unique_splits)`.

---

### 3.5 `_is_collection_empty`

```python
def _is_collection_empty(self, vectorstore: Chroma) -> bool
```

- **Valore di ritorno:** `True` se la collezione è vuota, `False` altrimenti.
- **Logica e compatibilità con mock:**
  1. Accede a `collection = getattr(vectorstore, "_collection", None)` e, se espone `.count()`, interroga `count = collection.count()`.
  2. Verifica rigorosamente `isinstance(count, int) and not isinstance(count, bool)` (escludendo `bool` e oggetti `MagicMock` nei test) e in tal caso ritorna `count == 0`.
  3. In caso di eccezione o se il conteggio non è un intero valido, ripiega sul controllo del filesystem: `not (os.path.exists(self.persist_dir) and os.listdir(self.persist_dir))`.

---

### 3.6 `_read_text_with_fallback` e `_load_files_resilient`

```python
@staticmethod
def _read_text_with_fallback(file_path: str) -> Optional[str]
```

- Tenta di leggere `file_path` provando in ordine gli encoding `"utf-8-sig"` e `"cp1252"`.
- Su `UnicodeDecodeError` passa all'encoding successivo; se entrambi falliscono, logga un warning e restituisce `None`.
- Su `OSError` logga un warning e restituisce `None`.

```python
def _load_files_resilient(self, extension: str) -> List[Document]
```

- Esegue `os.walk(self.core_kb_dir)` ordinando i nomi file (`sorted(files)`) e filtrando quelli che terminano con `extension` (case-insensitive).
- Legge ciascun file tramite `_read_text_with_fallback(file_path)`; se il contenuto è non nullo e non composto solo da spazi (`content.strip()`), costruisce un `Document` con:
  - `metadata={"source": filename, "scope": "core", "workspace_id": "__core__"}`.
- Garantisce che un singolo file con encoding non UTF-8 o illeggibile non interrompa l'indicizzazione degli altri file nella stessa directory.

---

### 3.7 `_load_core_kb_documents`

```python
def _load_core_kb_documents(self) -> List[Document]
```

- **Valore di ritorno:** lista di `Document` caricati da `self.core_kb_dir`.
- **Logica:**
  1. Itera sulle coppie `(pattern, ext)` per `("**/*.txt", ".txt")` e `("**/*.md", ".md")`.
  2. Tenta il caricamento batch tramite `DirectoryLoader(self.core_kb_dir, glob=pattern, loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})`.
  3. Normalizza i metadati di ciascun `Document` estratto: `source` ridotto al solo basename (`os.path.basename` o `"unknown"`), `scope="core"` e `workspace_id="__core__"`.
  4. **Fallback resiliente:** se `DirectoryLoader.load()` solleva un'eccezione (ad es. per un file con encoding `cp1252` o corrotto), logga l'errore e delega a `self._load_files_resilient(ext)` per recuperare tutti i file leggibili con quella estensione.

---

### 3.8 `_delete_existing_source_chunks`

```python
@staticmethod
def _delete_existing_source_chunks(
    vectorstore: Chroma, source_name: str, workspace_id: str
) -> None
```

- **Scopo:** evitare che, in caso di re-upload di un file con lo stesso `source_name` ma contenuto modificato (o più corto rispetto alla versione precedente), rimangano chunk "fantasma" obsoleti nel vector store.
- **Logica:**
  1. Verifica `hasattr(vectorstore, "delete")`; se assente, termina silenziosamente.
  2. Costruisce il filtro composto `{"$and": [{"source": source_name}, {"workspace_id": workspace_id}]}` per non toccare file omonimi di altri workspace.
  3. Esegue `vectorstore.delete(where=where_filter)`, catturando eventuali eccezioni con `logger.debug(...)` (ad es. se la sorgente non era ancora presente o in implementazioni mock).

---

### 3.9 `get_vectorstore`

```python
def get_vectorstore(self) -> Chroma
```

- **Valore di ritorno:** istanza singleton (per istanza `RAGEngine`) di `Chroma`.
- **Logica thread-safe (sotto `self._lock`):**
  1. Se `self._vectorstore is not None`, restituisce immediatamente l'istanza in cache.
  2. Istanzia `Chroma(persist_directory=self.persist_dir, embedding_function=self.embeddings, collection_metadata={"hnsw:space": "cosine"})`. Se il wrapper `Chroma` (es. in mock/versioni diverse) solleva `TypeError` per `collection_metadata`, ripiega sulla chiamata senza `collection_metadata`.
  3. Salva `self._vectorstore = vectorstore`.
  4. **Auto-indicizzazione iniziale:** se `_is_collection_empty(vectorstore)` è `True` e `self.core_kb_dir` esiste e non è vuota (`os.path.exists(...) and os.listdir(...)`), carica i documenti con `_load_core_kb_documents()`, li splitta con `_split_documents_with_indices(docs)` e li inserisce in modo idempotente tramite `_add_splits_idempotent(vectorstore, splits)`. Eventuali eccezioni in questa fase vengono loggate senza far fallire l'inizializzazione.

---

### 3.10 `add_documents_from_texts`

```python
def add_documents_from_texts(
    self,
    text_sources: List[Dict[str, str]],
    workspace_id: Optional[str] = None,
) -> int
```

- **Parametri:**
  - `text_sources`: lista di dizionari nel formato `{"content": str, "source_name": str}`.
  - `workspace_id`: identificativo opzionale del workspace; se valorizzato, marca `scope="workspace"` e `workspace_id=workspace_id`, altrimenti `scope="core"` e `workspace_id="__core__"`.
- **Valore di ritorno:** numero di chunk inseriti (`int`), oppure `0` se non ci sono testi validi o in caso di errore.
- **Logica passo-passo:**
  1. Converte ogni voce con `content` non vuoto in un `Document` con metadati `{"source": source_name, "scope": scope, "workspace_id": effective_workspace_id}` e raccoglie `source_name` nel set `sources_to_clean`.
  2. Sotto `self._lock`, ottiene `vectorstore = self.get_vectorstore()`.
  3. Per ogni `source_name` in `sources_to_clean`, chiama `_delete_existing_source_chunks(vectorstore, source_name, effective_workspace_id)` per rimuovere eventuali versioni precedenti della stessa fonte nello stesso `workspace_id`.
  4. Splitta `new_docs` con `_split_documents_with_indices` e inserisce i chunk con `_add_splits_idempotent`.
  5. Eventuali eccezioni vengono loggate e restituiscono `0`.
- **Chiamanti:** `ui/sidebar.py` (pulsante `"Aggiorna Contesto RAG"`).

---

### 3.11 `retrieve_context`

```python
def retrieve_context(
    self,
    query: str,
    k: int = 3,
    score_threshold: Optional[float] = None,
    include_sources: bool = True,
    workspace_id: Optional[str] = None,
) -> str
```

- **Parametri:**
  - `query`: testo della query semantica.
  - `k`: numero massimo di chunk da recuperare (default `3`; `RiskAnalyzer` usa `k=6` per Likelihood/Impact, `rag_info.py` usa `k=4`).
  - `score_threshold`: override opzionale della soglia di rilevanza; se `None`, usa `self.score_threshold`.
  - `include_sources`: se `True`, prepone `[Source: <basename>]\n` a ciascun chunk estratto.
  - `workspace_id`: se valorizzato, applica il filtro `{"$or": [{"workspace_id": "__core__"}, {"workspace_id": workspace_id}]}`.
- **Valore di ritorno:** stringa con i chunk concatenati da `"\n"`, oppure `"No additional context available."` se la query è vuota, nessun documento supera la soglia o si verifica un errore.
- **Logica passo-passo (sotto `self._lock`):**
  1. **Guardia su query vuota:** se `not query or not query.strip()`, ritorna subito `"No additional context available."`.
  2. **Strategia primaria con punteggio di rilevanza:** se `effective_threshold is not None` e `vectorstore` espone `similarity_search_with_relevance_scores`:
     - Invoca `similarity_search_with_relevance_scores(query, k=k, filter=where_filter)` quando `where_filter` è presente (con fallback senza `filter` su `TypeError`).
     - Se il risultato è una `list`, filtra mantenendo solo i documenti con `score >= effective_threshold`.
  3. **Strategia di fallback (`as_retriever`):** se `retrieved_docs` è ancora `None` (es. `score_threshold` disabilitata o metodo con punteggi non disponibile/non valido), crea un retriever con `vectorstore.as_retriever(search_kwargs={"k": k, "filter": where_filter})` (con fallback senza `filter` su `TypeError`) ed esegue `retriever.invoke(query)`.
  4. **Formattazione sorgenti:** per ciascun `Document` recuperato, se `include_sources` è `True` e `metadata.get("source")` è valorizzato, estrae il basename (`os.path.basename`) e formatta `f"[Source: {source_name}]\n{doc.page_content}"`.
  5. **Gestione errori:** qualsiasi eccezione viene loggata con `logger.error` e restituisce `"No additional context available."`.
- **Chiamanti:** `RiskAnalyzer.classify_security_measures` (`k=3`), `RiskAnalyzer.evaluate_single_threat` (`k=6` per Likelihood e Impact) e `llm_handler/handlers/rag_info.py` (`k=4`).

---

### 3.12 `list_sources`

```python
def list_sources(self, workspace_id: Optional[str] = None) -> List[str]
```

- **Parametri:** `workspace_id` opzionale per filtrare le sorgenti visibili (`"__core__"` + `workspace_id`).
- **Valore di ritorno:** lista ordinata (`sorted`) dei nomi file unici indicizzati, oppure `[]` in caso di collezione vuota o errore.
- **Logica (sotto `self._lock`):**
  1. Ottiene `vectorstore = self.get_vectorstore()`.
  2. Se `where_filter` è definito, prova `vectorstore.get(where=where_filter, include=["metadatas"])`; se solleva `TypeError` (es. backend/mock che non supporta `where` su `get`), ripiega su `vectorstore.get(include=["metadatas"])` attivando `filter_in_python = True`.
  3. Estrae i dizionari da `data.get("metadatas")`, applica l'eventuale filtro Python-side (`meta.get("workspace_id") in ("__core__", workspace_id)`), normalizza ciascuna `source` con `os.path.basename` in un `set` e restituisce `sorted(sources)`.
- **Chiamanti:** `ui/sidebar.py` (expander `"Fonti RAG attive (N)"`).

---

### 3.13 `reset_vectorstore`

```python
def reset_vectorstore(self) -> None
```

- **Comportamento (sotto `self._lock`):**
  1. Se `self._vectorstore` è già istanziato, opera su quello; altrimenti, se `self.persist_dir` esiste su disco, apre un'istanza temporanea `Chroma(persist_directory=self.persist_dir, embedding_function=self.embeddings)`.
  2. Se è disponibile un `target`, tenta `target.reset_collection()`; se non presente, tenta `target.delete_collection()`.
  3. Se `reset_collection()` solleva un'eccezione, esegue il fallback esplicito su `target.delete_collection()`.
  4. Nel blocco `finally`, azzera `self._vectorstore = None` in modo che la chiamata successiva a `get_vectorstore()` ricrei una collezione pulita.

---

## 4. Diagramma del Flusso di Indicizzazione Incrementale e Retrieval Filtrato

```mermaid
flowchart TD
    Start(["Avvio / Chiamata RAGEngine"]) --> Lock["Acquisizione self._lock (RLock)"]
    Lock --> GetVS{"self._vectorstore in cache?"}
    GetVS -- "Si" --> ReadyVS["Vectorstore pronto"]
    GetVS -- "No" --> InitChroma["Chroma(persist_dir, embeddings, hnsw:space=cosine)"]
    InitChroma --> CheckEmpty{"_is_collection_empty() e core_kb_dir non vuota?"}
    CheckEmpty -- "No" --> ReadyVS
    CheckEmpty -- "Si" --> LoadKB["_load_core_kb_documents (.txt / .md)"]
    LoadKB -- "Errore DirectoryLoader" --> LoadResilient["_load_files_resilient (utf-8-sig / cp1252)"]
    LoadKB -- "OK" --> SplitCore["_split_documents_with_indices (1000 / 200)"]
    LoadResilient --> SplitCore
    SplitCore --> AddCore["_add_splits_idempotent (SHA-256 + dedup)"]
    AddCore --> ReadyVS

    Upload["add_documents_from_texts(text_sources, workspace_id)"] --> MetaAssign["Assegna scope='workspace'|'core' e workspace_id"]
    MetaAssign --> DelStale["_delete_existing_source_chunks(source, workspace_id)"]
    DelStale --> SplitNew["_split_documents_with_indices(new_docs)"]
    SplitNew --> AddNew["_add_splits_idempotent (SHA-256)"]

    Query["retrieve_context(query, k, score_threshold, workspace_id)"] --> EmptyQ{"query vuota?"}
    EmptyQ -- "Si" --> NoCtx["Ritorna: No additional context available."]
    EmptyQ -- "No" --> BuildFilter{"workspace_id valorizzato?"}
    BuildFilter -- "Si" --> WhereOr["Filtro $or: __core__ o workspace_id"]
    BuildFilter -- "No" --> NoWhere["Nessun filtro where"]
    WhereOr --> ThresholdCheck{"score_threshold != None?"}
    NoWhere --> ThresholdCheck
    ThresholdCheck -- "Si" --> SimScore["similarity_search_with_relevance_scores(query, k, filter)"]
    SimScore --> FilterScore["Filtra doc con score >= effective_threshold"]
    ThresholdCheck -- "No" --> AsRet["Fallback vectorstore.as_retriever(k, filter).invoke(query)"]
    FilterScore --> HasDocs{"retrieved_docs non vuoto?"}
    AsRet --> HasDocs
    HasDocs -- "No" --> NoCtx
    HasDocs -- "Si" --> FormatSrc["Formatta [Source: basename] + page_content"]
```
