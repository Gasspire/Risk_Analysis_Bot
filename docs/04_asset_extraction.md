# 04 — Estrazione Asset Dual-Mode e Gestione Documenti di Sistema

Questo documento descrive in dettaglio la pipeline di estrazione degli asset proteggibili e di gestione dei documenti di sistema implementata nella façade [`AssetExtractor`](../core/asset_extractor.py) e nel package [`core/asset_extraction/`](../core/asset_extraction/__init__.py).

---

## Indice

1. [Panoramica Architetturale](#panoramica-architetturale)
2. [Diagramma Comparativo delle Strategie (`contextual` vs `clustering`)](#diagramma-comparativo-delle-strategie-contextual-vs-clustering)
3. [Dataclass e Tipi Esportati (`core/asset_extraction/__init__.py`)](#dataclass-e-tipi-esportati-coreasset_extraction__init__py)
4. [Façade `AssetExtractor` (`core/asset_extractor.py`)](#façade-assetextractor-coreasset_extractorpy)
5. [Strategia Contestuale (`ContextualAssetStrategy`)](#strategia-contestuale-contextualassetstrategy)
6. [Strategia Ibrida di Clustering (`ClusteringAssetStrategy`)](#strategia-ibrida-di-clustering-clusteringassetstrategy)
7. [Deduplicazione Lessicale e Semantica (`AssetDeduplicator`)](#deduplicazione-lessicale-e-semantica-assetdeduplicator)
8. [Archivio Documenti di Sistema (`SystemDocumentStore`)](#archivio-documenti-di-sistema-systemdocumentstore)
9. [Interazioni con gli Altri Moduli](#interazioni-con-gli-altri-moduli)

---

## Panoramica Architetturale

L'identificazione degli asset di sistema da proteggere può operare secondo due strategie complementari, esposte in modo uniforme dalla façade `AssetExtractor`:

- **Modalità `clustering`** (default della classe `AssetExtractor`): pipeline ibrida deterministica + LLM composta da estrazione NLP (`spaCy`) di sostantivi e sintagmi nominali, calcolo di embedding L2-normalizzati tramite `OllamaEmbeddings`, raggruppamento tramite **Spherical K-Means** con selezione automatica di `k` via Silhouette Score, filtraggio di coesione, fusione di cluster simili, selezione dei cluster rilevanti via LLM e generazione delle descrizioni contestualizzate.
- **Modalità `contextual`** (default iniziale in [`SessionStateData`](../models.py) per nuove sessioni): pipeline multilingua che suddivide il testo in chunk sovrapposti e delega direttamente a un LLM con output strutturato l'estrazione simultanea di nomi canonici e descrizioni grounded, seguita da deduplica lessicale e semantica sui record estratti.

La responsabilità è ripartita nei seguenti componenti:

| Modulo                                                                                            | Classe / Simboli                                   | Responsabilità Principale                                                                   |
| :------------------------------------------------------------------------------------------------ | :------------------------------------------------- | :------------------------------------------------------------------------------------------ |
| [`core/asset_extractor.py`](../core/asset_extractor.py)                                           | `AssetExtractor`                                   | Façade retrocompatibile, gestione cache condivisa spaCy e calcolo embedding                 |
| [`core/asset_extraction/__init__.py`](../core/asset_extraction/__init__.py)                       | `SemanticCluster`, `AssetExtractionPipelineResult` | Strutture dati di supporto e riepilogo metriche di pipeline                                 |
| [`core/asset_extraction/document_store.py`](../core/asset_extraction/document_store.py)           | `SystemDocumentStore`                              | Persistenza atomica, elenco, lettura resiliente ed eliminazione sicura di file `.txt`/`.md` |
| [`core/asset_extraction/deduplicator.py`](../core/asset_extraction/deduplicator.py)               | `AssetDeduplicator`                                | Deduplica lessicale (con fallback no-spaCy) e semantica (cosine similarity)                 |
| [`core/asset_extraction/contextual_strategy.py`](../core/asset_extraction/contextual_strategy.py) | `ContextualAssetStrategy`                          | Estrazione contestuale diretta per chunk con retry per-chunk                                |
| [`core/asset_extraction/clustering_strategy.py`](../core/asset_extraction/clustering_strategy.py) | `ClusteringAssetStrategy`                          | Pipeline NLP spaCy + Spherical K-Means + filtro coesione + selezione/descrizione LLM        |

---

## Diagramma Comparativo delle Strategie (`contextual` vs `clustering`)

```mermaid
flowchart TD
    Start["AssetExtractor.extract_assets_pipeline(...)"] --> Load["SystemDocumentStore.load_documents_text(extra_text)"]
    Load --> CheckEmpty{"full_text vuoto?"}
    CheckEmpty -- "Si" --> EmptyRes["AssetExtractionPipelineResult vuoto"]
    CheckEmpty -- "No" --> Mode{"selected_mode"}

    Mode -- "contextual" --> C1["ContextualAssetStrategy.extract"]
    C1 --> C2["RecursiveCharacterTextSplitter (chunk_size=2500, overlap=300)"]
    C2 --> C3["Invocazione LLM strutturata per chunk con Retrying (AssetDescriptionsOutput)"]
    C3 --> C4["AssetDeduplicator.deduplicate_records (use_spacy=False)"]
    C4 --> EndRes["AssetExtractionPipelineResult"]

    Mode -- "clustering" --> K1["ClusteringAssetStrategy.extract"]
    K1 --> K2["extract_candidate_nouns (spaCy noun_chunks + NOUN/PROPN)"]
    K2 --> K3["compute_embeddings (OllamaEmbeddings + L2 normalize)"]
    K3 --> K4["cluster_kmeans_optimal (Spherical K-Means + Silhouette)"]
    K4 --> K5["filter_clusters_by_cohesion + merge_similar_clusters"]
    K5 --> K6["select_asset_clusters_with_llm (batch da 8 cluster)"]
    K6 --> K7["AssetDeduplicator.deduplicate_names (use_spacy=True)"]
    K7 --> K8["generate_asset_descriptions (snippet ranking + LLM batch da 15)"]
    K8 --> EndRes
```

---

## Dataclass e Tipi Esportati (`core/asset_extraction/__init__.py`)

Il file [`core/asset_extraction/__init__.py`](../core/asset_extraction/__init__.py) definisce le due dataclass condivise e riesporta le classi dei sottomoduli in `__all__`:
`["SemanticCluster", "AssetExtractionPipelineResult", "SystemDocumentStore", "AssetDeduplicator", "ContextualAssetStrategy", "ClusteringAssetStrategy"]`.

### `SemanticCluster`

Rappresenta un cluster semantico di termini candidati con i relativi embedding e centroide L2-normalizzato.

| Campo | Tipo | Default | Descrizione |
| :--- | :--- | :--- | :--- |
| `cluster_id` | `int` | — | Identificativo intero progressivo del cluster |
| `terms` | `List[str]` | — | Termini candidati appartenenti al cluster |
| `embeddings` | `np.ndarray` | — | Matrice degli embedding L2-normalizzati dei termini (`shape: (len(terms), dim)`) |
| `centroid` | `np.ndarray` | — | Vettore centroide normalizzato L2 (`shape: (dim,)`) |
| `cohesion_score` | `float` | `1.0` | Media della cosine similarity tra coppie distinte di termini nel cluster |

### `AssetExtractionPipelineResult`

Raccoglie gli output finali e tutte le metriche intermedie della pipeline di estrazione.

| Campo | Tipo | Default | Uso in `clustering` | Uso in `contextual` |
| :--- | :--- | :--- | :--- | :--- |
| `candidate_terms_count` | `int` | `0` | Numero di termini candidati estratti da spaCy | Numero totale di record grezzi estratti dai chunk prima della deduplica |
| `optimal_k` | `int` | `0` | Numero di cluster prodotti da `cluster_kmeans_optimal` | `0` (non applicabile) |
| `best_silhouette_score` | `float` | `0.0` | Miglior Silhouette Score (metrica `cosine`) raggiunto | `0.0` (non applicabile) |
| `clusters_after_cohesion` | `int` | `0` | Numero di cluster dopo `filter_clusters_by_cohesion` (con fallback ai cluster pre-filtro se tutti scartati) | `0` (non applicabile) |
| `clusters_after_merge` | `int` | `0` | Numero di cluster dopo `merge_similar_clusters` | Numero di chunk elaborati (`len(chunks)`) |
| `selected_clusters` | `List[ClusterAssetEvaluation]` | `[]` | Valutazioni dei cluster con `contains_protectable_assets=True` e `extracted_assets` non vuoti | `[]` |
| `final_assets` | `List[str]` | `[]` | Nomi finali degli asset dopo deduplica | Nomi estratti da `described_assets` dopo deduplica |
| `described_assets` | `List[ExtractedAssetRecord]` | `[]` | Record completi (`name`, `description`) generati in fase finale | Record deduplicati (`name`, `description`) estratti dai chunk |
| `extraction_mode` | `str` | `"clustering"` | `"clustering"` | `"contextual"` |
| `failed_chunks` | `int` | `0` | `0` | Numero di chunk falliti dopo i tentativi LLM |
| `last_error` | `Optional[str]` | `None` | `None` | Stringa dell'ultima eccezione incontrata sui chunk falliti |

---

## Façade `AssetExtractor` (`core/asset_extractor.py`)

`AssetExtractor` funge da punto di accesso unificato e retrocompatibile per la UI, l'agente conversazionale e i test unitari. In [`core/asset_extractor.py`](../core/asset_extractor.py) esporta `__all__ = ["SemanticCluster", "AssetExtractionPipelineResult", "AssetExtractor"]`.

### Attributi di Classe e Cache Condivisa spaCy

- `VALID_MODES = ("clustering", "contextual")`
- `_SHARED_NLP_CACHE: Dict[str, Language] = {}`: dizionario statico che mantiene in memoria i modelli `spaCy` caricati, indicizzati per nome modello (`self.spacy_model`). Evita di ricaricare `en_core_web_sm` ad ogni nuovo workspace.
- `_SHARED_NLP_LOCK = threading.RLock()`: lock rientrante di classe che serializza l'accesso a `_SHARED_NLP_CACHE` in scenari multi-thread o multi-workspace.

### `__init__`

```python
def __init__(
    self,
    chain_factory: Optional[LLMChainFactory] = None,
    docs_dir: str = ASSET_DOCS_DIR,
    spacy_model: str = "en_core_web_sm",
    embedding_model: str = EMBEDDING_MODEL,
    base_url: str = BASE_URL,
    default_mode: str = "clustering",
    request_timeout: float = LLM_REQUEST_TIMEOUT,
    workspace_id: Optional[str] = None,
)
```

**Parametri:**
- `chain_factory`: istanza condivisa di `LLMChainFactory`. Se `None`, ne istanzia una nuova usando `base_url` e `request_timeout`.
- `docs_dir`: directory dei documenti di sistema (default `config.ASSET_DOCS_DIR`, ossia `"./system_documents"`). Nei workspace isolati `app.py` passa `ws_paths["system_documents_dir"]`.
- `spacy_model`: nome del pacchetto spaCy da caricare on-demand (default `"en_core_web_sm"`).
- `embedding_model`: modello Ollama per gli embedding (default `config.EMBEDDING_MODEL`, `"nomic-embed-text"`).
- `base_url`: URL base del server Ollama (default `config.BASE_URL`).
- `default_mode`: strategia predefinita quando `extract_assets_pipeline` non riceve `mode` (default `"clustering"`).
- `request_timeout`: timeout HTTP in secondi per `OllamaEmbeddings` e l'eventuale `LLMChainFactory` (default `config.LLM_REQUEST_TIMEOUT`).
- `workspace_id`: identificativo opzionale del workspace passato a `SystemDocumentStore` per isolare la sottocartella dentro `docs_dir`.

**Comportamento interno:**
1. Configura `self.embedder = OllamaEmbeddings(model=embedding_model, base_url=base_url, client_kwargs={"timeout": request_timeout})`.
2. Inizializza `self._nlp = None` e `self._nlp_lock = threading.RLock()`.
3. Istanzia i collaboratori componendoli tra loro:
   - `self.document_store = SystemDocumentStore(docs_dir=self.docs_dir, workspace_id=workspace_id)`
   - `self.deduplicator = AssetDeduplicator(compute_embeddings_fn=self.compute_embeddings, nlp_loader=self._get_nlp)`
   - `self.clustering_strategy = ClusteringAssetStrategy(chain_factory=self.chain_factory, nlp_loader=self._get_nlp, compute_embeddings_fn=self.compute_embeddings, deduplicator=self.deduplicator)`
   - `self.contextual_strategy = ContextualAssetStrategy(chain_factory=self.chain_factory, deduplicator=self.deduplicator)`

### `_get_nlp`

```python
def _get_nlp(self) -> Language
```

- **Valore di ritorno:** oggetto `spacy.language.Language` pronto all'uso.
- **Comportamento interno:** esegue un caricamento pigro (lazy loading) con pattern *double-checked locking*: acquisisce prima `self._nlp_lock`; se `self._nlp` è già popolato lo restituisce immediatamente. Altrimenti acquisisce `AssetExtractor._SHARED_NLP_LOCK`, cerca `self.spacy_model` in `_SHARED_NLP_CACHE` e, in caso di miss, invoca `spacy.load(self.spacy_model)`.
- **Gestione errori:** se `spacy.load` solleva `OSError`, rilancia `RuntimeError` indicando il comando esplicito `python -m spacy download <spacy_model>`.

### Metodi di Gestione Documenti (delega a `SystemDocumentStore`)

| Metodo | Firma Esatta | Delega |
| :--- | :--- | :--- |
| `save_uploaded_documents` | `(self, text_sources: List[Dict[str, str]]) -> int` | `self.document_store.save_uploaded_documents(text_sources)` |
| `list_documents` | `(self) -> List[str]` | `self.document_store.list_documents()` |
| `delete_document` | `(self, filename: str) -> bool` | `self.document_store.delete_document(filename)` |
| `load_documents_text` | `(self, extra_text: str = "") -> str` | `self.document_store.load_documents_text(extra_text=extra_text)` |

### `compute_embeddings`

```python
def compute_embeddings(self, terms: List[str], batch_size: int = 64) -> np.ndarray
```

- **Parametri:** `terms` (lista di stringhe da vettorializzare), `batch_size` (dimensione dei blocchi inviati ad Ollama, default `64`).
- **Valore di ritorno:** array `np.ndarray` di `dtype=np.float32` normalizzato L2 per riga (`norm="l2", axis=1`). Se `terms` è vuoto, restituisce `np.empty((0, 0), dtype=np.float32)`.
- **Comportamento interno:** itera su `terms` a finestre di `batch_size`, chiama `self.embedder.embed_documents(batch)`, accumula i vettori, li converte in matrice `float32` e normalizza ogni vettore a norma unitaria così che il prodotto scalare corrisponda direttamente alla cosine similarity.

### Metodi di Estrazione, Clustering, Deduplica e Descrizione (delega alle strategie)

| Metodo                           | Firma Esatta                                                                                                                                                                                                 | Delega                                                                                                      |
| :------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| `extract_candidate_nouns`        | `(self, text: str, include_noun_chunks: bool = True, min_length: int = 2) -> List[str]`                                                                                                                      | `self.clustering_strategy.extract_candidate_nouns(...)`                                                     |
| `_spherical_kmeans`              | `@staticmethod (embeddings: np.ndarray, n_clusters: int, n_init: int = 10, max_iter: int = 100, random_state: int = 42) -> np.ndarray`                                                                       | `ClusteringAssetStrategy._spherical_kmeans(...)`                                                            |
| `cluster_kmeans_optimal`         | `(self, terms: List[str], embeddings: np.ndarray, k_min: int = 2, k_max: Optional[int] = None, silhouette_threshold: Optional[float] = 0.22, random_state: int = 42) -> Tuple[List[SemanticCluster], float]` | `self.clustering_strategy.cluster_kmeans_optimal(...)`                                                      |
| `_compute_internal_cohesion`     | `@staticmethod (embeddings: np.ndarray) -> float`                                                                                                                                                            | `ClusteringAssetStrategy._compute_internal_cohesion(embeddings)`                                            |
| `filter_clusters_by_cohesion`    | `(self, clusters: List[SemanticCluster], min_cohesion: float = 0.48, min_cluster_size: int = 2) -> List[SemanticCluster]`                                                                                    | `self.clustering_strategy.filter_clusters_by_cohesion(...)`                                                 |
| `merge_similar_clusters`         | `(self, clusters: List[SemanticCluster], max_centroid_similarity: float = 0.86, max_merged_terms: int = 35) -> List[SemanticCluster]`                                                                        | `self.clustering_strategy.merge_similar_clusters(...)`                                                      |
| `select_asset_clusters_with_llm` | `(self, clusters: List[SemanticCluster], general_context: str = "", clusters_batch_size: int = 8) -> Tuple[List[str], List[ClusterAssetEvaluation]]`                                                         | `self.clustering_strategy.select_asset_clusters_with_llm(...)`                                              |
| `deduplicate_assets`             | `(self, assets: List[str], semantic_threshold: float = 0.88) -> List[str]`                                                                                                                                   | `self.deduplicator.deduplicate_names(assets=assets, semantic_threshold=semantic_threshold, use_spacy=True)` |
| `_extract_relevant_snippets`     | `@staticmethod (full_text: str, batch_assets: List[str], max_chars: int = 6000) -> str`                                                                                                                      | `ClusteringAssetStrategy._extract_relevant_snippets(...)`                                                   |
| `generate_asset_descriptions`    | `(self, assets: List[str], full_text: str, general_context: str = "", batch_size: int = 15) -> List[ExtractedAssetRecord]`                                                                                   | `self.clustering_strategy.generate_asset_descriptions(...)`                                                 |

### `extract_assets_pipeline`

```python
def extract_assets_pipeline(
    self,
    extra_text: str = "",
    general_context: str = "",
    k_min: int = 2,
    k_max: Optional[int] = None,
    silhouette_threshold: Optional[float] = 0.22,
    min_cohesion: float = 0.48,
    max_centroid_similarity: float = 0.86,
    dedup_similarity_threshold: float = 0.86,
    mode: Optional[str] = None,
) -> AssetExtractionPipelineResult
```

**Comportamento interno:**
1. Risolve `selected_mode = (mode or self.default_mode).lower()`. Se non appartiene a `VALID_MODES` (`"clustering"`, `"contextual"`), solleva `ValueError`.
2. Carica il testo combinato tramite `self.load_documents_text(extra_text=extra_text)`. Se è vuoto, restituisce subito `AssetExtractionPipelineResult(extraction_mode=selected_mode)`.
3. Se `selected_mode == "contextual"`, invoca `self.contextual_strategy.extract(full_text=full_text, general_context=general_context, dedup_similarity_threshold=dedup_similarity_threshold)`.
4. Altrimenti invoca `self.clustering_strategy.extract(...)` passando tutti i parametri di clustering, coesione, merge e deduplica.

---

## Strategia Contestuale (`ContextualAssetStrategy`)

Implementata in [`core/asset_extraction/contextual_strategy.py`](../core/asset_extraction/contextual_strategy.py), esegue un'estrazione multilingua diretta tramite LLM strutturato senza dipendere da `spaCy`.

### Prompt di Fallback di Modulo

Il modulo definisce `_FALLBACK_SYSTEM_PROMPT` e `_FALLBACK_HUMAN_PROMPT`, utilizzati solo quando `self.chain_factory` non è un'istanza diretta di `LLMChainFactory` (ad esempio mock nei test) e il modulo `prompt` non espone `CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT` o `HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION`.

### `__init__`

```python
def __init__(
    self,
    chain_factory: LLMChainFactory,
    deduplicator: AssetDeduplicator,
    chunk_size: int = 2500,
    chunk_overlap: int = 300,
    max_retries: int = 2,
)
```

**Comportamento interno:** salva `chain_factory` e `deduplicator`, imposta `self.max_retries = max(1, max_retries)` (garantendo almeno 1 tentativo) e crea `self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)`.

### `_build_chain`

```python
def _build_chain(self) -> Any
```

**Comportamento interno:**
- **Fast-path:** se `isinstance(self.chain_factory, LLMChainFactory)` è vero, restituisce direttamente `self.chain_factory.get_contextual_asset_extraction_chain()`.
- **Fallback (es. test double / factory custom):** recupera `CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT` e `HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION` da `prompt` (con fallback a `_FALLBACK_*`), costruisce un `ChatPromptTemplate`, effettua `.partial(contextual_asset_examples=...)` se nel system prompt è presente `{contextual_asset_examples}`, legge `num_ctx` assicurando almeno `8192` (`max(raw_num_ctx, 8192)` se `int`, altrimenti `8192`) e costruisce `tmpl | llm.with_structured_output(AssetDescriptionsOutput)` tramite `get_llm(num_predict=2048, temperature=0.0, seed=42, num_ctx=num_ctx)`.

### `extract`

```python
def extract(
    self,
    full_text: str,
    general_context: str = "",
    dedup_similarity_threshold: float = 0.86,
) -> AssetExtractionPipelineResult
```

**Comportamento interno passo-passo:**
1. Inizializza `result = AssetExtractionPipelineResult(extraction_mode="contextual")`.
2. Verifica che `full_text` non sia vuoto e produce `chunks = [c.strip() for c in self.splitter.split_text(full_text) if c.strip()]`. Se non vi sono chunk validi, restituisce `result`.
3. Ottiene la catena da `_build_chain()` e configura `Retrying(stop=stop_after_attempt(self.max_retries), wait=wait_none(), reraise=True)`.
4. Per ciascun chunk `(idx, chunk)`:
   - Esegue la chiamata LLM dentro il blocco `for attempt in retrying: with attempt:`.
   - Applica `prompt.sanitize_xml_content` (con fallback identity lambda) sia su `general_context` (default `"None provided."`) sia su `chunk`.
   - Se `chain.invoke(...)` restituisce `None`, solleva `ValueError("LLM returned empty structured output (None).")` così da attivare il retry.
   - Se tutti i tentativi per quel chunk falliscono, cattura l'eccezione, incrementa `result.failed_chunks`, aggiorna `result.last_error = str(exc)`, registra un `logger.warning` e prosegue con il chunk successivo senza interrompere l'intera estrazione.
   - Se la risposta contiene `response.assets`, li accoda in `raw_extracted_records`.
5. Deduplica i record tramite `self.deduplicator.deduplicate_records(raw_extracted_records, semantic_threshold=dedup_similarity_threshold, use_spacy=False)`. L'opzione `use_spacy=False` mantiene la strategia agnostica rispetto alla lingua e priva di dipendenza runtime da `spaCy`.
6. Popola e restituisce `result`:
   - `result.candidate_terms_count = len(raw_extracted_records)`
   - `result.clusters_after_merge = len(chunks)` (riutilizzato per tracciare il numero di chunk processati)
   - `result.described_assets = deduped_records`
   - `result.final_assets = [rec.name for rec in deduped_records]`

---

## Strategia Ibrida di Clustering (`ClusteringAssetStrategy`)

Implementata in [`core/asset_extraction/clustering_strategy.py`](../core/asset_extraction/clustering_strategy.py), combina analisi morfosintattica, clustering geometrico su ipersfera unitaria e validazione/sintesi LLM.

### Costanti di Modulo

- `_VERB_FALSE_POSITIVES`: insieme di verbi inglesi alla terza persona singolare spesso etichettati erroneamente come sostantivi da spaCy all'interno di sintagmi nominali (`"hosts"`, `"provides"`, `"ensures"`, `"maintains"`, `"includes"`, `"supports"`, `"enables"`, `"allows"`, `"leverages"`, `"forms"`, `"acts"`).

### `__init__`

```python
def __init__(
    self,
    chain_factory: LLMChainFactory,
    nlp_loader: Callable[[], Any],
    compute_embeddings_fn: Callable[[List[str]], np.ndarray],
    deduplicator: AssetDeduplicator,
)
```

Memorizza le dipendenze iniettate (inclusi i callable `nlp_loader` e `compute_embeddings_fn` forniti da `AssetExtractor`).

### Preprocessing NLP (`spaCy`)

#### `_is_uppercase_acronym`

```python
@staticmethod
def _is_uppercase_acronym(token: Any) -> bool
```

Restituisce `True` se `token.text.strip()` è interamente maiuscolo, alfabetico e lungo almeno 2 caratteri (es. `"SQL"`, `"API"`, `"DMZ"`).

#### `_clean_lemma`

```python
@classmethod
def _clean_lemma(cls, token: Any) -> str
```

Restituisce il testo in minuscolo per gli acronimi (evitando lemmatizzazioni errate); forza `"data"` se il token è `"data"` o il lemma spaCy è `"datum"`; negli altri casi restituisce `token.lemma_.strip().lower()`.

#### `_split_chunk_subphrases`

```python
@staticmethod
def _split_chunk_subphrases(chunk: Any, doc: Any) -> List[List[Any]]
```

Spezza un `noun_chunk` di spaCy in più sotto-sintagmi coerenti:
1. Separa i token racchiusi tra parentesi `(`, `[`, `{` e `)`, `]`, `}` dai token esterni (`outer_tokens` vs `inner_groups`).
2. Per ciascun gruppo divide ulteriormente in corrispondenza di `"/"`, `"–"`, `"—"` oppure `"-"` quando quest'ultimo ha uno spazio adiacente prima o dopo (preservando i termini composti con trattino come `"role-based"`).

#### `extract_candidate_nouns`

```python
def extract_candidate_nouns(
    self, text: str, include_noun_chunks: bool = True, min_length: int = 2
) -> List[str]
```

**Comportamento interno:**
1. Se `text` è vuoto o solo whitespace, restituisce `[]`.
2. Elabora il testo con `self.nlp_loader()(text)`.
3. Helper locale `_add_candidate(raw_term)`: normalizza gli spazi interni, rimuove punteggiatura ai margini (`" -_.,;:!?()[]{}\"'/\\"`), converte in minuscolo e aggiunge alla lista solo se `len(cleaned) >= min_length`, non è puramente numerico e non è già presente in `seen`.
4. **Fase 1 (se `include_noun_chunks=True`):** per ogni sotto-sintagma restituito da `_split_chunk_subphrases`:
   - Filtra i token tenendo solo POS in `("NOUN", "PROPN", "ADJ")`, non stopword (salvo acronimi maiuscoli), non punteggiatura, non spazi, non numerici.
   - Se restano almeno 2 token e il primo token è un plurale `NNS` non-acronimo oppure appartiene a `_VERB_FALSE_POSITIVES`, rimuove il primo token (eliminando falsi prefissi verbali).
   - Lemmatizza con `_clean_lemma`; accetta il sintagma solo se ha lunghezza `2 <= len <= 4` e l'ultimo token è `NOUN` o `PROPN`. Registra inoltre i singoli lemmi in `chunk_words`.
5. **Fase 2 (singoli token):** scorre tutti i token `NOUN`/`PROPN` (non stopword salvo acronimi, non punteggiatura/spazi/numeri, non in `_VERB_FALSE_POSITIVES`), calcola il lemma e salta i lemmi corti (`len(lemma) <= 3`) non-acronimi che compaiono già all'interno di un sintagma estratto (`chunk_words`).

### Clustering Geometrico e Raffinamento

#### `_spherical_kmeans`

```python
@staticmethod
def _spherical_kmeans(
    embeddings: np.ndarray,
    n_clusters: int,
    n_init: int = 10,
    max_iter: int = 100,
    random_state: int = 42,
) -> np.ndarray
```

Esegue Spherical K-Means basato su cosine similarity su embedding L2-normalizzati:
- Esegue `n_init` riavvii indipendenti inizializzando i centroidi tramite `sklearn.cluster.kmeans_plusplus` con `random_state + run_idx` e normalizzandoli L2.
- Ad ogni iterazione (fino a `max_iter`):
  - Calcola la matrice di similarità `embeddings @ centroids.T` e assegna ciascun punto al centroide con prodotto scalare massimo (`argmax`).
  - Se le assegnazioni non cambiano (`np.array_equal(new_labels, labels)`), termina in anticipo.
  - Ricalcola ogni centroide come media normalizzata L2 dei propri punti.
  - **Gestione cluster vuoti:** se un cluster `cid` non riceve punti, lo riassegna al punto dati con la minore similarità massima verso i centroidi attuali (selezionando il primo non già usato in `reassigned_indices`).
- Calcola `cosine_inertia = float(np.sum(1.0 - np.max(embeddings @ centroids.T, axis=1)))` e mantiene le etichette del run con inerzia minima.
- Se `best_labels` rimanesse `None`, solleva `RuntimeError`.

#### `cluster_kmeans_optimal`

```python
def cluster_kmeans_optimal(
    self,
    terms: List[str],
    embeddings: np.ndarray,
    k_min: int = 2,
    k_max: Optional[int] = None,
    silhouette_threshold: Optional[float] = 0.22,
    random_state: int = 42,
) -> Tuple[List[SemanticCluster], float]
```

**Edge case e selezione di `k`:**
- Se `n_samples == 0` o `embeddings.size == 0`, restituisce `([], 0.0)`.
- Se `n_samples < 3`, restituisce un singolo `SemanticCluster` con tutti i termini e punteggio `1.0`.
- Altrimenti calcola un intervallo adattivo:
  - `adaptive_k_min = max(k_min, min(10, n_samples // 30))`
  - Se `k_max` è `None`: `k_max = min(30, max(adaptive_k_min + 1, n_samples // 15))`
  - Applica clamp `k_max = min(k_max, n_samples - 1)` ed `effective_k_min = max(2, min(adaptive_k_min, k_max))`.
- Per ogni `k` da `effective_k_min` a `k_max`:
  - Esegue `_spherical_kmeans(..., n_init=10, random_state=random_state)`.
  - Salta i `k` degeneri con meno di 2 cluster effettivi.
  - Calcola `silhouette_score(embeddings, labels, metric="cosine")`.
  - Aggiorna il massimo e, se `silhouette_threshold is not None` e `score >= silhouette_threshold`, interrompe la ricerca in anticipo (*early stopping*).
- Se nessun `k` ha prodotto almeno 2 cluster distinti, riesegue `_spherical_kmeans` su `best_k`. Costruisce infine i `SemanticCluster` con centroide L2-normalizzato.

#### `_compute_internal_cohesion`

```python
@staticmethod
def _compute_internal_cohesion(embeddings: np.ndarray) -> float
```

Se `embeddings.shape[0] < 2`, restituisce `0.0`. Altrimenti calcola `cosine_similarity(embeddings)` ed estrae la media del triangolo superiore stretto (`np.triu_indices(n, k=1)`).

#### `filter_clusters_by_cohesion`

```python
def filter_clusters_by_cohesion(
    self,
    clusters: List[SemanticCluster],
    min_cohesion: float = 0.48,
    min_cluster_size: int = 2,
) -> List[SemanticCluster]
```

1. Separa i cluster in `multi` (`len(c.terms) >= min_cluster_size`, copiati in profondità) e `singletons` (`len(c.terms) < min_cluster_size`).
2. Se esistono sia `multi` sia `singletons`, prova a riassorbire ogni singleton nel cluster `multi` con centroide più simile: se `cosine_similarity >= min_cohesion` e il termine non è già presente nel target, aggiunge termine ed embedding e ricalcola il centroide L2.
3. Ricalcola la coesione interna di ogni cluster `multi` e mantiene solo quelli con `cohesion >= min_cohesion`, riassegnando `cluster_id` sequenziali da `0`.

#### `merge_similar_clusters`

```python
def merge_similar_clusters(
    self,
    clusters: List[SemanticCluster],
    max_centroid_similarity: float = 0.86,
    max_merged_terms: int = 35,
) -> List[SemanticCluster]
```

Fonde iterativamente in modo greedy la coppia di cluster con la massima cosine similarity tra centroidi:
- Se `len(clusters) < 2`, restituisce `clusters` invariato.
- Ad ogni iterazione calcola `cosine_similarity(centroids)`, azzera la diagonale a `-1.0` e inibisce (`-1.0`) le coppie la cui somma di termini supererebbe `max_merged_terms`.
- Se il massimo rimasto è `< max_centroid_similarity`, interrompe il ciclo.
- Altrimenti fonde i due cluster `i` e `j` preservando l'ordine e deduplicando i termini di `c2` già presenti in `c1`, impila gli embedding, ricalcola il centroide L2 e la coesione interna, e rimuove `j`.
- Alla fine riassegna `cluster_id` consecutivi da `0`.

### Fase LLM e Generazione Descrizioni

#### `select_asset_clusters_with_llm`

```python
def select_asset_clusters_with_llm(
    self,
    clusters: List[SemanticCluster],
    general_context: str = "",
    clusters_batch_size: int = 8,
) -> Tuple[List[str], List[ClusterAssetEvaluation]]
```

- Se `clusters` è vuoto, restituisce `([], [])`.
- Ottiene la catena tramite `self.chain_factory.get_asset_extraction_chain()`.
- Formatta i cluster in blocchi da `clusters_batch_size` (default `8`) come `"Cluster <id>: [<term1>, <term2>, ...]"` e invoca la catena passando `general_context` (o `"None provided."`) e `clusters_text`.
- In caso di eccezione su un batch, registra un warning e prosegue con il batch successivo (`continue`).
- Raccoglie le valutazioni in cui `ev.contains_protectable_assets` è `True` e `ev.extracted_assets` non è vuoto.

#### `_extract_relevant_snippets`

```python
@staticmethod
def _extract_relevant_snippets(
    full_text: str, batch_assets: List[str], max_chars: int = 6000
) -> str
```

- Se `full_text` è vuoto, restituisce `"No document text provided."`.
- Suddivide `full_text` per `\n+` in paragrafi non vuoti e costruisce l'insieme `keywords` con il nome minuscolo di ogni asset e i suoi token lunghi più di 3 caratteri.
- Ordina i paragrafi che contengono almeno una keyword per numero decrescente di keyword presenti e seleziona quelli che rientrano nel budget `max_chars` (default `6000`).
- **Fallback:** se nessun paragrafo selezionato entra nel budget ma `scored` non è vuoto, restituisce `scored[0][1][:max_chars]`; se nessuna keyword ha prodotto match, restituisce `full_text[:max_chars]`.

#### `generate_asset_descriptions`

```python
def generate_asset_descriptions(
    self,
    assets: List[str],
    full_text: str,
    general_context: str = "",
    batch_size: int = 15,
) -> List[ExtractedAssetRecord]
```

- Elabora `assets` in blocchi da `batch_size` (default `15`), estraendo per ciascun blocco gli snippet rilevanti tramite `_extract_relevant_snippets` e invocando `self.chain_factory.get_asset_description_chain()` (con gestione eccezione per singolo batch).
- Costruisce una mappa `described_map` indicizzata per nome minuscolo normalizzato (`item.name.strip().lower()`).
- Per ogni `asset_name` in ingresso cerca la descrizione in `described_map` secondo tre livelli:
  1. Match esatto case-insensitive.
  2. Match parziale bidirezionale tra chiavi lunghe almeno 4 caratteri (`asset_lower in k or k in asset_lower`) con rapporto tra lunghezze `min(len(k), len(asset_lower)) / max(len(k), len(asset_lower)) >= 0.5`.
  3. Fallback testuale `"Asset identified within the system architecture documentation."`.

#### `extract`

```python
def extract(
    self,
    full_text: str,
    general_context: str = "",
    k_min: int = 2,
    k_max: Optional[int] = None,
    silhouette_threshold: Optional[float] = 0.22,
    min_cohesion: float = 0.48,
    max_centroid_similarity: float = 0.86,
    dedup_similarity_threshold: float = 0.86,
) -> AssetExtractionPipelineResult
```

Orchestra tutti gli step della modalità `clustering`:
1. `extract_candidate_nouns` -> popola `result.candidate_terms_count` (early return se `0`).
2. `compute_embeddings_fn` -> `cluster_kmeans_optimal` -> popola `result.optimal_k` e `result.best_silhouette_score`.
3. `filter_clusters_by_cohesion` con **fallback di sicurezza**: se tutti i cluster vengono scartati (`not cohesive_clusters and clusters`), ripristina `cohesive_clusters = clusters`. Popola `result.clusters_after_cohesion`.
4. `merge_similar_clusters` -> popola `result.clusters_after_merge`.
5. `select_asset_clusters_with_llm` -> popola `result.selected_clusters`.
6. `deduplicator.deduplicate_names` (con `use_spacy=True` di default) -> popola `result.final_assets`.
7. `generate_asset_descriptions` -> popola `result.described_assets`.

---

## Deduplicazione Lessicale e Semantica (`AssetDeduplicator`)

Implementata in [`core/asset_extraction/deduplicator.py`](../core/asset_extraction/deduplicator.py), opera a due livelli (prima normalizzazione lessicale, poi cosine similarity sugli embedding) ed è progettata per funzionare anche senza `spaCy` grazie a una normalizzazione leggera bilingue.

### Costanti di Modulo

- `_PLACEHOLDER_DESCRIPTIONS`: `{"", "descrizione non disponibile.", "asset identified within the system architecture documentation."}` (usate per assegnare score `0` alle descrizioni segnaposto).
- `_LIGHTWEIGHT_STOPWORDS`: stopword inglesi e italiane (`a`, `an`, `the`, `of`, `in`, `on`, `at`, `to`, `for`, `with`, `il`, `lo`, `la`, `i`, `gli`, `le`, `un`, `uno`, `una`, `di`, `del`, `dello`, `della`, `dei`, `degli`, `delle`).

### `__init__`

```python
def __init__(
    self,
    compute_embeddings_fn: Callable[[List[str]], np.ndarray],
    nlp_loader: Optional[Callable[[], Any]] = None,
)
```

### Metodi Interni di Normalizzazione e Selezione

- **`_clean_name(name: str) -> str`**: comprime gli spazi multipli e rimuove punteggiatura ai bordi (`" -_.,;:!?()[]{}\"'/\\"`).
- **`_singularize_token(token: str) -> str`**: applica regole morfologiche leggere (`*ies` -> `*y` se `len > 4`; `*sses/*shes/*ches/*xes/*zes` -> rimuove `es` se `len > 4`; `*s` -> rimuove `s` se `len > 3` e non termina con `ss`, `us`, `is`).
- **`_lightweight_key(cls, cleaned: str) -> str`**: trasforma in minuscolo, sostituisce la punteggiatura con spazi, filtra `_LIGHTWEIGHT_STOPWORDS` e applica `_singularize_token`; se risulta vuoto restituisce `cleaned.lower()`.
- **`_lexical_key(self, cleaned: str, use_spacy: bool = True) -> str`**: se `use_spacy=True` e `self.nlp_loader` è disponibile, carica `nlp`, lemmatizza i token non-punteggiatura/spazio/stopword e li unisce in una stringa; se `nlp_loader` fallisce (es. modello spaCy assente), ripiega silenziosamente su `_lightweight_key`.
- **`_description_score(description: str) -> int`**: restituisce `0` se la descrizione normalizzata appartiene a `_PLACEHOLDER_DESCRIPTIONS`, altrimenti `len(stripped)`.
- **`_select_better_record(cls, current: ExtractedAssetRecord, candidate: ExtractedAssetRecord) -> ExtractedAssetRecord`**: confronta i punteggi tramite `_description_score`; se `candidate` ha una descrizione più informativa, conserva `current.name` abbinandolo a `candidate.description.strip()`.

### Metodi Pubblici

#### `deduplicate_names`

```python
def deduplicate_names(
    self,
    assets: List[str],
    semantic_threshold: float = 0.88,
    use_spacy: bool = True,
) -> List[str]
```

1. Pulisce ogni nome con `_clean_name` e scarta i vuoti; deduplica tramite `_lexical_key(..., use_spacy=use_spacy)` mantenendo l'ordine di prima apparizione.
2. Se restano meno di 2 nomi, li restituisce subito.
3. Calcola gli embedding con `self.compute_embeddings_fn(unique_assets)`. In caso di eccezione o output vuoto/incoerente (`embeddings.shape[0] != len(unique_assets)`), effettua fallback restituendo `unique_assets` (sola deduplica lessicale).
4. Calcola `cosine_similarity(embeddings)` e scarta ogni elemento successivo che raggiunga `sim >= semantic_threshold` rispetto a uno già mantenuto in `kept_indices`.

#### `deduplicate_records`

```python
def deduplicate_records(
    self,
    records: List[ExtractedAssetRecord],
    semantic_threshold: float = 0.88,
    use_spacy: bool = False,
) -> List[ExtractedAssetRecord]
```

Esegue la stessa logica in due fasi (lessicale -> semantica) sui record `ExtractedAssetRecord`, utilizzando però `_select_better_record` ogni volta che due record collidono sulla stessa chiave lessicale o superano `semantic_threshold`, in modo da non perdere descrizioni dettagliate provenienti da chunk diversi.

---

## Archivio Documenti di Sistema (`SystemDocumentStore`)

Implementato in [`core/asset_extraction/document_store.py`](../core/asset_extraction/document_store.py), gestisce in modo thread-safe e confinato su disco i file sorgente `.txt` e `.md` utilizzati per l'estrazione degli asset.

- **Costante di classe:** `ALLOWED_EXTENSIONS = (".txt", ".md")`.

### `__init__`

```python
def __init__(self, docs_dir: str, workspace_id: Optional[str] = None)
```

- Crea `self._lock = threading.RLock()`.
- Se `workspace_id` è valorizzato e non vuoto:
  - Sanitizza l'identificativo tramite `re.sub(r"[^a-zA-Z0-9._-]", "_", workspace_id.strip()).strip("._-")`. Se vuoto solleva `ValueError("Invalid workspace_id.")`.
  - Risolve `base_real = os.path.realpath(docs_dir)` e `ws_real = os.path.realpath(os.path.join(base_real, sanitized_ws))` e verifica via `os.path.commonpath([base_real, ws_real])` che `ws_real` sia strettamente interno a `base_real` (altrimenti solleva `ValueError("Invalid workspace_id path.")`).
- Se `workspace_id` è `None` (come nella chiamata di `app.py`, che passa già `ws_paths["system_documents_dir"]`), usa direttamente `self.docs_dir = docs_dir`.
- Crea la directory con `os.makedirs(self.docs_dir, exist_ok=True)`.

### `_resolve_confined_path`

```python
def _resolve_confined_path(self, safe_filename: str) -> Optional[str]
```

Risolve `os.path.realpath(os.path.join(base_real, safe_filename))` e restituisce il percorso solo se `os.path.commonpath([base_real, target_real]) == base_real` e `target_real != base_real`; altrimenti restituisce `None`.

### `save_uploaded_documents`

```python
def save_uploaded_documents(self, text_sources: List[Dict[str, str]]) -> int
```

- **Parametri:** lista di dizionari `{"content": str, "source_name": str}`.
- **Valore di ritorno:** numero di file effettivamente salvati.
- **Comportamento interno:** sotto `self._lock`, garantisce l'esistenza di `self.docs_dir`, ignora contenuti vuoti, estrae `os.path.basename(raw_name.strip()) or "document.txt"`, appende `.txt` se l'estensione non rientra in `ALLOWED_EXTENSIONS`, verifica il path confinement tramite `_resolve_confined_path` e scrive ogni file in modo atomico tramite `tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.docs_dir, delete=False, prefix=".tmp_")` seguito da `os.replace(tmp_path, target_path)`. In caso di errore rimuove l'eventuale file temporaneo prima di rilanciare l'eccezione.

### `list_documents`

```python
def list_documents(self) -> List[str]
```

Sotto `self._lock`, restituisce l'elenco ordinato alfabeticamente dei file regolari in `self.docs_dir` con estensione `.txt` o `.md`.

### `delete_document`

```python
def delete_document(self, filename: str) -> bool
```

Rifiuta input vuoti, nomi contenenti separatori di percorso (`os.path.basename(stripped) != stripped`) oppure `.` e `..`. Verifica il confinamento con `_resolve_confined_path`, controlla `os.path.isfile(target_path)` e rimuove il file sotto `self._lock`.

### `_read_text_file` e `load_documents_text`

```python
@staticmethod
def _read_text_file(fpath: str) -> str

def load_documents_text(self, extra_text: str = "") -> str
```

- `_read_text_file` legge i byte grezzi del file e tenta la decodifica in ordine `utf-8-sig` -> `cp1252`, ricorrendo infine a `utf-8` con `errors="replace"`.
- `load_documents_text` raccoglie prima `extra_text.strip()` (se presente), poi scorre tutti i file ammessi in `self.docs_dir` in ordine alfabetico sotto `self._lock`, li legge con `_read_text_file` e li concatena con `"\n\n"`.

---

## Interazioni con gli Altri Moduli

- **`app.py`:** `get_workspace_services` istanzia un `AssetExtractor` per ciascun workspace passando `chain_factory` condivisa e `docs_dir=ws_paths["system_documents_dir"]`.
- **`ui/sidebar.py`:** gestisce caricamento, elenco ed eliminazione dei documenti di sistema tramite `extractor.save_uploaded_documents`, `extractor.list_documents` e `extractor.delete_document`.
- **`ui/tab_assets.py`:** permette di scegliere `state.asset_extraction_mode` (`"contextual"` o `"clustering"`), esegue `extractor.extract_assets_pipeline(extra_text=..., general_context=state.general_context, mode=...)` e unisce i risultati nell'inventario esistente tramite `merge_extracted_assets` (`ui/helpers.py`).
- **`llm_handler/handlers/asset_extract.py`:** invocato da `RiskAgentExecutor` sull'intent `IntentType.ASSET_EXTRACT`, esegue `extractor.extract_assets_pipeline(general_context=state.general_context, mode=state.asset_extraction_mode)` (usando `state.general_context` come `extra_text` di fallback se non sono presenti file in `docs_dir`) e restituisce un riepilogo testuale con le metriche della pipeline.
