# Catene LLM, Motore di Risk Assessment e Formattazione (`core/llm_chains.py`, `core/risk_analyzer.py`, `llm_handler/formatting.py`)

Questo documento descrive nel dettaglio la costruzione modulare delle catene LangChain tramite `LLMChainFactory`, la pipeline di valutazione del rischio implementata da `RiskAnalyzer` (classificazione preventiva/mitigativa dei controlli, valutazione multi-run di Likelihood e Impact con moda conservativa e sintesi delle motivazioni, esecuzione sequenziale o parallela, gestione degli errori) e la mappatura visiva degli indicatori di rischio tramite `get_risk_indicator`.

**Riferimenti correlati:**
- Configurazione parametri LLM e concorrenza: [`01_config_models_prompts.md`](./01_config_models_prompts.md) ([`config.py`](../config.py))
- Modelli Pydantic e prompt di sistema: [`01_config_models_prompts.md`](./01_config_models_prompts.md) ([`models.py`](../models.py), [`core/schemas.py`](../core/schemas.py), [`prompt.py`](../prompt.py))
- Motore di retrieval semantico: [`03_rag_engine.md`](./03_rag_engine.md) ([`core/rag_engine.py`](../core/rag_engine.py))
- Orchestrazione conversazionale e UI: [`app.py`](../app.py), [`ui/tab_report.py`](../ui/tab_report.py), [`llm_handler/handlers/`](../llm_handler/handlers/)

---

## 1. Panoramica Architetturale

Il flusso di valutazione del rischio separa nettamente tre responsabilità:

1. **Costruzione dei client e delle catene (`LLMChainFactory` in [`core/llm_chains.py`](../core/llm_chains.py)):** incapsula le impostazioni del modello Ollama (`ChatOllama`) e assembla oggetti `Runnable` combinando `ChatPromptTemplate`, variabili parziali con esempi few-shot e output strutturati Pydantic (`.with_structured_output(...)`).
2. **Motore di valutazione (`RiskAnalyzer` in [`core/risk_analyzer.py`](../core/risk_analyzer.py)):** coordina il recupero di contesto dal `RAGEngine`, la sanificazione anti-prompt-injection (`prompt.sanitize_xml_content`), i retry automatici tramite `tenacity`, la classificazione delle misure di sicurezza e il calcolo consolidato di `likelihood`, `impact` e `risk_factor` su singola minaccia o in batch.
3. **Presentazione qualitativa (`get_risk_indicator` in [`llm_handler/formatting.py`](../llm_handler/formatting.py)):** traduce il valore numerico `risk_factor` (intervallo `1`–`25`) in un'icona e in un'etichetta descrittiva standardizzata per chat e report UI.

In [`app.py`](../app.py), `get_core_services()` istanzia un'unica `LLMChainFactory()` condivisa globalmente tramite `@st.cache_resource`, mentre `get_workspace_services(_chain_factory, ws_id)` crea un'istanza dedicata di `RiskAnalyzer` per ogni workspace isolato.

---

## 2. `core/llm_chains.py` — `LLMChainFactory`

La classe `LLMChainFactory` centralizza la creazione dei client `ChatOllama` e di tutte le 9 catene LangChain utilizzate da analisi del rischio, routing conversazionale, Q&A RAG ed estrazione degli asset, evitando istanziazioni globali rigide all'import del modulo.

### 2.1 Costruttore `__init__`

```python
class LLMChainFactory:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        temperature: float = TEMPERATURE,
        base_url: str = BASE_URL,
        num_ctx: Optional[int] = None,
        request_timeout: Optional[float] = None,
    ) -> None
```

- **Parametri:**
  - `model_name`: nome del modello Ollama (default `config.MODEL_NAME`).
  - `temperature`: temperatura di campionamento predefinita (default `config.TEMPERATURE`).
  - `base_url`: URL base del server Ollama (default `config.BASE_URL`).
  - `num_ctx`: dimensione massima della finestra di contesto. Se `None`, legge `getattr(config, "LLM_NUM_CTX", 8192)`.
  - `request_timeout`: timeout HTTP in secondi per le richieste al server Ollama. Se `None`, legge `getattr(config, "LLM_REQUEST_TIMEOUT", 120.0)`.
- **Attributi inizializzati:** `self.model_name`, `self.temperature`, `self.base_url`, `self.num_ctx: int`, `self.request_timeout: float`.

### 2.2 Metodo `get_llm`

```python
def get_llm(
    self,
    num_predict: int = 800,
    json_format: bool = False,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
    num_ctx: Optional[int] = None,
) -> ChatOllama
```

- **Parametri:**
  - `num_predict`: numero massimo di token generabili per risposta (default `800`).
  - `json_format`: se `True`, aggiunge `"format": "json"` ai parametri di `ChatOllama`.
  - `temperature`: override opzionale della temperatura; se `None`, usa `self.temperature`.
  - `seed`: seed opzionale per favorire la riproducibilità delle generazioni; viene incluso in `kwargs` solo se diverso da `None`.
  - `num_ctx`: override opzionale della finestra di contesto; se `None`, usa `self.num_ctx`.
- **Valore di ritorno:** nuova istanza configurata di `langchain_ollama.ChatOllama`.
- **Logica interna:** costruisce `kwargs` includendo sempre `client_kwargs={"timeout": self.request_timeout}` per evitare blocchi indefiniti in caso di lentezza o mancata risposta del server Ollama.

### 2.3 Catalogo delle 9 Factory di Catene

Tutte le factory restituiscono un oggetto `Runnable[Any, Any]` costruito attraverso il builder interno `_build_chain(system_prompt, human_prompt, schema_cls=None, partials=None, **llm_kwargs)` usando l'operatore pipe LCEL (`ChatPromptTemplate | llm[.with_structured_output(...)]`). I prompt con esempi few-shot utilizzano `.partial(...)` per pre-popolare gli esempi prima dell'invocazione. Il retry con `tenacity` è centralizzato in `core/llm_utils.py` (`invoke_with_retry`), condiviso con `RiskAnalyzer`, `ContextualAssetStrategy`, `invoke_structured_prompt` e `handle_rag_info`.

| Metodo                                    | Configurazione `get_llm(...)`                                                       | Prompt di Sistema & Umano (`prompt.py`)                                                  | Variabili `.partial(...)`                               | Output / Schema (`core/schemas.py`)                   | Chiavi Input Attese al `.invoke(...)`                                                                                               |
| :---------------------------------------- | :---------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------- | :------------------------------------------------------ | :---------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| `get_classification_chain()`              | Default (`num_predict=800`)                                                         | `CLASSIFICATION_SYSTEM_PROMPT` + `HUMAN_PROMPT_CLASSIFICATION`                           | `classification_examples=CLASSIFICATION_EXAMPLES`       | `.with_structured_output(TypeOfMeasures)`             | `rag_context`, `threat`, `affected_assets`, `security_measures`                                                                     |
| `get_likelihood_chain()`                  | Default (`num_predict=800`)                                                         | `LIKELIHOOD_SYSTEM_PROMPT` + `HUMAN_PROMPT_LIKELIHOOD`                                   | `likelihood_examples=LIKELIHOOD_EXAMPLES`               | `.with_structured_output(LikelihoodOutput)`           | `general_context`, `analyst_custom_rules`, `rag_context`, `threat`, `affected_assets`, `security_measures`                          |
| `get_impact_chain()`                      | Default (`num_predict=800`)                                                         | `IMPACT_SYSTEM_PROMPT` + `HUMAN_PROMPT_IMPACT`                                           | `impact_examples=IMPACT_EXAMPLES`                       | `.with_structured_output(ImpactOutput)`               | `general_context`, `analyst_custom_rules`, `rag_context`, `threat`, `affected_assets`, `security_measures`                          |
| `get_synthesis_chain()`                   | Default (`num_predict=800`)                                                         | `SYNTHESIS_SYSTEM_PROMPT` + `HUMAN_PROMPT_SYNTHESIS`                                     | —                                                       | `.with_structured_output(SynthesisOutput)`            | `threat`, `type`, `final_score`, `reasonings`                                                                                       |
| `get_intent_chain()`                      | `num_predict=300`                                                                   | `INTENT_SYSTEM_PROMPT` + `HUMAN_PROMPT_USER_INPUT`                                       | `intent_examples=INTENT_EXAMPLES`                       | `.with_structured_output(IntentOutput)`               | `input`                                                                                                                             |
| `get_rag_info_chain()`                    | Default (`num_predict=800`)                                                         | `RAG_INFO_SYSTEM_PROMPT` + `HUMAN_PROMPT_RAG_INFO`                                       | —                                                       | Testo libero (`tmpl \| llm`, senza structured output) | `general_context`, `rag_context`, `user_input` *(la cronologia formattata viene preposta dentro `user_input` da `handle_rag_info`)* |
| `get_asset_extraction_chain()`            | `num_predict=2048`, `temperature=0.0`, `seed=42`, `num_ctx=max(self.num_ctx, 8192)` | `ASSET_EXTRACTION_SYSTEM_PROMPT` + `HUMAN_PROMPT_ASSET_EXTRACTION`                       | `asset_extraction_examples=ASSET_EXTRACTION_EXAMPLES`   | `.with_structured_output(AssetExtractionOutput)`      | `general_context`, `clusters_text`                                                                                                  |
| `get_asset_description_chain()`           | `num_predict=2048`, `temperature=0.0`, `seed=42`, `num_ctx=max(self.num_ctx, 8192)` | `ASSET_DESCRIPTION_SYSTEM_PROMPT` + `HUMAN_PROMPT_ASSET_DESCRIPTION`                     | `asset_description_examples=ASSET_DESCRIPTION_EXAMPLES` | `.with_structured_output(AssetDescriptionsOutput)`    | `general_context`, `document_context`, `assets_list`                                                                                |
| `get_contextual_asset_extraction_chain()` | `num_predict=2048`, `temperature=0.0`, `seed=42`, `num_ctx=max(self.num_ctx, 8192)` | `CONTEXTUAL_ASSET_EXTRACTION_SYSTEM_PROMPT` + `HUMAN_PROMPT_CONTEXTUAL_ASSET_EXTRACTION` | `contextual_asset_examples=CONTEXTUAL_ASSET_EXAMPLES`   | `.with_structured_output(AssetDescriptionsOutput)`    | `general_context`, `document_context`                                                                                               |

#### Dettaglio delle 9 Factory

1. **`get_classification_chain(self) -> Runnable[Any, Any]`**
   - Usa `self.get_llm()` con impostazioni standard.
   - Prepara il template con `CLASSIFICATION_SYSTEM_PROMPT` e `HUMAN_PROMPT_CLASSIFICATION`, applicando `classification_examples`.
   - Vincola l'output a `core_schemas.TypeOfMeasures` (lista di `MeasureAnalysis` con flag e rationale preventivi/mitigativi).
2. **`get_likelihood_chain(self) -> Runnable[Any, Any]`**
   - Usa `self.get_llm()` e `LIKELIHOOD_SYSTEM_PROMPT` + `HUMAN_PROMPT_LIKELIHOOD` con `likelihood_examples`.
   - Vincola l'output a `core_schemas.LikelihoodOutput` (`likelihood_score` in `1..5` e `likelihood_reasoning`).
3. **`get_impact_chain(self) -> Runnable[Any, Any]`**
   - Usa `self.get_llm()` e `IMPACT_SYSTEM_PROMPT` + `HUMAN_PROMPT_IMPACT` con `impact_examples`.
   - Vincola l'output a `core_schemas.ImpactOutput` (`impact_score` in `1..5` e `impact_reasoning`).
4. **`get_synthesis_chain(self) -> Runnable[Any, Any]`**
   - Usa `self.get_llm()` e `SYNTHESIS_SYSTEM_PROMPT` + `HUMAN_PROMPT_SYNTHESIS`.
   - Vincola l'output a `core_schemas.SynthesisOutput` (`synthesized_reasoning`).
5. **`get_intent_chain(self) -> Runnable[Any, Any]`**
   - Limita la generazione a `num_predict=300` poiché il routing dell'intento richiede un JSON compatto.
   - Usa `INTENT_SYSTEM_PROMPT` + `HUMAN_PROMPT_USER_INPUT` con `intent_examples` e vincola l'output a `core_schemas.IntentOutput`.
6. **`get_rag_info_chain(self) -> Runnable[Any, Any]`**
   - È l'unica catena che restituisce direttamente `tmpl | llm` senza `.with_structured_output(...)`, poiché produce risposte discorsive in linguaggio naturale per il Q&A documentale.
7. **`get_asset_extraction_chain(self) -> Runnable[Any, Any]`**
   - Imposta generazione deterministica e ad alta capacità (`num_predict=2048`, `temperature=0.0`, `seed=42`, `num_ctx=max(self.num_ctx, 8192)`).
   - Valuta cluster semantici nella strategia `clustering` producendo `core_schemas.AssetExtractionOutput`.
8. **`get_asset_description_chain(self) -> Runnable[Any, Any]`**
   - Condivide gli stessi parametri LLM deterministici (`num_predict=2048`, `temperature=0.0`, `seed=42`, `num_ctx=max(self.num_ctx, 8192)`).
   - Genera descrizioni contestualizzate per gli asset estratti tramite `core_schemas.AssetDescriptionsOutput`.
9. **`get_contextual_asset_extraction_chain(self) -> Runnable[Any, Any]`**
   - Condivide i medesimi parametri LLM deterministici (`num_predict=2048`, `temperature=0.0`, `seed=42`, `num_ctx=max(self.num_ctx, 8192)`).
   - Esegue l'estrazione diretta contestuale di nomi e descrizioni da chunk di testo tramite `core_schemas.AssetDescriptionsOutput`.

---

## 3. `core/risk_analyzer.py` — `RiskEvaluationError` e `RiskAnalyzer`

### 3.1 Eccezione `RiskEvaluationError`

```python
class RiskEvaluationError(RuntimeError):
    """Sollevata quando la valutazione LLM di Likelihood o Impact fallisce dopo i retry."""
```

Eredita da `RuntimeError` e viene sollevata da `evaluate_likelihood` ed `evaluate_impact` quando l'invocazione della catena fallisce anche dopo l'esaurimento dei tentativi configurati o restituisce un tipo inatteso. Consente a `evaluate_single_threat` di distinguere i fallimenti LLM critici e decidere tra propagazione (`raise_on_error=True`) o rollback sicuro sullo stato del `ThreatRecord`.

### 3.2 Costruttore `RiskAnalyzer.__init__`

```python
class RiskAnalyzer:
    def __init__(
        self,
        chain_factory: LLMChainFactoryProtocol,
        rag_engine: KnowledgeBaseProtocol,
        max_retries: int = 2,
        retry_wait_seconds: float = 0.5,
        parallel_enabled: Optional[bool] = None,
        max_workers: Optional[int] = None,
    ) -> None
```

- **Parametri:**
  - `chain_factory`: istanza di `LLMChainFactory` usata per costruire le 4 catene principali di valutazione.
  - `rag_engine`: istanza di `RAGEngine` usata per recuperare il contesto semantico.
  - `max_retries`: numero massimo di tentativi per singola invocazione LLM; normalizzato con `max(1, max_retries)` (default `2`).
  - `retry_wait_seconds`: attesa base in secondi tra i retry; normalizzata con `max(0.0, retry_wait_seconds)` (default `0.5`).
  - `parallel_enabled`: abilita il `ThreadPoolExecutor` sulle iterazioni di Likelihood e Impact. Se `None`, usa `getattr(config, "LLM_PARALLEL_ENABLED", False)`.
  - `max_workers`: numero massimo di thread worker; se `None`, legge `getattr(config, "LLM_MAX_WORKERS", 2)`. Normalizzato con `max(1, configured_workers)`.
- **Inizializzazione catene:** pre-costruisce e memorizza `self.classification_chain`, `self.likelihood_chain`, `self.impact_chain` e `self.synthesis_chain`.

### 3.3 `_invoke_with_retry`

```python
def _invoke_with_retry(self, chain: Any, payload: Dict[str, Any]) -> Any
```

- **Parametri:** `chain` (oggetto `Runnable` o mock con metodo `.invoke(payload)`), `payload` (dizionario di input del prompt).
- **Valore di ritorno:** risultato restituito da `chain.invoke(payload)`.
- **Logica interna:** delega a `core.llm_utils.invoke_with_retry(chain, payload, max_retries=self.max_retries, retry_wait_seconds=self.retry_wait_seconds)` che configura `tenacity` (`wait_exponential` se `retry_wait_seconds > 0`, altrimenti `wait_none()`), applica `stop_after_attempt(max(1, max_retries))` con `reraise=True` e solleva `ValueError("LLM returned empty structured output (None).")` se `res is None`.

### 3.4 `_select_conservative_mode`

```python
@staticmethod
def _select_conservative_mode(scores: List[int]) -> int
```

- **Parametri:** `scores` — lista non vuota di punteggi interi (`1`–`5`).
- **Valore di ritorno:** intero rappresentante la moda statistica più conservativa.
- **Logica interna e edge case:**
  1. Se `scores` è vuota, solleva `ValueError("Cannot compute conservative mode of an empty score list.")`.
  2. Calcola tutte le mode tramite `statistics.multimode(scores)`.
  3. Restituisce `max(modes)`: in caso di parità tra più valori modali (es. `[2, 4]`), adotta l'approccio conservativo tipico del risk assessment scegliendo il punteggio di rischio più elevato (`4`).

### 3.5 `_consolidate_dimension`

```python
def _consolidate_dimension(
    self,
    threat: str,
    dimension_name: str,
    scores: List[int],
    reasonings: List[str],
) -> Tuple[int, str]
```

- **Parametri:** `threat` (nome della minaccia), `dimension_name` (`"Likelihood"` o `"Impact"`), `scores` (lista dei punteggi raccolti nelle `num_iterations` esecuzioni), `reasonings` (lista parallela delle motivazioni).
- **Valore di ritorno:** tupla `(final_score, final_reasoning)`.
- **Logica interna:**
  1. Se `scores` è vuota, solleva `ValueError`.
  2. **Fast path single-run (`len(scores) == 1`):** restituisce direttamente `(scores[0], reasonings[0])` senza invocare la catena di sintesi.
  3. **Multi-run:** calcola `final_score = self._select_conservative_mode(scores)`.
  4. Filtra le motivazioni coerenti con il punteggio finale: `valid_reasons = [r for r, s in zip(reasonings, scores) if s == final_score]`.
  5. Se `len(valid_reasons) == 1`, restituisce `(final_score, valid_reasons[0])` evitando una chiamata LLM superflua.
  6. Altrimenti delega a `self.synthesize_reasoning(threat, dimension_name, final_score, valid_reasons)` per generare una giustificazione unificata e coerente con `final_score`.

### 3.6 `_measure_matches`

```python
@staticmethod
def _measure_matches(measure_name: str, measures_lower: str) -> bool
```

- **Scopo:** filtro anti-allucinazione per verificare che una misura restituita dall'LLM (`measure_name`) corrisponda effettivamente alla stringa di input originale (`measures_lower`, già convertita in minuscolo).
- **Criteri applicati in ordine:**
  1. Pulizia `cleaned = measure_name.strip().lower()`; se vuota, ritorna `False`.
  2. **Match esatto per sottostringa:** se `cleaned in measures_lower`, ritorna `True`.
  3. **Match per acronimo:** estrae le parole (`re.findall(r"\w+", cleaned)`); se ci sono almeno 2 parole, costruisce l'acronimo con le iniziali (`"".join(w[0] for w in words)`). Se l'acronimo ha almeno 2 caratteri ed è presente come parola intera (`\b<acronym>\b`) in `measures_lower`, ritorna `True`.
  4. **Match parziale sui token:** estrae i token di almeno 3 caratteri (`re.findall(r"\w{3,}", cleaned)`); se non ve ne sono, ritorna `False`. Conta quanti token compaiono in `measures_lower` e ritorna `True` se la frazione `matched / len(tokens) >= 0.6` (almeno il 60% dei token).

### 3.7 `classify_security_measures`

```python
def classify_security_measures(
    self, threat: str, assets: str, measures: str
) -> Tuple[str, str]
```

- **Parametri:** `threat` (nome/descrizione minaccia), `assets` (asset coinvolti), `measures` (stringa con le misure di sicurezza).
- **Valore di ritorno:** tupla `(preventive_str, mitigative_str)`.
- **Logica passo-passo:**
  1. **Assenza misure:** se `measures.strip().lower()` è in `("", "none", "n/d", "n/a")`, restituisce subito `("None", "None")` senza invocare RAG o LLM.
  2. **Retrieval RAG:** interroga `self.rag_engine.retrieve_context(f"Security Measures: {measures} | Threat: {threat}")` (con `k=3` di default).
  3. **Sanificazione e invocazione:** applica `prompt.sanitize_xml_content` a `rag_context`, `threat`, `affected_assets` e `security_measures` ed invoca `self.classification_chain` tramite `_invoke_with_retry`.
  4. **Filtro anti-allucinazione:** mantiene solo gli elementi `m` in `res_class.measures` con `m.measure_name` valorizzato e validato da `self._measure_matches(m.measure_name, measures.lower())`.
  5. **Fallback conservativo su lista filtrata vuota:** se `valid_measures` è vuota nonostante un input valorizzato, registra un warning e restituisce `(measures, measures)` in modo che le misure originali vengano considerate sia nella valutazione di Likelihood sia in quella di Impact senza perdere controlli reali.
  6. **Separazione Preventive/Mitigative:** costruisce `prev_list` (`m.is_preventive`) e `mit_list` (`m.is_mitigative`), unendoli con `", "` oppure `"None"` se la rispettiva lista è vuota. Una misura può comparire in entrambe le categorie se sia `is_preventive` sia `is_mitigative` sono `True`.
  7. **Gestione errori:** qualsiasi eccezione durante retrieval o invocazione viene loggata con `logger.warning` e attiva il fallback conservativo `(measures, measures)`.
- **Chiamanti:** `evaluate_single_threat` (quando `reclassify_measures=True`) e `llm_handler/handlers/change_applier.py` (in `apply_discussion_changes` quando l'utente modifica solo le misure senza forzare un ricalcolo completo).

### 3.8 `evaluate_likelihood` ed `evaluate_impact`

```python
def evaluate_likelihood(
    self,
    threat: str,
    assets: str,
    preventive_measures: str,
    rag_context: str,
    rules_l: str,
    general_context: str,
) -> LikelihoodOutput
```

```python
def evaluate_impact(
    self,
    threat: str,
    assets: str,
    mitigative_measures: str,
    rag_context: str,
    rules_i: str,
    general_context: str,
) -> ImpactOutput
```

- **Logica interna comune:**
  1. Applica `prompt.sanitize_xml_content` a tutti i campi testuali passati nel payload (`general_context`, `rag_context`, `threat`, `affected_assets`, `security_measures` — rispettivamente `preventive_measures` o `mitigative_measures` — e `analyst_custom_rules`).
  2. Invoca `self.likelihood_chain` o `self.impact_chain` tramite `self._invoke_with_retry`.
  3. Verifica strettamente il tipo restituito (`isinstance(res, LikelihoodOutput)` / `isinstance(res, ImpactOutput)`), sollevando `TypeError` in caso contrario.
  4. **Gestione errori:** cattura qualsiasi eccezione, logga con `logger.error` e la incapsula in `RiskEvaluationError(...) from e`.

### 3.9 `synthesize_reasoning`

```python
def synthesize_reasoning(
    self, threat: str, type_score: str, final_score: int, reasonings: List[str]
) -> str
```

- **Parametri:** `threat`, `type_score` (`"Likelihood"` o `"Impact"`), `final_score` (`1`–`5`), `reasonings` (lista delle motivazioni coerenti col punteggio modale).
- **Valore di ritorno:** stringa sintetica generata dall'LLM.
- **Logica e fallback:**
  1. Sanifica ogni motivazione in `reasonings` con `sanitize_xml_content` e le formatta come elenco puntato (`- ...`).
  2. Sanifica `threat` ed invoca `self.synthesis_chain` tramite `_invoke_with_retry`.
  3. Restituisce `res.synthesized_reasoning`.
  4. In caso di eccezione, registra un warning e ripiega su `reasonings[0]` (se `reasonings` non è vuota) oppure su `"Calculation error during synthesis."`.

### 3.10 `evaluate_single_threat`

```python
def evaluate_single_threat(
    self,
    record: ThreatRecord,
    general_context: str,
    rules_l: str,
    rules_i: str,
    num_iterations: int = 1,
    reclassify_measures: bool = True,
    eval_likelihood: bool = True,
    eval_impact: bool = True,
    raise_on_error: bool = False,
) -> ThreatRecord
```

- **Parametri:**
  - `record`: oggetto `ThreatRecord` da valutare e aggiornare in-place (viene anche restituito).
  - `general_context`: descrizione testuale del sistema/contesto generale.
  - `rules_l`, `rules_i`: regole personalizzate dell'analista rispettivamente per Likelihood e Impact.
  - `num_iterations`: numero di valutazioni indipendenti per dimensione (default `1`; tipicamente `1`–`10` da `SessionStateData.num_iterations`).
  - `reclassify_measures`: se `True`, richiama `classify_security_measures`; se `False`, riutilizza `record.preventive_measures` e `record.mitigative_measures` già presenti (usato ad esempio da `discuss.py` quando non cambiano le misure).
  - `eval_likelihood`, `eval_impact`: flag booleani per valutare selettivamente solo una dimensione o entrambe.
  - `raise_on_error`: se `True`, rilancia `RiskEvaluationError` invece di eseguire il rollback silenzioso sul record.
- **Comportamento passo-passo:**
  1. **Snapshot iniziale:** salva `orig_l`, `orig_i`, `orig_rf`, `orig_l_reasoning` e `orig_i_reasoning` per eventuale rollback.
  2. **Classificazione misure:** determina `prev_str` e `mit_str` (via `classify_security_measures` o dai campi esistenti del `record`).
  3. **Retrieval RAG separato (`k=6`):**
     - Se `eval_likelihood` è `True`, esegue `retrieve_context(f"Threat: {record.threat} | Assets: {record.affected_assets} | Preventive Measures: {prev_str}", k=6)`.
     - Se `eval_impact` è `True`, esegue `retrieve_context(f"Threat: {record.threat} | Assets: {record.affected_assets} | Mitigative Measures: {mit_str}", k=6)`.
  4. **Esecuzione delle `num_iterations` run:**
     - **Modalità parallela (`self.parallel_enabled and self.max_workers > 1 and eval_likelihood and eval_impact`):** crea un `ThreadPoolExecutor(max_workers=self.max_workers)` e sottomette tutte le `num_iterations` chiamate a `evaluate_likelihood` (`l_futures`) e tutte le `num_iterations` chiamate a `evaluate_impact` (`i_futures`). Raccoglie poi prima i risultati di `l_futures` (impostando `failed_dimension = "likelihood"`) e successivamente quelli di `i_futures` (`failed_dimension = "impact"`).
     - **Modalità sequenziale (altrimenti):** esegue un ciclo `for _ in range(num_iterations)` valutando in sequenza Likelihood (se abilitata) e Impact (se abilitata), tracciando `failed_dimension` prima di ciascuna chiamata.
  5. **Gestione `RiskEvaluationError` (Rollback & `EvaluationStatus.ERROR`):**
     - Se `raise_on_error` è `True`, rilancia immediatamente l'eccezione.
     - Altrimenti ripristina `record.likelihood = orig_l`, `record.impact = orig_i`, `record.risk_factor = orig_rf`.
     - Costruisce `error_reasoning = f"[LLM EVALUATION ERROR] {err}"`. Tramite l'helper locale `_should_replace_reasoning(existing)`, sostituisce il reasoning della dimensione fallita (o delle dimensioni valutate se `failed_dimension` è ignota) **solo** se il valore precedente era vuoto o `DEFAULT_PENDING_REASONING` (`"Pending evaluation."`); se esisteva già una motivazione valida precedente, la preserva insieme ai punteggi originali.
     - Imposta `record.status = EvaluationStatus.ERROR` (con fallback sicuro alla stringa `"ERROR"` se necessario) e `record.error_message = str(err)`, quindi restituisce `record`.
  6. **Consolidamento e aggiornamento finale:**
     - Se `eval_likelihood`, consolida `(l_scores, l_reasons)` con `_consolidate_dimension(..., "Likelihood", ...)` e aggiorna `record.likelihood` e `record.likelihood_reasoning`.
     - Se `eval_impact`, consolida `(i_scores, i_reasons)` con `_consolidate_dimension(..., "Impact", ...)` e aggiorna `record.impact` e `record.impact_reasoning`.
     - Calcola `record.risk_factor = record.likelihood * record.impact`, aggiorna `record.preventive_measures = prev_str` e `record.mitigative_measures = mit_str`.
     - Imposta `record.status = EvaluationStatus.EVALUATED` e `record.error_message = None`, quindi restituisce `record`.
- **Chiamanti:** `evaluate_list_of_threats`, `ui/tab_report.py`, `llm_handler/handlers/single_threat.py` e `llm_handler/handlers/change_applier.py`.

### 3.11 `evaluate_list_of_threats`

```python
def evaluate_list_of_threats(
    self,
    threat_list: List[ThreatRecord],
    general_context: str,
    rules_l: str,
    rules_i: str,
    num_iterations: int = 1,
    raise_on_error: bool = False,
    progress_callback: Optional[Callable[[int, int, ThreatRecord], None]] = None,
) -> List[ThreatRecord]
```

- **Parametri:** lista di `ThreatRecord`, contesto, regole, `num_iterations`, `raise_on_error` e callback opzionale `progress_callback(done, total, evaluated_record)`.
- **Valore di ritorno:** nuova lista `results: List[ThreatRecord]` nell'ordine di input.
- **Comportamento:** itera su `threat_list`, richiama `self.evaluate_single_threat(...)` per ogni elemento, aggiunge il record valutato a `results` e, se `progress_callback` è valorizzato, lo invoca immediatamente con `(idx + 1, total, evaluated_record)` per aggiornare barre di avanzamento live (es. `st.progress` in `ui/tab_report.py`).
- **Chiamanti:** `ui/tab_report.py` (`_run_batch_evaluation`), `llm_handler/handlers/batch.py` (`handle_batch_assessment`) e `llm_handler/handlers/reevaluate.py` (`handle_reevaluate_filtered`).

---

## 4. `llm_handler/formatting.py` — Indicatori di Rischio e Formattazione Markdown

Oltre a `get_risk_indicator(risk_factor: int) -> tuple[str, str]`, [`llm_handler/formatting.py`](../llm_handler/formatting.py) centralizza tutte le funzioni pure di rendering Markdown condivise tra gli handler (`format_threat_state`, `format_single_threat_result`, `format_assessment_summary_list`, `format_candidate_selection_prompt`, `format_final_discussion_summary`).

| Condizione su `risk_factor` | Icona | Etichetta testuale |
| :--- | :--- | :--- |
| `risk_factor <= 3` | `"🟢"` | `"Very low"` |
| `4 <= risk_factor <= 6` | `"🟡"` | `"Low"` |
| `7 <= risk_factor <= 12` | `"🟠"` | `"Medium"` |
| `13 <= risk_factor <= 16` | `"🔴"` | `"High"` |
| `risk_factor > 16` | `"🚨"` | `"Very high"` |

- **Chiamanti verificati nel codebase:**
  - `ui/tab_report.py` (rendering elenco minacce nel report)
  - `llm_handler/handlers/batch.py` (riepilogo batch assessment)
  - `llm_handler/handlers/reevaluate.py` (riepilogo rivalutazione filtrata)
  - `llm_handler/handlers/single_threat.py` (esito analisi singola minaccia)
  - `llm_handler/handlers/discuss.py` (visualizzazione stato minaccia e riepilogo finale discussione)

---

## 5. Diagramma di Sequenza — Valutazione Multi-Run di una Singola Minaccia

Il diagramma seguente illustra il flusso completo di `evaluate_single_threat` con `num_iterations > 1` (N iterazioni), includendo classificazione misure, retrieval RAG separato (`k=6`), esecuzione delle run (parallela o sequenziale), selezione della moda conservativa, sintesi LLM delle motivazioni e gestione di successo o rollback.

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Chiamante (UI / Handler)
    participant RA as RiskAnalyzer
    participant RAG as RAGEngine
    participant Chain as LLMChainFactory Chains
    participant Rec as ThreatRecord

    Caller->>RA: evaluate_single_threat(record, context, rules_l, rules_i, num_iterations=N)
    RA->>Rec: Snapshot orig_l, orig_i, orig_rf, reasonings

    alt reclassify_measures == True
        RA->>RA: classify_security_measures(threat, assets, measures)
        opt measures non vuote / non "None"
            RA->>RAG: retrieve_context("Security Measures: ... | Threat: ...")
            RAG-->>RA: rag_context_class
            RA->>Chain: _invoke_with_retry(classification_chain, sanitized_payload)
            Chain-->>RA: TypeOfMeasures
            RA->>RA: Filtro anti-allucinazione _measure_matches()
        end
    else reclassify_measures == False
        RA->>Rec: Riusa preventive_measures e mitigative_measures
    end

    opt eval_likelihood == True
        RA->>RAG: retrieve_context("Threat: ... | Preventive Measures: ...", k=6)
        RAG-->>RA: rag_context_l
    end
    opt eval_impact == True
        RA->>RAG: retrieve_context("Threat: ... | Mitigative Measures: ...", k=6)
        RAG-->>RA: rag_context_i
    end

    alt parallel_enabled and max_workers > 1 and eval_likelihood and eval_impact
        Note over RA,Chain: ThreadPoolExecutor sottomette N task Likelihood e N task Impact
        loop N futures Likelihood & N futures Impact
            RA->>Chain: evaluate_likelihood / evaluate_impact (_invoke_with_retry)
            Chain-->>RA: LikelihoodOutput / ImpactOutput
        end
    else Esecuzione sequenziale
        loop N iterazioni
            opt eval_likelihood
                RA->>Chain: evaluate_likelihood(...)
                Chain-->>RA: LikelihoodOutput
            end
            opt eval_impact
                RA->>Chain: evaluate_impact(...)
                Chain-->>RA: ImpactOutput
            end
        end
    end

    alt Errore LLM dopo retry (RiskEvaluationError)
        alt raise_on_error == True
            RA-->>Caller: Rilancia RiskEvaluationError
        else raise_on_error == False
            RA->>Rec: Ripristina orig_l, orig_i, orig_rf
            RA->>Rec: Aggiorna reasoning solo se vuoto / DEFAULT_PENDING_REASONING
            RA->>Rec: status = EvaluationStatus.ERROR, error_message = str(err)
            RA-->>Caller: Restituisce record in stato ERROR
        end
    else Tutte le run completate
        opt eval_likelihood
            RA->>RA: _consolidate_dimension("Likelihood", l_scores, l_reasons)
            opt N > 1
                RA->>RA: _select_conservative_mode(l_scores) -> max(multimode)
                opt piu di una motivazione coerente con final_score
                    RA->>Chain: synthesize_reasoning(...) via synthesis_chain
                    Chain-->>RA: SynthesisOutput
                end
            end
        end
        opt eval_impact
            RA->>RA: _consolidate_dimension("Impact", i_scores, i_reasons)
        end
        RA->>Rec: Aggiorna L, I, risk_factor = L * I, preventive/mitigative, status = EVALUATED, error_message = None
        RA-->>Caller: Restituisce ThreatRecord valutato
    end
```
