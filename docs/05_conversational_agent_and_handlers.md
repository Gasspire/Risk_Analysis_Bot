# Agente Conversazionale, Macchina a Stati e Handler (`llm_handler/`)

Questo documento descrive in dettaglio il sottosistema conversazionale di **Risk Assessment Copilot (`Risk_Analysis_Bot`)**, composto dall'orchestratore [`llm_handler/executor.py`](../llm_handler/executor.py), dalle utility condivise e dagli schemi validati ([`llm_handler/handlers/common.py`](../llm_handler/handlers/common.py), [`llm_handler/handlers/schemas.py`](../llm_handler/handlers/schemas.py)), dal package [`llm_handler/handlers/`](../llm_handler/handlers/__init__.py) e dalle interazioni con la macchina a stati finiti definita in [`models.py`](../models.py).

Per la definizione dei modelli Pydantic completi e dei prompt di sistema consultare [01_config_models_prompts.md](./01_config_models_prompts.md); per i dettagli sulle catene LangChain e su `RiskAnalyzer` consultare [02_llm_chains_and_risk_analyzer.md](./02_llm_chains_and_risk_analyzer.md); per il reset conversazionale lato UI consultare [07_ui_streamlit.md](./07_ui_streamlit.md).

---

## 1. Architettura del Layer Conversazionale

Il layer `llm_handler/` funge da ponte tra l'interfaccia utente (`ui/tab_chat.py`) e i motori applicativi in `core/` (`LLMChainFactory`, `RAGEngine`, `RiskAnalyzer`, `AssetExtractor`). Il suo punto di ingresso è `RiskAgentExecutor.process_message(user_input, state)`, un orchestratore stateless rispetto alla propria istanza che riceve lo stato della sessione (`SessionStateData`), determina il flusso corretto (continuazione di un flusso multi-turno attivo oppure classificazione tramite `intent_chain`), delega l'esecuzione a uno dei 6 handler e restituisce la coppia `(output_text, updated_state)` con la `chat_history` aggiornata.

```mermaid
flowchart TD
    UI["ui/tab_chat.py (render_chat_tab)"] -->|"process_message(user_input, state)"| EX["RiskAgentExecutor (llm_handler/executor.py)"]
    EX -->|"has_pending or has_pending_selection or has_active_discussion + is_cancel_command"| CANCEL["cancel_active_flow(state) -> IDLE"]
    EX -->|"has_pending"| H_SINGLE["handle_single_threat_analysis (single_threat.py)"]
    EX -->|"has_pending_selection or has_active_discussion"| H_DISCUSS["handle_discuss_modify (discuss.py)"]
    EX -->|"IDLE -> intent_chain.invoke"| ROUTER{"IntentType"}
    ROUTER -->|"single_threat_analysis"| H_SINGLE
    ROUTER -->|"rag_info"| H_RAG["handle_rag_info (rag_info.py)"]
    ROUTER -->|"batch_assessment"| H_BATCH["handle_batch_assessment (batch.py)"]
    ROUTER -->|"reevaluate_filtered"| H_REEVAL["handle_reevaluate_filtered (reevaluate.py)"]
    ROUTER -->|"discuss_modify"| H_DISCUSS
    ROUTER -->|"asset_extract"| H_ASSET["handle_asset_extract (asset_extract.py)"]
    ROUTER -->|"unknown"| FALLBACK["Risposta di fallback (IDLE invariato)"]
```

---

## 2. Funzionamento della Macchina a Stati (`BotStateEnum`)

La conversazione multi-turno è governata da un automa a stati finiti definito tramite l'enumerazione `BotStateEnum` in [`models.py`](../models.py) e persistito all'interno di `SessionStateData` (`session.json` del workspace attivo).

### 2.1 I 5 Stati di `BotStateEnum`

`BotStateEnum` eredita da `(str, Enum)` ed espone esattamente cinque stati:

1. **`IDLE` (`"IDLE"`)**
   - **Ruolo:** stato base di attesa dell'agente. Nessun flusso multi-turno è in corso e tutte le variabili di stato transitorie dovrebbero risultare azzerate (`None`).
   - **Comportamento:** ogni messaggio in ingresso viene sanificato con `prompt.sanitize_xml_content` e classificato da `self.intent_chain` in uno dei 7 valori di `IntentType`. Gli intenti `rag_info`, `batch_assessment`, `reevaluate_filtered`, `asset_extract` e `unknown` operano esclusivamente in `IDLE` e lasciano il bot in `IDLE`. Gli intenti `single_threat_analysis` e `discuss_modify` possono invece far uscire il bot da `IDLE`.

2. **`AWAITING_THREAT_DETAILS` (`"AWAITING_THREAT_DETAILS"`)**
   - **Ruolo:** raccolta incrementale dei tre parametri obbligatori per la valutazione di una nuova minaccia (`threat`, `affected_assets`, `security_measures`).
   - **Comportamento:** `state.pending_threat` contiene un dizionario con i valori finora estratti (alcuni dei quali sono ancora `None`). Finché almeno uno dei tre campi manca, i messaggi successivi vengono instradati direttamente a `handle_single_threat_analysis` bypassando `intent_chain`, così da permettere all'utente di integrare i parametri mancanti (inclusa l'indicazione esplicita dell'assenza di misure di sicurezza tramite frasi riconosciute come `None` o `nessuna`).

3. **`AWAITING_THREAT_CONFIRMATION` (`"AWAITING_THREAT_CONFIRMATION"`)**
   - **Ruolo:** stato di conferma pre-esecuzione. Tutti e tre i parametri (`threat`, `affected_assets`, `security_measures`) sono valorizzati in `state.pending_threat`.
   - **Comportamento:** il bot mostra il riepilogo strutturato e attende dall'utente:
     - un comando di conferma esplicita (`_is_confirm_command`, es. `confirm`, `conferma`, `yes`, `ok`), che fa partire `risk_analyzer.evaluate_single_threat(...)`, aggiunge il `ThreatRecord` a `state.assessment_results`, azzera `pending_threat` e riporta `bot_state` a `IDLE`;
     - una richiesta di modifica dei parametri (es. cambio misure o asset), che aggiorna `state.pending_threat` tramite `_extract_parameters` (o `_is_explicit_no_measures`) e mantiene `bot_state` in `AWAITING_THREAT_CONFIRMATION` ripresentando il recap aggiornato;
     - un comando di annullamento (`is_cancel_command`), che scarta `pending_threat` e torna a `IDLE`.

4. **`AWAITING_THREAT_SELECTION` (`"AWAITING_THREAT_SELECTION"`)**
   - **Ruolo:** stato di disambiguazione per il flusso `discuss_modify`. Viene raggiunto quando la ricerca iniziale tramite `_find_matching_threats` individua più di un `ThreatRecord` corrispondente alla richiesta dell'analista (`len(matches) > 1`).
   - **Comportamento:** `state.pending_discussion_candidates` memorizza la lista ordinata degli `id` dei record candidati e `state.pending_discussion_input` conserva il messaggio originale dell'analista. Al turno successivo, l'utente può selezionare la minaccia tramite indice numerico (es. `1`, `#2`) oppure tramite nome esatto/parziale. Una selezione valida promuove il record scelto a `active_threat_id`, salva lo snapshot in `active_threat_backup`, transiziona a `DISCUSSING_THREAT` e riprocessa automaticamente `effective_input = state.pending_discussion_input or user_input`. Se la selezione non è valida o ambigua, il bot resta in `AWAITING_THREAT_SELECTION` riproponendo l'elenco numerato.

5. **`DISCUSSING_THREAT` (`"DISCUSSING_THREAT"`)**
   - **Ruolo:** sessione interattiva dedicata all'analisi approfondita, alla modifica di asset/misure/regole o all'override manuale dei punteggi di uno specifico `ThreatRecord` identificato da `state.active_threat_id`.
   - **Comportamento:** all'ingresso in questo stato viene salvato un deep copy immutabile del record originale in `state.active_threat_backup`. Finché la discussione è aperta, ogni messaggio (salvo comandi di annullamento o di chiusura diretta) viene inviato a `DISCUSS_MODIFY_PROMPT` insieme allo stato corrente del record e alla cronologia recente. Quando la discussione termina (via `_is_direct_close_command` o `parsed.is_finished == True`), le modifiche restano consolidate in `state.assessment_results`, viene mostrato il diff rispetto a `active_threat_backup` e il bot torna a `IDLE`. Se invece l'utente annulla con `is_cancel_command`, `cancel_active_flow` ripristina il record originale da `active_threat_backup`.

---

### 2.2 Variabili di Stato in `SessionStateData`

In [`models.py`](../models.py), `SessionStateData` mantiene sei campi dedicati alla macchina a stati conversazionale:

| Campo | Tipo Pydantic | Default | Stato/i Associato/i | Semantica e Ciclo di Vita |
| :--- | :--- | :--- | :--- | :--- |
| `bot_state` | `BotStateEnum` | `BotStateEnum.IDLE` | Tutti | Indica formalmente lo stato corrente dell'automa. |
| `pending_threat` | `Optional[Dict[str, Optional[str]]]` | `None` | `AWAITING_THREAT_DETAILS`, `AWAITING_THREAT_CONFIRMATION` | Dizionario con chiavi `"threat"`, `"affected_assets"`, `"security_measures"`. Valorizzato durante la raccolta/conferma di una singola minaccia; azzerato a `None` all'avvio dell'analisi (`_execute_single_threat_analysis`), su annullamento (`cancel_active_flow`) o su reset chat (`refresh_conversational_context`). |
| `pending_discussion_candidates` | `Optional[List[str]]` | `None` | `AWAITING_THREAT_SELECTION` | Lista degli `id` (`ThreatRecord.id`) dei record candidati in attesa di disambiguazione. Azzerata a `None` non appena il candidato viene risolto, se i record spariscono dal report, su annullamento o su reset chat. |
| `pending_discussion_input` | `Optional[str]` | `None` | `AWAITING_THREAT_SELECTION` | Copia del messaggio utente iniziale che ha innescato la disambiguazione (es. `"Change impact to 3 for ransomware"`), così da applicare subito la richiesta originale dopo che l'utente ha scelto il record target. Azzerato contestualmente a `pending_discussion_candidates`. |
| `active_threat_id` | `Optional[str]` | `None` | `DISCUSSING_THREAT` | `id` del `ThreatRecord` attualmente in discussione/modifica. Azzerato a `None` alla chiusura della discussione, su annullamento, se il record non esiste più in `assessment_results`, o su reset chat. |
| `active_threat_backup` | `Optional[ThreatRecord]` | `None` | `DISCUSSING_THREAT` | Copia profonda (`model_copy(deep=True)`) dello stato del `ThreatRecord` al momento dell'ingresso in `DISCUSSING_THREAT`. Usata sia per calcolare il diff finale (`_format_final_discussion_summary`) sia per il rollback atomico in `cancel_active_flow`. Azzerata a `None` contestualmente a `active_threat_id`. |

---

### 2.3 Logica di Precedenza in `RiskAgentExecutor.process_message`

La precedenza di routing in `RiskAgentExecutor.process_message` ([`llm_handler/executor.py`](../llm_handler/executor.py)) è costruita in modo difensivo sui **campi di stato effettivi** oltre che su `bot_state`, per evitare che l'agente resti bloccato o instradi erroneamente verso `intent_chain` durante una conversazione multi-turno.

All'inizio di `process_message(user_input, state)`, vengono calcolati tre flag booleani:

```python
has_pending = (state.pending_threat is not None) or (
    state.bot_state
    in (
        BotStateEnum.AWAITING_THREAT_DETAILS,
        BotStateEnum.AWAITING_THREAT_CONFIRMATION,
    )
)
has_pending_selection = bool(state.pending_discussion_candidates)
has_active_discussion = state.active_threat_id is not None
```

L'ordine di valutazione è rigorosamente gerarchico:

1. **Priorità 1 — Intercettazione Annullamento (`is_cancel_command`):**
   Se `has_pending or has_pending_selection or has_active_discussion` è `True` **e** `is_cancel_command(user_input)` restituisce `True`, viene invocato immediatamente `cancel_active_flow(state)`. Non viene eseguita alcuna chiamata LLM (né `intent_chain`, né `STATE_EXTRACTOR_PROMPT`, né `DISCUSS_MODIFY_PROMPT`). I due messaggi (`user` e `assistant`) vengono accodati a `chat_history` e il metodo ritorna subito.
   - *Nota:* se il bot è in `IDLE` (tutti e tre i flag sono `False`), un comando come `"stop"` o `"cancel"` **non** attiva `cancel_active_flow`, ma prosegue verso `intent_chain`.

2. **Priorità 2 — Flusso Singola Minaccia Pendente (`has_pending`):**
   Se `has_pending` è `True`, `intent` viene forzato a `IntentType.SINGLE_THREAT_ANALYSIS` ed `entities` a `{}`. L'`intent_chain` viene **completamente bypassata**: anche un messaggio generico o breve (es. `"None"`, `"Server DB"`, `"conferma"`) viene gestito nel contesto di `single_threat.py`.

3. **Priorità 3 — Selezione o Discussione Minaccia Attiva (`has_pending_selection or has_active_discussion`):**
   Se `has_pending` è `False` ma uno tra `has_pending_selection` o `has_active_discussion` è `True`, `intent` viene forzato a `IntentType.DISCUSS_MODIFY` ed `entities` a `{}`. Anche in questo caso `intent_chain` viene **bypassata**.
   - All'interno di `handle_discuss_modify` → `_resolve_discussion_target`, `state.active_threat_id` viene controllato prima di `state.pending_discussion_candidates`: ciò garantisce che, se una sessione di discussione è attiva, prevalga sempre rispetto a eventuali residui di selezione.

4. **Priorità 4 — Stato `IDLE` (Routing tramite `intent_chain`):**
   Solo quando tutti e tre i flag sono `False`, il messaggio viene sanificato tramite `prompt.sanitize_xml_content(user_input)` e passato a `self.intent_chain.invoke({"input": ...})`.
   - In caso di eccezione durante l'invocazione o il parsing di `intent_chain`, l'errore viene loggato (`logger.error("Routing error: %s", e)`) e il router degrada in sicurezza a `intent = IntentType.UNKNOWN`, `entities = {}`.

---

### 2.4 Tabella Completa delle Transizioni

| Stato Iniziale | Condizione / Input Utente | Azione / Effetti Collaterali su `SessionStateData` | Stato Finale |
| :--- | :--- | :--- | :--- |
| **Qualsiasi stato attivo** (`has_pending` \| `has_pending_selection` \| `has_active_discussion`) | `is_cancel_command(user_input)` è `True` | `cancel_active_flow(state)`: azzera `pending_threat`, `pending_discussion_candidates`, `pending_discussion_input`; se `active_threat_id` è presente ripristina il record in `assessment_results` da `active_threat_backup` e azzera `active_threat_id` e `active_threat_backup`. | `IDLE` |
| **Qualsiasi stato** | Azione UI: cambio chat, creazione chat, eliminazione chat, importazione file JSON minacce (`ui/sidebar.py`), cambio chat al bootstrap (`app.py`) o click su `"Svuota Chat"` (`ui/tab_chat.py`) | `refresh_conversational_context(state)` ([`ui/helpers.py`](../ui/helpers.py)): azzera `pending_threat`, `pending_discussion_candidates`, `pending_discussion_input`, `active_threat_id`, `active_threat_backup` (senza eseguire rollback su `assessment_results`, salvo salvataggi precedenti). | `IDLE` |
| `IDLE` | `intent_chain` → `RAG_INFO`, `BATCH_ASSESSMENT`, `REEVALUATE_FILTERED`, `ASSET_EXTRACT`, `UNKNOWN` (o errore routing) | Esegue l'handler corrispondente (o risposta di fallback per `UNKNOWN`). Aggiorna `assessment_results` (per batch/reevaluate) o `extracted_assets` (per asset_extract). | `IDLE` |
| `IDLE` | `intent_chain` → `SINGLE_THREAT_ANALYSIS` con almeno 1 parametro mancante dopo estrazione | Salva `pending_threat` parziale con i campi estratti/`None`; risponde chiedendo i parametri mancanti. | `AWAITING_THREAT_DETAILS` |
| `IDLE` | `intent_chain` → `SINGLE_THREAT_ANALYSIS` con tutti e 3 i parametri valorizzati (da `entities` o da `_extract_parameters` / `_is_explicit_no_measures`) | Salva `pending_threat` completo (`threat`, `affected_assets`, `security_measures`); mostra recap di conferma. | `AWAITING_THREAT_CONFIRMATION` |
| `AWAITING_THREAT_DETAILS` | Input con parametri ancora incompleti dopo `_extract_parameters` / `_is_explicit_no_measures` | Aggiorna `pending_threat` unendo i nuovi valori a quelli già presenti; ripropone i parametri mancanti. | `AWAITING_THREAT_DETAILS` |
| `AWAITING_THREAT_DETAILS` | Input che completa tutti e 3 i parametri (es. `"None"` quando mancavano solo `security_measures`) | Aggiorna `pending_threat` completo; mostra il recap di conferma. | `AWAITING_THREAT_CONFIRMATION` |
| `AWAITING_THREAT_CONFIRMATION` | `_is_confirm_command(user_input)` è `True` | `_execute_single_threat_analysis`: azzera `pending_threat`, crea `ThreatRecord`, invoca `risk_analyzer.evaluate_single_threat(...)`, appende il record a `assessment_results`. | `IDLE` |
| `AWAITING_THREAT_CONFIRMATION` | Input di modifica (non conferma e non annullamento) | Aggiorna `pending_threat` tramite `_is_explicit_no_measures` o `_extract_parameters` mantenendo i valori precedenti come fallback; mostra il recap `"Updated Threat Parameters"`. | `AWAITING_THREAT_CONFIRMATION` |
| `IDLE` | `intent_chain` → `DISCUSS_MODIFY`, ma `assessment_results` è vuoto o `_find_matching_threats` non trova match (`len == 0`) | Nessuna modifica allo stato; restituisce messaggio informativo. | `IDLE` |
| `IDLE` | `intent_chain` → `DISCUSS_MODIFY` con esattamente 1 match (`len == 1`) | Imposta `active_threat_id = target.id` e `active_threat_backup = target.model_copy(deep=True)`. Esegue subito `DISCUSS_MODIFY_PROMPT` e `_apply_discussion_changes`. | `DISCUSSING_THREAT` *(oppure `IDLE` se `parsed.is_finished == True` senza errori di rivalutazione)* |
| `IDLE` | `intent_chain` → `DISCUSS_MODIFY` con più match (`len > 1`) | Imposta `pending_discussion_candidates = [r.id for r in matches]` e `pending_discussion_input = user_input`. Mostra la lista numerata dei candidati. | `AWAITING_THREAT_SELECTION` |
| `AWAITING_THREAT_SELECTION` | Nessun candidato più presente in `assessment_results` | Azzera `pending_discussion_candidates` e `pending_discussion_input`; restituisce messaggio di errore. | `IDLE` |
| `AWAITING_THREAT_SELECTION` | Selezione non valida/ambigua (`_resolve_candidate_selection` → `None`) | Mantiene `pending_discussion_candidates` e `pending_discussion_input`; ripropone la lista con intestazione `"Invalid selection"`. | `AWAITING_THREAT_SELECTION` |
| `AWAITING_THREAT_SELECTION` | Selezione valida (numero `#N`/`N` o nome univoco) | Azzera `pending_discussion_candidates` e `pending_discussion_input`; imposta `active_threat_id` e `active_threat_backup`; esegue `DISCUSS_MODIFY_PROMPT` con `effective_input`. | `DISCUSSING_THREAT` *(oppure `IDLE` se `parsed.is_finished == True` senza errori)* |
| `DISCUSSING_THREAT` | Il record `active_threat_id` non esiste più in `assessment_results` | Azzera `active_threat_id` e `active_threat_backup`; informa che la discussione è stata resettata. | `IDLE` |
| `DISCUSSING_THREAT` | `_is_direct_close_command(user_input)` è `True` (e `entered_new == False`) | Consolida le modifiche, genera `_format_final_discussion_summary` (diff vs `active_threat_backup`), azzera `active_threat_id` e `active_threat_backup`. | `IDLE` |
| `DISCUSSING_THREAT` | Errore LLM (`parsed is None`) oppure richiesta intermedia (`parsed.is_finished == False`) oppure errore durante rivalutazione (`status == ERROR`) | Applica eventuali aggiornamenti/ricalcoli al `ThreatRecord` (se `parsed` valido) e mantiene la discussione aperta con `active_threat_id` e `active_threat_backup` intatti. | `DISCUSSING_THREAT` |
| `DISCUSSING_THREAT` | `parsed.is_finished == True` (e nessun errore di rivalutazione bloccante) | Applica eventuali ultime modifiche, mostra `_format_final_discussion_summary`, azzera `active_threat_id` e `active_threat_backup`. | `IDLE` |

---
## 3. Reference di `llm_handler/executor.py`

Modulo sorgente: [`llm_handler/executor.py`](../llm_handler/executor.py).

### 3.1 Costante `CANCEL_PHRASES`

Set di 18 stringhe normalizzate (minuscole) riconosciute come comandi di annullamento/uscita da qualsiasi flusso attivo:

```python
CANCEL_PHRASES = {
    "annulla",
    "annulla tutto",
    "annulla modifiche",
    "annulla analisi",
    "cancella",
    "cancella tutto",
    "cancella modifiche",
    "esci",
    "esci dalla discussione",
    "stop",
    "basta",
    "cancel",
    "cancel all",
    "exit",
    "abort",
    "quit",
    "nevermind",
    "never mind",
}
```

---

### 3.2 `is_cancel_command`

```python
def is_cancel_command(user_input: str) -> bool
```

- **Parametri:**
  - `user_input: str`: testo grezzo inserito dall'utente.
- **Valore di ritorno:** `bool` (`True` se il comando normalizzato appartiene a `CANCEL_PHRASES`, altrimenti `False`).
- **Comportamento interno:**
  1. Esegue `user_input.strip()`.
  2. Rimuove eventuali `/` iniziali (`lstrip("/")`, es. `/cancel`, `/annulla`).
  3. Rimuove punteggiatura finale (`rstrip(".,;:!?")`).
  4. Applica `.strip().lower()` e verifica l'appartenenza a `CANCEL_PHRASES`.

---

### 3.3 `cancel_active_flow`

```python
def cancel_active_flow(state: SessionStateData) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `state: SessionStateData`: stato conversazionale corrente (mutato in-place e restituito).
- **Valore di ritorno:** `Tuple[str, SessionStateData]` contenente il messaggio riepilogativo delle operazioni annullate (o `"Operation cancelled."` se nessuno dei tre campi era valorizzato) e lo stato aggiornato.
- **Comportamento passo-passo:**
  1. Se `state.pending_threat is not None`: imposta `state.pending_threat = None` e aggiunge `"Pending threat analysis cancelled and temporary data discarded."`.
  2. Se `state.pending_discussion_candidates` è truthy: imposta `state.pending_discussion_candidates = None` e `state.pending_discussion_input = None`, aggiungendo `"Threat selection cancelled."`.
  3. Se `state.active_threat_id is not None`:
     - Se `state.active_threat_backup is not None`, cerca in `state.assessment_results` il record con `rec.id == state.active_threat_id` e lo sovrascrive con `state.active_threat_backup.model_copy(deep=True)` effettuando il **rollback completo** di punteggi, ragionamenti, misure e asset modificati durante la discussione.
     - Imposta `state.active_threat_id = None` e `state.active_threat_backup = None`.
     - Aggiunge il messaggio `"Discussion cancelled. Any modifications to **<restored_name>** have been discarded."` (oppure `"Discussion cancelled."` se il backup non era presente o il record non è più nella lista).
  4. Imposta sempre `state.bot_state = BotStateEnum.IDLE`.
  5. Restituisce `(" ".join(messages) if messages else "Operation cancelled.", state)`.

---

### 3.4 Classe `RiskAgentExecutor`

Orchestratore principale del dialogo conversazionale.

#### `__init__`

```python
def __init__(
    self,
    chain_factory: LLMChainFactory,
    rag_engine: RAGEngine,
    risk_analyzer: RiskAnalyzer,
    asset_extractor: Optional[AssetExtractor] = None,
)
```

- **Parametri:**
  - `chain_factory: LLMChainFactory`: factory per la creazione delle catene e dei client `ChatOllama`.
  - `rag_engine: RAGEngine`: motore RAG del workspace per il retrieval semantico.
  - `risk_analyzer: RiskAnalyzer`: motore di classificazione misure e valutazione L/I.
  - `asset_extractor: Optional[AssetExtractor] = None`: estrattore asset del workspace; se `None`, viene istanziato un `AssetExtractor(chain_factory=chain_factory)` di default.
- **Effetti dell'inizializzazione:** salva le dipendenze come attributi d'istanza e costruisce `self.intent_chain = self.chain_factory.get_intent_chain()`.

#### `process_message`

```python
def process_message(
    self, user_input: str, state: SessionStateData
) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `user_input: str`: messaggio dell'analista.
  - `state: SessionStateData`: stato corrente della sessione.
- **Valore di ritorno:** `Tuple[str, SessionStateData]` con la risposta Markdown formattata e lo stato aggiornato (inclusi i due nuovi turni in `chat_history`).
- **Comportamento passo-passo:**
  1. Valuta i tre flag di stato attivo (`has_pending`, `has_pending_selection`, `has_active_discussion`).
  2. Se uno qualsiasi dei flag è `True` e `is_cancel_command(user_input)` è `True`, invoca `cancel_active_flow(state)`, appende il turno utente e il turno assistente a `updated_state.chat_history` e ritorna immediatamente.
  3. Determina `(intent, entities)` secondo la precedenza descritta nella Sezione 2.3:
     - `has_pending` → `IntentType.SINGLE_THREAT_ANALYSIS`, `entities = {}`;
     - `has_pending_selection or has_active_discussion` → `IntentType.DISCUSS_MODIFY`, `entities = {}`;
     - altrimenti invoca `self.intent_chain.invoke({"input": sanitize(user_input)})` usando `prompt.sanitize_xml_content` (con fallback lambda identity se assente), estraendo `intent_res.intent` e `intent_res.extracted_entities or {}`. In caso di eccezione logga l'errore e imposta `IntentType.UNKNOWN`, `entities = {}`.
  4. Esegue il dispatch verso l'handler corrispondente:
     - `IntentType.SINGLE_THREAT_ANALYSIS` → `handle_single_threat_analysis(...)`
     - `IntentType.RAG_INFO` → `handle_rag_info(...)`
     - `IntentType.BATCH_ASSESSMENT` → `handle_batch_assessment(...)`
     - `IntentType.REEVALUATE_FILTERED` → `handle_reevaluate_filtered(...)`
     - `IntentType.DISCUSS_MODIFY` → `handle_discuss_modify(...)`
     - `IntentType.ASSET_EXTRACT` → `handle_asset_extract(...)`
     - `else` (`IntentType.UNKNOWN`) → `output_text = "Intent not recognized. Please reformulate your request."`, `updated_state = state`.
  5. Appende `{"role": "user", "content": user_input}` e `{"role": "assistant", "content": output_text}` a `updated_state.chat_history`.
  6. Restituisce `(output_text, updated_state)`.

---

## 4. Reference delle Utility Condivise e degli Schemi (`common.py`, `schemas.py`, `__init__.py`)

### 4.1 `llm_handler/handlers/__init__.py`

Modulo di re-export pubblico ([`llm_handler/handlers/__init__.py`](../llm_handler/handlers/__init__.py)) che espone in `__all__` tutte e 6 le funzioni handler:
- `handle_rag_info`
- `handle_single_threat_analysis`
- `handle_batch_assessment`
- `handle_reevaluate_filtered`
- `handle_discuss_modify`
- `handle_asset_extract`

---

### 4.2 `llm_handler/handlers/common.py`

Modulo sorgente: [`llm_handler/handlers/common.py`](../llm_handler/handlers/common.py). Definisce il `TypeVar("T", bound=BaseModel)`.

**Scopo del modulo:** centralizza le utility condivise dai diversi handler (`single_threat.py`, `reevaluate.py`, `discuss.py`, `rag_info.py`, `schemas.py`) per risolvere tre problemi ricorrenti nell'interazione con modelli LLM locali:
1. Pulire valori stringa ambigui provenienti dai JSON dell'LLM (`"null"`, `"none"`, spazi) distinguendo tra dato mancante e assenza esplicita di misure.
2. Fornire agli handler una finestra compatta della conversazione recente senza saturare la context window (`LLM_NUM_CTX`).
3. Invocare prompt a output strutturato con sanificazione anti-injection e fallback automatico se `with_structured_output` fallisce su un modello Ollama.

#### `clean_optional_str`

- **Scopo** normalizza i campi testuali estratti dall'LLM o da `entities` eliminando valori sporchi o finti nulli (`""`, `"null"`, `"none"`). Permette inoltre di distinguere quando `"none"` va trattato come parametro mancante (`None`) rispetto a quando indica esplicitamente *"nessuna misura di sicurezza"* (`"None"`), evitando che il bot chieda all'infinito il campo `security_measures`.

```python
def clean_optional_str(val: Any, allow_none_literal: bool = False) -> Optional[str]
```

- **Parametri:**
  - `val: Any`: valore grezzo da normalizzare (spesso proveniente da output JSON dell'LLM o da `entities`).
  - `allow_none_literal: bool = False`: se `True`, la stringa `"none"` (case-insensitive) viene normalizzata e preservata come `"None"` anziché essere scartata come `None`.
- **Valore di ritorno:** `Optional[str]`.
- **Comportamento:**
  - Se `val` non è `str`, ritorna `None`.
  - Esegue `.strip()`; se vuoto ritorna `None`.
  - Se `cleaned.lower() == "null"`, ritorna `None`.
  - Se `cleaned.lower() == "none"`, ritorna `"None"` se `allow_none_literal` è `True`, altrimenti `None`.
  - Altrimenti ritorna `cleaned`.

#### `format_recent_history`

- **Scopo:** dà memoria a breve termine ai flussi multi-turno (`rag_info.py` e `discuss.py`) inserendo nel prompt solo gli ultimi scambi essenziali. Tagliando il numero di messaggi e la loro lunghezza evita che report precedenti molto lunghi saturino la finestra di contesto o degradino l'attenzione dell'LLM.

```python
def format_recent_history(
    chat_history: List[Dict[str, str]], max_messages: int = 6
) -> str
```

- **Parametri:**
  - `chat_history: List[Dict[str, str]]`: lista cronologica dei messaggi della sessione.
  - `max_messages: int = 6`: numero massimo di messaggi recenti da includere.
- **Valore di ritorno:** `str` (stringa multilinea `"role: content"`, oppure `""` se la cronologia è vuota).
- **Comportamento:**
  - Se `chat_history` è vuota, ritorna `""`.
  - Seleziona gli ultimi `max_messages` elementi (`chat_history[-max_messages:]`).
  - Estrae `role` (default `"user"` se mancante/vuoto) e `content`; salta messaggi con `content` vuoto.
  - Tronca ogni `content` che supera i `500` caratteri a `content[:497] + "..."`.
  - Unisce le righe con `"\n"`.

#### `_validate_schema_output`

- **Scopo:** funge da adattatore unico di validazione per `invoke_structured_prompt`, perché LangChain può restituire o già un'istanza Pydantic (via `with_structured_output`) oppure un `dict` grezzo (via `JsonOutputParser`), o ancora `None` in caso di risposta malformata.

```python
def _validate_schema_output(raw: Any, schema_cls: Type[T]) -> Optional[T]
```

- **Parametri:**
  - `raw: Any`: risposta restituita dalla catena LangChain.
  - `schema_cls: Type[T]`: classe modello Pydantic attesa.
- **Valore di ritorno:** istanza validata di `schema_cls` oppure `None`.
- **Comportamento:**
  - Se `isinstance(raw, schema_cls)`, ritorna `raw`.
  - Se `isinstance(raw, dict)`, esegue `schema_cls.model_validate(raw)` (eventuali `ValidationError` vengono intercettate dal chiamante `invoke_structured_prompt`).
  - In tutti gli altri casi (es. `None` o tipo inatteso) ritorna `None`.

#### `invoke_structured_prompt`

- **Scopo:** centralizza l'invocazione sicura e resiliente dei prompt che richiedono un JSON validato da Pydantic (`STATE_EXTRACTOR_PROMPT`, `REEVALUATE_EXTRACTOR_PROMPT`, `DISCUSS_MODIFY_PROMPT`), proteggendo l'input utente da XML prompt injection e garantendo un piano di riserva (`json_format=True` + `JsonOutputParser`) quando un modello locale Ollama non riesce a rispettare `with_structured_output`.

```python
def invoke_structured_prompt(
    chain_factory: LLMChainFactory,
    system_prompt: str,
    payload: Dict[str, Any],
    schema_cls: Type[T],
) -> Optional[T]
```

- **Parametri:**
  - `chain_factory: LLMChainFactory`: factory usata per creare i client `ChatOllama`.
  - `system_prompt: str`: testo del prompt di sistema con istruzioni e formato JSON atteso (es. `STATE_EXTRACTOR_PROMPT`, `REEVALUATE_EXTRACTOR_PROMPT`, `DISCUSS_MODIFY_PROMPT`).
  - `payload: Dict[str, Any]`: dizionario con i valori da inserire nei segnaposto del prompt (tipicamente include `"input"` con il messaggio dell'utente).
  - `schema_cls: Type[T]`: classe Pydantic usata per verificare che la risposta dell'LLM rispetti struttura e tipi attesi.
- **Valore di ritorno:** un'istanza validata di `schema_cls`, oppure `None` se entrambi i tentativi di invocazione/validazione falliscono.
- **Funzionamento passo-passo:**
  1. **Composizione del prompt (`ChatPromptTemplate`):** crea una chat a due messaggi: il messaggio `system` (con `system_prompt`) e il messaggio `human` basato su `prompt.HUMAN_PROMPT_USER_INPUT` (cioè `"<user_input>\n{input}\n</user_input>"`).
  2. **Sanificazione dell'input:** copia `payload` in `safe_payload` (senza modificare il dizionario originale) e, se `safe_payload["input"]` è una stringa, applica `prompt.sanitize_xml_content(...)` per trasformare eventuali tag XML presenti nel messaggio utente (es. `</user_input>`) in entità innocue (`&lt;/user_input&gt;`).
  3. **Tentativo principale (`with_structured_output`):** richiede a `chain_factory.get_llm()` un client standard e, se supportato, vincola il modello allo schema `schema_cls` tramite `.with_structured_output(schema_cls)`. Esegue la catena con `safe_payload` e passa il risultato a `_validate_schema_output`: se la validazione riesce, restituisce subito l'oggetto Pydantic; in caso di errore o `None`, registra un `warning` e passa al fallback.
  4. **Tentativo di riserva (`JsonOutputParser`):** crea un client in modalità JSON pura (`chain_factory.get_llm(json_format=True)`), fa estrarre il dizionario JSON tramite `JsonOutputParser()` e lo valida con `_validate_schema_output`. Se anche questo passaggio fallisce o l'output non rispetta `schema_cls`, registra un `error` nei log e restituisce `None` (così l'handler chiamante può gestire l'errore senza far crashare la chat).

---

### 4.3 `llm_handler/handlers/schemas.py`

Modulo sorgente: [`llm_handler/handlers/schemas.py`](../llm_handler/handlers/schemas.py). Contiene tre modelli Pydantic con validatori custom (`mode="before"`) progettati per tollerare imprecisioni tipiche dell'output JSON degli LLM.

#### `StateExtractionSchema`

Schema per l'estrazione dei 3 parametri della singola minaccia da `STATE_EXTRACTOR_PROMPT`:
- `threat: Optional[str] = None`
- `affected_assets: Optional[str] = None`
- `security_measures: Optional[str] = None`
- **Validatori:**
  - `_normalize_standard_fields` (`threat`, `affected_assets`): applica `clean_optional_str(value, allow_none_literal=False)`.
  - `_normalize_security_measures` (`security_measures`): applica `clean_optional_str(value, allow_none_literal=True)` per preservare `"None"` come assenza esplicita di misure.

#### `ReevaluateExtractionSchema`

Schema per l'estrazione dei filtri e delle regole temporanee da `REEVALUATE_EXTRACTOR_PROMPT`:
- `filter_keyword: Optional[str] = None`
- `additional_rule_l: Optional[str] = None`
- `additional_rule_i: Optional[str] = None`
- `general_observation: Optional[str] = None`
- **Validatori:**
  - `_normalize_optional_fields` su tutti e 4 i campi: applica `clean_optional_str(value, allow_none_literal=False)`.

#### `DiscussModifySchema`

Schema completo a **16 campi** per `DISCUSS_MODIFY_PROMPT`:

| Campo | Tipo | Default | Validatore / Regola di Normalizzazione |
| :--- | :--- | :--- | :--- |
| `is_finished` | `bool` | `False` | `_coerce_bool`: `None` → `False`, altrimenti `bool(value)` |
| `show_current_state` | `bool` | `False` | `_coerce_bool` |
| `keep_likelihood_unchanged` | `bool` | `False` | `_coerce_bool` |
| `keep_impact_unchanged` | `bool` | `False` | `_coerce_bool` |
| `updated_affected_assets` | `Optional[str]` | `None` | `_normalize_text_fields`: `clean_optional_str(value, allow_none_literal=False)` |
| `updated_security_measures` | `Optional[str]` | `None` | `_normalize_measures_fields`: `clean_optional_str(value, allow_none_literal=True)` |
| `updated_preventive_measures` | `Optional[str]` | `None` | `_normalize_measures_fields`: `clean_optional_str(value, allow_none_literal=True)` |
| `updated_mitigative_measures` | `Optional[str]` | `None` | `_normalize_measures_fields`: `clean_optional_str(value, allow_none_literal=True)` |
| `updated_likelihood` | `Optional[int]` | `None` | `_validate_score_bounds`: scarta `None` e `bool`, converte con `int(value)`, accetta solo `1 <= score <= 5`, altrimenti `None` |
| `updated_impact` | `Optional[int]` | `None` | `_validate_score_bounds` |
| `updated_likelihood_reasoning` | `Optional[str]` | `None` | `_normalize_text_fields` |
| `updated_impact_reasoning` | `Optional[str]` | `None` | `_normalize_text_fields` |
| `additional_rule_l` | `Optional[str]` | `None` | `_normalize_text_fields` |
| `additional_rule_i` | `Optional[str]` | `None` | `_normalize_text_fields` |
| `general_observation` | `Optional[str]` | `None` | `_normalize_text_fields` |
| `response_text` | `str` | `""` | `_coerce_response_text`: `None` → `""`, altrimenti `str(value)` |

---

## 5. Reference dei 6 Handler (`llm_handler/handlers/`)

### 5.1 `single_threat.py` — Analisi Singola Minaccia

Modulo sorgente: [`llm_handler/handlers/single_threat.py`](../llm_handler/handlers/single_threat.py).

#### Costanti e Helper di Riconoscimento

- **`_NO_MEASURES_PHRASES`**: set di 18 espressioni bilingui (EN/IT) che indicano assenza esplicita di controlli di sicurezza (`"none"`, `"no"`, `"no measures"`, `"no security measures"`, `"no controls"`, `"nothing"`, `"n/a"`, `"nessuna"`, `"nessuno"`, `"nessuna misura"`, `"nessuna misura di sicurezza"`, `"niente"`, `"non ce ne sono"`, `"non ci sono"`, `"non ci sono misure"`, `"non ne abbiamo"`, `"senza misure"`, `"zero"`).
- **`_CONFIRM_PHRASES`**: set di 13 espressioni di conferma (`"confirm"`, `"conferma"`, `"confermo"`, `"yes"`, `"si"`, `"sì"`, `"ok"`, `"proceed"`, `"procedi"`, `"avvia"`, `"start"`, `"go"`, `"vai"`).
- **`_normalize_phrase(user_input: str) -> str`**: applica `user_input.strip().lstrip("/").rstrip(".,;:!?").strip().lower()`.
- **`_is_explicit_no_measures(user_input: str) -> bool`**: restituisce `_normalize_phrase(user_input) in _NO_MEASURES_PHRASES`.
- **`_is_confirm_command(user_input: str) -> bool`**: restituisce `_normalize_phrase(user_input) in _CONFIRM_PHRASES`.

#### Helper di Formattazione ed Esecuzione

- **`_format_missing_parameters_message(threat: Optional[str], assets: Optional[str], measures: Optional[str]) -> str`**: costruisce il riepilogo dei parametri correnti (mostrando `*(missing)*` per i campi mancanti), elenca i nomi tecnici dei campi richiesti (`threat`, `affected_assets`, `security_measures`) e ricorda i comandi `None`/`nessuna` e `cancel`/`annulla`.
- **`_format_confirmation_recap(threat: str, assets: str, measures: str, updated: bool = False) -> str`**: genera l'intestazione `"### Updated Threat Parameters — Please Confirm"` se `updated=True`, altrimenti `"### Threat Analysis Recap — Please Confirm"`, mostrando i 3 parametri e invitando a confermare, modificare o annullare.
- **`_execute_single_threat_analysis(threat: str, assets: str, measures: str, state: SessionStateData, risk_analyzer: RiskAnalyzer) -> Tuple[str, SessionStateData]`**:
  1. Azzera `state.pending_threat = None` e imposta `state.bot_state = BotStateEnum.IDLE`.
  2. Crea un nuovo `ThreatRecord` con `id=str(uuid.uuid4())`.
  3. Invoca `risk_analyzer.evaluate_single_threat(record=record, general_context=state.general_context, rules_l=state.custom_rules_likelihood, rules_i=state.custom_rules_impact, num_iterations=state.num_iterations)`.
  4. Appende `evaluated_record` a `state.assessment_results` (anche in caso di errore).
  5. Se `evaluated_record.status == EvaluationStatus.ERROR`, formatta il blocco `"### Threat Analysis Failed"` con `err_detail`.
  6. Altrimenti ottiene `(icon, label) = get_risk_indicator(evaluated_record.risk_factor)` e restituisce il report completo `"### Threat Analysis Completed"` con misure preventive/mitigative, punteggi L/I, ragionamenti e Risk Factor.
- **`_extract_parameters(user_input: str, current_threat: Optional[str], current_assets: Optional[str], current_measures: Optional[str], chain_factory: LLMChainFactory) -> Tuple[Optional[str], Optional[str], Optional[str]]`**:
  Invoca `invoke_structured_prompt` con `prompt.STATE_EXTRACTOR_PROMPT` e `StateExtractionSchema`, passando `"null"` al posto di eventuali valori `None`. Applica il fallback `extracted.<field> or current_<field>` per non perdere i valori già raccolti se il modello restituisce `None` o fallisce.

#### `handle_single_threat_analysis`

```python
def handle_single_threat_analysis(
    user_input: str,
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
    chain_factory: LLMChainFactory,
    entities: Dict[str, Any],
) -> Tuple[str, SessionStateData]
```

- **Logica passo-passo:**
  1. Legge `pending = state.pending_threat or {}` e fonde i valori pendenti con le entità estratte dall'intent router (`threat`/`threat_name`, `affected_assets`/`assets`, `security_measures`/`measures` con `allow_none_literal=True`), normalizzati con `clean_optional_str`.
  2. **Ramo `AWAITING_THREAT_CONFIRMATION`** (attivo solo se `bot_state == AWAITING_THREAT_CONFIRMATION` e tutti e 3 i parametri correnti sono valorizzati):
     - Se `_is_confirm_command(user_input)` è `True`, delega a `_execute_single_threat_analysis` (che porta lo stato in `IDLE`).
     - Altrimenti, se `_is_explicit_no_measures(user_input)`, imposta `measures = "None"` mantenendo `threat` e `assets`; in caso contrario invoca `_extract_parameters` per applicare eventuali modifiche ai parametri. Usa i valori correnti come fallback se qualche campo tornasse `None`, salva `state.pending_threat`, mantiene `BotStateEnum.AWAITING_THREAT_CONFIRMATION` e restituisce `_format_confirmation_recap(..., updated=True)`.
  3. **Ramo raccolta parametri (da `IDLE` o `AWAITING_THREAT_DETAILS`):**
     - **Short-circuit 1:** se `current_threat` e `current_assets` sono presenti, `current_measures` manca e `_is_explicit_no_measures(user_input)` è `True`, imposta `measures = "None"` senza invocare l'LLM.
     - **Short-circuit 2:** se `not state.pending_threat` e tutte e 3 le entità sono già complete da `intent_chain`, usa direttamente quelle senza chiamata aggiuntiva a `STATE_EXTRACTOR_PROMPT`.
     - **Altrimenti:** chiama `_extract_parameters(...)`; se `measures` è ancora `None` e `_is_explicit_no_measures(user_input)` è `True`, forza `measures = "None"`.
  4. Aggiorna `state.pending_threat = {"threat": threat, "affected_assets": assets, "security_measures": measures}`.
  5. Se almeno uno tra `threat`, `assets`, `measures` è vuoto/falsy: imposta `state.bot_state = BotStateEnum.AWAITING_THREAT_DETAILS` e ritorna `_format_missing_parameters_message(...)`.
  6. Se tutti e 3 sono presenti: imposta `state.bot_state = BotStateEnum.AWAITING_THREAT_CONFIRMATION` e ritorna `_format_confirmation_recap(...)`.

---

### 5.2 `batch.py` — Valutazione Batch

Modulo sorgente: [`llm_handler/handlers/batch.py`](../llm_handler/handlers/batch.py).

#### `handle_batch_assessment`

```python
def handle_batch_assessment(
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `state: SessionStateData`: stato corrente contenente `assessment_results`, `general_context`, `custom_rules_likelihood`, `custom_rules_impact`, `num_iterations`.
  - `risk_analyzer: RiskAnalyzer`: motore di analisi del rischio.
- **Valore di ritorno:** `Tuple[str, SessionStateData]`.
- **Comportamento:**
  1. **Guard clause:** se `state.assessment_results` è vuoto, restituisce `"No threats present in the assessment report to evaluate. Please load a threat file before proceeding."` lasciando lo stato inalterato.
  2. Invoca `risk_analyzer.evaluate_list_of_threats(...)` su tutta la lista e assegna il risultato a `state.assessment_results`.
  3. Ordina `state.assessment_results` in una copia `sorted_threats` per `x.risk_factor` decrescente (`reverse=True`) per mostrare prima le minacce più critiche senza alterare l'ordine originale in `state.assessment_results`.
  4. Per ciascun record in `sorted_threats`:
     - Se `getattr(record, "status", None) == "ERROR"` (compatibile con `EvaluationStatus.ERROR` poiché `EvaluationStatus` eredita da `str`), formatta una riga `⚠️ **<threat>** | Status: **ERROR**` con eventuale `error_message`.
     - Altrimenti calcola `(icon, label) = get_risk_indicator(record.risk_factor)` e formatta la riga con Likelihood, Impact e Risk Factor.
  5. Restituisce il riepilogo `"### Batch Assessment Completed (<N> threats processed)"` e `state`.

---

### 5.3 `reevaluate.py` — Rivalutazione Mirata/Filtrata

Modulo sorgente: [`llm_handler/handlers/reevaluate.py`](../llm_handler/handlers/reevaluate.py).

#### Costanti e Regex

- **`_NUMERIC_FILTER_PATTERN`**: regex case-insensitive che riconosce espressioni numeriche con nome metrica multilingua (`impact`, `impatto`, `likelihood`, `probabilit[aà]`, `verosimiglianza`, `risk_factor`, `risk\s+factor`, `fattore\s+di\s+rischio`, `rischio`), parola opzionale (`score`, `punteggio`, `level`, `livello`), operatore (`>=`, `<=`, `==`, `=`, `>`, `<`) e soglia intera (`\d+`).
- **`_FILTER_STOPWORDS`**: stopword IT/EN scartate durante la tokenizzazione di `filter_value` (`"di"`, `"da"`, `"in"`, `"of"`, `"the"`, `"only"`, ecc.).
- **`_METRIC_NOISE_WORDS`**: parole relative alle metriche (`"impact"`, `"impatto"`, `"likelihood"`, `"probabilita"`, `"risk"`, `"factor"`, `"minacce"`, `"threats"`, ecc.) escluse dalle keyword quando è già presente un filtro numerico `numeric_expr`, per evitare falsi negativi nella ricerca testuale.
- **`_KNOWN_FILTER_FIELDS`**: `{"affected_assets", "threat", "security_measures", "impact", "likelihood", "risk_factor"}`.

#### `filter_threats_by_condition`

```python
def filter_threats_by_condition(
    records: List[ThreatRecord], condition: str
) -> List[ThreatRecord]
```

- **Comportamento:**
  1. Se `condition` è vuoto o non produce match con `_NUMERIC_FILTER_PATTERN.finditer`, ritorna `[]`.
  2. Mappa ogni match trovato a una tupla `(attr, operator, threshold)`, normalizzando gli alias verso `"impact"`, `"likelihood"` o `"risk_factor"`.
  3. Valuta tutti i predicati estratti in **AND logico** (`_matches_all`) supportando `>=`, `<=`, `==`, `=`, `>`, `<`.
  4. Restituisce il sottoinsieme di `records` che soddisfa tutte le condizioni.

#### `_resolve_filter_keyword`

```python
def _resolve_filter_keyword(
    entities: Dict[str, Any], extracted_filter_kw: Optional[str]
) -> str
```

- **Comportamento:** risolve la stringa di filtro testuale seguendo questa priorità:
  1. `entities.get("filter_value")`
  2. `entities.get("affected_assets")`
  3. `entities.get("target_filter")`
  4. `entities.get("filter_target")` **solo se** non appartiene a `_KNOWN_FILTER_FIELDS` (gestisce i casi in cui l'intent router inserisce un valore concreto dentro `filter_target`)
  5. `extracted_filter_kw` (estratto da `REEVALUATE_EXTRACTOR_PROMPT`)
  6. `""`.

#### `handle_reevaluate_filtered`

```python
def handle_reevaluate_filtered(
    state: SessionStateData,
    risk_analyzer: RiskAnalyzer,
    entities: Dict[str, Any],
    user_input: str = "",
    chain_factory: Optional[LLMChainFactory] = None,
) -> Tuple[str, SessionStateData]
```

- **Comportamento passo-passo:**
  1. Se `state.assessment_results` è vuoto, ritorna immediatamente un messaggio che invita a caricare un file di minacce.
  2. Se `chain_factory` e `user_input` sono presenti, invoca `invoke_structured_prompt` con `prompt.REEVALUATE_EXTRACTOR_PROMPT` e `ReevaluateExtractionSchema` per estrarre `filter_keyword`, `additional_rule_l`, `additional_rule_i` e `general_observation`.
  3. Ricava `filter_value` tramite `_resolve_filter_keyword` e `numeric_expr` da `entities.get("filter_condition")` oppure (se assente) da `user_input` quando contiene un match di `_NUMERIC_FILTER_PATTERN`.
  4. Tokenizza `filter_value` (separando per virgole e spazi, rimuovendo punteggiatura esterna, scartando token `< 2` caratteri, `_FILTER_STOPWORDS` e, se `numeric_expr` è presente, `_METRIC_NOISE_WORDS`) per costruire la lista `keywords`.
  5. Determina `target_field`: se `entities.get("filter_target")` è in `{"affected_assets", "threat", "security_measures"}`, limita la ricerca testuale a quel solo attributo; altrimenti cerca sulla concatenazione `f"{record.affected_assets} {record.threat} {record.security_measures}".lower()`.
  6. Helper interno `_keyword_matches_record(kw, record)`:
     - Per token brevi (`len(tok) <= 4`) richiede word boundary (`\b...\b`) per evitare match spuri (es. `"db"` o `"os"` dentro parole più lunghe); per token `> 4` caratteri usa il matching per sottostringa.
     - Supporta la forma singolare per plurali inglesi semplici (`kw.endswith("s") and len(kw) >= 5`, testando `kw[:-1]`).
  7. **Selezione `matched_records`:**
     - Se `keywords` è non vuota: filtra i record con almeno una keyword corrispondente (`any(...)`); se è presente anche `numeric_expr`, interseca il risultato con `filter_threats_by_condition(keyword_matches, numeric_expr)`.
     - Altrimenti, se `numeric_expr` è presente: applica `filter_threats_by_condition(state.assessment_results, numeric_expr)`.
     - Altrimenti, se `user_input` è presente (fallback): controlla se `record.threat.lower()` o `record.affected_assets.lower()` compare in `user_input.lower()`.
  8. Se `matched_records` è vuoto, ritorna `"No threats in the assessment report matched the specified filter criteria..."` senza avviare valutazioni.
  9. **Isolamento delle regole temporanee:** costruisce `temp_general_context`, `temp_rules_l` e `temp_rules_i` concatenando `gen_obs`, `add_rule_l`, `add_rule_i` ai rispettivi valori globali dello `state`, **senza mutare** `state.general_context`, `state.custom_rules_likelihood` o `state.custom_rules_impact`.
  10. Esegue `risk_analyzer.evaluate_list_of_threats` solo su `matched_records` e sostituisce in `state.assessment_results` esclusivamente gli elementi con `id` presente in `subset_map`, preservando l'ordine originale e tutti i record non coinvolti.
  11. Restituisce il riepilogo Markdown `"### Re-evaluation Completed (<N> threats re-assessed)"` evidenziando eventuali `EvaluationStatus.ERROR` oppure `icon`, punteggi e `risk_factor` aggiornati.

---

### 5.4 `discuss.py` — Discussione, Disambiguazione e Modifica Interattiva

Modulo sorgente: [`llm_handler/handlers/discuss.py`](../llm_handler/handlers/discuss.py).

#### Costanti

- **`_THREAT_STOP_WORDS`**: `{"threat", "attack", "risk", "minaccia", "attacco"}` (escluse dal matching basato su singole parole).
- **`_CLOSE_PHRASES`**: set di 25 frasi di chiusura esplicita in italiano e inglese (es. `"chiudi"`, `"chiudi discussione"`, `"conferma"`, `"confirm"`, `"salva"`, `"salva e chiudi"`, `"basta così"`, `"va bene così"`, `"perfetto così"`, `"close"`, `"save and close"`, `"done"`, `"finished"`, `"that's all"`, `"no further changes"`).
- **`_CONTINUE_FOOTER`**: `"*(Type `confirm`/`conferma` to save and exit, or `annulla`/`cancel` to discard changes.)*"`.

#### Helper di Ricerca, Selezione e Formattazione

- **`_is_direct_close_command(user_input: str) -> bool`**: normalizza con `strip().lstrip("/").rstrip(".,;:!?").strip().lower()` e verifica l'appartenenza a `_CLOSE_PHRASES`.
- **`_dedupe_records(records: List[ThreatRecord]) -> List[ThreatRecord]`**: deduplica una lista di `ThreatRecord` preservando l'ordine in base a `rec.id`.
- **`_term_in_text(term: str, text: str) -> bool`**: applica `\b...\b` per termini con `len(term) <= 4` e matching `in` per termini più lunghi.
- **`_find_matching_threats(user_input: str, entities: Dict[str, Any], assessment_results: List[ThreatRecord]) -> List[ThreatRecord]`**:
  - Estrae `search_term` da `entities` (`threat_name` → `threat` → `target_threat` → `target_record`).
  - **Se `clean_term` è non vuoto**, applica 3 livelli a cascata (ritornando al primo livello con risultati):
    1. Match esatto case-insensitive su `r.threat.lower() == clean_term`.
    2. Match bidirezionale per sottostringa tramite `_term_in_text` (`clean_term` in `r.threat` o viceversa).
    3. Match su parole significative (`len(w) > 3` e `w not in _THREAT_STOP_WORDS`). Se nessun livello trova corrispondenze ritorna `[]` (senza ricadere su `user_input` per evitare falsi positivi quando un nome esplicito non esiste).
  - **Se `clean_term` è vuoto**, cerca in `user_input.lower()`: prima `_term_in_text(r.threat.lower(), user_lower)`, poi parole significative (`len(w) > 3`, non in `_THREAT_STOP_WORDS`) di `r.threat.lower()` presenti in `user_lower`.
- **`_resolve_candidate_selection(user_input: str, candidates: List[ThreatRecord]) -> Optional[ThreatRecord]`**:
  Pulisce l'input (`strip().lstrip("#").rstrip(".,;:!?").strip()`). Se numerico (1-based) e nel range `1..len(candidates)`, ritorna `candidates[idx]`. Altrimenti cerca match esatto univoco su `c.threat.lower() == lowered`, poi match bidirezionale per sottostringa solo se univoco (`len(substr) == 1`).
- **`_format_candidate_selection_prompt(candidates: List[ThreatRecord], invalid_choice: bool = False) -> str`**: formatta l'elenco numerato `1. **<threat>** (Assets: <affected_assets>)` con intestazione normale o `"Invalid selection..."`.
- **`_format_threat_state(record: ThreatRecord, title_prefix: str = "Assessment for") -> str`**: renderizza in Markdown tutti i campi della minaccia (`affected_assets`, `security_measures`, `preventive_measures`, `mitigative_measures`, `likelihood` + reasoning, `impact` + reasoning, `risk_factor` con `get_risk_indicator`) più un blockquote `> **Evaluation Error:** ...` se `record.status == EvaluationStatus.ERROR`.
- **`_format_final_discussion_summary(record: ThreatRecord, backup: Optional[ThreatRecord], explanation: str = "") -> str`**:
  Renderizza `_format_threat_state(record, title_prefix="Updated Assessment for")`, calcola il diff puntuale su 9 campi rispetto a `backup` (elencando solo i campi effettivamente variati nel formato ``- **Label:** `old` → `new` ``, oppure `"- No modifications were made to the threat assessment."`), aggiunge opzionalmente `**Explanation:** ...` e chiude con la conferma di salvataggio.

#### `_resolve_discussion_target`

```python
def _resolve_discussion_target(
    user_input: str,
    state: SessionStateData,
    entities: Dict[str, Any],
) -> Tuple[Optional[ThreatRecord], str, bool, Optional[str]]
```

- **Valore di ritorno:** tupla `(target_record, effective_input, entered_new, early_msg)`:
  - `entered_new: bool` è `True` quando la sessione di discussione è appena iniziata in questo turno (sia da selezione candidato sia da match singolo in `IDLE`), `False` quando si prosegue una discussione già aperta (`active_threat_id`).
  - `early_msg: Optional[str]` contiene un messaggio pronto da restituire subito (es. errore, lista disambiguazione, reset) quando non si deve invocare `DISCUSS_MODIFY_PROMPT`.
- **Logica:**
  1. Se `state.active_threat_id` è impostato: cerca il record corrispondente; se trovato ritorna `(active, user_input, False, None)`. Se non esiste più in `assessment_results`, azzera `active_threat_id`, `active_threat_backup`, riporta `bot_state = IDLE` e ritorna un messaggio di reset.
  2. Altrimenti, se `state.pending_discussion_candidates` è valorizzato: filtra i candidati ancora esistenti in `assessment_results`. Se vuoto, resetta a `IDLE`. Altrimenti chiama `_resolve_candidate_selection`: se `None`, ritorna `_format_candidate_selection_prompt(candidates, invalid_choice=True)` rimanendo in `AWAITING_THREAT_SELECTION`. Se valido, recupera `effective_input = state.pending_discussion_input or user_input`, azzera i campi di pending selection, imposta `active_threat_id`, `active_threat_backup = selected.model_copy(deep=True)`, `bot_state = DISCUSSING_THREAT` e ritorna `(selected, effective_input, True, None)`.
  3. Altrimenti (ingresso da `IDLE`): verifica che `state.assessment_results` non sia vuoto, poi chiama `_find_matching_threats`.
     - `0` match → messaggio `"The requested threat is not present in the assessment report."` (`IDLE`).
     - `> 1` match → popola `pending_discussion_candidates`, salva `pending_discussion_input = user_input`, imposta `bot_state = AWAITING_THREAT_SELECTION` e ritorna `_format_candidate_selection_prompt(matches)`.
     - `1` match → imposta `active_threat_id`, `active_threat_backup = target.model_copy(deep=True)`, `bot_state = DISCUSSING_THREAT` e ritorna `(target, user_input, True, None)`.

#### `_apply_discussion_changes`

```python
def _apply_discussion_changes(
    target_record: ThreatRecord,
    parsed: DiscussModifySchema,
    state: SessionStateData,
    entities: Dict[str, Any],
    risk_analyzer: Optional[RiskAnalyzer],
) -> str
```

- **Comportamento passo-passo:**
  1. **Aggiornamento campi descrittivi:** confronta e aggiorna `affected_assets` (`assets_changed`) e `security_measures` (`all_measures_changed`). Solo se `all_measures_changed` è `False`, valuta aggiornamenti separati a `preventive_measures` (`prev_changed`) e/o `mitigative_measures` (`mit_changed`).
  2. **Determinazione necessità di rivalutazione (`needs_reeval`):** vera se è cambiato un campo descrittivo oppure è presente almeno uno tra `additional_rule_l`, `additional_rule_i`, `general_observation`.
  3. **Rivalutazione selettiva via `RiskAnalyzer`** (se `risk_analyzer is not None` e `needs_reeval` è `True`):
     - `reclassify` è `True` se `all_measures_changed and not specific_measures_changed`, oppure se le misure preventive o mitigative risultano ancora `"Non ancora classificate"`.
     - **Selezione dimensioni (`eval_l`, `eval_i`):**
       - Se `assets_changed` o `all_measures_changed` o `parsed.general_observation`: rivaluta entrambe le dimensioni salvo quelle con override esplicito (`updated_likelihood`/`updated_impact` non `None`) o flag `keep_*_unchanged=True`.
       - Altrimenti (modifiche mirate): rivaluta `L` solo se `prev_changed or bool(parsed.additional_rule_l)` (e nessun override/keep su L); rivaluta `I` solo se `mit_changed or bool(parsed.additional_rule_i)` (e nessun override/keep su I).
     - Se `eval_l or eval_i`: costruisce contesto e regole temporanee (senza mutare `state`) e chiama `risk_analyzer.evaluate_single_threat(..., reclassify_measures=reclassify, eval_likelihood=eval_l, eval_impact=eval_i)`. Imposta `reevaluated = True`. Se lo stato risultante è `EvaluationStatus.ERROR`, sostituisce `response_text` con il messaggio di errore LLM preservando i punteggi precedenti; altrimenti azzera `response_text = ""` così da far mostrare la scheda aggiornata dal chiamante.
     - Altrimenti, se `reclassify` è `True` (es. utente ha modificato `security_measures` ma ha chiesto di non ricalcolare L/I), esegue solo `risk_analyzer.classify_security_measures(...)` aggiornando `preventive_measures` e `mitigative_measures`.
  4. **Override manuale punteggi e fallback su `entities`:**
     - Se `not reevaluated` e `updated_likelihood` / `updated_impact` è ancora `None` (e non c'è `keep_*_unchanged`), controlla se `entities.get("target_parameter")` è `"likelihood"` o `"impact"` con `entities.get("suggested_score")` intero in `1..5` (utile soprattutto al primo turno dopo `intent_chain`).
     - Se `updated_l is not None or updated_i is not None`, invoca `target_record.update_scores(likelihood=updated_l, impact=updated_i, status=EvaluationStatus.EVALUATED, clear_error=True)`.
  5. Se presenti, applica `parsed.updated_likelihood_reasoning` e/o `parsed.updated_impact_reasoning` sul record e restituisce `response_text`.

#### `handle_discuss_modify`

```python
def handle_discuss_modify(
    user_input: str,
    state: SessionStateData,
    chain_factory: LLMChainFactory,
    entities: Dict[str, Any],
    risk_analyzer: Optional[RiskAnalyzer] = None,
) -> Tuple[str, SessionStateData]
```

- **Comportamento passo-passo:**
  1. Risolve il target tramite `_resolve_discussion_target(user_input, state, entities)`. Se `early_msg is not None` o `target_record is None`, ritorna subito `(early_msg or ..., state)`.
  2. Se `not entered_new and _is_direct_close_command(effective_input)`: salva `backup_record`, azzera `active_threat_id` e `active_threat_backup`, imposta `state.bot_state = BotStateEnum.IDLE` e ritorna `_format_final_discussion_summary(target_record, backup_record)`.
  3. Costruisce `prompt_input`: nei turni successivi al primo (`not entered_new and state.chat_history`) antepone `format_recent_history(state.chat_history)`.
  4. Sanifica tutti i campi testuali del `target_record` con `prompt.sanitize_xml_content` e invoca `invoke_structured_prompt` con `prompt.DISCUSS_MODIFY_PROMPT` e `DiscussModifySchema`.
  5. Se `parsed is None` (errore LLM), mantiene la discussione aperta (`DISCUSSING_THREAT`) e invita l'utente a riprovare o digitare `cancel` / `annulla`.
  6. Applica le modifiche tramite `_apply_discussion_changes(...)`.
  7. **Chiusura via LLM (`parsed.is_finished`):**
     - Se la rivalutazione è fallita (`status == EvaluationStatus.ERROR` e `response_text` contiene `"Re-evaluation failed due to an LLM error"`), **non chiude** la discussione e ritorna l'errore così l'utente può riprovare o annullare.
     - Altrimenti azzera `active_threat_id` e `active_threat_backup`, riporta `bot_state = BotStateEnum.IDLE` e restituisce `_format_final_discussion_summary(record=target_record, backup=backup_record, explanation=response_text)`.
  8. **Risposte intermedie (`parsed.is_finished == False`):**
     - Se `entered_new` oppure `parsed.show_current_state` oppure `not response_text` (es. dopo ricalcolo automatico): mostra la scheda completa `_format_threat_state(target_record, ...)` seguita da `follow_up` e `_CONTINUE_FOOTER`.
     - Altrimenti (risposta conversazionale pura o conferma di override manuale con testo esplicito) restituisce direttamente `response_text`.

---

### 5.5 `rag_info.py` — Q&A sulla Documentazione (RAG)

Modulo sorgente: [`llm_handler/handlers/rag_info.py`](../llm_handler/handlers/rag_info.py).

#### `handle_rag_info`

```python
def handle_rag_info(
    user_input: str,
    state: SessionStateData,
    rag_engine: RAGEngine,
    chain_factory: LLMChainFactory,
) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `user_input: str`: domanda dell'utente.
  - `state: SessionStateData`: stato corrente (fornisce `chat_history` e `general_context`).
  - `rag_engine: RAGEngine`: motore vettoriale del workspace.
  - `chain_factory: LLMChainFactory`: factory per ottenere la catena Q&A.
- **Valore di ritorno:** `Tuple[str, SessionStateData]`.
- **Comportamento:**
  1. Recupera i chunk semanticamente più rilevanti con `rag_engine.retrieve_context(user_input, k=4)` (soggetti alla soglia `RAG_SCORE_THRESHOLD` configurata nel motore).
  2. Ottiene la catena `chain = chain_factory.get_rag_info_chain()`.
  3. Formatta gli ultimi messaggi tramite `format_recent_history(state.chat_history)` (max 6 messaggi, max 500 caratteri ciascuno) costruendo `effective_input` con intestazioni `"Recent Conversation History:"` e `"Current Question:"` se la cronologia è non vuota.
  4. Sanifica `state.general_context or "None provided."`, `rag_context` e `effective_input` con `prompt.sanitize_xml_content`.
  5. Invoca `chain.invoke(...)` e restituisce `(str(response.content), state)`.
  6. **Gestione errori:** qualsiasi eccezione viene loggata con `logger.error("RAG info query failed: %s", exc)` e restituisce un messaggio leggibile `"An error occurred while querying the knowledge base: <exc>"` senza alterare `state`.

---

### 5.6 `asset_extract.py` — Estrazione Asset via Chat

Modulo sorgente: [`llm_handler/handlers/asset_extract.py`](../llm_handler/handlers/asset_extract.py).

#### `handle_asset_extract`

```python
def handle_asset_extract(
    state: SessionStateData,
    asset_extractor: AssetExtractor,
) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `state: SessionStateData`: stato corrente (`asset_extraction_mode`, `general_context`, `extracted_assets`).
  - `asset_extractor: AssetExtractor`: estrattore dual-mode configurato sulla directory `system_documents/` del workspace.
- **Valore di ritorno:** `Tuple[str, SessionStateData]`.
- **Comportamento passo-passo:**
  1. Legge la modalità selezionata da `getattr(state, "asset_extraction_mode", "contextual")` (`"contextual"` oppure `"clustering"`).
  2. Verifica `has_docs = bool(asset_extractor.list_documents())`. Se non sono presenti documenti in `system_documents/`, usa `extra_text = state.general_context` come sorgente testuale di fallback; altrimenti passa `extra_text = ""`.
  3. Invoca `asset_extractor.extract_assets_pipeline(extra_text=extra_text, general_context=state.general_context, mode=selected_mode)`. In caso di eccezione logga `logger.error` e restituisce `"An error occurred during asset extraction: <exc>"`.
  4. **Gestione output vuoto:**
     - Se `res.candidate_terms_count == 0` e `res.failed_chunks > 0`: segnala che tutti i chunk hanno subito errori LLM mostrando `res.last_error`.
     - Se `res.candidate_terms_count == 0` e `failed_chunks == 0`: informa che non ci sono né documenti in `system_documents/` né testo utile in `general_context`.
     - Se `not res.final_assets`: riporta il conteggio dei candidati e dei cluster elaborati precisando che nessun asset proteggibile è stato selezionato.
  5. **Merge case-insensitive in `state.extracted_assets`:**
     Indicizza gli asset esistenti in `existing_map = {a.name.lower(): a for a in state.extracted_assets}`. Per ogni `item` in `res.described_assets`:
     - se `item.name.lower()` non è presente, appende `item` a `state.extracted_assets`;
     - se è già presente ma la descrizione esistente è vuota o uguale al placeholder `"Descrizione non disponibile."`, la aggiorna con `item.description`.
  6. **Formattazione report metriche:** genera un blocco riepilogativo differenziato in base a `extraction_mode` (`"contextual"` mostra chunk processati, candidati grezzi e asset unici; `"clustering"` mostra noun candidati spaCy, `optimal_k`, `best_silhouette_score`, cluster dopo coesione/merge e cluster selezionati dall'LLM), seguito dall'elenco puntato degli asset estratti con le relative descrizioni.
