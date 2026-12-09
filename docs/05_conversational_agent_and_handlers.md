# Agente Conversazionale, Macchina a Stati e Handler (`llm_handler/`)

Questo documento descrive in dettaglio il sottosistema conversazionale di **Risk Assessment Copilot (`Risk_Analysis_Bot`)**, composto dall'orchestratore [`llm_handler/executor.py`](../llm_handler/executor.py), dal modulo di formattazione [`llm_handler/formatting.py`](../llm_handler/formatting.py), dalle utility condivise e dagli schemi validati ([`llm_handler/handlers/common.py`](../llm_handler/handlers/common.py), [`llm_handler/handlers/schemas.py`](../llm_handler/handlers/schemas.py)), dai moduli estratti di supporto (`threat_resolver.py`, `change_applier.py`, `threat_filter.py`) e dai 6 handler in [`llm_handler/handlers/`](../llm_handler/handlers/__init__.py).

Per la definizione dei modelli Pydantic completi e dei prompt di sistema consultare [01_config_models_prompts.md](./01_config_models_prompts.md); per i dettagli sulle catene LangChain e su `RiskAnalyzer` consultare [02_llm_chains_and_risk_analyzer.md](./02_llm_chains_and_risk_analyzer.md); per il reset conversazionale lato UI consultare [07_ui_streamlit.md](./07_ui_streamlit.md).

---

## 1. Architettura del Layer Conversazionale

Il layer `llm_handler/` funge da ponte tra l'interfaccia utente (`ui/tab_chat.py`) e i motori applicativi in `core/` (`LLMChainFactory`, `RAGEngine`, `RiskAnalyzer`, `AssetExtractor`). Il suo punto di ingresso è `RiskAgentExecutor.process_message(user_input, state)`, un orchestratore stateless rispetto alla propria istanza che riceve lo stato della sessione (`SessionStateData`), determina il flusso corretto (continuazione di un flusso multi-turno attivo oppure classificazione tramite `intent_chain`), delega l'esecuzione a uno dei 6 handler e restituisce la coppia `(output_text, updated_state)` con la `chat_history` aggiornata.

```mermaid
flowchart TD
    UI["ui/tab_chat.py (render_chat_tab)"] -->|"process_message(user_input, state)"| EX["RiskAgentExecutor (llm_handler/executor.py)"]
    EX -->|"state.active_intent() + is_cancel_command"| CANCEL["cancel_active_flow(state) -> IDLE"]
    EX -->|"active_intent == SINGLE_THREAT_ANALYSIS"| H_SINGLE["SingleThreatHandler (single_threat.py)"]
    EX -->|"active_intent == DISCUSS_MODIFY"| H_DISCUSS["DiscussModifyHandler (discuss.py)"]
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
   - **Comportamento:** `state.pending_threat` contiene un dizionario con i valori finora estratti (alcuni dei quali sono ancora `None`). Finché almeno uno dei tre campi manca, i messaggi successivi vengono instradati direttamente a `SingleThreatHandler` (`handle_single_threat_analysis`) bypassando `intent_chain`, così da permettere all'utente di integrare i parametri mancanti (inclusa l'indicazione esplicita dell'assenza di misure di sicurezza tramite frasi inglesi riconosciute come `None` o `no security measures`).

3. **`AWAITING_THREAT_CONFIRMATION` (`"AWAITING_THREAT_CONFIRMATION"`)**
   - **Ruolo:** stato di conferma pre-esecuzione. Tutti e tre i parametri (`threat`, `affected_assets`, `security_measures`) sono valorizzati in `state.pending_threat`.
   - **Comportamento:** il bot mostra il riepilogo strutturato e attende dall'utente:
     - un comando di conferma esplicita (`_is_confirm_command`, es. `confirm`, `confirmed`, `yes`, `ok`, `proceed`, `start`, `go`), che fa partire `risk_analyzer.evaluate_single_threat(...)`, aggiunge il `ThreatRecord` a `state.assessment_results`, azzera `pending_threat` e riporta `bot_state` a `IDLE`;
     - una richiesta di modifica dei parametri (es. cambio misure o asset), che aggiorna `state.pending_threat` tramite `_extract_parameters` (o `_is_explicit_no_measures`) e mantiene `bot_state` in `AWAITING_THREAT_CONFIRMATION` ripresentando il recap aggiornato;
     - un comando di annullamento (`is_cancel_command`), che scarta `pending_threat` e torna a `IDLE`.

4. **`AWAITING_THREAT_SELECTION` (`"AWAITING_THREAT_SELECTION"`)**
   - **Ruolo:** stato di disambiguazione per il flusso `discuss_modify`. Viene raggiunto quando la ricerca iniziale tramite `find_matching_threats` (`threat_resolver.py`) individua più di un `ThreatRecord` corrispondente alla richiesta dell'analista (`len(matches) > 1`).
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
| `active_threat_backup` | `Optional[ThreatRecord]` | `None` | `DISCUSSING_THREAT` | Copia profonda (`model_copy(deep=True)`) dello stato del `ThreatRecord` al momento dell'ingresso in `DISCUSSING_THREAT`. Usata sia per calcolare il diff finale (`format_final_discussion_summary` in `formatting.py`) sia per il rollback atomico in `cancel_active_flow`. Azzerata a `None` contestualmente a `active_threat_id`. |

---

### 2.3 Logica di Precedenza in `RiskAgentExecutor.process_message`

La precedenza di routing in `RiskAgentExecutor.process_message` ([`llm_handler/executor.py`](../llm_handler/executor.py)) delega a `state.active_intent()` ([`models.py`](../models.py)) la risoluzione di eventuali flussi multi-turno già attivi (controllando sia `bot_state` sia i campi di stato effettivi `pending_threat`, `pending_discussion_candidates`, `active_threat_id`), per evitare che l'agente resti bloccato o instradi erroneamente verso `intent_chain`.

All'inizio di `process_message(user_input, state)`, viene invocato `active_intent = state.active_intent()`:

L'ordine di valutazione è rigorosamente gerarchico:

1. **Priorità 1 — Intercettazione Annullamento (`is_cancel_command`):**
   Se `active_intent is not None` **e** `is_cancel_command(user_input)` restituisce `True`, viene invocato immediatamente `cancel_active_flow(state)`. Non viene eseguita alcuna chiamata LLM (né `intent_chain`, né `STATE_EXTRACTOR_PROMPT`, né `DISCUSS_MODIFY_PROMPT`). I due messaggi (`user` e `assistant`) vengono accodati a `chat_history` e il metodo ritorna subito.
   - *Nota:* se il bot è in `IDLE` (`active_intent is None`), un comando come `"stop"` o `"cancel"` **non** attiva `cancel_active_flow`, ma prosegue verso `intent_chain`.

2. **Priorità 2 — Flusso Multi-Turno Attivo (`active_intent is not None`):**
   - `SINGLE_THREAT_ANALYSIS` (se `pending_threat` / `AWAITING_THREAT_DETAILS` / `AWAITING_THREAT_CONFIRMATION`) oppure `DISCUSS_MODIFY` (se `pending_discussion_candidates` / `active_threat_id` / `AWAITING_THREAT_SELECTION` / `DISCUSSING_THREAT`).
   - `intent` viene impostato a `active_intent` ed `entities` a `{}`. L'`intent_chain` viene **completamente bypassata**: anche un messaggio generico o breve (es. `"None"`, `"Server DB"`, `"confirm"`, `"1"`) viene gestito nel contesto dell'handler attivo.
   - All'interno di `handle_discuss_modify` → `resolve_discussion_target` (`threat_resolver.py`), `state.active_threat_id` viene controllato prima di `state.pending_discussion_candidates`: ciò garantisce che, se una sessione di discussione è attiva, prevalga sempre rispetto a eventuali residui di selezione.

3. **Priorità 3 — Stato `IDLE` (`active_intent is None`, Routing tramite `intent_chain`):**
   Solo quando `state.active_intent()` restituisce `None`, il messaggio viene sanificato tramite `prompt.sanitize_xml_content(user_input)` e passato a `self.intent_chain.invoke({"input": ...})`.
   - In caso di eccezione durante l'invocazione o il parsing di `intent_chain`, l'errore viene loggato (`logger.error("Routing error: %s", e)`) e il router degrada in sicurezza a `intent = IntentType.UNKNOWN`, `entities = {}`.

---

### 2.4 Tabella Completa delle Transizioni

| Stato Iniziale | Condizione / Input Utente | Azione / Effetti Collaterali su `SessionStateData` | Stato Finale |
| :--- | :--- | :--- | :--- |
| **Qualsiasi stato attivo** (`state.active_intent() is not None`) | `is_cancel_command(user_input)` è `True` | `cancel_active_flow(state)`: azzera `pending_threat`, `pending_discussion_candidates`, `pending_discussion_input`; se `active_threat_id` è presente ripristina il record in `assessment_results` da `active_threat_backup` e azzera `active_threat_id` e `active_threat_backup`. | `IDLE` |
| **Qualsiasi stato** | Azione UI: cambio chat, creazione chat, eliminazione chat, importazione file JSON minacce (`ui/sidebar.py`), cambio chat al bootstrap (`app.py`) o click su `"Svuota Chat"` (`ui/tab_chat.py`) | `refresh_conversational_context(state)` ([`ui/helpers.py`](../ui/helpers.py)): azzera `pending_threat`, `pending_discussion_candidates`, `pending_discussion_input`, `active_threat_id`, `active_threat_backup` (senza eseguire rollback su `assessment_results`, salvo salvataggi precedenti). | `IDLE` |
| `IDLE` | `intent_chain` → `RAG_INFO`, `BATCH_ASSESSMENT`, `REEVALUATE_FILTERED`, `ASSET_EXTRACT`, `UNKNOWN` (o errore routing) | Esegue l'handler corrispondente (o risposta di fallback per `UNKNOWN`). Aggiorna `assessment_results` (per batch/reevaluate) o `extracted_assets` (per asset_extract). | `IDLE` |
| `IDLE` | `intent_chain` → `SINGLE_THREAT_ANALYSIS` con almeno 1 parametro mancante dopo estrazione | Salva `pending_threat` parziale con i campi estratti/`None`; risponde chiedendo i parametri mancanti. | `AWAITING_THREAT_DETAILS` |
| `IDLE` | `intent_chain` → `SINGLE_THREAT_ANALYSIS` con tutti e 3 i parametri valorizzati (da `entities` o da `_extract_parameters` / `_is_explicit_no_measures`) | Salva `pending_threat` completo (`threat`, `affected_assets`, `security_measures`); mostra recap di conferma. | `AWAITING_THREAT_CONFIRMATION` |
| `AWAITING_THREAT_DETAILS` | Input con parametri ancora incompleti dopo `_extract_parameters` / `_is_explicit_no_measures` | Aggiorna `pending_threat` unendo i nuovi valori a quelli già presenti; ripropone i parametri mancanti. | `AWAITING_THREAT_DETAILS` |
| `AWAITING_THREAT_DETAILS` | Input che completa tutti e 3 i parametri (es. `"None"` quando mancavano solo `security_measures`) | Aggiorna `pending_threat` completo; mostra il recap di conferma. | `AWAITING_THREAT_CONFIRMATION` |
| `AWAITING_THREAT_CONFIRMATION` | `_is_confirm_command(user_input)` è `True` | `_execute_single_threat_analysis`: azzera `pending_threat`, crea `ThreatRecord`, invoca `risk_analyzer.evaluate_single_threat(...)`, appende il record a `assessment_results`. | `IDLE` |
| `AWAITING_THREAT_CONFIRMATION` | Input di modifica (non conferma e non annullamento) | Aggiorna `pending_threat` tramite `_is_explicit_no_measures` o `_extract_parameters` mantenendo i valori precedenti come fallback; mostra il recap `"Updated Threat Parameters"`. | `AWAITING_THREAT_CONFIRMATION` |
| `IDLE` | `intent_chain` → `DISCUSS_MODIFY`, ma `assessment_results` è vuoto o `find_matching_threats` non trova match (`len == 0`) | Nessuna modifica allo stato; restituisce messaggio informativo. | `IDLE` |
| `IDLE` | `intent_chain` → `DISCUSS_MODIFY` con esattamente 1 match (`len == 1`) | Imposta `active_threat_id = target.id` e `active_threat_backup = target.model_copy(deep=True)`. Esegue subito `DISCUSS_MODIFY_PROMPT` e `apply_discussion_changes`. | `DISCUSSING_THREAT` *(oppure `IDLE` se `parsed.is_finished == True` senza errori di rivalutazione)* |
| `IDLE` | `intent_chain` → `DISCUSS_MODIFY` con più match (`len > 1`) | Imposta `pending_discussion_candidates = [r.id for r in matches]` e `pending_discussion_input = user_input`. Mostra la lista numerata dei candidati. | `AWAITING_THREAT_SELECTION` |
| `AWAITING_THREAT_SELECTION` | Nessun candidato più presente in `assessment_results` | Azzera `pending_discussion_candidates` e `pending_discussion_input`; restituisce messaggio di errore. | `IDLE` |
| `AWAITING_THREAT_SELECTION` | Selezione non valida/ambigua (`resolve_candidate_selection` → `None`) | Mantiene `pending_discussion_candidates` e `pending_discussion_input`; ripropone la lista con intestazione `"Invalid selection"`. | `AWAITING_THREAT_SELECTION` |
| `AWAITING_THREAT_SELECTION` | Selezione valida (numero `#N`/`N` o nome univoco) | Azzera `pending_discussion_candidates` e `pending_discussion_input`; imposta `active_threat_id` e `active_threat_backup`; esegue `DISCUSS_MODIFY_PROMPT` con `effective_input`. | `DISCUSSING_THREAT` *(oppure `IDLE` se `parsed.is_finished == True` senza errori)* |
| `DISCUSSING_THREAT` | Il record `active_threat_id` non esiste più in `assessment_results` | Azzera `active_threat_id` e `active_threat_backup`; informa che la discussione è stata resettata. | `IDLE` |
| `DISCUSSING_THREAT` | `_is_direct_close_command(user_input)` è `True` (e `entered_new == False`) | Consolida le modifiche, genera `format_final_discussion_summary` (diff vs `active_threat_backup`), azzera `active_threat_id` e `active_threat_backup`. | `IDLE` |
| `DISCUSSING_THREAT` | Errore LLM (`parsed is None`) oppure richiesta intermedia (`parsed.is_finished == False`) oppure errore durante rivalutazione (`status == ERROR`) | Applica eventuali aggiornamenti/ricalcoli al `ThreatRecord` (se `parsed` valido) e mantiene la discussione aperta con `active_threat_id` e `active_threat_backup` intatti. | `DISCUSSING_THREAT` |
| `DISCUSSING_THREAT` | `parsed.is_finished == True` (e nessun errore di rivalutazione bloccante) | Applica eventuali ultime modifiche, mostra `format_final_discussion_summary`, azzera `active_threat_id` e `active_threat_backup`. | `IDLE` |

---
## 3. Reference di `llm_handler/executor.py`

Modulo sorgente: [`llm_handler/executor.py`](../llm_handler/executor.py).

### 3.1 Costante `CANCEL_PHRASES`

Set di 10 stringhe inglesi normalizzate (minuscole) riconosciute come comandi di annullamento/uscita da qualsiasi flusso attivo:

```python
CANCEL_PHRASES = {
    "cancel",
    "cancel all",
    "cancel analysis",
    "cancel changes",
    "exit",
    "abort",
    "quit",
    "stop",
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
- **Comportamento interno:** delega a `normalize_command_phrase(user_input)` (rimuove spazi, `/` iniziale es. `/cancel`, punteggiatura finale e converte in minuscolo) e verifica l'appartenenza a `CANCEL_PHRASES`.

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

#### `__init__` e `register_handler`

```python
def __init__(
    self,
    chain_factory: LLMChainFactoryProtocol,
    handlers: Mapping[IntentType, IntentHandler],
) -> None
```

- **Parametri:**
  - `chain_factory: LLMChainFactoryProtocol`: factory per ottenere `self.intent_chain = self.chain_factory.get_intent_chain()`.
  - `handlers: Mapping[IntentType, IntentHandler]`: registry che associa ciascun `IntentType` al rispettivo `IntentHandler` (OCP + ISP; `RiskAgentExecutor` non dipende più direttamente da `RAGEngine`, `RiskAnalyzer` o `AssetExtractor`).
- **`register_handler(intent: IntentType, handler: IntentHandler) -> None`:** consente di registrare o sostituire dinamicamente un handler senza modificare `RiskAgentExecutor`.
- **Factory helper `build_default_executor(chain_factory, rag_engine, risk_analyzer, asset_extractor=None) -> RiskAgentExecutor`:** costruisce il registry standard con `SingleThreatHandler`, `RagInfoHandler`, `BatchAssessmentHandler`, `ReevaluateFilteredHandler`, `DiscussModifyHandler` e (se `asset_extractor` è fornito) `AssetExtractHandler`.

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
  1. Interroga `active_intent = state.active_intent()`.
  2. Se `active_intent is not None` e `is_cancel_command(user_input)` è `True`, invoca `cancel_active_flow(state)`, appende il turno utente e il turno assistente a `updated_state.chat_history` e ritorna immediatamente.
  3. Determina `(intent, entities)`: se `active_intent is not None`, usa `intent = active_intent` ed `entities = {}`; altrimenti invoca `self.intent_chain.invoke({"input": prompt.sanitize_xml_content(user_input)})` (con fallback a `IntentType.UNKNOWN` su errore).
  4. Esegue il lookup sul registry `handler = self._handlers.get(intent)`:
     - se `handler is None` (es. `IntentType.UNKNOWN`), restituisce `"Intent not recognized. Please reformulate your request."`;
     - altrimenti invoca `handler.handle(IntentRequest(user_input=user_input, state=state, entities=entities))`.
  5. Appende `{"role": "user", "content": user_input}` e `{"role": "assistant", "content": output_text}` a `updated_state.chat_history`.
  6. Restituisce `(output_text, updated_state)`.

---

## 4. Reference delle Utility Condivise e degli Schemi (`common.py`, `schemas.py`, `__init__.py`)

### 4.1 `llm_handler/handlers/__init__.py`

Modulo di re-export pubblico ([`llm_handler/handlers/__init__.py`](../llm_handler/handlers/__init__.py)) che espone in `__all__` il contratto (`IntentHandler`, `IntentRequest` da [`base.py`](../llm_handler/handlers/base.py)), i 6 adapter (`SingleThreatHandler`, `RagInfoHandler`, `BatchAssessmentHandler`, `ReevaluateFilteredHandler`, `DiscussModifyHandler`, `AssetExtractHandler`) e le 6 funzioni `handle_*`.

---

### 4.2 `llm_handler/handlers/common.py`

Modulo sorgente: [`llm_handler/handlers/common.py`](../llm_handler/handlers/common.py). Definisce il `TypeVar("T", bound=BaseModel)`.

**Scopo del modulo:** centralizza le utility condivise dai diversi handler (`single_threat.py`, `reevaluate.py`, `discuss.py`, `rag_info.py`, `threat_resolver.py`, `threat_filter.py`, `change_applier.py`, `schemas.py`):
1. Normalizzare i comandi brevi (`normalize_command_phrase`), verificare il matching di termini con word-boundary (`term_matches_text`) e unire contesto/regole temporanee (`merge_temporary_evaluation_context`).
2. Pulire valori stringa ambigui provenienti dai JSON dell'LLM (`"null"`, `"none"`, spazi) distinguendo tra dato mancante e assenza esplicita di misure (`clean_optional_str`).
3. Fornire agli handler una finestra compatta della conversazione recente senza saturare la context window (`format_recent_history`).
4. Invocare prompt a output strutturato con sanificazione anti-injection, retry (`core.llm_utils.invoke_with_retry`) e fallback automatico su `JsonOutputParser` (`invoke_structured_prompt`).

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

Modulo sorgente: [`llm_handler/handlers/schemas.py`](../llm_handler/handlers/schemas.py) — re-export retrocompatibile dei tre modelli Pydantic (`StateExtractionSchema`, `ReevaluateExtractionSchema`, `DiscussModifySchema`) la cui sede canonica è ora [`core/schemas.py`](../core/schemas.py).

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

- **`_NO_MEASURES_PHRASES`**: set di 8 espressioni inglesi che indicano assenza esplicita di controlli di sicurezza (`"none"`, `"no"`, `"no measures"`, `"no security measures"`, `"no controls"`, `"nothing"`, `"n/a"`, `"zero"`).
- **`_CONFIRM_PHRASES`**: set di 7 espressioni inglesi di conferma (`"confirm"`, `"confirmed"`, `"yes"`, `"ok"`, `"proceed"`, `"start"`, `"go"`).
- **`_is_explicit_no_measures(user_input: str) -> bool`**: restituisce `normalize_command_phrase(user_input) in _NO_MEASURES_PHRASES`.
- **`_is_confirm_command(user_input: str) -> bool`**: restituisce `normalize_command_phrase(user_input) in _CONFIRM_PHRASES`.

#### Helper di Formattazione ed Esecuzione

- **`_format_missing_parameters_message(threat: Optional[str], assets: Optional[str], measures: Optional[str]) -> str`**: costruisce il riepilogo dei parametri correnti (mostrando `*(missing)*` per i campi mancanti), elenca i nomi tecnici dei campi richiesti (`threat`, `affected_assets`, `security_measures`) e ricorda i comandi `None` e `cancel`.
- **`_format_confirmation_recap(threat: str, assets: str, measures: str, updated: bool = False) -> str`**: genera l'intestazione `"### Updated Threat Parameters — Please Confirm"` se `updated=True`, altrimenti `"### Threat Analysis Recap — Please Confirm"`, mostrando i 3 parametri e invitando a rispondere `confirm` o `cancel`.
- **`_execute_single_threat_analysis(threat: str, assets: str, measures: str, state: SessionStateData, risk_analyzer: RiskAnalyzer) -> Tuple[str, SessionStateData]`**:
  1. Azzera `state.pending_threat = None` e imposta `state.bot_state = BotStateEnum.IDLE`.
  2. Crea un nuovo `ThreatRecord` con `id=str(uuid.uuid4())`.
  3. Invoca `risk_analyzer.evaluate_single_threat(record=record, general_context=state.general_context, rules_l=state.custom_rules_likelihood, rules_i=state.custom_rules_impact, num_iterations=state.num_iterations)`.
  4. Appende `evaluated_record` a `state.assessment_results` (anche in caso di errore).
  5. Delega la resa Markdown del report a `format_single_threat_result(evaluated_record)` ([`llm_handler/formatting.py`](../llm_handler/formatting.py)), che gestisce sia il blocco `"### Threat Analysis Failed"` in caso di `EvaluationStatus.ERROR` sia `"### Threat Analysis Completed"`.
- **`_extract_parameters(user_input: str, current_threat: Optional[str], current_assets: Optional[str], current_measures: Optional[str], chain_factory: LLMChainFactoryProtocol) -> Tuple[Optional[str], Optional[str], Optional[str]]`**:
  Invoca `invoke_structured_prompt` con `prompt.STATE_EXTRACTOR_PROMPT` e `StateExtractionSchema`, passando `"null"` al posto di eventuali valori `None`. Applica il fallback `extracted.<field> or current_<field>` per non perdere i valori già raccolti se il modello restituisce `None` o fallisce.

#### `handle_single_threat_analysis`

```python
def handle_single_threat_analysis(
    user_input: str,
    state: SessionStateData,
    risk_analyzer: RiskAnalyzerProtocol,
    chain_factory: LLMChainFactoryProtocol,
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
    risk_analyzer: RiskAnalyzerProtocol,
) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `state: SessionStateData`: stato corrente contenente `assessment_results`, `general_context`, `custom_rules_likelihood`, `custom_rules_impact`, `num_iterations`.
  - `risk_analyzer: RiskAnalyzerProtocol`: motore di analisi del rischio.
- **Valore di ritorno:** `Tuple[str, SessionStateData]`.
- **Comportamento:**
  1. **Guard clause:** se `state.assessment_results` è vuoto, restituisce `"No threats present in the assessment report to evaluate. Please load a threat file before proceeding."` lasciando lo stato inalterato.
  2. Invoca `risk_analyzer.evaluate_list_of_threats(...)` su tutta la lista e assegna il risultato a `state.assessment_results`.
  3. Delega a `format_assessment_summary_list(...)` ([`llm_handler/formatting.py`](../llm_handler/formatting.py)) con `sort_by_risk=True` e intestazione `"Batch Assessment Completed (<N> threats processed)"`.

---

### 5.3 `reevaluate.py` & `threat_filter.py` — Rivalutazione Mirata/Filtrata

Moduli sorgente: [`llm_handler/handlers/reevaluate.py`](../llm_handler/handlers/reevaluate.py) e [`llm_handler/handlers/threat_filter.py`](../llm_handler/handlers/threat_filter.py).

- **`threat_filter.py`** isola il parsing delle espressioni numeriche (`filter_threats_by_condition`, `_NUMERIC_FILTER_PATTERN`), la risoluzione delle keyword (`resolve_filter_keyword`) e la selezione combinata (`match_threats_for_reevaluation` usando `common.term_matches_text(..., allow_plural_s=True)`). `reevaluate.py` riesporta `filter_threats_by_condition` per retrocompatibilità.
- **`handle_reevaluate_filtered`** orchestra: estrazione opzionale delle regole temporanee via `REEVALUATE_EXTRACTOR_PROMPT`, selezione via `match_threats_for_reevaluation`, merge temporaneo del contesto tramite `merge_temporary_evaluation_context`, esecuzione di `risk_analyzer.evaluate_list_of_threats` sul solo sottoinsieme e formattazione finale tramite `formatting.format_assessment_summary_list`.

---

### 5.4 `discuss.py`, `threat_resolver.py` & `change_applier.py` — Discussione, Disambiguazione e Modifica Interattiva

Moduli sorgente: [`llm_handler/handlers/discuss.py`](../llm_handler/handlers/discuss.py), [`llm_handler/handlers/threat_resolver.py`](../llm_handler/handlers/threat_resolver.py) e [`llm_handler/handlers/change_applier.py`](../llm_handler/handlers/change_applier.py).

- **`threat_resolver.py`** gestisce ricerca e disambiguazione (`find_matching_threats`, `resolve_candidate_selection`, `resolve_discussion_target`) usando `common.term_matches_text` e `formatting.format_candidate_selection_prompt`.
- **`change_applier.py`** incapsula `apply_discussion_changes` suddiviso in `_apply_field_updates`, `_resolve_reeval_flags` (con merge temporaneo tramite `merge_temporary_evaluation_context`) e `_apply_manual_score_overrides`.
- **`discuss.py`** resta un orchestratore snello (183 righe): verifica `resolve_discussion_target`, gestisce l'uscita rapida `_is_direct_close_command` (tramite `normalize_command_phrase`), invoca `DISCUSS_MODIFY_PROMPT` via `invoke_structured_prompt`, applica le modifiche con `apply_discussion_changes` e delega la resa Markdown a `formatting.format_threat_state` e `formatting.format_final_discussion_summary`.

---

### 5.5 `rag_info.py` — Q&A sulla Documentazione (RAG)

Modulo sorgente: [`llm_handler/handlers/rag_info.py`](../llm_handler/handlers/rag_info.py).

#### `handle_rag_info`

```python
def handle_rag_info(
    user_input: str,
    state: SessionStateData,
    rag_engine: KnowledgeBaseProtocol,
    chain_factory: LLMChainFactoryProtocol,
) -> Tuple[str, SessionStateData]
```

- **Parametri:**
  - `user_input: str`: domanda dell'utente.
  - `state: SessionStateData`: stato corrente (fornisce `chat_history` e `general_context`).
  - `rag_engine: KnowledgeBaseProtocol`: motore vettoriale del workspace.
  - `chain_factory: LLMChainFactoryProtocol`: factory per ottenere la catena Q&A.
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
    asset_extractor: AssetExtractionServiceProtocol,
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
  5. **Merge case-insensitive in `state.extracted_assets`:** delega a `merge_asset_records(state.extracted_assets, res.described_assets)` per unire gli asset senza duplicati ed arricchire eventuali descrizioni placeholder (`DEFAULT_UNAVAILABLE_DESCRIPTION`).
  6. **Formattazione report metriche:** genera un blocco riepilogativo differenziato in base a `extraction_mode` (`"contextual"` mostra chunk processati, candidati grezzi e asset unici; `"clustering"` mostra noun candidati spaCy, `optimal_k`, `best_silhouette_score`, cluster dopo coesione/merge e cluster selezionati dall'LLM), seguito dall'elenco puntato degli asset estratti con le relative descrizioni.
