# llm-batch-orchestrator

Libreria Python per eseguire **lotti di richieste verso provider LLM in concorrenza**, con rate limiting,
retry con backoff, validazione dei dati e logging strutturato. Nasce da un problema concreto:
uno script notturno che chiama l'API una richiesta alla volta, impiega tutta la notte con qualche migliaio
di documenti e, al primo `429`, butta via il lavoro già fatto.

Non servono chiavi API: il progetto si costruisce e si testa contro **provider simulati** inclusi nel pacchetto.

> Progetto didattico (modulo Python avanzato). Le motivazioni delle scelte sono la parte centrale di questo README.

## Installazione e uso rapido

```bash
pip install git+https://github.com/Murri-Hub/llm-batch-orchestrator.git
# oppure, per sviluppare:
git clone https://github.com/Murri-Hub/llm-batch-orchestrator.git && cd llm-batch-orchestrator
poetry install            # dipendenze runtime + gruppo dev
```

Da riga di comando (entry point `llm-batch`):

```bash
llm-batch providers                                    # provider e strategie registrati
llm-batch run --docs 20 --concurrency 10               # demo: 60 richieste sui 3 provider simulati
llm-batch --log-dir logs run --input richieste.jsonl --strategy threading
llm-batch benchmark --docs 40 --stress                 # riproduce i numeri di questo README
```

Da Python:

```python
from llm_batch_orchestrator import Orchestrator, EngineConfig, LLMRequest, TaskType

requests = [LLMRequest(id="doc1:summary", provider="fast", task=TaskType.SUMMARY, prompt="...")]
report = Orchestrator(EngineConfig(max_concurrency=20), strategy="asyncio").run(requests)

report.successes   # {request_id: LLMResponse}, nell'ordine di input
report.failures    # {request_id: FailureRecord(error_type, message, transient, attempts)}
report.metrics     # riuscite/fallite, retry, tempi, token stimati
```

`run()` funziona anche dentro un notebook (dove c'è già un event loop); in codice asincrono si usa `await orchestrator.arun(...)`.

## Architettura

```
LLMRequest ──▶ Batch (ids unici) ──▶ Orchestrator ──▶ Strategy ─┬─▶ SequentialStrategy
 (Pydantic)                                                      ├─▶ AsyncioStrategy   (principale)
                                                                 └─▶ ThreadingStrategy
                                                         │
                                  Handler: retry(logged(call)) + timed(provider call) + semaforo
                                                         │
                                  Provider (registrati con __init_subclass__): fast · slow · strict
                                                         │
                         parse_reply (pura) ──▶ LLMResponse | FailureRecord ──▶ BatchReport
```

| Modulo | Responsabilità |
|---|---|
| `models.py` | Modelli Pydantic ai confini: `LLMRequest`, `Batch`, `EngineConfig`, `LLMResponse`, `FailureRecord`, `BatchReport` |
| `pipeline.py` | Preparazione e post-processing in stile funzionale (funzioni pure, dati immutabili) |
| `providers/` | Interfaccia comune `Provider` + tre provider simulati |
| `engine.py` | `Handler` (unità di lavoro di una richiesta) e `Orchestrator` |
| `strategies.py` | Tre strategie intercambiabili, selezionabili per nome |
| `decorators.py` | `retry`, `timed`, `logged` componibili |
| `registry.py` | Auto-registrazione via `__init_subclass__` |
| `metrics.py`, `logging_config.py`, `benchmark.py`, `cli.py` | Metriche, logging, benchmark, riga di comando |

Si è lavorato per strati, dal basso: modelli e interfaccia provider, poi pipeline funzionale, infine il motore concorrente.

## Le scelte, con le ragioni (e le alternative scartate)

### 1. Concorrenza: asyncio come strategia principale

Il carico è **I/O-bound**: per ogni richiesta il programma passa quasi tutto il tempo ad *aspettare* la rete
(da decine di ms a secondi) e pochi microsecondi a costruire prompt e validare risposte. In questo scenario
quello che serve è sovrapporre le attese, non avere più CPU.

- **asyncio (scelta)**: una coroutine per richiesta costa qualche KB e un cambio di contesto *cooperativo* (nessun
  lock di sistema); migliaia di richieste in volo sono normali. Offre inoltre cancellazione strutturata
  (`task.cancel()`), raccolta dei risultati man mano che arrivano (`asyncio.wait`) e un semaforo molto leggero.
  Il suo limite: ogni punto di attesa deve essere `await`-abile, quindi serve un client asincrono.
- **threading (seconda strategia)**: un thread per chiamata bloccante. È il ripiego giusto quando il client
  del provider è sincrono, e rende il confronto misurabile. Costa uno stack per thread e lock di sistema; i
  thread non si possono interrompere dall'esterno (vedi "cancellazione").
- **sequenziale**: la linea di base, equivalente allo script originale.

### 2. Il ruolo del GIL e perché il multiprocessing sarebbe la scelta sbagliata

Il **GIL** (Global Interpreter Lock) permette a un solo thread alla volta di eseguire bytecode Python.
Questo *impedisce il parallelismo su lavoro CPU-bound*, ma **non** impedisce di sovrapporre attese di I/O:
un thread che sta aspettando un socket (o `time.sleep`) rilascia il GIL, e un altro può girare. Per questo
la strategia a thread funziona per questo carico, e il benchmark lo conferma (vedi sotto: stessi tempi di asyncio fino a concorrenza ~50).

Il **multiprocessing** serve ad aggirare il GIL quando il collo di bottiglia è la CPU. Qui sarebbe sbagliato perché:

1. **Risolve un problema che non abbiamo**: la CPU è quasi inattiva, aspettiamo la rete.
2. **Il limite di concorrenza e il rate limit sono stati globali**: un semaforo tra processi richiede
   `multiprocessing.Semaphore`/IPC, e la finestra di un provider con rate limit non si condivide gratis.
3. **Costi aggiunti**: avvio dei processi, serializzazione (pickle) di richieste e risultati, memoria per processo,
   metriche da aggregare a posteriori.
4. **Più difficile da testare e da cancellare** in modo pulito.

Si userebbe il multiprocessing se il post-processing diventasse pesante in CPU (parsing di PDF, OCR, embedding locali):
la combinazione giusta sarebbe allora asyncio per le chiamate + un `ProcessPoolExecutor` solo per quella fase.
Una nota: le build *free-threaded* di Python 3.13+ eliminano il GIL, ma non cambiano la conclusione, perché il
problema qui non è il parallelismo.

### 3. Il limite di concorrenza è un semaforo, non `sleep`

Il tetto alle chiamate simultanee è imposto da un `asyncio.Semaphore` (e da un `threading.BoundedSemaphore`
nella strategia a thread), preso **dentro un singolo tentativo**: in asyncio, mentre una richiesta dorme nel suo backoff
**non occupa uno slot** e un'altra può usarlo (c'è un test che lo misura). Nella strategia a thread no: il pool ha
tanti worker quanto il limite e un worker in backoff resta bloccato nella `sleep`, quindi durante i retry la concorrenza effettiva cala. È un altro piccolo svantaggio dei thread. `sleep` sparse nel codice sono
un limite *indiretto* (si stima un ritmo e si spera), fragile e non verificabile; un semaforo è un invariante
(`peak_in_flight <= max_concurrency`) che i test controllano misurando le chiamate realmente simultanee.

*Scartato*: **token bucket / rate limiter a frequenza** (limiterebbe richieste/secondo, non richieste in volo; è
un'estensione utile, vedi "Limiti"); **`ThreadPoolExecutor(max_workers=N)` come unico limite** (nasconderebbe
l'invariante; per questo anche la strategia a thread ha il suo semaforo esplicito, ridondante per costruzione
ma uniforme e testabile).

### 4. Errori transitori e permanenti

| Tipo | Esempi | Comportamento |
|---|---|---|
| `TransientError` | `RateLimitError` (429), `ProviderTimeoutError`, `MalformedResponseError` | ritentato con backoff esponenziale + jitter, rispettando `retry_after` |
| `PermanentError` | `InvalidRequestError` (400), `UnknownProviderError` | **mai** ritentato: ripetere la stessa richiesta non può funzionare |

Una risposta malformata è considerata transitoria perché i modelli sono non deterministici: riprovare spesso
produce un output valido. Il retry è un decoratore (`@retry`) che ritenta solo le eccezioni in `retry_on`.
Il backoff è una **funzione pura** (`backoff_delay`), testabile senza dormire.

### 5. Il lavoro fatto non si perde

`Handler.handle_*` **non solleva mai**: ogni eccezione diventa un `FailureRecord` (tipo, messaggio, transitorio
o no, numero di tentativi). Una richiesta rotta non può affondare il lotto. Il report separa `successes` e `failures`.
I provider sconosciuti falliscono la singola richiesta, non l'intero batch; invece id duplicati o un prompt
vuoto sono errori del chiamante e vengono respinti **prima** di partire (validazione ai confini).

### 6. Corrispondenza richieste e risultati (anche fuori ordine)

Le richieste hanno un `id` unico (verificato da un validatore del `Batch`) e le strategie restituiscono
`{id: esito}`. L'`Orchestrator` poi **ricostruisce l'ordine di input** scorrendo le richieste originali.
La corrispondenza non dipende dall'ordine di completamento: c'è un test in cui il completamento è deliberatamente
invertito rispetto all'invio e si verifica sia l'ordine del report sia che ogni risposta appartenga alla sua richiesta.

### 7. Cancellazione pulita

Con asyncio, a deadline (`batch_timeout`) o su cancellazione esterna i task non finiti vengono **cancellati e attesi**
(`gather(..., return_exceptions=True)`), quindi non resta nulla in sospeso (i test lo verificano con `asyncio.all_tasks()`).
Con la deadline si restituiscono comunque i risultati già pronti, mentre le altre richieste compaiono come
fallimenti `Cancelled`. Con i thread non si può uccidere un thread in esecuzione: si annullano solo le richieste
non ancora partite e le altre finiscono. È un limite strutturale dei thread, ed è un altro motivo per preferire asyncio.

### 8. Metaprogrammazione che serve davvero

- **Decoratori componibili** (`retry`, `timed`, `logged`): `functools.wraps` preserva nome, docstring e `__wrapped__`;
  funzionano su funzioni e coroutine; si impilano in ogni ordine. `logged` registra solo tipo e `id` degli argomenti,
  **mai il contenuto** (quindi mai un prompt). Uno stack realmente usato dal motore: `retry(logged(call))`
  con `timed` attorno alla chiamata al provider.
- **Registrazione automatica con `__init_subclass__`** (PEP 487): `class MioProvider(Provider, name="mio")` si
  iscrive da sola al catalogo, senza toccare l'orchestratore. Lo stesso meccanismo registra le strategie.
  *Scartata la metaclasse*: stesso risultato, ma `Provider` usa già `ABCMeta` (rischio di conflitti tra metaclassi) ed
  è più complessa da leggere; non porta nulla in più qui.
- `ContextVar` (`current_attempt`) per sapere a che tentativo si è senza stato condiviso: è isolato per thread e per task.

### 9. Stile funzionale dove ha senso (e dove no)

`pipeline.py` è fatto di **funzioni pure su dati immutabili** (`dataclass(frozen=True)`, tuple, `MappingProxyType`):
`normalize_text`, `truncate`, `build_prompt`, `build_requests`, `parse_reply`, `partition`, `compose` (con `functools.reduce`).
Sono banali da testare e sicure da chiamare da molti thread/task insieme.
Il **motore invece è volutamente imperativo**: gestisce semafori, tempo e I/O, cioè stato per natura.
Non ho usato librerie funzionali esterne (`toolz`, `returns`) perché `functools` e `itertools` bastano.

### 10. Pydantic ai confini

Tutto ciò che entra o esce è un modello Pydantic v2 (immutabile, `extra="forbid"`). Validatori custom non banali:

- `LLMRequest.prompt`: normalizza, rifiuta prompt vuoti, **caratteri di controllo** (con i codici trovati) e testi oltre il limite, dicendo lunghezza reale e limite;
- `LLMRequest` (cross-field): `fields` obbligatorio e in `snake_case` univoco per l'estrazione, vietato per gli altri task;
- `Batch`: id duplicati elencati, perché sono le chiavi dei risultati;
- `EngineConfig`: `max_delay >= base_delay` (altrimenti il backoff non può crescere);
- `LLMResponse`: il contenuto deve corrispondere al task (etichetta nota, campi estratti).

*Scartati*: `dataclasses` pure (nessuna validazione), `attrs`/`marshmallow` (una dipendenza in più senza vantaggi: Pydantic fornisce validazione, JSON e messaggi).

### 11. Logging

Si usa solo `logging`, niente `print` (l'output del CLI è il *prodotto* del programma e passa da `sys.stdout.write`).
Logger gerarchici (`llm_batch_orchestrator.engine`, `.providers.*`, ...); la libreria installa solo un `NullHandler`,
la configurazione è dell'applicazione (`setup_logging`). Tre handler con formatter distinti: console (breve),
file di testo dettagliato con thread (`RotatingFileHandler`) e file **JSON-lines** (`RotatingFileHandler`), per un sistema di log.
**Niente segreti né prompt integrali**: un `RedactingFilter` maschera chiavi/token e tronca i messaggi lunghi. È attaccato agli **handler** e non
ai logger, perché un filtro su un logger non vale per i record dei logger figli. In più `@logged` non stampa mai argomenti.

### 12. Test

`unittest` + `unittest.mock`. Ogni chiamata a un provider è un `Mock(spec=Provider)`; le attese reali sono mockate
(o azzerate: `base_delay=0`). Coperti: percorso felice, retry sugli errori transitori, **non** ripetizione sui permanenti, rispetto del limite
(si misura il picco di chiamate simultanee, e che il limite venga *raggiunto*), corrispondenza fuori ordine, deadline e cancellazione,
validatori, redazione dei log, rotazione, CLI. Il modulo `decorators` è sviluppato in TDD, documentato in [`docs/TDD.md`](docs/TDD.md).

```bash
python -m unittest discover -s tests -t .      # 83 test, ~3 s
```

## Benchmark

Stesso lotto per tutte le configurazioni: 40 documenti × 3 richieste = **120 richieste**, distribuite sui tre provider simulati
(`fast` 20 ms; `slow` 50-400 ms con ~12 % di timeout; `strict` 10 richieste ogni finestra, il resto riceve 429).
Tutte le durate simulate sono scalate di 0,25 per accorciare l'esecuzione mantenendo la forma. Mediana di 3 esecuzioni (il sequenziale una).
Riproducibile con `llm-batch benchmark --docs 40 --stress`; output grezzo in [`docs/benchmark_output.txt`](docs/benchmark_output.txt).

```
strategy    limit   wall s   req/s  speedup   ok  fail  retries  peak  call p95
-------------------------------------------------------------------------------
sequential      1     3.71    32.3     1.0x  120     0        7     1     0.150
asyncio         2     2.06    58.1     1.8x  120     0        7     2     0.150
asyncio         5     1.03   115.9     3.6x  120     0       43     5     0.096
asyncio        10     0.86   139.3     4.3x  120     0       61    10     0.095
asyncio        25     0.86   139.3     4.3x  120     0       69    25     0.151
asyncio        50     0.86   139.8     4.3x  120     0       68    50     0.090
threading       2     2.02    59.4     1.8x  120     0        7     2     0.150
threading       5     1.10   109.5     3.4x  120     0       22     5     0.150
threading      10     0.87   138.4     4.3x  120     0       33    10     0.097
threading      25     0.87   138.2     4.3x  120     0       57    25     0.089
threading      50     0.86   139.0     4.3x  120     0       65    46     0.090
```

### Rendimenti decrescenti: dove conviene fermarsi

- **2 → 5**: tempo quasi dimezzato (2,06 s → 1,03 s). Il guadagno è ancora quasi lineare.
- **5 → 10**: 1,03 s → 0,86 s, già un guadagno molto più piccolo.
- **10 → 25 → 50**: **nessun guadagno** (0,86 s). Alzare il limite oltre ~10 non accelera nulla e produce solo più retry (61 → 69 → 68).

Il motivo del plateau non è il Python ma il **provider `strict`**: accetta 10 richieste per finestra di 0,25 s e ne riceve
circa 40, quindi servono almeno 4 finestre ≈ **0,75 s** qualunque sia la concorrenza; 0,86 s è quel pavimento più il costo dei retry.
Lezione: **il limite di concorrenza lato client non può superare quello che il provider più lento o più stretto lascia passare**; oltre
quel punto si aggiungono solo richieste respinte e ritentate. Il limite giusto va scelto sul provider più restrittivo (nel motore reale conviene un limite per provider, vedi "Limiti").

### Asyncio contro threading: la strategia "migliore" non vince, e perché

Nel lotto misto i due coincidono (0,86 s contro 0,87 s a limite 10): **è il risultato atteso**, non un'anomalia. Il tempo è dominato dall'attesa del provider
(`sleep` simulato che rilascia il GIL), e a quel livello di concorrenza 10-50 thread costano poco. Il vantaggio teorico di asyncio
compare solo quando il *costo del meccanismo di concorrenza* diventa visibile. Per verificarlo c'è una prova di stress: 5000 richieste
sul solo provider `fast`, limite 1000, dove nessun provider fa da collo di bottiglia:

```
strategy    limit   wall s   req/s   ok  fail  retries  peak  call p95
asyncio      1000     0.29 17064.2 5000     0        0  1000     0.107
threading    1000     0.87  5774.1 5000     0        0   244     0.044
```

Qui asyncio è **da 2,5 a 4 volte più veloce** (17.000 contro 5.800 richieste/s sulla macchina di sviluppo, 4.800 contro 1.900 su Google Colab; il rapporto varia da macchina a macchina e da esecuzione a esecuzione), perché 1000 coroutine costano molto meno di
1000 thread da creare, schedulare e fermare. Dettagli da non nascondere:
con i thread il picco effettivo è 244 e non 1000: il sistema operativo e la creazione dei thread frenano prima del limite. Il p95 della singola chiamata di asyncio
è invece *più alto* (0,107 s contro 0,044 s): con 1000 coroutine su un solo thread, un task pronto deve aspettare il suo turno nel loop. Quindi asyncio
vince in **throughput**, non in latenza per singola chiamata.

### Un bug trovato dal benchmark

Nella prima esecuzione, a limite 10 e 25 comparivano 8 e 2 richieste fallite (`RateLimitError` esauriti dopo 6 tentativi). Il provider
`strict` dice a tutti i client respinti di riprovare dopo lo stesso `retry_after`: tornavano **tutti nello stesso istante** (*thundering herd*) e quasi tutti
venivano respinti di nuovo. Correzione: jitter anche sul suggerimento del server. Dopo, **0 fallimenti** in tutte le configurazioni (storia in [`docs/TDD.md`](docs/TDD.md)).

### Come leggere questi numeri (limiti onesti del benchmark)

- La latenza è **simulata** (`sleep`), quindi misura l'overhead del motore e la gestione di attese, non una vera rete: con HTTP reale ci sono anche DNS, TLS, connessioni riusate.
- Il tempo `call p95` è la durata della sola chiamata al provider (non include l'attesa di uno slot), per renderla confrontabile tra le strategie.
- Un lotto di 120 richieste con scala 0,25 dura meno di un secondo: le differenze piccole (es. 0,86 contro 0,87) sono rumore.
- Il carico è I/O-bound per costruzione: con lavoro CPU-bound la conclusione cambierebbe (e lì servirebbe il multiprocessing).

## Provider simulati

| Nome | Comportamento |
|---|---|
| `fast` | 20 ms costanti, mai in errore |
| `slow` | latenza uniforme 50-400 ms; ~12 % di timeout (transitorio) dopo 600 ms |
| `strict` | finestra scorrevole: max 10 richieste per finestra, altre → 429 con `retry_after` |

Tutti rifiutano con errore **permanente** un prompt che contiene `[[invalid]]`: un modo deterministico per provare il non-retry.
Aggiungerne uno: sottoclasse di `Provider` con `name="..."`, implementare `complete` e `acomplete`.

## Stima dei token

`parole × 1,3` (`token_coefficient` configurabile), sommando prompt e risposta di ogni richiesta riuscita. È un'approssimazione grossolana e basta,
dato che i provider sono simulati; un provider reale riporterebbe i token effettivi.

## Limiti e possibili sviluppi

- **Limite per provider** (un semaforo per provider, oltre a quello globale) e/o un **token bucket** a frequenza: il benchmark mostra che sono la mossa più utile contro i 429.
- Nessun provider HTTP reale (richiesto dalla consegna); `Provider.acomplete` accoglierebbe un client `httpx.AsyncClient`.
- Nessuna persistenza dei risultati parziali su disco: il report è in memoria. Per lotti da migliaia di documenti conviene scrivere gli esiti man mano
  (ripartenza *idempotente* dai fallimenti).
- La cancellazione dei thread è solo cooperativa (vedi sopra).

## Struttura del repository

```
src/llm_batch_orchestrator/               libreria (+ providers/)
tests/                                    suite unittest
docs/                                     TDD.md, risultati del benchmark
notebooks/llm-batch-orchestrator.ipynb    notebook di consegna per Google Colab
pyproject.toml                            pacchettizzazione Poetry, entry point `llm-batch`
```

Convenzioni: nomi in inglese e `snake_case` (CamelCase per le classi), type hint su tutte le funzioni pubbliche, docstring su funzioni e classi.
