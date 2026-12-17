# Sviluppo test-first: il modulo `decorators`

Il modulo dei decoratori (`retry`, `timed`, `logged`, `backoff_delay`) è stato sviluppato in TDD.
Gli altri moduli sono stati scritti con i test a seguire: lo dichiaro esplicitamente
invece di far sembrare tutto TDD.

## Perché proprio i decoratori

Sono il punto in cui un errore è più costoso e meno visibile: un retry sbagliato non fa
crashare nulla, semplicemente ritenta gli errori sbagliati o li ritenta all'infinito.
Il comportamento atteso è inoltre facile da descrivere *prima* di scrivere il codice, che è
la condizione in cui il TDD rende di più.

## Ciclo 1: rosso

Prima di scrivere `decorators.py` ho scritto `tests/test_decorators.py` (17 test) che descrivono
il contratto:

- il ritardo di backoff cresce in modo esponenziale, ha un tetto, con jitter resta in una fascia
  nota, rispetta il suggerimento `retry_after` del server e rifiuta tentativi < 1;
- `retry` ritenta gli errori transitori, **non** quelli permanenti, si ferma dopo `max_attempts`
  e annota sull'eccezione quanti tentativi sono stati fatti;
- funziona identico su funzioni sincrone e coroutine;
- tutti i decoratori preservano i metadati (`__name__`, `__doc__`, `__wrapped__`),
  si compongono in qualunque ordine, e `logged` non scrive mai i valori degli argomenti.

Esecuzione prima dell'implementazione (output reale):

```
    )
ModuleNotFoundError: No module named 'llm_batch_orchestrator.decorators'

----------------------------------------------------------------------
Ran 1 test in 0.000s

FAILED (errors=1)
```

## Ciclo 1: verde

Ho scritto l'implementazione minima necessaria. Esecuzione dopo (output reale):

```
.................
----------------------------------------------------------------------
Ran 17 tests in 0.009s

OK
```

Sono passati al primo tentativo. Non lo racconto come merito: significa che la scrittura dei test
ha costretto a decidere prima i casi limite (cosa succede con un errore permanente al terzo
tentativo? chi riceve il numero di tentativi?), ed è in quella fase che sono nate due scelte di design:

1. l'eccezione porta con sé `attempts`, così il motore può riportarlo nel `FailureRecord`
   senza stato condiviso;
2. il numero del tentativo corrente è esposto con un `ContextVar` (`current_attempt`), isolato
   per thread e per task asyncio, così più richieste concorrenti non si pestano i piedi.

## Refactor

Con i test verdi la struttura è stata tenuta pulita: la decisione "ritento o rilancio, e dopo
quanto" è in una sola funzione interna (`decide`) condivisa dal ramo sincrono e da quello asincrono,
e `timed` e `logged` condividono un unico helper (`_around`) invece di avere ciascuno la
propria coppia di wrapper.

## Ciclo 2: un bug trovato dal benchmark, corretto *dopo* (non test-first)

Il primo benchmark ha mostrato 8 richieste fallite a concorrenza 10 e 2 a concorrenza 25,
tutte `RateLimitError` esaurite dopo 6 tentativi. Causa: il provider `strict` dice a tutti i client
respinti di riprovare dopo lo stesso `retry_after`, quindi si ripresentano nello stesso istante
(thundering herd) e la maggior parte viene respinta di nuovo.

La correzione (jitter anche sul suggerimento del server) l'ho scritta **prima** del test:
il test di regressione `test_jitter_spreads_the_retry_after_hint_to_avoid_a_thundering_herd` è
stato aggiunto subito dopo. Dopo la correzione i fallimenti nel benchmark sono scesi a zero.
Lo riporto così com'è, perché fingere un secondo ciclo rosso-verde non avrebbe senso.
