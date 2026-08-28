# Manuale utente — accesso ai modelli LLM

Questo servizio espone i modelli LLM tramite un'API compatibile con OpenAI.
L'accesso avviene tramite una chiave personale LiteLLM.

## Dati necessari

Riceverai dall'amministratore:

- l'URL del servizio, indicato qui come `https://llm.example.org`;
- una chiave personale, indicata qui come `LA_TUA_CHIAVE`;
- eventualmente il nome di uno o più modelli disponibili.

La chiave personale **non è** la chiave amministrativa. Non condividerla e non
inserirla in repository Git, script pubblici o ticket.

## Elenco dei modelli disponibili

```bash
export LLM_URL="https://llm.example.org"
export LLM_API_KEY="LA_TUA_CHIAVE"

curl -fsS "$LLM_URL/v1/models" \
  -H "Authorization: Bearer $LLM_API_KEY"
```

Il campo `id` di ogni elemento è il nome da usare nella richiesta, per esempio
`qwen27b`.

## Richiesta con curl

```bash
curl "$LLM_URL/v1/chat/completions" \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen27b",
    "messages": [
      {"role": "user", "content": "Spiega brevemente cos\u0027è Slurm."}
    ],
    "temperature": 0.2
  }'
```

La risposta è compatibile con il formato Chat Completions di OpenAI.

## Richiesta in Python

Installare il client OpenAI:

```bash
python -m pip install openai
```

Eseguire:

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=f"{os.environ['LLM_URL']}/v1",
    api_key=os.environ["LLM_API_KEY"],
)

response = client.chat.completions.create(
    model="qwen27b",
    messages=[
        {"role": "user", "content": "Rispondi con una sola parola: OK."}
    ],
)

print(response.choices[0].message.content)
```

## Streaming

Per ricevere la risposta progressivamente:

```bash
curl "$LLM_URL/v1/chat/completions" \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen27b",
    "stream": true,
    "messages": [{"role": "user", "content": "Scrivi una breve storia."}]
  }'
```

## Compatibilità

Sono disponibili, quando supportati dal modello e dal server:

- `POST /v1/chat/completions`;
- `POST /v1/completions`;
- `POST /v1/responses`;
- `GET /v1/models`.

Il nome del modello deve essere esattamente quello restituito da `/v1/models`.

## Limiti e comportamento del servizio

I modelli girano su GPU condivise e opportunistiche. Un job Slurm normale può
prelazionare un server LLM oppure un server può essere temporaneamente
indisponibile se le GPU sono occupate.

In questi casi:

- una richiesta può ricevere un errore temporaneo `503` o `5xx`;
- il client dovrebbe ritentare con backoff;
- il modello può ricomparire dopo alcuni minuti;
- non è garantita la persistenza dello stato della conversazione lato server.

Il servizio può distribuire richieste tra più istanze sane dello stesso modello.
Le richieste lunghe possono richiedere diversi minuti prima di completare.

## Buone pratiche

- Conservare la chiave in una variabile d'ambiente o in un secret manager.
- Non committare la chiave in Git.
- Non usare la chiave amministrativa per le richieste normali.
- Specificare sempre `model` e `messages`.
- Usare timeout sufficientemente lunghi per richieste LLM.
- Implementare retry solo per errori transitori, con backoff esponenziale.
- Ridurre `max_tokens` e la lunghezza del contesto quando possibile.

## Problemi comuni

### `401 Unauthorized`

La chiave è errata, scaduta o non è stata inviata correttamente:

```bash
-H "Authorization: Bearer $LLM_API_KEY"
```

### `404` per il modello

Il nome non è disponibile oppure è scritto diversamente. Controllare `/v1/models`.

### `503 Model has no healthy backend`

Il modello è configurato ma nessuna istanza è attualmente pronta. Attendere e
riprovare più tardi.

### Timeout

La generazione può essere lunga, specialmente con contesti grandi. Aumentare il
timeout del client e non inviare richieste duplicate mentre la prima è ancora
in esecuzione.

## Contatto

Per problemi di accesso fornire all'amministratore:

- l'orario della richiesta;
- il modello usato;
- il codice HTTP ricevuto;
- il request ID, se presente.

Non inviare mai la chiave completa nei log o nelle segnalazioni.
