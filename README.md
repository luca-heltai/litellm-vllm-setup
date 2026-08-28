# Opportunistic vLLM serving on Slurm

Questo repository configura un servizio opportunistico di modelli LLM locali:
i job vLLM usano la partizione Slurm `gpu_idle` e vengono eseguiti solo quando
Slurm assegna le GPU. LiteLLM gira tramite Docker Compose e riceve dinamicamente
le istanze sane tramite la sua API `/model/new`.

Il sistema è pensato per un ambiente in cui il plugin Slurm cgroup non è
disponibile o non è affidabile. Per questo non offre isolamento forte contro
utenti che usano GPU o Docker fuori da Slurm: rileva l'interferenza e fallisce
il job.

## Architettura

```text
cron
 ├─ serve_vllm_models.sh
 │   └─ Slurm sbatch -> vLLM Docker job
 └─ sync_litellm_slurm.sh
     ├─ squeue/scontrol
     ├─ health check dei server vLLM
     └─ LiteLLM /model/new e /model/delete
```

`models_to_serve.conf` è l'unica configurazione dei modelli, delle priorità e
delle porte. Non vengono usati file di registry. Lo stato live è ricavato da
Slurm e dalla verifica diretta degli endpoint vLLM.

## Struttura

- `models_to_serve.conf`: righe dei modelli da servire.
- `scripts/serve_vllm_models.sh`: controller che sottomette i job mancanti.
- `scripts/sync_litellm_slurm.sh`: sincronizza Slurm e server vivi con LiteLLM.
- `scripts/link_models.sh`: materializza modelli dalla cache Hugging Face.
- `slurm/*.sbatch`: job Slurm che avviano vLLM dentro Docker.
- `proxy/vllm_proxy.py`: proxy OpenAI opzionale con discovery diretta da Slurm.
- `litellm/`: stack LiteLLM e PostgreSQL tramite Docker Compose.
- `models/`, `hf_cache/`, `logs/`, `registry/`: directory runtime ignorate da Git.

## Prerequisiti

Sul nodo che esegue cron e LiteLLM servono:

- Bash, `flock`, `curl`, `jq`;
- comandi Slurm `sbatch`, `squeue`, `scontrol`;
- connettività verso i nodi GPU e LiteLLM;
- Docker sui nodi GPU con supporto NVIDIA;
- Docker Compose sul nodo di login.

Ogni nodo GPU deve avere accesso allo stesso checkout o a un percorso condiviso,
e deve poter usare lo storage locale configurato nello script Slurm.

## Installazione in una directory nuova

```bash
git clone <repository-url> /path/to/vllm-serving
cd /path/to/vllm-serving

cp litellm/.env.example litellm/.env
# Modificare le chiavi segrete in litellm/.env
```

Gli script calcolano automaticamente `VLLM_ROOT` dalla posizione del checkout.
È comunque possibile impostarlo esplicitamente:

```bash
export VLLM_ROOT=/path/to/vllm-serving
```

Le variabili principali sono:

```bash
VLLM_ROOT
VLLM_CONFIG
VLLM_SLURM_USER
VLLM_SLURM_PARTITION
LITELLM_URL
LITELLM_MASTER_KEY
VLLM_IMAGE
```

## Configurazione dei modelli

Il formato è:

```text
priority served_name model_dir gpus max_len kv_dtype parser port
```

Esempio:

```text
1 qwen27b Qwen3.8-27B 4 1048576 fp8 qwen3_coder 8000
2 qwen27b Qwen3.8-27B 2 1048576 fp8 qwen3_coder 8001
```

L'istanza Slurm diventa `priority-served_name`, quindi il job avrà nome
`vllm-1-qwen27b`. Le righe che iniziano con `#` sono disabilitate.

Le porte sono definite in questo file e sono considerate autorevoli. Due job
che usano la stessa porta sullo stesso nodo possono collidere; normalmente
questa configurazione va evitata.

## Modelli

La cache Hugging Face e la directory `models/` non sono incluse nel repository.
Per costruire la directory dei modelli:

```bash
source scripts/env.sh
scripts/link_models.sh                 # hardlink nella directory models/
scripts/link_models.sh /local/models   # copia reale nella destinazione
```

I job Slurm controllano la presenza di `config.json` nella directory locale del
nodo e, se necessario, invocano `link_models.sh` per materializzare i modelli.

## Avvio LiteLLM

```bash
cd litellm
docker compose up -d --build
```

LiteLLM ascolta sulla porta 4000 e usa PostgreSQL. Le credenziali devono essere
impostate in `litellm/.env`; `.env` non deve essere committato.

## Sincronizzazione Slurm -> LiteLLM

Esecuzione manuale:

```bash
export LITELLM_URL=http://localhost:4000
export LITELLM_MASTER_KEY=...
scripts/sync_litellm_slurm.sh
```

Lo script:

1. legge la configurazione dei modelli;
2. cerca con `squeue` i job `vllm-<istanza>` in stato `RUNNING`;
3. ricava il nodo con `scontrol`;
4. costruisce URL e porta dalla configurazione;
5. verifica `/health` e `/v1/models`;
6. aggiunge o aggiorna i backend sani con `/model/new`;
7. rimuove da LiteLLM le istanze configurate non più vive o sane.

Il lock `.litellm-sync.lock` impedisce sincronizzazioni concorrenti.

## Controller di serving

Esecuzione manuale:

```bash
scripts/serve_vllm_models.sh
```

Il controller usa un lock separato, `.serve.lock`, e non usa `--exclusive`.
Questo permette la coesistenza con job CPU-only e con job che usano GPU
complementari.

Il numero massimo di job è `MAX_ACTIVE=16`. Il numero di GPU viene richiesto
con `--gres=gpu:N`, ma senza cgroup Slurm non può impedire a un utente di usare
le GPU fuori dalla propria allocazione.

## Cron

Usare `scripts/cron.example` come modello e aggiungere le righe al proprio
crontab dopo aver sostituito `/path/to/vllm-serving` con il percorso reale. I tre processi
sono indipendenti: il primo mantiene i job desiderati, il secondo aggiorna
LiteLLM in base allo stato live e il terzo sincronizza gli utenti.

## Occupazione abusiva delle GPU

All'avvio, il job controlla solo le GPU assegnate da Slurm. Se sono già occupate,
il job termina con errore. Durante l'esecuzione un monitor cerca nuovi processi
sulle GPU assegnate e termina il container se trova un processo non appartenente
a vLLM.

Questo è un controllo fail-closed, non isolamento. Un processo esterno può
iniziare tra due controlli. Un errore applicativo non viene automaticamente
requeued da Slurm solo perché è presente `--requeue`; il cron riprova al ciclo
successivo.

## Test operativi

```bash
bash -n scripts/*.sh slurm/*.sbatch
python3 -m py_compile proxy/vllm_proxy.py
squeue -u "$USER"
curl -fsS http://localhost:4000/model/info \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY"
curl -fsS http://localhost:4000/v1/models \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY"
```

Per un test completo, attendere che un job sia `RUNNING`, verificare l'endpoint
sul nodo GPU, eseguire la sincronizzazione e poi inviare una richiesta OpenAI a
LiteLLM.

## Gestione utenti

Un amministratore può creare un utente LiteLLM e una chiave personale con:

```bash
export LITELLM_URL=http://localhost:4000
export LITELLM_MASTER_KEY=...
scripts/add_user.sh "Pinco Palla pinco.palla@mail.com"
```

Lo script:

1. crea un utente LiteLLM con ruolo `internal_user`;
2. crea una virtual key associata all'utente;
3. lascia omesso il filtro dei modelli, quindi la chiave può usare tutti i
   modelli registrati;
4. abilita il normale tracciamento LiteLLM per utente e chiave;
5. stampa la chiave una sola volta a schermo;
6. salva `nome email chiave` in `users.md` con permessi 600.

Lo script rifiuta una seconda esecuzione per lo stesso indirizzo, così non
crea chiavi duplicate. `users.md` e il lock degli utenti sono esclusi da Git. La chiave amministrativa
va usata solo per questa operazione, mai distribuita agli utenti.

La sincronizzazione utenti è eseguita ogni dieci minuti da
`scripts/sync_litellm_users.sh`. Lo script legge gli identificativi derivati
dalle email presenti in `users.md`, interroga `/user/list` e cancella da LiteLLM
solo gli utenti gestiti da questo sistema che non sono più presenti nel file.
Utenti LiteLLM con identificativi differenti non vengono toccati. La
sincronizzazione usa un lock separato e richiede `LITELLM_MASTER_KEY`.

Il manuale distribuibile agli utenti è:

```text
USER_GUIDE.md
```

## Sicurezza

Non committare token Hugging Face, chiavi LiteLLM o password PostgreSQL. Usare
file locali ignorati da Git o variabili d'ambiente protette. Se un token è già
stato esposto, deve essere ruotato.
