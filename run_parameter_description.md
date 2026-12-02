# FlowyForge — Run parameter description

**Versione della guida:** 2 dicembre 2026  
**Codice verificato:** [MatteFrank/FlowyForge](https://github.com/MatteFrank/FlowyForge), `main` a commit `4dfc674dc7ff59fe05f44543293a766e5fe71b95` (30 novembre 2026).  
**Ambito:** preparazione COLLIDE, masked pretraining, classificazione/downstream, diagnostica, SLURM su TERABIT CNAF.

> **Regola prioritaria:** per stabilire come e' stato realmente eseguito un esperimento usare **`RUN_DIR/resolved_config.yaml`**, `preflight.json`, `history.json` e `metrics.json`, non il file YAML attualmente presente nella repository (che potrebbe essere cambiato).
>
> Il software conserva i **conteggi train/validation/test** negli artefatti. La sezione `reporting` determina solo la diagnostica successiva: non riduce gli eventi del training.

## 1. Le tre configurazioni principali

| Livello | File/esempio | Responsabilita' |
|---|---|---|
| Preparazione dati | `configs/data/collide_terabit.yaml` | Quali Parquet sorgenti, numero di eventi esportati, partizioni e politica di verifica |
| Run | `configs/runs/collide_pretraining.yaml` o `collide_downstream.yaml` | Dataset effettivo, modello, ottimizzazione, task, output e report |
| Architettura | `configs/models/foundation_tiny.yaml` oppure `foundation_1m.yaml` | Dimensioni Perceiver, latenti, attenzione, collection, trasformazioni |

Il **run YAML** si collega al modello tramite `model_config: ../models/...`, risolto relativamente alla posizione del file run. Il flag CLI `--model-config PATH` lo sovrascrive con un percorso relativo alla working directory.

### 1.1 Esempio: campione da 50.000 eventi per processo

```yaml
# configs/data/collide_terabit.yaml
source:
  kind: local
  processes:
    tt0123j_5f_ckm_LO_MLM_semiLeptonic:
      - /storage-hpc/kamiknows/flowyforge_data/subsetCollide/tt0123j_5f_ckm_LO_MLM_semiLeptonic/
    WJetsToLNu_13TeV-madgraphMLM-pythia8:
      - /storage-hpc/kamiknows/flowyforge_data/subsetCollide/WJetsToLNu_13TeV-madgraphMLM-pythia8/
output_dir: data/processed/collide_terabit
selection:
  events_per_process: 50000
  seed: 42
  read_batch_size: 64
model_config: ../models/foundation_tiny.yaml
reader:
  units: {momentum: GeV, angle: rad}
partitions:
  enabled: true
  check_integrity_SHA256: fast
  validation_fraction: 0.2
  test_fraction: 0.2
  read_batch_size: 2048
  num_workers: 4
```

La selezione da 50.000 eventi **per processo** produce 100.000 eventi totali in un problema con due classi. Con split 60/20/20: **60.000 train, 20.000 validation, 20.000 test**. `partitions.enabled: true` fa generare il manifest delle partizioni durante `--stage prepare`: non occorre ricrearlo se gia' presente e valido.

| Chiave | Significato | Note operative |
|---|---|---|
| `source.kind` | Origine dei dati (`local` o `hf_files`) | `local` comprende filesystem accessibile/montato |
| `source.processes` | Nomi delle classi e percorsi file/directory/glob | L'inventario cerca i Parquet ricorsivamente per directory |
| `output_dir` | Destinazione campione preparato | Non riutilizzare directory non vuote |
| `selection.events_per_process` | Eventi selezionati per **classe** prima del training | Non confondere con batch size |
| `selection.seed` | Estrazione riproducibile | Cambiarlo cambia il campione |
| `selection.read_batch_size` | Dimensione di lettura Arrow durante export | Non e' un batch GPU |
| `partitions.enabled` | Genera `partitions.json` durante la preparazione | Consigliato `true` |
| `partitions.validation_fraction` | Quota di validation | `0.2` |
| `partitions.test_fraction` | Quota di test | `0.2`; train e' la quota residua |
| `partitions.check_integrity_SHA256` | Politica `fast` o `strict` | `fast` fa verifiche piu' leggere; `strict` verifica gli hash dei contenuti, con maggiore costo I/O |
| `partitions.read_batch_size` | Lettura per creare/controllare le partizioni | Separata da `selection.read_batch_size` |
| `partitions.num_workers` | Processi paralleli di preparazione/partizionamento | Non ha relazione con `training.num_workers` |
| `reader.units` | Unita' dei dati sorgente | Devono corrispondere ai Parquet originali |

**Comandi:**

```bash
python scripts/prepare_collide_source.py --config configs/data/collide_terabit.yaml --stage plan
python scripts/prepare_collide_source.py --config configs/data/collide_terabit.yaml --stage prepare
python scripts/prepare_collide_source.py --config configs/data/collide_terabit.yaml --stage inspect
```

`--stage partitions` e' disponibile per generare il manifest su un campione gia' preparato in situazioni che lo richiedano; non va usato automaticamente per rigenerare split di esperimenti gia' avviati.

## 2. Dataset e input del run

Esempio dei campi decisivi in `configs/runs/collide_pretraining.yaml`:

```yaml
mode: small
model_config: ../models/foundation_1m.yaml
partition_manifest: data/processed/collide_terabit/partitions.json
output_dir: outputs/terabit/pretrain_1m/fullreco
seed: 42
sources:
  small:
    processes:
      tt0123j_5f_ckm_LO_MLM_semiLeptonic: data/processed/collide_terabit/tt0123j_5f_ckm_LO_MLM_semiLeptonic
      WJetsToLNu_13TeV-madgraphMLM-pythia8: data/processed/collide_terabit/WJetsToLNu_13TeV-madgraphMLM-pythia8
    max_events_per_class: null
data:
  view: FullReco
  validation_fraction: 0.2
  test_fraction: 0.2
  units: {momentum: GeV, angle: rad}
  read_batch_size: 128
  shuffle_buffer: 512
  audit_events_per_class: 32
```

| Chiave | Ruolo | Impatto importante |
|---|---|---|
| `mode: small` | Seleziona `sources.small` | **Non** significa usare un campione piccolo se i percorsi puntano a 100k eventi e il cap e' nullo |
| `sources.small.processes` | Percorsi dei Parquet preparati | Verificare che non puntino per errore a `collide_pilot` |
| `sources.small.max_events_per_class: null` | Nessun ulteriore cap alla sorgente | Impostare `null` nel run con partizioni gia' fissate |
| `partition_manifest` | Identita' e appartenenza degli eventi ai tre split | Tutti i run comparati devono riutilizzarlo |
| `data.view` | `FullReco` oppure `L1T` | La vista modifica le feature/il contratto dell'encoder; output separati |
| `data.validation_fraction`, `data.test_fraction` | Frazioni del protocollo | Devono essere coerenti con il manifest esistente |
| `data.units` | Unita' fisiche di input | Impostazione sbagliata altera le feature |
| `data.read_batch_size` | Blocchi Arrow letti dal data loader | Non e' il batch usato dall'optimizer |
| `data.shuffle_buffer` | Finestra di mescolamento degli eventi train | Piu' grande: mixing potenzialmente migliore, maggiore memoria |
| `data.audit_events_per_class` | Eventi controllati dal preflight per processo | Non limita la training set size |
| `seed` | Seed generale del run (inizializzazione, ordine ecc.) | Tenere fisso per confronti controllati |
| `output_dir` | Artefatti e checkpoint del singolo run | Usare una directory nuova per ogni esperimento |

**Attenzione:** il downstream YAML distribuito su GitHub punta ancora al vecchio `collide_pilot`, mentre il pretraining YAML punta a `collide_terabit` nella revisione esaminata. Occorre riallineare il downstream YAML o passare override coerenti prima di confrontare le prestazioni.

## 3. Parametri `training:` spiegati

```yaml
training:
  epochs: 24
  batch_size: 16
  learning_rate: 0.0003
  weight_decay: 0.0001
  gradient_clip_norm: 1.0
  device: cuda
  num_workers: 2
  cpu_threads: 4
  log_every_batches: 100
```

| Parametro | Cosa fa | Valore iniziale consigliato | Rischi/trade-off |
|---|---|---|---|
| `epochs` | Numero di passaggi completi sullo split train; selezione del migliore tramite validation | `24` per uno studio iniziale | Poche epoche: underfitting; troppe: tempo e overfitting. Nel resume indica il **totale**, non epoche aggiuntive |
| `batch_size` | Eventi elaborati insieme per ogni aggiornamento dei gradienti | `16`, poi confrontare `32` | Aumenta la memoria GPU e diminuisce il numero di passi di optimizer per epoca |
| `learning_rate` | Ampiezza degli aggiornamenti AdamW | `3e-4` come punto iniziale per ~1M; `1e-3` nel Tiny distribuito | Troppo alto: training instabile; troppo basso: convergenza lenta. Va validato, non scalato automaticamente |
| `weight_decay` | Regolarizzazione AdamW dei pesi | `1e-4` | Se eccessivo puo' limitare l'apprendimento; non sostituisce la validazione |
| `gradient_clip_norm` | Limita la norma globale dei gradienti prima dell'update | `1.0` | Stabilizza picchi; soglia troppo bassa limita ogni aggiornamento |
| `device` | Seleziona `cpu`, `cuda[:index]`, `mps`, `auto` | `cuda` su GPU assegnata da SLURM | `auto` puo' usare CPU se CUDA non e' visibile; per HPC meglio `cuda` esplicito |
| `num_workers` | Processi del DataLoader per leggere/preparare batch | `2` se la macchina ha CPU adeguate | Piu' worker non significano piu' GPU; overhead e contesa I/O possono peggiorare le prestazioni |
| `cpu_threads` | Thread CPU intra-op usati da PyTorch | `4` | Concorrono con gli altri worker sulle CPU assegnate |
| `log_every_batches` | Frequenza dei messaggi di progresso | `100` | Troppi log introducono overhead, pochi rendono difficile monitorare |

### 3.1 `batch_size=16` oppure 32/64: pro e contro

**Definizione:** il batch e' il numero di eventi per update *per processo di training/GPU* nel trainer a singola GPU. La loss viene aggregata sul batch, quindi i gradienti cambiano con la sua composizione.

Con **60.000 eventi train**:

| Batch size | Update per epoca | Update in 24 epoche | Vantaggi | Svantaggi |
|---:|---:|---:|---|---|
| **16** | 3.750 | 90.000 | Molti update, memoria GPU contenuta, esplorazione rumorosa utile in alcuni casi | Gradienti piu' variabili, overhead e maggior numero di update |
| **32** | 1.875 | 45.000 | Spesso migliore occupazione GPU e gradienti piu' stabili | Circa doppia memoria per attivazioni, meta' update a parita' di epoche |
| **64** | 938 | 22.512 | Potenzialmente throughput migliore se GPU e input lo consentono | Memoria maggiore, pochi update, possibili peggioramenti della generalizzazione |

Il valore 938 include l'ultimo batch da 32 eventi. I conteggi assumono che l'implementazione elabori anche l'ultimo batch non pieno, come nel DataLoader attuale.

**Benefici dell'aumento del batch:**

- Stime dei gradienti in genere meno rumorose, soprattutto quando il masking produce un numero variabile di target validi per evento.
- Minore overhead di Python e del data loader per evento; migliore utilizzo di GPU grandi *se* il job non e' limitato dall'I/O.
- Meno `optimizer.step()` per epoca, che puo' ridurre parte dell'overhead computazionale.

**Svantaggi e cautele:**

- Memoria GPU delle attivazioni cresce tipicamente con il batch size; la VRAM degli optimizer state non diminuisce.
- A **parita' di epoche** un batch doppio implica **circa meta' update**. Se la loss migliora meno, non significa necessariamente che il batch grande sia peggiore: il protocollo di ottimizzazione e' diverso.
- Possibile minore generalizzazione a parita' di budget; richiede una misura su validation e ripetizioni con seed diversi.
- Non c'e' una regola sicura che imponga di raddoppiare `learning_rate` quando raddoppia il batch: per FlowyForge serve un piccolo sweep.
- Nel pretraining Huber bilanciato per collection/feature, cambiare batch cambia anche la composizione dei target visibili/mascherati a ogni update: **non** e' identico a cambiare solo un parametro prestazionale.
- Il resume esatto non supporta il cambio di batch size nello stesso run: avviare un nuovo output per il confronto.

**Protocollo suggerito per il modello ~1M:** confrontare `batch_size` 16 e 32 a `learning_rate=3e-4`, stesso dataset/seed/epoche, registrando **validation loss, throughput, VRAM e numero di optimizer step**. Se 32 migliora il throughput senza degradare la validazione, provarlo come default. Avere gli stessi passi di optimizer richiederebbe piu' epoche per il batch piu' grande; dichiarare esplicitamente quale budget si sta confrontando.

### 3.2 Da non confondere: quattro parametri con la parola "batch"

- `selection.read_batch_size`: batch Arrow usato per esportare il campione.
- `partitions.read_batch_size`: batch Arrow usato per generare il manifest.
- `data.read_batch_size`: batch Arrow del reader streaming durante l'addestramento.
- **`training.batch_size`: numero di eventi per update dell'optimizer.**
- `reporting.batch_size`: batch di sola inferenza CPU per i plot diagnostici; non aggiorna i pesi.

## 4. Architettura Perceiver: parametri di `model_config`

Esempio proposto **Perceiver 1M**:

```yaml
# configs/models/foundation_1m.yaml
model:
  name: foundation_tiny  # nome di plugin obbligatorio per il runner attuale
  embedding_dim: 128
  num_latents: 32
  num_heads: 4
  num_layers: 4
  ff_multiplier: 4
  dropout: 0.1
  output_dim: 128

data:
  collection_limits:
    PUPPIPart: 128
    JetPuppiAK4: 16
    Electron: 8
    MuonTight: 8
    PhotonTight: 8
    PUPPIMET: 1
  eta_clip: 5.0
  value_clip: 1000000.0
```

| Parametro | Significato | Effetto |
|---|---|---|
| `model.name` | Nome del plugin riconosciuto | Deve restare `foundation_tiny` anche per la configurazione da 1M, secondo il runner verificato |
| `embedding_dim` | Dimensione di ogni token e ogni latente | Aumenta soprattutto i parametri delle proiezioni/FFN (circa quadraticamente) |
| `num_latents` | Numero di vettori latenti apprendibili | Aumenta costo della self-attention e capacita' del bottleneck |
| `num_heads` | Attenzioni parallele in ogni modulo | Deve dividere `embedding_dim`; a dimensione totale fissa non moltiplica automaticamente i parametri |
| `num_layers` | **Numero di blocchi self-attention** | La cross-attention iniziale e' separata: qui totale **5** moduli di attenzione (1 cross + 4 self) |
| `ff_multiplier` | Espansione interna delle FFN | A 4: `128 -> 512 -> 128` |
| `dropout` | Dropout durante il training | Regolarizzazione; valori elevati possono frenare la convergenza |
| `output_dim` | Dimensione dell'event embedding finale | Determina input delle head downstream |
| `collection_limits` | Massimi oggetti/token per evento | Controlla memoria, troncamento e costo d'attenzione; modifica il contratto di input |
| `eta_clip`, `value_clip` | Trasformazioni e limiti delle feature | Devono restare coerenti tra pretraining e downstream |

**Conteggio di riferimento:** encoder con tokenizer e indicatori di masking = **1.021.184 parametri**, assumendo le sei collection e feature del codice verificato. Il modello pretraining con cinque decoder di ricostruzione e `decoder_hidden_dim=64` contiene circa **1.103.814 parametri**. La classification head lineare 128→2 aggiunge **258 parametri**.

## 5. Parametri `pretraining:`

```yaml
pretraining:
  probability: 0.15
  seed: 12345
  huber_delta: 1.0
  decoder_hidden_dim: 64
  targets:
    PUPPIPart: [log1p_PT]
    JetPuppiAK4: [log1p_PT, log1p_Mass]
    Electron: [log1p_PT]
    MuonTight: [log1p_PT]
    PhotonTight: [log1p_PT]
  collection_weights: {}
  feature_weights: {}
```

| Parametro | Significato | Nota |
|---|---|---|
| `probability` | Probabilita' che ogni feature-target idonea venga mascherata | Default `0.15` |
| `seed` | Seed delle maschere, distinto da quello generale | Maschere validation deterministiche rispetto all'ID evento |
| `huber_delta` | Transizione tra loss quadratica e lineare | Default `1.0` nelle unita' delle feature trasformate |
| `decoder_hidden_dim` | Larghezza FFN dei decoder per collection | Di default `64`; influenza parametri di pretraining ma non quelli dell'encoder esportato |
| `targets` | Feature che la rete deve ricostruire | Nella versione attuale supporta `log1p_PT` e jet `log1p_Mass`, non ogni feature arbitraria |
| `collection_weights` | Pesi relativi delle collection nella loss | `{}` = uguale peso per collection |
| `feature_weights` | Pesi relativi dei target nella collection | `{}` = pesi unitari |

Il pretraining **non usa le etichette di processo per la loss**, seleziona il best checkpoint sulla validation e non usa test. Il file `encoder.pt` contiene l'encoder trasferibile; `checkpoint.pt` contiene anche stato optimizer per resume e il modello di ricostruzione.

## 6. Parametri `reporting:`: non riducono gli eventi di training

```yaml
reporting:
  inference: true
  max_events: 5000
  batch_size: 32
  seed: 2718
  bins: 30
  min_bin_count: 30
```

| Parametro | Cosa controlla |
|---|---|
| `inference` | Se `true`, carica il checkpoint per ricostruzioni e embedding della validation, senza aggiornare i pesi |
| **`max_events`** | Numero massimo di **eventi validation nella diagnostica dettagliata**, non nel training |
| `batch_size` | Dimensione batch di questa inferenza CPU |
| `seed` | Seleziona in modo deterministico gli eventi di validation da analizzare |
| `bins` | Numero di bin per istogrammi e grafici diagnostici |
| `min_bin_count` | Conteggio minimo per stimare statistiche nei bin |

**Quali plot dipendono da `max_events`?** Ricostruzioni predicted-vs-true, distribuzioni, bias/risoluzione e statistiche degli embedding. **Quali no?** Loss vs epoca e heatmap per-feature basate sulle metriche full train/validation gia' registrate per epoca.

Il `reporting.max_events: 512` distribuito nel YAML controlla solo 512 eventi di inferenza diagnostica. Per creare nuovi plot su 5000 eventi **senza ripetere il training**:

```bash
python scripts/report_pretraining.py \
  --run-dir outputs/perceiver/pretraining_up_fullreco \
  --max-events 5000 --batch-size 32 --bins 30 --min-bin-count 30 \
  --output-dir outputs/perceiver/diagnostics_fullreco_5000
```

Altri flag dello script di report: `--history-only` (solo loss/history, niente inferenza), `--seed`, `--overwrite` (rigenera solo la directory report proprietaria, non i pesi). `reporting` non puo' essere sovrascritto direttamente da `run_pretraining.py` CLI; per cambiare il report post-hoc usare `scripts/report_pretraining.py`.

## 7. Parametri downstream/classificazione

```yaml
evaluation:
  signal_process: tt0123j_5f_ckm_LO_MLM_semiLeptonic
  background_acceptance: 0.01
  min_background_events: 10
  score_shard_rows: 10000

downstream:
  mode: scratch
  max_train_events: null
  encoder_checkpoint: null
```

| Parametro | Significato |
|---|---|
| `downstream.mode: scratch` | Encoder e head lineare casuali, entrambi allenati |
| `downstream.mode: linear_probe` | Encoder da `encoder.pt` congelato; solo head lineare allenata |
| `downstream.mode: finetune` | Encoder da `encoder.pt` + head nuova; entrambi allenati |
| `downstream.max_train_events` | **Cap opzionale per classe, solo nello split train**; rende possibile studiare label efficiency senza cambiare validation/test. `null` = tutto il train |
| `downstream.encoder_checkpoint` | Percorso all'`encoder.pt` del pretraining; obbligatorio per `linear_probe` e `finetune` |
| `evaluation.signal_process` | Classe definita come segnale per ROC/AUC |
| `evaluation.background_acceptance` | Accettanza background target per alcuni indicatori |
| `evaluation.min_background_events` | Minimo numero di eventi background per reportare certe metriche |
| `evaluation.score_shard_rows` | Massimo numero di righe per shard dei punteggi salvati |

**Legacy supervised**: nessuna sezione `downstream`, usa una head MLP, non la head lineare del benchmark.

**Nota scientifica:** se `max_train_events` e' impostato, il numero di eventi train **effettivamente letti** e' inferiore a `preflight.split_counts.train`; validation/test rimangono completi. La scelta stratificata e' riproducibile. Il programma `check_the_runs.py` distingue i due conteggi.

## 8. Flag CLI supportati dai runner

### `scripts/run_pretraining.py`

| Flag | Funzione |
|---|---|
| `--config PATH` | Run YAML |
| `--stage inspect\|train` | Preflight senza training o addestramento |
| `--view FullReco\|L1T` | Override della vista |
| `--model-config PATH` | Override architettura |
| `--partition-manifest PATH` | Override delle partizioni |
| `--mode small\|eos` | Override modalita' sorgente |
| `--data-root PATH`, `--process NAME=PATH`, `--process-name NAME` | Override input sorgenti/processi |
| `--epochs N` | Numero **totale** epoche |
| `--batch-size N` | Batch degli update del training |
| `--device cuda\|cuda:0\|cpu\|mps\|auto` | Device |
| `--num-workers N` | Numero di processi loader |
| `--seed N` | Seed globale |
| `--output-dir PATH` | Output distinto per run/vista |
| `--resume RUN_DIR/checkpoint.pt` | Resume pretraining allo stesso output/protocollo |

**Non esistono flag `--learning-rate`, `--weight-decay`, `--gradient-clip-norm`, `--cpu-threads`, `--reporting-max-events`: si modificano nel run YAML** (oppure si richiama il report dedicato, nel caso della diagnostica).

### `scripts/run_classification.py`

Sono disponibili gli override di dati/modello/training comuni sopra, oltre a:

| Flag | Funzione |
|---|---|
| `--stage partitions\|inspect\|train\|evaluate\|report\|compare\|compare-transfer` | Seleziona l'operazione |
| `--downstream-mode scratch\|linear_probe\|finetune` | Seleziona la modalita' downstream |
| `--encoder-checkpoint PATH` | Encoder pretrained per probe/finetune |
| `--max-train-events-downstream N` | Limite train **per classe**, `0` = nessun limite |
| `--resume RUN_DIR/last_checkpoint.pt` | Resume downstream/classificazione |
| `--checkpoint PATH` | Checkpoint per `evaluate` |
| `--run-dir PATH` ripetuto | Run da confrontare in `compare`/`compare-transfer` |

**Importante:** il file `configs/runs/collide_downstream.yaml` nella revisione verificata punta a `collide_pilot`; aggiornarlo per il campione da 100k oppure fornire sorgenti e partizioni coerenti in CLI. `linear_probe` e `finetune` devono partire dall'encoder con lo stesso input contract e partizioni del pretraining.

## 9. Comandi diretti: pretraining e controllo run

**Pretraining 1M, FullReco:**

```bash
python scripts/run_pretraining.py \
  --config configs/runs/collide_pretraining.yaml \
  --stage train --view FullReco \
  --model-config configs/models/foundation_1m.yaml \
  --partition-manifest data/processed/collide_terabit/partitions.json \
  --device cuda:0 --epochs 24 --batch-size 16 --num-workers 2 \
  --output-dir outputs/terabit/pretrain_1m/fullreco
```

In questa invocazione `learning_rate`, `weight_decay`, `cpu_threads`, `reporting` e `pretraining` provengono dal run YAML. Non avviare sulla login node HPC: usare una GPU assegnata oppure SLURM.

**Controllo dei conteggi del run salvato:**

```bash
python check_the_runs.py outputs/terabit/pretrain_1m/fullreco \
  --expect-total-events 100000 --expect-train-events 60000 --show-classes

python check_the_runs.py outputs/terabit/scratch/fullreco --show-classes
python check_the_runs.py outputs/terabit/finetune/l1t --json-out run_check.json
```

Lo script legge **soltanto metadati salvati**, in modo read-only. Non verifica i contenuti dei `.pt` o dei Parquet; con `--verify-partitions` carica anche `partitions.json` e confronta i conteggi/fingerprint registrati, senza ricomputare checksum di contenuto. `--expect-*` fallisce con exit code 1 se i conteggi non sono quelli attesi. Funziona anche con `downstream.max_train_events`.

## 10. SLURM TERABIT/CNAF: parametri essenziali

Il wrapper corrente `scripts/slurm/run.sbatch` esegue **un trainer su una GPU**, mentre i job array possono allenare FullReco e L1T indipendentemente. Non e' DDP: piu' elementi di array non sincronizzano gradienti.

```bash
mkdir -p outputs/slurm_logs

sbatch \
  --account=kamiknows \
  --qos=kamiknows \
  --partition=bare-metal-GPU \
  --gres=gpu:1 \
  --nodes=1 --ntasks=1 --cpus-per-task=6 \
  --mem=32G --time=24:00:00 \
  --array=0-1%2 --job-name=ff-pretrain-1m \
  scripts/slurm/run.sbatch \
  pretraining configs/runs/collide_pretraining.yaml \
  outputs/terabit/pretrain_1m cuda \
  --model-config configs/models/foundation_1m.yaml \
  --partition-manifest data/processed/collide_terabit/partitions.json \
  --epochs 24 --batch-size 16 --num-workers 2
```

**Positional args del wrapper:** `pretraining|classification CONFIG OUTPUT_ROOT cpu|cuda`. Con `--array=0-1%2`:

- array index 0: `FullReco` in `OUTPUT_ROOT/fullreco`;
- array index 1: `L1T` in `OUTPUT_ROOT/l1t`.

| Parametro | Cosa fa | Indicazione |
|---|---|---|
| `--account`, `--qos` | Progetto/qualita' del servizio | Valori da confermare nel proprio account CNAF |
| `--partition` | Coda | `bare-metal-GPU` se disponibile |
| `--gres=gpu:1` | Richiede una GPU | Obbligatorio per `cuda` nel wrapper |
| `--nodes=1`, `--ntasks=1` | Un solo trainer per job | Necessario nel wrapper attuale |
| `--cpus-per-task=6` | CPU totali | Il wrapper richiede almeno `training.cpu_threads + num_workers` |
| `--mem=32G` | RAM di sistema (non VRAM) | Verificare consumo reale; piu' worker possono richiedere piu' RAM |
| `--time=24:00:00` | Wall time massimo | Include training, valutazione finale e report CPU |
| `--array=0-1%2` | Una run per vista, max 2 concorrenti | Non implementa data parallelism nello stesso modello |
| `--model-config`, `--partition-manifest`, `--epochs`, `--batch-size`, `--num-workers` | Override inoltrati al trainer | Posizionare come coppie `--opzione valore` |
| `--python PATH` | Interprete specifico in un venv | Alternativa: `FLOWYFORGE_PYTHON` |
| `FLOWYFORGE_RESUME=1` | Riavvio esplicito allo stesso OUTPUT_ROOT | Usa `checkpoint.pt` per pretrain, `last_checkpoint.pt` per classificazione |

Il wrapper gestisce direttamente `--device`, `--view`, `--output-dir` e `--resume`: non passarli dopo i quattro positional args. La scelta del device va effettuata con il quarto argomento `cuda|cpu`, e la vista con `--array`. **Non** inoltra flag di reporting; usare i YAML o lo script diagnostico separato. Gli script SLURM in questa revisione accettano `--max-train-events-downstream` per la sola classificazione.

**Esempio resume di un pretraining SLURM:** usare lo stesso comando, stessi input e output, con `FLOWYFORGE_RESUME=1` nell'ambiente del job e, se necessario, `--epochs` impostato a un **nuovo numero totale**. Non modificare batch size, learning rate, architettura, dataset o seed per un resume coerente.

## 11. Controlli di qualita' dopo ogni run

1. Controllare `preflight.json -> split_counts`, confrontandolo con i dati preparati.
2. Controllare `history.json`: **train/validation num_events** per epoca nel pretraining, `train_num_events` nel downstream.
3. Controllare `resolved_config.yaml`: sorgenti, manifest, modello, seed, batch size, learning rate, reporting.
4. Controllare `metrics.json`: `best_epoch`, loss, selezione sulla validation, downstream mode e selezione subset delle etichette.
5. Nel pretraining, distinguere `pretraining_report/report.json -> options.max_events` dal numero di esempi realmente allenati.
6. Verificare che `encoder.pt` e `checkpoint.pt` esistano (pretraining) o `checkpoint.pt` e `last_checkpoint.pt` (downstream).
7. Confrontare modelli/strategie sullo **stesso manifest** e, quando appropriato, con seed multipli.

### 11.1 Perche' plot molto simili con 5k e 50k eventi?

Se il report usa `max_events: 512`, **solo i plot di inferenza diagnostica** esaminano al massimo 512 eventi di validation. Possono percio' apparire visivamente simili tra run con dataset molto diversi. Le curve storiche e le heatmap per epoca, invece, derivano dalle valutazioni full validation e non dal cap del report. Se sono identiche, verificare prima la provenienza del run, i conteggi e gli artefatti effettivi. La somiglianza visiva non e' da sola un errore.

---

## 12. Riferimenti nel codice

- [`configs/runs/collide_pretraining.yaml`](https://github.com/MatteFrank/FlowyForge/blob/4dfc674dc7ff59fe05f44543293a766e5fe71b95/configs/runs/collide_pretraining.yaml)
- [`configs/runs/collide_downstream.yaml`](https://github.com/MatteFrank/FlowyForge/blob/4dfc674dc7ff59fe05f44543293a766e5fe71b95/configs/runs/collide_downstream.yaml)
- [`src/flowyforge/training/pretraining_run.py`](https://github.com/MatteFrank/FlowyForge/blob/4dfc674dc7ff59fe05f44543293a766e5fe71b95/src/flowyforge/training/pretraining_run.py)
- [`src/flowyforge/training/classification_run.py`](https://github.com/MatteFrank/FlowyForge/blob/4dfc674dc7ff59fe05f44543293a766e5fe71b95/src/flowyforge/training/classification_run.py)
- [`src/flowyforge/analysis/pretraining_report.py`](https://github.com/MatteFrank/FlowyForge/blob/4dfc674dc7ff59fe05f44543293a766e5fe71b95/src/flowyforge/analysis/pretraining_report.py)
- [`scripts/slurm/run.sbatch`](https://github.com/MatteFrank/FlowyForge/blob/4dfc674dc7ff59fe05f44543293a766e5fe71b95/scripts/slurm/run.sbatch)

