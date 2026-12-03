# FlowyForge / M-Fond

FlowyForge mantiene una sola pipeline di classificazione: **oggetti COLLIDE →
ObjectTokenizer → Perceiver → embedding dell'evento → classification head**.
Lo stesso runner legge piccoli campioni e dataset completi in streaming, allena
su CPU/CUDA/MPS e produce valutazione e report. Il riferimento supervisionato usa
etichette di processo. Un secondo entrypoint esegue il pretraining con masking
dello stesso encoder ed esporta i pesi trasferibili. Il runner di classificazione
supporta anche scratch, linear probe e fine-tuning con un comparatore dedicato;
le prestazioni scientifiche del pretraining e del transfer su dati reali non
sono ancora validate.

La baseline B1/MLP, la vettorizzazione scalare, il preprocessing `.npy`, il vecchio
runner HF B1 e il trainer foundation smoke duplicato sono stati rimossi. I dati e
risultati già presenti sotto `data/` e `outputs/` non vengono migrati o cancellati.

## Installazione su macOS, Linux, Windows e HPC

Serve Python >= 3.10. Eseguire dalla radice del repository. Creare la venv sul
sistema di destinazione: una venv non è trasferibile tra sistemi operativi.

macOS/Linux, incluso un nodo LXPLUS/HPC con Python disponibile:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Dopo l'attivazione, gli stessi comandi su ogni sistema:

```text
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pytest -q tests/
```

Se non si usa l'attivazione, sostituire `python` con `.venv/bin/python` su
macOS/Linux o `.venv\Scripts\python.exe` su Windows. I comandi di run qui sotto
sono su una sola riga, senza continuazioni specifiche della shell. Racchiudere
percorsi con spazi e glob tra doppi apici; su Windows si possono usare percorsi
come `C:/data/processo/*.parquet`.

Su HPC caricare prima l'ambiente Python previsto dal sito e riusarlo nel job.
Per GPU installare la build PyTorch indicata dal cluster prima dei requirements;
il file non impone una versione CUDA. Non vengono installati driver o mount EOS.
Le dipendenze HF sono necessarie solo per il download; per dati locali già pronti
è sufficiente `python -m pip install -e .`. In assenza di rete utilizzare il mirror
o le wheel approvate dal sito. Nessun comando invia automaticamente job al batch
system del cluster.

## Una pipeline, con partizioni riutilizzabili opzionali

Punto d'ingresso: **`scripts/run_classification.py`**.

```text
Parquet nested → manifest/schema/unità → stream di EventBatch con masks
              → ObjectTokenizer → Perceiver → classificazione
              → validation/test → metriche, checkpoint, report
```

| Stadio | Cosa esegue |
| --- | --- |
| `--stage partitions` | Crea una volta le appartenenze degli eventi a train/validation/test, indipendenti dal reader e dalla vista |
| `--stage inspect` | Controlla gli schemi di tutti i file e campiona i valori; scrive manifest e preflight |
| `--stage train` | Ripete il preflight, riusa `--partition-manifest` oppure costruisce gli split del run; allena, seleziona la minima validation loss, valuta il test e produce il report |
| `--stage evaluate` | Ricarica il checkpoint e rivaluta validation/test sugli stessi split del manifest |
| `--stage report` | Rigenera CSV, figure e HTML da `metrics.json`, senza leggere i Parquet |
| `--stage compare` | Verifica eventi, split, protocollo e score di due run FullReco/L1T, poi confronta le metriche |
| `--stage compare-transfer` | Verifica e confronta scratch, linear probe e fine-tuning della stessa vista |

`train` è autonomo rispetto a `inspect`, ma non scarica dati da HF. L'ispezione
separata consente di verificare classi, schema e unità prima di impegnare risorse.
**Non esistono più stadi vectorize/preprocess separati:** trasformazioni, padding
ed estrazione delle feature avvengono nel reader, con la stessa configurazione
per training e valutazione. Il modello accetta i nested originali, non i vecchi
summary Parquet o gli array B1.

| Sorgente | Preparazione | Config del run |
| --- | --- | --- |
| Esempio sintetico offline | `make_tiny_parquet_sample.py` | `configs/runs/local.yaml` |
| Piccolo campione HF raw | `prepare_collide_source.py` | `configs/runs/hf.yaml` |
| Pilot reale da file HF selezionati o Parquet locali/EOS | `prepare_collide_source.py` + `configs/data/collide_pilot_*.yaml` | `configs/runs/collide_pilot.yaml` |
| Parquet locali già pronti | Nessuna; configurare i processi | `configs/runs/classification.yaml` + `--process` |
| Dataset su filesystem EOS/HPC | Nessuna; accesso ai file già disponibile | `configs/runs/classification.yaml` + `--mode eos` |

`small` ed `eos` scelgono i default di sorgente e campionamento, non il sistema
operativo o il modello. Iperparametri di training: YAML del run. Architettura e
limiti degli oggetti: `configs/models/foundation_tiny.yaml`.

## Primo run offline, senza dataset esterni

```text
python scripts/make_tiny_parquet_sample.py
python scripts/run_classification.py --config configs/runs/local.yaml --stage inspect
python scripts/run_classification.py --config configs/runs/local.yaml --stage train --device cpu
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/local/checkpoint.pt --device cpu --output-dir outputs/perceiver/local_evaluation
python scripts/run_classification.py --stage report --output-dir outputs/perceiver/local
```

Il generatore crea 40 eventi per classe, due classi, sei collections e entrambe
le viste FullReco/L1T sotto `data/samples/perceiver_tiny`. È un esempio del
contratto dati, non una simulazione fisica. Non sovrascrive directory non vuote.
Per ripetere il training scegliere un nuovo `--output-dir`; una directory usata
soltanto da `inspect` può essere riutilizzata da `train`.

## Hugging Face: raw → Perceiver

Controllare i processi disponibili e il config di preparazione:

```text
python scripts/list_hf_collide_dirs.py --max-dirs 30
python scripts/prepare_collide_source.py --config configs/paths/hf_collide1m_raw.yaml
python scripts/run_classification.py --config configs/runs/hf.yaml --stage inspect
python scripts/run_classification.py --config configs/runs/hf.yaml --stage train --device auto
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/hf/checkpoint.pt --device auto --output-dir outputs/perceiver/hf_evaluation
```

La preparazione legge fino a 20 righe per processo in streaming remoto e conserva
le colonne nested in `data/hf_cache/collide-1m/perceiver_raw`. Il limite di questo
helper è 100 eventi per processo: **è un limite del piccolo export, non del
modello o del reader**. Non produce statistiche scalari né allena il
modello. Un export incompleto causa errore e lascia un manifest diagnostico.
Un export esistente è protetto; per scaricare un nuovo campione cambiare
`paths.dataset_dir` e i percorsi corrispondenti in `configs/runs/hf.yaml`.

I nomi di processo nel repository HF e lo schema reale vanno verificati: la
preparazione raw non garantisce che tutte le collections richieste siano presenti.
Il preflight controlla nomi e tipi esatti, senza alias di colonne inventati.
Il campione remoto contiene le prime righe ricevute; il runner campiona
uniformemente solo **all'interno dei file esportati**.

Per L1T aggiungere `--view L1T` a inspect/train e usare una nuova directory:

```text
python scripts/run_classification.py --config configs/runs/hf.yaml --stage train --view L1T --device auto --output-dir outputs/perceiver/hf_l1t
```

## Campione reale COLLIDE: pilot da 5.000 eventi per processo

Questo percorso aggiunge una preparazione riproducibile senza sostituire il piccolo
export HF, l'esempio sintetico o il training diretto sui Parquet già disponibili.
Usa `scripts/prepare_collide_source.py` con una configurazione `configs/data/`.
I processi del primo esperimento sono:

- `tt0123j_5f_ckm_LO_MLM_semiLeptonic`;
- `WJetsToLNu_13TeV-madgraphMLM-pythia8`.

La preparazione produce **10.000 righe totali**, 5.000 per processo. Ogni riga
conserva entrambe le viste FullReco/L1T e tutte le altre colonne originali, anche
quelle non usate dal modello. I dati rimangono nested Parquet, con tipi, metadati
Arrow di schema/campo e valori originali. Nessun taglio degli oggetti, conversione
di unità o trasformazione delle feature viene salvato nell'export: questi passaggi
rimangono nel reader esistente e vengono applicati durante ispezione/training.

La selezione è uniforme senza rimpiazzo **entro i file selezionati di ciascun
processo**, con seed configurabile; le righe sono salvate in ordine di file/riga.
Non è un campione uniforme dell'intero repository COLLIDE. Le due viste usano
esattamente gli stessi eventi. Se i file non contengono abbastanza righe,
la preparazione fallisce: aggiungere file espliciti o ridurre il numero richiesto.

### Configurare la sorgente HF

Modificare [configs/data/collide_pilot_hf.yaml](configs/data/collide_pilot_hf.yaml).
Il config fissa la revisione `e67bf675673b371ee2303b3db00c59ef42375162` di
[fastmachinelearning/collide-1m](https://huggingface.co/datasets/fastmachinelearning/collide-1m/tree/e67bf675673b371ee2303b3db00c59ef42375162).
Nomi, dimensioni e footer sono stati verificati il 6 novembre 2026. I file scelti
sono quelli elencati nello YAML, uno per processo:

| Processo | Suffisso del file | Righe nel footer | Byte compressi |
| --- | --- | ---: | ---: |
| tt semileptonico | `NEVENT10000-RS30000005.parquet` | 9.827 | 1.529.191.615 |
| WJets | `NEVENT10000-RS44000011.parquet` | 8.645 | 1.304.603.082 |

Il nome `NEVENT10000` non garantisce 10.000 righe: contano i footer Parquet.
La selezione richiede **2.833.794.697 byte** di originali. Il limite iniziale è
3.000.000.000 byte; prevedere anche spazio per il campione esportato e i file
temporanei del download. I file originali rimangono sotto
`data/raw/collide_pilot/REVISIONE/PROCESSO/`.

Eseguire dalla radice, nella venv configurata sopra; i comandi sono uguali sui
diversi sistemi operativi:

```text
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_hf.yaml --stage plan
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_hf.yaml --stage prepare
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_hf.yaml --stage inspect
```

`plan` interroga soltanto i metadati HF, verifica commit, nomi esatti e dimensioni,
e stampa il piano senza scaricare Parquet o creare l'output. La revisione deve
essere un commit SHA completo: `main` e tag mobili non sono accettati. Per
cambiare selezione, consultare i file della revisione su HF e aggiornare gli
elenchi espliciti nello YAML; non sono ammessi glob HF e non vengono aggiunti
automaticamente altri file. Un file inesistente o un totale oltre il limite
blocca la preparazione prima del download dei dati.

`prepare` ripete il controllo, scarica esclusivamente i file elencati con
`hf_hub_download`, controlla dimensione e SHA256 quando pubblicato da HF, e
mantiene gli originali. Può riutilizzare un originale locale solo se verificabile
contro i metadati remoti; un file locale diverso viene protetto, non sostituito.
Non viene usato il download dell'intero snapshot/repository. Il limite riguarda
la somma delle dimensioni dei file selezionati, inclusi quelli già presenti:
non è un misuratore del traffico HTTP, dei retry o dei dati decompressi.

### Configurare Parquet locali o EOS montato

Modificare [configs/data/collide_pilot_local.yaml](configs/data/collide_pilot_local.yaml):
impostare `source.processes` con file, directory o glob locali per i due processi.
I percorsi EOS inclusi sono esempi da confermare sul sito. Una directory viene
esplorata ricorsivamente; verificare il piano per evitare produzioni mescolate.
Per selezionare pochi file usare una lista esplicita. Lo stesso file non può
essere assegnato a processi diversi.

```text
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_local.yaml --stage plan
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_local.yaml --stage prepare
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_local.yaml --stage inspect
```

Questi comandi non richiedono rete né `datasets`/`huggingface_hub`. Leggono i file
già accessibili senza modificarli. Sono supportati filesystem locali o montati,
non URL `root://`. In questo caso `plan` legge i footer e verifica entrambi gli
schemi; `prepare` calcola anche SHA256 degli originali, quindi ne legge tutti i
byte. Su EOS tale controllo può essere costoso: scegliere prima i file da usare.
Per lavorare offline con originali HF già scaricati, usare il config locale;
per mantenere identità HF/revisione dopo un nuovo export, usare come ingresso il
campione preparato che contiene già le colonne di provenienza.

### Opzioni di preparazione e controlli

| Opzione YAML | Significato |
| --- | --- |
| `source.kind` | `local` oppure `hf_files`; seleziona solo l'ingresso |
| `source.processes` | Mapping processo → file/directory/glob locali, oppure file HF espliciti sotto la directory del processo |
| `source.dataset`, `source.revision` | Solo HF: repository e commit SHA immutabile |
| `source.download_dir` | Solo HF: originali persistenti; deve essere separato da `output_dir` |
| `source.max_download_bytes` | Solo HF: massimo totale dei file selezionati, verificato prima del download |
| `output_dir` | Directory nuova o vuota per il campione; default `data/processed/collide_pilot` |
| `selection.events_per_process` | Eventi richiesti per processo, default 5.000, minimo 3, senza limite di 100 |
| `selection.seed` | Seed non negativo della selezione entro i file scelti e delle partizioni |
| `selection.read_batch_size` | Righe per batch Arrow, default 64; non è il batch del modello |
| `model_config` | YAML del modello, risolto rispetto al config di preparazione; da qui provengono limiti/contratto delle collections |
| `reader.units` | Unità degli input, default GeV/rad; non riscrive i dati grezzi |
| `reader.collection_limits`, `reader.eta_clip`, `reader.value_clip` | Override del contratto per la validazione; devono corrispondere al successivo config di run |
| `partitions.enabled` | Default `true`: crea `partitions.json` durante l'export. `false` conserva il percorso di sola preparazione; lo stadio esplicito `partitions` crea comunque gli split |
| `partitions.check_integrity_SHA256` | Esattamente `fast` (default) oppure `strict`; governa anche i controlli dell'export |
| `partitions.validation_fraction`, `partitions.test_fraction` | Default 0.2 ciascuna; train è il resto. Almeno un evento per split/processo |
| `partitions.read_batch_size` | Default 2048: batch di provenienza nello stadio `partitions` su un export già completo |
| `partitions.num_workers` | Default 4; valori 1, 2, 4, 8. Processi per file nell'export/audit e nella creazione separata delle partizioni; non sono worker del DataLoader |

Gli altri percorsi relativi sono risolti dalla directory di lavoro: usare la
radice del repository. Per Windows sono validi percorsi come `D:/collide/...`;
racchiudere stringhe YAML con caratteri speciali tra apici. Entrambi i config di
preparazione puntano allo stesso output: sono ingressi alternativi, non passaggi
da eseguire uno dopo l'altro. Per cambiare campione scegliere un nuovo
`output_dir` e aggiornare i percorsi nel config di run.

Il codice controlla lo schema di **tutti i file selezionati per entrambe le
viste**, prima dell'export, senza inventare alias di colonne. Dopo il salvataggio
rilegge **tutti gli eventi esportati** con le stesse trasformazioni di
`streaming.py`/`object_dataset.py`, controllando provenienza e leggibilità.
`selection.read_batch_size` limita il numero di righe per batch; la RAM usata
dipende anche da dimensione degli eventi, colonne e row group Parquet.

Le unità GeV/rad sono assunzioni dove mancano metadati riconosciuti. Il report
segnala unità assunte, campi opzionali mancanti, valori non finiti e oggetti
troncati dal reader. Il troncamento riguarda la rappresentazione del modello:
gli oggetti nel Parquet esportato restano completi. Questi controlli software
non sostituiscono la verifica delle convenzioni fisiche della produzione.

### Policy di integrità e parallelismo della preparazione

I tre YAML `collide_pilot_hf`, `collide_pilot_local` e `collide_terabit` includono:

```yaml
partitions:
  enabled: true
  check_integrity_SHA256: fast
  validation_fraction: 0.2
  test_fraction: 0.2
  read_batch_size: 2048
  num_workers: 4
```

`prepare` conserva la selezione preesistente e raccoglie identità e provenienza
mentre copia le righe. Il processo principale assegna gli split dopo l'audit di
entrambi i reader, senza una seconda scansione fisica per crearli. Ogni worker
esporta e valida un file indipendente; solo il padre scrive i manifest. I nomi
dei file e l'ordine di aggregazione sono deterministici. Al massimo N lavori
sono in volo; i worker avviati con spawn limitano Arrow e Torch a un thread.
L'identità e gli split non dipendono dal numero di worker. Con due file soltanto,
oltre due worker non aggiungono parallelismo utile.

In caso di errore si attendono i worker attivi, si rimuovono i soli shard creati
nel nuovo output e si registra `status: failed`. I file originali e gli output
precedenti non vengono cancellati. Il manifest delle partizioni è pubblicato
atomicamente con creazione esclusiva. Un arresto forzato del nodo può lasciare
un output `preparing`: non usarlo per training né rilanciare sopra la directory.

| Controllo | Fast, partizioni v2 | Strict, partizioni v1 |
| --- | --- | --- |
| Identità `origin-v1`, seed, etichette, algoritmo di split | Uguali | Uguali |
| Checksum del manifest e disgiunzione degli split | Sì | Sì |
| Provenienza completa, ID duplicati, schema, righe, dimensioni | Sì | Sì |
| Timestamp dei file al binding | Conservazione richiesta | Nuovo binding ammesso dopo verifica dei contenuti |
| SHA256 iniziale di un originale locale senza provenienza | Una volta, necessario all'identità | Sì |
| SHA256 degli export e scansioni SHA256 successive del dataset | No | Sì |
| Fingerprint `content_sha256` per evento | Assente, nessun hash fittizio | Tutti i valori raw e schema |
| Rilevamento di modifiche arbitrarie a parità di metadati | Non garantito | Verifica completa |

Il digest dello schema/manifest è piccolo e resta presente in fast: non è un
hash del payload Parquet. Le colonne `origin_sha256` indicano l'originale,
non certificano il contenuto attuale dell'export. Anche in fast la preparazione
valida tutti gli eventi nelle due viste; il vantaggio riguarda fingerprint,
riletture per le partizioni e parallelismo, non l'eliminazione dell'audit fisico.
Su un vecchio export senza timestamp salvati, lo stadio fast `partitions` adotta
i metadati attuali dopo aver verificato l'inventario, senza verificare i vecchi
checksum dei payload: scegliere strict se serve quella garanzia.

A parità di sorgente, selezione, seed e frazioni, fast e strict hanno identiche
appartenenze scientifiche, ma **SHA256 di manifest diversi**. Training, resume,
encoder e confronti continuano a richiedere lo stesso manifest esatto: il riuso
di un encoder fra policy diverse viene rifiutato. Nessuna deduplicazione fisica
fra HF ed EOS è inferita.

`performance.json` e `sample_manifest.json.performance` riportano wall time,
eventi/s, discovery, export, raccolta delle identità, fingerprint, validazione,
hash originali/output e picchi RSS per processo. I tempi dei file sono somme di
wall time dei worker e possono sovrapporsi; il tempo dei fingerprint è contenuto
nella raccolta delle partizioni. RSS è il picco di vita del processo, non il
picco simultaneo dell'intero job. Lo stadio separato produce
`partition_performance.json`. Ridurre `selection.read_batch_size` o i worker
se i grandi eventi nested consumano troppa RAM; il default di export rimane 64.

In **strict**, la conversione delle colonne numeriche nested usa i buffer Arrow
e NumPy, conservando gli stessi valori e gli stessi byte JSON canonici del reader
originale. Gli altri tipi mantengono la conversione Arrow originale. Lo schema
viene fingerprintato una volta per file; le colonne di provenienza restano escluse
dal fingerprint dei valori raw. Non cambiano ID, split, versioni dei manifest o
contratti dei checkpoint. Anche un vecchio manifest strict rimane valido.
Per porzioni fino a 64 KiB resta `to_pylist()`: evita il costo di inizializzazione
del percorso numerico sui batch molto piccoli.

L'espansione in oggetti Python è suddivisa in porzioni da circa **8 MiB di valori
Arrow**, salvo un singolo evento più grande. Non è un limite alla RAM totale:
rimangono il batch Arrow configurato, l'overhead Python e l'inventario degli ID.
Nell'audit FullReco/L1T di un export strict si condividono il primo hash e i
controlli di identità del file; un **secondo hash completo obbligatorio** chiude
l'operazione. Non esiste una cache persistente basata su dimensione/mtime, né si
riusano queste verifiche fra epoche di training. Come prima, i file devono restare
stabili durante una lettura; non viene creata una snapshot del filesystem.

Per **20 file su HPC**, partire da `selection.read_batch_size: 64`,
`partitions.read_batch_size: 64` in strict e `partitions.num_workers: 4`;
confrontare poi batch 64/256 e 1/2/4/8 worker sul proprio nodo e storage.
In fast rimane appropriato il default `partitions.read_batch_size: 2048`, perché
la scansione separata legge solo la provenienza. Il numero di worker riguarda
file diversi: due file non possono sfruttare otto processi. Richiedere almeno
tante CPU quanti worker e dimensionare la memoria sui picchi misurati; su EOS
otto lettori possono peggiorare la contesa I/O. Questi sono punti di partenza,
non risultati misurati su CNAF.

Per isolare il costo **strict delle sole partizioni**, senza riscrivere gli
input o avviare training, il benchmark esistente accetta anche:

```bash
python scripts/benchmark_collide_preparation.py --partition-source data/processed/collide_pilot --output-dir outputs/benchmarks/strict_01 --legacy-revision 9e1a380 --task1-revision c336c07 --batch-size 64 --workers 1 2 4 8 --repeats 3
```

`--partition-source` deve contenere directory dei processi con Parquet leggibili.
`--batch-size` vale per tutte le implementazioni confrontate. I riferimenti Git
sono facoltativi e vengono estratti in directory nuove, senza checkout; devono
essere disponibili nel clone. La baseline originale è seriale. Il comando
rifiuta output già esistenti e interrompe il confronto se differisce **l'intero
checksum del manifest strict**, non solo il numero di eventi. Salva
`strict_benchmark.{json,csv,md}`, stdout/stderr e manifest per ogni caso, con
wall/CPU time, byte letti/serializzati, eventi/s, RSS e tempi delle fasi. Le fasi
native lettura/decompressione/creazione RecordBatch sono misurate insieme;
Arrow→Python include le allocazioni nested. Cache filesystem non controllata,
tempi inclusivi e somme dei picchi RSS richiedono le cautele descritte nelle
[misure strict e raccomandazioni](docs/preparation_benchmark.md#ottimizzazione-strict-fingerprint-esatti).

### TERABIT/CNAF: un solo job per preparazione e split

Da `ui-terabit.cr.cnaf.infn.it`, nella radice FlowyForge e con la venv già
installata sul cluster, verificare `configs/data/collide_terabit.yaml`: le due
directory sotto `/storage-hpc/kamiknows/flowyforge_data/subsetCollide/` devono
contenere **solo i file selezionati** (oppure elencare i 10 file esplicitamente
per processo). Il config richiede 50.000 eventi per processo; la selezione è
uniforme entro questi file, non nell'intero dataset. Non usarlo per sovrascrivere
un export già presente.

```bash
# Solo discovery/footer: nessun download, export o training.
.venv/bin/python scripts/prepare_collide_source.py --config configs/data/collide_terabit.yaml --stage plan
mkdir -p outputs/slurm_logs

# NUOVO export: 4 processi per file, una sola invocazione Python, nessun array/merge.
# 6 CPU lasciano spazio al padre; 32G e 2h sono richieste iniziali da dimensionare
# sulla memoria reale degli eventi. Il lavoro non richiede GPU.
prepare_job=$(sbatch --parsable --account=kamiknows --qos=kamiknows \
  --partition=bare-metal-nodes --nodes=1 --ntasks=1 --cpus-per-task=6 \
  --mem=32G --time=02:00:00 --job-name=ff-prepare \
  --output=outputs/slurm_logs/%x-%j.out --error=outputs/slurm_logs/%x-%j.err \
  --wrap='set -eu; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; hostname; date -u; srun --ntasks=1 --cpus-per-task=6 --cpu-bind=cores .venv/bin/python scripts/prepare_collide_source.py --config configs/data/collide_terabit.yaml --stage prepare; date -u')
prepare_job=${prepare_job%%;*}
bash scripts/slurm/status.sh "$prepare_job"
```

Se `data/processed/collide_terabit/sample_manifest.json` è già `complete` e
manca soltanto `partitions.json`, eseguire **in alternativa**:

```bash
mkdir -p outputs/slurm_logs
partition_job=$(sbatch --parsable --account=kamiknows --qos=kamiknows \
  --partition=bare-metal-nodes --nodes=1 --ntasks=1 --cpus-per-task=6 \
  --mem=16G --time=01:00:00 --job-name=ff-partitions \
  --output=outputs/slurm_logs/%x-%j.out --error=outputs/slurm_logs/%x-%j.err \
  --wrap='set -eu; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; srun --ntasks=1 --cpus-per-task=6 --cpu-bind=cores .venv/bin/python scripts/prepare_collide_source.py --config configs/data/collide_terabit.yaml --stage partitions')
partition_job=${partition_job%%;*}
bash scripts/slurm/status.sh "$partition_job"
```

Entrambi rifiutano sovrascritture. Per 8 worker cambiare il YAML, l'allocazione
CPU e `srun` coerentemente; non avviare più job sulla stessa directory. Consultare
`.out`, `.err`, `sacct` tramite `status.sh` e lo stato del manifest. Il job finito
con codice zero non sostituisce il controllo degli avvisi sulle unità/collections.
Dopo il completamento, ispezione bounded e avvio esplicito dei run separati:

```bash
# Override espliciti evitano di mescolare il pilot con il dataset TERABIT.
.venv/bin/python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage inspect --mode eos --data-root data/processed/collide_terabit --partition-manifest data/processed/collide_terabit/partitions.json --view FullReco --output-dir outputs/terabit/preflight_fullreco
.venv/bin/python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage inspect --mode eos --data-root data/processed/collide_terabit --partition-manifest data/processed/collide_terabit/partitions.json --view L1T --output-dir outputs/terabit/preflight_l1t

# Allenamento opzionale: stesso manifest, una GPU per vista, output distinti.
sbatch --partition=bare-metal-GPU --gres=gpu:1 --array=0-1%2 --job-name=ff-pretrain scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml outputs/terabit/pretraining cuda --mode eos --data-root data/processed/collide_terabit --partition-manifest data/processed/collide_terabit/partitions.json
# Dopo il pretraining: modificare linear_probe in finetune e scegliere un'altra root.
sbatch --partition=bare-metal-GPU --gres=gpu:1 --array=0-1%2 --job-name=ff-probe scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml outputs/terabit/linear_probe cuda --mode eos --data-root data/processed/collide_terabit --partition-manifest data/processed/collide_terabit/partitions.json --downstream-mode linear_probe --encoder-checkpoint 'outputs/terabit/pretraining/{view}/encoder.pt'
```

La preparazione non sottomette automaticamente alcun training. Questi comandi
Slurm sono forniti per CNAF con account/QoS `kamiknows`; non sono stati eseguiti
sul cluster durante questo intervento. I test della pipeline usano CPU e dati
sintetici; il benchmark locale reale riguarda solo preparazione/audit/split.

### Benchmark riproducibile della preparazione

```bash
# Scegliere una directory NUOVA: conserva ogni campione, config e log dei casi.
python scripts/benchmark_collide_preparation.py --config configs/data/collide_terabit.yaml --output-dir outputs/benchmarks/terabit_prepare_01 --workers 1 2 4 8 --repeats 1 --legacy-revision 9e1a380
```

Il comando legge gli stessi file locali in ogni caso, seleziona gli stessi eventi,
verifica un checksum delle appartenenze scientifiche e confronta fast/strict con
1/2/4/8 worker. `--legacy-revision` estrae il codice precedente con `git archive`
in una directory separata, senza checkout/reset della working tree, e misura
la vera sequenza precedente prepare + partizioni strict. Ometterlo per confrontare
solo le policy correnti. Usare una revisione fidata compatibile con quel workflow.
Ogni caso è un processo nuovo; non vengono scaricati dati né allenati modelli.

Output: `benchmark.md`, `benchmark.csv`, `benchmark.json`, config/campioni per
caso e log `.out`/`.err`. È necessario spazio per tutti gli export; non si
cancellano automaticamente dati per liberarlo. Eseguire il benchmark su un nodo
CPU allocato (almeno 8 CPU per provare 8 worker), non sul login node. Il job di
preparazione sopra può essere adattato sostituendo il comando Python con questo
benchmark e dimensionando RAM, CPU e wall time. Le cache non sono svuotate:
repliche e ordine di esecuzione influenzano le misure.

[Misure effettive e limiti](docs/preparation_benchmark.md): 20 file sintetici e
un piccolo re-export di due file COLLIDE reali locali. Il target 10× non è stato
raggiunto in queste prove; le misure non rappresentano il pilot CNAF di 100.000
eventi né prestazioni scientifiche del modello.

### Manifest, provenienza e riutilizzo

Il risultato contiene:

```text
data/processed/collide_pilot/
  sample_manifest.json
  preparation_config.json
  validation.json
  partitions.json       # se partitions.enabled: true (default)
  performance.json
  tt0123j_5f_ckm_LO_MLM_semiLeptonic/part-00000.parquet
  WJetsToLNu_13TeV-madgraphMLM-pythia8/part-00000.parquet
```

Viene scritto uno shard per file originale che contribuisce righe, mantenendo
anche differenze di schema/metadati tra file. Il manifest registra sorgente,
commit HF quando disponibile, processi, file logici e locali, dimensioni,
conteggi originali/esportati, row group, digest originali necessari all’identità,
policy di integrità e metadati originali codificati
in base64. `validation.json` contiene i controlli completi FullReco e L1T.

Ogni riga contiene le colonne `__flowyforge_origin_source`,
`__flowyforge_origin_revision`, `__flowyforge_origin_file`,
`__flowyforge_origin_row`, `__flowyforge_origin_process` e
`__flowyforge_origin_sha256`. La riga originale è indicizzata da zero nell'intero
file, non nel singolo row group. Per HF il file è il percorso logico nel repo;
per ingressi locali è l'URI assoluto originale, con revisione nulla.
Questi campi sopravvivono a un nuovo salvataggio Parquet se si conservano le
colonne; la preparazione riconosce e mantiene una provenienza già presente.
Una provenienza incompleta o malformata causa errore.

Il reader espone questa identità in `event.metadata["origin"]`; i campi esistenti
`source_file`/`source_row` continuano a indicare il file fisico e la riga letti.
Le colonne di provenienza non entrano nel tokenizer. Il piccolo export HF
storico resta utilizzabile, ma non ricostruisce retroattivamente l'identità dei
file/righe originali: per quella garanzia partire dai file originali tramite
questo nuovo percorso.

Una directory di campione non vuota non viene mai sovrascritta. In caso di errore
dopo l'avvio viene conservato un manifest con `status: failed` e la diagnostica;
non usare quel campione per il training. Scegliere una nuova directory per
riprovare; gli originali HF verificati possono essere riutilizzati. Solo
`status: complete` indica che entrambe le viste hanno superato i controlli.
Lo stadio `inspect` è in sola lettura: usa il manifest salvato, controlla metadati
in fast o SHA256 in strict e rilegge entrambe le viste, senza rete o accesso agli
originali. I manifest di campioni precedenti senza policy restano strict.

### Ispezionare il pilot con la pipeline esistente

Il config [configs/runs/collide_pilot.yaml](configs/runs/collide_pilot.yaml) usa
tutti gli eventi preparati, senza un secondo sottocampionamento. Se si cambiano
output, nomi dei processi, unità o limiti nel config di preparazione, aggiornare
anche questo config. Per verificare il preflight del runner:

```text
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage inspect --view FullReco --output-dir outputs/perceiver/collide_pilot_fullreco
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage inspect --view L1T --output-dir outputs/perceiver/collide_pilot_l1t
```

L'ispezione della preparazione controlla ogni riga esportata; quella del runner
crea manifest/split del run e fa un audit campionato dei valori. Nessuno dei
comandi precedenti allena il modello. Quando l'utente deciderà di effettuare
il pilot supervisionato, i comandi già implementati sono:

```text
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage train --view FullReco --device auto --output-dir outputs/perceiver/collide_pilot_fullreco
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage train --view L1T --device auto --output-dir outputs/perceiver/collide_pilot_l1t
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/collide_pilot_fullreco/checkpoint.pt --device auto --output-dir outputs/perceiver/collide_pilot_fullreco_evaluation
python scripts/run_classification.py --stage report --output-dir outputs/perceiver/collide_pilot_fullreco
```

Il default è 3 epoche; `--epochs`, `--batch-size`, `--device` e `--num-workers`
mantengono il significato descritto nella guida ai run. Le viste sono due run
separati, non un nuovo training congiunto. La preparazione non avvia training.

Verifica reale eseguita il 6 novembre 2026: scaricati e verificati i due originali
della revisione indicata; esportati 5.000 eventi per processo; riletti tutti i
10.000 eventi in entrambe le viste e completati entrambi i preflight del runner.
Verificato anche un forward CPU ObjectTokenizer + Perceiver su quattro eventi
reali per vista: embedding `[4, 64]` finiti e provenienza HF mantenuta.
Il campione occupa circa 1,70 GB oltre ai 2,83 GB degli originali. Nel report
le unità risultano assunte; tutti gli eventi superano il limite di 128 PUPPIPart
del modello, e i campi Charge opzionali di Electron/MuonTight sono assenti.
Nessun training reale è stato avviato. EOS non è stato verificato sul sito;
il percorso locale è coperto anche da test sintetici senza rete.

## Partizioni condivise fra FullReco, L1T e fasi di apprendimento

La preparazione crea per default anche gli split, con lo stesso algoritmo
condiviso dal runner. I due artefatti restano distinti:
`sample_manifest.json` descrive l'export; `partitions.json`
salva **quale evento appartiene a quale split**, senza vista, limiti degli oggetti,
unità o parametri del modello. `dataset_manifest.json` associa queste appartenenze
ai file attualmente accessibili e al reader di un singolo run. Le trasformazioni
degli oggetti restano quelle già usate dal reader COLLIDE.

### Creare una volta gli split del pilot

Preparare prima il campione con uno dei comandi HF/locali descritti sopra.
Controllare `sources.small.processes` in `configs/runs/collide_pilot.yaml`:
i nomi dei processi devono corrispondere alla provenienza nelle righe esportate.
Il pilot usa `max_events_per_class: null`, quindi tutti i 5.000 eventi esportati
per processo. Con i nuovi export `partitions.json` è già presente: riusarlo.
Per un export completato prima di questo aggiornamento, senza partizioni:

```text
python scripts/prepare_collide_source.py --config configs/data/collide_pilot_local.yaml --stage partitions
```

Questo stadio legge il campione sotto `output_dir`, non gli originali indicati in
`source`; basta che i nomi dei processi coincidano. Vale anche per un export HF.
Non ripete download, export o audit fisico completo; in fast legge soltanto
footer e colonne di provenienza. Usa tutti gli eventi dell'export completato,
`selection.seed` e le frazioni di `partitions`, senza applicare di nuovo il cap.
Un `partitions.json` esistente causa errore e rimane intatto.

Resta disponibile l'entrypoint storico **strict v1**, anche su Parquet non preparati.
Scegliere un nome nuovo se esistono già partizioni fast e verificare i percorsi
`sources` del config (la checkout può essere configurata per TERABIT):

```text
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage partitions --partition-manifest data/processed/collide_pilot/partitions_strict.json
```

Il comando non allena e non scarica dati. Rifiuta di sovrascrivere il manifest:
ai run successivi si passa il file esistente. Per un esperimento con una diversa
selezione/seed scegliere un nuovo nome e conservare il manifest precedente.
I percorsi CLI e `partition_manifest` nello YAML sono relativi alla directory
di lavoro; `model_config` nello YAML resta relativo al file di configurazione.
È possibile decommentare `partition_manifest` nel config del pilot per evitare
di ripetere l'opzione CLI in `inspect` e `train`.

| Opzione | Creazione e riuso |
| --- | --- |
| `--partition-manifest PATH` / YAML `partition_manifest` | Destinazione nuova nello stadio `partitions`; file da caricare in `inspect`/`train` |
| `--seed` / YAML `seed` | Alla creazione determina campione e split; al riuso il seed del manifest governa le appartenenze, quello del run l'inizializzazione del modello |
| `data.validation_fraction`, `data.test_fraction` | Default 0.2 e 0.2; il resto va al training. Devono essere positive, sommare a meno di 1 e coincidere con il manifest al riuso |
| `sources.<mode>.max_events_per_class` / `--max-events-per-class` (solo `--stage partitions`) | Cap prima dello split, conservato per preparazione/partizioni e configurazioni supervised legacy. YAML `null` o CLI `0`: tutti. Al riuso un cap YAML esplicito diverso viene rifiutato; `null` riusa la selezione salvata. Non è un limite del training downstream |
| `--process NOME=PERCORSO`, `--mode eos --data-root ROOT`, `--process-name NOME` | Stesse sorgenti del runner esistente; richiede almeno due processi. Non è necessario preparare un nuovo export per Parquet locali/EOS già leggibili |
| `--view FullReco` / `--view L1T`, limiti e unità del reader | Si applicano a `inspect`/`train`; non partecipano alla creazione delle appartenenze |

Per processo si ordinano le identità stabili, si riusa il campionatore con seed
già presente e si applica la stessa permutazione Feistel a sei round dello split
esistente. Le appartenenze risultanti vengono scritte esplicitamente nel manifest;
il riuso non esegue né il campionatore né la permutazione. Le frazioni predefinite
sono **60% train, 20% validation, 20% test**: con 5.000 eventi si ottengono
3.000/1.000/1.000 per processo. Gli arrotondamenti mantengono almeno un evento per
split; meno di tre eventi selezionati per processo causa errore. Un numero così
piccolo consente solo verifiche software, non una valutazione scientifica.
L'eventuale cap seleziona uniformemente nel campione disponibile: il pilot HF
rimane un campione da **file selezionati**, non uniforme nell'intero COLLIDE-1m.

### Riusare lo stesso manifest per entrambe le viste

```text
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage inspect --partition-manifest data/processed/collide_pilot/partitions.json --view FullReco --output-dir outputs/perceiver/collide_shared_fullreco
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage inspect --partition-manifest data/processed/collide_pilot/partitions.json --view L1T --output-dir outputs/perceiver/collide_shared_l1t
```

Questi due comandi verificano il reader nelle due viste e non avviano training.
Le identità degli eventi train/validation/test sono identiche anche se cambiano
vista o limiti degli oggetti. Strict ammette anche righe riscritte/riordinate
con contenuto identico; fast richiede file e metadati conservati. Entrambi
rifiutano identità duplicate, processi diversi, righe aggiunte/rimosse e schemi
incompatibili; solo strict verifica tutti i contenuti. Un nuovo export deve conservare **tutto l'insieme di righe
inventariato**, comprese quelle escluse da un eventuale cap.

Quando si intende allenare, gli stessi split si usano così:

```text
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage train --partition-manifest data/processed/collide_pilot/partitions.json --view FullReco --device auto --output-dir outputs/perceiver/collide_shared_fullreco
python scripts/run_classification.py --config configs/runs/collide_pilot.yaml --stage train --partition-manifest data/processed/collide_pilot/partitions.json --view L1T --device auto --output-dir outputs/perceiver/collide_shared_l1t
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/collide_shared_fullreco/checkpoint.pt --device auto --output-dir outputs/perceiver/collide_shared_fullreco_evaluation
```

Ogni run conserva una copia `partitions.json` con checksum e un
`dataset_manifest.json` **versione 2**. Il digest del binding salvato è legato al
checkpoint, e il binding contiene il digest delle partizioni. `evaluate` usa
questa copia, non il percorso di creazione: non ricampiona e rifiuta modifiche ai
manifest. Validation seleziona il checkpoint per minima loss; il test viene
usato per la valutazione finale. I run delle due viste rimangono separati.

### Identità, esportazioni e spostamento fra macchine

Nel pilot reale controllato non sono presenti identificatori fisici verificati
di evento/run/luminosità. Il reader non tratta una colonna dal nome plausibile
come un identificatore fisico: usa `origin-v1`, un hash della sorgente logica,
revisione se disponibile, processo, file originale, riga originale a base zero
e SHA256 originale. Per HF, sorgente e file sono repo e percorso relativo alla
revisione fissata. Per dati locali/EOS senza provenienza il file originale è
identificato dal contenuto (`sha256:...`), senza mount o cache assoluti.
Non si dichiara deduplicazione fisica tra HF ed EOS o tra produzioni diverse.

Le colonne `__flowyforge_origin_*` del passo 1 preservano l'identità anche in
export successivi. `EventBatch.metadata` espone `event_id`, `origin` e la
posizione fisica attuale; le colonne di provenienza non entrano nelle feature.
Un export che perde tali colonne non può preservare l'identità dopo una
riscrittura dei file. In strict, i checksum delle righe comprendono **tutte le colonne raw,
tipi e metadati dello schema Arrow**, escludendo soltanto le colonne riservate di provenienza:
FullReco e L1T sono controllati insieme, prima delle trasformazioni del reader.

Per copiare il campione su un'altra macchina mantenere i nomi delle directory
dei processi. Per nuovi training cambiare i percorsi in `sources` o usare
`--process`, passando lo stesso `--partition-manifest`. Per rivalutare un checkpoint
su una nuova radice locale/EOS:

```text
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/collide_shared_fullreco/checkpoint.pt --data-root /nuova/radice/collide_pilot --device cpu --output-dir outputs/perceiver/collide_relocated_evaluation
```

Sostituire il percorso con quello reale, anche `C:/dati/collide_pilot` su Windows.
La radice deve contenere i processi del run. Fast richiede anche la conservazione
dei timestamp (es. `cp -p`, `rsync -t`, `shutil.copy2`); non considera una
riscrittura equivalente. Strict accetta file copiati identici o riscritti/riordinati
con provenienza, valori, schema Arrow e relativi metadati conservati. Nessun
cambiamento delle appartenenze è consentito.

La CLI storica usa `data.read_batch_size` (default del runner 128, impostato a
2048 nel config `collide_pilot.yaml`), senza un
limite forzato di quattro eventi. I manifest mantengono un record di identità per
evento: memoria e spazio **O(numero di eventi)**, anche con cap. Oggetti e valori
fisici restano in batch limitati; nessun tensore dell'intero dataset è conservato.
Strict verifica SHA256 dei file al binding, riusa i fingerprint per file identici
e rilegge quelli riscritti. Il reader strict ricontrolla SHA256 per file usato e
iterazione/worker. Fast evita questi hash dei payload: controlla metadati, schema,
identità e appartenenze. Hash di checkpoint, score e manifest restano attivi.

### Accesso per pretraining e selezione del checkpoint

L'API di accesso alle partizioni è riusata dal trainer con masking descritto
nella sezione successiva. Esempio Python eseguibile dopo la creazione:

```python
from flowyforge.training.classification_run import load_run_config
from flowyforge.data_plugins.collide_v2.streaming import (
    load_partition_manifest, bind_partition_manifest, StreamingDataset,
)

config = load_run_config("configs/runs/collide_pilot.yaml")
partitions = load_partition_manifest("data/processed/collide_pilot/partitions.json")
reader = {key: config["data"][key] for key in
          ("view", "collection_limits", "units", "eta_clip", "value_clip")}
binding = bind_partition_manifest(partitions, config["source"], **reader)
pretraining = StreamingDataset(binding, "train", purpose="pretraining")
validation = StreamingDataset(binding, "validation", purpose="checkpoint_selection")
downstream_test = StreamingDataset(binding, "test", purpose="downstream")
```

`purpose="pretraining"` richiede un binding delle partizioni condivise e ammette
**soltanto train**: validation/test causano errore. `checkpoint_selection`
ammette soltanto validation. Il test downstream resta escluso dall'ottimizzazione
e dalla selezione del checkpoint. Non sono implementati batch accoppiati
FullReco–L1T o loss fra viste.

### Compatibilità con i run precedenti

Senza `partition_manifest` tutti i comandi precedenti conservano il manifest del
dataset **versione 1**, con split impliciti e percorsi congelati. I checkpoint
esistenti continuano a essere valutabili; `--data-root` in valutazione richiede
invece la versione 2. Il manifest separato delle partizioni ha un proprio tipo
`flowyforge.event_partitions`: versione 1 strict oppure versione 2 fast,
da non confondere con le versioni del binding/dataset.
Versioni sconosciute, checksum errati o inventari incompatibili causano errori
espliciti. Non avviene conversione automatica: l'ordinamento per identità può
produrre split diversi da quelli di un vecchio run, anche con lo stesso seed.

Verifica del passo 2 sul pilot reale, 6 novembre 2026: creato
`data/processed/collide_pilot/partitions.json`, con 3.000/1.000/1.000 eventi per
processo. Completati i preflight FullReco e L1T, confrontate tutte le 10.000
appartenenze e verificata la disgiunzione degli split; riletti otto eventi reali
per split e per vista, con identità e provenienza HF corrispondenti. Il riepilogo
è in `outputs/perceiver/collide_shared_fullreco/partition_validation.json`.
Nessun training reale eseguito; la rilocazione, il re-export e la valutazione di
checkpoint sono coperti da test sintetici CPU. L'accesso a EOS sul sito resta
da verificare. La suite completa ha superato 78 test; i warning osservati sono
deprecazioni Matplotlib/Pillow nella generazione dei PDF.

```text
python -m pytest tests/test_streaming_collide.py tests/test_sample_preparation.py tests/test_classification_run.py -q
python -m pytest tests/ -q
```

## Riferimento supervisionato ttbar / W+jets, da zero

Il passo 3 usa lo stesso classificatore Perceiver, con due training separati
FullReco e L1T. **Segnale:** `tt0123j_5f_ckm_LO_MLM_semiLeptonic`.
**Background:** `WJetsToLNu_13TeV-madgraphMLM-pythia8`.
Lo score è la probabilità softmax della classe segnale; il suo indice è risolto
dal nome nella `label_map` e salvato nei risultati (con questi nomi è 1).

La configurazione comune è
[configs/runs/collide_supervised.yaml](configs/runs/collide_supervised.yaml).
Si cambiano soltanto `--view` e `--output-dir` fra i due run. Un unico YAML evita
che due copie degli iperparametri divergano. Ogni output salva comunque la propria
configurazione risolta. Restano disponibili tutti i comandi e config precedenti.

Il modello è `foundation_tiny`: embedding 64, 16 latenti, 4 heads, 2 layers,
con le sei collections e i limiti esistenti: PUPPIPart 128, JetPuppiAK4 16,
Electron 8, MuonTight 8, PhotonTight 8, PUPPIMET 1. Feature, trasformazioni,
ordinamento, clipping e maschere non cambiano in questo passo. I pesi sono
inizializzati casualmente da zero; viene registrato `initial_state_sha256`
per verificare che i due run partano dagli stessi pesi. Non viene caricato un
checkpoint di pretraining. Il protocollo comune usa seed 42, 3 epoche, batch 16,
AdamW con learning rate 0.001, weight decay 0.0001 e gradient clipping 1.0.
Queste impostazioni definiscono il riferimento iniziale; non derivano da tuning
sul test. Stesso seed e configurazione non garantiscono risultati identici bit
per bit fra device o versioni di PyTorch.

### Prerequisiti e configurazione

Completare preparazione e partizioni dei passi 1 e 2. Il nuovo config legge gli
stessi Parquet in `data/processed/collide_pilot` e richiede
`data/processed/collide_pilot/partitions.json`: non ricrea gli split durante il
training. Se il manifest non esiste, crearlo una sola volta con il comando dello
stadio `partitions` sopra. Se si spostano i dati, aggiornare `sources.small.processes`
e `partition_manifest` nel nuovo YAML. Su EOS/HPC si possono usare percorsi già
montati o i mapping CLI `--process NOME=PERCORSO`, con gli stessi nomi dei processi
e lo stesso manifest per entrambe le viste.

Le opzioni aggiuntive sono nella sezione `evaluation` del config:

| Opzione | Default del riferimento ed effetto |
| --- | --- |
| `signal_process` | Nome esatto del ttbar semileptonico. Abilita metriche binarie e score persistenti; richiede due classi e partizioni condivise |
| `background_acceptance` | `0.01`: frazione di background accettato, cioè 1%, non 0.01%. Valore in `(0, 1]` |
| `min_background_events` | `10`: richiede `floor(N_background × background_acceptance) >= 10` per riportare l'efficienza alla frazione richiesta |
| `score_shard_rows` | `10000`: massimo numero di righe scalari per shard Parquet; non cambia il batch del modello |

I config precedenti, senza `evaluation.signal_process` o con valore `null`,
mantengono report, checkpoint e comportamento preesistenti, anche multiclass.
Le nuove impostazioni di valutazione sono salvate nel checkpoint; lo stadio
`evaluate` le ricarica dal run, senza sostituirle con quelle di un altro YAML.
Scegliere frazione di background, epoche e altri iperparametri **prima** di
consultare il test. Per modificare il protocollo creare un nuovo esperimento e
usare la validation; non scegliere il protocollo in base al confronto sul test.

### 1. Ispezione delle due viste

Gli stessi comandi funzionano dalla radice su macOS, Linux, Windows e cluster
dopo l'attivazione della venv. I percorsi dati devono essere leggibili dal nodo.

```text
python scripts/run_classification.py --config configs/runs/collide_supervised.yaml --stage inspect --view FullReco --output-dir outputs/perceiver/supervised_fullreco
python scripts/run_classification.py --config configs/runs/collide_supervised.yaml --stage inspect --view L1T --output-dir outputs/perceiver/supervised_l1t
```

Controllare `preflight.json`: schema, unità assunte o dichiarate, collections
troncate e campi opzionali. `inspect` non addestra né scrive score. Nel pilot
da 5.000 eventi per processo gli split attesi sono 3.000 train, 1.000 validation
e 1.000 test per processo, condivisi fra le viste.

### 2. Training FullReco e 3. training L1T

```text
python scripts/run_classification.py --config configs/runs/collide_supervised.yaml --stage train --view FullReco --device auto --output-dir outputs/perceiver/supervised_fullreco
python scripts/run_classification.py --config configs/runs/collide_supervised.yaml --stage train --view L1T --device auto --output-dir outputs/perceiver/supervised_l1t
```

I due run partono indipendentemente da zero. Il checkpoint scelto minimizza
esclusivamente la **validation loss**; l'epoca selezionata può essere diversa
nelle due viste pur usando lo stesso budget di training. Dopo la selezione si
rivalutano validation e test con i pesi scelti e si salvano score e metriche.
Accuracy, balanced accuracy, F1, loss, confusion matrix, history e report
rimangono disponibili. La ROC non modifica la selezione del checkpoint.
Una directory usata solo per `inspect` può essere riusata da `train`; un training
iniziato, completato o con score presenti richiede una nuova directory.

### 4. Valutazione indipendente dal training

Il training produce già la valutazione finale. Per ricalcolarla dai checkpoint:

```text
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/supervised_fullreco/checkpoint.pt --device auto --output-dir outputs/perceiver/supervised_fullreco_evaluation
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/supervised_l1t/checkpoint.pt --device auto --output-dir outputs/perceiver/supervised_l1t_evaluation
```

Si possono cambiare device, batch size o numero di worker di **valutazione**;
il protocollo di training originale resta registrato. Per dati spostati aggiungere
`--data-root NUOVA_RADICE` secondo la procedura del passo 2. Le directory con score
esistenti non vengono sovrascritte: per un'altra valutazione scegliere un nuovo
`--output-dir`. Per proseguire il training usare invece `--stage train --resume`
con il nuovo `last_checkpoint.pt`, come descritto sotto.

### Score, ROC-AUC ed efficienza del segnale

Per ciascuno split finale, `metrics.json` contiene `binary` con ROC-AUC,
`num_signal`, `num_background`, curva ROC e `operating_point`. I CSV e le figure
sono `tables/binary_validation.csv`, `tables/binary_test.csv`,
`tables/roc_validation.csv`, `tables/roc_test.csv` e `plots/roc_*.png/.pdf`.
`report.html` integra curve, conteggi, classe segnale e stato della stima.

La ROC usa `FPR = background_accettato / N_background` e
`TPR = segnale_accettato / N_segnale`. Gli score uguali entrano insieme alla
stessa soglia: l'ordine delle righe non modifica il risultato. L'AUC esatta
attribuisce mezzo punto a una coppia segnale/background con score identico.
L'efficienza riportata è la massima TPR ottenibile con una soglia `score >= soglia`
che rispetti `FPR <= background_acceptance`. Non si separano artificialmente i
pareggi e non si interpola l'efficienza fra soglie non realizzabili.
Per questo la frazione effettivamente accettata può essere inferiore al target;
vengono salvati soglia, conteggi accettati e frazione raggiunta. Una soglia `null`
con stato `ok` significa rifiutare tutti gli eventi.

Se manca una classe, ROC/AUC non sono definite (`status: missing_class`). Se il
budget `floor(N_background × target)` è inferiore a `min_background_events`,
l'efficienza è `null` con `status: insufficient_background_resolution`;
ROC e AUC rimangono disponibili quando entrambe le classi sono presenti.
Con 1.000 background e target 1% il budget è 10; con target 0.1% è soltanto 1.
Il limite configurato è una protezione sulla risoluzione empirica, non un
intervallo di confidenza. Zero background osservati dopo un taglio non dimostra
accettazione nulla nella popolazione. Le soglie del report descrivono la ROC
del rispettivo split: non sono soglie operative calibrate sulla validation
e trasferite al test. Il test fornisce una misura finale del protocollo fissato.

Gli score vengono scritti progressivamente, a partire dai batch del modello:

```text
RUN_DIR/
  scores/validation/manifest.json
  scores/validation/part-00000.parquet
  scores/test/manifest.json
  scores/test/part-00000.parquet
```

Ogni riga contiene `event_id`, `label`, `signal_score` e `split`. L'identità rimanda
alla provenienza originale in `partitions.json`. Il manifest degli score e i
metadati Parquet registrano classe segnale, label map, vista, digest del checkpoint
e dei manifest; ogni shard ha conteggio e SHA256. Gli score sono quelli del
checkpoint selezionato, non predizioni accumulate durante l'ottimizzazione.
Non si conservano in memoria oggetti fisici o tensori dell'intero dataset.
Il buffer di scrittura contiene al massimo `score_shard_rows` record scalari.
Il calcolo esatto della ROC e il confronto rileggono però **score, label e ID
scalari di uno split in memoria**, con ordinamento O(N log N) e memoria O(N);
non è implementato un ordinamento su disco per dataset arbitrariamente grandi.

### 5. Confronto FullReco / L1T

```text
python scripts/run_classification.py --stage compare --run-dir outputs/perceiver/supervised_fullreco_evaluation --run-dir outputs/perceiver/supervised_l1t_evaluation --output-dir outputs/perceiver/supervised_comparison
```

Si possono passare direttamente le due directory di training se non è stata
eseguita la valutazione separata. Il confronto legge gli artifact salvati e
non apre i Parquet fisici né ricarica il modello. Prima di confrontare metriche:

- verifica checksum e identità di tutte le partizioni, inclusi gli eventi train;
- controlla che gli score validation/test coprano esattamente gli eventi attesi,
  senza duplicati e con label corrette;
- richiede una vista FullReco e una L1T, stessa architettura, reader salvo vista,
  seed, protocollo di training e pesi iniziali;
- verifica la stessa definizione di segnale e punto operativo, poi ricalcola
  le metriche binarie dagli shard per controllare quelle registrate.

Differenze nei dati, nelle appartenenze, nelle label o nel protocollo causano
errore prima della produzione del confronto. Device, thread CPU e frequenza dei
log possono differire; il numero di worker del training fa parte del protocollo
perché influenza l'ordine degli eventi. `comparison.json`, `comparison.csv` e
`comparison.html` mostrano accuracy, F1, AUC, efficienza, conteggi e stato della
stima per entrambe le viste. Il confronto non sceglie automaticamente un modello
o iperparametri e rifiuta output già popolati.

Verifiche effettivamente eseguite per il passo 3: **84 test passati** con
`python -m pytest tests/ -q`, inclusi pareggi degli score, classi mancanti,
statistica insufficiente, shard limitati/protetti, rivalutazione e rifiuto di
confronti con eventi o impostazioni differenti. I warning sono deprecazioni
Matplotlib/Pillow nella generazione dei PDF.

È stato eseguito anche uno smoke CLI separato su **20 eventi sintetici per
classe**, con tutte le collections e l'architettura `foundation_tiny` del
riferimento, un'epoca CPU per vista: ispezione, due training, due rivalutazioni
e confronto. Gli output sono sotto `outputs/perceiver/supervised_smoke/`, con
config usato in `config.yaml` e confronto in `comparison/comparison.html`.
I due run hanno gli stessi pesi iniziali e 24/8/8 eventi complessivi per
train/validation/test. L'efficienza al target 1% è correttamente non stimabile
con soli quattro background nel test. I nomi ttbar/W+jets dello smoke sono
etichette di fixture sintetiche: quelle metriche non misurano prestazioni
fisiche. **Il training sul pilot reale non è stato avviato**, né sono stati
eseguiti training su GPU o EOS in questo passo.

## Pretraining con masking: encoder trasferibile, FullReco e L1T separati

Il passo 4 aggiunge **`scripts/run_pretraining.py`**, che riusa reader, partizioni,
collation, device e `FoundationEncoder` del classificatore. Non scarica dati,
non ricampiona gli eventi e non esegue il training supervisionato. I comandi
precedenti restano funzionanti. Non sono implementati allineamento fra viste,
batch accoppiati. Il benchmark downstream scratch/linear probe/fine-tuning è
descritto nella sezione successiva.

```text
partitions.json + Parquet nested → solo split train / validation
  → trasformazioni del reader + validità originale per feature
  → masking → ObjectTokenizer (una volta) → Perceiver → embedding evento
             └─ token corrotto dell'oggetto + embedding evento
                  → piccolo decoder della collection → feature ricostruite
  → Huber sui soli bersagli nascosti → checkpoint.pt + encoder.pt
```

### Preparazione, configurazione e ispezione

Completare la preparazione del pilot e la creazione delle partizioni documentate
sopra. I file attesi sono i Parquet nested dei due processi e
`data/processed/collide_pilot/partitions.json`. Gli stessi eventi e split usati dal
riferimento supervisionato vanno mantenuti: **non rigenerare le partizioni** per
una vista o per il pretraining. Il pilot HF rimane un campione da file selezionati,
non un campione uniforme dell'intero repository.

La configurazione comune **`configs/runs/collide_pretraining.yaml`** rende
eseguibili entrambe le viste: cambiare `--view` e `--output-dir` nei comandi sotto.
Ogni run salva il proprio `resolved_config.yaml`. Sono mantenuti architettura,
feature, trasformazioni e limiti di `configs/models/foundation_tiny.yaml`; i
parametri aggiunti sono gli indicatori di masking e i decoder. Default: seed
modello/ordine 42, 3 epoche, batch 16, AdamW con learning rate 0.001. Questi sono
parametri iniziali, non un protocollo scientifico già ottimizzato.

Dalla radice del repository, con venv attiva su macOS/Linux/Windows/HPC:

```text
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --stage inspect --view FullReco --output-dir outputs/perceiver/pretraining_fullreco
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --stage inspect --view L1T --output-dir outputs/perceiver/pretraining_l1t
```

`inspect` verifica il binding del manifest e gli schemi, percorre il training per
stimare le costanti di riferimento e la validation per contare i bersagli
mascherati e calcolare la loss delle costanti. Non aggiorna pesi e non esporta
checkpoint. Questa ispezione legge tutti gli eventi train/validation selezionati,
quindi non è necessariamente rapida su EOS. `train` può partire senza un precedente
`inspect` e riutilizzarne la directory finché non contiene artefatti di training.

Per file locali/EOS già leggibili configurare `sources.small.processes` con
mapping espliciti, oppure usare `--mode eos --data-root /percorso/montato`
e `--process-name NOME` ripetuto. Sono supportati anche `--process "NOME=PATH"`,
`--partition-manifest PATH`. Il pretraining usa l'intero split train già salvato;
non accetta opzioni CLI di campionamento. Sono riutilizzabili anche partizioni
create in precedenza con un cap. Con un manifest indicato non viene aggiunto il
default small di 128 eventi; lasciare `sources.<mode>.max_events_per_class: null`
per riusare le appartenenze salvate. Identità e contenuti devono coincidere anche dopo una rilocazione.
Il runner non monta EOS, non usa `root://` e non invia job allo scheduler.

### Cosa viene nascosto e come si calcola la loss

| Opzione YAML `pretraining` | Default e significato |
| --- | --- |
| `probability` | `0.15`, probabilità indipendente per bersaglio idoneo, nell'intervallo `(0,1]` |
| `seed` | `12345`, seed delle maschere, distinto dal `seed` principale |
| `targets` | `log1p_PT` in PUPPIPart, JetPuppiAK4, Electron, MuonTight, PhotonTight; anche `log1p_Mass` in JetPuppiAK4 |
| `huber_delta` | `1.0`, soglia della Huber nelle unità delle feature trasformate |
| `decoder_hidden_dim` | `64`, larghezza del decoder `Linear → GELU → Linear` per collection |
| `collection_weights` | `{}`, peso 1 per collection; chiavi come `JetPuppiAK4` |
| `feature_weights` | `{}`, peso 1 per feature; chiavi come `JetPuppiAK4/log1p_Mass` |

`targets: null` seleziona automaticamente PT e massa jet nelle collections
abilitate; il file distribuito li elenca esplicitamente. Si può restringere
l'elenco, ma questo passo rifiuta nuovi tipi di bersaglio. Se si disabilita una
collection nel modello, rimuoverla anche da `targets` oppure usare `null`.
PUPPIMET e le feature non elencate rimangono visibili. Non vengono aggiunte
collections o nuove feature fisiche.

I pesi devono essere positivi e finiti. Esempio:

```yaml
pretraining:
  probability: 0.15
  seed: 12345
  huber_delta: 1.0
  decoder_hidden_dim: 64
  targets: null
  collection_weights: {PUPPIPart: 1.0, JetPuppiAK4: 2.0}
  feature_weights: {JetPuppiAK4/log1p_Mass: 2.0}
```

Il reader conserva `feature_valid[B,N,F]`: un bersaglio è idoneo solo se presente,
finito e, per PT/Mass, non negativo prima delle trasformazioni. Valori opzionali
mancanti, nulli, NaN/inf e valori negativi portati a zero sono esclusi. Un vero
zero è valido. I valori superiori a `value_clip` restano bersagli validi dopo il
clipping già previsto dal reader. Ordinamento, troncamento e padding preservano
la validità e gli indici originali degli oggetti.

La preparazione crea un nuovo batch senza modificare l'originale. Il valore
nascosto diventa zero e `feature_mask[B,N,F]` attiva un embedding apprendibile
specifico per collection/feature. È distinto da un vero zero; il padding ha
maschera oggetto falsa, indicatori falsi e token zero. Gli indicatori passano
attraverso collation e trasferimento al device. Il decoder riceve soltanto il
token corrotto e l'embedding globale, mai i valori originali dei bersagli.
Le etichette di processo non entrano nella loss.

La Huber viene mediata prima sugli oggetti mascherati di ciascuna feature, poi
fra le feature della collection, infine fra le collections, normalizzando i pesi
in ciascuno dei due livelli. Le feature senza bersagli nel batch sono escluse
dalle medie. Gli eventi vuoti non contribuiscono alla loss; un batch senza
bersagli nascosti salta backward e optimizer, incluso il weight decay. Un'intera
epoca senza bersagli, oppure una validation senza bersagli, causa un errore
esplicito: aumentare il campione o la probabilità. Non viene forzato un bersaglio
per ogni evento.

Le maschere di training dipendono da identità evento, seed, collection ed epoca.
Quelle di validation usano un dominio di seed distinto e rimangono fisse:
ordine dei batch, padding ed epoca non cambiano la maschera di un evento. La
valutazione aggrega somme e conteggi per feature sull'intero split, evitando di
pesare diversamente i batch incompleti.

### Eseguire i due training e leggere il confronto con la costante

I seguenti comandi avviano il pilot **solo quando eseguiti dall'utente**:

```text
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --stage train --view FullReco --output-dir outputs/perceiver/pretraining_fullreco
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --stage train --view L1T --output-dir outputs/perceiver/pretraining_l1t
```

Per CPU aggiungere `--device cpu`; per un nodo CUDA già allocato `--device cuda:0`.
`--epochs`, `--batch-size`, `--num-workers`, `--seed` e `--model-config` sovrascrivono
le opzioni corrispondenti. Learning rate, clipping, weight decay, thread CPU,
limiti degli oggetti e opzioni del masking si configurano nello YAML. Iniziare
con `--num-workers 0`; gli oggetti sono letti e ricostruiti un batch alla volta.

Il training usa esclusivamente `purpose="pretraining"` sullo split train; la
validation usa `purpose="checkpoint_selection"`. Non viene costruito un loader
per il test, né calcolata una sua loss. Le verifiche di integrità leggono i file
sorgenti e i manifest possono contenere le appartenenze test: ciò non usa quegli
eventi per ottimizzazione, costanti o selezione del checkpoint.

`metrics.json` e `history.json` riportano Huber, conteggi mascherati per feature,
eventi vuoti, batch saltati e passi dell'optimizer. La minima loss di validation
seleziona l'encoder. `validation.training_constant` valuta, sugli **stessi bersagli
mascherati**, una predizione costante per feature: la media aritmetica delle
feature trasformate valide stimata **soltanto sul train**, prima del training.
`constant_baseline` salva stime e conteggi; non si conservano gli oggetti di tutti
gli eventi in memoria. Se manca una stima train per un bersaglio incontrato in
validation, il run segnala l'incompatibilità invece di stimarla dalla validation.

`improvement_over_constant = loss_costante - loss_modello`: positivo significa
loss inferiore alla costante. La media è un riferimento semplice, non il miglior
estimatore costante possibile per una Huber. Un piccolo smoke può restare peggiore
della costante: non è un risultato scientifico di transfer. Non viene valutato
il test downstream e non viene generato un report ROC per questo task.

### DDP opzionale: pretraining e classificazione/downstream

I YAML di pretraining e classificazione accettano la stessa sezione top-level. Ometterla mantiene
il training single-process e la compatibilità con i checkpoint precedenti:

```yaml
distributed:
  enabled: false
  backend: auto                 # CPU: Gloo; CUDA: NCCL
  max_discard_fraction: 0.10     # frazione massima di eventi train scartati per epoca
```

Per abilitare DDP, impostare `enabled: true` nel proprio YAML del run,
mantenendo sorgente, manifest delle partizioni, vista e impostazioni scientifiche.
`training.batch_size` e `training.num_workers` sono **per rank**. Il batch globale
è la somma dei batch locali; non vengono aggiunti eventi per completarlo.
`training.cpu_threads` è anch'esso per processo: dimensionare l'allocazione CPU
considerando rank e worker. Tutti i rank devono vedere gli stessi dati e output.

Esempi su un nodo con due GPU allocate (configurazione con DDP abilitato):

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml \
  --stage inspect --device cuda --view FullReco --output-dir outputs/pretraining_ddp_fullreco

python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml \
  --stage train --device cuda --view FullReco --output-dir outputs/pretraining_ddp_fullreco

python -m torch.distributed.run --standalone --nproc-per-node=2 \
  scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml \
  --stage train --device cuda --view FullReco --output-dir outputs/pretraining_ddp_fullreco \
  --resume outputs/pretraining_ddp_fullreco/checkpoint.pt --epochs 20
```

Per L1T usare `--view L1T` e una directory distinta, ad esempio
`outputs/pretraining_ddp_l1t`. Per CPU sostituire `--device cuda` con `--device cpu`.
Se il rendezvous locale dipende da un hostname non risolvibile, sostituire
`--standalone` con `--nnodes=1 --master-addr=127.0.0.1 --master-port=29500`,
scegliendo una porta libera. Su Slurm eseguire un launcher torchrun per nodo,
con le GPU già allocate. `scripts/slurm/run.sbatch` legge `distributed.enabled`
dal YAML e seleziona automaticamente il percorso single-process o torchrun,
anche multi-nodo; gli elementi dell’array restano esperimenti indipendenti.

Il runtime controlla `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` e
`MASTER_PORT`; seleziona la GPU tramite `LOCAL_RANK`, senza cambiare
`CUDA_VISIBLE_DEVICES`. Un lancio multiprocesso con DDP disabilitato fallisce,
invece di creare trainer indipendenti sulla stessa directory. MPS distribuito
non è supportato. Le operazioni collettive hanno timeout di 120 secondi:
un errore locale di preparazione/lettura viene propagato ai peer; la perdita
di un processo richiede il rilancio del job, non un recupero elastico.

**Downstream.** Il medesimo runner supporta `scratch`, `linear_probe`, `finetune`
e il classificatore legacy. La cross-entropy locale viene pesata con
`world_size * eventi_locali / eventi_globali` prima del backward; loss di epoca e
confusion matrix sono aggregate globalmente. Accuracy, macro-F1 e metriche per
classe derivano dalla confusion matrix globale. In linear probe l'encoder resta
congelato e in `eval()`, anche quando il wrapper DDP entra in training. In
fine-tuning si sincronizzano encoder e testa. L'optimizer, il clipping, la testa,
le feature e la selezione sulla validation restano quelli del runner esistente.

`--max-train-events-downstream N` seleziona al massimo N eventi **per classe
nell'intero train**, prima di distribuirli fra rank e worker. Validation e test
non sono ridotti. Per confronti scratch/probe/fine-tuning mantenere uguali world
size, batch per rank, worker, cap, seed e protocollo. Il comparatore verifica
anche i metadati distribuiti: un batch per rank uguale non implica lo stesso
batch globale se cambia il numero di rank.

Dopo il training, solo il rank zero valuta il checkpoint migliore sull'intera
validation e sull'intero test, senza sharding. Il gruppo viene prima chiuso,
quindi i peer non attendono collettive durante scoring e plotting. Sono conservati
score Parquet, ID, ROC, report, checkpoint e comandi di confronto. Non usare il
test finale per scegliere il numero di epoche o altri iperparametri.
`training_observed` e `history[*].distributed_counts` descrivono gli eventi
train effettivamente elaborati e quelli omessi; i conteggi finali validation/test
sono verificati contro i manifest completi.

Per classificazione il best `checkpoint.pt` mantiene formato legacy 1 o downstream
2; il resume usa `last_checkpoint.pt` versione 1, con metadati DDP e RNG per rank.
Per pretraining il resume resta `checkpoint.pt` versione 1. Non scambiare i due
file. In entrambi i casi `--epochs` è l'orizzonte totale e la ripresa richiede lo
stesso world size, sharding, batch, worker e protocollo. L'encoder del fine-tuning
riparte dai pesi downstream salvati, non dall'export pretrained originale.

**Sharding e code.** `StreamingDataset` conserva il percorso single-process.
Con W rank, per ogni processo fisico di M righe il rank r possiede
`[floor(M*r/W), floor(M*(r+1)/W))`, suddiviso ulteriormente fra i worker.
Si leggono i row group sovrapposti e si intersecano le righe con lo split prima
della conversione in oggetti. ID, provenienza, feature e manifest restano invariati;
la selezione dei target resta deterministica per ID ed epoca.

Il training procede soltanto quando **ogni rank ha un batch**. Al primo stream
esaurito tutti si fermano: le code vengono lette solo per contarle, senza forward,
loss o aggiornamenti. Nessun evento viene duplicato. `discarded_events`,
`discarded_batches`, `discard_fraction` e `per_rank` sono registrati nella history.
Se la frazione globale scartata supera `max_discard_fraction` (default 10%),
l'epoca fallisce e non viene salvata: ridurre batch size/worker/rank o rivedere
esplicitamente la tolleranza. Le code non sono un campione uniforme e possono
alterare la composizione dei dati effettivamente allenati; controllare i conteggi
prima di interpretare un risultato. La validation e la stima della costante
usano tutti gli eventi dei rispettivi split, senza questa policy di scarto.

**Semantica numerica.** Per ogni feature f si sommano globalmente i target
mascherati validi N_f. Ogni rank costruisce il proprio contributo differenziabile
come `W * somma_Huber_locale_f / N_f`; si applicano poi gli stessi pesi e le stesse
medie per feature e collection del task originale. La media automatica dei
gradienti DDP restituisce quindi il gradiente della loss sul batch globale,
anche con conteggi locali differenti. Un rank senza target partecipa al backward
con contributo zero; se nessun rank ha target, tutti saltano il passo. I decoder
senza target globali non ricevono aggiornamenti AdamW, nemmeno weight decay.
Questa scelta segue la semantica di
[PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.7/generated/torch.nn.parallel.DistributedDataParallel.html).

Le metriche train/validation vengono ricostruite da somme Huber e conteggi globali,
mai da medie non pesate delle loss locali. I conteggi eventi, batch, eventi vuoti
e batch saltati sono somme fra rank; `optimizer_steps` conta gli aggiornamenti
sincronizzati, non la loro molteplicità fra rank. `batches_without_targets` include
i batch locali senza target che hanno comunque partecipato a un passo globale.
La validation usa il modello senza wrapper e aggrega solo alla fine, così sono
ammesse lunghezze locali diverse. Il test downstream non viene mai iterato.

**Output e resume.** Solo rank zero scrive checkpoint, encoder, JSON/YAML,
statistiche temporali e report. Le statistiche computazionali descrivono il
processo rank zero, non il consumo CPU/GPU sommato dell'intero job. Il report
finale viene generato dopo aver chiuso il gruppo e usa la validation completa.
`checkpoint.pt` mantiene versione 1 e pesi senza prefisso `module.`; aggiunge
`distributed` e `rng_by_rank` (Python, NumPy, Torch, GPU locale e generatori dei
loader). `encoder.pt` mantiene il contratto di trasferimento esistente.

La ripresa avviene dall'ultima epoca completata; un'interruzione durante un'epoca
richiede di rieseguirla. `--epochs` resta il totale desiderato. World size,
backend/device, batch size, worker, dati, partizioni, masking e protocollo devono
restare invariati; è consentito estendere le epoche e cambiare le opzioni del report.
Non è consentito convertire un checkpoint single-process in un resume DDP o
viceversa. I worker vengono ricreati per epoca e lo shuffle usa epoca/rank/worker;
si ripristinano i generatori dei loader. La riproducibilità è verificata al confine
d'epoca su CPU/Gloo; non si promette identità bit a bit cambiando hardware,
versione PyTorch o kernel CUDA. La baseline single-process resta invariata.

Test mirati, senza pilot scientifici o dataset reali:

```bash
python3 -m pytest tests/test_distributed.py -q
python3 -m pytest tests/test_masked_pretraining.py -q
```

Verifica di questo passo: **27 test mirati passati in 27,76 s**, su dati sintetici,
con due rank CPU/Gloo, confronto dei gradienti con batch globale (dropout spento),
rank senza target, code disuguali, interruzione/resume, scritture/report rank zero,
regressioni single-process e sharding con worker. Comando effettivamente eseguito:

```bash
python3 -m pytest tests/test_distributed.py \
  tests/test_masked_pretraining.py::test_tiny_training_resume_constant_train_only_and_no_test_access \
  tests/test_masked_pretraining.py::test_pretraining_cli_inspect_and_configuration \
  tests/test_streaming_collide.py::test_distributed_single_row_group_spawn_workers_and_shared_views -q
```

Suite completa non eseguita in questo passo; CUDA/NCCL e cluster non verificati.
Warning residui: deprecazioni Matplotlib/Pillow. Ogni esecuzione distribuita e ogni
resume vanno avviati con un nuovo launcher torchrun, senza reinizializzare gruppi
in sequenza nello stesso processo Python.

### Preset Perceiver Large

`configs/models/foundation_large.yaml` usa embedding/output 512, 64 latenti,
8 teste, 4 blocchi latenti e FF multiplier 4. Collections, feature e limiti degli
oggetti sono identici al preset Tiny. `model.name: foundation_tiny` resta il nome
della famiglia registrata: **large è un preset di dimensioni**, non una nuova
classe o un nuovo formato di checkpoint. Per trasferire l'encoder, scegliere lo
stesso preset anche nel downstream; i controlli del contratto restano rigorosi.

Conteggi esatti con tutte le collections del preset, indicatori di masking e
`pretraining.decoder_hidden_dim: 64` (default), uguali per FullReco e L1T:

| Componente | Parametri |
| --- | ---: |
| ObjectTokenizer + Perceiver (encoder trasferibile) | 16.094.208 |
| Decoder di ricostruzione per collection | 328.390 |
| Totale masked pretraining | 16.422.598 |
| Testa downstream lineare binaria | 1.026 |
| Totale downstream con encoder trasferibile | 16.095.234 |
| Allenabili nel linear probe binario | 1.026 |

Modificare collections o dimensione del decoder cambia questi conteggi. DDP
replica il modello su ogni GPU: non divide la memoria del modello fra GPU.
Usare `--model-config configs/models/foundation_large.yaml` con entrambi i runner
oppure impostare `model_config: ../models/foundation_large.yaml` nel YAML del run.
Non è stata misurata la memoria/velocità del preset su GPU reali.

### Checkpoint, ripresa e caricamento nel classificatore

Ogni directory contiene:

- `checkpoint.pt`: stato dell'ultima epoca completata, encoder e decoder,
  optimizer, RNG, generatori dei loader, epoca, history, migliore encoder,
  **migliore modello completo** (encoder + decoder della stessa epoca),
  configurazione, contratto e fingerprint dei manifest;
- `encoder.pt`: **solo tokenizer e Perceiver della migliore epoca di validation**,
  insieme a contratto e provenienza; nessun decoder o classification head;
- `resolved_config.yaml`, `partitions.json`, `dataset_manifest.json`,
  `preflight.json`, `history.json`, `metrics.json`.

I due checkpoint trasferibili sono
`outputs/perceiver/pretraining_fullreco/encoder.pt` e
`outputs/perceiver/pretraining_l1t/encoder.pt`: sono encoder distinti, ciascuno
addestrato su una vista. I checkpoint hanno tipo e versione espliciti (`1`).
Registrano architettura, ordine/significato delle feature, trasformazioni,
collections, limiti, unità, vista e riferimenti/hash dei manifest.

Una directory già allenata è protetta da sovrascritture. Per riprendere
**dall'ultima epoca completata**, specificare il suo `checkpoint.pt` e la stessa
directory/configurazione. `--epochs` è il numero totale, non le epoche aggiuntive:

```text
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --view FullReco --output-dir outputs/perceiver/pretraining_fullreco --resume outputs/perceiver/pretraining_fullreco/checkpoint.pt --epochs 6
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --view L1T --output-dir outputs/perceiver/pretraining_l1t --resume outputs/perceiver/pretraining_l1t/checkpoint.pt --epochs 6
```

La ripresa ammette variazioni di orizzonte epoche, device e opzioni diagnostiche
`reporting` (che non entrano nel protocollo di ottimizzazione); non permette
cambi di batch size, maschere, reader, partizioni o dati. Non riprende a metà
batch/epoca. La riproducibilità esatta è verificata su CPU nello stesso ambiente;
cambiare hardware o versioni delle librerie non garantisce gli stessi bit.
La rilocazione dei dati può essere verificata per un nuovo binding/run, ma la
ripresa richiede lo stesso binding salvato. L'export `encoder.pt` è caricabile
indipendentemente dalla posizione dei Parquet.

Esempio Python di trasferimento con testa nuova, senza avviare fine-tuning:

```python
from flowyforge.model_plugins.foundation_encoder import (
    EventClassificationModel, encoder_contract, load_encoder,
)
from flowyforge.training.pretraining_run import load_pretraining_config

config = load_pretraining_config("configs/runs/collide_pretraining.yaml", {"view": "FullReco"})
expected = encoder_contract(config["model"], config["data"])
encoder = load_encoder("outputs/perceiver/pretraining_fullreco/encoder.pt", expected_contract=expected).eval()
classifier = EventClassificationModel.from_encoder_checkpoint(
    "outputs/perceiver/pretraining_fullreco/encoder.pt", num_classes=2,
    expected_contract=expected,
).eval()
# Con un EventBatch prodotto dal reader configurato allo stesso modo:
# embedding = encoder.encode(batch)
# logits = classifier(batch)
```

`load_encoder` ricostruisce l'architettura dal contratto e usa `strict=True` per
chiavi e dimensioni dei pesi. Passare `expected_contract` controlla anche il
contratto desiderato dal downstream, inclusa la vista: non basta che le dimensioni
coincidano. `forward_features(batch)` restituisce embedding, token, intervalli
per collection e metadati evento/oggetto, tokenizzando una sola volta. Gli indici
`object_indices` nei metadati risalgono alle posizioni originali prima di sort e
troncamento. `encode(batch)` conserva l'interfaccia precedente.

La configurazione del riferimento supervisionato del passo 3 continua a
inizializzare da zero. Il workflow downstream descritto sotto attiva esplicitamente
il caricamento dell'encoder, senza modificare il riferimento precedente.

### Report scientifico del masked pretraining

Ogni esecuzione completata di `run_pretraining.py --stage train`, incluso il
resume, genera automaticamente **`RUN_DIR/pretraining_report/pretraining_report.html`**.
Il modulo riutilizzabile è `flowyforge.analysis.pretraining_report`; non cambia
loss, maschere di training, optimizer, selezione o formato di `encoder.pt`.
Il report viene prodotto dopo il training, su CPU, con un modello separato in
`eval()` e `inference_mode()`, preservando RNG e numero di thread del chiamante.
`--stage inspect` continua a produrre solo il preflight: non ha un modello
allenato da diagnosticare. Un errore di reporting segnala un warning senza
invalidare il training già salvato; la CLI seguente consente di riprovare.

Per generare un report dagli output esistenti, dalla radice con la venv attiva
su Linux/macOS/Windows/HPC (nessun browser o display necessario sul nodo):

```text
python scripts/report_pretraining.py --run-dir outputs/perceiver/pretraining_fullreco --max-events 512
python scripts/report_pretraining.py --run-dir outputs/perceiver/pretraining_l1t --max-events 512
```

Se il report automatico esiste già, aggiungere **`--overwrite`**, oppure scegliere
una nuova directory, ad esempio `--output-dir outputs/perceiver/diagnostics_fullreco`.
La sovrascrittura è ammessa solo in una directory identificata come report;
non elimina checkpoint, dati o altri output. L'aggiornamento automatico al termine
del resume sostituisce i file del report. I file eventualmente rimasti da un
report precedente non sono elencati nell'HTML corrente: usare il suo indice.
Aprire l'HTML localmente, oppure copiare **l'intera cartella** dal cluster per
conservare figure e collegamenti.

Le impostazioni di default sono nella sezione `reporting` dello YAML comune a
FullReco/L1T. Le opzioni CLI sovrascrivono quelle salvate nel run **soltanto per
quel report**, senza riscrivere la configurazione di training:

| YAML `reporting` | CLI report | Default e significato |
| --- | --- | --- |
| `inference` | `--history-only` la disabilita | `true`; `false` genera solo curve e conteggi storici, senza leggere checkpoint o dati |
| `max_events` | `--max-events N` | `512`; massimo numero di eventi validation, non di oggetti/target; intero positivo |
| `batch_size` | `--batch-size N` | `16`; batch di inferenza CPU, worker 0, indipendente dal batch di training |
| `seed` | `--seed N` | `2718`; seed della selezione del sottocampione, distinto dal seed delle maschere salvato nel task |
| `bins` | `--bins N` | `24`; almeno 2, per istogrammi e curve di bias/risoluzione |
| `min_bin_count` | `--min-bin-count N` | `20`; almeno 2 target validi per stimare bias e deviazione standard in un bin |

Esempi di report più ampio e di consultazione senza sorgenti accessibili:

```text
python scripts/report_pretraining.py --run-dir outputs/perceiver/pretraining_fullreco --max-events 2000 --batch-size 8 --bins 20 --min-bin-count 30 --output-dir outputs/perceiver/diagnostics_fullreco_2000
python scripts/report_pretraining.py --run-dir outputs/perceiver/pretraining_l1t --history-only --output-dir outputs/perceiver/diagnostics_l1t_history
```

La selezione prende i primi `max_events` ID ordinati per
`SHA256(report-v1|seed|event_id)` nello **split validation** delle partizioni
salvate. Non dipende dalla vista, dalle etichette, dall'ordine dei batch o dai
valori fisici. Include tutti gli eventi se il cap supera la dimensione dello
split; non forza un bilanciamento fra processi. Le maschere riusano esattamente
`MaskedModelingTask.prepare_batch(validation=True)` e il seed originale del
pretraining: cambiare il seed del report cambia gli eventi scelti, non la
maschera di uno stesso evento. Il loader legge solo la validation selezionata
e usa il reader originale, inclusi clipping, troncamento e validità. Non legge
eventi test per inferenza; i controlli di integrità possono leggere byte di file
che contengono anche altre partizioni. Il campione eredita la selezione dei file
del pilot: **non è un campione uniforme dell'intero COLLIDE**.

Il report contiene:

- **Loss vs epoca:** Huber train/validation, con la costante stimata sul training
  e valutata sugli stessi target della validation. La loss train usa maschere
  variabili e pesi aggiornati durante l'epoca; non è direttamente equivalente
  a una valutazione finale train in `eval()`.
- **Heatmap per collection/feature:** `(Huber_costante − Huber_modello) /
  Huber_costante` sulla validation per ogni epoca. Positivo indica miglioramento;
  costante zero, valore mancante o nessun target danno una cella non disponibile.
  Questa quantità relativa è distinta dal miglioramento assoluto in `metrics.json`.
- **Conteggi:** target mascherati per feature/epoca, eventi vuoti, batch saltati e
  passi optimizer nei CSV. Il report conta separatamente i batch del sottocampione
  senza target mascherati: dipendono dal batch size di inferenza.
- **Ricostruzione:** istogrammi 2D predicted/true e distribuzioni true/predicted/
  baseline per ogni feature con target disponibili. Tutti usano soltanto valori
  effettivamente mascherati e originariamente validi; non includono padding.
- **Bias e risoluzione vs true PT/massa jet:** media del residuo `predicted − true`
  e deviazione standard campionaria del residuo (denominatore `N−1`), sia in GeV
  sia relativa dividendo per `true > 0`, anche per la baseline. I bin in true
  sono uniformi in `log1p(true_GeV)`. Un vero zero rimane nella diagnostica
  assoluta, ma non in quella relativa. Bin vuoti o sotto `min_bin_count` hanno
  statistiche `null`/celle CSV vuote; la soglia non è un intervallo di confidenza.
- **Embedding:** spettro della covarianza centrata, media e varianza per dimensione,
  varianza totale e rango effettivo entropico. Si usa l'encoder selezionato su input
  **non mascherati**, escludendo eventi vuoti o embedding non finiti dalla covarianza.
  Il rango massimo è `min(N−1, dimensione)`; un campione piccolo non dimostra
  collasso. Con meno di due eventi idonei la stima è esplicitamente indisponibile.

I pannelli e le colonne separano `*_transformed` da `*_GeV`. I valori fisici sono
`expm1(log1p_PT/Mass)` dopo conversione e clipping del reader: non recuperano i
valori originari prima del clipping. La baseline fisica è `expm1(media log1p sul
train)`, non la media dei PT/massa fisici e neppure l'ottimo costante della Huber.
Predizioni negative non vengono corrette artificialmente; sono conteggiate.
NaN/inf e overflow dell'inversa sono salvati come null ed esclusi dai relativi
istogrammi, con conteggi espliciti. Target della stessa particella/evento possono
essere correlati: i conteggi dei bin non sono numeri di eventi indipendenti.
Le loss del sottocampione possono differire dalla validation completa registrata
nelle curve; il report non modifica la scelta del checkpoint.

```text
RUN_DIR/pretraining_report/
  pretraining_report.html          # figure, metriche, limiti, configurazione, link
  report.json                     # fingerprint, epoca, campionamento, conteggi/stati
  resolved_config.yaml
  history.csv                     # loss, target totali, batch/eventi/optimizer
  feature_history.csv             # Huber, baseline e miglioramento per feature/epoca
  sample_events.csv               # ID di tutti gli eventi inferiti, anche vuoti
  predictions.parquet             # solo target mascherati: ID, vista, split, epoca,
                                  # collection/feature, indice originale e slot oggetto,
                                  # true/predicted/baseline trasformati e in GeV
  embeddings.parquet              # ID, split, empty, embedding non mascherato
  histograms.csv
  bias_resolution.csv
  embedding_spectrum.csv
  embedding_variance.csv
  *.png / *.pdf                   # loss, heatmap, conteggi, ricostruzioni, embedding
```

Gli artefatti di inferenza non vengono creati nei report solo storici; i CSV dello
spettro richiedono almeno due embedding idonei. Le predizioni vengono scritte
per batch in Parquet e rilette in blocchi per istogrammi e statistiche; non si
accumulano gli oggetti dell'intero campione. La covarianza richiede memoria
`O(dimensione_embedding²)`. I manifest originali e i loro ID scalari restano in
memoria come nel runner. Dimensioni di batch/reader e limiti degli oggetti
controllano la memoria dei tensori. Per aumentare `max_events` non serve cambiare
codice; costo di inferenza e dimensione del Parquet aumentano con il campione.

**Compatibilità dei checkpoint:** il checkpoint v1 aggiunge i campi opzionali
`best_model_state_dict` e `best_model_epoch`, senza cambiare i campi legacy o
l'export trasferibile. Il report controlla epoca, contratto, history, fingerprint
dei manifest e uguaglianza esatta dell'encoder selezionato con `encoder.pt` se
presente. Per checkpoint precedenti può usare il modello completo finale solo
se `epoch == best_epoch` e i pesi encoder coincidono. Se la migliore epoca è
precedente e manca il suo decoder, genera un report storico con stato
`unavailable`: non inventa il decoder e non associa pesi di epoche diverse.
Il resume legacy resta supportato; il best completo viene salvato al successivo
miglioramento, oppure recuperato subito se l'ultima epoca era la migliore.
Incompatibilità o dati modificati generano un errore esplicito; per consultare
le sole curve con dati non più accessibili usare `--history-only`.

La riproducibilità riguarda identità e maschere esatte nello stesso protocollo;
le predizioni numeriche possono differire lievemente cambiando batch size o
versione di PyTorch. Nessuna di queste diagnostiche usa il test per tuning,
misura il transfer downstream o certifica prestazioni fisiche.

Verifica del report completata il **13 novembre 2026**: `python3 -m pytest tests/ -q`
ha passato **115 test**, inclusi smoke CPU con dati sintetici, selezione della
migliore epoca diversa dall'ultima, report automatico, checkpoint legacy,
predizioni riproducibili, invalidi/padding/zeri ed eventi vuoti. Rimangono warning
di deprecazione Matplotlib/Pillow nella generazione dei PDF. Sono stati generati
e controllati anche i report dei due smoke sintetici preesistenti:

```text
python scripts/report_pretraining.py --run-dir outputs/perceiver/pretraining_smoke/fullreco --max-events 8 --bins 8 --min-bin-count 2 --overwrite
python scripts/report_pretraining.py --run-dir outputs/perceiver/pretraining_smoke/l1t --max-events 8 --bins 8 --min-bin-count 2 --overwrite
```

In questi checkpoint legacy l'ultima epoca coincide con la migliore e consente
di verificare encoder/decoder. Gli HTML sono nelle rispettive sottodirectory
`pretraining_report/`. La soglia 2 è usata qui soltanto per esercitare i bin del
report su campioni minuscoli; non è una soglia scientifica consigliata.
Non è stato avviato il training del pilot reale, né sono state misurate
prestazioni fisiche o modificato il benchmark downstream in questo intervento.

### Smoke offline riproducibile

Per provare il percorso senza HF/EOS, preparare 20 eventi sintetici per processo
e un manifest separato. Queste directory devono essere nuove; in caso contrario
scegliere altri nomi:

```text
python scripts/make_tiny_parquet_sample.py --output-dir data/samples/pretraining_tiny --events-per-class 20 --files-per-class 1
python scripts/run_classification.py --config configs/runs/local.yaml --stage partitions --process background=data/samples/pretraining_tiny/background --process signal=data/samples/pretraining_tiny/signal --max-events-per-class 20 --partition-manifest data/samples/pretraining_tiny/partitions.json
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --process background=data/samples/pretraining_tiny/background --process signal=data/samples/pretraining_tiny/signal --partition-manifest data/samples/pretraining_tiny/partitions.json --view FullReco --epochs 1 --batch-size 8 --device cpu --output-dir outputs/perceiver/pretraining_tiny_fullreco
python scripts/run_pretraining.py --config configs/runs/collide_pretraining.yaml --process background=data/samples/pretraining_tiny/background --process signal=data/samples/pretraining_tiny/signal --partition-manifest data/samples/pretraining_tiny/partitions.json --view L1T --epochs 1 --batch-size 8 --device cpu --output-dir outputs/perceiver/pretraining_tiny_l1t
python -m pytest tests/test_masked_pretraining.py -q
python -m pytest tests/ -q
```

Verifiche effettivamente eseguite il **7 novembre 2026**: suite `pytest tests/`
con **92 test passati**, inclusi gli 8 test mirati in
`test_masked_pretraining.py`, su CPU. I test coprono validità
originale, padding, assenza di passaggio dei valori nascosti al decoder, singola
tokenizzazione, gradienti finiti verso tokenizer/Perceiver/decoder, maschere
validation riproducibili, trasferimento rigoroso e uguaglianza degli embedding
in eval. Il resume CPU coincide esattamente con un run continuo di due epoche.

Eseguiti inoltre due smoke CLI con **40 eventi sintetici**, stessi split
24 train / 8 validation / 8 test: una prima epoca per vista, più una seconda epoca
FullReco tramite resume. Il test è rimasto escluso. Gli artefatti locali sono in
`outputs/perceiver/pretraining_smoke/`: `config.yaml`, partizioni, directory
`fullreco/`, `l1t/` e `transfer_smoke.json`. Entrambi gli export producono embedding
identici a quelli selezionati in memoria e un forward finito con testa nuova.

| Smoke | Epoca selezionata | Huber validation | Costante da train |
| --- | ---: | ---: | ---: |
| FullReco | 2 | 0.834226 | 0.572626 |
| L1T | 1 | 2.139672 | 0.578392 |

Questi valori mostrano un controllo tecnico, con epoche diverse; entrambi i
modelli sono ancora peggiori della costante. Non è un confronto scientifico
tra viste o una misura di transfer. **Nessun pretraining sul pilot reale, su GPU
o su EOS è stato avviato.**

Per ripetere l'ispezione o continuare gli smoke già presenti, senza sovrascrivere
checkpoint, usare nuove directory per l'ispezione e un orizzonte più lungo per
il resume; ad esempio:

```text
python scripts/run_pretraining.py --config outputs/perceiver/pretraining_smoke/config.yaml --stage inspect --view FullReco --output-dir outputs/perceiver/pretraining_smoke/inspect_fullreco
python scripts/run_pretraining.py --config outputs/perceiver/pretraining_smoke/config.yaml --view FullReco --output-dir outputs/perceiver/pretraining_smoke/fullreco --resume outputs/perceiver/pretraining_smoke/fullreco/checkpoint.pt --epochs 3
```

## Downstream transfer: scratch, linear probe e fine-tuning

Il benchmark usa **lo stesso `scripts/run_classification.py`**, lo stesso reader,
la stessa loss cross-entropy, gli stessi split e lo stesso ciclo di training del
riferimento supervisionato. Il pretraining con masking resta separato.
`configs/runs/collide_supervised.yaml` non è modificato: senza una sezione
`downstream` o nuove opzioni CLI il runner mantiene encoder casuale e testa MLP
legacy, inclusa la lettura dei checkpoint versione 1.

Per un confronto controllato usare **`configs/runs/collide_downstream.yaml`**:
una configurazione comune per FullReco e L1T, selezionate con `--view`, e un
`resolved_config.yaml` distinto in ogni directory. Le impostazioni di modello,
feature, collections, limiti, optimizer e campionamento sono quelle del pilot.
Il task è ttbar semileptonico contro W+jets; **il segnale è
`tt0123j_5f_ckm_LO_MLM_semiLeptonic`**. Seed 42, 3 epoche, batch 16, AdamW
learning rate 0.001 sono un protocollo iniziale riproducibile, non un tuning.

| `downstream.mode` / `--downstream-mode` | Encoder | Testa | Parametri aggiornati |
| --- | --- | --- | --- |
| `scratch` | Inizializzato casualmente | `Linear(output_dim, 2)` nuova | Encoder e testa |
| `linear_probe` | Caricato da `encoder.pt`, congelato e sempre in eval | `Linear(output_dim, 2)` nuova | Solo testa |
| `finetune` | Caricato dallo stesso `encoder.pt` del probe | `Linear(output_dim, 2)` nuova | Encoder e testa |

**Tutte e tre le modalità del benchmark hanno una testa strettamente lineare**,
senza normalizzazione, attivazione o dropout nella testa. Lo stesso seed e la
stessa architettura producono gli stessi pesi iniziali della testa, verificati
anche dal comparatore. Nel linear probe `model.train()` lascia l'encoder in
`eval()` e `requires_grad=False`; il forward dell'encoder avviene senza autograd.
L'optimizer riceve solo i parametri allenabili. Non vengono memorizzati in RAM
gli embedding di tutti gli eventi.

Lo scratch del benchmark abilita la struttura di tokenizer usata dal pretraining,
compresi gli indicatori di masking, così le chiavi e le dimensioni coincidono con
le altre modalità. Non applica masking durante la classificazione. I parametri
degli indicatori sono presenti ma non partecipano al forward downstream quando
nessuna feature è nascosta; i conteggi allenabili indicano `requires_grad=True`.
Questo scratch è un riferimento nuovo con testa lineare: non sostituisce il
riferimento legacy con testa MLP e non va mescolato con esso nel comparatore.

### Prerequisiti e configurazione

Preparare il pilot e creare una sola volta
`data/processed/collide_pilot/partitions.json`, come documentato sopra.
Per probe e fine-tuning occorre completare il pretraining della vista scelta e
avere i due export:

```text
outputs/perceiver/pretraining_fullreco/encoder.pt
outputs/perceiver/pretraining_l1t/encoder.pt
```

I due export devono provenire dalle **stesse partizioni del downstream**. Il
caricamento usa `load_encoder`/`from_encoder_checkpoint` con controllo rigoroso
di chiavi, dimensioni, architettura, vista, ordine/significato delle feature,
collections, limiti, trasformazioni e unità. Verifica inoltre la provenienza
registrata: hash delle partizioni uguale, pretraining sul train, selezione sulla
validation e `test_used: false`. Non accetta un encoder L1T per un run FullReco,
né un encoder con provenance mancante o partizioni diverse.

Le nuove opzioni sono:

```yaml
downstream:
  mode: linear_probe
  encoder_checkpoint: outputs/perceiver/pretraining_fullreco/encoder.pt
```

`--downstream-mode` e `--encoder-checkpoint` prevalgono sullo YAML.
`encoder_checkpoint` è relativo alla directory di lavoro, come i dati e gli
output. In `scratch` deve essere `null`/omesso; nelle altre modalità è obbligatorio.
Il benchmark richiede `partition_manifest` ed `evaluation.signal_process` per
produrre score identificabili e tutte le metriche binarie. Le opzioni già
esistenti per sorgenti HF materializzate, Parquet locali/EOS, device, batch e
worker rimangono disponibili. Non vengono effettuati download o mount automatici.

### Ispezione e training FullReco

Dalla radice del repository, con la venv attiva, i comandi seguenti sono uguali
su macOS, Linux, Windows e HPC. Scegliere directory nuove per nuovi esperimenti;
un training già presente è protetto da sovrascritture. Per usare CPU aggiungere
`--device cpu`, per CUDA `--device cuda:0`. `inspect` non aggiorna pesi e può
precedere il training nella stessa directory.

```text
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage inspect --view FullReco --downstream-mode scratch --output-dir outputs/perceiver/downstream_fullreco_scratch
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage inspect --view FullReco --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --output-dir outputs/perceiver/downstream_fullreco_linear_probe
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage inspect --view FullReco --downstream-mode finetune --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --output-dir outputs/perceiver/downstream_fullreco_finetune

python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view FullReco --downstream-mode scratch --output-dir outputs/perceiver/downstream_fullreco_scratch
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view FullReco --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --output-dir outputs/perceiver/downstream_fullreco_linear_probe
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view FullReco --downstream-mode finetune --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --output-dir outputs/perceiver/downstream_fullreco_finetune
```

### Ispezione e training L1T

Riutilizzare le partizioni, ma scegliere l'encoder L1T e output distinti:

```text
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage inspect --view L1T --downstream-mode scratch --output-dir outputs/perceiver/downstream_l1t_scratch
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage inspect --view L1T --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/pretraining_l1t/encoder.pt --output-dir outputs/perceiver/downstream_l1t_linear_probe
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage inspect --view L1T --downstream-mode finetune --encoder-checkpoint outputs/perceiver/pretraining_l1t/encoder.pt --output-dir outputs/perceiver/downstream_l1t_finetune

python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view L1T --downstream-mode scratch --output-dir outputs/perceiver/downstream_l1t_scratch
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view L1T --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/pretraining_l1t/encoder.pt --output-dir outputs/perceiver/downstream_l1t_linear_probe
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view L1T --downstream-mode finetune --encoder-checkpoint outputs/perceiver/pretraining_l1t/encoder.pt --output-dir outputs/perceiver/downstream_l1t_finetune
```

Questi comandi avviano il pilot solo quando eseguiti dall'utente. `train` seleziona
sempre la minima validation loss; solo dopo carica il checkpoint scelto e produce
le metriche e gli score finali di validation/test. Il test non entra nella loss
di training né nella selezione. Non utilizzare i risultati del test per cambiare
epoche, learning rate, modalità, seed o checkpoint di pretraining.

### Valutazione e confronto dei tre esperimenti

`train` include già la valutazione. Per ripeterla con un batch/device diverso,
usare una nuova directory. La modalità e il contratto vengono letti dal
checkpoint: non passare `--view`, `--downstream-mode` o `--encoder-checkpoint`
a `evaluate`.

```text
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/downstream_fullreco_finetune/checkpoint.pt --device cpu --output-dir outputs/perceiver/downstream_fullreco_finetune_evaluation
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/downstream_l1t_linear_probe/checkpoint.pt --device cpu --output-dir outputs/perceiver/downstream_l1t_linear_probe_evaluation

python scripts/run_classification.py --stage compare-transfer --run-dir outputs/perceiver/downstream_fullreco_scratch --run-dir outputs/perceiver/downstream_fullreco_linear_probe --run-dir outputs/perceiver/downstream_fullreco_finetune --output-dir outputs/perceiver/transfer_comparison_fullreco
python scripts/run_classification.py --stage compare-transfer --run-dir outputs/perceiver/downstream_l1t_scratch --run-dir outputs/perceiver/downstream_l1t_linear_probe --run-dir outputs/perceiver/downstream_l1t_finetune --output-dir outputs/perceiver/transfer_comparison_l1t
```

`compare-transfer` richiede esattamente un run per modalità, tutti della **stessa
vista**. Accetta directory di training o di rivalutazione, purché il checkpoint
del classificatore sia ancora accessibile. Prima di scrivere output verifica:

- stessi ID evento e label in tutti gli split, binding coerente e hash delle
  partizioni identico; score validation/test coerenti con le appartenenze;
- stesso task, vista, contratto delle feature, architettura, seed, batch size,
  epoche, optimizer e relativo protocollo; stessa definizione di segnale e
  frazione di background accettato;
- testa lineare comune con identico fingerprint iniziale; stesso checkpoint
  preaddestrato e pesi iniziali dell'encoder per probe e fine-tuning;
- hash del checkpoint classificatore e degli shard score, metadati coerenti con
  i pesi salvati, conteggi dei parametri, encoder del probe invariato e scelta
  dell'epoca tramite minima loss di validation;
- ROC-AUC/efficienza ricalcolate dagli score persistiti.

Sono ammesse le differenze intenzionali nell'inizializzazione dell'encoder,
nel freezing e nel numero di parametri allenabili. Device, thread CPU e frequenza
di logging possono differire, ma i tempi sono confrontabili solo su risorse e
condizioni di I/O equivalenti. Il comparatore non sceglie un vincitore in base
al test. `--stage compare` conserva il precedente confronto fra FullReco e L1T
con inizializzazione casuale e non sostituisce `compare-transfer`.

### Output e interpretazione

Ogni run downstream salva gli artefatti del classificatore: configurazione
risolta, `partitions.json`, `dataset_manifest.json`, preflight, history,
`checkpoint.pt`, `metrics.json`, report HTML, CSV e figure. Gli score sono in
`scores/validation/` e `scores/test/`, in shard Parquet con `event_id`, label,
score del segnale e split.

I checkpoint downstream hanno **`format_version: 2`** e contengono encoder e
testa completi. La valutazione non ha bisogno dell'originale `encoder.pt`, pur
conservandone percorso, hash e provenienza. I checkpoint legacy versione 1 restano
caricabili per valutazione. Il resume supervisionato/downstream usa il nuovo
`last_checkpoint.pt`; il resume del pretraining mantiene la propria interfaccia.

In `metrics.json`, la sezione `downstream` registra modalità, freezing, origine
dell'encoder, fingerprint iniziali/selezionati e parametri totali/allenabili di
encoder e testa. `input_contract`, `training_protocol`, `checkpoint_sha256`,
`best_epoch` e `best_validation_loss` rendono esplicite le condizioni del run.
`performance` riporta durata aggregata del train, eventi processati su tutte le
epoche e throughput; ciascuno split valutato registra durata ed eventi/secondo.
Il tempo train include lettura/trasferimento dei batch e ottimizzazione, esclude
preflight, valutazione finale e report; il costo del pretraining non è incluso.

Il confronto salva `comparison.json`, `comparison.csv`, `comparison.html`,
`learning_curves.csv` e `plots/{roc_validation,roc_test,learning_curves}.{png,pdf}`.
L'HTML contiene le figure incorporate e si apre senza server. La tabella affianca
validation loss, best epoch, accuracy, macro-F1, ROC-AUC, efficienza del segnale,
conteggi, parametri e tempi.

Accuracy e macro-F1 usano la classe predetta; ROC-AUC misura l'ordinamento degli
score. L'efficienza è un punto della ROC empirica a FPR non superiore al target,
con score uguali accettati insieme. `insufficient_background_resolution` significa
**efficienza non stimabile**, non zero. Il target default è 1%, con almeno 10
background attesi al target: è un controllo di risoluzione, non un intervallo
di confidenza né una soglia di deployment calibrata sulla validation.

Un probe misura quanto la rappresentazione sia accessibile a una separazione
lineare; il fine-tuning misura l'adattamento supervisionato dell'intero encoder.
Il confronto a protocollo fisso non dimostra che ciascuna modalità sia ottimizzata.
Servono più seed, incertezze, controllo della rappresentatività del campione e
una procedura di tuning fissata sulla validation per conclusioni scientifiche.
Non sono introdotti pesi di luminosità/cross-section, deduplicazione fisica fra
sorgenti, Graph, MoE o allineamento fra viste.

### Riprendere il training di classificazione con `--resume`

Lo stesso runner supporta ora **legacy supervised (testa MLP), scratch, linear
probe e fine-tuning**. `--resume PATH` è ammesso solo con `--stage train`, nella
stessa directory di output. Non ricrea gli split e non reinizializza i pesi
allenati. `--epochs N` indica il **totale**: salvata l'epoca 8, `--epochs 20`
esegue le epoche **9–20**. Non è possibile ridurre l'orizzonte già configurato.

| Checkpoint di classificazione | Utilizzo |
| --- | --- |
| `checkpoint.pt` | Miglior modello secondo la minima loss di validation; encoder e testa completi. Rimane `format_version=1` per legacy, `2` per downstream. Usato da `evaluate`, `compare` e `compare-transfer` |
| `last_checkpoint.pt` | Stato dell'ultima epoca completata: pesi correnti, AdamW, RNG, generatori DataLoader, history, migliore epoca/loss, copia coerente del best, provenienza, contratto, configurazione e fingerprint. Tipo `flowyforge.classification_resume`, versione 1 |

I nuovi training salvano entrambi automaticamente. **I run prodotti dal vecchio
runner, con solo `checkpoint.pt`, non possono riprendere esattamente:** mancano
optimizer e RNG. Restano valutabili; non viene inventato uno stato di optimizer
né presentato un caricamento dei soli pesi come resume.

Esempi dalla radice con venv attiva su macOS/Linux/Windows/HPC. Presuppongono
training avviati con questa versione, stesse impostazioni YAML/CLI e stesso
ambiente. Per un linear probe FullReco già arrivato, ad esempio, a 8 epoche:

```text
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view FullReco --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --resume outputs/perceiver/downstream_fullreco_linear_probe/last_checkpoint.pt --epochs 20 --output-dir outputs/perceiver/downstream_fullreco_linear_probe
```

Per un fine-tuning L1T:

```text
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view L1T --downstream-mode finetune --encoder-checkpoint outputs/perceiver/pretraining_l1t/encoder.pt --resume outputs/perceiver/downstream_l1t_finetune/last_checkpoint.pt --epochs 20 --output-dir outputs/perceiver/downstream_l1t_finetune
```

Per scratch e riferimento legacy, mantenendo le rispettive teste:

```text
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --stage train --view FullReco --downstream-mode scratch --resume outputs/perceiver/downstream_fullreco_scratch/last_checkpoint.pt --epochs 20 --output-dir outputs/perceiver/downstream_fullreco_scratch
python scripts/run_classification.py --config configs/runs/collide_supervised.yaml --stage train --view L1T --resume outputs/perceiver/supervised_l1t/last_checkpoint.pt --epochs 20 --output-dir outputs/perceiver/supervised_l1t
```

Per le altre combinazioni scegliere la vista e la directory del run originale:
non si può riprendere FullReco come L1T. Ripetere gli eventuali override originali
(`--device cpu`, `--batch-size`, sorgenti, modello ecc.). La CLI accetta anche
`--resume RUN_DIR/checkpoint.pt` **come alias del fratello `last_checkpoint.pt`**:
se quest'ultimo manca, restituisce un errore. `--checkpoint` rimane invece
riservato alla valutazione.

Il resume verifica prima di modificare gli output: modalità/testa/freezing,
contratto delle feature e architettura, etichette, inventario, integrità dei dati
secondo la policy salvata (SHA256 in legacy/strict, metadati e identità in fast),
partizioni correnti e salvate, protocollo, integrità dello stato, history,
optimizer e RNG. È consentito cambiare solo il totale di epoche fra i parametri
del run; anche batch size, worker, seed, device, shuffle buffer e thread devono
rimanere invariati. Sono controllati device effettivo e versioni Python/NumPy/
PyTorch/piattaforma. Il resume richiede gli stessi percorsi/binding dei dati;
la rilocazione per `evaluate --data-root` rimane separata. Se una verifica fallisce
gli artefatti precedenti non vengono sostituiti.

Nel **linear probe**, l'encoder ripristinato rimane congelato e in eval anche
durante `model.train()`, e AdamW contiene solo i parametri allenabili della testa.
Il fingerprint dell'encoder è verificato dopo la ripresa e a ogni epoca.
Nel **fine-tuning**, i pesi ripartono dallo stato downstream dell'ultima epoca;
non vengono ricaricati dall'encoder di pretraining. La provenance originale
rimane registrata. Il file `encoder.pt` originale non è necessario per il
resume; se è ancora presente nello stesso percorso, il suo hash deve coincidere.

**Interruzioni:** si riparte dall'epoca successiva all'ultima completamente
salvata, dopo train e validation. Il lavoro di un'epoca interrotta viene rieseguito
per intero; non si salva la posizione a metà batch. Il salvataggio atomico di
`last_checkpoint.pt` precede la pubblicazione di best e history: la copia del best
al suo interno permette di recuperare un `checkpoint.pt` mancante o rimasto
all'epoca precedente. Checkpoint incompatibili/corrotti sono rifiutati.
Se l'interruzione è avvenuta nella valutazione finale, si può ripetere il comando
con lo stesso `--epochs` già raggiunto: vengono rigenerate soltanto valutazione
e presentazione, senza aggiornamenti di optimizer. Se nessuna epoca è stata
completata, non esiste ancora uno stato riprendibile.

Prima della ripresa gli score/report precedenti, anche parziali, sono conservati
in `RUN_DIR/resume_archive/run-*/`, insieme a copie dei checkpoint e manifest:
non vengono cancellati dataset né risultati precedenti. Al termine il runner
ricrea `scores/validation/`, `scores/test/`, `metrics.json` e `report.html` nella
struttura abituale, valutando **il best**, che può essere precedente al resume.
Lo stato in `last_checkpoint.pt` resta quello finale, anche quando è peggiore.
Le copie di modello/optimizer e gli archivi richiedono ulteriore spazio su disco.

`training_run` nei checkpoint, nelle metriche e nel report registra training
originale/resumed, epoca iniziale/finale dell'invocazione, totale completato,
epoche eseguite nell'invocazione, sorgente e SHA256 del resume, elenco delle
sessioni e limiti di riproducibilità. History e durata train aggregata continuano
invece dalla prima epoca; i tempi non comprendono il lavoro perso di un'epoca
interrotta. Il best mantiene i suoi pesi e la sua epoca, aggiornando i metadati
del protocollo all'orizzonte esteso. Per questo `compare-transfer` può confrontare
run continui e ripresi con lo stesso numero totale di epoche e gli stessi eventi.

La selezione continua a dipendere **solo dalla validation**. Il loader test viene
costruito dopo tutte le epoche richieste; non entra nello stato usato per allenare
o scegliere il best. Estendere un run già completato non deve essere una decisione
presa in base al suo precedente risultato sul test. Fissare il budget mediante
protocollo/validation, quindi usare il test per la valutazione finale.

La riproducibilità esatta di pesi, optimizer, RNG e metriche (esclusi tempi e
throughput) è verificata su **CPU, `num_workers=0`, stesso ambiente e hardware**.
Con worker attivi i processi vengono ricreati a ogni epoca; ripristiniamo i
generatori dei loader e `dataset.set_epoch(epoch)`, non i buffer prefetched di
un'epoca interrotta. Non si promette identità bit a bit con worker multipli,
CUDA/MPS, altro hardware o versioni differenti. Nessuna modifica a reader,
feature fisiche, split o cross-entropy è necessaria per il resume.

Verifiche del resume eseguite il **13 novembre 2026**: `python3 -m pytest tests/ -q`
→ **142 test passati**. I 27 nuovi casi usano Parquet sintetici e CPU: tutte e
quattro le modalità, confronto esatto 3 epoche continue contro 1 + resume a 3,
optimizer e RNG ripristinati, freezing, interruzione a metà epoca e fra le
scritture dei checkpoint, recupero della valutazione finale, file modificati,
stati corrotti/incompleti, CLI L1T e compatibilità dei report/comparatori.
Uno smoke con `num_workers=1` verifica il riavvio dei worker e i conteggi degli
split; non costituisce una garanzia di replay bit a bit con più worker.
Nessun training sul pilot reale né prova CUDA/MPS è stato avviato. Rimangono
warning di deprecazione Matplotlib/Pillow nella produzione dei PDF.

### Downstream con pochi eventi etichettati, senza ripetere il pretraining

`configs/runs/collide_downstream.yaml` espone `downstream.max_train_events: null`.
L'override `--max-train-events-downstream N` imposta un massimo di **N eventi di
training per classe**, solo nelle modalità `scratch`, `linear_probe`, `finetune`.
CLI prevale su YAML; `null`/opzione assente e CLI `0` usano tutto il training.
Sono accettati interi positivi; se una classe ha meno di N eventi train, li usa
tutti. Validation e test restano completi e non cambiano le partizioni.

La selezione viene calcolata una volta prima del training: per ogni processo si
ordinano gli ID train per SHA256 di `[seed, processo, event_id]` e si prendono i
primi N. L'ID risolve eventuali parità di hash; gli indici scelti vengono poi
riordinati per la lettura streaming. A parità di seed e partizioni, FullReco e
L1T scelgono gli stessi eventi; il sottoinsieme N=500 è incluso in N=1000.
Cambiano gli ordini di shuffle delle epoche, non gli eventi scelti. Il meccanismo
funziona anche con worker del DataLoader e materializza solo ID/indici.

Il reader riceve una copia degli indici del solo train. `partitions.json`, il suo
SHA256 e `dataset_manifest.json` conservano l'intero binding; il contratto e la
provenienza di `encoder.pt` restano quelli del pretraining completo. Non occorre
ricreare le partizioni o ripetere il pretraining. Il nuovo limite non è accettato
dal pretraining né dal supervised legacy con testa MLP. Il vecchio
`--max-events-per-class` è riservato a `run_classification.py --stage partitions`;
i cap YAML legacy/preparazione e i manifest precedentemente creati con cap restano
supportati. Con partizioni indicate, `small` non aggiunge il cap implicito 128.

Esempi FullReco, con campione/partizioni pilot e encoder già disponibili:

```bash
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --view FullReco --downstream-mode scratch --max-train-events-downstream 500 --output-dir outputs/perceiver/limited_fullreco_scratch
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --view FullReco --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --max-train-events-downstream 500 --output-dir outputs/perceiver/limited_fullreco_linear_probe
python scripts/run_classification.py --config configs/runs/collide_downstream.yaml --view FullReco --downstream-mode finetune --encoder-checkpoint outputs/perceiver/pretraining_fullreco/encoder.pt --max-train-events-downstream 500 --output-dir outputs/perceiver/limited_fullreco_finetune
```

Per l'ispezione aggiungere `--stage inspect`; per L1T cambiare `--view L1T`, usare
`pretraining_l1t/encoder.pt` e directory di output distinte. Per un altro campione
specificare `--mode eos --data-root ... --partition-manifest ...` in tutti i run.
Conservare medesimi seed, N e protocollo per il confronto. `evaluate` usa il
checkpoint salvato, quindi non accetta nuovi limiti di training.

La sezione `downstream_training` in `preflight.json`, `metrics.json` e nel best
checkpoint registra limite richiesto, conteggi per classe, seed, algoritmo e
`event_ids_sha256`. Il resume checkpoint la conserva negli `initial_metadata`
e nel best snapshot. I conteggi di training nelle metriche sono quelli realmente
selezionati, mentre i conteggi del manifest completo restano originali.
`--resume .../last_checkpoint.pt` richiede lo stesso N/seed/sottoinsieme; si può
aumentare solo l'orizzonte totale `--epochs`, come prima. Il confronto verifica
la selezione ricalcolata dal binding contro i metadati e rifiuta N, seed o digest
diversi. Vecchi checkpoint senza questi metadati sono interpretati come unlimited;
i formati checkpoint non cambiano.

```bash
python scripts/run_classification.py --stage compare-transfer --run-dir outputs/perceiver/limited_fullreco_scratch --run-dir outputs/perceiver/limited_fullreco_linear_probe --run-dir outputs/perceiver/limited_fullreco_finetune --output-dir outputs/perceiver/limited_fullreco_comparison

sbatch --partition=bare-metal-GPU --gres=gpu:1 \
  --array=0-1%2 --time=24:00:00 --mem=32G --job-name=ff-finetune-5k \
  scripts/slurm/run.sbatch \
  classification configs/runs/collide_downstream.yaml \
  outputs/terabit/finetune_5k cuda \
  --mode eos --data-root data/processed/collide_terabit \
  --partition-manifest data/processed/collide_terabit/partitions.json \
  --downstream-mode finetune --max-train-events-downstream 5000 \
  --encoder-checkpoint 'outputs/terabit/pretraining/{view}/encoder.pt'
```

N indica gli eventi **dopo** lo split: su un pilot da 5.000 eventi totali per
classe, N=5.000 usa tutto il train disponibile, non 5.000 eventi train. Un limite
uguale per classe può cambiare le proporzioni del training. Nessun peso fisico o
iperparametro viene modificato; il test resta escluso dalla scelta del checkpoint.

Verifica mirata del 30 novembre 2026: **56 test passati** su CPU e dati sintetici
(8 casi downstream selezionati e 48 regressioni Slurm, classificazione, resume e
pretraining). Verificati prefissi annidati, entrambe le viste, worker 0/1,
conteggi e identità di validation/test, resume, confronto e checkpoint unlimited
precedenti. Passati anche `bash -n scripts/slurm/run.sbatch`, parsing della
sintassi Python e help CLI. Non è stata eseguita la suite completa né usata
alcuna risorsa CNAF/GPU. Restano warning di deprecazione Matplotlib/Pillow.
Per ripetere gli 8 casi downstream:

```bash
python3 -m pytest tests/test_downstream_transfer.py -k 'subsampl or cli_modes or independently_valid_but_different_experiments' -q
```

### Report downstream standalone

Per rigenerare figure e tabelle dai run salvati, senza training, inferenza, GPU o
lettura dei Parquet COLLIDE:

```bash
python scripts/report_downstream.py --run-dir outputs/terabit/scratch/fullreco --output-dir outputs/terabit/scratch/fullreco_plot
python scripts/report_downstream.py --run-dir outputs/terabit/linear_probe/fullreco --output-dir outputs/terabit/linear_probe/fullreco_plot
python scripts/report_downstream.py --run-dir outputs/terabit/finetune/fullreco --output-dir outputs/terabit/finetune/fullreco_plot
```

Per L1T sostituire `fullreco` con `l1t` nei percorsi di ciascun comando. Modalità e
vista sono rilevate dalle metriche salvate. Senza `--output-dir` viene creata la
directory sorella `<run-dir>_plot`; il run originale resta intatto. `--overwrite`
è ammesso solo per artefatti censiti dal reporter e non modificati manualmente.

Output: `downstream_report.html` autonomo, `report.json` con metriche/provenienza,
`summary.csv`, tabelle CSV in `tables/` e figure PNG/PDF in `plots/`. Si riusano
learning curves, ROC, confusion matrix e metriche per classe già implementate.
Gli aggregati persistiti restano invariati; metriche mancanti e operating point
insufficienti rimangono indisponibili. Il training è misurato online, validation e
test finali sul checkpoint selezionato dalla validation. Softmax non calibrate,
eventi non pesati e un singolo seed limitano l'interpretazione scientifica.
Non vengono caricati score o checkpoint: nessuna nuova inferenza/diagnostica degli
oggetti e nessuna verifica indipendente dei fingerprint dichiarati dal training.

Il confronto mantiene il comando e i controlli scientifici esistenti:

```bash
python scripts/run_classification.py --stage compare-transfer --run-dir outputs/terabit/scratch/fullreco --run-dir outputs/terabit/linear_probe/fullreco --run-dir outputs/terabit/finetune/fullreco --output-dir outputs/terabit/comparison/fullreco
python scripts/run_classification.py --stage compare-transfer --run-dir outputs/terabit/scratch/l1t --run-dir outputs/terabit/linear_probe/l1t --run-dir outputs/terabit/finetune/l1t --output-dir outputs/terabit/comparison/l1t
```

Il confronto richiede gli artefatti originali, verifica eventi/split/contratti e
produce `comparison.html`, ROC comparative e learning curves. Vedere la
[procedura tecnica](docs/classification_run.md#report-downstream-standalone-senza-training-o-inferenza)
per input richiesti, tutti i comandi FullReco/L1T, sicurezza dell'overwrite e limiti.
Il precedente `--stage report` continua a funzionare come prima.

### Verifiche downstream effettivamente eseguite

Il 12 novembre 2026 sono stati eseguiti smoke CLI **solo su CPU e dati sintetici**,
in `outputs/perceiver/downstream_transfer_smoke_20261112/`. Il campione contiene
20 eventi per processo: 24 train, 8 validation e 8 test condivisi dalle due viste.
Il modello ridotto ha embedding/output 8, 2 latenti e un solo blocco Perceiver: non
è il pilot scientifico. Sono state eseguite una epoca di pretraining per vista,
due epoche per ciascuno dei sei run downstream, entrambi i confronti e una
rivalutazione FullReco fine-tuning con batch size 5.

Lo scratch e il fine-tuning hanno 2.426 parametri allenabili; il probe ne ha 18,
tutti nella testa. I fingerprint confermano encoder invariato nei due probe e
aggiornato nei fine-tuning. Questi controlli verificano la meccanica del transfer;
le metriche del toy sample non misurano prestazioni su ttbar/W+jets reali. Nessun
training sul pilot reale, GPU o EOS è stato avviato.

Aprire i report:

- `outputs/perceiver/downstream_transfer_smoke_20261112/comparison_FullReco/comparison.html`;
- `outputs/perceiver/downstream_transfer_smoke_20261112/comparison_L1T/comparison.html`.

La directory contiene `model.yaml`, `downstream.yaml`, `pretraining.yaml`,
`partitions.json` e `commands.json` con gli argomenti CLI effettivamente eseguiti.
Non rieseguire i comandi di training sugli stessi output; scegliere directory
nuove. Per un'ispezione del probe già configurato:

```text
python scripts/run_classification.py --config outputs/perceiver/downstream_transfer_smoke_20261112/downstream.yaml --stage inspect --view FullReco --downstream-mode linear_probe --encoder-checkpoint outputs/perceiver/downstream_transfer_smoke_20261112/pretraining_FullReco/encoder.pt --output-dir outputs/perceiver/downstream_transfer_smoke_20261112/new_inspection
python -m pytest tests/test_downstream_transfer.py -q
python -m pytest tests/ -q
```

La verifica finale `python3 -m pytest tests/ -q` ha completato **109 test passati**,
con 17 casi downstream aggiunti. Sono rimasti soltanto gli avvisi di deprecazione
Matplotlib/Pillow già presenti nei report. I test verificano caricamento e
contratti incompatibili, freezing/eval, gradienti e aggiornamenti, esclusione
del test dalla selezione, score/ID, rifiuto di protocolli o encoder diversi,
checkpoint autonomi, CLI e compatibilità legacy.

## EOS/LXPLUS o altro filesystem HPC

Su un nodo autorizzato dove i Parquet sono leggibili come file locali, controllare
il percorso e i processi. Il root seguente è il default del progetto, da confermare
sul sito. Nessun accesso EOS viene eseguito dall'installazione o dai test.
Per questo esempio supervised legacy senza partizioni portabili, impostare prima
`sources.eos.max_events_per_class: 1000` in `configs/runs/classification.yaml`.
Il cap di questo workflow agisce prima dello split; per il downstream con encoder
pretrained usare invece il limite del solo train descritto sopra.

```text
python scripts/run_classification.py --mode eos --stage inspect --data-root /eos/project/f/foundational-model-dataset/samples/ --output-dir outputs/perceiver/eos_pilot
python scripts/run_classification.py --mode eos --stage train --data-root /eos/project/f/foundational-model-dataset/samples/ --epochs 3 --batch-size 16 --device auto --output-dir outputs/perceiver/eos_pilot
```

Il discovery interpreta le directory dei processi come classi: verificare
`dataset_manifest.json`. Per scegliere solo alcune classi aggiungere
`--process-name NOME` ripetuto. Se il layout è diverso, passare mapping espliciti
con `--process "classe_a=/percorso/a" --process "classe_b=/percorso/b"`.
Su HPC-bubble o un altro cluster cambiano solo i percorsi e le risorse disponibili;
non occorre codice specifico per il cluster. Non sono supportati URL `root://`.

Dopo il pilot, impostare `sources.eos.max_events_per_class: null` nello stesso
YAML per il full run su nodo GPU:

```text
python scripts/run_classification.py --mode eos --stage train --data-root /eos/project/f/foundational-model-dataset/samples/ --epochs 20 --batch-size 64 --device cuda:0 --output-dir outputs/perceiver/eos_full
python scripts/run_classification.py --stage evaluate --checkpoint outputs/perceiver/eos_full/checkpoint.pt --device cuda:0 --output-dir outputs/perceiver/eos_full_evaluation
```

Il cap YAML `null` include tutti gli eventi dei processi selezionati.
Il reader costruisce batch progressivamente; non carica tutti gli eventi in RAM.
La scansione iniziale dei footer interessa comunque tutti i file selezionati.

## TERABIT / HPC Bubble: job Slurm CPU e GPU

Due script Bash commentati riusano i runner esistenti:

- [`scripts/slurm/run.sbatch`](scripts/slurm/run.sbatch): training/ispezione,
  singola vista o array FullReco/L1T, su CPU, GPU singola o DDP multi-GPU/multi-nodo.
- [`scripts/slurm/status.sh`](scripts/slurm/status.sh): stato, accounting e
  snapshot testuale dei controlli, anche dopo la fine del job.

Configurazione **INFN-CNAF TERABIT/Bubble**, con parametri forniti dall'utente:

| Impostazione | Valore |
| --- | --- |
| Login node | `ui-terabit.cr.cnaf.infn.it` |
| Partizione CPU | `bare-metal-nodes` |
| Partizione GPU, preferita per training ML | `bare-metal-GPU` |
| Partizione generale di default del sito | `all-nodes` |
| Account Slurm | `kamiknows` |
| QoS | `kamiknows` |

`run.sbatch` imposta account e QoS `kamiknows`. Il default dello script resta CPU
su `bare-metal-nodes`; gli esempi di training GPU selezionano esplicitamente
`bare-metal-GPU` e una GPU. Il default del sito `all-nodes` non viene usato
implicitamente. Tutte queste direttive sono sovrascrivibili tramite `sbatch`.
Account/QoS non identificano necessariamente lo username SSH.

La [documentazione INFN-CNAF](https://confluence.infn.it/spaces/TD/pages/40665319/7%2B-%2BThe%2BHPC%2Bcluster)
conferma l'accesso tramite Slurm e account HPC dedicato. I nomi nella tabella
provengono dall'utente, non da una verifica remota dell'account. Esempi e sintassi
sono stati verificati sulla documentazione ufficiale
[sbatch](https://slurm.schedmd.com/sbatch.html),
[job array](https://slurm.schedmd.com/job_array.html),
[sacct](https://slurm.schedmd.com/sacct.html) e
[sstat](https://slurm.schedmd.com/sstat.html). Non sono stati inviati job reali
a TERABIT durante lo sviluppo: i test locali simulano Slurm ed eseguono piccoli
runner CPU. Disponibilità delle risorse e limiti correnti vanno controllati sul login node.

### Preparazione sul cluster

Accedere con `ssh TUO_USERNAME@ui-terabit.cr.cnaf.infn.it` tramite il percorso
di rete/accesso già previsto dal sito. Usare Bash sul login node e posizionarsi nella root della repository su un
filesystem accessibile anche ai compute node. Preparare lì una venv e installare
FlowyForge come nella sezione installazione; non copiare la venv dal Mac. Per GPU
serve una build PyTorch CUDA compatibile con il sito. Dati, partizioni, encoder,
configurazioni e output devono essere raggiungibili dai nodi: un path EOS valido
al CERN non è automaticamente montato su TERABIT. Configurare i YAML `sources`
oppure i relativi override del reader e verificare la rilocazione dei manifest.

```bash
# Individua code, limiti e tipi di GPU realmente esposti dal tuo sito.
sinfo -o '%P %a %l %D %G'
scontrol show partition
# Se consentito, mostra associazioni account/partition/QOS del proprio utente.
sacctmgr show associations where user="$USER" format=Cluster,Account,Partition,QOS

# Partizioni CNAF indicate dall'utente; account/QoS sono già nel batch script.
export FF_CPU_PARTITION="bare-metal-nodes"
export FF_GPU_PARTITION="bare-metal-GPU"
export FLOWYFORGE_PYTHON="$PWD/.venv/bin/python"
# Creare PRIMA di sbatch: Slurm apre stdout/stderr prima di eseguire lo script.
mkdir -p outputs/slurm_logs
```

Per CNAF non occorre ripetere `--account=kamiknows --qos=kamiknows`: sono già
direttive dello script. Per un altro progetto/sito, sovrascriverle con
`--account=NOME_ACCOUNT --qos=NOME_QOS` e scegliere la relativa partizione.
Se sono richiesti moduli nel batch,
esportare `FLOWYFORGE_SETUP=/percorso/assoluto/setup-site.sh`: lo script esegue
`source` su quel file, che deve contenere i comandi `module load` verificati sul
sito. Nessuna installazione o download viene eseguita automaticamente dal job.
`FLOWYFORGE_REPO` può indicare una checkout assoluta alternativa; normalmente
basta sottomettere dalla root. Evitare di cambiare codice/config/dati mentre
un array è in coda o in esecuzione: il batch riusa i file del filesystem condiviso.

### Interfaccia e risorse

```text
sbatch [opzioni Slurm] scripts/slurm/run.sbatch classification|pretraining CONFIG OUTPUT_ROOT cpu|cuda [--out_run_flag SUFFIX] [--python PATH] [opzioni runner]
```

Le opzioni Slurm precedono il file `.sbatch`; quelle del runner lo seguono.
`--out_run_flag SUFFIX` aggiunge un suffisso alla directory del run: per esempio
`--out_run_flag pilot_2` produce `OUTPUT_ROOT/fullreco_pilot_2` oppure
`OUTPUT_ROOT/l1t_pilot_2`. Senza opzione i nomi restano `fullreco` e `l1t`.
Il suffisso deve essere non vuoto e contenere solo lettere ASCII, cifre, `.`, `_`
o `-`. Log interni e checkpoint usano questa directory; per il resume ripetere
lo stesso suffisso. L'opzione non viene inoltrata a Python e non cambia `{view}`
nei percorsi degli encoder né i nomi dei file Slurm `.out`/`.err`.

`--python PATH` è un'opzione del wrapper: va dopo i quattro argomenti posizionali
e non viene inoltrata ai runner. La scelta dell'interprete segue questa precedenza:

1. `--python PATH`, se specificato;
2. `FLOWYFORGE_PYTHON`, se non vuota;
3. `$PWD/.venv/bin/python`, nella root della repository selezionata dal job.

L'eseguibile viene verificato dopo il parsing: un override valido funziona anche
se `FLOWYFORGE_PYTHON` indica un file inesistente. Un percorso esplicito non valido
fa fallire il job senza ripiegare su un altro Python. Lo stesso interprete esegue
preflight, controllo della versione e runner tramite `srun`; `python=...` viene
scritto nello stdout Slurm e nel `run.txt` del job. Non serve attivare la venv.
Usare un percorso raggiungibile dai compute node; quotarlo se contiene spazi.

```bash
# GPU: FullReco e L1T, con interprete esplicito prioritario sulla variabile ambiente.
sbatch --partition=bare-metal-GPU --gres=gpu:1 \
  --array=0-1%2 \
  scripts/slurm/run.sbatch \
  pretraining configs/runs/collide_pretraining.yaml \
  outputs/terabit/pretraining cuda \
  --python /percorso/venv/bin/python

# Anche classification usa la stessa opzione; esempio CPU con un path quotato.
sbatch --partition=bare-metal-nodes --array=0-1%1 \
  scripts/slurm/run.sbatch \
  classification configs/runs/collide_supervised.yaml \
  outputs/terabit/reference_cpu cpu \
  --python "/percorso con spazi/venv/bin/python"
```

I default nello script sono **1 nodo, 1 task, 6 CPU, 16 GiB RAM, 24 ore**, una
sola vista FullReco e nessuna GPU. Sono valori iniziali modificabili tramite
`sbatch`, non una stima validata del pilot. RAM (`--mem`) e memoria GPU sono
risorse diverse. `cuda` richiede anche `--gres=gpu:1`; se il sito impone un tipo,
usare `--gres=gpu:TIPO:1` con il nome restituito da `sinfo`.

| Controllo | Significato |
| --- | --- |
| `--array=0%1` | Solo FullReco (default) |
| `--array=1%1` | Solo L1T |
| `--array=0-1%2` | Due training indipendenti, al massimo due contemporanei |
| `--array=0-1%1` | Le due viste in sequenza, con un solo job attivo |
| `--cpus-per-task=N` | CPU assegnate a ciascun elemento; deve coprire almeno `processi_locali * (training.cpu_threads + num_workers)` |
| `training.cpu_threads` nel YAML | Thread Torch effettivi; aumentare solo `OMP_NUM_THREADS` non sostituisce questo valore |
| `--num-workers N` dopo gli argomenti dello script | Worker del DataLoader, non processi di training distribuito |
| `--time=HH:MM:SS`, `--mem=32G` | Limite wall-clock e RAM per singolo job |
| `--dependency=afterok:JOBID` | Attende il completamento positivo del job/array precedente |
| `FLOWYFORGE_RESUME=1` | Ripresa esplicita dal checkpoint nella stessa directory della vista |

Con DDP disabilitato ogni elemento esegue **un solo trainer su un solo device**
tramite `srun`. Con DDP abilitato ogni elemento usa tutti i nodi/GPU della sua
allocazione per un unico modello. Non dividere i
processi fisici o ricreare gli split per ogni job: riusare gli stessi Parquet e
manifest. L'array mantiene invariati eventi e protocollo del YAML e cambia vista
e directory (`OUTPUT_ROOT/fullreco`, `OUTPUT_ROOT/l1t`). Per ulteriori esperimenti,
seed o modalità usare altre sottomissioni e **OUTPUT_ROOT distinti**. Gli indici
di array diversi da 0/1 vengono rifiutati.

#### DDP su TERABIT: uno o più nodi

Prima del submit, aggiungere ai YAML **esistenti** dei run che si intendono
eseguire in DDP (pretraining o downstream):

```yaml
distributed: {enabled: true, backend: auto, max_discard_fraction: 0.10}
```

Rimuovere la sezione o impostare `enabled: false` per i precedenti comandi a una
GPU. Non vengono creati nuovi YAML duplicati. I seguenti comandi assumono dati,
manifest, repository e venv su percorsi condivisi identici su tutti i nodi e GPU
allocate uniformemente. Quattro GPU per nodo è un **esempio di richiesta**, non
una verifica della disponibilità/hardware o della quota CNAF.

```bash
mkdir -p outputs/slurm_logs

# Un nodo, quattro GPU: una sola istanza srun/torchrun per nodo.
sbatch --account=kamiknows --qos=kamiknows --partition=bare-metal-GPU \
  --nodes=1 --ntasks=1 --ntasks-per-node=1 --gpus-per-node=4 \
  --cpus-per-task=24 --mem=64G --array=0-1%1 \
  scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml \
  outputs/terabit/pretraining_ddp cuda --python /percorso/venv/bin/python \
  --model-config configs/models/foundation_large.yaml

# Due nodi, quattro GPU ciascuno: otto rank globali, un solo modello per vista.
sbatch --account=kamiknows --qos=kamiknows --partition=bare-metal-GPU \
  --nodes=2 --ntasks=2 --ntasks-per-node=1 --gpus-per-node=4 \
  --cpus-per-task=24 --mem=64G --array=0-1%1 \
  scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml \
  outputs/terabit/pretraining_ddp_2nodes cuda --python /percorso/venv/bin/python \
  --model-config configs/models/foundation_large.yaml

# Stesso launcher per i tre modi downstream; output indipendenti.
for mode in scratch linear_probe finetune; do
  encoder=()
  if [[ $mode != scratch ]]; then
    encoder=(--encoder-checkpoint 'outputs/terabit/pretraining_ddp_2nodes/{view}/encoder.pt')
  fi
  sbatch --account=kamiknows --qos=kamiknows --partition=bare-metal-GPU \
    --nodes=2 --ntasks=2 --ntasks-per-node=1 --gpus-per-node=4 \
    --cpus-per-task=24 --mem=64G --array=0-1%1 \
    scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml \
    "outputs/terabit/downstream_ddp_${mode}" cuda --python /percorso/venv/bin/python \
    --model-config configs/models/foundation_large.yaml --downstream-mode "$mode" \
    "${encoder[@]}"
done

# Resume fine-tuning: stessi nodi, GPU, configurazione, vista e directory.
FLOWYFORGE_RESUME=1 sbatch --account=kamiknows --qos=kamiknows \
  --partition=bare-metal-GPU --nodes=2 --ntasks=2 --ntasks-per-node=1 \
  --gpus-per-node=4 --cpus-per-task=24 --mem=64G --array=0-1%1 \
  scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml \
  outputs/terabit/downstream_ddp_finetune cuda --python /percorso/venv/bin/python \
  --model-config configs/models/foundation_large.yaml --downstream-mode finetune \
  --encoder-checkpoint 'outputs/terabit/pretraining_ddp_2nodes/{view}/encoder.pt' --epochs 30
```

Eseguire downstream dopo il completamento del pretraining; in alternativa usare
le dipendenze Slurm descritte sotto. Per linear probe il comando di resume cambia
solo modalità e directory in `linear_probe`. `--out_run_flag SUFFIX` resta un
suffisso della directory della vista, identico anche in ripresa. Nessun parametro
DDP modifica gli split o abbina gli eventi fra le viste.

Lo script legge `distributed.enabled`, verifica un task per nodo, il numero di
GPU e il budget CPU, ricava il master dal primo hostname di
`SLURM_JOB_NODELIST` tramite `scontrol show hostnames`, quindi avvia con `srun`
**un agente torchrun per nodo**. Ogni agente controlla la visibilità CUDA e la
propria allocazione prima di lanciare un worker per GPU. Sono usati c10d,
`--nnodes=N`, `--nproc-per-node=G`, `--max-restarts=0`, un ID comune derivato da
job/array/restart e `MASTER_HOST:PORT`. Nessun `--standalone` o `--node-rank`
nel percorso multi-nodo; `RANK/WORLD_SIZE/LOCAL_RANK` provengono da torchrun.
La ripresa è un nuovo submit esplicito, non un restart elastico.

La porta di default deriva da un hash dell'identità del job nell'intervallo
15000–54999, riducendo collisioni fra array/job. Non è una prenotazione della
porta: usare `--rdzv-port 29517` (priorità massima) oppure
`FLOWYFORGE_RDZV_PORT=29517` se il sito richiede una porta specifica/libera.
Porta, hostname, ID, interprete e comando completo sono nel log `run.txt`.
Lo step usa `--kill-on-bad-exit=1`; il codice d'errore del processo resta quello
restituito dal wrapper e registrato da Slurm. I precedenti file `.out`, `.err`,
`run.txt` e `status.sh` restano disponibili. Le statistiche computazionali Python
riguardano rank zero; usare `sacct/sstat` per l'accounting dell'intero job.

Per prove CPU sotto Slurm, `FLOWYFORGE_NPROC_PER_NODE=2` imposta due processi
Gloo locali quando il device è `cpu`; dimensionare anche le CPU per nodo.
Con CUDA il numero di processi deriva dall'allocazione GPU, non da questa variabile.

**Diagnostica NCCL/rendezvous:** verificare che master e porta siano raggiungibili
fra i nodi, che i percorsi condivisi e le versioni PyTorch/CUDA coincidano e che
ogni agente veda esattamente le GPU assegnate. Non impostare manualmente
`CUDA_VISIBLE_DEVICES` né richiedere un task Slurm per GPU in questo wrapper.
`NCCL_DEBUG=INFO` e `TORCH_DISTRIBUTED_DEBUG=DETAIL` aggiungono log utili; eventuali
`NCCL_SOCKET_IFNAME`/`GLOO_SOCKET_IFNAME` vanno scelti sulle interfacce effettive del
sito, senza indovinarne i nomi. Non disabilitare automaticamente InfiniBand.
I timeout indicano spesso un errore precedente su un altro rank: controllare
prima tutti gli `.err` e `sacct`. Riferimenti ufficiali:
[torchrun](https://docs.pytorch.org/docs/2.7/elastic/run.html),
[srun](https://slurm.schedmd.com/srun.html).

Verifica del passo 3 (3 dicembre 2026): `python3 -m pytest tests/ -q` →
**282 test passati in 275,41 s**, inclusi Gloo a due rank per pretraining e tutti i
modi downstream/legacy, resume, equivalenza del gradiente con batch globale,
encoder congelato, scoring finale e topologie Slurm simulate. Anche
`bash -n scripts/slurm/run.sbatch` è passato. Restano 584 warning di deprecazione
Matplotlib/Pillow, senza errori.

Il percorso multi-nodo è implementato e testato con comandi/ambienti Slurm
simulati. **Non è stato eseguito training reale multi-nodo o CUDA/NCCL**: restano
da validare rete, rendezvous, binding GPU, memoria e prestazioni su TERABIT.

Opzioni del runner inoltrate: `--epochs`, `--batch-size`, `--num-workers`,
`--seed`, `--partition-manifest`, `--data-root`, `--mode`, `--model-config`,
`--process` ripetibile, `--process-name` ripetibile,
`--downstream-mode`, `--encoder-checkpoint`, `--stage train|inspect`.
`--max-train-events-downstream N` viene inoltrato solo per `classification` e
richiede una modalità downstream nel YAML o tramite `--downstream-mode`.
Il wrapper rifiuta `--max-events-per-class` e il pretraining non accetta il nuovo limite.
Usare due token (`--epochs 3`, non `--epochs=3`). Le opzioni specifiche di
classificazione restano disponibili solo per quel runner. `--view`, `--device`,
`--output-dir`, `--config` e `--resume` sono gestiti dallo script. Le altre fasi
(`evaluate`, `report`, `compare`, `compare-transfer`, `partitions`) restano nei
runner ordinari documentati sopra. Creare le partizioni una volta prima dell'array.

### Esempi CPU, GPU e dipendenze

I comandi seguenti presuppongono campione pilot e partizioni già preparati.
Il default di training resta quello nel YAML (3 epoche nei config pilot).

Avvio diretto CNAF consigliato per il pretraining ML, dopo la preparazione della
venv e dei dati: entrambe le viste in parallelo, ciascuna con una GPU e output
separati. Account e QoS sono scritti anche nel comando per renderlo esplicito:

```bash
mkdir -p outputs/slurm_logs
export FLOWYFORGE_PYTHON="$PWD/.venv/bin/python"
sbatch --account=kamiknows --qos=kamiknows --partition=bare-metal-GPU --gres=gpu:1 --array=0-1%2 --job-name=ff-pretrain --time=04:00:00 --mem=32G scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml outputs/terabit/pretraining cuda
```

Questo è un'alternativa al comando `pre_id=$(sbatch ...)` seguente: non eseguirli
entrambi sulla stessa root di output. Per classificazione supervisionata usare
`classification configs/runs/collide_supervised.yaml outputs/terabit/reference_gpu cuda`
come argomenti dello stesso script.

```bash
# Controllo Slurm delle risorse senza sottomettere/eseguire il training.
# Non controlla dati, import Python o correttezza scientifica del run.
sbatch --test-only --partition="$FF_CPU_PARTITION" scripts/slurm/run.sbatch classification configs/runs/collide_supervised.yaml outputs/terabit/reference_cpu cpu

# Preflight di entrambe le viste su CPU: nessun training, un job alla volta.
sbatch --partition="$FF_CPU_PARTITION" --array=0-1%1 scripts/slurm/run.sbatch classification configs/runs/collide_supervised.yaml outputs/terabit/inspect cpu --stage inspect

# Riferimento supervisionato su CPU: due viste in parallelo, output distinti.
sbatch --partition="$FF_CPU_PARTITION" --job-name=ff-reference --array=0-1%2 scripts/slurm/run.sbatch classification configs/runs/collide_supervised.yaml outputs/terabit/reference_cpu cpu --num-workers 2

# Pretraining: un GPU job per vista, massimo due GPU job contemporanei.
# --parsable restituisce JOBID oppure JOBID;CLUSTER; conservare l'ID numerico.
pre_id=$(sbatch --parsable --partition="$FF_GPU_PARTITION" --gres=gpu:1 --job-name=ff-pretrain --array=0-1%2 --time=04:00:00 --mem=32G scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml outputs/terabit/pretraining cuda)
pre_id=${pre_id%%;*}
echo "Pretraining array: $pre_id"

# Due linear probe dopo che ENTRAMBI i pretraining sono terminati con successo.
# Il segnaposto letterale {view} diventa fullreco/l1t, senza shell eval.
sbatch --partition="$FF_GPU_PARTITION" --gres=gpu:1 --array=0-1%2 --job-name=ff-probe --dependency="afterok:$pre_id" scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml outputs/terabit/linear_probe cuda --downstream-mode linear_probe --encoder-checkpoint 'outputs/terabit/pretraining/{view}/encoder.pt'

# Fine-tuning indipendente, con lo stesso encoder per vista e gli stessi split.
sbatch --partition="$FF_GPU_PARTITION" --gres=gpu:1 --array=0-1%2 --job-name=ff-finetune --dependency="afterok:$pre_id" scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml outputs/terabit/finetune cuda --downstream-mode finetune --encoder-checkpoint 'outputs/terabit/pretraining/{view}/encoder.pt'

# Scratch non richiede un encoder e può essere eseguito indipendentemente.
sbatch --partition="$FF_GPU_PARTITION" --gres=gpu:1 --array=0-1%2 --job-name=ff-scratch scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml outputs/terabit/scratch cuda --downstream-mode scratch
```

Un array ha risorse omogenee. Per assegnare una vista a CPU e l'altra a GPU,
sottomettere separatamente `--array=0%1 ... cpu` e `--array=1%1 ... cuda`, con
le rispettive partizioni; il confronto scientifico dovrà dichiarare i device.
Il limite `%2` vale per ciascun array: tre array concorrenti possono usare sei
GPU. Ridurre la concorrenza se storage condiviso, quota o lettura sono il limite.

### Log, errori e verifica dell'esito

| Output | Contenuto |
| --- | --- |
| `outputs/slurm_logs/NOME-JOBID_INDICE.out` | Stdout del batch e del runner, senza buffering Python |
| `outputs/slurm_logs/NOME-JOBID_INDICE.err` | Stderr, traceback, errori di `srun`/ambiente; può contenere warning anche nei run riusciti |
| `OUTPUT_ROOT/{fullreco,l1t}/slurm/JOBID_INDICE/run.txt` | Percorso Python selezionato, comando quotato, vista/device, nodo, commit Git, thread/worker, orari, durata wrapper, exit code |
| `OUTPUT_ROOT/{fullreco,l1t}/computation_stats.md` | Statistiche del runner dopo il completamento positivo, descritte nella sezione seguente |
| `outputs/slurm_logs/status-JOBID-*.txt` | Snapshot di coda, accounting, risorse e dettagli prodotto da `status.sh` |

Checkpoint, metriche, history, score e report scientifici rimangono nelle normali
directory del runner. I log Slurm sono creati quando il job parte; un job pending
può non avere ancora file. `--output`/`--error` di sbatch possono cambiare i path,
ma la directory destinazione deve esistere prima della sottomissione.

```bash
# Sostituire 12345 con l'ID ricevuto da sbatch.
bash scripts/slurm/status.sh 12345
bash scripts/slurm/status.sh 12345_1
tail -f outputs/slurm_logs/ff-pretrain-12345_0.out
tail -n 100 outputs/slurm_logs/ff-pretrain-12345_0.err
# Cancellare solo se desiderato: il primo comando cancella l'intero array.
scancel 12345
scancel 12345_1
```

`status.sh` salva le risposte di `squeue`, `sacct`, `sstat`, `scontrol`; non modifica
job e non trasforma l'exit code del comando di monitoraggio nell'esito del training.
Verificare `COMPLETED` e `ExitCode=0:0` anche sullo step `srun`, quindi controllare
metriche/report. `PENDING` richiede di leggere la ragione; `OUT_OF_MEMORY` riguarda
la RAM del job, mentre un errore CUDA OOM appare normalmente nel traceback.
`TIMEOUT`, `FAILED`, `CANCELLED`, `NODE_FAIL`, `PREEMPTED` richiedono ispezione.
Una coda vuota non implica successo. Accounting/live metrics possono essere
ritardati o non disponibili secondo i plugin del sito; `MaxRSS` va letto sulle
righe degli step. `TotalCPU` è CPU contabilizzata; `CPUTime` sarebbe CPU assegnate
per wall-clock, non tempo di calcolo realmente consumato. Non si deduce utilizzo
GPU dai contatori CPU. Dopo SIGKILL o guasto del nodo `run.txt` può non avere la
riga finale: consultare `sacct`.

### Interruzioni ed epoche suddivise fra job

Non è attivato il requeue automatico. Per riprendere una vista fallita usare il
suo indice e la stessa root/configurazione; la classificazione usa
`last_checkpoint.pt`, il pretraining `checkpoint.pt`. L'ultima epoca incompleta
viene rieseguita; senza un checkpoint completo lo script rifiuta il resume.
`--epochs` resta il totale desiderato, non le epoche aggiuntive.

```bash
# Esempio: L1T linear probe interrotto; riprende fino all'epoca totale 20.
FLOWYFORGE_RESUME=1 sbatch --partition="$FF_GPU_PARTITION" --gres=gpu:1 --array=1%1 --job-name=ff-probe-resume scripts/slurm/run.sbatch classification configs/runs/collide_downstream.yaml outputs/terabit/linear_probe cuda --downstream-mode linear_probe --encoder-checkpoint 'outputs/terabit/pretraining/{view}/encoder.pt' --epochs 20

# Suddivisione PIANIFICATA: pretraining FullReco, epoche 1–3 e poi 4–6.
# La seconda parte può partire soltanto dopo il successo della prima.
chunk_id=$(sbatch --parsable --partition="$FF_CPU_PARTITION" --array=0%1 scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml outputs/terabit/pretraining_chunks cpu --epochs 3)
chunk_id=${chunk_id%%;*}
FLOWYFORGE_RESUME=1 sbatch --partition="$FF_CPU_PARTITION" --array=0%1 --dependency="afterok:$chunk_id" scripts/slurm/run.sbatch pretraining configs/runs/collide_pretraining.yaml outputs/terabit/pretraining_chunks cpu --epochs 6
```

I segmenti dello stesso modello sono **sequenziali**; eseguirli simultaneamente
nella stessa directory corromperebbe l'esperimento. Se il predecessore fallisce,
`afterok` non avvia il successore: controllare/cancellare il job dipendente e
risottomettere esplicitamente. Conservare impostazioni e ambiente richiesti dal
contratto resume; non cambiare device o worker per aggirare un errore. L'identità
numerica fra job su GPU/nodi diversi non è garantita. La classificazione valuta
il test al termine di ogni invocazione: fissare l'orizzonte in anticipo e non
usare quei risultati per decidere se estendere il training.

## Device, output e limiti

`scripts/run_classification.py` e `scripts/run_pretraining.py` scrivono automaticamente
`<output-dir>/computation_stats.md` dopo ogni `--stage train` o `--stage inspect`
completato, senza flag aggiuntivi. I comandi documentati sopra restano invariati.
Il file riporta tempo reale (wall-clock), tempo CPU del processo principale
(totale, user e system), CPU dei subprocessi terminati/attesi (inclusi i worker
DataLoader), device usato, modello CPU/GPU, memoria GPU, thread, worker e versioni
software. La misura comprende la chiamata al runner, inclusi I/O, preflight,
valutazioni e report automatici; esclude import/configurazione iniziale e scrittura
delle statistiche. CPU parallele possono accumulare più secondi del wall-clock.

Su CUDA è riportato anche l'intervallo fra due eventi dello stream del device:
**include le attese CPU/I/O, non è tempo GPU attivo né utilizzo GPU**. Il tempo
dei kernel non viene profilato, per evitare il costo di un profiler sempre attivo.
Su CPU/MPS la relativa misura è `N/A`; su Windows la CPU dei subprocessi è `N/A`.
Un resume aggiunge una sezione per la sola nuova invocazione, conservando quelle
precedenti. Run falliti/interrotti non aggiungono una sezione. Il file è separato
da metriche, history e checkpoint e non cambia selezione o riproducibilità del
training. Gli altri stadi della CLI e le chiamate dirette alle API Python non
attivano questa misura.

`--device auto` sceglie CUDA, poi MPS, poi CPU. `--device cpu` è il riferimento
portabile; `--device cuda:0` e `--device mps` richiedono un backend disponibile.
Il supporto nel codice non equivale a una verifica su ogni hardware/cluster.
La suite locale valida il percorso CPU; la disponibilità si può controllare con:

```text
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

Ogni training supervisionato salva `resolved_config.yaml`, `dataset_manifest.json`,
`preflight.json`, `checkpoint.pt`, `last_checkpoint.pt`, `history.json`, `metrics.json`, `report.html`,
`tables/` e `plots/` (CSV, PNG/PDF). Aprire `report.html` con un browser; il report
non richiede un server. Conservare i file del run insieme e mantenere accessibili
i Parquet per `evaluate`. I run con partizioni condivise salvano anche
`partitions.json` e permettono la rilocazione verificata tramite `--data-root`;
i manifest legacy versione 1 conservano i percorsi originali.

Il best `checkpoint.pt` supervisionato rimane per inferenza/valutazione;
`last_checkpoint.pt` serve al resume. Il pretraining mantiene il proprio checkpoint
riprendibile, come descritto sopra. Training single-process o DDP opzionale,
senza pesi fisici; split per riga, senza deduplicazione
di eventi fisici tra file. Accuracy/F1 su campioni piccoli non sono un benchmark.
Schema, unità e prestazioni reali COLLIDE-V2 richiedono una validazione sul sito.

- [Guida dettagliata: sampling, split, unità, memoria e valutazione](docs/classification_run.md)
- [Architettura Perceiver e contratto delle collections](docs/perceiver.md)
