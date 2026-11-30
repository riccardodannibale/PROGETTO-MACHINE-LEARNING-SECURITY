# MaleficNet originale: protocollo di generazione E5

## Scopo

Questo runner usa il codice originale di MaleficNet vendorizzato nel submodule Model X-Ray, commit `a880e332f556fc71faf8d3753931005d5d019339`. Non usa l'encoder didattico `e2-keyed-orthogonal-spread-v0-educational`.

## Sicurezza e perimetro

Il runner `scripts/e5/run_original_maleficnet.py` non accetta un percorso payload arbitrario. Genera un file ASCII sintetico, deterministico, marcato "NOT EXECUTABLE", lo passa all'injector upstream e controlla che l'extractor scriva una copia `.no_execute` byte-per-byte identica. Il payload non viene eseguito. Non scaricare né inserire malware reale.

Il codice originale usa Injector/Extractor, codifica LDPC e spreading. Il wrapper `maleficnet_attack` carica CIFAR-10, testa il modello host, modifica i pesi, esegue fine-tuning, testa di nuovo e tenta l'estrazione. Il runner salva entrambi gli state dict e i vettori flattenizzati secondo l'ordine usato dall'injector.

## Ambiente

Usare un ambiente isolato, perché i pin upstream per MaleficNet non coincidono con l'ambiente TensorFlow/Model X-Ray:

```bash
cd external/ModelXRay
python3.11 -m venv .venv-maleficnet
source .venv-maleficnet/bin/activate
python -m pip install --upgrade pip wheel setuptools
python -m pip install numpy==1.26.4 cython
python -m pip install --no-build-isolation pyldpc==0.7.9
python -m pip install -r requirements-maleficnet.txt
```

Dalla root del repository principale:

```bash
source external/ModelXRay/.venv-maleficnet/bin/activate
python -m pytest tests/test_e5_maleficnet_runner.py -q
python scripts/e5/run_original_maleficnet.py \
  --out-dir "$HOME/mlsec-local/runs/e5/maleficnet_smoke_seed_2026" \
  --dataset-dir "$HOME/mlsec-local/datasets/cifar10_maleficnet" \
  --arch densenet121 --epochs 1 --seed 2026 --batch-size 64 --num-workers 2
```

Il run a 1 epoca è soltanto uno smoke test tecnico: non è un risultato sperimentale sufficiente per il report e non sarà accettato dal valutatore OOD. Il runner include un adattatore limitato per Lightning 2.x su CPU: converte il valore upstream `devices=0` in `devices=1, accelerator="cpu"`; non cambia il metodo di embedding/estrazione. La configurazione registra questo adattamento.

### Esecuzione scientifica originale

Solo dopo che lo smoke test è terminato con recupero byte-per-byte, generare almeno 10 coppie host, con 10 seed distinti e tutti gli altri parametri originali. Dalla root della repository:

```bash
source external/ModelXRay/.venv-maleficnet/bin/activate
RUNS_ROOT="$HOME/mlsec-local/runs/e5/maleficnet_original_runs"
DATASET_DIR="$HOME/mlsec-local/datasets/cifar10_maleficnet"
mkdir -p "$RUNS_ROOT"

for seed in $(seq 2026 2035); do
  python scripts/e5/run_original_maleficnet.py \
    --out-dir "$RUNS_ROOT/densenet121_seed_$seed" \
    --dataset-dir "$DATASET_DIR" \
    --arch densenet121 --epochs 10 --seed "$seed" \
    --gamma 0.0009 --chunk-factor 6 \
    --batch-size 64 --num-workers 2
done
```

Ogni run è write-once. Se uno si interrompe, conserva la cartella e il log; non sovrascriverlo e non contarlo fra i 10 run validi. Il valutatore richiede 10 run validi, con stessa architettura, seed distinti, parametri upstream originali e hash integri. Gli output completi possono essere grandi: conservarli in locale e pubblicare almeno config, hash, metadati di estrazione, metriche e risultati aggregati.

### Valutazione OOD con detector X-LSB congelato

Dopo aver completato i 10 run originali, usare l'ambiente principale Model X-Ray (non l'ambiente MaleficNet) e i 10 bundle già addestrati del Detector A:

```bash
ENV_PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
"$ENV_PY" scripts/e5/evaluate_maleficnet_ood.py \
  --runs-root "$HOME/mlsec-local/runs/e5/maleficnet_original_runs" \
  --detector-a-root "$HOME/mlsec-local/runs/e4/detector_a_xlsb_x23_v1" \
  --out-dir "$HOME/mlsec-local/runs/e5/maleficnet_ood_v1"
```

Non viene riaddestrato il detector e non vengono ricalibrate le soglie. Il confronto è **OOD composito**, perché l'host MaleficNet usa DenseNet/CIFAR-10 mentre il Detector A proviene da GHRP tiny-CNN/STL10. Non chiamarlo test isolato della sola famiglia di embedding.

## Output

- `payload/synthetic_inert_payload.bin`: solo byte stampabili sintetici;
- `extraction/synthetic_inert_payload.bin.no_execute`: output dell'extractor originale, confrontato byte-per-byte;
- `benign_state_dict.pt`, `maleficnet_attacked_state_dict.pt`;
- `benign_injector_carrier_weights.npy` and `maleficnet_attacked_injector_carrier_weights.npy`: only the weight tensors used by the original MaleficNet carrier, excluding its final matching key;
- `benign_detector_weights.npy` and `maleficnet_attacked_detector_weights.npy`: all float32 state-dict tensors in the exact Model X-Ray `extract_weights_pytorch` order, including biases and running statistics;
- `injector_carrier_layout.json`, `detector_vector_layout.json`, `run_config.json`, `maleficnet.log`.

L'accuracy host prima/dopo viene estratta dal log quando il wrapper upstream la registra. La presenza dei file e il recupero byte-esatto attestano l'esecuzione di injector/extractor; non dimostrano ancora generalizzazione del detector.

## Limiti da mantenere nel report

MaleficNet usa un suo host CNN e CIFAR-10. Il confronto con E1/E2 su GHRP tiny-CNN può quindi combinare cambiamento del metodo di embedding, architettura e task. Per chiamarlo test di generalizzazione del solo embedding occorre mantenere host architecture e preprocessing allineati; altrimenti va chiamato OOD composito e interpretato come tale.
