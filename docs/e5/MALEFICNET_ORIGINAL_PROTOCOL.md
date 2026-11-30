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
  --out-dir "$HOME/mlsec-local/runs/e5/maleficnet_smoke" \
  --epochs 1 --batch-size 64 --num-workers 2
```

Il run a 1 epoca è soltanto uno smoke test tecnico: non è un risultato sperimentale sufficiente per il report. Dopo avere verificato la compatibilità, il run scientifico deve usare i parametri originali congelati (default `epochs=10`, `gamma=0.0009`, `chunk_factor=6`) e un nuovo protocollo di generazione/evaluazione con modelli/seed non riutilizzati.

## Output

- `payload/synthetic_inert_payload.bin`: solo byte stampabili sintetici;
- `extraction/synthetic_inert_payload.bin.no_execute`: output dell'extractor originale, confrontato byte-per-byte;
- `benign_state_dict.pt`, `maleficnet_attacked_state_dict.pt`;
- `benign_state_dict.pt`, `maleficnet_attacked_state_dict.pt`;
- `benign_injector_carrier_weights.npy` and `maleficnet_attacked_injector_carrier_weights.npy`: only the weight tensors used by the original MaleficNet carrier, excluding its final matching key;
- `benign_detector_weights.npy` and `maleficnet_attacked_detector_weights.npy`: all float32 state-dict tensors in the exact Model X-Ray `extract_weights_pytorch` order, including biases and running statistics;
- `injector_carrier_layout.json`, `detector_vector_layout.json`, `run_config.json`, `maleficnet.log`.

L'accuracy host prima/dopo viene estratta dal log quando il wrapper upstream la registra. La presenza dei file e il recupero byte-esatto attestano l'esecuzione di injector/extractor; non dimostrano ancora generalizzazione del detector.

## Limiti da mantenere nel report

MaleficNet usa un suo host CNN e CIFAR-10. Il confronto con E1/E2 su GHRP tiny-CNN può quindi combinare cambiamento del metodo di embedding, architettura e task. Per chiamarlo test di generalizzazione del solo embedding occorre mantenere host architecture e preprocessing allineati; altrimenti va chiamato OOD composito e interpretato come tale.
