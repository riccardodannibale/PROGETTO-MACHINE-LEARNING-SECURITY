# LPMP-QIM: pilot TRAIN-only e calibrazione

Questo pilot confronta `layer-balanced-pair-sum-qim-v0.1` con il comparator già esistente `scalar-dithered-qim-v1`.

## Dati e isolamento

Il runner richiede la matrice E4 `weights.npy`, il manifest `e4_source_manifest.csv` e l'`extraction_summary.json` E1 che contiene la firma ordinata dei parametri. Il manifest deve avere `row_index` e `split` (più facoltativamente `source_pool` e `checkpoint_sha256`).

Il codice seleziona due sottoinsiemi disgiunti solo da `split=train`:
- 128 identità TRAIN per calibrare le scale per layer e selezionare il moltiplicatore LPMP che approssima la distorsione media del baseline scalar-QIM;
- 256 identità TRAIN separate per il pilot diagnostico.

Il runner non indicizza vettori VALIDATION o TEST. Questo è un pilot di fattibilità, non la valutazione finale e non allena alcun detector.

## Comando

```bash
ENV_PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
DATA_DIR="$HOME/mlsec-local/derived/e4_qim/dataset_v1"
E1_SUMMARY="$HOME/mlsec-local/datasets/ghrp_zoos/d1_uniform_real/extraction_summary.json"

"$ENV_PY" -m pytest tests/test_e5_lpmp_qim.py tests/test_e5_lpmp_qim_pilot.py -q

"$ENV_PY" scripts/e5/run_lpmp_qim_train_pilot.py \
  --weights "$DATA_DIR/weights.npy" \
  --manifest "$DATA_DIR/e4_source_manifest.csv" \
  --extraction-summary "$E1_SUMMARY" \
  --out-dir "$HOME/mlsec-local/runs/e5/lpmp_qim_train_pilot_v1"
```

L'output è write-once: scegliere una directory nuova. Il file di configurazione salva indici, hash, scale TRAIN, gamma selezionato e separazione calibration/diagnostic.

## Criterio di interpretazione

Il gamma LPMP è selezionato esclusivamente sulla calibrazione TRAIN per avvicinare la distorsione L2 media del QIM scalare. Il sottoinsieme diagnostico TRAIN misura BER, recupero esatto e distorsione sotto AWGN, con la stessa realizzazione di rumore per i due metodi. La somiglianza di L2 non dimostra equivalenza percettiva o di utility: l'accuracy dei modelli host, le statistiche per layer, il detector e una nuova valutazione held-out restano esperimenti separati.

Non promuovere i risultati di questo pilot a risultati finali e non usare il TEST E4 già consumato.
