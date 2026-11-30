# LEPA-QIM v0.1 — Layer-balanced Energy-Preserving Angular QIM

**Identificativo:** `layer-balanced-pairwise-angular-qim-v0.1`  
**Stato:** candidato implementato e corredato di test unitari; non ancora eseguito sui checkpoint reali e non ancora validato in validation/TEST. Non è un claim di priorità scientifica.

## Idea

Il QIM scalare standard quantizza singoli coefficienti. LPMP-QIM v0.1 quantizza il contrasto tra due pesi, ma questa idea è vicina alla famiglia dei metodi di difference contraction. Per distinguere meglio il nuovo candidato, LEPA-QIM codifica il bit nell'angolo polare di una coppia di coefficienti appartenenti allo stesso layer.

Per ogni coppia selezionata ((w_i,w_j)), definiamo:

[
r=\sqrt{w_i^2+w_j^2},\qquad
\theta=\operatorname{atan2}(w_j,w_i).
]

Sia (M\ge 4) il numero intero di livelli angolari e (\Delta_\theta=2\pi/M). Per il bit (b\in\{0,1\}) e un dither segreto (u\in[0,\Delta_\theta)), la quantizzazione angolare è:

[
\theta' =
\operatorname{wrap}_{[0,2\pi)}
\left[
u+\Delta_\theta
\left(
\operatorname{round}
\left(
\frac{\theta-u}{\Delta_\theta}-\frac{b}{2}
\right)+\frac{b}{2}
\right)
\right].
]

La ricostruzione è:

[
w_i'=r\cos\theta',\qquad w_j'=r\sin\theta'.
]

Pertanto:

[
(w_i')^2+(w_j')^2=w_i^2+w_j^2.
]

La norma L2 di ogni coppia selezionata resta invariata in aritmetica reale; di conseguenza resta invariata anche la norma L2 totale del layer, a meno degli arrotondamenti float32. Il decoder ricalcola gli stessi indici e dithers dalla chiave e decide quale dei due coset angolari è più vicino, aggregando le ripetizioni con voto di maggioranza. Non richiede il checkpoint benigno originale.

## Confronti e ipotesi da testare

Il pilot TRAIN confronta LEPA-QIM con `scalar-dithered-qim-v1` a capacità uguale (16 bit, 8 repliche) e distorsione relativa L2 media appaiata. La scelta di (M) avviene solo su un sottoinsieme TRAIN di calibrazione; le metriche vengono misurate su un sottoinsieme TRAIN disgiunto, usando le stesse realizzazioni AWGN per entrambi i metodi.

Il vantaggio teorico da verificare è la conservazione esatta dell'energia delle coppie/layer. Non implica automaticamente minore variazione dell'accuracy host: una rotazione locale dei pesi può comunque cambiare la funzione della rete. Bisogna misurare BER, recupero esatto, L2, norma L2 per layer, accuracy host, rilevabilità GF e prestazioni del detector.

## Letteratura da distinguere esplicitamente

QIM è una tecnica classica (Chen e Wornell, 2001), non un'invenzione del progetto. Esistono già applicazioni QIM ai pesi di DNN:
- Qin et al., *Reversible Quantization Index Modulation for Static Deep Neural Network Watermarking*, 2023, arXiv:2305.17879.
- Vasic et al., *Dual-Locking Learned AI Models: A PIN-Based Sparse QIM Watermarking and Adaptive Index Permutation Approach*, IEEE Transactions on Artificial Intelligence, 2026, DOI 10.1109/TAI.2025.3636862.
- Lyu et al., *Secure Difference Contraction Watermarking for Static Deep Neural Networks*, IEEE Transactions on Dependable and Secure Computing, 2026, DOI 10.1109/TDSC.2026.3681296.

Questi lavori impediscono di presentare come nuovo il solo fatto di applicare QIM ai pesi o di usare quantizzazione/dither su coefficienti di rete. Il lavoro deve confrontare LEPA-QIM con questi metodi e con LPMP-QIM; una rivendicazione di originalità può essere limitata alla specifica codifica su angolo di coppie e all'invariante di energia per layer soltanto dopo aver esaminato la formulazione completa dei lavori più vicini. Non usare “primo algoritmo” o “novità dimostrata” in questa fase.

## Esecuzione del pilot

```bash
ENV_PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
DATA_DIR="$HOME/mlsec-local/derived/e4_qim/dataset_v1"
E1_SUMMARY="$HOME/mlsec-local/datasets/ghrp_zoos/d1_uniform_real/extraction_summary.json"

"$ENV_PY" -m pytest tests/test_e5_lepa_qim.py -q

"$ENV_PY" scripts/e5/run_lepa_qim_train_pilot.py \
  --weights "$DATA_DIR/weights.npy" \
  --manifest "$DATA_DIR/e4_source_manifest.csv" \
  --extraction-summary "$E1_SUMMARY" \
  --out-dir "$HOME/mlsec-local/runs/e5/lepa_qim_train_pilot_v1"
```

Il pilot seleziona per default 128 identità TRAIN per calibrazione e 256 identità TRAIN disgiunte per diagnostica. Non accede a validation o TEST, non addestra detector e non misura accuracy host. L'output è write-once. Il suo risultato non è il risultato finale del progetto.
