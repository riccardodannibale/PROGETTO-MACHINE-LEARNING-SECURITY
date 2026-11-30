# E4 — Riepilogo della valutazione held-out TEST

**Data di esecuzione:** 30 novembre 2026  
**Protocollo:** e4_qim_model_xray_noise_robustness_v1  
**Split:** 769 identità sorgente TEST  
**Detector:** A, B e C; 10 fit indipendenti per detector  
**Condizioni AWGN:** eta = 0, 0.005, 0.0075, 0.01, 0.02  
**Intervalli:** bootstrap percentile al 95%, 10.000 repliche, seed 20261129, ricampionamento appaiato per identità sorgente.

## File pubblicati

| File | Contenuto |
|---|---|
| detector_centroid_fpr05_summary.csv | Metriche aggregate del detector centroid per A/B/C e cinque livelli eta; soglie congelate corrispondenti al target FPR 5%. |
| detector_paired_bc_auroc.csv | Differenze appaiate C−B di AUROC per centroid e 1-NN con intervalli bootstrap al 95%. |
| detector_paired_bc_auprc.csv | Differenze appaiate C−B di AUPRC per centroid e 1-NN con intervalli bootstrap al 95%. |
| decoder_summary.csv | BER, recupero esatto e distorsione relativa L2 del payload QIM. |
| host_function_summary.csv | Accuracy host benign/stego e differenza appaiata sotto AWGN. |

Le AUROC/AUPRC aggregate dei detector sono medie aritmetiche dei dieci fit; i conteggi a soglia sono medie dei voti binari dei singoli fit con soglia congelata sulla validation. I delta di accuracy nel CSV host sono frazioni di accuracy: moltiplicare per 100 per ottenere punti percentuali. I CSV qui pubblicati sono riepiloghi per consegna, non sostituiscono gli output completi per checkpoint.

## Interpretazione

- Le AUROC centroid dei tre detector sono prossime a 0.50 in tutte le condizioni; gli intervalli al 95% includono 0.50.
- Non emerge un vantaggio sistematico del detector C noise-aware rispetto al detector B clean.
- Il decoder recupera tutti i payload per eta 0 e 0.005; il recupero esatto scende al 52.02% per eta 0.01 e a 0% per eta 0.02.
- La differenza di accuracy host tra stego+AWGN e benign+la stessa realizzazione AWGN è molto piccola nel campione valutato. L'accuracy assoluta media resta intorno al 21.3%.

## Output completi e riproducibilità

L'esecuzione locale completa ha prodotto anche score per checkpoint, metriche per fit, predizioni decoder/host, configurazione e registro test_access_ledger.json nella directory:

$HOME/mlsec-local/runs/e4/e4_heldout_test_v1/

Questi file dettagliati e i 30 bundle dei detector non sono inclusi in Git perché i dati sorgente, i pesi e gli artefatti locali sono mantenuti fuori dal repository. Conservare l'intera directory locale come archivio dell'esecuzione. Non rilanciare il runner sullo stesso output write-once.

Per metodologia, formule di aggregazione, dettagli bootstrap e limiti, consultare la [relazione finale](../../../report/final_report.md), sezione 11.5.
