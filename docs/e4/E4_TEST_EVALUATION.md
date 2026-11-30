# E4 — Valutazione held-out finale

Il runner **scripts/e4/evaluate_e4_test.py** valuta lo split E4 TEST dopo aver ripetuto il preflight nel medesimo processo. Non addestra nuovamente i detector e non modifica le soglie. Il controllo finale conserva la separazione fra metriche detector, recupero QIM e funzione dei modelli host.

## Input locali richiesti

Il runner usa:

- il dataset E4 in **~/mlsec-local/derived/e4_qim/dataset_v1**;
- i 10 fit di Detector A in **~/mlsec-local/runs/e4/detector_a_xlsb_x23_v1**;
- i 10 fit di Detector B/C in **~/mlsec-local/runs/e4/detectors_bc_qim_v1**;
- le due directory sorgente originali GHRP dei pool fixed_seed e random_seed, che possono essere passate direttamente perché contengono dataset.pt; in alternativa sono accettati gli output di estrazione con extraction_summary.json;
- la directory di estrazione E1 **d1_uniform_real**, il cui extraction_summary.json fornisce sia la firma architetturale di riferimento (2864 parametri) sia il source_root del pool uniforme;
- il file **dataset.pt** del source_root E1, fissato allo stesso SHA-256 usato nel precedente audit host QIM/AWGN. Il runner lo individua dal source_root E1; --dataset può essere usato soltanto per indicare una copia identica con lo stesso hash.

Per localizzarle senza aprire il test set:

~~~bash
DATA_ROOT="$HOME/mlsec-local/datasets/ghrp_zoos"
find "$DATA_ROOT" -name extraction_summary.json -type f -print
find "$DATA_ROOT" -name dataset.pt -type f -print

FIXED_SOURCE="$DATA_ROOT/tune_zoo_stl_small_hyperparameter_10_fixed_seeds"
RANDOM_SOURCE="$DATA_ROOT/tune_zoo_stl_small_hyperparameter_10_random_seeds"
E1_EXTRACTION="$DATA_ROOT/d1_uniform_real"

test -f "$FIXED_SOURCE/dataset.pt"
test -f "$RANDOM_SOURCE/dataset.pt"
test -f "$E1_EXTRACTION/extraction_summary.json"
~~~

Se in precedenza è stato usato un valore personalizzato di MODELXRAY_GHRP_DIR, sostituire DATA_ROOT con quel percorso.

## 1. Dry-run: nessun vettore TEST viene letto

Impostare i due percorsi ottenuti dal comando precedente:

~~~bash
DATA_ROOT="$HOME/mlsec-local/datasets/ghrp_zoos"
ENV_PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
FIXED_SOURCE="$DATA_ROOT/tune_zoo_stl_small_hyperparameter_10_fixed_seeds"
RANDOM_SOURCE="$DATA_ROOT/tune_zoo_stl_small_hyperparameter_10_random_seeds"
E1_EXTRACTION="$DATA_ROOT/d1_uniform_real"

"$ENV_PY" -m pytest tests/ -q
"$ENV_PY" scripts/e4/evaluate_e4_test.py --fixed-extraction-dir "$FIXED_SOURCE" --random-extraction-dir "$RANDOM_SOURCE" --e1-extraction-dir "$E1_EXTRACTION" --dry-run
~~~

Il dry-run ripete il preflight, richiede un working tree Git pulito, verifica i due source_root, confronta la firma dei parametri con E1, controlla SHA-256 del dataset.pt di riferimento e la stessa selezione di 256 immagini usata nel precedente pilot (seed 2026). Inoltre verifica la presenza dei 769 percorsi checkpoint TEST e dei relativi params.json tramite soli controlli filesystem: non legge il contenuto dei checkpoint. Non indicizza weights.npy nello split TEST.

Se il file dataset.pt di E1 si trova in una posizione differente, il runner lo legge dal source_root registrato in extraction_summary.json. In alternativa aggiungere **--dataset "/percorso/completo/dataset.pt"**, ma il file deve avere lo SHA-256 congelato dal pilot: una versione diversa viene rifiutata.

## 2. Esecuzione held-out

Solo dopo un dry-run riuscito, eseguire una volta:

~~~bash
"$ENV_PY" scripts/e4/evaluate_e4_test.py --fixed-extraction-dir "$FIXED_SOURCE" --random-extraction-dir "$RANDOM_SOURCE" --e1-extraction-dir "$E1_EXTRACTION" --execute-held-out-test
~~~

Il runner crea la directory write-once:

**~/mlsec-local/runs/e4/e4_heldout_test_v1**

e registra test_access_ledger.json prima di indicizzare i vettori TEST. Rifiuta una directory di output già esistente: non sovrascrive i risultati e non consente una seconda esecuzione esplorativa sullo stesso output. Se l'esecuzione si interrompe dopo la creazione del ledger, non rilanciarla alla cieca; conservare directory e log e diagnosticare l'interruzione prima di decidere come procedere.

## Protocollo applicato

- 769 identità TEST e cinque livelli eta = 0, 0.005, 0.0075, 0.01, 0.02.
- QIM: 16 bit, 8 ripetizioni, gamma 0,05, payload deterministico derivato dal row_index.
- AWGN con seed e dominio TEST=200 congelati; la stessa realizzazione è applicata alla coppia benign/stego e le stesse immagini GF sono condivise tra tutti i 30 fit.
- Soglie specifiche di ciascun fit e scoring method, calibrate esclusivamente su validation: E1 validation per A, E4 validation pulita (eta=0) per B/C. Regola di decisione stretta score > threshold; nessuna ricalibrazione sul test.
- Detector: metriche per fit e aggregate a 10 fit indipendenti. AUROC/AUPRC aggregate sono la media aritmetica delle 10 metriche fit-level; TPR/FPR/FNR/balanced accuracy sono la media dei voti binari dei 10 fit alle rispettive soglie congelate. Il bootstrap ricampiona le stesse identità per tutti i fit e ne mantiene l'appaiamento.
- Intervalli bootstrap percentile al 95%, 10.000 repliche, seed 20261129, unità di ricampionamento identità sorgente; stratificazione source_pool × RMS decile, con confini dei decili calcolati solo sullo split TRAIN. Le stesse identità ricampionate vengono riutilizzate per tutti i livelli di rumore e per il confronto appaiato C−B.
- Decoder: BER, exact recovery e distorsione relativa L2, riportate separatamente dalle metriche detector.
- Funzione host: ricostruzione verificata di ogni checkpoint TEST, confronto bit-esatto con la riga di weights.npy e accuracy sullo stesso campione deterministico di 256 immagini STL-10 validation.

## Artefatti prodotti

| File | Contenuto |
|---|---|
| detector_scores_per_checkpoint.csv.gz | Score e predizioni di ciascun fit, checkpoint, eta e metodo |
| detector_metrics_per_fit.csv | AUROC, AUPRC, TPR, FPR, FNR e balanced accuracy per fit |
| detector_metrics_aggregate.csv | Metriche aggregate con CI 95% |
| detector_paired_BC_differences.csv | Differenze appaiate C−B e CI 95% |
| decoder_per_checkpoint.csv | BER, exact recovery e distorsione per identità |
| decoder_summary_with_ci.csv | Riepilogo decoder con bootstrap CI |
| host_function_per_checkpoint.csv | Accuracy host e distorsione per checkpoint |
| host_function_summary_with_ci.csv | Riepilogo funzione host con bootstrap CI |
| test_evaluation_config.json | Protocollo, versioni, commit, hash, stratificazione e provenienza |
| test_access_ledger.json | Registro di accesso e completamento del test |

I dati sorgente, i pesi e i checkpoint originali restano fuori dal repository.

## Esito della valutazione di consegna (30 novembre 2026)

La procedura descritta sopra è stata eseguita sullo split TEST congelato e il runner ha terminato con `E4 HELD-OUT TEST EVALUATION COMPLETED`. Sono stati valutati tutti i 30 fit, tutte le 769 identità TEST e i cinque livelli eta previsti; l'audit della funzione host è terminato su tutti i 769 checkpoint. Le soglie di validation non sono state modificate.

I risultati sono disponibili localmente in **~/mlsec-local/runs/e4/e4_heldout_test_v1**. Le sintesi principali indicano:
- AUROC centroid tra 0,498985 e 0,501843 per A/B/C sulle cinque condizioni; gli intervalli al 95% includono 0,50. Non emerge capacità discriminativa utile sul QIM testato né un vantaggio sistematico del training noise-aware.
- BER del decoder da 0% a eta=0 e 0,005 a 44,124% a eta=0,02; il recupero esatto scende dal 100% allo 0%.
- Differenza di accuracy host stego−benigno molto piccola sulle 256 immagini STL-10 validation del controllo, con accuracy assoluta media intorno al 21,3%.

La suite automatica eseguita prima dell'apertura del TEST ha riportato 48 test superati e 63 warning di deprecazione. La sintesi scientifica e le tabelle sono riportate nella sezione 11.5 di `report/final_report.md`. I CSV completi, il registro di accesso e i bundle dei 30 fit restano nella directory locale e non sono pubblicati nel repository. I riepiloghi aggregati selezionati per la consegna sono invece versionati in [results/e4/heldout_test_v1/](../../results/e4/heldout_test_v1/); questo sottoinsieme non sostituisce le predizioni raw o il registro completo.

**Non rilanciare la valutazione sullo stesso output.** Il runner è write-once e rifiuta una directory già esistente; questa documentazione descrive il protocollo eseguito e può essere usata come riferimento per una futura replica indipendente, con un nuovo ambiente e una nuova destinazione di output.
