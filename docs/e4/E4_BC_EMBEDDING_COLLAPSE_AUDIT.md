# E4 B/C — Audit diagnostico degli embedding

Data: 7 dicembre 2026.
Tipo: analisi post hoc descrittiva, non confermativa.

## Perimetro

Sono stati analizzati i supporti TRAIN già esportati nei 20 fit ufficiali: 10 per B e 10 per C. Non è stato eseguito nuovo training. L'audit non ha letto validation o TEST.

Script: scripts/e4/audit_e4_bc_embedding_collapse.py
Risultati: results/e4/embedding_collapse_audit_v1/

## Metodo

Per ogni fit sono state confrontate le distanze euclidee al quadrato tra:
- coppie benign/stego dello stesso checkpoint;
- campioni della stessa classe di checkpoint differenti;
- campioni di classe diversa di checkpoint differenti.

L'indicatore principale è il rapporto tra la terza e la seconda distanza media. Un rapporto vicino a 1 indica assenza di separazione tra le classi secondo questa misura.

## Risultati

| Detector | Rapporto medio | Deviazione standard | Minimo | Massimo |
|---|---:|---:|---:|---:|
| B | 0,999558 | 0,000867 | 0,997424 | 1,000316 |
| C | 0,999746 | 0,000912 | 0,997968 | 1,001495 |

Le distanze tra classi diverse e checkpoint differenti sono praticamente uguali a quelle tra campioni della stessa classe e checkpoint differenti. Le coppie dello stesso checkpoint sono invece molto più vicine.

Il risultato è coerente con embedding che conservano la somiglianza dell'identità sorgente, senza separare efficacemente le classi watermark.

## Interpretazione e limiti

La diagnosi è coerente con le AUROC di validation già documentate nella sezione 11.3 del report, prossime al caso per entrambi i detector.

Questo audit descrive i supporti di training: non dimostra la generalizzazione e non sostituisce la validation o il TEST. Non identifica una causa radice unica e non dimostra l'efficacia o l'inefficacia generale del noise-aware training.

La variabile interna val_loss del runner usa gli stessi sei supporti del training, non una validation indipendente. Le metriche esterne da considerare restano quelle delle 767 identità E4 VALIDATION.

La remediation E4 resta inconclusiva: non è stata dimostrata una condizione QIM positiva e rilevabile che consenta di misurare il recupero del detector C.

Nessun protocollo congelato è stato modificato e il TEST non è stato riaperto.

## Riproduzione

Dalla root del repository, eseguire:

python scripts/e4/audit_e4_bc_embedding_collapse.py
