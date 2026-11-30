# E4 — Preflight del test set held-out

**Stato della consegna:** il preflight descritto in questa pagina è stato superato prima dell'apertura del TEST il 30 novembre 2026. La valutazione held-out successiva è stata completata; i risultati aggregati sono in [results/e4/heldout_test_v1](../../results/e4/heldout_test_v1/README.md) e la procedura/esito finale è in [E4 TEST evaluation](E4_TEST_EVALUATION.md). Questa pagina conserva la specifica del controllo pre-test: non è un'istruzione a ripetere il preflight per la consegna già valutata.

Questo controllo verifica che l'esperimento E4 sia pronto per valutare una sola volta lo split TEST. **Non esegue l'evaluazione e non legge né indicizza vettori di peso TEST.**

## Comando

Dopo aver aggiornato il repository:

\`\`\`bash
git pull --ff-only origin main
ENV_PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
"$ENV_PY" scripts/e4/preflight_e4_test_evaluation.py
\`\`\`

I percorsi predefiniti corrispondono agli artefatti locali usati per il training:

- dataset E4: \`~/mlsec-local/derived/e4_qim/dataset_v1\`
- Detector A: \`~/mlsec-local/runs/e4/detector_a_xlsb_x23_v1\`
- Detector B/C: \`~/mlsec-local/runs/e4/detectors_bc_qim_v1\`

Per installazioni con directory differenti sono disponibili \`--e4-data-dir\`, \`--manifest-dir\`, \`--detector-a-dir\`, \`--detectors-bc-dir\` e \`--report\`.

## Cosa viene verificato

1. Hash SHA-256 dei manifest congelati, del manifest sorgente E4 e del file \`weights.npy\`; vengono controllati anche forma e dtype dell'array tramite memory map, senza indicizzarne le righe.
2. Dimensioni degli split congelati: 3.583 TRAIN, 767 VALIDATION e 769 TEST.
3. Presenza dei 30 fit (10 ciascuno per A, B e C), file di inferenza e checksum degli artefatti esportati.
4. Soglie di A (calibrate su E1 validation) e B/C (calibrate su E4 validation pulita, eta=0), con i due metodi di scoring e i target FPR 1% e 5%.
5. Seed e support set di B/C, incluse selezione PCG64, assegnazione eta di C e appaiamento B/C.
6. Hash dei runner di training, del generatore dati, del canale AWGN e del modulo QIM rispetto ai run manifest originali; commit del submodule ModelXRay.

Il file \`weights.npy\` viene letto sequenzialmente per verificarne l'hash congelato: questo controllo di integrità non interpreta né carica singoli vettori TEST. Il report registra esplicitamente zero righe indicizzate e zero vettori TEST caricati.

## Esito e interpretazione

Un esito valido riporta:

- \`status: ready_for_held_out_test_evaluation\`
- \`eligible_to_open_test_split: true\`
- \`test_vectors_accessed: false\`

Un errore interrompe il preflight: non correggere o rigenerare a mano i file di training e non rilanciare i training. L'errore va diagnosticato rispetto agli artefatti congelati.

Questo preflight **non** produce metriche TEST e non equivale al completamento di E4. I risultati held-out saranno dichiarati solo dopo l'esecuzione dell'evaluator dedicato.
