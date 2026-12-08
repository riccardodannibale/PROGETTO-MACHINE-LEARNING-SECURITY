# Diagnostic Model X-Ray sulla coppia MaleficNet del progetto

## Scopo

Il gruppo ha già eseguito la pipeline upstream MaleficNet su un DenseNet121 e ha verificato il recupero byte-per-byte del payload inerte. Questo script aggiunge il passaggio non ancora svolto: valutare se il detector Siamese di Model X-Ray, addestrato sui checkpoint STL10 del progetto con X-LSB, assegna uno score più "stego" al DenseNet121 MaleficNet rispetto al checkpoint benigno corrispondente.

È una **diagnostica post-freeze su una sola coppia**. Non modifica E1/E2 e non accede alle righe TEST. Non è la riproduzione completa dell'Experiment 2.5 del paper.

## Input richiesti

Servono due file che contengano i `state_dict` PyTorch:

- checkpoint benigno DenseNet121, salvato prima dell'iniezione;
- checkpoint DenseNet121 dopo l'iniezione MaleficNet e il fine-tuning.

I due checkpoint devono avere la stessa architettura e lo stesso ordinamento dei tensori float32. Lo script usa il flattener originale di Model X-Ray (`extract_weights_pytorch`), controlla l'hash del layout ordinato dei tensori e rifiuta coppie non allineate. Per rendere i file caricabili in modo sicuro, esportarli come semplici state dict:

```python
torch.save(model.state_dict(), "densenet121_state_dict.pt")
```

Non usare un file contenente un oggetto Python arbitrario serializzato. I payload del progetto restano sintetici e inerti.

## Esecuzione

Dal root della repository, dopo aver eseguito `scripts/setup_linux.sh`:

```bash
PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
OUT="$HOME/mlsec-local/runs/modelxray_maleficnet_dense121_pair_x23"

"$PY" scripts/run_modelxray_on_maleficnet_pair.py \\
  --benign-checkpoint "/percorso/al/densenet121_benign_state_dict.pt" \\
  --maleficnet-checkpoint "/percorso/al/densenet121_maleficnet_state_dict.pt" \\
  --out-dir "$OUT" \\
  --x-anchors 23 \\
  --n-repeats 10
```

Il detector viene addestrato su tre identità TRAIN per fit.

Se un'esecuzione si interrompe, rilancia lo stesso comando, con gli stessi input e la stessa directory OUT, aggiungendo --resume. Il runner verifica che configurazione, hash dei checkpoint, dataset, split, anchor e numero di ripetizioni coincidano; poi salta soltanto i fit già salvati integralmente. Non cancellare né rinominare i file parziali prima della ripresa.

Per evitare accumulo di memoria TensorFlow su run lunghi, si può isolare ogni fit in un processo Python distinto con `--only-fit X REPEAT` (REPEAT parte da 0). Dopo un'interruzione OOM, per completare il caso corrente qui descritto (X=1 e X=2 già completati; X=3 completato per repeat 0–2), eseguire dal root:

```bash
for REP in $(seq 3 9); do
  "$PY" scripts/run_modelxray_on_maleficnet_pair.py \\
    --benign-checkpoint "$BASE/benign_state_dict.pt" \\
    --maleficnet-checkpoint "$BASE/maleficnet_attacked_state_dict.pt" \\
    --out-dir "$OUT" --x-anchors 1 2 3 23 --n-repeats 10 \\
    --resume --only-fit 3 "$REP" || exit $?
done
for REP in $(seq 0 9); do
  "$PY" scripts/run_modelxray_on_maleficnet_pair.py \\
    --benign-checkpoint "$BASE/benign_state_dict.pt" \\
    --maleficnet-checkpoint "$BASE/maleficnet_attacked_state_dict.pt" \\
    --out-dir "$OUT" --x-anchors 1 2 3 23 --n-repeats 10 \\
    --resume --only-fit 23 "$REP" || exit $?
done
```

Ogni processo salva il proprio fit e termina, restituendo al sistema operativo la memoria allocata; `FIT_PROGRESS.json` mostra l'avanzamento e `DIAGNOSTIC_COMPLETE.json` compare soltanto quando tutti i 40 fit sono presenti. Le soglie sono calibrate separatamente per centroid e 1-NN sulle 200 identità E1 VALIDATION e poi mantenute fisse per la coppia esterna. Il default X=23 è scelto perché è la condizione X-LSB con controllo ID positivo forte nel nostro E1. Si possono aggiungere `--x-anchors 1 2 3` per un confronto esplorativo con le intensità basse considerate nel paper, ma in questa collezione E1 tali intensità non offrono un controllo ID positivo efficace.

Per il target MaleficNet, lo script segue la pipeline di preprocessing upstream dell'Experiment 2.5: rappresentazione Grayscale-Fourpart a 50×50 e ridimensionamento PIL bicubico a 100×100. I checkpoint E1 per supporto e validation seguono invece il runner E1 congelato.

**Confondente da dichiarare:** il detector è addestrato su piccole CNN STL-10 E1 (2.864 pesi per checkpoint), mentre il target è DenseNet121. Un risultato negativo rifletterebbe quindi uno shift combinato di famiglia di embedding, architettura e rappresentazione; non isolerebbe l'effetto MaleficNet. È un caso di trasferimento diagnostico coerente con la domanda OOD, non un confronto controllato fra soli embedding.

## Risultato del run completato

Il run post-freeze del gruppo è completato: 40 fit, dieci per anchor X=1, 2, 3 e 23, con 80 righe score (centroid e 1-NN). Il riepilogo aggregato è pubblicato in [results/maleficnet_pair_diagnostic_v1/README.md](../results/maleficnet_pair_diagnostic_v1/README.md), con i dati macchina in `summary.json`.

A X=23 la validation E1 è discriminativa (AUROC media 0,883 centroid e 0,802 1-NN), ma nessuno dei dieci fit separa correttamente la coppia target; la differenza media di score MaleficNet−benign è lievemente negativa. A X=1–3 le AUROC di validation sono circa 0,50, quindi questi anchor non sono controlli positivi efficaci nella collezione E1. Il risultato è limitato a una coppia e non va interpretato come una stima generale di rilevabilità MaleficNet.

## Interpretazione obbligatoria

La valutazione contiene un solo checkpoint benigno e un solo checkpoint MaleficNet. Le ripetizioni cambiano supporto/inizializzazione del detector, **non** il numero di modelli MaleficNet indipendenti. Perciò gli output riportano:

- score benigno e score MaleficNet per ogni fit;
- differenza appaiata `score_maleficnet - score_benign`;
- soglia calibrata solo su validation;
- decisioni per ciascuno dei due checkpoint;
- AUROC di validation come controllo ID del singolo fit.

Non vengono calcolate AUROC, TPR o FPR sul target a due checkpoint: non sarebbero stime valide di una popolazione. Anche una separazione coerente tra i due file sarebbe evidenza diagnostica su quel singolo DenseNet121, non una conferma generale del claim OOD del paper. I risultati vanno descritti come follow-up esplorativo e non vanno aggiunti alle metriche ufficiali E1/E2.

Gli output rimangono nella directory locale indicata da `--out-dir`. Il file `run_config.json` registra hash dei checkpoint, vettori flattenati, layout dei tensori, sorgente E1 e commit upstream. Non pubblicare checkpoint o payload senza averne verificato licenze e contenuti.
