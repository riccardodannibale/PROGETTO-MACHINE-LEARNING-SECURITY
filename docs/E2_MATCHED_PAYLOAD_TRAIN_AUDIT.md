# E2 — Audit TRAIN-only a payload nominale appaiato

**Data:** 7 dicembre 2026.
**Tipo:** audit esplorativo post-freeze; non confermativo.

## Perimetro

Sono state usate le stesse 20 identità TRAIN dell'audit geometrico L2, selezionate con seed 42 e repeat 0. Nessun detector è stato addestrato o valutato. Validation e TEST non sono stati letti.

## Metodo

Per ogni checkpoint è stato generato un messaggio sintetico deterministico di 16 bit. Lo stesso messaggio è stato codificato con:

- X-LSB upstream, con X=23 e ripetizione del messaggio per riempire gli slot disponibili;
- spread-spectrum educativo, con 16 codici ortogonali.

Per vettori di 2.864 pesi, X-LSB utilizza 65.872 slot, pari a 8.234 byte e 4.117 ripetizioni del messaggio di 2 byte. L'estrattore upstream ha verificato il recupero esatto dell'intera sequenza. Il decoder spread ha recuperato esattamente i medesimi 16 bit.

Per ogni identità, alpha dello spread è stato impostato in modo da appaiare la norma L2 relativa alla perturbazione X-LSB.

## Risultati

| Misura | Risultato |
|---|---:|
| Identità TRAIN | 20 |
| Messaggio comune | 16 bit |
| Ripetizioni X-LSB | 4.117 |
| Recupero esatto X-LSB | 20/20 |
| Recupero esatto spread | 20/20 |
| L2 relativa media X-LSB | 0,300600920012 |
| L2 relativa media spread | 0,300600920072 |
| Massimo scarto L2 assoluto | 1,42 × 10⁻⁹ |
| Coseno medio tra perturbazioni | -0,001930 |

I checksum degli output sono stati verificati con esito positivo.

## Interpretazione e limiti

Il controllo appaia la lunghezza nominale del messaggio e la norma L2 relativa, e verifica il recupero esatto in entrambe le codifiche.

Non appaia la ridondanza: X-LSB ripete il messaggio 4.117 volte, mentre spread-spectrum distribuisce i 16 bit su 16 codici ortogonali. Le geometrie delle perturbazioni restano differenti.

L'audit non valuta detector, robustezza, stealth o utilità del modello. Non corregge retroattivamente le AUROC ufficiali E2 e non costituisce un nuovo esperimento confermativo. I TEST già aperti non sono stati riutilizzati.

## Riproduzione

Eseguire dalla root del repository:

`python scripts/e2_matched_payload_train_audit.py`

Output: `results/e2_matched_payload_train_v1/`

Lo script registra hash delle fonti, delle identità, della configurazione e degli output.
