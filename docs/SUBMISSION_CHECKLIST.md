# Checklist di consegna

Repository canonica: `main`. La revisione post-consegna è isolata nel branch `revision/e4-e5-claims-and-docs`, creato dal tag `v1.4.3-consegna`; `main` e il tag non vengono modificati da questa revisione.

## Contenuto della consegna

- [x] Codice e test automatici E1–E5.
- [x] Submodule Model X-Ray fissato a `a880e332f556fc71faf8d3753931005d5d019339`.
- [x] Manifest, split e protocolli congelati.
- [x] Risultati aggregati pubblici E1–E5, con limiti di provenienza dichiarati.
- [x] Relazione scientifica Markdown aggiornata al 12 dicembre 2026, includendo il follow-up E1 `paper_distinct`.
- [ ] Rigenerare e verificare `Beyond_the_X-Ray_final_report.pdf` dopo le correzioni E4/E5 di questa revisione.
- [x] Riepiloghi aggregati E2 matched-L2 ed E4 TRAIN-only aggiunti sotto `results/`.
- [x] README essenziale e guida operativa `REPRODUCIBILITY.md` aggiornati.
- [x] Licenza e metadati di citazione.

## Verifiche registrate

**Snapshot pre-semplificazione — commit `21a53bfa` (6 dicembre 2026)**

- [x] Branch `main` e working tree pulito.
- [x] Submodule sul commit fissato.
- [x] `pip check`: nessuna dipendenza rotta.
- [x] QA read-only dei riepiloghi E2/E3: OK.
- [x] Suite automatica: **53 test superati**, 63 `DeprecationWarning` non bloccanti.

**PR #30 — branch di revisione, commit `e5394b6`**

- [x] `pip check` OK e QA E2/E3 OK.
- [x] Suite automatica: **53 test superati in 31,06 secondi**, 63 warning non bloccanti.
- [x] PDF della relazione rigenerato dopo le modifiche Markdown e incluso nella PR.

**Verifica post-merge — commit `3ee15d7509592f60c6cf4941e8488c51e7a4adcb`**

- [x] Verifica eseguita su `main`, working tree pulito e branch temporaneo eliminato.
- [x] Submodule fissato; import e dipendenze OK; `pip check` senza errori.
- [x] QA read-only E2/E3 OK.
- [x] `bash scripts/check_setup.sh`: **53 test superati in 27,27 secondi**, 63 warning non bloccanti; esito `All submission checks completed successfully`.


## Correzioni scientifiche e follow-up dell'8 dicembre 2026

- [x] Discrepanza E1 X=8/16 rispetto al preprint v1 descritta esplicitamente; X/32 ed embedding rate resi confrontabili.
- [x] Smoke test upstream MaleficNet distinta chiaramente dall'encoder educativo E2.
- [x] Pipeline upstream MaleficNet verificata end-to-end su un DenseNet121 con payload sintetico inerte di 256 byte e recupero byte-per-byte.
- [x] Diagnostica Model X-Ray sulla coppia DenseNet121 eseguita: 40 fit, anchor X=1/2/3/23, soglie calibrate su E1 VALIDATION. Il risultato è case study su una sola coppia, non una stima OOD di popolazione.
- [x] Pilot payload-correlation E1 `e1_paired` TRAIN-only completato: 40/40 fit, X=8/23, cinque ripetizioni e 2.000 bootstrap replicates. Aggregati e payload inerti pubblicati.
- [x] Ablation E1 `paper_distinct` TRAIN-only completata il 9 dicembre: 360/360 fit, X=8/16/23, 30 ripetizioni, supporto 3+3 distinto. 144 righe AUROC e tre contrasti preregistrati con 2.000 bootstrap pubblicati.
- [x] SHA-256 dei file pubblicati nel bundle `results/e1/payload_correlation_paper_distinct_20261209/` verificati; payload inerti inclusi nel versionamento.
- [x] Interpretazione inserita: forte dipendenza dalla sequenza esattamente allineata; confronto upstream-like `batch_A` vicino al caso a X=8. La causa della discrepanza X=8/16 resta aperta; non è rivendicata una spiegazione dimostrata.
- [x] E1 VALIDATION/TEST ed E4/E5 TEST non sono stati usati nel pilot payload-correlation; split e metriche ufficiali congelate sono invariati.

## Tag e snapshot pubblicati

- [x] `v1.2-consegna` è conservato e punta al commit `21a53bfa1b2961ddeeca20cc52e6f5e34c9c5a7e`.
- [x] `v1.3-consegna` è un tag Git annotato pubblicato su GitHub e punta al commit `9b73d509ef63c4bfe9db84ef3a54d2edba1cf3eb`.
- [x] `v1.4.2-consegna` punta allo snapshot precedente all'integrazione dell'ablation E1 (`c8db46d`).
- [x] Sul commit `171733b` (8 dicembre 2026) `bash scripts/check_setup.sh` ha completato con **53 test superati**. I commit successivi hanno aggiunto un runner diagnostico e due test unitari, oltre a modifiche a report/README/slide; l'intera suite deve essere rieseguita dopo il pull.
- [ ] Aggiornare il tag di consegna soltanto dopo test, rigenerazione e revisione visiva dei due PDF; `v1.3-consegna` non identifica i risultati integrati l'8 dicembre 2026.

Nota: un tag Git non equivale a una GitHub Release. Il tag `v1.3-consegna` è presente nella pagina Tags; non è stata creata una Release associata.

## Presentazione orale

- [x] Sorgente LaTeX Beamer aggiunto in `presentation/main.tex`.
- [ ] Ricompilare `presentation/main.pdf` dalla sorgente LaTeX aggiornata e controllare visivamente tutte le slide.
- [ ] Rigenerare `Beyond_the_X-Ray_final_report.pdf` dopo l'ultimo aggiornamento di `report/final_report.md`.
- [ ] Sostituire i due PDF tracciati soltanto dopo la revisione visiva.


## Stato della revisione documentale del pilot

- [x] README, report, protocollo E1 payload-correlation, README degli artefatti e sorgente slide aggiornati per riflettere il pilot `e1_paired` e l'ablation `paper_distinct`, mantenendo distinti i due support design.
- [ ] Ricompilare localmente i PDF del report e della presentazione: i file PDF tracciati non vengono aggiornati dalla modifica delle sorgenti Markdown/LaTeX.
- [ ] Eseguire `bash scripts/check_setup.sh` sul commit finale e registrare il risultato reale.
- [ ] Controllare `sha256sum -c SHA256SUMS` nella cartella del pilot e verificare che entrambi i payload binari siano versionati.
- [ ] Creare/aggiornare il tag di consegna soltanto dopo il completamento dei controlli sopra.

## Branch remoti

- [x] PR #32 chiusa; le modifiche documentali sono state portate direttamente su `main`.
- [x] Branch remoto di revisione `revision/e4-e5-claims-and-docs` creato dal tag `v1.4.3-consegna`; `main` e il tag restano invariati.

## Controllo finale dal clone locale

    git switch main
    git pull --ff-only origin main
    git submodule update --init --recursive
    git status --short
    bash scripts/check_setup.sh
    git log -1 --oneline
    git submodule status --recursive

Il working tree deve essere pulito e la riga del submodule non deve iniziare con `-`, `+` o `U`.

## Artefatti locali e limiti scientifici

Restano fuori da Git i checkpoint e i pesi originali, i dataset derivati, i bundle dei fit, le cache e parte degli output per checkpoint E4/E5. I riepiloghi aggregati pubblici non permettono di ricostruire tutte le predizioni raw. Conservare gli archivi locali E4/E5 senza modificarli.

- E2 valuta un encoder spread-spectrum specifico del progetto, non MaleficNet originale.
- E3 è un controllo retrospettivo sugli output appaiati, non un nuovo holdout.
- E4 v1 B/C sono vicini al caso sulla validation pulita. I follow-up TRAIN-only forniscono un controllo diagnostico moderato solo per QIM shared-layout ad alta ridondanza; non costituiscono un controllo positivo per il QIM v1 originale. Il noise-aware non mostra vantaggio.
- La matrice E4 deriva dai due pool GHRP/STL10 fixed/random; sono pubblicati i relativi hash, ma il manifesto riga-per-riga resta locale.
- E5 usa una sola famiglia CNN-small e non misura la funzionalità della CNN host.
- Lo sweep E5 gamma 1/2/5 è validation-only, esplorativo e non è un nuovo test indipendente.
- E2 detector-level matched-L2 ed E4 shared-layout/noise-aware sono follow-up TRAIN-only e non sostituiscono le valutazioni held-out ufficiali.
- Non riaprire o riutilizzare i TEST held-out per selezione di modelli, soglie o parametri.


## Revisione post-consegna E4/E5 — 13 dicembre 2026

- [x] Creato il branch isolato `revision/e4-e5-claims-and-docs` a partire da `v1.4.3-consegna`; nessuna modifica a `main` o al tag.
- [x] Report e README: ridimensionata l'interpretazione di E5 v2. Il riferimento RMS pooled TRAIN è 19,2084 contro 0,1107 nel run E5 v1; non si presenta più E5 v2 come conferma diretta o replica a scala comparabile. La causa della differenza non è attribuita senza l'audit dei quantili RMS per checkpoint.
- [x] Report e presentazione: chiarito che il confronto pubblicato E4 per-checkpoint/shared-layout confonde layout, gamma, ripetizioni e numero di fit. Documentato il runner di ablation a parametri uguali come screening a un solo fit, non come evidenza confermativa.
- [x] Report: rimossa la formulazione editoriale in seconda persona relativa ai risultati E1 e il riferimento all'“utente” nella sezione E4.
- [ ] Audit TRAIN-only della distribuzione RMS per checkpoint in E5 v2 (mediana, p90, p99, massimo); non accedere nuovamente a VALIDATION/TEST.
- [ ] Rigenerare il PDF della relazione e il PDF della presentazione dai sorgenti aggiornati e controllarli visivamente.
- [ ] Eseguire i controlli documentali e la suite automatica sul branch di revisione; registrare l'esito reale.
- [ ] Se appropriato, aprire una PR per revisione umana. Non integrare automaticamente in `main` e non spostare il tag di consegna.
