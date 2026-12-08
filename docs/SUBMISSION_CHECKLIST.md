# Checklist di consegna

Repository canonica: `main`.

## Contenuto della consegna

- [x] Codice e test automatici E1–E5.
- [x] Submodule Model X-Ray fissato a `a880e332f556fc71faf8d3753931005d5d019339`.
- [x] Manifest, split e protocolli congelati.
- [x] Risultati aggregati pubblici E1–E5, con limiti di provenienza dichiarati.
- [x] Relazione scientifica Markdown aggiornata al 8 dicembre 2026.
- [ ] Rigenerare e verificare `Beyond_the_X-Ray_final_report.pdf` dopo l'aggiornamento Markdown dell'8 dicembre; il PDF attualmente tracciato precede le ultime correzioni E1/MaleficNet.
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


## Correzioni scientifiche dell'8 dicembre 2026

- [x] Il report ora esplicita la discrepanza E1 a X=8/16 rispetto al preprint v1 di Model X-Ray; la diversa politica di payload è presentata come ipotesi, non come causa dimostrata.
- [x] Il report distingue la smoke test upstream MaleficNet su un singolo DenseNet121 dall'encoder didattico E2.
- [x] È esplicitato che Model X-Ray **non è ancora stato valutato** sul checkpoint MaleficNet prodotto dal gruppo.
- [x] Runner diagnostico `scripts/run_modelxray_on_maleficnet_pair.py`, documentazione e test unitari aggiunti; il runner non è ancora stato eseguito perché richiede i due state_dict locali.
- [ ] Follow-up TRAIN-only, non obbligatorio per la consegna: confronto X=8 con payload sintetico comune vs indipendente per checkpoint, per testare l'ipotesi sulla discrepanza E1. Non accedere a VAL/TEST.
- [ ] Follow-up diagnostico, non una replica completa del paper: applicare il detector Model X-Ray alla singola coppia DenseNet121 benign/MaleficNet prodotta dal gruppo, con soglia calibrata solo su validation e senza riportare AUROC su un solo paio di checkpoint.

## Tag e snapshot pubblicati

- [x] `v1.2-consegna` è conservato e punta al commit `21a53bfa1b2961ddeeca20cc52e6f5e34c9c5a7e`.
- [x] `v1.3-consegna` è un tag Git annotato pubblicato su GitHub e punta al commit `9b73d509ef63c4bfe9db84ef3a54d2edba1cf3eb`.
- [x] Sul commit `171733b` (8 dicembre 2026) `bash scripts/check_setup.sh` ha completato con **53 test superati**. I commit successivi hanno aggiunto un runner diagnostico e due test unitari, oltre a modifiche a report/README/slide; l'intera suite deve essere rieseguita dopo il pull.
- [ ] Aggiornare il tag di consegna soltanto dopo le verifiche finali; `v1.3-consegna` non identifica i risultati integrati l'8 dicembre 2026.

Nota: un tag Git non equivale a una GitHub Release. Il tag `v1.3-consegna` è presente nella pagina Tags; non è stata creata una Release associata.

## Presentazione orale

- [x] Sorgente LaTeX Beamer aggiunto in `presentation/main.tex`.
- [ ] Ricompilare `presentation/main.pdf` dalla sorgente aggiornata (slide E1/MaleficNet modificate dopo il PDF già pubblicato) e controllare visivamente tutte le 14 slide.
- [ ] Sostituire il PDF tracciato soltanto dopo la revisione visiva.

## Branch remoti

- [x] PR #32 chiusa; le modifiche documentali sono state portate direttamente su `main`.
- [x] Verificato dal clone locale: `git branch -a` mostra soltanto `main` e `origin/main`; nessun branch remoto temporaneo residuo.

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
