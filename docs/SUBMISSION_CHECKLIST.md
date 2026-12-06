# Checklist di consegna

Repository canonica: `main`.

## Contenuto della consegna

- [x] Codice e test automatici E1–E5.
- [x] Submodule Model X-Ray fissato a `a880e332f556fc71faf8d3753931005d5d019339`.
- [x] Manifest, split e protocolli congelati.
- [x] Risultati aggregati pubblici E1–E5, con limiti di provenienza dichiarati.
- [x] Relazione scientifica Markdown e PDF.
- [x] README essenziale e guida operativa `REPRODUCIBILITY.md`.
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

## Tag e snapshot pubblicati

- [x] `v1.2-consegna` è conservato e punta al commit `21a53bfa1b2961ddeeca20cc52e6f5e34c9c5a7e`.
- [x] `v1.3-consegna` è un tag Git annotato pubblicato su GitHub e punta al commit `9b73d509ef63c4bfe9db84ef3a54d2edba1cf3eb`.
- [ ] Dopo le successive correzioni documentali su README e guida di riproducibilità, ripetere `bash scripts/check_setup.sh` sul nuovo `main` pulito e creare il tag patch `v1.3.1-consegna` se si desidera che il tag identifichi anche queste correzioni.

Nota: un tag Git non equivale a una GitHub Release. Il tag `v1.3-consegna` è presente nella pagina Tags; non è stata creata una Release associata.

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
- E4 B/C sono vicini al caso già sulla validation pulita: il confronto di remediation è inconclusivo e manca un controllo positivo QIM efficace.
- La matrice E4 deriva dai due pool GHRP/STL10 fixed/random; sono pubblicati i relativi hash, ma il manifesto riga-per-riga resta locale.
- E5 usa una sola famiglia CNN-small e non misura la funzionalità della CNN host.
- Lo sweep E5 gamma 1/2/5 è validation-only, esplorativo e non è un nuovo test indipendente.
- Non riaprire o riutilizzare i TEST held-out per selezione di modelli, soglie o parametri.
