# Checklist di consegna

Repository canonica: main. Tag di consegna pubblicato: v1.2-consegna.

## Contenuto

- [x] Codice e test automatici E1–E5.
- [x] Submodule Model X-Ray fissato a a880e332f556fc71faf8d3753931005d5d019339.
- [x] Manifest, split e protocolli congelati.
- [x] Risultati aggregati pubblici E1–E5, con limiti di provenienza dichiarati.
- [x] Relazione scientifica Markdown e PDF.
- [x] Guida operativa unica in REPRODUCIBILITY.md.
- [x] Licenza e metadati di citazione.

## Verifica registrata sul commit 21a53bfa (6 dicembre 2026)

- [x] Branch main e working tree pulito.
- [x] Submodule sul commit fissato.
- [x] pip check: nessuna dipendenza rotta.
- [x] QA read-only dei riepiloghi E2/E3: OK.
- [x] Suite automatica: **53 test superati**, 63 DeprecationWarning non bloccanti.
- [x] PDF aggiornato e incluso nel commit.

## Revisione di semplificazione (PR #30, 6 dicembre 2026)\n\n- [x] Un solo README.md nella root; guida operativa consolidata in REPRODUCIBILITY.md.\n- [x] Indici README secondari ridondanti rimossi; registri di protocollo e specifiche tecniche conservati.\n- [x] Relazione e PDF aggiornati; il PDF è stato rigenerato dopo le modifiche alla relazione.\n- [x] Sul commit della PR `e5394b6`: `pip check` OK, QA E2/E3 OK, **53 test superati in 31,06 secondi** (63 DeprecationWarning non bloccanti).\n- [x] Verifica completa post-merge su `main` al commit `3ee15d7509592f60c6cf4941e8488c51e7a4adcb`: working tree pulito, branch temporaneo rimosso, submodule fissato, dipendenze/import OK, QA E2/E3 OK, **53 test superati in 27,27 secondi** (63 DeprecationWarning non bloccanti), `check_setup.sh` concluso con `All submission checks completed successfully`.
- [ ] Creare e pubblicare il tag annotato `v1.3-consegna` sul commit aggiornato di `main`.

## Verifica dopo il merge

    git switch main
    git pull --ff-only origin main
    git submodule update --init --recursive
    git status --short
    bash scripts/check_setup.sh
    git log -1 --oneline
    git submodule status --recursive

Il working tree deve essere pulito e la riga del submodule non deve iniziare con -, + o U.

## Artefatti locali e limiti scientifici

Restano fuori da Git i checkpoint e i pesi originali, i dataset derivati, i bundle dei fit, le cache e parte degli output per checkpoint E4/E5. I riepiloghi aggregati pubblici non permettono di ricostruire tutte le predizioni raw. Conservare gli archivi locali E4/E5 senza modificarli.

- E2 valuta un encoder spread-spectrum specifico del progetto, non MaleficNet originale.
- E3 è un controllo retrospettivo sugli output appaiati, non un nuovo holdout.
- E4 B/C sono vicini al caso già sulla validation pulita: il confronto di remediation è inconclusivo.
- E5 usa una sola famiglia CNN-small e non misura la funzionalità della CNN host.
- Lo sweep E5 gamma 1/2/5 è validation-only, esplorativo e non è un nuovo test indipendente.
- Non riaprire o riutilizzare i TEST held-out per selezione di modelli, soglie o parametri.