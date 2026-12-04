# Checklist per la consegna

Questa checklist distingue ciò che è versionato nel repository dagli artefatti locali necessari per riprodurre integralmente gli esperimenti. Il branch canonico di consegna è main.

## Contenuto della consegna

- [x] Codice dei runner E1–E4 e test automatici.
- [x] Submodule upstream Model X-Ray fissato a un commit specifico.
- [x] Manifest, split e protocolli congelati.
- [x] Risultati pubblicati E1–E3 e pilot E4.
- [x] Riepiloghi aggregati della valutazione E4 TEST held-out in results/e4/heldout_test_v1/.
- [x] Relazione scientifica completa in report/final_report.md.
- [x] Specifiche e istruzioni di riproducibilità in docs/.
- [x] Licenza del codice del progetto e metadati di citazione in LICENSE e CITATION.cff.

## Verifiche locali prima dell'invio

Dalla radice del repository:

~~~bash
git switch main
git pull --ff-only origin main
git submodule update --init --recursive

# Verifica che il repository sia pulito.
git status --short

# Verifica ambiente, dipendenze, risultati pubblicati e test automatici.
bash scripts/check_setup.sh

# Verifica il commit e il submodule consegnati.
git log -1 --oneline
git submodule status --recursive
~~~

Il working tree deve risultare pulito e la riga del submodule non deve iniziare con -, + o U.

### Stato delle verifiche al 4 dicembre 2026 (prima delle ultime correzioni tipografiche)

- [x] Consegna sul branch `main`
- [x] Working tree locale pulito e submodule Model X-Ray sul commit fissato.
- [x] `bash scripts/check_setup.sh` completato: 48 test superati e `pip check` senza dipendenze rotte.
- [x] Conteggio dei bundle E4: 10 per A, 10 per B e 10 per C; `test_access_ledger.json` e `test_evaluation_config.json` presenti nell'archivio locale.
- [x] PDF rigenerato, pubblicato nella root e confrontato byte per byte con la copia locale.

### Da completare sul commit aggiornato dopo questa revisione

- [ ] Aggiornare il clone all'ultimo commit e rieseguire `bash scripts/check_setup.sh`; conservare l'output finale.
- [ ] Completare il controllo read-only di tutti i file dell'archivio E4 e conservare insieme CSV, ledger, configurazione e 30 bundle. Non rilanciare il TEST write-once.
- [ ] Rigenerare il PDF dalla relazione aggiornata, controllare visivamente indice, formule, hash, nomi lunghi, tabelle e figure, quindi sostituire il PDF versionato nella root.

Controllo read-only dell'archivio E4:

~~~bash
E4="$HOME/mlsec-local/runs/e4"
OUT="$E4/e4_heldout_test_v1"

for F in \
  test_access_ledger.json \
  test_evaluation_config.json \
  detector_scores_per_checkpoint.csv.gz \
  detector_metrics_per_fit.csv \
  detector_metrics_aggregate.csv \
  detector_paired_BC_differences.csv \
  decoder_per_checkpoint.csv \
  decoder_summary_with_ci.csv \
  host_function_per_checkpoint.csv \
  host_function_summary_with_ci.csv
do
  test -s "$OUT/$F" && echo "PRESENT: $F" || echo "MISSING: $F"
done

for D in \
  "$E4/detector_a_xlsb_x23_v1" \
  "$E4/detectors_bc_qim_v1/detector_B" \
  "$E4/detectors_bc_qim_v1/detector_C"
do
  printf "%s: " "$D"
  find "$D" -name fit_config.json -type f | wc -l
done
~~~

I tre conteggi dei bundle devono essere 10, 10 e 10. Il comando controlla soltanto l'esistenza dei file e non apre né modifica i dati TEST.

## Esportare e versionare la relazione PDF

Il Markdown è la sorgente ufficiale modificabile; il PDF di consegna è versionato nella root come `Beyond_the_X-Ray_final_report.pdf`. Per rigenerarlo, con Pandoc, XeLaTeX, Inkscape e i font DejaVu installati:

~~~bash
PDF_TMP="$HOME/Beyond_the_X-Ray_final_report.pdf"
bash scripts/export_report_pdf.sh "$PDF_TMP"
~~~

Aprire il PDF temporaneo e controllare indice, formule, tabelle, didascalie, figure, hash e nomi di file lunghi. Dopo la verifica:

~~~bash
cp "$PDF_TMP" ./Beyond_the_X-Ray_final_report.pdf
git add Beyond_the_X-Ray_final_report.pdf
git commit -m "Refresh final report PDF"
git push origin main
~~~

Il PDF temporaneo resta fuori dal repository; soltanto la copia controllata nella root viene versionata.

## Artefatti locali da conservare

I seguenti elementi non sono inclusi nel repository:

- archivi e checkpoint originali GHRP/STL10 e matrice completa dei pesi;
- dataset derivati locali e output intermedi;
- bundle esportati dei 30 fit E4;
- output completi per checkpoint della valutazione E4 TEST, configurazione e test_access_ledger.json.

I riepiloghi aggregati E4 TEST sono versionati in results/e4/heldout_test_v1/; l'archivio completo dell'esecuzione è in $HOME/mlsec-local/runs/e4/e4_heldout_test_v1/. Conservare quest'ultima directory senza modificarla. Il valutatore è write-once: non eseguire nuovamente E4 TEST e non cancellare il registro.

## Note scientifiche e licenze

- La conclusione E4 deve restare circoscritta al QIM/AWGN, alla collezione e agli split usati: i detector A/B/C sono al livello del caso sul TEST.
- Il confronto B/C non dimostra l'efficacia né l'inefficacia generale della remediation: B è già al livello del caso sulla validation pulita e non è stato eseguito un controllo positivo di rilevabilità.
- E1–E3 e E4 non sono una riproduzione bit-per-bit del paper Model X-Ray; l'encoder spread-spectrum è specifico del progetto e non è MaleficNet originale.
- La licenza MIT si applica al codice scritto per il progetto, non modifica la licenza del submodule upstream o dei dati. Consultare l'Appendice D della relazione.
- I riepiloghi aggregati pubblici non contengono checkpoint, pesi o dati di terze parti.
- `docs/E2_PROTOCOL_FROZEN.md` conserva intenzionalmente lo stato storico del freeze pre-test del 22 ottobre 2026. L'autorizzazione successiva e gli esiti E2 sono documentati nel registro G7 e nella relazione finale: non modificare il file congelato.
