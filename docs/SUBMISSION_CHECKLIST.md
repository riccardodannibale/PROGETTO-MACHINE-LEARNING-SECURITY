# Checklist per la consegna

Questa checklist distingue ciò che è versionato nel repository dagli artefatti locali necessari per riprodurre integralmente gli esperimenti. Il branch canonico di consegna è main.

## Contenuto della consegna

- [x] Codice dei runner E1–E5 e test automatici.
- [x] Submodule upstream Model X-Ray fissato a un commit specifico.
- [x] Manifest, split e protocolli congelati.
- [x] Codice, manifest e protocollo detector E5 CIFAR-10 versionati.
- [x] Risultati aggregati pubblicati E1–E5, inclusi i TEST held-out E4 ed E5.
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

### Stato delle verifiche finali (5 dicembre 2026)

- [x] Consegna sul branch `main`; commit finale del PDF: `9b8ab46`.
- [x] Working tree pulito al momento del controllo e submodule Model X-Ray sul commit fissato `a880e332f556fc71faf8d3753931005d5d019339`.
- [x] `bash scripts/check_setup.sh` eseguito sul commit `9b8ab46` dopo la pubblicazione del PDF: **52 test superati**, 63 `DeprecationWarning` non bloccanti e `pip check` senza dipendenze rotte.
- [x] Controllo read-only dell'archivio E4: tutti i 10 file richiesti presenti; 10 bundle per A, 10 per B e 10 per C.
- [x] E5: 30 fit completati e relativi artefatti obbligatori presenti (10 per detector A/B/C).
- [x] E5 TEST held-out aperto una sola volta il 5 dicembre 2026; soglie di validation riutilizzate senza modifica.
- [x] Riepiloghi aggregati E5, configurazione e marcatore TEST pubblicati in `results/e5/`.
- [x] Output dello sweep esplorativo high-gamma, solo VALIDATION, archiviati in `results/e5/exploratory_validation_gamma_1_2_5/`.
- [x] PDF aggiornato dopo l'aggiunta della sezione 12.7, rigenerato e versionato nella root con il commit `9b8ab46` (34 pagine, secondo il controllo visivo riportato).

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

### Ultimo controllo sul main integrato prima della revisione documentale (commit `d5f5d42`)

- [x] Branch canonico `main`; il branch temporaneo `cleanup/organized-layout` è stato eliminato dopo il merge della PR #28.
- [x] `bash scripts/check_setup.sh` eseguito sul `main` integrato: **53 test superati in 27,30 secondi**, 63 `DeprecationWarning` non bloccanti, `pip check` senza dipendenze rotte e QA E2/E3 superata.
- [x] Submodule Model X-Ray fissato a `a880e332f556fc71faf8d3753931005d5d019339`.
- [ ] Dopo il merge della revisione documentale qui descritta: rigenerare il PDF, ispezionarlo, quindi rieseguire `bash scripts/check_setup.sh` sul nuovo `main`.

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

## Tag di consegna

Dopo aver rigenerato e ispezionato il PDF aggiornato, aver eseguito `bash scripts/check_setup.sh` su `main` e aver confermato il working tree pulito, creare il tag annotato:

~~~bash
git switch main
git pull --ff-only origin main
git tag -a v1.0-consegna -m "Beyond the X-Ray - final university submission"
git push origin v1.0-consegna
~~~

Il tag deve puntare al commit che contiene sia il Markdown definitivo sia il PDF corrispondente. Non creare il tag prima dell'ultimo aggiornamento del PDF.

## Artefatti locali da conservare

I seguenti elementi non sono inclusi nel repository:

- archivi e checkpoint originali GHRP/STL10 e matrice completa dei pesi;
- dataset derivati locali e output intermedi;
- bundle esportati dei 30 fit E4;
- output completi per checkpoint della valutazione E4 TEST, configurazione e test_access_ledger.json.
- Dataset CIFAR-10 CNN-small e matrice completa dei pesi E5.
- Bundle dei 30 fit E5, cache validation/TEST, `test_per_fit.csv`, `test_predictions.csv` e `test_payload_recovery_per_model.csv`, conservati in `$HOME/mlsec-local/runs/e5/cifar10_detectors_v1/`.
- Output dello sweep esplorativo high-gamma validation-only, conservati in `$HOME/mlsec-local/runs/e5/cifar10_detectors_v1/validation_exploratory_gamma_1_2_5_v1/`; non appartengono al TEST ufficiale.
- Non rieseguire E5 TEST: l'apertura è write-once e il marcatore è già pubblicato.

I riepiloghi aggregati E4 TEST sono versionati in results/e4/heldout_test_v1/; l'archivio completo dell'esecuzione è in $HOME/mlsec-local/runs/e4/e4_heldout_test_v1/. Conservare quest'ultima directory senza modificarla. Il valutatore è write-once: non eseguire nuovamente E4 TEST e non cancellare il registro.

## Note scientifiche e licenze

- La conclusione E4 deve restare circoscritta al QIM/AWGN, alla collezione e agli split usati: i detector A/B/C sono al livello del caso sul TEST.
- Il confronto B/C non dimostra l'efficacia né l'inefficacia generale della remediation: B è già al livello del caso sulla validation pulita e non è stato eseguito un controllo positivo di rilevabilità.
- E1–E3 e E4 non sono una riproduzione bit-per-bit del paper Model X-Ray; l'encoder spread-spectrum è specifico del progetto e non è MaleficNet originale.
- La licenza MIT si applica al codice scritto per il progetto, non modifica la licenza del submodule upstream o dei dati. Consultare l'Appendice D della relazione.
- I riepiloghi aggregati pubblici non contengono checkpoint, pesi o dati di terze parti.
- `docs/E2_PROTOCOL_FROZEN.md` conserva intenzionalmente lo stato storico del freeze pre-test del 22 ottobre 2026. L'autorizzazione successiva e gli esiti E2 sono documentati nel registro G7 e nella relazione finale: non modificare il file congelato.
- E5 non misura direttamente l'accuracy della CNN host: la distorsione L2 non è una misura sostitutiva della funzionalità.
- Lo sweep esplorativo E5 gamma 1/2/5 usa esclusivamente le 150 identità VALIDATION, eta=0 e i 30 fit già addestrati; non riapre il TEST, non modifica le soglie e non costituisce un nuovo hold-out.
- Il controllo positivo X-LSB E5 è convincente soprattutto per il detector A; non attribuire la stessa sensibilità a B e C.
- E5 usa una collezione CIFAR-10 distinta, ma il TEST non è un hold-out esterno rispetto a nuove famiglie di architetture o dataset.
- Il run E5 registra `project_commit=88061c7b...`; script e manifest sono stati versionati successivamente nel commit `c23337c`. Il run config non contiene un hash SHA-256 autonomo del runner eseguito.
