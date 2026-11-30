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

# Verifica che il repository non contenga modifiche locali non consegnate.
git status --short

# Verifica ambiente, dipendenze, risultati pubblicati e test automatici.
bash scripts/check_setup.sh

# Verifica il commit che verrà consegnato.
git log -1 --oneline
git submodule status --recursive
~~~

Il working tree deve risultare pulito (`git status --short` non stampa righe). Il submodule deve risultare sul commit fissato; in `git submodule status` la riga non deve iniziare con -, + o U.

Prima di inviare, completare anche questi controlli sul commit esatto che verrà consegnato:

- [ ] Rieseguire `bash scripts/check_setup.sh` e conservare l'output. Il risultato di 48 test riportato nel testo è una precedente esecuzione locale, non una CI pubblica.
- [ ] Verificare che l'archivio locale E4 contenga `test_access_ledger.json` e `test_evaluation_config.json`; conservarli insieme ai CSV completi e ai 30 bundle. Non rilanciare il TEST write-once.
- [ ] Rigenerare il PDF dal Markdown aggiornato e controllare visivamente indice, formule, tabelle, didascalie e figure.

## Esportare la relazione in PDF

Il Markdown è la sorgente ufficiale modificabile. Per generare il PDF, con Pandoc, XeLaTeX, Inkscape e i font DejaVu installati:

~~~bash
bash scripts/export_report_pdf.sh
~~~

Il PDF predefinito viene scritto nella directory superiore al repository, non dentro Git. Per specificare un percorso:

~~~bash
bash scripts/export_report_pdf.sh "$HOME/Desktop/Beyond_the_X-Ray_final_report.pdf"
~~~

Aprire il PDF generato e controllare indice, formule, tabelle e figure prima di inviarlo. Se manca una dipendenza, il Markdown resta comunque la relazione sorgente completa.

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
