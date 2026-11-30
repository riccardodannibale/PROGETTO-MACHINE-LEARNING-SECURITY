# Piano di completamento sperimentale — MaleficNet originale e QIM proposto

**Stato:** piano di lavoro; nessun nuovo esperimento è ancora dichiarato completato.  
**Branch:** `research/original-maleficnet-qim`  
**Principio:** non modificare retroattivamente i protocolli E1–E4 congelati. I nuovi contributi avranno protocolli, manifest, split, runner e risultati distinti.

## 1. MaleficNet originale (nuovo esperimento OOD)

### Implementazione di riferimento

Usare l'implementazione upstream già presente nel submodule `external/ModelXRay`, fissato al commit `a880e332f556fc71faf8d3753931005d5d019339`. In quel commit sono presenti:

- `external_code/maleficnet/maleficnet/injector.py` e `extractor.py`;
- `external_code/maleficnet/maleficnet_attack.py`;
- `scripts/data_creation/04_create_maleficnet_attacks.py`;
- `requirements-maleficnet.txt`, per un ambiente isolato.

Non usare `scripts/e2_synthetic_spread.py` come sostituto: quello script implementa il prototipo ortogonale didattico del progetto, non MaleficNet.

### Perimetro sicuro e riproducibile

- Usare esclusivamente un file-payload binario sintetico, deterministico e inerte, con hash registrato. Non scaricare, conservare o eseguire malware reale.
- Verificare che il percorso originale esegua solo lettura del file, codifica LDPC, injection nei pesi, eventuale fine-tuning e decoding; il payload ricostruito deve essere confrontato byte-per-byte con quello sintetico.
- Conservare i parametri originali dell'implementazione (inclusi gamma, chunk factor, seed, LDPC e training), salvo una modifica documentata e preregistrata. Qualsiasi modifica che alteri il metodo va chiamata adattamento, non replica esatta.
- Usare modelli/architetture e dataset ammessi dalla pipeline originale. Non assumere che i checkpoint GHRP da 2.864 parametri siano direttamente intercambiabili con i modelli CIFAR-10 usati dalla pipeline MaleficNet.
- Per ogni modello generato conservare la coppia host benigno / host attaccato, hash dei checkpoint, metadati di architettura, configurazione, verifica di estrazione e accuracy prima/dopo.
- Trasformare entrambe le versioni con la stessa rappresentazione GF e la stessa preprocessing; applicare il detector X-LSB già congelato senza riaddestrarlo su MaleficNet.
- Separare l'effetto embedding dallo shift di architettura/dataset. Se non è possibile mantenere la stessa architettura e task, chiamare il test OOD composito e limitare di conseguenza le conclusioni.
- Definire un nuovo split di valutazione non usato nei test E1/E2. Le identità E1/E2 già osservate non diventano nuovamente un holdout cieco.

### Output minimi

Manifest sorgente e split; config JSON; payload sintetico e SHA-256; log originale; checkpoint benigno/attaccato e relative hash (solo archivio locale se troppo grandi); log di estrazione con byte-exact match; accuracy host; immagini GF; score detector; metriche per architettura e aggregate con intervalli di confidenza.

## 2. Nuovo embedding QIM (nuovo esperimento, distinto da E4)

### Baseline

Mantenere `scalar-dithered-qim-v1` come baseline: QIM scalare dithered con coordinate pseudocasuali e step globale. Non rinominarlo come algoritmo originale del progetto.

### Variante esplorativa 1: Layer-Pair Moment-Preserving QIM (LPMP-QIM)

Obiettivo: incorporare bit nei contrasti tra coppie di pesi dello stesso layer, conservando esattamente la somma di ogni coppia e quindi la media del layer rispetto a tali coppie.

Per una coppia selezionata ((w_i,w_j)), porre:
- centro (m=(w_i+w_j)/2);
- contrasto (d=w_i-w_j);
- quantizzare (d) su uno dei due coset dithered determinati dal bit e dalla chiave, ottenendo (d');
- aggiornare (w_i'=m+(d'-d)/2) e (w_j'=m-(d'-d)/2).

Così (w_i'+w_j'=w_i+w_j) per ogni coppia. Il decoder recupera il bit dal contrasto ricevuto, usando gli stessi indici, dithers e parametri. Ogni bit avrà repliche distribuite tra layer; la decisione sarà preregistrata (maggioranza o decoder codificato) e non selezionata sul TEST.

La variante è una proposta di ricerca, non una novità mondiale già dimostrata. Prima di attribuirle originalità occorre confrontarla con QIM classico, QIM per watermarking DNN, sparse-QIM su pesi/bias e metodi che preservano statistiche o usano differenze tra coefficienti.

LPMP-QIM è conservata come candidato/baseline esplorativa, non come claim di novità: la letteratura 2026 include già *Secure Difference Contraction Watermarking for Static Deep Neural Networks* (Lyu et al., DOI 10.1109/TDSC.2026.3681296), che usa quantizzazione unidimensionale con dither sui pesi delle DNN. Prima di attribuire originalità al pair-contrast QIM bisogna confrontare in dettaglio quel metodo e il reversible QIM del 2023.

### Variante esplorativa 2: Layer-balanced Energy-Preserving Angular QIM (LEPA-QIM)

È stato aggiunto `scripts/e5/lepa_qim.py`. Il bit è codificato nell'angolo di coppie di pesi dello stesso layer; il raggio della coppia resta invariato, quindi la norma L2 del layer resta invariata in aritmetica reale. Il confronto deve includere QIM scalare, LPMP-QIM e LEPA-QIM a capacità e distorsione appaiate. Anche LEPA-QIM è un candidato: il fatto che usi un quantizzatore angolare non prova la novità mondiale, e va confrontato con la letteratura su lattice/angle QIM oltre che con i metodi QIM per DNN.

### Calibrazione senza leakage

- Derivare layer, indici, scale e parametri solo da TRAIN.
- Se si usa un'importanza/sensibilità di layer, stimarla solo con modelli e dati di calibrazione TRAIN, congelarla e riutilizzarla identicamente per encoder e decoder.
- Calibrare delta/repetitions su TRAIN con una griglia preregistrata; non selezionare sul TEST.
- Confrontare LPMP-QIM e scalar-QIM a capacità e distorsione relativa L2 appaiate.
- Misurare BER, recupero esatto, distorsione L2, variazione delle statistiche per layer e accuracy host sotto le stesse realizzazioni AWGN.

## 3. Controllo positivo e detector

Il risultato E4 non dimostra l'inefficacia generale del noise-aware training: B era già al livello del caso sulla validation QIM pulita. Il nuovo protocollo deve includere un controllo positivo di sensibilità della pipeline.

- Usare solo TRAIN/VALIDATION per verificare una condizione di embedding più forte, preregistrata, che il detector dovrebbe poter distinguere.
- Se il controllo positivo non è rilevato, fermare l'interpretazione della remediation: prima va diagnosticata la catena embedding → GF → detector.
- Confrontare detector clean e noise-aware appaiati per identità di supporto e seed.
- Congelare soglie sulla validation; mai ritoccarle sul TEST.
- Usare un TEST nuovo, mai usato nei risultati E1–E4. Non riaprire i TEST precedenti.

## 4. Ordine operativo e gate

1. **Audit e compatibilità**: verificare submodule, licenze, ambiente separato, dati e modelli supportati; produrre uno smoke test su TRAIN.
2. **MaleficNet**: payload sintetico, generazione su TRAIN, verifica LDPC/extraction e host accuracy; poi validazione; infine nuovo TEST dopo freeze.
3. **LPMP-QIM**: implementazione + test matematici (pair-sum invariant, determinismo, decoding, error handling); pilot TRAIN; freeze.
4. **Detector**: positivo di sensibilità su validation, training dei fit, soglie congelate; freeze.
5. **Nuovo TEST**: eseguire una sola volta, salvare ledger/config e output raw; non ottimizzare in base ai risultati.
6. **Conclusione**: confrontare baseline/originale/proposta, scrivere risultati negativi o positivi senza sovrainterpretazione, aggiornare report/README e rigenerare il PDF.

## 5. Criteri per dichiarare concluso il progetto

Il progetto sarà pronto sul piano scientifico solo quando:
- MaleficNet originale (con payload sintetico inerte) è stato realmente eseguito e la sua estrazione verificata;
- la variante LPMP-QIM è implementata, testata e confrontata con scalar-QIM a parità di budget;
- il controllo positivo dimostra che la pipeline detector può rilevare almeno una condizione;
- esiste un nuovo test non riutilizzato, con ledger/config e risultati conservati;
- report, tabelle, script, protocolli e PDF concordano.

Se risorse, compatibilità o tempo impediscono uno dei passaggi, dichiarare esplicitamente il limite e non etichettare l'esperimento come completato.
