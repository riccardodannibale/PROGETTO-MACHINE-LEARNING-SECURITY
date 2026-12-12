# Beyond the X-Ray

## Rilevare modifiche steganografiche nei pesi delle reti neurali

**Progetto di Machine Learning Security**  
**Autori:** Riccardo D'Annibale e Fabrizio Giuseppe Mazzilli  
**Data di aggiornamento:** 12 dicembre 2026

# Come leggere questa relazione

**Versione di consegna:** branch remoto `main`. Il repository contiene codice, protocolli congelati, manifest e risultati aggregati pubblicati E1-E5. Sono stati aggiunti riepiloghi aggregati per i follow-up E2/E4 TRAIN-only in `results/e2/matched_l2_detector_train_only_v1/` e `results/e4/train_only_diagnostics_v2/`; i CSV per-identità, le configurazioni complete e i bundle dei fit di questi follow-up restano nell'archivio locale. Per E4 ufficiale, i modelli esportati dei 30 fit e i risultati completi per checkpoint restano locali. Per E5 sono pubblicati i riepiloghi aggregati di validation e TEST, la configurazione del run e i marker dell'apertura/recupero del test; i 30 fit, le cache e le predizioni complete restano locali. La repository consente quindi di verificare gli aggregati pubblicati, ma non di ricostruire autonomamente tutti gli score individuali.

Alcuni runner storici E1/E2 conservano un controllo sul nome del branch `ricky` e sul commit `3ef84f73d994fc447b12bb99f265c203548480e4`. Il commit è antenato di `main`; per una riproduzione locale che richieda quel nome si può creare un branch temporaneo dal commit indicato (Appendice A.2). Il branch temporaneo non deve essere pubblicato: `main` resta l'unico branch di consegna.

Questa relazione descrive il contesto scientifico, il disegno sperimentale, i risultati, i limiti e le procedure necessarie per consultare o riprodurre il lavoro. La parte principale è dedicata a metodo e risultati; le informazioni operative e amministrative sono raccolte nelle appendici.


## Sintesi esecutiva: i cinque obiettivi del progetto

Il progetto affronta cinque obiettivi collegati, mantenendo distinti il comportamento del modello host, l'operazione di embedding e il detector few-shot.

| Obiettivo | Esperimento | Evidenza principale | Stato |
|---|---|---|---|
| Replica controllata adattata del detector Model X-Ray su X-LSB | E1 | AUROC centroid circa 0,90 per X=23; X=8 e X=16 vicini al caso, in contrasto con il preprint v1 | Pilot `e1_paired` da 40 fit e ablation `paper_distinct` da 360 fit: forte effetto per sequenze esattamente allineate, ma confronto upstream-like `batch_A` vicino al caso a X=8; la discrepanza X=8/16 resta irrisolta |
| Generalizzazione a un secondo embedding spread-spectrum | E2, con controlli E3 e follow-up matched-L2 | AUROC OOD ufficiale circa 0,47–0,49; nel follow-up TRAIN-only matched-L2, il detector X-LSB perde 0,268 centroid e 0,457 1-NN AUROC rispetto a X-LSB | Evidenza rafforzata per l'encoder specifico; payload redundancy ancora non appaiata e follow-up non è un holdout indipendente |
| Valutazione di micro-perturbazioni sui pesi | Pilot E4 QIM | A gamma=0,05, norma L2 relativa media 0,468% su 100 modelli | Pilot completato |
| Valutare il noisy channel e la remediation | E4 congelato v1 + follow-up TRAIN-only | E4 v1: detector QIM vicino al caso; follow-up shared-layout: AUROC 0,648 centroid e 0,625 1-NN; B/C noise-aware senza vantaggio sul rumore | Evidenza limitata alla configurazione QIM ad alta ridondanza; il confronto pubblicato non isola l'effetto del layout e non risolve il quesito del protocollo v1 |
| Caratterizzare la rilevabilità QIM su cohort CIFAR-10 distinti | E5 v1/v2 | E5 v2: 1.279 checkpoint validi, split 895/191/193, 10 fit per A/B/C; QIM AUROC 0,487–0,520 e TPR circa 5–6% al FPR nominale 5%, con reference RMS 19,208 | Stress test su cohort hash-disgiunto della stessa fonte e famiglia CNN-small; scala di perturbazione molto diversa da E5 v1, quindi non è una replica a bassa distorsione |

**Conclusione complessiva:** E1–E3 costituiscono la valutazione del trasferimento X-LSB/spread-spectrum; il confronto matched-L2 e payload è stato approfondito con audit TRAIN-only, senza modificare le metriche ufficiali. E4 ha studiato QIM/AWGN sulla collezione GHRP/STL10, includendo detector, decoder e funzione host. Il protocollo congelato v1 resta vicino al caso sul QIM specifico; un follow-up TRAIN-only mostra detectability moderata per una configurazione QIM ad alta ridondanza, ma il confronto pubblicato non isola l'effetto causale del layout; il training noise-aware non offre un vantaggio consistente. E5 comprende due cohort hash-disgiunti di CNN-small CIFAR-10 provenienti dallo stesso record Zenodo. Nel TEST E5 v2, su 193 identità e dieci fit per detector, le AUROC QIM restano fra 0,4868 e 0,5195 nelle condizioni pulite e la TPR al FPR nominale 5% è circa 5–6%; il controllo X-LSB è moderatamente riconosciuto soltanto da A. Tuttavia, `source_run_config.json` registra `reference_rms_train_only=19,2084`, contro `0,1107` nel run E5 v1: il valore v2 è circa 173,5 volte più alto. Poiché il runner scala `delta` in funzione di tale riferimento, E5 v2 opera a una scala di perturbazione molto diversa; i rapporti L2 medi sono 8,2888 a gamma 0,10 e 16,5804 a gamma 0,20 (circa 828,9% e 1.658,0%). E5 v2 va quindi interpretato come stress test ad alta distorsione, non come replica a bassa distorsione che rafforza E5 v1. La causa del salto di scala non è determinabile dai soli aggregati pubblicati e richiederebbe l'analisi della distribuzione RMS per checkpoint e dei pesi sorgente. Il test non misura la funzionalità host.

La repository contiene anche alcuni **documenti di protocollo storici e immutabili** relativi all'esperimento E2. Non sono manuali aggiuntivi: sono registri di integrità e autorizzazione che il codice sperimentale controlla tramite hash e percorso. Per questo motivo vengono conservati separatamente e non riscritti dentro questa relazione.

## Contributo scientifico e perimetro della novità

### Domanda scientifica

Il progetto non propone un nuovo algoritmo di embedding né un nuovo detector. La domanda è se e in quali condizioni un detector few-shot addestrato su una specifica famiglia di modifiche dei pesi mantenga capacità discriminativa su perturbazioni generate con meccanismi differenti, e se la rilevabilità osservata sia spiegata soltanto dall'ampiezza numerica della modifica.

### Contributi effettivamente prodotti

1. **Trasferimento dipendente dall'implementazione (E1-E3).** Model X-Ray riporta trasferimento OOD dalla condizione X-LSB verso MaleficNet. E2 non riproduce MaleficNet: implementa un encoder keyed a codici ortogonali distinto e verifica se il trasferimento si estende anche a quella realizzazione. Nelle condizioni adottate l'AUROC scende da circa 0,90 su X-LSB X=23 a circa 0,47-0,49 sullo spread-spectrum del progetto. Il contributo è la caratterizzazione di questa specifica variante, non una confutazione del risultato OOD di Model X-Ray. E3 aiuta a diagnosticare la caduta della TPR, ma è un controllo retrospettivo sugli stessi risultati E2. Due audit su 20 identità TRAIN hanno appaiato norma L2 e payload nominale, ma senza valutare detector. Un terzo follow-up detector-level ha poi usato 600 identità TRAIN, con partizioni disgiunte supporto/calibrazione/valutazione (200/100/300) e dieci ripetizioni. A parità di L2, il detector X-LSB ha AUROC media 0,7348/0,9132 (centroid/1-NN) su X-LSB e 0,4672/0,4565 sullo spread matched. Le differenze appaiate spread−X-LSB sono −0,2676 [−0,4017; −0,1395] e −0,4567 [−0,5195; −0,3681]. Il follow-up resta TRAIN-only e non modifica le AUROC ufficiali E2; la ridondanza del payload non è appaiata.
2. **Separazione tra rilevabilità e recupero (E4–E5).** QIM è una tecnica consolidata e la sua applicazione al watermarking statico DNN è già stata studiata. Il progetto ne valuta una specifica variante scalar-dithered sui vettori di pesi, sotto AWGN e con detector few-shot Model X-Ray. La valutazione separa AUROC del detector, BER/recupero esatto del decoder e, solo dove effettivamente misurata, funzione host. E5 v1 mostra che il payload può essere recuperabile mentre le AUROC detector restano prossime a 0,50. E5 v2 osserva un risultato analogo per il ranking QIM, ma usa un `reference_rms_train_only` di 19,2084 contro 0,1107 nel run v1 (circa 173,5 volte maggiore) e produce distorsioni L2 molto elevate; va trattato come stress test a scala diversa, non come replica a bassa distorsione. Il recupero del messaggio e la rilevabilità del modello restano proprietà distinte nelle configurazioni effettivamente testate. E5 v2 aggiunge 193 identità TEST e dieci fit per detector, ma proviene dallo stesso record Zenodo e dalla stessa famiglia CNN-small. In E4 il confronto clean/noise-aware del protocollo congelato non dimostra un vantaggio. Follow-up TRAIN-only successivi mostrano un controllo positivo diagnostico solo con QIM shared-layout ad alta ridondanza; ciò non equivale a rendere rilevabile il QIM originale a gamma 0,05 e 8 ripetizioni, né risolve la domanda di remediation del protocollo v1.
3. **Struttura della perturbazione rispetto alla sua magnitudine (E5).** I controlli random L2-matched restano vicini al caso nel range ufficiale testato. Nello sweep aggiuntivo VALIDATION-only di E5 v1, QIM gamma=5 e X-LSB X=23 hanno distorsioni relative L2 medie comparabili (circa 0,307 e 0,312), ma il detector A ottiene AUROC centroid circa 0,507 su QIM e 0,790 su X-LSB: è un risultato esplorativo, non confermativo. In E5 v2, alla scala elevata registrata (`reference_rms_train_only=19,2084`), le AUROC QIM restano vicine al caso sull'intera griglia congelata gamma=0,025–0,20; questa osservazione non va estesa a configurazioni QIM a bassa distorsione. I valori L2 E5 v2 sono rapporti ||stego−clean||₂/||clean||₂, non percentuali già moltiplicate per 100.
4. **Protocollo sperimentale tracciabile.** Il lavoro documenta split per identità, manifest e hash, soglie calibrate su validation e mantenute sul test, fit ripetuti, controlli matched e la distinzione tra output aggregati pubblici e artefatti raw conservati localmente.


5. **Dipendenza dalla sequenza/correlazione del payload (follow-up E1 TRAIN-only).** Il pilot controllato a X=8 mostra che un detector centroid addestrato su `aligned_A` raggiunge AUROC media per-fit 1,000 su `aligned_A`, 0,846 su `aligned_B` e 0,560 su `independent_permuted`; i contrasti appaiati preregistrati sono rispettivamente +0,154 [0,104; 0,221] e +0,440 [0,408; 0,472]. Tuttavia il confronto secondario upstream-like `batch_A` vs `independent_permuted` per il detector addestrato su `batch_A` è +0,026 [0,001; 0,050], con AUROC batch_A vicina al caso. Quindi la sequenza esattamente allineata conta nel setup controllato, ma il pilot non conferma che il flusso condiviso segmentato come upstream spieghi la discrepanza del paper. Cinque fit, intervalli pointwise e solo TRAIN: evidenza esplorativa, non confermativa.
6. **Ablation del support design E1.** Il run `paper_distinct` da 360 fit estende l'analisi a X=8/16/23 e al supporto 3+3 con identità distinte. A X=8 conferma la forte risposta all'allineamento esatto, ma il confronto upstream-like `batch_A` resta piccolo e vicino al caso. Non è un confronto paired a 30 ripetizioni con il pilot `e1_paired` da cinque ripetizioni e non risolve la discrepanza del paper.

### Cosa non viene rivendicato

Non rivendichiamo la prima applicazione di QIM ai pesi DNN, una nuova variante universale di spread-spectrum, un nuovo detector, la riproduzione integrale di MaleficNet o la superiorità di Model X-Ray rispetto ai metodi di steganalisi statistici e black-box. Non affermiamo che QIM o spread-spectrum siano generalmente invisibili, né che l'utility dei modelli host sia preservata in E5. I cohort E5 v1 e v2 sono distinti per identità/hash ma provengono dallo stesso record Zenodo e dalla stessa famiglia generale CNN-small; non dimostrano generalizzazione a provider, architetture o task indipendenti.

### Sintesi della novità sostenibile

Il contributo è una **caratterizzazione sperimentale comparativa**: documenta come una specifica implementazione spread-spectrum e una specifica variante scalar-dithered QIM si comportano quando vengono analizzate da Model X-Ray, distinguendo trasferimento del detector, recupero del payload, distorsione e funzionalità host. L'osservazione più interessante è che, nel confronto esplorativo E5, perturbazioni con distorsione L2 simile inducono risposte molto diverse nel detector A. È un risultato circoscritto e utile per formulare ipotesi successive, non una nuova soluzione generale alla steganalisi dei modelli.








## Workflow generale e perimetro della relazione

La figura conserva la sequenza del piano originario — FASE 1 (E1-E3), seguita da una FASE 2 — e non rappresenta integralmente le estensioni successive. E4 documenta il primo studio QIM/AWGN sulla collezione GHRP/STL10; E5 aggiunge una valutazione separata su checkpoint CNN-small CIFAR-10. I risultati, i protocolli e i limiti delle due estensioni sono documentati rispettivamente nelle sezioni 11 e 12.

![Piano originario E1-E3 e rappresentazione dell'estensione E4, realizzata successivamente](figures/workflow_phase1.svg)

# 1. Panoramica in parole semplici

Una rete neurale è un programma che impara a svolgere un compito regolando migliaia o milioni di numeri chiamati **pesi** (*weights*). Questi numeri determinano il comportamento del modello. Come altri file digitali, anche i pesi possono essere modificati per nascondere informazioni.

La **steganografia** consiste proprio nel nascondere un messaggio dentro un contenitore in modo che la presenza del messaggio sia difficile da notare. In questo progetto il contenitore non è un'immagine o un documento, ma il vettore numerico dei pesi di una rete neurale.

Il progetto studia un sistema di rilevamento ispirato a **Model X-Ray**. Il sistema viene addestrato con pochi esempi di pesi benigni e modificati e impara a distinguerli. La domanda centrale è: se il rilevatore impara a riconoscere una tecnica di modifica, riesce a riconoscere anche una tecnica diversa che non ha mai visto durante l'addestramento?

Per rispondere alla domanda scientifica principale sono stati svolti tre esperimenti:

- **E1 - Baseline X-LSB:** misura se il rilevatore riconosce modifiche ai bit meno significativi dei pesi, a diversi livelli di intensità.
- **E2 - Trasferimento a spread-spectrum:** addestra il rilevatore solo su X-LSB e verifica se riconosce anche una tecnica sintetica spread-spectrum.
- **E3 - Controlli appaiati:** controlla se il calo di E2 è associato soprattutto alla difficoltà di riconoscere i campioni modificati, anziché a un cambiamento dei campioni benigni o a uno sbilanciamento dei metadati.

Il risultato principale è netto nelle condizioni testate: il rilevatore ottiene un'AUROC di circa **0,90** su X-LSB X=23, ma scende a circa **0,47-0,49** sullo spread-spectrum sintetico. Questo indica che la capacità appresa su X-LSB non si trasferisce automaticamente alla tecnica spread-spectrum specifica del progetto.

La conclusione è circoscritta. Non dimostra che tutti i metodi spread-spectrum siano invisibili, né che il software originale MaleficNet sia stato replicato. Il metodo spread-spectrum utilizzato qui è un prototipo didattico con payload sintetico e inerte.

Dopo E1-E3 è stata sviluppata l'estensione **E4 — QIM/AWGN**, dedicata alla robustezza del detector a un canale rumoroso e al confronto tra training QIM clean e noise-aware. E4 comprende un protocollo congelato, 30 fit addestrati e una valutazione finale su 769 identità TEST. Il TEST mostra che i detector restano al livello del caso sul QIM adottato, mentre il decoder perde affidabilità all'aumentare del rumore. I risultati completi e i limiti sono discussi nella sezione 11.

# 2. Concetti teorici fondamentali

## 2.1 Reti neurali e pesi

Una rete neurale è composta da strati di calcolo. Durante l'addestramento, un algoritmo aggiorna i parametri numerici della rete per ridurre l'errore sui dati. Questi parametri sono chiamati **pesi** (*weights*) e, insieme a eventuali bias e altri parametri, definiscono il modello appreso.

In questo progetto vengono utilizzati piccoli modelli **CNN** (*Convolutional Neural Networks*), cioè reti neurali convoluzionali comunemente impiegate per elaborare immagini. Ogni checkpoint è rappresentato da un vettore di **2.864 valori `float32`**. Il formato `float32` rappresenta ogni numero usando 32 bit.

L'analisi non riguarda direttamente le immagini STL10, ma i vettori dei pesi estratti dai checkpoint. Le immagini servono soltanto nel piccolo pilot di utilità descritto nella sezione 8.

## 2.2 Steganografia nei modelli

In una modifica steganografica, un messaggio viene codificato nei parametri di un modello. L'obiettivo generale è far sì che il modello modificato possa ancora essere utilizzato, mentre i cambiamenti numerici risultino difficili da individuare.

Nel contesto della sicurezza, questo motiva un problema di controllo della supply chain dei modelli: un modello scaricato da una fonte esterna non dovrebbe essere considerato affidabile solo perché il file si carica correttamente o produce previsioni plausibili.

Il progetto valuta la capacità di un rilevatore di riconoscere alcune modifiche dei pesi. Non esegue malware, non incorpora codice eseguibile e non valuta un attacco operativo contro un sistema in produzione. I payload usati sono messaggi sintetici e inerti.

## 2.3 X-LSB: modifica dei bit meno significativi

LSB significa *Least Significant Bit*, cioè bit meno significativo. Un numero `float32` usa 1 bit per il segno, 8 per l'esponente e 23 per la mantissa. La mantissa contribuisce alla precisione del numero.

Una modifica X-LSB altera i primi X bit meno significativi della mantissa. Nel progetto vengono provati quattro livelli:

| Valore X | Modifica effettuata |
|---:|---|
| 1 | Il bit meno significativo della mantissa |
| 8 | Gli 8 bit meno significativi |
| 16 | I 16 bit meno significativi |
| 23 | Tutti i 23 bit della mantissa |

Aumentando X, la modifica può diventare più intensa. X=23 è la condizione usata come riferimento principale per l'addestramento e la calibrazione di E2.

È importante non interpretare `23 × 2.864 = 65.872` come numero di bit di messaggio recuperabili: è soltanto il numero massimo di posizioni di bit interessate sui 2.864 valori, non una misura della capacità effettiva del payload.

## 2.4 Spread-spectrum: distribuire il messaggio

Lo spread-spectrum è una famiglia di tecniche che distribuisce un segnale su molte componenti del contenitore. Nel prototipo del progetto, un messaggio sintetico di **16 bit** viene codificato usando 16 vettori pseudocasuali ortogonali nello spazio dei 2.864 pesi.

La matrice dei codici è generata in modo deterministico, usando una chiave/seme, l'indice del checkpoint e la ripetizione. I codici vengono ortonormalizzati. In forma semplificata, la modifica segue l'idea:

\[
\mathbf{w}_{\mathrm{mod}} =
\mathbf{w} + \frac{\alpha\,\lVert\mathbf{w}\rVert_2}{\sqrt{B}}\,\mathbf{C}\mathbf{b}
\]

Dove:

- `w` è il vettore originale dei pesi;
- `B` è il numero di bit del messaggio, qui 16;
- `C` è la matrice dei codici ortogonali;
- `b` rappresenta i bit sintetici codificati;
- `alpha` controlla l'intensità relativa della perturbazione.

Nel progetto sono valutati `alpha=0.16` e `alpha=0.24`. Il decoder ricostruisce i bit dai pesi modificati usando la chiave, la ripetizione e l'identificativo del checkpoint; non ha bisogno dei pesi benigni originali.

Questa implementazione si chiama `e2-keyed-orthogonal-spread-v0-educational`. È ispirata ai principi generali dello spread-spectrum, ma **non è il software originale MaleficNet**: non implementa la stessa pipeline di correzione degli errori (ECC/LDPC), fine-tuning e configurazione del lavoro originale. I messaggi sono sintetici e inerti.

## 2.5 Model X-Ray, rete Siamese e few-shot learning

Il progetto utilizza l'implementazione upstream di **Model X-Ray**, fissata al commit Git `a880e332f556fc71faf8d3753931005d5d019339` come submodule `external/ModelXRay`.

Il metodo trasforma il vettore dei pesi in una rappresentazione 2D di dimensione 100 × 100 e usa una rete Siamese convoluzionale per confrontare rappresentazioni di modelli benigni e modificati.

Una rete **Siamese** è costituita da due rami con la stessa architettura e gli stessi parametri. I rami producono rappresentazioni confrontabili; durante l'apprendimento il sistema impara a collocare vicini gli esempi della stessa classe e più lontani quelli di classi differenti.

Il progetto adotta un regime **few-shot**: ogni fit utilizza soltanto tre identità di checkpoint per l'addestramento, ciascuna con un esempio benigno e uno modificato. Sono quindi 3 coppie, cioè 6 esempi di training per fit.

Il punteggio principale è basato sulla distanza dai centroidi:

- si calcola un centro (*centroid*) delle rappresentazioni benigne;
- si calcola un centro delle rappresentazioni modificate;
- si confronta la distanza del campione da entrambi.

Il punteggio è definito come `distanza_benigno - distanza_stego`: un valore maggiore favorisce la classe modificata. Come metodo secondario viene usato **1-NN** (*one-nearest-neighbour*), che confronta il campione con il singolo esempio di training più vicino.

## 2.6 Architettura del sistema: host model, embedding e detector

Il progetto coinvolge componenti distinte, che è importante non confondere:

- **Host model / source model:** una delle piccole CNN pre-addestrate del model zoo GHRP/STL10. È il modello i cui pesi vengono modificati.
- **Steganographic embedding:** applica il payload sintetico al vettore dei pesi del checkpoint. Il payload non viene inserito negli input della CNN e non viene scritto nei pesi del detector.
- **Weight representation:** i pesi benigni e quelli modificati sono convertiti attraverso la pipeline di rappresentazione di Model X-Ray in immagini GF di dimensione 100 × 100.
- **Detector:** Model X-Ray usa la rete Siamese few-shot per confrontare le rappresentazioni e assegnare uno score benign/stego.
- **Decoder:** è una componente distinta dal detector. Nel caso di SPREAD_v0 recupera i bit usando la chiave e l'identificativo del checkpoint.

Il termine *generative model* non è appropriato per i modelli host usati in questo esperimento: la collezione è composta da checkpoint di CNN pre-addestrate, non da GAN, VAE o diffusion model.

![Architettura corretta: il payload viene inserito nei pesi della CNN host e Model X-Ray analizza la rappresentazione dei pesi](figures/architecture_host_detector.svg)

## 2.7 Relazione con il paper Model X-Ray e perimetro della replica

Il paper Model X-Ray propone la rappresentazione Grayscale-Fourpart (GF) e un detector Siamese few-shot per la steganalisi white-box dei pesi. L'articolo è stato pubblicato nel 2026 sul *Journal of Information Security and Applications*; per i dettagli numerici di confronto riportati qui sotto distinguiamo esplicitamente il preprint arXiv v1 del 2024 dalla versione journal, il cui abstract conferma i claim generali ma non consente di assumere che ogni dettaglio sperimentale sia rimasto invariato. Il presente progetto riutilizza componenti upstream del detector Siamese e della pipeline X-LSB, ma adotta un protocollo adattato: split congelato per identità sorgente, dieci fit, tre identità di training per fit, payload sintetici deterministici e metriche/controlli aggiuntivi. Non è una riproduzione bit-per-bit del paper.

Per X-LSB-Fill, il paper definisce l'embedding rate come \(ER = X/s\), dove \(s=32\) per pesi `float32`. Quindi X=8 corrisponde al 25%, X=16 al 50% e X=23 al 71,875%. Nel preprint v1, l'esperimento SCZ riporta per il classifier centroid intervalli di confidenza di accuracy pari a circa [0,85; 1] nell'intervallo X∈[8,18] (ER 25–56%), addestrando su tre modelli STL10 benigni e tre modificati e ripetendo il training 30 volte. I risultati E1 del progetto per il centroid, con la regola di decisione originale a margine zero, sono invece accuracy media 0,5015 a X=8 e 0,4980 a X=16; le AUROC corrispondenti sono 0,5082 e 0,5013. Esiste quindi una **discrepanza qualitativa reale** nelle condizioni X=8 e X=16. La discrepanza non si risolve osservando soltanto che X e embedding rate sono grandezze diverse: occorre distinguere le metriche e il protocollo sperimentale. L'accuracy del paper e l'AUROC del progetto sono metriche diverse; il confronto diretto qui è tra l'accuracy centroid del paper e l'accuracy centroid del progetto a margine zero, mentre le AUROC sono riportate come misura aggiuntiva del ranking.

Una differenza metodologica concreta riguarda il payload. Il preprint descrive l'uso dello stesso campione di malware per i modelli della collezione e X-LSB-Fill riempie la regione attaccabile ripetendo il payload o usando il prefisso che entra nella capacità. Il runner E1 del progetto genera invece un payload pseudo-casuale indipendente per checkpoint. Un payload comune potrebbe creare una struttura coerente tra checkpoint, ma la sua influenza è stata ora sottoposta a un controllo TRAIN-only. Il pilot mostra un forte effetto quando la stessa sequenza è allineata dall'offset zero in ogni checkpoint (`aligned_A`); non mostra però un effetto comparabile nella condizione `batch_A`, che riproduce la segmentazione in segmenti consecutivi di un flusso condiviso. Il risultato non supporta quindi l'ipotesi semplicistica che il solo riutilizzo del flusso upstream spieghi la discrepanza X=8/16. Restano possibili altre differenze: dimensione della collezione (circa 50.000 modelli nel preprint contro 1.000 nel progetto), 30 contro 10 ripetizioni, la separazione source-disjoint train/validation/test adottata da E1, la popolazione e il modello host. Nessuna di queste differenze, da sola, dimostra perché il risultato diverga.

Anche il confronto OOD va circoscritto. Il preprint valuta il trasferimento verso MaleficNet, mentre E2 valuta `e2-keyed-orthogonal-spread-v0-educational`, un encoder keyed a codici ortogonali sviluppato per questo progetto, non la pipeline originale MaleficNet. Il risultato E2 non confuta quindi il claim OOD del paper: dimostra soltanto che il detector non trasferisce il ranking alla specifica variante didattica qui testata. La prova separata della pipeline upstream MaleficNet eseguita dal gruppo è descritta nella sezione 2.7.2; non è stata usata come dataset E2. La coppia DenseNet121 è stata successivamente valutata con il detector Model X-Ray in una diagnostica post-freeze descritta nella sezione 2.7.3.

Il risultato OOD MaleficNet del preprint v1 va inoltre letto come dimostrazione circoscritta: l'esperimento include un solo modello benigno per architettura e rispettivamente 2, 4 e 7 checkpoint MaleficNet per DenseNet121, ResNet50 e ResNet101. Gli autori filtrano i fit in base ad almeno il 60% di accuracy sui campioni benigni/MaleficNet e presentano i migliori risultati; i detector selezionati erano stati addestrati con X-LSB X∈{1,2,3}. È un risultato interessante, ma con pochi target e selezione dei fit, non una stima generale di trasferimento. Il nostro E2, addestrato su X=23 e valutato su un encoder differente, non verifica quella specifica condizione. La successiva diagnostica su un singolo DenseNet121 del gruppo aggiunge un caso concreto, ma non elimina il limite di numerosità né lo shift combinato di architettura e rappresentazione.

**Collocazione rispetto alla letteratura sulla steganalisi dei modelli.** La steganalisi dei parametri di reti neurali precede questo progetto: Yin et al. studiano bias statistici nei parametri e classificatori basati su tali caratteristiche [9]. Model X-Ray propone invece una rappresentazione GF e un detector few-shot Siamese per l'analisi white-box dei pesi [1]. Un filone distinto studia la steganalisi black-box tramite caratteristiche implicite ottenute dalle uscite dei modelli, senza accedere ai parametri [10]. Il nostro progetto resta nel perimetro white-box e riutilizza la pipeline Model X-Ray: non propone una nuova rappresentazione universale né un nuovo detector generale.

**Collocazione rispetto a QIM.** Quantization Index Modulation è una tecnica consolidata di information embedding e digital watermarking [7]. È stata inoltre applicata direttamente ai pesi di reti neurali per watermarking statico e reversibile [8]. Pertanto non rivendichiamo come novità né QIM in sé né la sua applicazione ai pesi DNN. La domanda affrontata qui è più circoscritta: come si comporta uno specifico embedding scalar-dithered QIM, con payload inerte, quando viene analizzato da detector few-shot basati su Model X-Ray e sottoposto a un canale AWGN; il focus è sulla rilevabilità, sul recupero blind del payload e sul trade-off distorsione/robustezza, non sull'autenticazione reversibile del watermark.

### 2.7.1 Mappa comparativa dei filoni correlati

La letteratura si divide in filoni con obiettivi diversi; non è corretto trattare watermarking, steganografia e steganalisi come sinonimi.

**Watermarking dei parametri.** Uchida et al. [11] propongono l'inserimento di watermark nei parametri durante il training, con finalità di tutela della proprietà intellettuale. Qin et al. [8] studiano QIM reversibile per watermarking statico DNN. Questi lavori mostrano che watermarking e QIM applicati ai pesi sono già presenti in letteratura: non sono la novità rivendicata qui.

**Model steganography e stegomalware.** StegoNet [12] e le due versioni di EvilModel [13, 14] studiano il modello come contenitore per payload malevoli o nascosti. MaleficNet [2] combina spread-spectrum channel coding ed error correction; il framework di Yang et al. [15] amplia gli scenari di comunicazione nascosta nei modelli. Questi lavori motivano la minaccia. Il nostro encoder spread-spectrum è però un'implementazione educativa distinta da MaleficNet e non ne riproduce il codice o la pipeline.

**Steganalisi white-box.** Yin et al. [9] estraggono caratteristiche statistiche dei parametri; Zhao et al. [16] costruiscono un modello di riferimento tramite fine-tuning e combinano momenti statistici per rilevare payload a embedding rate ridotti. Model X-Ray [1] adotta invece una rappresentazione GF dei pesi e un detector Siamese few-shot, riportando anche trasferimento OOD verso MaleficNet. Noi riutilizziamo Model X-Ray come riferimento e non implementiamo né confrontiamo direttamente i detector statistici di Yin e Zhao.

**Steganalisi black-box.** Tang et al. [17] analizzano le probabilità di output ottenute interrogando i modelli e usano una strategia simmetrica basata su istogrammi. Cao et al. [10] estraggono feature implicite da sequenze fisse di input e addestrano un detector senza accedere ai parametri. Sono approcci complementari, ma non valutati nel nostro progetto: i nostri esperimenti sono white-box.

**QIM e sviluppi recenti.** Chen e Wornell [7] introducono QIM e dither modulation per information embedding e watermarking; la detectability di QIM è stata studiata anche nella steganalisi di altri supporti. Qin et al. [8] applicano QIM reversibile ai pesi DNN. Long et al. [18] offrono una rassegna recente del model steganography e della steganalisi white-box/black-box; Xie e Wang [19] e Hao et al. [20] mostrano sviluppi recenti sul lato embedding, rispettivamente per la riduzione della distorsione e durante la compressione del modello.

**Implicazione per la novelty claim.** Model X-Ray ha già dimostrato un caso di trasferimento LSB-to-MaleficNet; quindi E2 non introduce il concetto di generalizzazione OOD. La domanda più precisa è se tale comportamento si estenda a una diversa realizzazione keyed spread-spectrum: nei nostri esperimenti non si estende. Analogamente, QIM e la steganalisi QIM non sono nuovi in generale; la parte specifica è la valutazione di una variante scalar-dithered applicata ai pesi float32 con Model X-Ray few-shot e AWGN, misurando separatamente il decoder. I metodi white-box statistici e black-box citati sopra non sono stati confrontati direttamente: il nostro lavoro non stabilisce una classifica tra detector.

Nel 2026 la rassegna di Long et al. [18] organizza le tecniche di model steganography in metodi basati sul training, sulla modifica diretta e su backdoor, e discute separatamente steganalisi white-box e black-box. Xie e Wang [19] e Hao et al. [20] mostrano inoltre sviluppi recenti sul lato embedding. Questi lavori rafforzano la necessità di delimitare ogni risultato alla tecnica, al detector e alla popolazione effettivamente studiati.

### 2.7.2 Prova separata della pipeline originale MaleficNet

Il gruppo ha eseguito separatamente il codice upstream originale MaleficNet, vendorizzato nel submodule Model X-Ray fissato al commit `a880e332f556fc71faf8d3753931005d5d019339`. La prova ha usato un singolo host DenseNet121 su CIFAR-10, 10 epoche di fine-tuning dopo l'iniezione, seed del modello 2026, seed dell'injector 42, CPU, payload sintetico e inerte di 256 byte ASCII, `gamma=0.0009`, batch size 64 e `chunk_factor=6`. L'estrattore ha ricostruito il payload byte-per-byte; il confronto binario e lo SHA-256 del payload estratto hanno coinciso con l'originale. L'accuracy riportata sul test host è passata da 84,82% prima dell'iniezione a 85,55% dopo l'iniezione e il fine-tuning.

Questa esecuzione è una **smoke test end-to-end dell'implementazione originale**, non una replica completa dello studio MaleficNet: riguarda un solo checkpoint e non stima la variabilità tra modelli, architetture o payload. Il risultato dimostra che il gruppo ha eseguito la pipeline originale e verificato l'estrazione, ma non autorizza a dire che E2 usi MaleficNet.

### 2.7.3 Diagnostica Model X-Ray sulla coppia DenseNet121

Il runner `scripts/run_modelxray_on_maleficnet_pair.py`, descritto in [docs/MaleficNet_pair_diagnostic.md](../docs/MaleficNet_pair_diagnostic.md), è stato eseguito l'8 dicembre 2026 sui due state_dict locali prodotti dal run `densenet121_seed_2026_retry1`: un DenseNet121 benigno e il corrispondente checkpoint dopo embedding MaleficNet e fine-tuning. I controlli iniziali hanno verificato l'uguaglianza del layout ordinato dei tensori float32 e la compatibilità dei vettori flattenati. Sono stati completati **40 fit**: dieci ripetizioni per ciascun anchor X-LSB `X∈{1,2,3,23}`. Ogni fit usa tre identità TRAIN E1 come supporto; la soglia per centroid e 1-NN è calibrata separatamente sulle 200 identità E1 VALIDATION. Per i due target è stata usata la rappresentazione upstream Grayscale-Fourpart 50×50 ridimensionata a 100×100 con interpolazione bicubica. Nessun vettore E1 TEST è stato indicizzato.

| Anchor del detector | Metodo | AUROC su E1 VALIDATION | Score medio MaleficNet − benign | Fit con differenza positiva |
|---|---|---:|---:|---:|
| X=1 | Centroid | 0,5001 | +5,59×10⁻¹⁰ | 5/10 |
| X=1 | 1-NN | 0,5002 | +1,86×10⁻¹⁰ | 4/10 |
| X=2 | Centroid | 0,5001 | +1,12×10⁻⁹ | 5/10 |
| X=2 | 1-NN | 0,5003 | −4,28×10⁻⁹ | 1/10 |
| X=3 | Centroid | 0,4988 | +1,12×10⁻⁹ | 3/10 |
| X=3 | 1-NN | 0,4995 | −9,31×10⁻¹⁰ | 4/10 |
| X=23 | Centroid | **0,8834** | −9,74×10⁻⁷ | 1/10 |
| X=23 | 1-NN | **0,8019** | −1,28×10⁻⁶ | 0/10 |

Per tutte le otto combinazioni anchor/metodo, il numero di decisioni `benign_predicted_stego` e `maleficnet_predicted_stego` coincide e il numero di coppie separate correttamente (benigno non segnalato e MaleficNet segnalato) è **0/10**. Poiché i due conteggi di segnalazione coincidono e non compare alcuna decisione congiunta corretta, i due checkpoint ricevono la stessa decisione binaria in ciascuno dei dieci fit. Le differenze medie di score sono prossime a zero per X=1–3 e dell'ordine di 10⁻⁶, con segno negativo, per X=23: il detector non assegna al checkpoint MaleficNet uno score più simile alla classe stego rispetto al checkpoint benigno.

La validation chiarisce come leggere il risultato. A X=23 il controllo ID sintetico resta discriminativo (AUROC 0,883 centroid e 0,802 1-NN), ma questa capacità non si trasferisce alla coppia MaleficNet. A X=1–3, invece, le AUROC di validation sono circa 0,50: questi fit non costituiscono controlli positivi efficaci nella collezione E1 e quindi non permettono di interpretare un'assenza di rilevamento sul target come una prova specifica su MaleficNet.

Questa è una **diagnostica esplorativa su una sola coppia**, non una stima di generalizzazione. Non vengono calcolate AUROC, TPR o FPR sul target a due checkpoint: le 40 ripetizioni variano supporto e inizializzazione del detector, non il numero di modelli MaleficNet indipendenti. Inoltre il detector è addestrato su piccole CNN STL-10 E1 da 2.864 pesi, mentre il target è DenseNet121; il risultato negativo riflette uno shift combinato di architettura e rappresentazione e non isola la causa MaleficNet. Il follow-up non replica l'Experiment 2.5 del paper e non modifica le metriche ufficiali E1/E2. Il riepilogo aggregato è pubblicato in [results/maleficnet_pair_diagnostic_v1](../results/maleficnet_pair_diagnostic_v1/README.md); configurazione, CSV per-fit e checkpoint restano locali.

## 2.8 Metriche: come leggere i numeri

| Metrica | Significato pratico |
|---|---|
| **AUROC** | Misura quanto bene il sistema ordina i campioni modificati sopra quelli benigni considerando tutte le soglie. 1,0 è perfetto; 0,5 è circa casuale. |
| **Accuracy** | Percentuale totale di previsioni corrette a una soglia specifica. |
| **TPR / Recall** | Quota di campioni modificati che il sistema identifica correttamente. |
| **FNR** | Quota di campioni modificati che il sistema non rileva; vale `1 - TPR`. |
| **FPR** | Quota di campioni benigni erroneamente segnalati come modificati. |
| **Precision** | Tra i campioni segnalati come modificati, quanti sono davvero modificati. |
| **F1-score** | Media armonica tra precision e recall. |
| **AUPRC** | Area sotto la curva precision-recall; utile per valutare il compromesso tra precision e richiamo. |
| **Deviazione standard (SD)** | Misura quanto i valori delle diverse ripetizioni variano attorno alla media. |

Un'AUROC di 0,5 indica che il punteggio non ordina in modo utile le due classi. Un valore sotto 0,5 può indicare che, in media, l'ordinamento è invertito rispetto alla direzione attesa; non significa automaticamente che si possa ottenere un rilevatore affidabile semplicemente invertendo il segno, soprattutto senza una valutazione separata e preregistrata.

Per le metriche che richiedono una decisione binaria viene usata, tra le altre, la soglia `val_youden`, scelta sulla validation attraverso l'indice di Youden (`TPR - FPR`). La soglia è selezionata sui dati di validation e poi mantenuta fissa sul test: non viene scelta guardando i risultati OOD del test.

# 3. Dataset, split e provenienza

## 3.1 Collezione dei checkpoint

La ricerca utilizza 1.000 checkpoint di piccole CNN provenienti dalla collezione GHRP/STL10. Ogni checkpoint finale viene rappresentato da 2.864 valori `float32`.

Il riferimento alla collezione è il record Zenodo **6631784**: <https://zenodo.org/records/6631784>.

I checkpoint originali, gli archivi completi e alcuni file intermedi di grandi dimensioni non sono inclusi nella repository pubblica. I dati devono essere ottenuti dalla fonte originaria e utilizzati rispettando i relativi termini. Il progetto non ridistribuisce automaticamente i diritti sui dati di terze parti.

È importante distinguere due file citati nel flusso di preparazione:

- `dataset.pt` contiene immagini e label STL10 pre-elaborate;
- `weights.npy` contiene i pesi numerici estratti dai checkpoint CNN.

Non sono due copie dello stesso dataset: servono a scopi differenti.

## 3.2 Suddivisione dei modelli

Lo split congelato è composto da:

| Partizione | Identità di checkpoint |
|---|---:|
| Training pool | 600 |
| Validation | 200 |
| Test | 200 |
| **Totale** | **1.000** |

La separazione avviene per identità del modello sorgente. Le versioni benigna e modificata dello stesso checkpoint restano nella stessa partizione. Questo evita che una variante del modello finisca nel training e l'altra nel test.

**Come viene costruito il test appaiato e dove viene inserito il payload.** Per ogni identità sorgente assegnata a uno split, la pipeline costruisce due rappresentazioni dello stesso checkpoint: una benigna (pesi originali, label 0) e una stego (copia dei pesi dopo l'inserimento del payload sintetico, label 1). Quindi, sì: nel TEST il payload viene applicato ai checkpoint dello split riservato per generare gli esempi stego da confrontare con la controparte benigna. Non vengono però aggiunte nuove identità sorgente indipendenti né dati di malware reale; ogni coppia resta interamente nello stesso split. In E2 il detector è addestrato e calibrato solo su X-LSB; la variante spread-spectrum e il relativo payload sintetico da 16 bit compaiono solo nella valutazione OOD del TEST. Le 200 identità E2 producono dunque 200 coppie appaiate per condizione, non 400 checkpoint indipendenti.

I dettagli sono registrati in `manifests/e1_uniform_v1/protocol.json` e `manifests/e1_uniform_v1/splits.csv`. L'hash SHA-256 dello split è:

`3f4236bf2b3e7a91e11dd67037c5dc3262382fd8c77ce333b49f30d6e4b93a6f`

L'hash SHA-256 atteso della matrice originale dei pesi è:

`5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`

Questi hash permettono di verificare che i file utilizzati corrispondano a quelli previsti dal protocollo. Lo split è stato congelato prima delle esecuzioni finali, ma la storia di sviluppo aveva già esplorato la stessa collezione di modelli: non va descritto come un holdout esterno completamente nuovo.

## 3.3 Ripetizioni

Sono eseguiti dieci fit per configurazione e piattaforma. I fit riutilizzano le stesse 200 identità di test, ma cambiano le selezioni few-shot e i semi di addestramento. Le dieci ripetizioni misurano quindi la variabilità tra fit, non dieci dataset di test indipendenti.

Non è corretto interpretare 10 × 200 = 2.000 osservazioni come 2.000 checkpoint sorgente indipendenti.

# 4. Disegno sperimentale

## 4.1 E1 - Baseline in-distribution X-LSB

**Domanda:** il rilevatore few-shot ispirato a Model X-Ray riconosce pesi modificati con X-LSB?

Sono valutati X = 1, 8, 16 e 23. Il rilevatore viene addestrato usando esempi X-LSB e poi valutato sulle identità di test riservate. Il metodo centroid è l'analisi principale; 1-NN è un metodo secondario.

Le esecuzioni sono state effettuate su Ubuntu e replicate su Mac M4, utilizzando la stessa collezione di checkpoint e lo stesso split. La replica Mac è una verifica su una diversa piattaforma di calcolo, non un esperimento su una nuova architettura CNN.

## 4.2 E2 - Trasferimento a una famiglia di embedding diversa

**Domanda:** un rilevatore addestrato e calibrato esclusivamente su X-LSB X=23 riconosce anche la modifica spread-spectrum sintetica?

Il protocollo E2 mantiene:

- training e validation esclusivamente su X-LSB X=23;
- tre coppie benigno/modificato per fit;
- dieci fit per piattaforma;
- soglia scelta sulla validation LSB;
- test appaiato sulle stesse 200 identità sorgente per ID e OOD;
- AUROC centroid come metrica primaria;
- 1-NN, alpha=0.16 e metriche a soglia come analisi secondarie.

La condizione ID è X-LSB X=23. Le condizioni OOD sono spread-spectrum alpha=0.24 (primaria) e alpha=0.16 (secondaria). Lo stesso rilevatore addestrato in ciascun fit valuta le diverse condizioni: non viene riaddestrato tra ID e OOD.

La metrica primaria è la differenza appaiata:

`Delta AUROC = AUROC(spread alpha=0.24) - AUROC(LSB X=23)`

Una differenza negativa indica che il ranking del rilevatore peggiora sulla condizione spread rispetto alla condizione LSB dello stesso fit.

Prima di aprire il test sono stati previsti controlli di integrità, verifica delle soglie e autorizzazione distinta alla fase di test. Il protocollo congelato e il record di autorizzazione sono conservati come documenti di audit separati.

### Audit esplorativi post-freeze su TRAIN

Due analisi supplementari hanno studiato separatamente l'intensità e il contenuto nominale del payload. L'audit geometrico ha appaiato la norma L2 relativa per identità, con scarto assoluto massimo di circa 1,35 × 10⁻⁹. Il successivo audit a payload appaiato ha usato lo stesso messaggio sintetico di 16 bit per X-LSB e spread-spectrum su 20 identità TRAIN: entrambi i decoder lo hanno recuperato esattamente in 20 casi su 20 e il massimo scarto L2 è stato 1,42 × 10⁻⁹.

Questi controlli non appaiano la ridondanza: X-LSB ripete il messaggio 4.117 volte, mentre spread-spectrum usa 16 codici ortogonali. Non hanno addestrato né valutato detector, non hanno letto validation o TEST e non modificano le AUROC ufficiali. I metodi e i limiti sono descritti in [audit L2](../docs/E2_MATCHED_L2_TRAIN_AUDIT.md) e [audit a payload appaiato](../docs/E2_MATCHED_PAYLOAD_TRAIN_AUDIT.md).


### Analisi detector-level supplementare matched-L2 (TRAIN-only, 8 dicembre 2026)

Il follow-up `scripts/run_e2_matched_l2_internal.py` ha affrontato la principale debolezza del confronto iniziale: non limitarsi a pareggiare la norma L2, ma addestrare e valutare detector su condizioni X-LSB e spread-spectrum con distorsione L2 appaiata per checkpoint. Le 600 identità TRAIN sono state divise in un pool di 200 identità da cui campionare i supporti, 100 identità di calibrazione e 300 identità di valutazione; le ultime due partizioni sono disgiunte dal support pool e tra loro. Sono stati eseguiti dieci fit per ciascuna famiglia di training, usando tre identità di supporto per fit. Il detector X-LSB è stato addestrato su X-LSB X=23; il detector SPREAD_MATCHED è stato addestrato sullo spread-spectrum con norma L2 per checkpoint abbinata a X-LSB. Le soglie sono state selezionate sulla partizione di calibrazione TRAIN.

I risultati completi sono nella [tabella aggregata](../results/e2/matched_l2_detector_train_only_v1/summary.csv) e negli [intervalli bootstrap](../results/e2/matched_l2_detector_train_only_v1/primary_paired_auroc_bootstrap_ci.csv). Il follow-up rafforza l'interpretazione secondo cui la perdita di trasferimento non dipende soltanto dalla magnitudine L2. Tuttavia, non appaia la ridondanza del messaggio: X-LSB ripete il messaggio di 16 bit 4.117 volte, mentre lo spread-spectrum lo distribuisce su 16 codici ortogonali. Tutte le identità di calibrazione e valutazione appartengono alla partizione TRAIN originale: non si tratta di un test esterno e non sostituisce le metriche ufficiali E2.

## 4.3 E3 - Controlli matched e analisi retrospettiva

**Domanda:** il calo di E2 può essere spiegato da differenze nei modelli benigni o da metadati associati alle classi?

E3 rianalizza i punteggi prodotti da E2. Per ciascuna identità sorgente controlla la presenza di una versione benigna e una modificata. Verifica inoltre l'equilibrio dei metadati, la stabilità dei punteggi benigni e le metriche ottenute mantenendo fissa la soglia di validation.

E3 non riaddestra il rilevatore e non crea un nuovo insieme di test indipendente. È un'analisi di controllo successiva all'apertura del test E2.

# 5. Risultati E1: baseline X-LSB

## 5.1 AUROC centroid

| X-LSB | Ubuntu AUROC | Ubuntu AUPRC (media ± SD) | Mac M4 AUROC | Mac M4 AUPRC (media ± SD) |
|---:|---:|---:|---:|---:|
| 1 | 0,500150 | 0,504064 ± 0,001444 | 0,500209 | 0,504417 ± 0,001155 |
| 8 | 0,508233 | 0,509345 ± 0,025420 | 0,509388 | 0,510389 ± 0,025776 |
| 16 | 0,501293 | 0,512234 ± 0,021902 | 0,501425 | 0,512511 ± 0,023323 |
| **23** | **0,901863** | **0,902063 ± 0,069213** | **0,904378** | **0,904875 ± 0,065256** |

L'AUPRC è calcolata sui punteggi continui e non dipende dalla soglia binaria; la deviazione standard è quella campionaria tra i dieci fit. Il test contiene 200 esempi benigni e 200 modificati, quindi il riferimento casuale dell'AUPRC è circa 0,50.

A X=1, X=8 e X=16 AUROC e AUPRC rimangono vicine al caso: in queste condizioni il rilevatore non ordina in modo utile i campioni benigni e modificati. A X=23 entrambe le metriche salgono a circa 0,90, indicando una buona capacità di distinguere le due classi nella collezione studiata.

### Confronto critico con il risultato SCZ di Model X-Ray

La discrepanza non riguarda soltanto la metrica di ranking: usando il centroid a margine zero, l'accuracy E1 è circa 0,502 a X=8 e 0,498 a X=16, mentre il preprint v1 di Model X-Ray riporta per il proprio esperimento SCZ un intervallo di confidenza circa [0,85; 1] per X∈[8,18]. I due protocolli non sono identici e il nostro risultato non è una replica riuscita di quel claim. In particolare, il preprint usa un payload condiviso tra i modelli della collezione, mentre E1 usa payload indipendenti per checkpoint. Il pilot TRAIN-only ha manipolato questa differenza: la sequenza identica allineata per ogni checkpoint è fortemente rilevabile, ma l'emulazione upstream-like a flusso batch condiviso resta vicina al caso a X=8. L'esito non sostiene quindi che la sola politica di payload spieghi il divario; la causa della discrepanza resta aperta e viene analizzata nella sezione seguente.

### Audit esplorativo della politica del payload: pilot `e1_paired` (TRAIN-only; 8 dicembre 2026)

Il pilot ha usato `support_design=e1_paired`, 600 identità E1 TRAIN suddivise in 100 candidate support, 200 calibrazione e 300 valutazione; gli anchor erano X=8 e X=23, con cinque ripetizioni per ciascuna delle quattro politiche di training (`batch_A`, `aligned_A`, `independent_permuted`, `independent_random`), per un totale di 40/40 fit. Ogni fit è stato valutato sulle sei politiche previste. Il finalizer ha prodotto le tabelle aggregate con 2.000 replicazioni bootstrap appaiate. Il run non ha indicizzato E1 VALIDATION/TEST né E4/E5 TEST; questi risultati non modificano le metriche ufficiali.

La tabella riporta la media e la deviazione standard dell'AUROC per-fit (cinque fit) per il detector centroid addestrato con `aligned_A` a X=8:

| Payload di valutazione | AUROC media per-fit ± SD |
|---|---:|
| `aligned_A` | **1,000 ± 0,000** |
| `aligned_B` | 0,846 ± 0,072 |
| `batch_A` | 0,567 ± 0,046 |
| `batch_B` | 0,532 ± 0,047 |
| `independent_permuted` | 0,560 ± 0,023 |
| `independent_random` | 0,500 ± 0,009 |

I due contrasti primari preregistrati a X=8 (delta calcolata come differenza tra AUROC medie per-fit) sono:

| Contrasto, detector centroid addestrato su `aligned_A` | Delta AUROC | IC bootstrap 95% |
|---|---:|---:|
| `aligned_A - aligned_B` | +0,154 | [0,104; 0,221] |
| `aligned_A - independent_permuted` | +0,440 | [0,408; 0,472] |

Questi risultati mostrano che il detector risponde fortemente alla sequenza esatta condivisa e all'allineamento per checkpoint: cambiare l'ordine dei byte mantenendo lo stesso istogramma riduce la prestazione, e usare permutazioni indipendenti la riduce ulteriormente. Questo non prova che la rete memorizzi letteralmente il payload; dimostra sensibilità alla manipolazione controllata della sequenza/correlazione.

Il controllo secondario più vicino al comportamento upstream è però diverso. Con detector addestrato su `batch_A`, l'AUROC media per-fit su `batch_A` è 0,513 ± 0,036 (AUROC pooled 0,514); il contrasto `batch_A - independent_permuted` è soltanto +0,026 [0,001; 0,050]. L'intervallo pointwise esclude di poco zero, ma la dimensione dell'effetto è piccola e le due condizioni restano entrambe vicine al caso. A X=23 il controllo positivo funziona: il detector `batch_A` ottiene AUROC media per-fit 1,000 sulla valutazione `batch_A`, e mantiene AUROC elevata anche sulle altre politiche. Il sistema è quindi in grado di rilevare l'embedding più intenso, ma l'esito a X=8 non è spiegato dalla sola segmentazione di un flusso sintetico condiviso.

L'interpretazione è circoscritta. `aligned_A` assegna a ogni checkpoint la stessa sequenza a partire dall'offset zero; `batch_A` riproduce invece la segmentazione in segmenti consecutivi del flusso batch dell'implementazione upstream. Le due condizioni non sono intercambiabili. Il forte effetto di `aligned_A` non dimostra che la politica del paper produca la stessa firma. Il test `batch_A` è un'emulazione meccanica con payload sintetici inerti, non una replica del payload malware né dell'intero protocollo SCZ. Inoltre il pilot ha cinque fit; gli intervalli bootstrap sono pointwise, non corretti per confronti multipli, e non sostituiscono una fase confermativa a X=8/16. Pertanto la discrepanza E1 X=8/16 rispetto al preprint v1 resta **irrisolta**: il risultato esclude una spiegazione semplicistica basata sul solo payload allineato, ma non tutte le differenze di protocollo.

### Ablation del support design `paper_distinct` (TRAIN-only; 9 dicembre 2026)

Per verificare separatamente il disegno di supporto 3+3, è stato completato un run `paper_distinct` con tre identità benigne e tre identità stego distinte per fit. Il run ha coperto X=8/16/23, 30 ripetizioni per ciascuna delle quattro politiche di training e sei politiche di valutazione: **360/360 fit**. Sono state mantenute le partizioni TRAIN interne da 100 candidate support, 200 identità di calibrazione e 300 di valutazione. Non sono state indicizzate E1 VALIDATION/TEST né E4/E5 TEST.

A X=8, per il detector centroid addestrato su `aligned_A`:

| Payload di valutazione | AUROC media per-fit ± SD |
|---|---:|
| `aligned_A` | **0,9995 ± 0,0013** |
| `aligned_B` | 0,7093 ± 0,1043 |
| `independent_permuted` | 0,5486 ± 0,0200 |

I contrasti preregistrati a X=8, con 2.000 replicazioni bootstrap a due livelli, sono:

| Contrasto | Delta AUROC | IC bootstrap 95% |
|---|---:|---:|
| `aligned_A - aligned_B` (primario) | +0,2902 | [0,2519; 0,3272] |
| `aligned_A - independent_permuted` (primario) | +0,4510 | [0,4347; 0,4663] |
| `batch_A - independent_permuted` (secondario, detector addestrato su `batch_A`) | +0,0187 | [0,0095; 0,0285] |

Per il detector addestrato su `batch_A`, le AUROC medie per-fit a X=8 sono 0,5287 ± 0,0305 su `batch_A` e 0,5101 ± 0,0228 su `independent_permuted`. Il contrasto secondario è piccolo anche se l'intervallo pointwise esclude zero: entrambe le condizioni restano vicine al caso.

A X=16, il detector `aligned_A` mantiene AUROC 1,000 sulla valutazione `aligned_A`, mentre `aligned_B` e `independent_permuted` sono vicini al caso (0,5213 e 0,5156). A X=23 il controllo positivo resta forte: AUROC 1,000 su `aligned_A`, 0,8954 su `aligned_B` e 0,8297 su `independent_permuted`. Il detector `batch_A` raggiunge AUROC 0,99997 sulla propria valutazione `batch_A` a X=23.

L'ablation conferma la forte sensibilità alla sequenza esattamente allineata nelle condizioni controllate. Non dimostra però che la politica upstream-like a flusso batch condiviso spieghi la discrepanza originaria E1 X=8/16: a X=8 le due condizioni del confronto `batch_A` restano entrambe vicine al caso. La discrepanza rimane irrisolta.

Il disegno `paper_distinct` è una **ablation del support design**, non un confronto appaiato a 30 ripetizioni con `e1_paired`: il pilot `e1_paired` precedente ha cinque ripetizioni e usa un diverso disegno del supporto. I due run non isolano quindi causalmente l'effetto del support design. Gli intervalli bootstrap sono pointwise e non corretti per confronti multipli. I risultati aggregati sono pubblicati in `results/e1/payload_correlation_paper_distinct_20261209/`; metriche per-fit, score per identità e manifest completo dei payload restano nell'archivio locale. Le metriche ufficiali E1 e gli split congelati non sono stati modificati.

![E1 - AUROC centroid per intensità X-LSB su Ubuntu e Mac M4](../results/figures/e1/e1_platform_auroc.png)



## 5.2 Metriche a soglia

Con la soglia selezionata sulla validation (`val_youden`), a X=23:

| Metrica | Ubuntu | Mac M4 |
|---|---:|---:|
| Accuracy media | 0,82125 | 0,82300 |
| FPR medio | 0,1550 | 0,1605 |

L'accuratezza dipende dalla soglia usata, mentre AUROC misura il ranking su tutte le soglie. Per questo le due metriche vanno lette insieme.

## 5.3 Confronto hardware

L'audit descrittivo E1 ha riportato un tempo medio della sezione misurata di 217,124 secondi su Ubuntu e 104,412 secondi su Mac M4, con un rapporto Ubuntu/Mac di circa 2,079. Non è un benchmark causale della CPU: la macchina Ubuntu era una macchina virtuale e sistema operativo, virtualizzazione, processore, build TensorFlow e memoria sono fattori confondenti. Il timing esclude inoltre alcune fasi iniziali e la scrittura dei CSV.

La conclusione principale di E1 non riguarda la velocità: è la conferma che la condizione X-LSB X=23 è riconoscibile dal rilevatore, mentre le altre intensità testate non lo sono in modo utile.

# 6. Risultati E2: trasferimento OOD

## 6.1 AUROC centroid

| Condizione | Ubuntu AUROC (media ± SD) | Ubuntu AUPRC (media) | Mac M4 AUROC (media ± SD) | Mac M4 AUPRC (media) |
|---|---:|---:|---:|---:|
| ID: X-LSB X=23 | **0,904273 ± 0,063014** | **0,904619** | **0,904300 ± 0,059861** | **0,904341** |
| OOD: spread alpha=0,24 | 0,477620 ± 0,039926 | 0,492045 | 0,474500 ± 0,037686 | 0,488265 |
| OOD: spread alpha=0,16 | 0,494701 ± 0,024164 | 0,497873 | 0,491042 ± 0,022405 | 0,496086 |

Gli aggregati ufficiali pubblicano l'AUPRC media ma non la sua deviazione standard per fit; per questo non viene inventata una SD AUPRC. Anche qui la prevalenza delle classi è bilanciata e l'AUPRC casuale è circa 0,50.

La differenza primaria appaiata OOD-ID (alpha=0,24) è:

| Piattaforma | Delta AUROC medio |
|---|---:|
| Ubuntu | -0,426653 |
| Mac M4 | -0,429800 |

La differenza è negativa in tutte e dieci le ripetizioni su entrambe le piattaforme, secondo i record pubblicati.

![E2 - AUROC ID e OOD per piattaforma](../results/e2_final/plots/e2_centroid_id_ood_means.png)

![E2 - Delta AUROC appaiato OOD-ID per ciascuna ripetizione](../results/e2_final/plots/e2_delta_auroc_primary_per_repeat.png)



## 6.2 Metodo secondario 1-NN

| Condizione | Ubuntu AUROC | Mac M4 AUROC |
|---|---:|---:|
| ID: X-LSB X=23 | 0,820174 | 0,816670 |
| OOD: spread alpha=0,24 | 0,480515 | 0,480939 |

Anche il metodo secondario mostra lo stesso andamento generale. L'evidenza non dipende quindi soltanto dalla scelta del metodo centroid, pur rimanendo il centroid la metrica primaria preregistrata.

## 6.3 Interpretazione

Il rilevatore mantiene un AUROC vicino a 0,90 sulla condizione ID X-LSB, ma scende a 0,475-0,495 sulle condizioni spread-spectrum. Questi valori sono **compatibili con prestazioni al livello del caso** entro la variabilità tra fit: non sono sufficienti per sostenere un ranking inverso affidabile. Il risultato indica che la rappresentazione appresa usando X-LSB non si trasferisce alla particolare famiglia di modifica sintetica testata.

È corretto parlare di **mancato trasferimento nelle condizioni sperimentali considerate**. Non è corretto concludere che ogni tecnica spread-spectrum sia non rilevabile, che il sistema Model X-Ray sia inutile o che il progetto abbia riprodotto MaleficNet.

## 6.4 Accordo tra piattaforme

Le medie ID sono quasi identiche: la differenza Mac-Ubuntu è circa +0,000028. Per spread alpha=0,24 la differenza Mac-Ubuntu è -0,003120; per alpha=0,16 è -0,003659. Anche le differenze primarie OOD-ID sono molto simili: -0,426653 su Ubuntu e -0,429800 su Mac M4.

Questo è un buon accordo a livello aggregato. Non viene rivendicata una riproduzione bit-per-bit dell'addestramento TensorFlow.

## 6.5 Follow-up detector-level a distorsione L2 appaiata (TRAIN-only)

Il follow-up valuta due famiglie di detector addestrate separatamente, ciascuna con dieci fit: `XLSB` e `SPREAD_MATCHED`. Le due famiglie sono valutate sulle stesse 300 identità di valutazione TRAIN e sulle stesse condizioni: X-LSB X=23, spread-spectrum matched-L2, spread alpha=0,24 e alpha=0,16. La tabella riporta media ± deviazione standard tra fit.

| Detector addestrato su | Condizione valutata | AUROC centroid | AUROC 1-NN |
|---|---|---:|---:|
| X-LSB | X-LSB X=23 | 0,7348 ± 0,1890 | 0,9132 ± 0,1349 |
| X-LSB | Spread matched-L2 | 0,4672 ± 0,0464 | 0,4565 ± 0,0242 |
| Spread matched-L2 | Spread matched-L2 | 0,5527 ± 0,0564 | 0,5449 ± 0,0530 |
| Spread matched-L2 | X-LSB X=23 | 0,5599 ± 0,2566 | 0,5169 ± 0,2833 |

La differenza primaria è appaiata per fit e checkpoint:

| Detector addestrato su | Metodo | Δ AUROC (spread matched-L2 − X-LSB) | IC bootstrap 95% |
|---|---|---:|---:|
| X-LSB | Centroid | −0,2676 | [−0,4017; −0,1395] |
| X-LSB | 1-NN | −0,4567 | [−0,5195; −0,3681] |
| Spread matched-L2 | Centroid | −0,0072 | [−0,1583; +0,1512] |
| Spread matched-L2 | 1-NN | +0,0280 | [−0,1219; +0,1987] |

Gli intervalli sono ottenuti con 1.000 replicazioni bootstrap a due livelli, ricampionando identità checkpoint e fit e mantenendo appaiate le coppie benign/stego. Le due differenze del detector X-LSB escludono zero; quelle del detector SPREAD_MATCHED includono zero. Il detector X-LSB mostra quindi una perdita netta di ranking sullo spread anche a norma relativa L2 appaiata. Il detector addestrato sullo spread, tuttavia, resta solo moderatamente discriminativo sulla propria condizione (AUROC 0,553/0,545): non si può concludere che lo spread-spectrum sia facilmente rilevabile dal detector few-shot.

Le soglie sono selezionate sulla calibrazione TRAIN tramite massimizzazione dell'indice di Youden; le FPR/FNR medie associate non sono tassi operativi nominali al 5%. La prova resta interna alla partizione TRAIN e non fornisce una conferma indipendente. Anche il payload non è perfettamente matched in termini di ridondanza: X-LSB ripete 4.117 volte il messaggio di 16 bit, lo spread usa 16 codici ortogonali. Questo follow-up restringe, ma non elimina, la criticità di fairness.

# 7. Risultati E3: controlli sui campioni appaiati

Per il metodo centroid e alpha=0,24:

| Metrica | Ubuntu ID | Ubuntu OOD | Mac ID | Mac OOD |
|---|---:|---:|---:|---:|
| AUROC | 0,9043 | 0,4776 | 0,9043 | 0,4745 |
| TPR | 0,8135 | 0,1815 | 0,8190 | 0,1785 |
| FNR | 0,1865 | 0,8185 | 0,1810 | 0,8215 |
| FPR | 0,1820 | 0,1820 | 0,1750 | 0,1750 |
| Concordanza matched | 0,9265 | 0,4765 | 0,9280 | 0,4800 |

**TPR** è la quota di modificati correttamente riconosciuti. Passa da circa 81-82% a circa 18%. **FNR** è la quota di modificati mancati e sale a circa 82%.

La **FPR identica tra ID e OOD non è un risultato indipendente**: il codice di controllo verifica che i punteggi benigni siano esattamente gli stessi tra condizioni (`max_benign_score_difference = 0`) e mantiene la medesima soglia di validation per ogni fit. La FPR invariata è quindi una conseguenza strutturale attesa e va interpretata come controllo di coerenza del pairing, non come prova autonoma di robustezza.

Il controllo sui metadati produce una baseline di maggioranza del 50%, come previsto dalla costruzione con una versione benigna e una modificata per ogni identità. Questo riduce la possibilità che i soli metadati controllati risolvano il compito, ma non esclude qualsiasi possibile scorciatoia di preprocessing o rappresentazione.

La parte informativa di E3 è la caduta della TPR, l'aumento complementare della FNR e la bassa concordanza appaiata per i campioni spread. E3 resta un'analisi post-hoc sui medesimi risultati E2, non un nuovo holdout indipendente.

![E3 - TPR e FPR sotto condizioni ID e OOD](../results/e3_final/plots/e3_centroid_tpr_fpr.png)



# 8. Pilot di utilità e intensità delle perturbazioni

Prima del test principale è stato eseguito un piccolo pilot solo su tre checkpoint appartenenti al training pool e su 256 immagini per modello. Le reti CNN originali sono state ricostruite dai parametri e valutate senza fine-tuning.

| Condizione | Accuracy media immagini | Differenza dal benigno | Norma relativa L2 |
|---|---:|---:|---:|
| Benigno originale | 37,2396% | 0,0000 punti percentuali | 0% |
| X-LSB X=23 | 26,0417% | -11,1979 pp | 31,2191% |
| Spread alpha=0,16 | 35,6771% | -1,5625 pp | 16,0000% |
| Spread alpha=0,24 | 31,3802% | -5,8594 pp | 24,0000% |

Nel pilot, il recupero dei 16 bit sintetici è riuscito per tutti e tre i checkpoint in entrambe le condizioni spread. Tuttavia tre modelli e 256 immagini non sono sufficienti per affermare che lo spread-spectrum preservi in generale l'utilità di una rete neurale.

Il pilot riportato in tabella misura una perturbazione relativa media di X-LSB X=23 pari al 31,2191%, contro 16% e 24% per le due condizioni spread. Separatamente, l'audit G2 su 20 checkpoint del training pool ha misurato una norma relativa media X-LSB pari a 0,312615 (31,2615%). I due valori provengono da insiemi di checkpoint differenti e non vanno confusi. Il confronto ufficiale E2 mantiene quindi una differenza di intensità e di capacità del payload. Un audit geometrico esplorativo successivo ha appaiato la norma relativa L2 per identità, ma non ha modificato il protocollo né le metriche ufficiali E2.

**Ipotesi interpretativa da verificare.** Una possibile spiegazione è che il detector, almeno in parte, abbia appreso a riconoscere l'entità o la distribuzione della perturbazione numerica associata a X-LSB X=23, più che una firma specifica dell'operazione LSB. Nel pilot, X-LSB X=23 produce una perturbazione relativa intorno al 31,2% e riduce l'accuracy media delle CNN di 11,20 punti percentuali; le condizioni spread hanno norme relative del 16% e 24% e riduzioni di accuracy più contenute. Il fatto che X=1, 8 e 16 siano vicini al caso e che lo spread OOD non trasferisca il ranking è compatibile con questa ipotesi, ma **non la dimostra**: famiglie di embedding, distribuzione del rumore, capacità del payload e norma relativa cambiano insieme.

### Audit geometrico esplorativo a norma L2 appaiata (TRAIN-only)

Per affrontare parzialmente il confondente relativo all'ampiezza della perturbazione è stato eseguito un audit aggiuntivo, successivo al freeze E2, su 20 identità selezionate deterministicamente dal pool TRAIN del manifest E1 (seed 42, repeat 0). Per ciascuna identità è stata ricostruita la perturbazione X-LSB X=23 attraverso la pipeline canonica; il parametro alpha dello spread-spectrum è stato poi impostato uguale alla norma relativa L2 misurata su quella stessa identità. L'analisi non ha addestrato né valutato detector e non ha letto validation o test.

| Misura | Risultato |
|---|---:|
| Identità TRAIN | 20 |
| Relative L2 media X-LSB | 0,3126152990 |
| Relative L2 media spread appaiata | 0,3126152989 |
| Scarto assoluto medio tra le norme | 4,77 × 10⁻¹⁰ |
| Scarto assoluto massimo | 1,35 × 10⁻⁹ |
| Similarità coseno media tra i vettori perturbazione | -0,008466 |
| Recupero esatto del payload spread | 20/20 (100%) |

La norma relativa è quindi appaiata con errore numerico trascurabile nel campione considerato. La similarità coseno media prossima a zero indica un basso allineamento medio tra le direzioni delle due perturbazioni in queste 20 identità; non dimostra ortogonalità generale né una differenza causale nella rilevabilità. Il recupero esatto riguarda il solo payload spread sintetico da 16 bit.

Questo audit **non appaia la capacità del payload**: X-LSB X=23 interessa fino a 23 posizioni di bit per ciascuno dei 2.864 pesi, mentre lo spread trasporta 16 bit sintetici. Il numero di posizioni interessate da X-LSB non va interpretato come numero di bit indipendenti recuperabili. L'audit, inoltre, non misura AUROC, TPR, utility del modello host o generalizzazione.

Il confronto geometrico mostra che è possibile controllare la norma relativa mantenendo differenti le direzioni delle perturbazioni; non stabilisce se il detector risponderebbe diversamente a X-LSB e spread a parità di norma. Per verificare questa ipotesi servirebbe un protocollo detector distinto, con capacità del payload controllata e un nuovo holdout indipendente. I TEST già consultati restano esclusi da qualsiasi nuova selezione o valutazione.

Gli artefatti, gli input G2, lo script, le configurazioni e i relativi hash sono pubblicati in `results/e2_matched_l2_train/`. Questa analisi è un'aggiunta esplorativa e non modifica il protocollo E2 congelato né i suoi risultati ufficiali.

# 9. Limiti e validità delle conclusioni

1. **Provenienza e famiglie di architetture limitate.** E1/E2/E4 derivano dalla raccolta GHRP/STL10 del record Zenodo 6631784; E5 v1/v2 derivano da due cohort hash-disgiunti del record CIFAR-10 CNN-small 6620869. Le fonti sono due record, ma non rappresentano una verifica su provider indipendenti né su famiglie architetturali eterogenee; il secondo cohort E5 non è una replica esterna indipendente.
2. **Le ripetizioni non sono nuovi test set.** I dieci fit riutilizzano la stessa popolazione TEST all'interno di ciascun esperimento: 200 identità E1/E2, 769 E4, 150 E5 v1 e 193 E5 v2. Le differenze tra fit descrivono variabilità di training/supporto, non dieci campioni indipendenti della popolazione né un intervallo bootstrap sulle identità.
3. **Confronto del payload solo parzialmente appaiato.** Il confronto ufficiale E2 resta quello congelato, con X-LSB X=23 e spread-spectrum da 16 bit. Due audit post-freeze su 20 identità TRAIN hanno approfondito i confondenti: il primo ha appaiato la norma L2; il secondo ha usato lo stesso messaggio nominale di 16 bit in entrambe le codifiche, verificandone il recupero esatto e appaiando nuovamente la norma L2. Nel secondo audit X-LSB ripete il messaggio 4.117 volte nei propri slot, mentre spread lo distribuisce su 16 codici ortogonali. La ridondanza e la geometria non sono quindi appaiate. Nessuno dei due audit ha valutato il detector: le AUROC ufficiali restano invariate e il confronto causale tra tecniche rimane limitato.
4. **E3 retrospettivo.** E3 analizza i punteggi di E2 dopo l'apertura del test; non costituisce un nuovo holdout cieco.
5. **Payload sintetici.** Non sono stati incorporati né eseguiti malware o contenuti eseguibili.
6. **Pilot di utilità limitato.** La valutazione di utilità usa tre checkpoint e 256 immagini per modello; non supporta conclusioni generali.
7. **Artefatti raw incompleti.** Non tutti i checkpoint originali, le predizioni per campione e gli intermedi locali sono redistribuiti nella repo.
8. **Riproducibilità numerica.** I risultati aggregati tra Ubuntu e Mac sono vicini, ma non si rivendica identità bitwise tra gli addestramenti.
9. **Storia di sviluppo.** La stessa collezione era stata esplorata durante le fasi preliminari; lo split congelato non equivale a una validazione esterna indipendente.
10. **Shortcut non completamente esclusi.** I controlli E3 riducono alcune spiegazioni alternative, ma non dimostrano che qualsiasi forma di leakage o scorciatoia sia impossibile. La FPR stabile è attesa per costruzione perché gli score benigni non cambiano; non va usata come evidenza autonoma.
11. **Interpretazione dell'AUROC OOD.** Le medie inferiori a 0,50 sono accompagnate da variabilità tra fit e da intervalli descrittivi che attraversano 0,50; la conclusione prudente è “al livello del caso”, non “ranking invertito”.
12. **Holdout E2 non indipendente a livello di progetto.** E2 riutilizza le 200 identità TEST già valutate in E1: lo spread-spectrum resta non visto dal detector in training/validation, ma il test non è un nuovo holdout esterno né cieco rispetto alle precedenti analisi E1.
13. **Remediation E4 non dimostrata nel protocollo congelato v1.** B e C sono entrambi al livello del caso sulla validation QIM pulita; quel protocollo non include un controllo positivo QIM interno. Il follow-up TRAIN-only della sezione 11.6 aggiunge un controllo positivo diagnostico per una diversa variante shared-layout ad alta ridondanza, ma non dimostra un beneficio noise-aware. Inoltre C è addestrato fino a eta=0,005, mentre il TEST include anche livelli maggiori.
14. **Confronto A vs B/C non appaiato per collezione sorgente.** A proviene dalla collezione E1 da 1.000 modelli, mentre B/C e il TEST E4 usano una matrice sorgente distinta da 5.119 identità; le prestazioni non isolano il solo effetto dell'embedding.
15. **Tracciabilità E4 pubblica parziale.** I riepiloghi aggregati sono versionati, ma ledger di accesso, configurazione esecutiva e risultati per checkpoint restano locali; l'esecuzione completa non è ricostruibile dalla sola repository.
16. **Popolazione E5 circoscritta.** E5 v1 usa 1.000 checkpoint CNN-small CIFAR-10; E5 v2 usa 1.279 checkpoint validi del cohort hyperparameter-random (1.280 richiesti, uno escluso per vettore di pesi non finito), suddivisi in 895 TRAIN, 191 VALIDATION e 193 TEST. I due cohort sono distinti per identità/hash ma provengono dallo stesso record Zenodo e dalla stessa famiglia CNN-small: non dimostrano generalizzazione a ulteriori provider, dataset o architetture.
17. **Controllo positivo E5 limitato.** In E5 v2 X-LSB X=23 è riconosciuto moderatamente soltanto dal detector A (AUROC 0,663 centroid e 0,687 1-NN); B e C restano vicini al caso (rispettivamente 0,498/0,538 e 0,449/0,464). Il controllo positivo supporta la sensibilità di A alla condizione X-LSB adottata, non la sensibilità generale dei tre detector né quella al QIM.
18. **Funzionalità host E5 non misurata.** La norma L2 relativa quantifica la distorsione dei pesi, ma non sostituisce una valutazione dell'accuracy o della funzionalità della CNN. E5 non autorizza conclusioni sulla conservazione dell'utilità del modello.
19. **Ripetizioni E5.** I dieci fit usano le stesse identità TEST: 150 in E5 v1 e 193 in E5 v2; non sono rispettivamente 1.500 o 1.930 identità indipendenti. Le AUROC sono medie descrittive sulle ripetizioni per ciascuna condizione; non si devono confondere con una singola AUROC aggregata sugli score o con incertezza campionaria sulle identità.
20. **Tracciabilità E5.** Per E5 v1 i riepiloghi aggregati, `run_config.json` e il marcatore di apertura sono versionati, mentre risultati per-fit, predizioni e cache restano locali; inoltre il run registra `project_commit` 88061c7b..., mentre script e manifest sono stati aggiunti successivamente con il commit c23337c, e non contiene un hash SHA-256 autonomo del runner eseguito. Per E5 v2 sono pubblicati protocollo, split, selezioni supporto, riepiloghi aggregati e per-fit, configurazione sorgente, marker di apertura e manifest di recupero con hash; predizioni complete, cache e checkpoint restano locali.


21. **Apertura E5 v2 interrotta e recuperata.** Il runner originale ha creato il marker write-once di avvio e materializzato le cache TEST/payload, ma non ha scritto i CSV finali dei detector né il marker finale. Lo scoring è stato completato in un output separato, riusando cache, fit e soglie congelate. La sequenza è tracciata e descritta nella sezione 12.8; non va presentata come una seconda apertura indipendente né come una procedura originale terminata senza interruzioni.

La conclusione sostenibile è: **per la collezione GHRP/STL10, il rilevatore Siamese few-shot e i livelli di perturbazione testati, un sistema addestrato e calibrato su X-LSB X=23 non trasferisce le proprie prestazioni di ranking alla specifica implementazione spread-spectrum sintetica valutata in E2.**

**Nota aggiuntiva E5 v2.** Il cohort hyperparameter-random è hash-disgiunto dal precedente E5 ma proviene dallo stesso record Zenodo e dalla stessa famiglia CNN-small. Il controllo positivo X-LSB è moderato soltanto per A; B e C non mostrano sensibilità convincente. I dieci fit riutilizzano le stesse 193 identità TEST: la variabilità tra fit non equivale a un intervallo di confidenza bootstrap sulla popolazione delle identità.
































































# 10. Conclusioni

Il progetto fornisce una valutazione controllata di un rilevatore few-shot per modifiche steganografiche dei pesi di reti neurali. E1 mostra che il detector riconosce la condizione X-LSB X=23 nella collezione studiata, ma non le intensità X=1, 8 e 16: per X=8 e X=16 permane una discrepanza qualitativa rispetto al preprint v1 di Model X-Ray. Il pilot TRAIN-only sulla politica del payload mostra un effetto forte per sequenze esattamente allineate tra checkpoint, ma la condizione upstream-like a flusso batch condiviso resta vicina al caso a X=8; la differenza di payload non è quindi una spiegazione sufficiente e la causa della discrepanza resta aperta. E2 mostra che la capacità ID non si trasferisce alla specifica tecnica spread-spectrum sintetica implementata per il progetto: le AUROC OOD sono al livello del caso entro la variabilità osservata. E3 documenta una forte perdita di TPR sui campioni modificati, mentre la FPR invariata è un controllo strutturale atteso perché i punteggi benigni e la soglia restano invariati; E3 resta retrospettivo e non fornisce un nuovo holdout indipendente.

Il progetto ha inoltre verificato la pipeline upstream originale MaleficNet end-to-end su un singolo DenseNet121, con payload sintetico e inerte recuperato byte-per-byte. Questa esecuzione distingue l'audit dell'implementazione originale dal prototipo spread-spectrum educativo di E2, ma un singolo modello non dimostra riproducibilità generale o robustezza su più architetture.

E4 ed E5 valutano una specifica variante scalar-dithered QIM. Nel protocollo E4 v1 il training noise-aware non dimostra un vantaggio e B/C sono già vicini al caso sulla validation pulita. Un follow-up TRAIN-only con gamma=0,52, 179 ripetizioni e layout condiviso ottiene AUROC 0,648 centroid e 0,625 1-NN su 5 fit, ma con distorsione L2 relativa media 25,86% e TPR al FPR calibrato 5% rispettivamente 12,32% e 9,92%. È un controllo positivo diagnostico per quella variante, non una conferma del QIM v1. Un successivo confronto B/C sullo stesso schema shared-layout non mostra un miglioramento noise-aware. E5 v1 e v2 mostrano che il recupero del payload e la rilevabilità del modello sono proprietà distinte. Nel nuovo cohort E5 v2, su 193 identità TEST e dieci fit per detector, le AUROC QIM restano 0,4868–0,5195 per gamma=0,10 senza rumore; sull'intera griglia gamma a eta=0 non emerge una separazione utile. A FPR nominale 5%, la TPR QIM resta circa 5–6%. Il controllo X-LSB è moderatamente riconosciuto soltanto da A, non da B/C.

Il decoder E5 v2 recupera esattamente il payload gamma=0,10 fino a eta=0,01 e gamma=0,20 fino a eta=0,02, ma la norma L2 relativa media registrata (||stego−clean||₂/||clean||₂) è rispettivamente 8,2888 e 16,5804, cioè circa 828,9% e 1.658,0%. La robustezza di decodifica a questi livelli è quindi ottenuta con una perturbazione molto grande; non è un risultato di watermarking a bassa distorsione e non dimostra la conservazione della funzionalità host. E5 non misura direttamente l'accuracy delle CNN.

Nel complesso, il lavoro fornisce una caratterizzazione comparativa e circoscritta, non una nuova tecnica universale di embedding o un detector nuovo. E5 v2 aggiunge un secondo cohort hash-disgiunto, ma la scala RMS registrata è circa 173,5 volte quella del run E5 v1 e le distorsioni risultano molto elevate: non è quindi una replica a bassa distorsione né rafforza in modo diretto la conclusione di E5 v1. La causa della differenza di scala resta da verificare sui pesi sorgente. Inoltre, E5 v2 non è una replica indipendente per fonte o architettura perché riutilizza lo stesso record Zenodo e la stessa famiglia CNN-small. Le conclusioni non vanno generalizzate a tutti i metodi QIM/spread-spectrum, a tutte le reti o a tutte le pipeline di steganalisi.

## Stato conclusivo della FASE 1

La FASE 1 è composta da tre esperimenti conclusi:

1. **E1 — Baseline X-LSB:** replica controllata del detector Model X-Ray sul protocollo adottato.
2. **E2 — Generalizzazione OOD:** valutazione dello stesso detector su SPREAD_v0, mai presentato durante il training.
3. **E3 — Experimental controls:** controlli retrospettivi sui risultati E2, senza nuovo training e senza un nuovo test set indipendente.

I risultati, le figure e le limitazioni di E1-E3 costituiscono il nucleo della valutazione sul trasferimento tra famiglie di embedding. L'estensione E4 è stata implementata, addestrata e valutata sul TEST held-out congelato. Il detector resta al livello del caso sul QIM v1 esaminato. Follow-up diagnostici TRAIN-only dimostrano rilevabilità moderata per un QIM shared-layout ad alta ridondanza, ma il confronto B/C noise-aware non mostra un beneficio consistente. E5 comprende due cohort hash-disgiunti della raccolta CIFAR-10 CNN-small. Nel TEST E5 v2, A/B/C restano al livello del caso sul QIM; X-LSB X=23 è riconosciuto moderatamente soltanto da A. Tuttavia il `reference_rms_train_only` registrato per E5 v2 è 19,2084, circa 173,5 volte il valore 0,1107 del run E5 v1; le distorsioni L2 di v2 sono molto elevate. Il risultato va trattato come stress test a scala diversa e non come replica a bassa distorsione; la causa della differenza non è risolta. E5 non misura direttamente la funzione host. Le due estensioni QIM E4/E5 e i due cohort E5 sono distinti per protocolli e popolazioni, ma E5 v1/v2 condividono la fonte Zenodo e la famiglia generale CNN-small: non sono repliche indipendenti per provider o architettura.


## Rispondenza alla proposta comunicata il 24 novembre 2026

La proposta discussa con i docenti comprendeva la baseline X-LSB, il trasferimento a uno spread-spectrum non visto dal detector, una tecnica di micro-perturbazione, il canale rumoroso e una possibile remediation noise-aware. Il confronto con il lavoro effettivamente svolto è il seguente:

| Aspetto proposto | Lavoro effettivamente svolto | Valutazione onesta |
|---|---|---|
| Replicare Model X-Ray su X-LSB | E1 riusa componenti upstream e adotta un protocollo controllato a dieci fit | Realizzato come replica controllata adattata; non è una riproduzione bit-per-bit del paper |
| Generalizzare a spread-spectrum non visto in training | E2 valuta `e2-keyed-orthogonal-spread-v0-educational`, implementazione didattica a codici ortogonali | E2 non usa MaleficNet. La pipeline upstream originale è stata eseguita separatamente su un DenseNet121 con payload inerte recuperato byte-per-byte; la successiva diagnostica Model X-Ray sulla coppia (40 fit) non ha separato i due checkpoint. È un caso singolo con shift CNN-small→DenseNet121, non una replica OOD di Experiment 2.5. Il freeze e l'autorizzazione E2 del 22 ottobre 2026 precedono la comunicazione del 24 novembre |
| Sviluppare una nuova tecnica di embedding a micro-perturbazioni | E4 usa scalar-dithered QIM, 16 bit, 8 ripetizioni e gamma 0,05 | QIM è un metodo noto, non un algoritmo inventato in questo progetto. Il contributo è l'adattamento sperimentale ai pesi float32 e la sua valutazione appaiata sotto AWGN; non rivendichiamo una nuova famiglia di embedding |
| Misurare il noisy channel | E4 misura separatamente decoder, detector e funzione host su cinque livelli AWGN | Il decoder e la funzione host producono misure interpretabili; il detector resta al livello del caso per il QIM e il range testati |
| Valutare la remediation noise-aware | Protocollo E4 v1 e follow-up shared-layout TRAIN-only | Il confronto ufficiale B/C resta inconclusivo; sul follow-up shared-layout, C non migliora B e a eta=0 risulta peggiore | Il controllo positivo shared-layout è diagnostico e distinto dal QIM v1; non dimostra un miglioramento noise-aware |
| Estendere la caratterizzazione QIM a una collezione distinta | E5 usa 1.000 checkpoint CNN-small CIFAR-10 con split 700/150/150 e valutazione held-out su 150 identità | E5 fornisce evidenza su una nuova collezione e su un protocollo separato; non è però un confronto controllato di trasferimento STL10-to-CIFAR10, né una valutazione della funzionalità host |

Il TEST E4 include inoltre eta=0,0075, 0,01 e 0,02, valori superiori al massimo eta=0,005 usato per il training noise-aware di C: sono condizioni di stress fuori dal range di augmentation, non una conferma di robustezza entro il range di training. Il detector A è un riferimento di trasferimento: è addestrato/calibrato sulla collezione E1 da 1.000 modelli, mentre E4 usa una diversa matrice sorgente da 5.119 identità con hash differente. Il confronto A contro B/C può quindi riflettere anche una differenza di collezione sorgente e non va interpretato come confronto controllato tra soli metodi di embedding.


E5 v2 aggiunge un secondo cohort hash-disgiunto della stessa fonte CIFAR-10. Le AUROC QIM restano fra 0,487 e 0,520 per A/B/C e centroid/1-NN, con TPR circa 5–6% alla FPR nominale del 5%. Tuttavia, il `reference_rms_train_only` registrato per v2 è 19,2084, contro 0,1107 nel metadata del run E5 v1 (circa 173,5 volte maggiore); le distorsioni L2 di v2 sono molto elevate. Va quindi letto come stress test a scala diversa, non come evidenza che rafforza la conclusione su QIM a bassa distorsione. Il controllo X-LSB è moderatamente riconosciuto soltanto da A; B e C non superano un controllo positivo efficace. La causa della differenza di scala non è risolta senza pesi sorgente e distribuzione RMS per checkpoint; inoltre E5 v2 non è una replica esterna indipendente.

# 11. Estensione FASE 2 — E4 QIM/AWGN: stato al 30 novembre 2026

## 11.1 Domanda e protocollo

E4 studia se il noise-aware training può migliorare la robustezza del detector Model X-Ray alle perturbazioni AWGN applicate dopo l'embedding QIM, mantenendo un controllo del tasso di falsi positivi. Il protocollo `e4_qim_model_xray_noise_robustness_v1` e l'addendum esecutivo sono stati congelati il 29 novembre 2026, prima del training dei detector.

Il dataset E4 comprende 5.119 identità sorgente, separate per checkpoint in 3.583 TRAIN, 767 VALIDATION e 769 TEST. Il test set è riservato. L'embedding usa scalar-dithered QIM, 16 bit, 8 ripetizioni e gamma 0,05. Il rumore è IID Gaussian AWGN, con livelli di training B pari a eta=0 e livelli di training C pari a eta=0, 0,0025 e 0,005. La validation usa eta=0 e 0,005; il protocollo riserva al test eta=0, 0,005, 0,0075, 0,01 e 0,02.

I tre detector previsti sono:

- **A — baseline di trasferimento:** X-LSB X=23, addestrato sul riferimento E1;
- **B — QIM clean:** training QIM senza augmentation AWGN;
- **C — QIM noise-aware:** training QIM con assegnazione deterministica dei tre livelli eta ai tre checkpoint di supporto.

B e C condividono, per ogni ripetizione, le stesse identità di supporto e lo stesso seed. Le soglie sono calibrate sulla validation pulita (eta=0) e riutilizzate senza modifica alle altre condizioni.

## 11.2 Preparazione, preflight e training

Il dry-run del generatore ha caricato soltanto TRAIN e VALIDATION (3.583 e 767 identità) e ha escluso 769 identità TEST; il controllo ha confermato che l'accesso ai vettori TEST era bloccato. Il preflight ufficiale ha superato tutti gli 11 controlli: branch e working tree, versioni Python e pacchetti, ambiente Ubuntu 24.04 x86_64 CPU-only, submodule Model X-Ray fissato, hash E1/E4, 30 selezioni di supporto e isolamento del test set.

Sono stati eseguiti ed esportati **30 fit ufficiali**: 10 per A, 10 per B e 10 per C. L'audit strutturale locale ha verificato la presenza dei file obbligatori per tutti i 30 fit; i riepiloghi contengono 20 righe per A e 160 righe per B/C (metodi, livelli di validation e target FPR). Prima della valutazione held-out, la suite aggiornata `python -m pytest tests/ -q` ha riportato **48 test superati** in 29,27 secondi e 63 warning di deprecazione, senza test falliti. Il dry-run del valutatore è terminato con `E4 TEST EVALUATION DRY-RUN OK`: ha verificato 30 fit, il campionamento congelato di 256 immagini STL-10 validation e la presenza dei 769 percorsi TEST (385 fixed-seed e 384 random-seed), senza leggere vettori TEST o contenuti dei checkpoint.

Gli artefatti completi dei fit sono conservati localmente in `$HOME/mlsec-local/runs/e4/detector_a_xlsb_x23_v1/` e `$HOME/mlsec-local/runs/e4/detectors_bc_qim_v1/`. I modelli esportati e i dataset sorgente non sono committati nel repository: il protocollo vieta di pubblicare i checkpoint sorgente e gli artefatti locali di grandi dimensioni. Il repository pubblica codice, specifiche, manifest, protocolli e risultati di pilot.

## 11.3 Risultati di validation

Le AUROC centroid medie sui dieci fit sono:

| Detector | Condizione di training | Validation | AUROC centroid (media ± SD) | AUROC 1-NN (media ± SD) |
|---|---|---|---:|---:|
| A | X-LSB X=23 | E1 validation | 0,8840 ± 0,0785 | 0,8031 ± 0,0706 |
| B | QIM clean | E4 validation, eta=0 | 0,5010 ± 0,0050 | 0,4984 ± 0,0038 |
| C | QIM noise-aware | E4 validation, eta=0 | 0,4995 ± 0,0043 | 0,4991 ± 0,0074 |

Per la validation E4 a eta=0,005, le AUROC centroid medie sono 0,4998 ± 0,0018 per B e 0,4996 ± 0,0037 per C; le AUROC 1-NN sono 0,4986 ± 0,0050 per B e 0,5005 ± 0,0035 per C.

I risultati B/C sono vicini al livello del caso sulla validation. In questi dati non emerge un vantaggio di validation del detector C rispetto a B. Questo è un limite sostanziale per la domanda di remediation: se il detector clean B non distingue già i campioni QIM puliti, non esiste una capacità di base affidabile rispetto alla quale misurare un recupero dovuto a C. Il protocollo congelato v1 non include un controllo positivo QIM interno, selezionato senza usare il TEST, che dimostri la sensibilità della pipeline GF/detector a una condizione QIM rilevabile. I follow-up TRAIN-only descritti nella sezione 11.6 sono stati progettati successivamente e forniscono un controllo positivo solo per una variante shared-layout molto più ridondante; non modificano il protocollo v1. Detector A usa la validation E1, mentre B/C usano la validation E4: i valori di A non sono quindi un confronto appaiato con B/C. Le conclusioni sul confronto B/C restano limitate alla validation e non anticipano l'esito sul test set.

### 11.3.1 Audit diagnostico post hoc degli embedding B/C

L'audit dei supporti TRAIN nei 20 fit ufficiali rileva un rapporto tra distanza cross-ID di classe diversa e distanza cross-ID della stessa classe pari a 0,999558 per B e 0,999746 per C. Le coppie benign/stego dello stesso checkpoint sono invece molto più vicine. Il risultato è coerente con embedding che conservano la somiglianza dell'identità sorgente senza separare efficacemente le classi tra checkpoint diversi.

L'analisi non ha eseguito nuovo training né letto validation o TEST. Non identifica una causa radice unica e non dimostra l'efficacia o l'inefficacia generale del noise-aware training. Metodo, risultati e limiti sono descritti in [E4 B/C embedding audit](../docs/e4/E4_BC_EMBEDDING_COLLAPSE_AUDIT.md).


## 11.4 Pilot QIM di micro-perturbazione e canale AWGN

Il pilot QIM/AWGN è separato dal training dei detector. È stato eseguito su **100 modelli selezionati dal pool TRAIN**, con **256 immagini per modello**, su Ubuntu e Mac M4. Per gamma=0,05 l'embedding scalar-dithered QIM usa 16 bit, 8 ripetizioni e delta assoluto 0,0088663; la perturbazione relativa L2 media dei pesi stego è **0,004681, pari allo 0,468%**. QIM è una tecnica nota e distinta dallo spread-spectrum usato in E2: in questo progetto viene adattata al vettore dei pesi float32 e studiata sotto AWGN, non proposta come nuovo algoritmo di embedding.

Il rumore AWGN è applicato dopo l'embedding e ha deviazione standard sigma = eta × RMS di riferimento. La tabella riporta il BER del decoder e la differenza di accuracy del modello host tra il checkpoint stego rumoroso e il checkpoint benigno sottoposto alla stessa realizzazione di rumore.

| eta AWGN | BER medio | Recupero esatto del payload | Delta accuracy host (punti percentuali) |
|---:|---:|---:|---:|
| 0 | 0,00% | 100% | 0,000 |
| 0,005 | 0,00% | 100% | -0,047 |
| 0,01 | 4,06% | 54% | -0,121 |
| 0,02 | 43,25% | 0% | -0,031 |
| 0,05 | 50,81% | 0% | +0,020 |

La variazione di accuracy host è contenuta in questo pilot: il valore assoluto del delta resta sotto 0,13 punti percentuali in tutte le condizioni mostrate. Questo non dimostra una conservazione generale dell'utilità: il campione comprende una sola collezione, 100 modelli e 256 immagini per modello.

Il decoder mostra invece una degradazione progressiva: il recupero resta perfetto fino a eta=0,005, scende a un recupero esatto del 54% a eta=0,01 e si avvicina al caso a eta=0,02–0,05. I riepiloghi QIM bit-error dei 100 modelli sono concordi tra Ubuntu e Mac M4; il confronto host-accuracy mostra differenze numeriche molto piccole, compatibili con le differenze floating-point tra piattaforme. Il livello eta=0,05 appartiene soltanto alla griglia esplorativa del pilot su TRAIN e non è una condizione di valutazione del test set E4 congelato.

Queste misure descrivono il **decoder del payload** e la **funzione host**; non sono metriche del detector Model X-Ray. La risposta del detector è misurata separatamente nella validation B/C della sezione 11.3 e, dopo il completamento del protocollo, sul TEST held-out nella sezione 11.5. Anche sul TEST le AUROC restano vicine a 0,50 e non emerge un vantaggio sistematico del training noise-aware rispetto al training clean.

## 11.5 Valutazione TEST held-out: risultati e limiti

**La valutazione finale E4 TEST è stata completata il 30 novembre 2026.** Il runner ha ripetuto preflight e controlli sugli input, ha aperto lo split TEST congelato e ha terminato con `E4 HELD-OUT TEST EVALUATION COMPLETED`. Sono state valutate 769 identità sorgente, cinque livelli AWGN (`eta = 0; 0,005; 0,0075; 0,01; 0,02`) e tutti i 30 fit (10 ciascuno per A, B e C). L'audit della funzione host è stato completato su tutti i 769 checkpoint. Le soglie specifiche di ciascun fit sono rimaste quelle calibrate sulla validation: non è stata eseguita alcuna ricalibrazione sul TEST.

La suite automatica aggiornata ha riportato 48 test superati e 63 warning di deprecazione. Il bootstrap ha usato 10.000 repliche, seed 20261129 e ricampionamento appaiato per identità sorgente, con stratificazione `source_pool × RMS decile` definita usando TRAIN. Gli output completi per checkpoint e per fit, il registro di accesso, la configurazione e gli artefatti dei 30 modelli sono stati salvati localmente in `$HOME/mlsec-local/runs/e4/e4_heldout_test_v1/` e non sono inclusi in Git. I riepiloghi aggregati selezionati per la consegna sono invece versionati in [`results/e4/heldout_test_v1/`](../results/e4/heldout_test_v1/): comprendono metriche detector centroid, differenze appaiate B/C AUROC e AUPRC, decoder e funzione host.

### 11.5.1 Detector: prestazioni sul QIM TEST

AUROC centroid media sui dieci fit per detector:

| eta AWGN | Detector A | Detector B | Detector C |
|---:|---:|---:|---:|
| 0 | 0,499626 | 0,499327 | 0,499685 |
| 0,005 | 0,499988 | 0,500667 | 0,499899 |
| 0,0075 | 0,499412 | 0,499633 | 0,501843 |
| 0,01 | 0,500092 | 0,501571 | 0,498985 |
| 0,02 | 0,500458 | 0,500721 | 0,500604 |

Tutti gli intervalli bootstrap al 95% delle AUROC centroid aggregate pubblicate includono 0,50. La repository pubblica anche le AUPRC centroid aggregate, comprese tra 0,500482 e 0,503113. Alla soglia congelata con target FPR 5%, la TPR dei tre detector nei cinque livelli eta varia tra 3,63% e 6,53%, con FNR superiore al 93%. Le metriche assolute complete del metodo 1-NN non sono invece incluse nelle tabelle aggregate versionate e non vengono usate qui come evidenza quantitativa verificabile dalla repository.

Questi numeri non indicano una capacità discriminativa utile per identificare l'embedding QIM nel test considerato. Il risultato è coerente con la validation B/C, ma ora è confermato da una valutazione held-out secondo il protocollo congelato. Il detector A è un baseline trasferito da X-LSB; B è addestrato su QIM clean e C su QIM noise-aware: nessuno dei tre mostra un AUROC superiore al caso in modo supportato dagli intervalli di confidenza. A è stato però addestrato/calibrato sulla collezione E1 (1.000 modelli; SHA-256 `5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`) e valutato sulla diversa collezione E4 (5.119 identità; SHA-256 `1e3b24093286d85715e3a2377639e33444d7ad5c9b8449f82ecac4d02b1fb4b0`): va quindi letto come riferimento di trasferimento, non come confronto controllato con B/C a parità di dati sorgente.

### 11.5.2 Confronto appaiato tra training QIM clean e noise-aware

La repository pubblica due tabelle appaiate: `detector_paired_bc_auroc.csv` e `detector_paired_bc_auprc.csv`, ciascuna con 10 righe (cinque livelli eta × due metodi di scoring), per un totale di 20 differenze aggregate C−B. Tutti gli intervalli bootstrap al 95% di queste differenze includono zero. L'esecuzione locale è descritta come produttrice anche di `detector_paired_BC_differences.csv` con 120 confronti, incluse metriche a soglia; quel file non è però versionato e non è verificabile dalla repository pubblica. Non attribuiamo quindi ai 120 confronti il valore di evidenza pubblicamente riproducibile.

In ogni caso, l'assenza di una differenza C−B statisticamente distinguibile da zero nel protocollo congelato v1 non dimostra che la remediation sia inefficace in generale: B è già al livello del caso sulla validation pulita. Un follow-up TRAIN-only successivo ha fornito un controllo positivo diagnostico con QIM shared-layout ad alta ridondanza, ma su quella variante il training noise-aware C non migliora B e a eta=0 è peggiore. La conclusione corretta è che **non è stato dimostrato un miglioramento noise-aware; il risultato dipende dalla variante di embedding e il quesito generale resta aperto**.

### 11.5.3 Decoder: recupero del payload sotto AWGN

| eta AWGN | BER medio (IC 95%) | Recupero esatto (IC 95%) |
|---:|---:|---:|
| 0 | 0,000% (0–0) | 100,00% (100–100) |
| 0,005 | 0,000% (0–0) | 100,00% (100–100) |
| 0,0075 | 0,268% (0,179–0,366) | 95,84% (94,41–97,14) |
| 0,01 | 3,909% (3,584–4,243) | 52,02% (48,50–55,53) |
| 0,02 | 44,124% (43,222–45,018) | 0,00% (0–0) |

Il recupero è perfetto con eta=0 e 0,005; resta elevato a 0,0075; si riduce a circa metà dei checkpoint a 0,01 e scompare a 0,02. Il BER del 44,12% a eta=0,02 è vicino al 50% atteso da una ricostruzione quasi casuale di bit binari. La perturbazione stego pulita misurata sul TEST ha norma L2 relativa media pari a **0,005756 (0,576%)**, con IC 95% 0,478–0,680%.

Il risultato quantifica la robustezza del **decoder**, non quella del detector: un payload recuperabile non implica che Model X-Ray sappia rilevare il modello che lo contiene.

### 11.5.4 Funzione dei modelli host

Sul campione deterministico di 256 immagini STL-10 validation, l'accuracy media è 21,2588% per i checkpoint benigni e 21,2786% per quelli stego in assenza di rumore. La differenza appaiata stego−benigno è **+0,0198 punti percentuali**, con IC 95% da −0,0020 a +0,0417 punti percentuali.

| eta AWGN | Delta accuracy stego+AWGN vs benign+stesso AWGN (punti percentuali) | IC 95% |
|---:|---:|---:|
| 0 | +0,0198 | −0,0020–+0,0417 |
| 0,005 | +0,0234 | −0,0005–+0,0477 |
| 0,0075 | +0,0335 | +0,0081–+0,0594 |
| 0,01 | +0,0117 | −0,0147–+0,0391 |
| 0,02 | +0,0152 | −0,0107–+0,0437 |

Le differenze sono molto piccole e non indicano una perdita di accuracy host attribuibile all'embedding nelle condizioni misurate. Tuttavia, l'accuracy assoluta media è modesta (circa 21,3%): il risultato supporta soltanto una conclusione relativa sui 769 checkpoint e sulle 256 immagini usate nell'audit, non una garanzia generale di utilità su altri modelli, dataset o task.

### 11.5.5 Conclusione e limiti

E4 TEST porta a quattro conclusioni distinte:

1. **Rilevamento nel protocollo v1:** A, B e C non mostrano capacità discriminativa utile sul QIM e sulla collezione TEST studiati; le AUROC centroid sono al livello del caso.
2. **Remediation nel protocollo v1:** non si osserva un vantaggio misurabile di C rispetto a B. Il follow-up TRAIN-only shared-layout mostra inoltre che C non supera B neppure con una variante più ridondante; non è corretto generalizzare questa conclusione a ogni schema noise-aware.
3. **Recupero del payload:** il decoder tollera rumore nullo e lieve, ma perde rapidamente affidabilità da eta=0,01 e non ottiene recuperi esatti a eta=0,02.
4. **Funzione host:** la differenza di accuracy tra modelli stego e benigni appaiati è trascurabile nel campione testato, ma l'accuracy assoluta dei checkpoint resta bassa e l'audit usa un campione di 256 immagini.

Il TEST è held-out rispetto ai fit e alle soglie congelate di questo protocollo, ma appartiene alla stessa collezione GHRP/STL10 e non equivale a una validazione esterna su una nuova famiglia di architetture o dataset. Le metriche non dimostrano che ogni metodo QIM sia invisibile, né che ogni modello host preservi la propria utilità. Inoltre, il registro di accesso e i risultati per checkpoint non sono versionati, quindi la repository non consente una verifica indipendente dell'intera esecuzione. E4 è completo come esecuzione del protocollo riportato, ma il quesito detector/remediation resta inconclusivo nella configurazione QIM esaminata.

## 11.6 Follow-up TRAIN-only: QIM shared-layout e controllo diagnostico (8 dicembre 2026)

Dopo l'analisi del protocollo congelato E4 v1 sono stati eseguiti tre follow-up esplorativi, tutti limitati alle 3.583 identità TRAIN. Nessuno indicizza vettori VALIDATION o TEST; non modificano il protocollo v1, le soglie o i risultati held-out già pubblicati. I riepiloghi sono conservati in [E4 supplementary TRAIN-only diagnostics](../results/e4/train_only_diagnostics_v2/).

### 11.6.1 Screening QIM con layout per-checkpoint

Il runner `scripts/e4/run_e4_qim_train_only_positive_control.py` ha esaminato gamma 0,05, 1 e 5 con layout keyed dipendente dal checkpoint. Il disegno usa tre identità di supporto per fit, 200 identità di calibrazione e 500 identità di valutazione disgiunte, ma soltanto **un fit per gamma**: è uno screening, non una stima stabile tra fit.

| Gamma | L2 relativo medio | AUROC centroid | AUROC 1-NN | TPR centroid a FPR calibrato 5% | TPR 1-NN a FPR calibrato 5% |
|---:|---:|---:|---:|---:|---:|
| 0,05 | 0,0063 (0,63%) | 0,496 | 0,498 | 7,0% | 4,8% |
| 1 | 0,1258 (12,58%) | 0,506 | 0,503 | 4,6% | 7,2% |
| 5 | 0,6288 (62,88%) | 0,508 | 0,512 | 5,0% | 2,6% |

Il payload è recuperato esattamente nel 100% delle identità valutate per tutte e tre le intensità. Anche gamma=5, che induce una distorsione relativa L2 media di circa 62,9%, non produce una separazione discriminativa utile. Poiché ogni gamma ha un solo fit, non vengono calcolati intervalli tra fit e non si deve interpretare lo screening come prova definitiva.

### 11.6.2 Controllo positivo diagnostico con layout condiviso

Il runner `scripts/e4/run_e4_qim_shared_key_replication.py` ha confrontato X-LSB X=23 con scalar-dithered QIM a gamma=0,52, 179 ripetizioni e posizioni/dithering condivisi tra checkpoint. I payload rimangono indipendenti per checkpoint. Sono state usate tre identità di supporto per fit, 200 identità di calibrazione, 500 identità di valutazione e cinque fit.

| Condizione | L2 relativo medio | AUROC centroid (media ± SD) | AUROC 1-NN (media ± SD) | TPR a FPR calibrato 5%: centroid / 1-NN |
|---|---:|---:|---:|---:|
| QIM shared-layout | 0,2586 (25,86%) | 0,6484 ± 0,0845 | 0,6254 ± 0,0314 | 12,32% / 9,92% |
| X-LSB X=23 | 0,3102 (31,02%) | 0,7590 ± 0,0611 | 0,6709 ± 0,0774 | 21,56% / 12,88% |

Il decoder QIM recupera esattamente il payload nel 100% dei casi. Gli intervalli bootstrap appaiati QIM−X-LSB sono −0,1107 [−0,1955; −0,0389] per centroid e −0,0465 [−0,1157; +0,0221] per 1-NN. La configurazione QIM shared-layout a gamma=0,52 e 179 ripetizioni fornisce quindi un **controllo positivo diagnostico moderato**. Il confronto numerico con lo screening checkpoint-specific non isola però l'effetto del layout: nello screening pubblicato cambiano anche gamma (5 invece di 0,52), numero di ripetizioni (8 invece di 179) e numero di fit (1 invece di 5). Il risultato dimostra la detectability moderata della configurazione completa ad alta ridondanza, non che il solo layout condiviso ne sia la causa. Il runner `run_e4_qim_shared_key_ablation.py` implementa un confronto TRAIN-only a gamma e ripetizioni uguali, variando il layout, ma prevede un solo fit per condizione e i relativi risultati non fanno parte del bundle aggregato pubblicato: è uno screening, non una conferma replicata. Nessuno di questi risultati costituisce un controllo positivo del QIM v1 originale.

### 11.6.3 Training clean vs noise-aware sul QIM shared-layout

Un ulteriore run, identificato come `e4_sharedkey_qim_bc_noiseaware_trainonly_v2`, ha confrontato B (supporto QIM clean) e C (supporto noise-aware, con eta=0, 0,01 e 0,02 assegnati ai tre supporti) su cinque fit appaiati. La calibrazione è effettuata a eta=0; le stesse soglie sono riutilizzate a eta=0,005, 0,01 e 0,02.

| Eta | B centroid AUROC | C centroid AUROC | Δ C−B centroid (IC bootstrap 95%) |
|---:|---:|---:|---:|
| 0 | 0,6776 | 0,5777 | −0,0996 [−0,1662; −0,0438] |
| 0,005 | 0,5496 | 0,5356 | −0,0138 [−0,0401; +0,0143] |
| 0,01 | 0,5340 | 0,5268 | −0,0070 [−0,0312; +0,0188] |
| 0,02 | 0,5254 | 0,5194 | −0,0061 [−0,0307; +0,0193] |

Per 1-NN le differenze C−B sono −0,0360 [−0,0732; −0,0017] a eta=0, −0,0131 [−0,0419; +0,0140] a eta=0,005, −0,0057 [−0,0304; +0,0174] a eta=0,01 e +0,0043 [−0,0164; +0,0264] a eta=0,02. A rumore nullo C è inferiore a B; ai livelli di rumore successivi gli intervalli includono zero e non emerge un beneficio noise-aware. Entrambi i detector degradano rapidamente verso il caso all'aumentare del rumore.

### 11.6.4 Sintesi e limiti del follow-up

Queste analisi mostrano che la configurazione QIM shared-layout ad alta ridondanza è moderatamente rilevabile e che l'augmentation noise-aware non migliora il detector nello stesso schema. Non consentono però di attribuire la differenza osservata al solo layout. Lo screening checkpoint-specific pubblicato usa gamma=5, 8 ripetizioni e un fit; la replica shared-layout usa gamma=0,52, 179 ripetizioni e cinque fit: layout, intensità, ridondanza e numero di fit cambiano insieme. Il runner `run_e4_qim_shared_key_ablation.py` contiene un confronto più controllato, con gamma=0,52 e 179 ripetizioni in entrambe le condizioni e un fit per condizione; è un'analisi diagnostica TRAIN-only, non una replica statistica, e non sono pubblicati aggregati che consentano di usarla come evidenza confermativa. Il run B/C registra `project_worktree_dirty=true`; i controlli locali sugli hash di `qim_embedding.py` e dei runner shared-key non eliminano la cautela sulle altre dipendenze non incluse negli hash. Non si rivendica una riproduzione completamente hermetica di questi follow-up.

# 12. Estensione E5 — rilevabilità QIM su CIFAR-10

## 12.1 Domanda sperimentale e perimetro

E5 studia se le perturbazioni scalar-dithered QIM inserite nei pesi di reti
CNN-small addestrate su CIFAR-10 siano distinguibili dai pesi benigni mediante
detector few-shot basati su Model X-Ray. L'esperimento valuta separatamente
la rilevabilità del watermark, il recupero del payload dopo AWGN e la
distorsione relativa dei pesi.

QIM è una tecnica nota e già applicata al watermarking statico dei pesi DNN [7, 8]: E5 non rivendica un nuovo algoritmo di embedding né la prima applicazione di QIM ai pesi di reti neurali. Il contributo sperimentale è la caratterizzazione della detectability e della robustezza del payload di questa specifica variante scalar-dithered sotto AWGN, con detector few-shot Model X-Ray e controlli appaiati, su una collezione CIFAR-10 distinta da quella GHRP/STL10 usata in E4. E5 non costituisce, da solo, un confronto
controllato di trasferimento del detector da STL10 a CIFAR-10, perché
addestramento, support set e valutazione dei detector E5 seguono il
protocollo separato definito per questa collezione.

## 12.2 Dataset, split e protocollo congelato

La sorgente è la collezione CIFAR-10 CNN-small pubblicata su Zenodo, record
6620869 (DOI 10.5281/zenodo.6620869, licenza CC BY 4.0). Sono stati usati
1.000 checkpoint finali, rappresentati da vettori di 2.864 pesi ciascuno,
in formato float32. La matrice dei pesi ha SHA-256
`26f3646b59f85e798884e120c97bfed95dba195278598fdeb210f960221f2a6f`.

Lo split source-disjoint è stato congelato prima del training: 700 modelli
TRAIN, 150 VALIDATION e 150 TEST. L'unità di split è il checkpoint
identificato dal relativo SHA-256; il seed dello split è 20261204.
Il manifest `splits.csv` ha SHA-256
`1db645fe5aa16462e689f1dcbf4b32d7a30ab13063a19daacf90cf8e3d4fff09`.

Il protocollo detector congelato ha SHA-256
`c711429eb5cdf7690927c30d12b302a037c71d7077cd3a1921c96f166fabbee7`;
il manifest delle selezioni di supporto ha SHA-256
`8f6fa43d5bd676f8c0355f8009ed206a6cea1a57935e04b52b8c84a008cda277`.
Sono stati addestrati tre detector, ciascuno con dieci fit:

- **A — controllo positivo X-LSB:** detector configurato con il controllo X-LSB X=23.
- **B — QIM clean-support:** supporto QIM senza augmentation noise-aware.
- **C — QIM noise-aware-support:** supporto noise-aware secondo il protocollo E5 congelato.

Ogni fit usa sei esempi di supporto. Per B e C il gamma di training QIM è 0,10. La valutazione QIM considera gamma pari a 0,025, 0,05, 0,10 e 0,20 e livelli AWGN eta pari a 0, 0,005, 0,01 e 0,02. Il rumore è applicato dopo l'embedding. Il payload contiene 16 bit.

Sono inclusi due controlli: X-LSB X=23 come controllo positivo e perturbazioni random appaiate per distorsione L2. Gli score sono valutati con centroid e nearest-neighbour; le soglie sono calibrate sulla VALIDATION ai target FPR 0,01 e 0,05 e riutilizzate sul TEST senza ricalibrazione.

Il test held-out comprende 150 identità sorgente e tutti i 30 fit (10 per detector). Il marcatore registrato conferma l'apertura del TEST una sola volta, il 5 dicembre 2026 alle 18:10:41, con soglie riutilizzate senza modifica.

## 12.3 Rilevabilità QIM: validation e TEST

La tabella riporta la media descrittiva delle AUROC per detector e metodo sulle 16 combinazioni gamma-AWGN. Ogni condizione è stata valutata con dieci fit. Le medie sono calcolate sulle medie per-condizione pubblicate: non sono AUROC ottenute aggregando tutti gli score individuali.

| Detector | Validation centroid | Validation nearest-neighbour | TEST centroid | TEST nearest-neighbour |
|---|---:|---:|---:|---:|
| A | 0,5017 | 0,5009 | 0,5006 | 0,5003 |
| B | 0,5007 | 0,5004 | 0,5008 | 0,4977 |
| C | 0,5013 | 0,4966 | 0,5026 | 0,4997 |

I valori TEST sono tutti prossimi a 0,50, cioè al livello del caso. Non emerge una relazione sistematica tra gamma o intensità AWGN e capacità di ranking del detector. In particolare, C non mostra un vantaggio misurabile rispetto a B nella configurazione valutata.

## 12.4 Controlli: X-LSB e perturbazione random L2-matched

| Detector | X-LSB centroid | X-LSB nearest-neighbour | Random centroid | Random nearest-neighbour |
|---|---:|---:|---:|---:|
| A | 0,7935 | 0,6863 | 0,4988 | 0,4978 |
| B | 0,4993 | 0,4770 | 0,5029 | 0,5026 |
| C | 0,5335 | 0,5025 | 0,5047 | 0,5017 |

Il controllo X-LSB è riconosciuto soprattutto dal detector A. B e C non mostrano una risposta discriminativa convincente a questo controllo. Le perturbazioni random L2-matched restano invece prossime al caso per tutti i detector. Il controllo positivo supporta quindi la sensibilità di A alla condizione X-LSB adottata, ma non dimostra una sensibilità generale di tutti i detector né la capacità di rilevare configurazioni QIM più intense. Il controllo random permette un confronto tra struttura QIM e perturbazione non strutturata a norma appaiata soltanto nel range di distorsione effettivamente testato; non dimostra che la magnitudine sia l'unico determinante della rilevabilità, né che tutte le perturbazioni con la stessa norma siano equivalenti.

## 12.5 Recupero del payload e distorsione

La tabella riporta, per ciascuna combinazione, la percentuale di modelli con recupero esatto e il BER medio. Ogni condizione comprende 150 modelli TEST.

| Gamma | Eta=0 | Eta=0,005 | Eta=0,01 | Eta=0,02 | L2 relativo clean |
|---:|---:|---:|---:|---:|---:|
| 0,025 | 100% (BER 0) | 53,3% (0,0362) | 0% (0,4421) | 0% (0,5033) | 0,001528 |
| 0,05 | 100% (BER 0) | 100% (0) | 54,0% (0,0387) | 0% (0,4537) | 0,003049 |
| 0,10 | 100% (BER 0) | 100% (0) | 100% (0) | 53,3% (0,0362) | 0,006128 |
| 0,20 | 100% (BER 0) | 100% (0) | 100% (0) | 100% (0) | 0,012257 |

Il recupero esatto migliora all'aumentare di gamma: a gamma=0,20 il payload è recuperato esattamente in tutti i 150 modelli anche a eta=0,02. Questo incremento di robustezza comporta una distorsione crescente dei pesi, misurata dalla norma L2 relativa: da 0,001528 a gamma=0,025 a 0,012257 a gamma=0,20.

Questi risultati descrivono un trade-off tra robustezza del payload e distorsione. Non implicano che la funzionalità della CNN sia preservata: E5 non ha eseguito un audit di accuracy o di prestazione del modello host. La misura L2 non può essere usata come sostituto di una tale verifica.

## 12.6 Interpretazione, riproducibilità e limiti

E5 porta a quattro conclusioni circoscritte:

1. **Rilevabilità:** i detector A, B e C non distinguono in modo utile il QIM dalle condizioni benigne nel TEST CIFAR-10 considerato; le AUROC sono prossime a 0,50.
2. **Controlli:** il controllo X-LSB X=23 è riconosciuto soprattutto da A, mentre B e C restano vicini al caso. Il controllo random L2-matched resta anch'esso al livello del caso.
3. **Payload:** l'affidabilità del decoder cresce con gamma e diminuisce con AWGN; gamma più elevato consente recuperi più robusti, ma aumenta la distorsione L2.
4. **Funzionalità host:** non è stata misurata in E5 e non si traggono conclusioni sull'accuracy o sull'utilità delle CNN.

Il TEST è separato per identità da TRAIN e VALIDATION, ma appartiene alla stessa collezione CIFAR-10 CNN-small: non è una validazione esterna su nuove architetture o dataset. Le dieci ripetizioni riutilizzano le stesse 150 identità TEST e non vanno conteggiate come identità indipendenti. Il controllo positivo X-LSB non dimostra sensibilità di B e C a ogni forma di embedding.

Sono pubblicati in `results/e5/` i riepiloghi aggregati di validation e TEST, `run_config.json` e `TEST_UNBLINDED_MARKER.json`. I risultati per-fit, le predizioni per checkpoint, i risultati payload per modello, le cache e i checkpoint sorgente restano locali in `$HOME/mlsec-local/runs/e5/cifar10_detectors_v1/` e `$HOME/mlsec-local/datasets/e5_cifar10_small_seed/`.

Per trasparenza, `run_config.json` registra `project_commit` pari a
`88061c7b2489c56987d9ebf62b02a62ff97dd918`. Gli script e i manifest E5 sono
stati aggiunti successivamente al repository con il commit `c23337c`.
La tracciabilità a livello di file è però preservata: il protocollo detector
congelato registra SHA-256 autonomi del runner E5 e dei moduli helper
(QIM, AWGN, X-LSB e export few-shot); `load_inputs()` verifica questi hash
prima del training e della valutazione. `run_config.json` non duplica
l'hash del runner, e `project_commit` non è uno snapshot Git contenente
quei file, ma il controllo SHA-256 del protocollo collega l'esecuzione ai
file archiviati successivamente nel repository.

E5 è completo come esecuzione del protocollo congelato. Le conclusioni
restano limitate ai detector, alla collezione CIFAR-10, agli embedding e
ai livelli di rumore studiati; non dimostrano che QIM sia universalmente
invisibile né che l'utilità dei modelli host sia preservata. La successiva
analisi ad alto gamma su VALIDATION è esplorativa e va interpretata
separatamente dal TEST ufficiale (sezione 12.7).

## 12.7 Sweep esplorativo ad alto gamma su VALIDATION

Dopo il completamento del TEST ufficiale è stato eseguito uno sweep
aggiuntivo con gamma pari a 1, 2 e 5 e AWGN eta=0. Lo scopo era verificare,
in modo esplorativo, se una perturbazione QIM molto più intensa diventasse
più facilmente riconoscibile. L'analisi riutilizza i 30 fit A/B/C già
addestrati e le 150 identità VALIDATION; non esegue nuovo training, non
modifica le soglie congelate e non accede alle righe o alla cache TEST.
Il file completo dei pesi è stato letto soltanto per il controllo SHA-256
di integrità. Le dieci ripetizioni riutilizzano le stesse identità e non
rappresentano dieci campioni indipendenti.

La tabella riporta AUROC centroid e nearest-neighbour come media ± SD
sulle dieci fit per ciascun detector e gamma.

| Detector | Gamma 1 centroid | Gamma 1 NN | Gamma 2 centroid | Gamma 2 NN | Gamma 5 centroid | Gamma 5 NN |
|---|---:|---:|---:|---:|---:|---:|
| A | 0,5042 ± 0,0062 | 0,5018 ± 0,0087 | 0,5005 ± 0,0104 | 0,5007 ± 0,0097 | 0,5073 ± 0,0131 | 0,5073 ± 0,0128 |
| B | 0,5009 ± 0,0109 | 0,5031 ± 0,0151 | 0,5016 ± 0,0093 | 0,5036 ± 0,0147 | 0,5056 ± 0,0162 | 0,5010 ± 0,0158 |
| C | 0,5044 ± 0,0117 | 0,5028 ± 0,0127 | 0,5001 ± 0,0111 | 0,5016 ± 0,0163 | 0,4998 ± 0,0106 | 0,5096 ± 0,0150 |

Nessuna delle condizioni QIM mostra una separazione utile dal caso:
tutti i valori medi restano vicini a 0,50. I controlli random con norma
L2 appaiata restano anch'essi nell'intorno del caso; questo confronto
descrive soltanto le perturbazioni e le distorsioni effettivamente
testate, non dimostra che la magnitudine sia l'unico determinante della
rilevabilità.

| Gamma QIM | L2 relativo clean (media ± SD) | BER medio | Recupero payload esatto |
|---:|---:|---:|---:|
| 1 | 0,060913 ± 0,002827 | 0 | 100% |
| 2 | 0,122903 ± 0,005532 | 0 | 100% |
| 5 | 0,307399 ± 0,013307 | 0 | 100% |

Il payload da 16 bit viene quindi recuperato esattamente su tutte le 150
identità VALIDATION nelle tre condizioni senza rumore, mentre la
distorsione cresce fino a circa 30,7% a gamma=5.

Il confronto più informativo riguarda X-LSB X=23. Sulle stesse 150
identità VALIDATION, il suo L2 relativo medio è 0,311725 ± 0,009406,
molto vicino al valore QIM a gamma=5 (0,307399 ± 0,013307). Il detector
A ottiene per X-LSB un'AUROC centroid di 0,7904 ± 0,0504, contro
0,5073 ± 0,0131 per QIM gamma=5. B e C non mostrano invece una risposta
discriminativa convincente al controllo X-LSB. Il confronto indica che,
per il detector A addestrato sul controllo X-LSB, una distorsione L2 di
entità simile non è sufficiente a spiegare la rilevabilità: conta anche
la struttura della perturbazione e la specificità del detector. Non
dimostra che ogni possibile perturbazione QIM sia invisibile, né che
ogni perturbazione della stessa norma sia equivalente.

Questa analisi non costituisce un nuovo TEST held-out, non individua una
soglia universale di rilevabilità e non misura la funzionalità delle CNN
host. I risultati restano limitati alle tre intensità, a eta=0, ai 150
modelli VALIDATION e ai detector già addestrati. Gli output completi dello
sweep sono generati localmente nella directory
`$HOME/mlsec-local/runs/e5/cifar10_detectors_v1/validation_exploratory_gamma_1_2_5_v1/`;
i riepiloghi per-fit, i riepiloghi aggregati, le condizioni di distorsione
e il run metadata sono artefatti separati dai risultati ufficiali E5.

 
## 12.8 Secondo cohort CIFAR-10: E5 v2 (dicembre 2026)

E5 v2 aggiunge un secondo cohort di checkpoint CNN-small CIFAR-10, selezionato dalla raccolta hyperparameter-random dello stesso record Zenodo 6620869. Il cohort è distinto per identità e hash dal precedente E5, E1 ed E4, ma **non costituisce una replica esterna indipendente**: la fonte pubblica e la famiglia generale di modelli restano le stesse. L'archivio acquisito ha SHA-256 `e2c1d62b11d733d81346db62486024b6a500042af2716a687f390c8ee8126914`. Dei 1.280 checkpoint richiesti, 1.279 sono stati accettati e uno è stato escluso perché il vettore dei 2.864 pesi float32 conteneva esclusivamente valori non finiti (NaN). L'hash SHA-256 della matrice dei pesi accettati è `4a74da87bdc61630b7febfe0b37ca8b56acee6eed6a36186d395abd099bb906b`.

Lo split congelato contiene 895 identità TRAIN, 191 VALIDATION e 193 TEST; il relativo hash è `6e4ecdd5b574746a302035a8b78ab5a7ec4c1561e539a5c19971b9475cc30792`. Il protocollo detector, congelato prima del training, ha SHA-256 `a45dea8c6a8d4f0ca201c3122622fe8b811002518aa7de61d13a1c8b4ff2c7ec`; il manifest dei supporti ha SHA-256 `d2d7eed5297e0fb9437627140f7e492c735a98e5af2d65d2e74068b53f20aff5`. Sono stati eseguiti dieci fit per ciascuno dei tre detector A, B e C, con supporti selezionati soltanto da TRAIN e soglie calibrate su VALIDATION. Il file `source_run_config.json` registra `reference_rms_train_only=19,2084`; il metadata del run E5 v1 registra `0,1107`, circa 173,5 volte meno. Poiché il runner imposta `delta = gamma × reference_rms_train_only`, la stessa gamma non corrisponde alla stessa scala di embedding nei due cohort. La causa della differenza non è identificabile dai riepiloghi aggregati: per capire se dipenda da pochi checkpoint estremi o da una distribuzione generalmente diversa servono le norme RMS per checkpoint e i pesi sorgente. La griglia TEST comprende 33 condizioni: controllo X-LSB X=23, quattro valori QIM (`gamma=0,025; 0,05; 0,10; 0,20`) e i corrispondenti controlli random L2-matched, ciascuno per quattro livelli AWGN (`eta=0; 0,005; 0,01; 0,02`). Ogni condizione contiene 193 identità sorgente, ciascuna rappresentata da una coppia benign/stego.

### 12.8.1 Apertura del TEST e recupero tracciabile

Il runner originale ha creato `TEST_UNBLINDING_STARTED.json` e ha materializzato le cache TEST e le metriche di recupero del payload, ma non ha lasciato i CSV finali delle metriche detector né il marker finale `TEST_UNBLINDED_MARKER.json`. La valutazione dei detector è stata quindi ricostruita successivamente con `scripts/e5/recover_e5_hyprand_v2_test.py`, usando esclusivamente le 33 cache TEST già materializzate, i 30 fit esportati e le soglie già salvate in VALIDATION. Il recupero non ha caricato la matrice sorgente dei pesi, rigenerato le cache, riaddestrato i detector, modificato le soglie o alterato i marker originali. Non si tratta di una seconda apertura indipendente del TEST: è il completamento post-interruzione dello scoring sul TEST che era già stato aperto.

Il recupero è terminato con 30/30 fit, 3.960 righe per-fit di metriche e 764.280 predizioni. Il riepilogo aggregato contiene 396 righe. `RECOVERY_COMPLETE.json` registra gli hash del protocollo, delle cache e degli output. Nella repository sono pubblicati i riepiloghi e le metriche per-fit; le predizioni complete (circa 68 MB), le cache, i checkpoint e gli artefatti dei modelli restano locali. Il file `source_run_config.json` è conservato come fotografia della configurazione iniziale: i campi `test_rows_loaded` e `test_vectors_accessed` descrivono lo stato registrato all'avvio e **non** attestano che il TEST sia rimasto sigillato. Per la cronologia dell'apertura e del recupero fanno fede `TEST_UNBLINDING_STARTED.json` e `RECOVERY_COMPLETE.json`.

### 12.8.2 Rilevabilità dei detector

La tabella riporta AUROC media ± deviazione standard sui dieci fit, con `eta=0` e `gamma=0,10` per QIM. La soglia a FPR nominale 5% è quella congelata su VALIDATION; centroid e 1-NN sono i due metodi di scoring.

| Detector | Condizione | AUROC centroid | AUROC 1-NN |
|---|---|---:|---:|
| A | QIM, gamma=0,10 | 0,4868 ± 0,0159 | 0,4904 ± 0,0138 |
| B | QIM, gamma=0,10 | 0,5086 ± 0,0113 | 0,5177 ± 0,0228 |
| C | QIM, gamma=0,10 | 0,5068 ± 0,0141 | 0,5195 ± 0,0297 |
| A | X-LSB, X=23 | 0,6632 ± 0,1280 | 0,6865 ± 0,0862 |
| B | X-LSB, X=23 | 0,4981 ± 0,1024 | 0,5376 ± 0,0799 |
| C | X-LSB, X=23 | 0,4488 ± 0,0674 | 0,4642 ± 0,0918 |

Il controllo X-LSB fornisce quindi una risposta positiva moderata soltanto per A; non è un controllo positivo efficace per B e C. Sul QIM pulito, le AUROC dei tre detector restano fra 0,4868 e 0,5195. A FPR nominale 5%, la TPR QIM è 5,08%/4,97% per A (centroid/1-NN), 5,28%/5,08% per B e 5,80%/5,70% per C; la FNR corrispondente resta circa 94–95%. Nel sweep a eta=0, le AUROC QIM sui quattro gamma variano fra 0,4868 e 0,5216; per gamma=0,10, sull'intera griglia AWGN, variano fra 0,4802 e 0,5195. Non emerge una configurazione con separazione stabile e utile.

### 12.8.3 Confronti appaiati con X-LSB e random

Le differenze seguenti sono calcolate, per ciascun detector e metodo, appaiando i dieci fit: `AUROC(QIM gamma=0,10, eta=0) − AUROC(controllo)`. Gli intervalli sono IC t bilaterali nominali al 95% sulle dieci differenze tra fit (9 gradi di libertà). Non sono intervalli bootstrap sulle identità TEST e non è stata applicata una correzione per confronti multipli.

| Detector | Metodo | QIM − X-LSB (IC 95%) | QIM − random L2-matched (IC 95%) |
|---|---|---:|---:|
| A | centroid | −0,1763 [−0,2771; −0,0756] | +0,0306 [−0,0270; +0,0883] |
| A | 1-NN | −0,1962 [−0,2630; −0,1293] | +0,0390 [+0,0005; +0,0775] |
| B | centroid | +0,0106 [−0,0679; +0,0890] | −0,0903 [−0,1282; −0,0523] |
| B | 1-NN | −0,0199 [−0,0864; +0,0466] | +0,0013 [−0,0435; +0,0461] |
| C | centroid | +0,0580 [+0,0100; +0,1061] | −0,0677 [−0,0997; −0,0356] |
| C | 1-NN | +0,0553 [−0,0086; +0,1193] | −0,0230 [−0,0674; +0,0213] |

Le differenze nominalmente positive non implicano un detector utile quando l'AUROC assoluta resta prossima a 0,50: ad esempio, il vantaggio QIM-random di A 1-NN (+0,0390) si osserva con AUROC QIM pari a 0,4904. Analogamente, il confronto C centroid con X-LSB è influenzato dal fatto che C non riconosce il controllo X-LSB (AUROC 0,4488). Per B e C, il confronto centroid QIM-random favorisce invece il controllo random; per i metodi 1-NN gli intervalli includono zero. Questi confronti sono diagnostici e non dimostrano una proprietà universale di QIM o dei controlli random.

### 12.8.4 Recupero del payload e interpretazione

Sul TEST v2, per `gamma=0,10` il recupero del payload è esatto nel 100% delle 193 identità a `eta=0`, `0,005` e `0,01`; scende al 49,74% a `eta=0,02` (BER medio 0,0444). Con `gamma=0,20` il recupero esatto è del 100% su tutti i livelli di rumore testati, fino a `eta=0,02`. Il BER blind sui modelli benigni resta vicino a 0,5, coerente con assenza di informazione utile. La funzione `relative_l2()` definisce `mean_relative_l2_clean` come il rapporto `||stego−clean||₂/||clean||₂`, non come una percentuale: il valore 8,2888 a gamma 0,10 equivale a circa 828,9%; il valore 16,5804 a gamma 0,20 equivale a circa 1.658,0%. Sono perturbazioni molto grandi. La maggiore robustezza di decodifica è quindi accompagnata da una distorsione dei pesi elevata. E5 v2 non misura l'accuracy né la funzionalità dei modelli host; non si può dedurre da questi numeri che l'utilità delle CNN sia preservata.

**Conclusione E5 v2.** Nel secondo cohort hash-disgiunto della stessa raccolta CIFAR-10, i detector few-shot considerati non mostrano capacità discriminativa utile sul QIM alle intensità e ai livelli AWGN congelati. Tuttavia, `source_run_config.json` registra `reference_rms_train_only=19,2084`, contro `0,1107` nel metadata del run E5 v1: il valore v2 è circa 173,5 volte più alto. Poiché il runner calcola `delta` in funzione del reference RMS, il risultato near-chance è ottenuto in una configurazione a scala molto diversa, con distorsioni L2 relative medie pari a 8,2888 (gamma=0,10) e 16,5804 (gamma=0,20). E5 v2 va interpretato come stress test ad alta distorsione e non come replica a bassa distorsione o conferma di E5 v1. I soli aggregati non permettono di stabilire se il salto di scala dipenda da pochi checkpoint estremi o da una differenza più generale nella distribuzione dei pesi; servirebbe analizzare la distribuzione RMS per checkpoint e i pesi sorgente. Il risultato non dimostra l'invisibilità di QIM a scala contenuta, non costituisce una conferma esterna indipendente e non risolve il limite di generalizzazione a fonti o famiglie architetturali indipendenti.


# Riferimenti

1. D. Gilkarov e R. Dubin, *Model X-Ray: Detection of Hidden Malware in AI Model Weights Using Few Shot Learning*, arXiv:2409.19310 (2024); versione journal in *Journal of Information Security and Applications*, vol. 101, settembre 2026, art. 104517, DOI: `10.1016/j.jisa.2026.104517`. Codice: <https://github.com/danigil/ModelXRay>.
2. D. Hitaj et al., *MaleficNet: Hiding Malware into Deep Neural Networks Using Spread-Spectrum Channel Coding*, ESORICS 2022, DOI: `10.1007/978-3-031-17143-7_21`.
3. D. Hitaj et al., *Do You Trust Your Model? Emerging Malware Threats in the Deep Learning Ecosystem*, IEEE Transactions on Dependable and Secure Computing, 22(6), 6504-6521 (2025), DOI: `10.1109/TDSC.2025.3586703`; preprint arXiv:2403.03593 (2024).
4. GHRP/STL10 checkpoint collection, Zenodo record 6631784, licenza CC BY 4.0: <https://zenodo.org/records/6631784>.
5. CIFAR-10 CNN-small checkpoint collection, Zenodo record 6620869, DOI: `10.5281/zenodo.6620869`, licenza CC BY 4.0: <https://zenodo.org/records/6620869>.
6. Model X-Ray upstream repository, licenza CC BY-NC-ND 4.0: <https://github.com/danigil/ModelXRay>.
7. B. Chen e G. W. Wornell, *Quantization Index Modulation: A Class of Provably Good Methods for Digital Watermarking and Information Embedding*, IEEE Transactions on Information Theory, 47(4), 1423–1443 (2001), DOI: `10.1109/18.923725`.
8. J. Qin, S. Lyu, F. Yang, J. Deng, Z. Xia e X. Cao, *Reversible Quantization Index Modulation for Static Deep Neural Network Watermarking*, arXiv:2305.17879 (2023): <https://arxiv.org/abs/2305.17879>.
9. Y. Yin, W. Zhang, N. Yu e K. Chen, *Steganalysis of neural networks based on parameter statistical bias*, JUSTC, 52(1) (2022), DOI: `10.52396/JUSTC-2021-0197`.
10. J. Cao, Z. Wang, Y. Hao et al., *Steganalysis of neural networks using implicit features*, Cybersecurity, 9(1), 83 (2026), DOI: `10.1186/s42400-025-00519-6`.
11. Y. Uchida, Y. Nagai, S. Sakazawa e S. Satoh, *Embedding Watermarks into Deep Neural Networks*, Proceedings of ACM ICMR 2017, pp. 269-277, DOI: `10.1145/3078971.3078974`.
12. T. Liu, Z. Liu, Q. Liu, W. Wen, W. Xu e M. Li, *StegoNet: Turn Deep Neural Network into a Stegomalware*, Proceedings of ACSAC 2020, pp. 928-938, DOI: `10.1145/3427228.3427268`.
13. Z. Wang, C. Liu e X. Cui, *EvilModel: Hiding Malware Inside of Neural Network Models*, Proceedings of IEEE ISCC 2021, pp. 1-7, DOI: `10.1109/ISCC53001.2021.9631425`.
14. Z. Wang et al., *EvilModel 2.0: Bringing Neural Network Models into Malware Attacks*, Computers & Security, 120, 102807 (2022), DOI: `10.1016/j.cose.2022.102807`.
15. Z. Yang, Z. Wang e X. Zhang, *A General Steganographic Framework for Neural Network Models*, Information Sciences, 643, 119250 (2023), DOI: `10.1016/j.ins.2023.119250`.
16. N. Zhao, K. Chen, C. Qin, Y. Yin, W. Zhang e N. Yu, *Calibration-based Steganalysis for Neural Network Steganography*, Proceedings of the ACM Workshop on Information Hiding and Multimedia Security (IH&MMSec 2023), pp. 91-96, DOI: `10.1145/3577163.3595100`.
17. X. Tang, Z. Wang e X. Zhang, *Steganalysis of Neural Networks Based on Symmetric Histogram Distribution*, Symmetry, 15(5), 1079 (2023), DOI: `10.3390/sym15051079`.
18. L. Long, Z. Wang e X. Zhang, *Overview of Neural Network Model Steganography*, Journal of Image and Graphics, 31(1), 45-61 (2026), DOI: `10.11834/jig.250267`.
19. Y. Xie e Z. Wang, *Low-Distortion Steganography in Neural Networks*, IEEE Transactions on Multimedia, 28, 2593-2607 (2026), DOI: `10.1109/TMM.2026.3651012`.
20. Y. Hao, Z. Wang, X. Zhang e X. Li, *Model Steganography During Model Compression*, IEEE Transactions on Dependable and Secure Computing, 23(2), 4301-4309 (2026), DOI: `10.1109/TDSC.2025.3645268`.

**Ambito del lavoro:** progetto universitario di ricerca. I risultati devono essere interpretati entro le condizioni sperimentali e i limiti esplicitati in questa relazione.

# Appendice A - Riproducibilità e istruzioni operative

## A.1 Che cosa è possibile verificare con la repository pubblica

La repo contiene il codice, il submodule fissato, lo split congelato, le configurazioni, le tabelle aggregate e diversi artefatti di audit. Per una verifica leggera del contenuto pubblicato, senza riaddestrare il detector, eseguire dalla radice della repo su `main`:

```bash
python3 scripts/verify_published_results.py
python3 -m pytest tests/ -q
```

Un controllo dei risultati pubblicati completato correttamente stampa:

`PUBLISHED E2/E3 SUMMARY QA OK`

Lo script `verify_published_results.py` controlla le tabelle aggregate E2/E3 e le relazioni tra i CSV pubblicati. Non ricostruisce le AUROC partendo da tutte le predizioni raw, non apre i checkpoint originali e non esegue training. La cartella `tests/` contiene 15 moduli: layout e link, verificatore dei risultati, gate E2, preparazione dati, embedding QIM/AWGN, host accuracy, runner detector E4, preflight held-out, metriche/bootstrap del test evaluator e verifica degli aggregati E5. Il controllo E5 verifica struttura, conteggi, hash del protocollo e marcatore di apertura, ma non ricostruisce le metriche da predizioni per checkpoint. La repository non ha una workflow GitHub Actions attiva: i controlli vengono eseguiti manualmente. La verifica degli aggregati, la suite automatica e la riesecuzione completa degli esperimenti sono tre livelli distinti.

## A.2 Clonare la repository correttamente

Per scaricare il progetto includendo anche il submodule Model X-Ray:

```bash
git clone --recurse-submodules \
  https://github.com/riccardodannibale/PROGETTO-MACHINE-LEARNING-SECURITY.git
cd PROGETTO-MACHINE-LEARNING-SECURITY
```

Se la repo è già stata clonata senza submodule:

```bash
git submodule update --init --recursive
```

Verificare lo stato Git:

```bash
git status
git log -1 --oneline
git submodule status
```

La consegna, la consultazione dei risultati e i controlli ordinari si eseguono da `main`. Due runner storici conservano controlli sul nome del branch; gli alias sotto sono esclusivamente locali e **non devono essere pubblicati**.

Per E1/E2, il controllo storico richiede `ricky` al commit congelato `3ef84f73d994fc447b12bb99f265c203548480e4`, già antenato di `main`:

```bash
git switch --create ricky 3ef84f73d994fc447b12bb99f265c203548480e4
# Eseguire soltanto la procedura E1/E2 documentata e autorizzata.
git switch main
git branch -D ricky
```

Per il preflight E4, `scripts/e4/preflight_detector_training.py` verifica il nome `phase2/riccardo-awgn-replication`. Poiché il codice e i manifest sono presenti su `main`, il controllo può essere soddisfatto con un alias temporaneo creato da `main`:

```bash
git switch --create phase2/riccardo-awgn-replication main
python scripts/e4/preflight_detector_training.py
git switch main
git branch -D phase2/riccardo-awgn-replication
```

Questo alias serve soltanto al controllo del nome del branch; non richiede una ref remota. Non rimuovere né modificare i gate di integrità E2/E4 o `docs/E2_PROTOCOL_FROZEN.md`.

## A.3 Ambiente di riferimento

L'ambiente registrato per gli esperimenti è Ubuntu 24.04 LTS, Python 3.11, Git e `uv`, con dipendenze fissate in `configs/modelxray-ubuntu24-py311.lock.txt`.

Gli script di setup sono:

```bash
./scripts/setup_linux.sh
./scripts/check_setup.sh
```

Il setup crea l'ambiente virtuale in `$HOME/mlsec-local/venvs/modelxray`. Prima di avviarlo, controllare che il percorso sia adatto alla propria macchina. `check_setup.sh` verifica l'importazione delle librerie e del submodule; può anche generare grafici upstream nella cartella del progetto esterno.

## A.4 Dataset e checkpoint necessari per rifare il training

Il clone Git da solo non basta per ripetere gli esperimenti completi. Servono gli archivi originali dei modelli, i checkpoint e la matrice estratta `weights.npy`. I dati non sono inclusi nella repo per dimensioni e termini di distribuzione.

Gli script predisposti sono:

```bash
export MODELXRAY_GHRP_DIR="$HOME/mlsec-local/datasets/ghrp_zoos"
bash scripts/download_d1_stl10.sh --all
INPUT_ROOT="$(find "$MODELXRAY_GHRP_DIR" \
  -type d -name tune_zoo_stl_small_uniform -print -quit)"
test -n "$INPUT_ROOT"
python3 scripts/extract_d1_real_weights.py \
  --input-root "$INPUT_ROOT" \
  --output-dir "$MODELXRAY_GHRP_DIR/d1_uniform_real" \
  --expected-models 1000
sha256sum "$MODELXRAY_GHRP_DIR/d1_uniform_real/weights.npy"
```

Il download predefinito salva i dati fuori dalla repo in `$HOME/mlsec-local/datasets/ghrp_zoos` (modificabile tramite `MODELXRAY_GHRP_DIR`). Lo script di estrazione richiede la directory `tune_zoo_stl_small_uniform/` che contiene le cartelle `NN_tune_trainable_*` e produce `weights.npy`, `checkpoint_manifest.csv` e `extraction_summary.json`. Il file `weights.npy` deve avere shape `(1000, 2864)`, dtype `float32` e SHA-256 `5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`.

**Non avviare una nuova campagna E1/E2 soltanto per controllare il repository.** Il training richiede i dati originali, l'ambiente compatibile e il rispetto dei protocolli congelati. I runner E2 includono inoltre blocchi di integrità e una distinta autorizzazione al test. Non modificare il protocollo congelato, non sovrascrivere output completati e non usare i risultati OOD per scegliere nuovi parametri.

## A.5 Comandi di riesecuzione e gate

Per il preflight E4 è inoltre necessario rispettare il controllo del nome del branch storico descritto in A.2. Eseguire il preflight solo dopo aver predisposto dataset, manifest, ambiente e submodule; non usare un'esecuzione parziale come sostituto del controllo ufficiale 11/11. L'accesso al TEST deve restare bloccato fino al completamento di tutti i fit e al congelamento di artefatti, soglie e manifest.

Dopo aver predisposto ambiente e `weights.npy`, la matrice di validation E1 può essere avviata con:

```bash
export MODELXRAY_PYTHON="$HOME/mlsec-local/venvs/modelxray/bin/python"
export MODELXRAY_GHRP_DIR="$HOME/mlsec-local/datasets/ghrp_zoos"
export E1_V2_OUT_DIR="$HOME/mlsec-local/runs/e1_v2_validation"
bash scripts/e1/run_e1_v2_matrix.sh
```

Il wrapper E1 test usa percorsi locali predefiniti per validation/test; richiede branch `ricky`, working tree pulito, preflight valido e conferma esplicita. Non eseguire `--run` come semplice smoke test. Per E2 la sequenza è più restrittiva: runner sul branch `ricky`, dieci fit di validation, audit G6, file locale di autorizzazione G7 e soltanto dopo test ID/OOD. L'ordine è implementato nei wrapper `e2_g6_run_validation.sh`, `e2_g6_audit_validation_v2.py`, `e2_g7_prepare_test_release.py`, `e2_g7_run_test.sh` ed `e2_g7_audit_test.py`. Non aggirare i blocchi e non riutilizzare output ufficiali.

## A.6 Entry point degli esperimenti

Gli script sono raggruppati per esperimento nelle sottocartelle E1/E3/E4/E5. Alcuni entry point storici E1/E2 restano direttamente in `scripts/`: il protocollo E2 e i relativi audit verificano percorsi e hash originali di questi file. Non spostarli né rinominarli senza versionare un nuovo protocollo e ripetere gli audit autorizzati.

| Esperimento | Script principale | Scopo |
|---|---|---|
| Preparazione dati | `scripts/download_d1_stl10.sh`, `scripts/extract_d1_real_weights.py` | Acquisire ed estrarre i checkpoint condivisi da E1/E2. |
| E1 split | `scripts/e1/make_e1_frozen_splits.py` | Preparare split source-disjoint prima del freeze. |
| E1 runner congelato | `scripts/run_e1_final_v2.py` | Runner X-LSB mantenuto nella posizione storica perché il suo hash è verificato dai gate E2. |
| E1 matrice | `scripts/e1/run_e1_v2_matrix.sh` | Eseguire le configurazioni di validation. |
| E1 test | `scripts/e1/run_e1_v2_test_matrix.sh` | Preflight e runner del test E1; non rilanciare il test già aperto. |
| E1 figure | `scripts/e1/plot_e1_comparison.py` | Rigenerare le figure dai riepiloghi pubblicati. |
| E2 | `scripts/run_e2_paired_v0.py`, `scripts/e2_synthetic_spread.py` | Runner e embedding spread-spectrum didattico, mantenuti nei percorsi congelati. |
| E2 audit | `scripts/e2_intensity_train_audit.py`, `scripts/e2_g3_cnn_forward_train.py`, `scripts/e2_g3_train_utility.py`, `scripts/e2_g6_audit_validation_v2.py`, `scripts/e2_g7_audit_test.py` | Pilot, controlli, audit e autorizzazione del protocollo E2; i gate dipendono dai percorsi storici. |
| E2 wrapper | `scripts/e2_g6_run_validation.sh`, `scripts/e2_g7_prepare_test_release.py`, `scripts/e2_g7_run_test.sh`, `scripts/e2_g7_compare_platforms.py` | Orchestrazione dei gate E2; non aggirare i controlli di integrità. |
| E3 | `scripts/e3/e3_matched_controls.py` | Calcolare i controlli appaiati post-hoc. |
| E3 confronto | `scripts/e3/e3_compare_controls.py` | Confrontare i controlli tra piattaforme. |
| E4 dataset | `scripts/e4/prepare_e4_dataset.py` | Preparare il pool E4 e lo split source-disjoint. |
| E4 QIM/AWGN pilot | `scripts/e4/run_qim_pilot.py`, `scripts/e4/run_qim_awgn_pilot.py` | Misurare embedding, recupero payload e risposta al rumore. |
| E4 host accuracy | `scripts/e4/eval_qim_awgn_host_accuracy.py` | Misurare la funzione del modello host sotto embedding e AWGN. |
| E4 detector training | `scripts/e4/run_detector_a_xlsb.py`, `scripts/e4/run_detectors_bc_qim.py` | Addestrare i detector A/B/C secondo il protocollo congelato. |
| E4 preflight | `scripts/e4/preflight_detector_training.py`, `scripts/e4/preflight_e4_test_evaluation.py` | Verificare ambiente, hash, selezioni, artefatti e isolamento del test set. |
| E4 test evaluator | `scripts/e4/evaluate_e4_test.py` | Valutare A/B/C, decoder QIM e funzione host sul test held-out con soglie congelate. |
| E5 detector | `scripts/e5/run_e5_detector_experiment.py`, `scripts/e5/run_e5_hyprand_v2.py`, `scripts/e5/recover_e5_hyprand_v2_test.py` | Runner E5 v1 e protocollo E5 v2; il secondo runner addestra/calibra e il recovery scoring valuta le cache TEST già materializzate senza riaprire o rigenerare il test. |
| E5 sweep esplorativo | `scripts/e5/run_e5_qim_high_gamma_validation_exploratory.py` | Analisi opzionale gamma 1/2/5 solo su VALIDATION, senza retraining, ricalibrazione o accesso alle righe TEST. Non è parte del protocollo ufficiale E5. |
| Risultati | `scripts/verify_published_results.py` | Verificare le tabelle aggregate pubblicate. |

Lo sweep esplorativo ad alto gamma è separato dal protocollo E5 congelato. Riutilizza i 30 fit A/B/C già esportati, valuta QIM e controlli random L2-matched a `eta=0`, include il controllo X-LSB già presente nella cache VALIDATION e non seleziona nuove soglie. Per avviarlo:

~~~bash
ENV_PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
"$ENV_PY" scripts/e5/run_e5_qim_high_gamma_validation_exploratory.py --confirm-validation-only
~~~

Il programma seleziona esclusivamente le 150 righe VALIDATION, calcola l'RMS di riferimento sul solo TRAIN, non riaddestra i detector, non modifica soglie o cache ufficiali e non indicizza righe TEST. Il file completo dei pesi viene letto per il controllo SHA-256 di integrità, ma i vettori della partizione TEST non vengono indicizzati. Gli output sono locali in `$HOME/mlsec-local/runs/e5/cifar10_detectors_v1/validation_exploratory_gamma_1_2_5_v1/`. L'analisi è esplorativa, usa le stesse identità VALIDATION per tutti i fit e non costituisce una nuova valutazione held-out né una soglia universale di rilevabilità.

I runner usano alcuni percorsi predefiniti sotto `$HOME/mlsec-local`. La matrice E1 validation consente override tramite `MODELXRAY_PYTHON`, `MODELXRAY_GHRP_DIR` ed `E1_V2_OUT_DIR`; il wrapper E1 test mantiene invece i percorsi validation/test sotto `$HOME/mlsec-local/runs/`. I wrapper E2 G6/G7 hanno a loro volta percorsi locali predefiniti. Non sono stati modificati perché legati alla provenienza del protocollo; per una riesecuzione conforme bisogna predisporre tali percorsi o seguire il loro `--help`/preflight, senza alterare i controlli di integrità.

Le sigle G3/G4/G5/G6/G7 sono fasi interne di gate: rispettivamente pilot di utilità, congelamento del protocollo, runner/preflight, audit validation e rilascio/audit test. Non sono esperimenti distinti da E1/E2/E3.

## A.7 Nota sulla precisione CSV

Durante l'audit Mac M4 di E2 è emersa una discrepanza nella lettura di alcuni valori molto vicini alla soglia, pari a un'unità nell'ultima cifra rappresentabile (*ULP*). Il parser pandas predefinito poteva arrotondare un punteggio sulla soglia e alterare una decisione stretta `score > threshold`. L'audit è stato aggiornato usando `pd.read_csv(..., float_precision="round_trip")`.

Il controllo round-trip ha eliminato i mismatch. Non sono stati modificati detector, training, semi, split, punteggi, soglie o metriche preregistrate: è stata corretta la procedura di lettura numerica del CSV.

# Appendice B - Struttura della repository

La repository è organizzata per separare codice, protocolli, risultati e verifiche. La navigazione iniziale è nel solo README.md; le istruzioni operative e i limiti di riproducibilità sono raccolti in REPRODUCIBILITY.md.

| Percorso | Contenuto e motivo per cui è mantenuto |
|---|---|
| `README.md`, `REPRODUCIBILITY.md` | Pagina iniziale essenziale e guida operativa alla riproducibilità. |
| `CITATION.cff` | Metadati machine-readable per citare il software. |
| `LICENSE`, `.gitignore`, `.gitmodules` | Licenza del progetto, esclusioni dei file locali e configurazione del submodule. |
| `configs/` | Dipendenze fissate per l'ambiente di riferimento Ubuntu/Python. |
| `external/ModelXRay/` | Submodule upstream Model X-Ray fissato a un commit preciso. |
| `manifests/e1_uniform_v1/` | Protocollo e split congelato E1. |
| `manifests/e4/` | Protocollo QIM/AWGN, addendum esecutivo e selezioni frozen E4. |
| `manifests/e5/` | Protocollo E5 CIFAR-10, split congelato e selezioni di supporto dei detector. |
| `scripts/` | Entry point comuni e script storici E1/E2 il cui percorso è vincolato dai controlli di integrità. |
| `scripts/e1/`, `scripts/e3/`, `scripts/e4/`, `scripts/e5/` | Helper e runner raggruppati per esperimento. |
| `scripts/e2/INDEX.md` | Indice E2: i runner restano nella radice per preservare i path/hash congelati. |
| `tests/e2/`, `tests/e4/`, `tests/e5/`, `tests/repository/` | Suite organizzate per esperimento e per controlli generali (15 moduli). |
| `results/test/`, `results/replicas/` | Risultati E1 su Ubuntu e Mac M4 con metriche e provenienza. |
| `results/e2_final/` | Tabelle E2, AUROC paired ID/OOD, statistiche cross-platform, manifest e grafici. |
| `results/e3_final/` | Tabelle E3 per fit, controlli matched, riepiloghi e confronto piattaforme. |
| `results/e4/` | Pilot QIM/AWGN, accuracy host, confronti piattaforma e configurazioni sanificate. |
| `results/e4/heldout_test_v1/` | Riepiloghi aggregati versionati della valutazione TEST finale: detector, differenze appaiate B/C, decoder e funzione host. |
| `results/e5/validation_v1/` | Riepiloghi aggregati E5 di validation per detector e recupero payload. |
| `results/e5/heldout_test_v1/` | Riepiloghi aggregati E5 del TEST, configurazione e marcatore di apertura write-once. |
| `results/e5/heldout_test_v2/` | Risultati aggregati, metriche per-fit, riepilogo payload e manifest del recupero post-interruzione cache-only. |
| `results/figures/e1/` | Figure E1 selezionate. |
| `report/final_report.md` | Sorgente Markdown canonico della relazione scientifica completa. |
| `report/figures/` | Diagrammi di workflow e architettura del sistema. |
| `docs/` | Registri E2 necessari ai controlli di integrità, specifiche tecniche E4 e checklist di consegna. |

## B.1 File di risultati da consultare

| File | Perché è importante |
|---|---|
| `results/test/e1_uniform_v2/summary.csv` | Tabella riassuntiva finale E1 Ubuntu. |
| `results/test/e1_uniform_v2/metrics_per_run.csv` | Metriche E1 per fit e configurazione. |
| `results/test/e1_uniform_v2/run_config.json` | Configurazione E1 registrata. |
| `results/replicas/e1_mac_m4/summary.csv` | Riepilogo E1 Mac M4. |
| `results/replicas/e1_mac_m4/metrics_per_run.csv` | Metriche E1 Mac M4 per fit. |
| `results/e2_final/ubuntu/summary.csv` e `mac_m4/summary.csv` | Medie E2 per piattaforma, metodo e condizione. |
| `results/e2_final/ubuntu/paired_auroc_per_repeat.csv` e `mac_m4/paired_auroc_per_repeat.csv` | Confronto ID/OOD per ciascun fit. |
| `results/e2_final/e2_cross_platform_statistics.csv` | Statistiche cross-platform e differenze OOD-ID. |
| `results/e2_final/source_manifest.json` | Provenienza e hash delle tabelle E2 pubblicate. |
| `results/e3_final/*/e3_controls_summary.csv` | Riepilogo dei controlli E3. |
| `results/e3_final/*/e3_controls_per_fit.csv` | Dettagli dei controlli per ripetizione. |
| `results/e3_final/cross_platform/` | Confronto E3 tra Ubuntu e Mac M4. |
| `results/e4/pilot_stratified_100_median_rms_ubuntu/` e `..._mac/` | Configurazioni e tabelle per-model/aggregate dei pilot QIM/AWGN e host accuracy. |
| `results/e4/platform_comparison_ubuntu_vs_mac_metrics.csv` | Differenze quantitative tra i pilot su Ubuntu e Mac M4. |
| `results/e4/platform_comparison_report.json` | Riepilogo del confronto tra piattaforme. |
| `results/e4/heldout_test_v1/detector_centroid_fpr05_summary.csv` | Metriche aggregate centroid A/B/C sul TEST per eta, con IC bootstrap al 95%. |
| `results/e4/heldout_test_v1/detector_paired_bc_auroc.csv` e `detector_paired_bc_auprc.csv` | Differenze appaiate C−B di AUROC e AUPRC, per metodo. |
| `results/e4/heldout_test_v1/decoder_summary.csv` | BER, recupero esatto e distorsione del payload QIM sul TEST. |
| `results/e4/heldout_test_v1/host_function_summary.csv` | Accuracy host e differenze paired stego/benign sotto AWGN. |
| `results/e5/validation_v1/validation_summary.csv` | Metriche aggregate dei detector E5 sulle 16 condizioni gamma-AWGN. |
| `results/e5/validation_v1/validation_payload_recovery_summary.csv` | BER, recupero esatto e distorsione E5 in validation. |
| `results/e5/heldout_test_v1/test_summary.csv` | Metriche aggregate centroid e nearest-neighbour dei detector E5 sul TEST. |
| `results/e5/heldout_test_v2/test_summary.csv`, `test_per_fit.csv`, `test_payload_recovery_summary.csv`, `RECOVERY_COMPLETE.json` e `TEST_UNBLINDING_STARTED.json` | Metriche aggregate e per-fit del secondo cohort, riepilogo decoder e tracciabilità del recupero cache-only. Le predizioni complete, le cache e i checkpoint restano locali. |
| `results/e2/matched_l2_detector_train_only_v1/summary.csv` | Metriche aggregate del follow-up E2 detector-level matched-L2 su 300 identità TRAIN. |
| `results/e2/matched_l2_detector_train_only_v1/primary_paired_auroc_bootstrap_ci.csv` | Differenze appaiate e intervalli bootstrap del follow-up E2 matched-L2. |
| `results/e4/train_only_diagnostics_v2/qim_positive_control_screening_summary.csv` | Screening TRAIN-only QIM con layout per-checkpoint a gamma 0,05, 1 e 5. |
| `results/e4/train_only_diagnostics_v2/shared_key_qim_summary.csv` e `shared_key_qim_bootstrap_ci.csv` | Follow-up QIM shared-layout e confronto bootstrap con X-LSB. |
| `results/e4/train_only_diagnostics_v2/sharedkey_noiseaware_summary.csv` e `sharedkey_noiseaware_bootstrap_ci.csv` | Follow-up TRAIN-only B/C clean vs noise-aware sul QIM shared-layout. |
| `results/e5/heldout_test_v1/test_payload_recovery_summary.csv` | BER, recupero esatto e distorsione E5 sul TEST. |
| `results/e5/heldout_test_v1/run_config.json` e `TEST_UNBLINDED_MARKER.json` | Configurazione, hash e tracciabilità dell'apertura unica del TEST E5. |
| `docs/SUBMISSION_CHECKLIST.md` | Verifiche finali, esportazione PDF e distinzione tra file pubblicati e artefatti locali. |

## B.2 File di codice principali

- **Preparazione dati e ambiente comune:** `scripts/download_d1_stl10.sh`, `scripts/extract_d1_real_weights.py`, `scripts/setup_linux.sh`, `scripts/check_setup.sh`.
- **E1:** gli helper, le matrici e i plot sono in `scripts/e1/`; il runner `scripts/run_e1_final_v2.py` resta nella radice per compatibilità con gli hash E2.
- **E2:** gli entry point congelati restano nella radice di `scripts/` (indice e motivazione in `scripts/e2/INDEX.md`); i loro percorsi sono verificati da preflight, audit e registri G7.
- **E3:** `scripts/e3/e3_matched_controls.py` e `scripts/e3/e3_compare_controls.py`.
- **Verifica e distribuzione:** `scripts/verify_published_results.py`, `scripts/export_report_pdf.sh`.
- **E4 QIM/AWGN:** `scripts/e4/`, con preparazione dataset, embedding, pilot, host accuracy, detector, preflight e valutatore held-out.
- **E5 QIM/CIFAR-10:** `scripts/e5/` contiene bootstrap, split, freeze, runner v1/v2, sweep validation-only e `recover_e5_hyprand_v2_test.py` per recuperare lo scoring dalle cache TEST già materializzate senza riaprire i pesi sorgente.
- **E4 QIM/AWGN:** `e4/prepare_e4_dataset.py`, `e4/run_qim_pilot.py`, `e4/run_qim_awgn_pilot.py`, `e4/eval_qim_awgn_host_accuracy.py`, `e4/e4_bc_data_generator.py`, `e4/preflight_detector_training.py`, `e4/preflight_e4_test_evaluation.py`, `e4/evaluate_e4_test.py`, `e4/run_detector_a_xlsb.py`, `e4/run_detectors_bc_qim.py`, `e4/qim_embedding.py`.
- **E5 QIM/CIFAR-10:** `e5/e5_bootstrap_cifar10.sh`, `e5/prepare_e5_splits.py`, `e5/freeze_e5_detector_protocol.py`, `e5/run_e5_detector_experiment.py`, `e5/run_e5_qim_high_gamma_validation_exploratory.py` (quest'ultimo è un audit opzionale su VALIDATION, separato dal protocollo congelato).

Gli script diagnostici ad hoc, i riepiloghi di sviluppo duplicati e gli output esplorativi non necessari alla consegna non fanno parte dell'albero main; i quattro registri docs/ rimasti sono necessari alla provenienza dei gate E2.


# Appendice C - Registri E2 e cronologia

Le sigle G3, G4, G5, G6 e G7 sono etichette interne dei gate di sviluppo e di integrità E2; non indicano esperimenti scientifici aggiuntivi rispetto a E1, E2 ed E3. In breve: G3 identifica il pilot di utilità; G4 il protocollo congelato; G5 il runner e il preflight; G6 l'audit della validation; G7 l'autorizzazione e l'audit del test.

I quattro registri E2 alla radice di `docs/` (`E2_PROTOCOL_FROZEN.md`, `E2_G7_TEST_RELEASE_NOTICE.md`, `E2_G3_UTILITY_RESULTS.md` e `E2_PROTOCOL_FINAL_REVIEW.md`) sono mantenuti perché i runner e i test verificano contenuto, percorso o hash di alcuni di essi. In particolare, `docs/E2_PROTOCOL_FROZEN.md` ha hash Git blob `696854c0669964bc92033034af90ec84443d20c3` ed è immutabile nell'ambito dei risultati pubblicati. I file `E2_G3_UTILITY_RESULTS.md` e `E2_PROTOCOL_FINAL_REVIEW.md` sono puntatori storici richiamati dal protocollo: non sono documentazione ridondante da eliminare. Le specifiche tecniche E4 sono raccolte separatamente in `docs/e4/`.

Il branch `main` raccoglie la documentazione descrittiva consolidata nel report e nel README; i risultati sperimentali e i file congelati restano invariati. La repository non contiene una workflow GitHub Actions attiva: la suite va eseguita manualmente con `python3 -m pytest tests/ -q`. I nomi di branch presenti nei file di configurazione E4 sono metadati storici delle esecuzioni, non riferimenti necessari per la consegna.

## C.1 Cronologia delle attività e perimetro del riscontro docente

I documenti sperimentali conservati nella repository riportano il congelamento del protocollo E2 e l'autorizzazione interna al test al **22 ottobre 2026**. La corrispondenza con i docenti qui ricostruita inizia il **9 novembre 2026**. Il 10 novembre è stato chiesto di mantenere entrambi i docenti in copia e sono stati forniti primi commenti alla proposta; il 13 novembre il gruppo ha chiesto chiarimenti sulla natura del contributo e su come distinguere una semplice replica da un'estensione con contenuto concettuale.

Il **16 novembre 2026** la discussione si è concentrata sulla concretezza del piano: è stato chiesto di chiarire se l'attività si riducesse ad aggiungere esempi al test set. Il gruppo ha precisato che intendeva studiare modifiche steganografiche ai pesi dei checkpoint, generate con payload sintetici e inerti, e valutarne il rilevamento, senza eseguire malware. Il **24 novembre 2026** il gruppo ha inviato una sequenza sperimentale più dettagliata, riassunta nella sezione 10: baseline X-LSB, trasferimento a una seconda famiglia di embedding, micro-perturbazioni, canale rumoroso e possibile remediation noise-aware.

Il **1° dicembre 2026** il professor Dorjan Hitaj ha risposto: *"Yes you can proceed with this line of thought"*. Ha inoltre raccomandato di prestare attenzione alla natura delle perturbazioni, in modo che gli esperimenti possano produrre risultati significativi e potenzialmente nuovi. Questo messaggio approva la direzione generale proposta; non certifica la novità di QIM o di un particolare encoder, né garantisce in anticipo l'esito degli esperimenti. La relazione mantiene quindi le conclusioni circoscritte alle tecniche, alle collezioni e agli split effettivamente valutati.

È importante distinguere le due cronologie: il freeze E2 del **22 ottobre 2026** precede la discussione e-mail di novembre e l'approvazione della direzione generale del 1° dicembre. E2 non viene quindi presentato come un esperimento progettato in risposta a quel successivo scambio, né il riscontro del docente viene interpretato come approvazione retroattiva di ogni dettaglio del protocollo E2 o dei controlli E3.

# Appendice D - Licenze e componenti di terze parti

Il codice originale scritto per questo progetto è distribuito sotto licenza **MIT**, riportata in `LICENSE`. La licenza del codice del progetto non si estende automaticamente ai componenti esterni.

Il submodule Model X-Ray, fissato al commit `a880e332f556fc71faf8d3753931005d5d019339`, dichiara una licenza **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**. Occorre quindi rispettarne attribuzione, limitazione non commerciale e condizioni sulle opere derivate; la licenza MIT del repository principale non modifica quei termini.

Il record Zenodo 6631784 della collezione GHRP/STL10 dichiara **Creative Commons Attribution 4.0 International (CC BY 4.0)**. La collezione può essere consultata e riutilizzata secondo tale licenza, con attribuzione alla fonte e rispetto degli eventuali termini di altri componenti inclusi.

La repository pubblica non contiene gli archivi originali né `weights.npy`. La matrice attesa ha shape 1000 × 2864, dtype `float32` e dimensione di circa 10,92 MiB. È possibile distribuirla separatamente come asset di una Release dopo aver controllato che lo SHA-256 corrisponda a `5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`, insieme al manifest di estrazione e all'attribuzione alla fonte Zenodo. Non dichiarare completa la riproducibilità end-to-end finché la matrice e il relativo manifest non sono effettivamente disponibili.

# Appendice E - Glossario essenziale

| Termine | Spiegazione |
|---|---|
| **AUROC** | Misura la capacità di ordinare correttamente benigni e modificati considerando tutte le soglie. |
| **Checkpoint** | File che contiene lo stato dei parametri di una rete neurale in un determinato momento. |
| **CNN** | Rete neurale convoluzionale, spesso usata per immagini. |
| **Centroid** | Centro delle rappresentazioni di una classe, usato per confrontare le distanze. |
| **Few-shot** | Apprendimento con pochissimi esempi. |
| **FPR / FNR** | Tasso di falsi positivi / tasso di falsi negativi. |
| **ID / OOD** | In-distribution, condizione simile a quella di training / out-of-distribution, condizione diversa. |
| **LSB** | Bit meno significativo di un numero. |
| **Manifest** | File che registra identità, configurazioni, provenienza o hash degli input. |
| **OOD transfer** | Capacità di un sistema di funzionare su una condizione diversa da quella vista in addestramento. |
| **Submodule Git** | Collegamento a un altro repository Git fissato a una versione precisa. |
| **TPR** | Quota di campioni modificati identificati correttamente. |
| **Youden threshold** | Soglia scelta sulla validation per massimizzare `TPR - FPR`. |
