# LPMP-QIM v0.1 — specifica del prototipo

**Nome esteso:** Layer-Balanced Pair-Sum-Preserving Dither QIM  
**Identificativo:** `layer-balanced-pair-sum-qim-v0.1`  
**Stato:** prototipo implementato; non ancora validato su dati reali. È mantenuto come confronto esplorativo e non come claim di novità.

## Motivazione

La baseline E4 `scalar-dithered-qim-v1` quantizza singoli coefficienti scelti in modo pseudocasuale con uno step scalare globale. LPMP-QIM sposta invece l'oggetto della quantizzazione dal singolo peso al contrasto tra due pesi appartenenti allo stesso layer.

## Definizione

Per una coppia di pesi dello stesso layer, (w_i,w_j), si definiscono:

[
m = \frac{w_i+w_j}{2}, \qquad d = w_i-w_j.
]

Per un bit (b\in\{0,1\}), un dither segreto (u\in[0,\Delta_\ell)) e lo step del layer (Delta_\ell), si proietta il contrasto sul coset:

[
d' = u + \Delta_\ell\left(
\operatorname{round}\left(\frac{d-u}{\Delta_\ell}-\frac{b}{2}\right)
+\frac{b}{2}
\right).
]

L'aggiornamento è:

[
w_i'=m+\frac{d'}{2},\qquad
w_j'=m-\frac{d'}{2}.
]

Per costruzione in aritmetica reale:

[
w_i'+w_j'=w_i+w_j.
]

La proprietà è quindi la conservazione della somma di ogni coppia e, per conseguenza, della somma del layer delle coppie selezionate. In implementazione float32 è attesa una differenza numerica di arrotondamento, misurata e testata con tolleranza esplicita.

## Selezione e decoding

Gli indici delle coppie sono generati in modo deterministico a partire da seed, repeat e identità sorgente. Le coppie sono interne a ciascun layer e vengono assegnate ai bit con un ciclo round-robin tra layer, per distribuire le repliche. Il dither di ogni slot è generato con un RNG separato e domain-separated. Il decoder ricostruisce le stesse coppie e dithers dalla chiave e decide il coset più vicino; le repliche sono aggregate con voto di maggioranza.

Il decoder non usa i pesi benigni originali. Deve però conoscere le stesse slice dei layer, gli step per layer, il seed e i parametri di ripetizione.

## Parametri che devono essere congelati prima di VALIDATION/TEST

- ordine e confini dei layer;
- `delta_by_layer` e criterio di stima, esclusivamente TRAIN;
- numero di bit e ripetizioni;
- seed e separazione dei domini RNG;
- regola di allocazione delle coppie;
- metrica primaria e budget di distorsione.

## Confronti obbligatori

LPMP-QIM deve essere comparato con scalar-dithered QIM v1 a capacità uguale e, separatamente, a distorsione relativa L2 appaiata. Misurare BER, recupero esatto, distorsione L2, errori di somma per layer, accuracy host e comportamento sotto la stessa realizzazione AWGN.

## Claim scientifico ammesso per ora

“Proponiamo e valutiamo un prototipo QIM pairwise, bilanciato per layer e progettato per conservare la somma delle coppie.” Non usare ancora le espressioni “primo algoritmo”, “nuovo stato dell'arte” o “novità dimostrata”. La ricerca bibliografica deve confrontare esplicitamente la variante con QIM classico, QIM reversibile per DNN, sparse-QIM per pesi/bias e metodi basati su differenze o preservazione di momenti.
