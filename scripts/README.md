# Scripts

Gli script sono organizzati per esperimento quando la compatibilità con i protocolli congelati lo consente.

| Directory / file | Ruolo |
|---|---|
| [e1/](e1/README.md) | Preparazione split E1, wrapper di esecuzione e grafici |
| [e2/](e2/README.md) | Indice dei runner E2: i file eseguibili restano nella radice per vincoli di integrità |
| [e3/](e3/README.md) | Controlli matched e confronto cross-platform E3 |
| [e4/](e4/) | Dataset, QIM/AWGN, detector, preflight e valutazione E4 |
| [e5/](e5/) | Bootstrap CIFAR-10, split, protocollo, detector e sweep esplorativo E5 |
| file comuni nella radice | Setup, download/estrazione dati, export PDF e verifica dei risultati pubblicati |

Eseguire i comandi dalla radice del repository. I percorsi sotto `$HOME/mlsec-local` sono dati/output locali e non vengono versionati.

**Nota di integrità:** non spostare o rinominare gli entry point E1/E2 rimasti nella radice. Alcuni gate E2 confrontano percorso e hash dei file con i registri storici; una riorganizzazione di quei file richiederebbe una nuova versione del protocollo e nuovi audit, non un semplice refactor.
