# Pilot LEPA-QIM su TRAIN

Il runner `scripts/e5/run_lepa_qim_train_pilot.py` confronta:
- QIM scalare E4 (`scalar-dithered-qim-v1`);
- LEPA-QIM angolare (`layer-balanced-pairwise-angular-qim-v0.1`).

La capacità è mantenuta uguale (default 16 bit × 8 repliche). Il numero di livelli angolari (M) viene scelto da una griglia sul solo sottoinsieme TRAIN di calibrazione per avvicinare la distorsione relativa L2 media del QIM scalare. Il sottoinsieme diagnostico TRAIN è disgiunto. Per ogni modello e livello di rumore, i due algoritmi ricevono la stessa realizzazione AWGN.

Output:
- `lepa_qim_train_pilot_per_model.csv`;
- `lepa_qim_train_pilot_summary.csv`;
- `lepa_qim_train_pilot_config.json` con indici, hash e parametri congelati.

Il pilot non legge validation o TEST e non allena detector. Misura solo BER, recupero esatto, distorsione L2 e conservazione della norma L2 per layer. Non dimostra ancora utilità host, rilevabilità del detector o novità bibliografica.
