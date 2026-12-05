# E1 — baseline X-LSB

Questa directory contiene gli helper non vincolati dai gate E2, i wrapper operativi e lo script per rigenerare le figure.

| File | Funzione |
|---|---|
| `make_e1_frozen_splits.py` | Creare uno split source-disjoint prima del freeze |
| `run_e1_v2_matrix.sh` | Eseguire la matrice di validation E1 |
| `run_e1_v2_test_matrix.sh` | Preflight e wrapper del test E1 |
| `plot_e1_comparison.py` | Rigenerare figure dai CSV versionati |

Il runner principale `run_e1_final_v2.py` è mantenuto in `scripts/` (un livello sopra) perché il protocollo E2 verifica il suo SHA-256 e il relativo percorso Git. Non duplicarlo in questa directory.

Dalla radice del repository, i comandi dei wrapper sono:

```bash
bash scripts/e1/run_e1_v2_matrix.sh
bash scripts/e1/run_e1_v2_test_matrix.sh --preflight
python scripts/e1/plot_e1_comparison.py
```

Il test E1 è write-once nel protocollo storico: non usare `--run` come smoke test e non riaprire split già valutati.
