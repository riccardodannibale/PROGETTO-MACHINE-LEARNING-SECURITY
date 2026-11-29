# E4 Detectors B & C — Specifiche del Generatore Dati (`e4_bc_data_generator.py`)

Riferimenti congelati:
- `manifests/e4/e4_protocol_final.json` (`e4_qim_model_xray_noise_robustness_v1`)
- `manifests/e4/e4_execution_addendum_v1.json` (`e4_qim_model_xray_noise_robustness_execution_v1`)
- `manifests/e4/e4_support_selection_v1.csv` (SHA-256: `0f5d374fb2c1096b446f8be4de1099e6482156a9e6bb72753a8f85ea286e694e`)

## 1. Ordine delle 6 immagini di supporto e relative label
Per ciascun `repeat` in `0..9` (`fit_seed = 2026 + 1000 * repeat`), vengono selezionate 3 identità distinte dallo split `train` tramite `PCG64(2026 + repeat)` in `support_position` `[0, 1, 2]` (identiche tra Detector B e Detector C). Ogni identità è espansa nella coppia ordinata `(benign, stego)` e convertita in rappresentazione GF `100x100` (`float32`):
- **Ordine tensori (`shape = (6, 100, 100)`):** `[pos0_benign, pos0_stego, pos1_benign, pos1_stego, pos2_benign, pos2_stego]`
- **Label (`shape = (6,)`, `int64`):** `[0, 1, 0, 1, 0, 1]`

## 2. Assegnazione degli `eta` per Detector B e Detector C
- **Detector B:** `training_eta = [0.0, 0.0, 0.0]` su tutte e tre le posizioni di supporto.
- **Detector C:** permutazione deterministica di `[0.0, 0.0025, 0.005]` generata con `np.random.Generator(np.random.PCG64(2026 + 10000 + repeat)).permutation(...)`, cross-verificata riga per riga contro `e4_support_selection_v1.csv`. Entrambi gli elementi `(benign, stego)` di una posizione condividono lo stesso `training_eta`.

## 3. Riutilizzo deterministico del rumore AWGN su `(benign, stego)`
Per ogni identità (`row_index`) e livello $\eta$ ($\sigma = \eta \cdot \text{RMS}_{\text{ref}}$, con $\text{RMS}_{\text{ref}} = 0.17732535733442825$), il vettore AWGN è campionato una sola volta con `sample_awgn(..., master_seed=2026, repeat=noise_repeat, row_index=row_index, noise_ratio=eta)` e applicato identicamente sia al vettore pesi `benign` sia allo `stego` QIM-embedded (`noise_sha256` identico nella coppia):
- **Support set:** `noise_repeat = repeat` (`0..9`). Sulla posizione con $\eta = 0.0$, le immagini di supporto di B e C sono bit-identiche.
- **Validation set:** `noise_repeat = 100`.

## 4. Validation condivisa tra B e C ($\eta = 0.0$ e $\eta = 0.005$)
Costruita sull'intero split `val` (`767` identità $\rightarrow$ `1534` immagini GF `100x100` con label alternate `[0, 1, 0, 1, ...]`) per ciascun livello $\eta \in \{0.0, 0.005\}$, usando `noise_repeat = 100`. I due tensori di validation sono condivisi in modo identico tra tutti i `repeat` (`0..9`) e tra Detector B e Detector C.

## 5. Isolamento completo dello split `test`
`load_verified_e4_non_test_pool` legge `weights.npy` in `mmap_mode="r"` e copia in memoria **esclusivamente** le righe con `split in {"train", "val"}` (`3583` train + `767` val). Le `769` righe con `split == "test"` non vengono mai indicizzate né lette; qualsiasi richiesta su un `row_index` di test solleva `PermissionError` (verificato anche con unit test su array `test` popolato con `NaN`).

## Verifica eseguita (senza training ufficiale)
- Unit & integration test: `python -m unittest -v tests/test_e4_bc_data_generator.py` (`5/5 OK`)
- Dry-run audit completo: `python scripts/e4/e4_bc_data_generator.py --dry-run` (`docs/e4/e4_bc_data_generator_dry_run_v1.json`, `"official_training_started": false`)
