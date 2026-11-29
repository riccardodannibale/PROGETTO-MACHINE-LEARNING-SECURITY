# Beyond the X-Ray

**Importante:** `main` è il branch della consegna; i runner sperimentali E1/E2 funzionano soltanto dal branch `ricky` e si fermano se vengono lanciati da `main`.

**Detecting steganographic modifications in neural network weights**  
Machine Learning Security project by Riccardo D'Annibale and Fabrizio Giuseppe Mazzilli.

This project evaluates a few-shot detector inspired by Model X-Ray on X-LSB weight modifications and tests transfer to a project-specific synthetic spread-spectrum encoder. The experimental protocol uses source-checkpoint-disjoint train/validation/test splits, paired ID/OOD conditions and retrospective matched controls.

## Scope of this delivery

This delivery publishes the completed **Phase 1 (E1–E3)** results and the implemented/trained **E4 QIM/AWGN extension**. E4 has a frozen protocol, cross-platform pilot artifacts, a deterministic data generator, official A/B/C detector runners, a successful 11/11 training preflight, and 30 exported training fits (10 per detector). The final E4 evaluation on the held-out TEST split has **not** been run or published; E4 is therefore a completed training/validation stage, not a completed confirmatory test study.

The report includes the project workflow and a corrected system architecture separating the host CNN checkpoints, payload embedding in their weights, and the Model X-Ray detector.

## Main results

### E1 - X-LSB baseline

Centroid test results:

| X-LSB | Ubuntu AUROC | Ubuntu AUPRC (mean ± SD) | Mac M4 AUROC | Mac M4 AUPRC (mean ± SD) |
|---:|---:|---:|---:|---:|
| 1 | 0.500150 | 0.504064 ± 0.001444 | 0.500209 | 0.504417 ± 0.001155 |
| 8 | 0.508233 | 0.509345 ± 0.025420 | 0.509388 | 0.510389 ± 0.025776 |
| 16 | 0.501293 | 0.512234 ± 0.021902 | 0.501425 | 0.512511 ± 0.023323 |
| **23** | **0.901863** | **0.902063 ± 0.069213** | **0.904378** | **0.904875 ± 0.065256** |

The detector is near chance at X=1, 8 and 16, and detects X=23 in this checkpoint collection.

### E2 - ID/OOD transfer

Centroid results over ten fits:

| Condition | Ubuntu AUROC (mean ± SD) | Ubuntu AUPRC | Mac M4 AUROC (mean ± SD) | Mac M4 AUPRC |
|---|---:|---:|---:|---:|
| ID: X-LSB X=23 | 0.904273 ± 0.063014 | 0.904619 | 0.904300 ± 0.059861 | 0.904341 |
| OOD: spread alpha=0.24 | 0.477620 ± 0.039926 | 0.492045 | 0.474500 ± 0.037686 | 0.488265 |
| OOD: spread alpha=0.16 | 0.494701 ± 0.024164 | 0.497873 | 0.491042 ± 0.022405 | 0.496086 |

AUPRC per-fit standard deviations are not present in the published E2 aggregate tables and are therefore not reported here.

### E3 - matched controls

The TPR falls from about 81-82% on ID to about 18% on spread alpha=0.24. The stable FPR is a structural check, not an independent result: benign scores are identical across ID/OOD by construction, and the validation threshold is held fixed.

### E4 - QIM/AWGN extension (validation only)

The E4 protocol freezes 5,119 source checkpoint identities (3,583 TRAIN, 767 VALIDATION, 769 TEST), scalar-dithered QIM (16 bits, 8 repetitions, gamma=0.05), and paired AWGN conditions. Detector A is the X-LSB X=23 transfer baseline; B is QIM clean; C is QIM noise-aware.

The official training artifacts contain 10 fits each for A, B and C. Across the ten fits, the primary centroid validation AUROC is:

| Detector | Validation condition | AUROC (mean ± SD) |
|---|---|---:|
| A | E1 validation, X-LSB X=23 | 0.8840 ± 0.0785 |
| B | E4 validation, QIM, eta=0 | 0.5010 ± 0.0050 |
| C | E4 validation, QIM, eta=0 | 0.4995 ± 0.0043 |

B/C are near chance on validation; these values do not show a validation advantage for noise-aware training. A uses the E1 validation split, while B/C use E4 validation, so A is not a paired comparison with B/C. **No E4 TEST vectors have been accessed and no final E4 test metrics or test bootstrap intervals are claimed.** The 30 trained model bundles remain in local run directories and are not committed; the repository contains the code, frozen manifests, pilot summaries and validation-status documentation.

## Scientific scope

The project reuses upstream Model X-Ray Siamese/X-LSB components but adapts the protocol; it is not a bit-for-bit reproduction. The paper's 2026 OOD transfer result concerns MaleficNet. This project tests `e2-keyed-orthogonal-spread-v0-educational`, a custom educational encoder rather than the original MaleficNet implementation. The E2 result therefore does not contradict the paper.

X counts modified mantissa-bit positions and is not directly comparable to the paper's embedding-rate percentages. X-LSB X=23 and spread alpha=0.16/0.24 are not intensity- or capacity-matched. The possible role of relative L2 perturbation is discussed as an unverified hypothesis in the report.

E4 is a separate QIM/AWGN robustness extension. Its protocol, pilots and training/validation status are published, but the held-out E4 TEST evaluation remains outstanding. The E4 validation AUROCs near 0.50 for B/C are reported as observed diagnostics, not as final test conclusions.

## Report

The complete Italian report, with the methodology, results, limitations, chronology note, reproducibility appendix and repository map, is maintained as the canonical and current source:

- [report/final_report.md](report/final_report.md)

The file `report/final_report-1.pdf` is an earlier export and has not been regenerated after the 29 November 2026 E4 update. **Do not submit that PDF as the current report**; regenerate the PDF from `report/final_report.md` before a PDF-based submission. The DOCX and duplicate report sources are intentionally not maintained in this repository.

## Quick verification

Clone `main` including the upstream submodule:

```bash
git clone --recurse-submodules https://github.com/riccardodannibale/PROGETTO-MACHINE-LEARNING-SECURITY.git
cd PROGETTO-MACHINE-LEARNING-SECURITY

python3 scripts/verify_published_results.py
python3 -m pytest tests/ -q
```

The published-results verifier checks the aggregate tables and hashes. The full test suite was run in the E4 Ubuntu 24.04 / Python 3.11.17 environment: 28 passed, 6 subtests passed (63 deprecation warnings, no failures). These checks do not retrain the detector or recreate the local E4 training bundles. There is no active GitHub Actions workflow on `main`; run the checks manually.

## Branch policy

- **main** is the sole canonical submission branch. The E4 training/pilot code, frozen manifests, stratified selection manifest, and Mac/Ubuntu pilot files are present on `main`.
- The historical remote phase branches are superseded; their relevant files are already represented in `main`. After the authors have archived any local-only work, the following remote branches can be deleted: `phase2/e4-qim-pilot`, `phase2/fabrizio-awgn-pilot`, `phase2/fabrizio-support-replication`, `phase2/riccardo-awgn-replication`, and `phase2/riccardo-bc-training-runner`.
- The historical E2 runner guard still expects the name `ricky` at commit `3ef84f73d994fc447b12bb99f265c203548480e4`. That commit is already an ancestor of `main`; no remote `ricky` branch is needed. For a local E2 reproduction only, create a temporary branch at that commit as described below, then delete the local alias and return to `main`.

GitHub branch deletion is an administrative operation; use the commands in the repository-cleanup handoff after confirming local copies are no longer needed.

## Reproduction data and integrity

The original checkpoint collection and `weights.npy` are not stored in the repository. The expected matrix has shape 1000 × 2864, dtype `float32` and size about 10.92 MiB. Source data: [Zenodo record 6631784](https://zenodo.org/records/6631784).

Expected `weights.npy` SHA-256:

```text
5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad
```

To recreate it, download the source data, extract the archive containing `tune_zoo_stl_small_uniform/`, then run `scripts/extract_d1_real_weights.py` with `--expected-models 1000`. Publish a Release asset only after checking the exact hash and including the extraction manifest and attribution.

## Runner branch and protocol

The published delivery is on `main`. For the legacy E2 runner that enforces the historical branch label, recreate the alias locally (do not push it):

```bash
git switch --create ricky 3ef84f73d994fc447b12bb99f265c203548480e4
# Run only the frozen E2 procedure and its existing integrity gates.
git switch main
git branch -D ricky
```

The frozen commit is already contained in `main`. E2 still requires the recorded sequence of validation, audit and local test-release authorization. Do not remove these gates or modify `docs/E2_PROTOCOL_FROZEN.md`. The E4 training protocol and its remaining TEST limitation are documented in `report/final_report.md`.

## Repository map

| Path | Purpose |
|---|---|
| `report/final_report.md` | Canonical report for E1-E4 status and limitations. |
| `scripts/` | E1/E2/E3 runners and audits, E4 data preparation, QIM/AWGN pilots, detector A/B/C training and preflight, published-results verifier. |
| `results/` | Published E1-E3 results plus E4 QIM/AWGN pilot and platform-comparison tables. No final E4 TEST results are present. |
| `manifests/` | Frozen E1/E4 splits, protocols, execution addendum and E4 support-selection manifests. |
| `tests/` | Repository, E2 integrity and E4 data-generator, QIM, host-accuracy and training-runner tests. |
| `docs/` | Frozen E2 protocol/audit records and E4 generator/training specifications. |
| `external/ModelXRay/` | Upstream Model X-Ray submodule pinned to a fixed commit. |
| `configs/` | Locked Ubuntu 24.04 / Python 3.11 dependencies. |

The `G3/G4/G5/G6/G7` labels are internal E2 gate names, not additional scientific experiments. E4 detector training bundles and original source weights remain local and are intentionally not committed.

## Licences

- Project-authored code: MIT (`LICENSE`).
- Model X-Ray upstream: CC BY-NC-ND 4.0; its terms are separate from this repository's MIT licence.
- GHRP/STL10 source data: CC BY 4.0; retain attribution and respect third-party components' terms.
