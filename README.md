# Beyond the X-Ray

**Detecting steganographic modifications in neural-network weights**  
Machine Learning Security project by Riccardo D'Annibale and Fabrizio Giuseppe Mazzilli.

This project studies a few-shot detector inspired by **Model X-Ray**. It examines whether a detector trained on X-LSB modifications can recognize a different embedding family, then extends the study to low-amplitude QIM embedding and an additive white Gaussian noise (AWGN) channel.

The host CNN, the payload embedded in its weights, and the Model X-Ray detector are separate components. The project uses inert synthetic payloads only: it does not embed or execute malware.

## Research objectives and status

| Objective | Experiment | Evidence in this repository | Status |
|---|---|---|---|
| Controlled study of Model X-Ray on X-LSB | E1 | Frozen split; ten-fit results on Ubuntu and Mac M4 | Completed under the project protocol; not a bit-for-bit reproduction of the paper |
| Test generalization to a second embedding family | E2, with retrospective controls in E3 | Paired ID/OOD metrics and matched-control tables | Completed for the project's synthetic spread-spectrum encoder |
| Evaluate micro-perturbations | E4 QIM pilot | 100-model QIM pilot; mean relative L2 change 0.468% at gamma=0.05 | Pilot completed |
| Evaluate AWGN effects and the noise-aware remediation | E4 | 30 fits evaluated on 769 held-out identities; detector, decoder and host-function summaries | Execution completed; decoder/host measured; detector and remediation inconclusive because B/C are already near chance on clean validation and no positive control was run |

## Main findings

### E1 — X-LSB baseline

Centroid test AUROC over ten fits:

| Modified mantissa bits | Ubuntu AUROC | Mac M4 AUROC |
|---:|---:|---:|
| 1 | 0.500150 | 0.500209 |
| 8 | 0.508233 | 0.509388 |
| 16 | 0.501293 | 0.501425 |
| **23** | **0.901863** | **0.904378** |

The detector is near chance at X=1, 8 and 16, and detects X=23 in this checkpoint collection.

### E2 — Transfer to spread-spectrum

Centroid AUROC (mean ± SD over ten fits):

| Condition | Ubuntu | Mac M4 |
|---|---:|---:|
| ID: X-LSB X=23 | 0.904273 ± 0.063014 | 0.904300 ± 0.059861 |
| OOD: spread alpha=0.24 | 0.477620 ± 0.039926 | 0.474500 ± 0.037686 |
| OOD: spread alpha=0.16 | 0.494701 ± 0.024164 | 0.491042 ± 0.022405 |

The result supports a narrow conclusion: the detector's X-LSB performance does not transfer to this particular synthetic spread-spectrum implementation. It does not establish that all spread-spectrum schemes are undetectable. E3's matched controls show that, at alpha=0.24, centroid TPR falls from about 81–82% on ID to about 18% on OOD; the unchanged FPR is a structural consequence of identical benign scores and a fixed validation threshold, not an independent robustness result.

### E4 — QIM micro-perturbation and AWGN pilot

The frozen protocol uses scalar-dithered QIM with 16 inert bits, 8 repetitions and gamma=0.05. In the 100-model pilot, the mean relative L2 change to the host weights is **0.004681 (0.468%)**. The AWGN standard deviation is scaled as eta times the reference RMS.

| AWGN level eta | Mean bit-error rate | Exact payload recovery | Host accuracy delta* |
|---:|---:|---:|---:|
| 0 | 0.00% | 100% | 0.000 pp |
| 0.005 | 0.00% | 100% | -0.047 pp |
| 0.01 | 4.06% | 54% | -0.121 pp |
| 0.02 | 43.25% | 0% | -0.031 pp |
| 0.05 | 50.81% | 0% | +0.020 pp |

* Mean host-accuracy difference between the stego-plus-AWGN model and the benign-plus-same-AWGN model, in percentage points; 100 selected TRAIN models and 256 images per model. The pilot metrics are closely aligned between Mac M4 and Ubuntu; QIM bit-error counts match across the 100 paired models.

The pilot indicates that this QIM setting makes a small weight perturbation and preserves host-task accuracy within this limited sample, while payload recovery deteriorates as channel noise increases. These are pilot measurements, not held-out detector results. The eta=0.05 point is exploratory and belongs only to the TRAIN-pool pilot grid; it is not part of the frozen E4 TEST evaluation.

### E4 — Model X-Ray detector validation

The official E4 training artifacts contain 30 fits (10 each for A, B and C). The primary centroid validation AUROC is:

| Detector | Training condition | Validation AUROC (mean ± SD) |
|---|---|---:|
| A | X-LSB X=23 transfer baseline; E1 validation | 0.8840 ± 0.0785 |
| B | QIM clean; E4 validation, eta=0 | 0.5010 ± 0.0050 |
| C | QIM noise-aware; E4 validation, eta=0 | 0.4995 ± 0.0043 |

At eta=0.005, B and C remain near chance on E4 validation (centroid AUROC 0.4998 ± 0.0018 and 0.4996 ± 0.0037 respectively). These results do not show a validation advantage for noise-aware training. Detector A uses the E1 validation split, so it is not a paired comparison with B/C.

**The held-out E4 TEST evaluation was completed on 30 November 2026.** The updated test suite passed (48 tests; 63 deprecation warnings), the dry-run verified all 30 fits and all 769 TEST source paths without reading TEST vectors, and the final evaluator completed the five frozen AWGN conditions with validation thresholds unchanged. Centroid AUROC for A/B/C stays between 0.498985 and 0.501843 across eta; all AUROC confidence intervals include 0.50. The paired B/C AUROC and AUPRC differences do not show a systematic noise-aware advantage. QIM exact recovery falls from 100% at eta=0 and 0.005 to 52.02% at eta=0.01 and 0% at eta=0.02. Host-accuracy differences between paired stego and benign checkpoints remain very small on the 256-image audit sample, although absolute mean accuracy is about 21.3%. The full per-checkpoint/per-fit CSV outputs, 30 detector bundles, `test_evaluation_config.json` and `test_access_ledger.json` remain in local run directories and are not committed; selected aggregate summaries are versioned under `results/e4/heldout_test_v1/`. The repository therefore allows inspection of the published aggregates, but not independent reconstruction of per-checkpoint metrics or independent verification of the TEST-access chronology. Because detector B is already at chance on clean validation, the absence of a measurable C–B gain is **inconclusive**, not proof that noise-aware training is ineffective. E4 includes no positive control (for example, a stronger QIM setting known to be detectable) to validate the sensitivity of the complete representation/detector pipeline. The procedure and interpretation are documented in [E4 TEST evaluation](docs/e4/E4_TEST_EVALUATION.md) and the [Italian final report](report/final_report.md).

## Scientific scope and limitations

- The project adapts upstream Model X-Ray components and its experimental protocol; it is not a bit-for-bit reproduction of the paper.
- The spread-spectrum encoder is a project-specific educational implementation, not the original MaleficNet code.
- E1/E2 use one checkpoint collection. The ten fits reuse the same source identities and are not ten independent test sets.
- X-LSB X=23 and spread alpha=0.16/0.24 are not perfectly matched for payload capacity or relative perturbation.
- The E3 matched-control analysis is retrospective and does not create a new blind holdout.
- The QIM/AWGN host-accuracy results are a pilot on 100 selected training models and 256 images per model. They do not prove general preservation of utility on other models or tasks.
- QIM is a known embedding family: E4 adapts scalar-dithered QIM to float32 model weights and studies it under AWGN; the project does not claim to invent a new QIM algorithm.
- In E2, each held-out source identity is evaluated as a benign/stego pair: the synthetic payload is embedded into a copy of that same TEST checkpoint. This creates paired TEST examples, not additional independent source identities. The E2 test identities had already been used for the E1 test, so this is not an external blind holdout.
- E4 B/C are already at chance on clean validation and no positive control was included; the detector/remediation question is therefore inconclusive, not evidence that QIM is generally undetectable or that noise-aware training is ineffective. C was trained up to eta=0.005, while TEST also includes eta=0.0075, 0.01 and 0.02.
- Detector A is a transfer reference trained/calibrated on the E1 source collection (1,000-model matrix); E4 uses a separate 5,119-identity source collection. A-versus-B/C is therefore not a fully controlled comparison across identical source data.
- E4 TEST is reported as completed for the frozen QIM/AWGN protocol, but only selected aggregate summaries are public; the local TEST ledger/configuration and per-checkpoint outputs are not versioned.

The complete methodology, figures, detailed results, limitations, chronology and reproduction notes are in the [Italian final report](report/final_report.md).

## Setup and final verification

On Ubuntu 24.04, install `uv` first, then clone the canonical branch and its pinned upstream submodule:

```bash
git clone --recurse-submodules https://github.com/riccardodannibale/PROGETTO-MACHINE-LEARNING-SECURITY.git
cd PROGETTO-MACHINE-LEARNING-SECURITY

bash scripts/setup_linux.sh
bash scripts/check_setup.sh
```

The setup script creates the locked Python 3.11.17 environment under `$HOME/mlsec-local/venvs/modelxray`. The check script requires a clean `main` working tree, verifies the pinned Model X-Ray submodule, imports the scientific packages, runs `pip check`, validates the published E2/E3 tables and executes the project test suite. The suite also checks the required E4 held-out summary files, their detector/decoder/host metric grids and relative Markdown links. It does not retrain models or regenerate upstream figures.

A local run on 30 November 2026, using the revision evaluated for E4 TEST, was reported as **48 passed tests** and 63 deprecation warnings. This is an operator-reported result, not a GitHub Actions result (there is no active workflow and no CI log in the repository); rerun `bash scripts/check_setup.sh` on the exact final commit before delivery. The published-results verifier checks aggregate E2/E3 tables; it does not reconstruct every metric from raw predictions.

For the delivery checklist, the PDF export command and a precise list of the versioned versus local-only artifacts, see [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md).

## Reproduction data and integrity

The original checkpoint archives and `weights.npy` are not stored in Git because of their size and distribution terms. The expected matrix has shape 1000 × 2864, dtype `float32`, and SHA-256:

```text
5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad
```

Source: [Zenodo record 6631784](https://zenodo.org/records/6631784). Retain source attribution and verify the hash when reconstructing the matrix.

## Branch policy and historical runner guards

`main` is the canonical submission branch. The historical phase branches are not needed to browse or use the published results.

Two frozen runner guards still check historical branch labels. They can be satisfied with **temporary local aliases**, without publishing additional GitHub branches:

- E1/E2 legacy runner: local alias `ricky` at commit `3ef84f73d994fc447b12bb99f265c203548480e4`.
- E4 training preflight: local alias `phase2/riccardo-awgn-replication` created from current `main`; the preflight checks this branch name. This is a compatibility guard, not a requirement for a remote branch.

The exact local commands are documented in Appendix A of the final report. Do not remove or bypass frozen protocol and integrity checks.

## Repository map

| Path | Purpose |
|---|---|
| `report/final_report.md` | Complete Italian report; canonical scientific narrative |
| `Beyond_the_X-Ray_final_report.pdf` | Versioned PDF deliverable generated from the canonical Markdown report |
| `CITATION.cff` | Machine-readable software citation metadata |
| `scripts/` | E1–E4 runners, data preparation, audits, report export and published-results verification |
| `manifests/` | Frozen E1/E4 protocols, source splits and E4 support selections |
| `results/` | Published E1–E3 results, E4 pilot data and compact held-out E4 TEST summaries |
| `docs/` | Frozen E2 integrity records, E4 specifications and the [submission checklist](docs/SUBMISSION_CHECKLIST.md) |
| `tests/` | 14 test modules for layout, E2 integrity and E4 pipelines |
| `external/ModelXRay/` | Upstream Model X-Ray submodule pinned to a fixed commit |
| `configs/` | Locked Ubuntu 24.04 / Python 3.11 dependency environment |

## Final report PDF

The Markdown file `report/final_report.md` is the canonical editable source. The submitted PDF is versioned at the repository root as `Beyond_the_X-Ray_final_report.pdf`.

With Pandoc, XeLaTeX and Inkscape installed, regenerate the PDF to a temporary path, inspect it, and then replace the tracked delivery copy:

```bash
PDF_TMP="$HOME/Beyond_the_X-Ray_final_report.pdf"
bash scripts/export_report_pdf.sh "$PDF_TMP"
cp "$PDF_TMP" ./Beyond_the_X-Ray_final_report.pdf
```

After the visual review, commit the refreshed PDF together with any report changes. The export script's default output remains outside the repository; the explicit copy above is what updates the versioned submission artifact.

## Licences

- Project-authored code: MIT (`LICENSE`).
- Upstream Model X-Ray: CC BY-NC-ND 4.0; its terms are separate from this repository's MIT licence.
- GHRP/STL10 source data: CC BY 4.0; retain attribution and respect third-party components' terms.
