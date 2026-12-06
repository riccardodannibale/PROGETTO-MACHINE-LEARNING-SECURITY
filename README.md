# Beyond the X-Ray

**Detecting steganographic modifications in neural-network weights**  
Machine Learning Security project by Riccardo D'Annibale and Fabrizio Giuseppe Mazzilli.

This project studies a few-shot detector inspired by **Model X-Ray**. It examines X-LSB detection (E1), transfer to a project-specific spread-spectrum embedding (E2/E3), and QIM/AWGN robustness on GHRP/STL10 (E4). E5 extends the QIM detectability and payload-recovery study to a separate collection of CIFAR-10 CNN-small checkpoints.

The host CNN, the payload embedded in its weights, and the Model X-Ray detector are separate components. The project uses inert synthetic payloads only: it does not embed or execute malware.

## Scientific contribution and positioning

This is an **experimental security study**, not a proposal for a new embedding algorithm or a new detector. It reuses the upstream Model X-Ray few-shot detector and asks how its scores change under specific, deliberately different modifications of neural-network weights.

The study is motivated by a concrete gap between *a detector that works on one perturbation* and *a detector that generalizes to other perturbations*. Model X-Ray reports out-of-distribution transfer from X-LSB training to the MaleficNet attack. E2 tests a different, project-specific keyed orthogonal spread-spectrum encoder. Its result is deliberately narrower: transfer to the tested encoder does not follow automatically from the transfer reported for MaleficNet. The encoder is not the original MaleficNet implementation, so E2 does not contradict or reproduce that paper.

The project adds three pieces of experimental evidence:

1. **Perturbation-specific transfer:** a paired ID/OOD evaluation of X-LSB versus the project's synthetic spread-spectrum implementation, with retrospective matched controls (E1-E3).
2. **Detection versus decoding:** a scalar-dithered QIM/AWGN study that reports detector AUROC separately from payload BER/exact recovery and, where measured, host-task utility (E4-E5). QIM itself is established prior art, including static DNN watermarking; our contribution is its evaluation under this specific Model X-Ray protocol, not a new QIM method.
3. **Structure versus magnitude:** E5 includes random L2-matched controls and a separate, validation-only high-gamma comparison. At similar relative L2 distortion, the X-LSB positive control is more detectable by detector A than QIM gamma=5. This suggests perturbation structure and detector specificity matter beyond L2 magnitude alone; it is exploratory, validation-only evidence, not a held-out confirmation.

**Scope:** E5 uses a second checkpoint collection, but still one CNN-small architecture family with the same parameter signature. E5 does not measure host CNN accuracy. The report therefore makes no universal claim that QIM or spread-spectrum is undetectable, that model utility is preserved, or that Model X-Ray is superior to other steganalysis systems.

## Selected related work

- **Embedding and model steganography:** [StegoNet (2020)](https://doi.org/10.1145/3427228.3427268), [EvilModel (2021)](https://doi.org/10.1109/ISCC53001.2021.9631425), [MaleficNet (2022)](https://doi.org/10.1007/978-3-031-17143-7_21), and the [general steganographic framework (2023)](https://doi.org/10.1016/j.ins.2023.119250).
- **White-box steganalysis:** [Yin et al. (2022)](https://doi.org/10.52396/JUSTC-2021-0197), [Zhao et al. (2023)](https://doi.org/10.1145/3577163.3595100), and [Model X-Ray (2026)](https://doi.org/10.1016/j.jisa.2026.104517).
- **Black-box steganalysis:** [Tang et al. (2023)](https://doi.org/10.3390/sym15051079) and [Cao et al. (2026)](https://doi.org/10.1186/s42400-025-00519-6). These inspect model outputs rather than internal weights; they are not evaluated in this project.
- **QIM and recent directions:** [Chen and Wornell (2001)](https://doi.org/10.1109/18.923725) introduced QIM; [Qin et al. (2023)](https://arxiv.org/abs/2305.17879) applied reversible QIM to static DNN watermarking. A 2026 [survey of neural-network model steganography](https://doi.org/10.11834/jig.250267) and recent low-distortion/compression-based methods [Xie and Wang (2026)](https://doi.org/10.1109/TMM.2026.3651012), [Hao et al. (2026)](https://doi.org/10.1109/TDSC.2025.3645268) show that the embedding side of the field continues to evolve.

## Research objectives and status

| Objective | Experiment | Evidence in this repository | Status |
|---|---|---|---|
| Controlled study of Model X-Ray on X-LSB | E1 | Frozen split; ten-fit results on Ubuntu and Mac M4 | Completed under the project protocol; not a bit-for-bit reproduction of the paper |
| Test generalization to a second embedding family | E2, with retrospective controls in E3 | Paired ID/OOD metrics and matched-control tables | Completed for the project's synthetic spread-spectrum encoder |
| Evaluate micro-perturbations | E4 QIM pilot | 100-model QIM pilot; mean relative L2 change 0.468% at gamma=0.05 | Pilot completed |
| Evaluate AWGN effects and the noise-aware remediation | E4 | 30 fits evaluated on 769 held-out identities; detector, decoder and host-function summaries | Execution completed; decoder/host measured; detector/remediation inconclusive because B/C are near chance on clean validation and E4 had no positive control |
| Characterize QIM detectability on another checkpoint collection | E5 | 1,000 CIFAR-10 CNN-small checkpoints; 30 detector fits; 150 held-out identities | Completed; QIM AUROC near 0.50; payload recovery depends on gamma and AWGN |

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

**The held-out E4 TEST evaluation was completed on 30 November 2026.** The E4-only pre-TEST suite passed 48 tests with 63 deprecation warnings; the dry-run verified all 30 fits and all 769 TEST source paths without reading TEST vectors, and the final evaluator completed the five frozen AWGN conditions with validation thresholds unchanged. Centroid AUROC for A/B/C stays between 0.498985 and 0.501843 across eta; all AUROC confidence intervals include 0.50. The paired B/C AUROC and AUPRC differences do not show a systematic noise-aware advantage. QIM exact recovery falls from 100% at eta=0 and 0.005 to 52.02% at eta=0.01 and 0% at eta=0.02. Host-accuracy differences between paired stego and benign checkpoints remain very small on the 256-image audit sample, although absolute mean accuracy is about 21.3%. The full per-checkpoint/per-fit CSV outputs, 30 detector bundles, `test_evaluation_config.json` and `test_access_ledger.json` remain in local run directories and are not committed; selected aggregate summaries are versioned under `results/e4/heldout_test_v1/`. The repository therefore allows inspection of the published aggregates, but not independent reconstruction of per-checkpoint metrics or independent verification of the TEST-access chronology. Because detector B is already at chance on clean validation, the absence of a measurable C–B gain is **inconclusive**, not proof that noise-aware training is ineffective. E4 includes no positive control (for example, a stronger QIM setting known to be detectable) to validate the sensitivity of the complete representation/detector pipeline. The procedure and interpretation are documented in [E4 TEST evaluation](docs/e4/E4_TEST_EVALUATION.md) and the [Italian final report](report/final_report.md).


### E5 — QIM detectability on CIFAR-10

E5 evaluates scalar-dithered QIM on 1,000 CIFAR-10 CNN-small checkpoints
(2,864 float32 weights per checkpoint). The frozen split contains 700
TRAIN, 150 VALIDATION and 150 TEST identities. Three detector configurations
(A, B and C) were evaluated with ten fits each. QIM uses 16 payload bits,
gamma values 0.025, 0.05, 0.10 and 0.20, and AWGN levels eta 0, 0.005,
0.01 and 0.02. Thresholds calibrated on VALIDATION were reused unchanged
on TEST.

The table reports mean AUROC over the 16 QIM gamma-AWGN conditions. Each
condition was evaluated with ten fits; these are descriptive averages of
condition-level AUROCs, not a pooled AUROC over all predictions.

| Detector | QIM centroid | QIM nearest-neighbour | X-LSB centroid | X-LSB nearest-neighbour |
|---|---:|---:|---:|---:|
| A | 0.5006 | 0.5003 | 0.7935 | 0.6863 |
| B | 0.5008 | 0.4977 | 0.4993 | 0.4770 |
| C | 0.5026 | 0.4997 | 0.5335 | 0.5025 |

The QIM AUROCs are near chance for all three detectors. The X-LSB X=23
positive control is recognized primarily by A; B and C do not show
convincing sensitivity to that control. Random L2-matched controls also
remain close to chance. This supports a narrow comparison between QIM and
unstructured perturbations at the tested distortion levels; it does not prove
that magnitude alone determines detectability or establish a universal
threshold. The optional `scripts/e5/run_e5_qim_high_gamma_validation_exploratory.py`
was executed after the official TEST, using the existing fits and the 150
VALIDATION identities only. At gamma 1, 2 and 5 (eta=0), all three detectors
remain near chance (centroid AUROC ranges from 0.4998 to 0.5073). At gamma=5,
QIM has mean relative L2 distortion 0.3074 and exact payload recovery on all
150 validation identities. X-LSB X=23 has a comparable mean relative L2
distortion (0.3117), but detector A reaches centroid AUROC 0.7904 on X-LSB
versus 0.5073 on QIM gamma=5. This is a validation-only exploratory
comparison, not a new held-out test or a universal detectability threshold.
The official E5 TEST was not reopened, thresholds were not modified and no
detector was retrained.

**TEST payload recovery (150 models per condition):**

| Gamma | Eta=0.005 | Eta=0.01 | Eta=0.02 | Relative L2, clean |
|---:|---:|---:|---:|---:|
| 0.025 | 53.3% | 0% | 0% | 0.001528 |
| 0.05 | 100% | 54.0% | 0% | 0.003049 |
| 0.10 | 100% | 100% | 53.3% | 0.006128 |
| 0.20 | 100% | 100% | 100% | 0.012257 |

At eta=0 the exact recovery rate is 100% at every gamma. Higher gamma
improves payload robustness under noise but increases relative L2
distortion. E5 does **not** measure host CNN accuracy or task utility;
weight-space L2 is not a substitute for a host-function evaluation.

The aggregate validation and TEST summaries, run configuration and
TEST-unblinding marker are versioned under `results/e5/`. Per-fit outputs,
per-checkpoint predictions, payload-per-model outputs, caches, detector
bundles and source checkpoints remain local. The run configuration records
`project_commit=88061c7b...`; E5 scripts and manifests were committed
later in `c23337c`. File-level provenance is nevertheless checked: the frozen
`e5_detector_protocol_v1.json` contains SHA-256 hashes for the detector runner
and its QIM/AWGN/X-LSB/export helpers, and `load_inputs()` verifies them before
training and TEST evaluation. The run config does not duplicate the runner
hash, and the recorded project commit is not itself a Git snapshot containing
those later-committed files; the protocol's file hashes provide the link to the
archived implementation.

## Scientific scope and limitations

- The project adapts upstream Model X-Ray components and its experimental protocol; it is not a bit-for-bit reproduction of the paper.
- The spread-spectrum encoder is a project-specific educational implementation, not the original MaleficNet code.
- E1/E2 use one checkpoint collection. The ten fits reuse the same source identities and are not ten independent test sets.
- X-LSB X=23 and spread alpha=0.16/0.24 are not perfectly matched for payload capacity or relative perturbation.
- The E3 matched-control analysis is retrospective and does not create a new blind holdout.
- The QIM/AWGN host-accuracy results are a pilot on 100 selected training models and 256 images per model. They do not prove general preservation of utility on other models or tasks.
- QIM is a known embedding family: E4 and E5 adapt scalar-dithered QIM to float32 model weights and study it under AWGN; the project does not claim to invent a new QIM algorithm.
- In E2, each held-out source identity is evaluated as a benign/stego pair: the synthetic payload is embedded into a copy of that same TEST checkpoint. This creates paired TEST examples, not additional independent source identities. The E2 test identities had already been used for the E1 test, so this is not an external blind holdout.
- E4 B/C are already at chance on clean validation and no positive control was included; the detector/remediation question is therefore inconclusive, not evidence that QIM is generally undetectable or that noise-aware training is ineffective. C was trained up to eta=0.005, while TEST also includes eta=0.0075, 0.01 and 0.02.
- Detector A is a transfer reference trained/calibrated on the E1 source collection (1,000-model matrix); E4 uses a separate 5,119-identity source collection. A-versus-B/C is therefore not a fully controlled comparison across identical source data.
- E4 TEST is reported as completed for the frozen QIM/AWGN protocol, but only selected aggregate summaries are public; the local TEST ledger/configuration and per-checkpoint outputs are not versioned.
- E5 uses one CIFAR-10 CNN-small checkpoint collection. Its 150 TEST identities are held out from E5 training and validation, but they do not constitute an external test on new architectures or datasets.
- E5 does not measure host CNN accuracy or task utility. Its L2 distortion results must not be interpreted as proof of preserved functionality.
- The E5 X-LSB positive control is detected mainly by A; B and C remain near chance on that control. Do not generalize A's control result to all detector configurations.
- E5's ten fits reuse the same 150 TEST identities; they are not 1,500 independent source identities. Public E5 outputs are aggregate summaries and do not permit reconstruction of all per-checkpoint scores.

The complete methodology, figures, detailed results, limitations, chronology and reproduction notes are in the [Italian final report](report/final_report.md).

## Setup and final verification

On Ubuntu 24.04, install `uv` first, then clone the canonical branch and its pinned upstream submodule:

```bash
git clone --recurse-submodules https://github.com/riccardodannibale/PROGETTO-MACHINE-LEARNING-SECURITY.git
cd PROGETTO-MACHINE-LEARNING-SECURITY

bash scripts/setup_linux.sh
bash scripts/check_setup.sh
```

The setup script creates the locked Python 3.11.17 environment under `$HOME/mlsec-local/venvs/modelxray`. The check script requires a clean `main` working tree, verifies the pinned Model X-Ray submodule, imports the scientific packages, runs `pip check`, validates the published E2/E3 tables and executes the project test suite. The suite also checks the required E4 held-out summary files and, through the E5 published-results test, the E5 aggregate CSV schemas, fit counts, payload grids, protocol hashes and TEST marker. It does not retrain models or regenerate upstream figures.

The E4-only test run on 30 November 2026 passed **48 tests** with 63 deprecation warnings. The final delivery snapshot, commit `3b4403f` (5 December 2026), was subsequently checked locally with `bash scripts/check_setup.sh` twice: **52 tests passed** on both runs, with 63 non-blocking `DeprecationWarning` warnings and `pip check` reporting no broken requirements. After the repository-organization merge, the integrated `main` commit `d5f5d42` was checked locally with `bash scripts/check_setup.sh`: **53 tests passed** in 27.30 seconds, with 63 non-blocking deprecation warnings and no broken requirements. These remain operator-reported local checks, not GitHub Actions results; this repository has no active workflow or CI log. These are operator-reported local checks, not GitHub Actions results: this repository has no active workflow or CI log. The published-results verifier checks aggregate E2/E3 tables; it does not reconstruct every metric from raw predictions.

For the delivery checklist, the PDF export command and a precise list of the versioned versus local-only artifacts, see [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md).

## Reproduction data and integrity

The original GHRP/STL10 checkpoint archives and `weights.npy` are not stored in Git because of their size and distribution terms. The E1 matrix has shape 1000 × 2864, dtype `float32`, and SHA-256:

```text
5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad
```

Source: [Zenodo record 6631784](https://zenodo.org/records/6631784). Retain source attribution and verify the hash when reconstructing that matrix.

E5 uses a separate CIFAR-10 CNN-small collection of 1,000 checkpoints, with a 1000 × 2864 float32 weight matrix whose SHA-256 is:

```text
26f3646b59f85e798884e120c97bfed95dba195278598fdeb210f960221f2a6f
```

Source: [Zenodo record 6620869](https://zenodo.org/records/6620869), DOI `10.5281/zenodo.6620869`, CC BY 4.0. This source matrix and its downloaded archive are not stored in Git.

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
| `scripts/e1/`, `scripts/e3/`, `scripts/e4/`, `scripts/e5/` | Experiment-specific helpers and runners grouped by experiment |
| `scripts/README.md` | Script map and explanation of compatibility constraints |
| `scripts/e2/README.md` | E2 script index; hash-locked historical entrypoints intentionally remain in `scripts/` root |
| `scripts/` root | Shared setup/verification tools and E1/E2 entrypoints whose historical paths are checked by frozen protocols |
| `manifests/` | Frozen E1/E4/E5 protocols, source splits and detector support selections |
| `manifests/README.md` | Index of frozen protocols and split manifests |
| `results/` | E1 historical outputs, E2/E3 aggregates, E4 summaries and E5 validation/held-out TEST aggregates |
| `results/README.md` | Map of published aggregates and local-only artifacts |
| `docs/` | Frozen E2 integrity records, E4 specifications and the [submission checklist](docs/SUBMISSION_CHECKLIST.md) |
| `docs/README.md` | Index of hand-in documentation and immutable protocol records |
| `tests/e2/`, `tests/e4/`, `tests/e5/`, `tests/repository/` | 15 test modules grouped by experiment and repository-level checks |
| `tests/README.md` | Test-suite map and run command |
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
