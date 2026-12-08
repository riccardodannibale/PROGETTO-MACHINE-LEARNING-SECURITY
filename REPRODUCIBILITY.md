# Reproducibility

This is the operational guide for the public submission. The scientific rationale, complete protocols, equations, tables, figures and interpretation are in [report/final_report.md](report/final_report.md), especially Appendix A.

## 1. What can be reproduced?

| Level | Verifies | Does not do |
|---|---|---|
| Repository/setup check | Pinned submodule, imports, dependencies, published E2/E3 aggregate QA and automated tests | Does not retrain detectors or regenerate experiment outputs |
| Published-result audit | Selected aggregate tables, schemas, protocol hashes and write-once markers | Does not reconstruct every metric from raw per-checkpoint predictions |
| Full experimental rerun | Requires original datasets/checkpoints, reference environment, local run storage and protocol compliance | Cannot be performed from the Git clone alone |

The public repository intentionally omits original checkpoints, full weight matrices, all caches, detector bundles and some per-checkpoint outputs. This limits full independent reconstruction and is disclosed in the report.

## 2. Clean clone and reference environment

Reference platform: Ubuntu 24.04 LTS, Python 3.11.17, Git and uv. Dependencies are locked in [configs/modelxray-ubuntu24-py311.lock.txt](configs/modelxray-ubuntu24-py311.lock.txt).

    git clone --recurse-submodules https://github.com/riccardodannibale/PROGETTO-MACHINE-LEARNING-SECURITY.git
    cd PROGETTO-MACHINE-LEARNING-SECURITY
    git switch main
    git submodule status --recursive
    bash scripts/setup_linux.sh
    bash scripts/check_setup.sh

The setup script creates the reference environment under $HOME/mlsec-local/venvs/modelxray. The final check must run on a clean main working tree. It checks the Model X-Ray submodule at a880e332f556fc71faf8d3753931005d5d019339, imports, pip check, published E2/E3 tables and pytest.

Read-only checks when the environment is already installed:

    $HOME/mlsec-local/venvs/modelxray/bin/python scripts/verify_published_results.py
    $HOME/mlsec-local/venvs/modelxray/bin/python -m pytest tests/ -q

A successful aggregate audit prints PUBLISHED E2/E3 SUMMARY QA OK. These checks do not access or reopen the held-out experiment test sets.

## 3. Experiment map

| Experiment | Code | Frozen design / inputs | Published outputs |
|---|---|---|---|
| E1 — X-LSB baseline | scripts/e1/ and historical scripts/run_e1_final_v2.py | manifests/e1_uniform_v1/ | results/test/e1_uniform_v2/, results/replicas/e1_mac_m4/, results/figures/e1/ |
| E2 — spread-spectrum transfer | Historical entry points in scripts/, including run_e2_paired_v0.py and e2_synthetic_spread.py | docs/E2_*.md and shared E1 split manifest | results/e2_final/ |
| E2 — matched-L2 geometry audit (exploratory) | scripts/e2_matched_l2_train_analysis.py and frozen E1/E2 helpers | 20 deterministic TRAIN identities; no detector, validation or test access | results/e2_matched_l2_train/ |
| E2 — matched-payload recovery audit (exploratory) | scripts/e2_matched_payload_train_audit.py | Same 16-bit message; 20 TRAIN identities; exact recovery and per-identity L2 matching; no detector or validation/test access | results/e2_matched_payload_train_v1/ |
| E2 — matched-L2 detector follow-up (exploratory) | scripts/run_e2_matched_l2_internal.py; scripts/finalize_e2_matched_l2_internal.py | 200 support-pool / 100 calibration / 300 evaluation TRAIN identities; 10 fits; VAL/TEST not indexed | results/e2/matched_l2_detector_train_only_v1/ (aggregate CSVs only; raw run remains local) |
| E3 — matched controls | scripts/e3/ | Retrospective paired analysis of E2 outputs | results/e3_final/ |
| E4 — QIM/AWGN official v1 | scripts/e4/ | manifests/e4/ and docs/e4/ | results/e4/, including heldout_test_v1/ |
| E4 — supplementary TRAIN-only diagnostics | scripts/e4/run_e4_qim_train_only_positive_control.py; scripts/e4/run_e4_qim_shared_key_replication.py; scripts/e4/run_e4_sharedkey_bc_noiseaware.py | 3,583 TRAIN identities; disjoint support/calibration/evaluation; no VAL/TEST vectors indexed | results/e4/train_only_diagnostics_v2/ (aggregate CSVs only; raw runs remain local) |
| E5 — CIFAR-10 QIM | scripts/e5/ | manifests/e5/cifar10_seed_v1/ and manifests/e5/cifar10_hyprand_v2/ | results/e5/validation_v1/, heldout_test_v1/, heldout_test_v2/ and exploratory_validation_gamma_1_2_5/ |
| MaleficNet pair diagnostic (optional, post-freeze) | scripts/run_modelxray_on_maleficnet_pair.py | One benign and one team-generated DenseNet121 state_dict; E1 TRAIN support + E1 VALIDATION threshold calibration; no TEST vectors | Local per-fit score/decision outputs only; not a population OOD estimate |

The E5 high-gamma sweep (gamma 1/2/5) is validation-only and exploratory. It reuses existing fits, does not retrain or recalibrate, and is not an independent held-out test. E5 v2 is a second hash-disjoint cohort from the same Zenodo record and CNN-small family, not an independent provider/architecture replication.

### E2 matched-L2 geometry audit (exploratory, TRAIN-only)

This post-freeze add-on measures perturbation geometry, not detector transfer. It uses 20 deterministic identities from the E1 TRAIN partition, matching spread alpha to the canonical X-LSB X=23 relative L2 separately for each identity. It does not access validation or test vectors, train or score a detector, or measure host utility. Payload capacity remains unmatched. The audit does not modify `docs/E2_PROTOCOL_FROZEN.md` or the official E2 results.

The method and interpretation limits are documented in `docs/E2_MATCHED_L2_TRAIN_AUDIT.md`. Published inputs and outputs are in `results/e2_matched_l2_train/`.

Verify the published artifacts from the repository root:

~~~bash
(cd results/e2_matched_l2_train && sha256sum -c SHA256SUMS)
sha256sum scripts/e2_matched_l2_train_analysis.py
~~~

To regenerate the analysis from the local E1 weight matrix, use the reference Python environment and three new output directories. Existing output directories must not be overwritten.

~~~bash
set -euo pipefail

PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
WEIGHTS="$HOME/mlsec-local/datasets/ghrp_zoos/d1_uniform_real/weights.npy"
SPLITS="$PWD/manifests/e1_uniform_v1"

SMOKE_OUT="$HOME/mlsec-local/runs/e2_g2_smoke_train_repro_v1"
AUDIT_OUT="$HOME/mlsec-local/runs/e2_g2_intensity_audit_train_repro_v1"
MATCHED_OUT="$HOME/mlsec-local/runs/e2_matched_l2_train_repro_v1"

test ! -e "$SMOKE_OUT"
test ! -e "$AUDIT_OUT"
test ! -e "$MATCHED_OUT"

"$PY" scripts/e2_synthetic_spread.py \
  --weights "$WEIGHTS" --split-dir "$SPLITS" \
  --out-dir "$SMOKE_OUT" --num-models 20 --bits 16 \
  --alphas "0,0.05,0.1,0.16,0.24,0.32" --seed 42 --repeat 0

"$PY" scripts/e2_intensity_train_audit.py \
  --weights "$WEIGHTS" --split-dir "$SPLITS" \
  --smoke-dir "$SMOKE_OUT" --out-dir "$AUDIT_OUT"

"$PY" scripts/e2_matched_l2_train_analysis.py \
  --weights "$WEIGHTS" --split-dir "$SPLITS" \
  --audit-dir "$AUDIT_OUT" --out-dir "$MATCHED_OUT"
~~~

This reproduction path is restricted to TRAIN identities and does not reopen any held-out TEST set. The published `SHA256SUMS` covers the copied G2 inputs and matched-L2 output files. The analysis script hash is recorded in `matched_l2_config.json`. This exploratory add-on is separate from the frozen official E2 detector experiment.


### E2 matched-payload recovery audit (TRAIN-only)

The post-freeze audit uses 20 deterministic TRAIN identities and the same 16-bit synthetic message for canonical X-LSB X=23 and the project spread-spectrum encoder. It verifies exact recovery by both extraction paths and matches relative L2 per identity. X-LSB repeats the message 4,117 times; spread-spectrum distributes it over 16 orthogonal codes. Redundancy and perturbation geometry remain unmatched.

No detector is trained or evaluated. Validation and TEST are not accessed, and official E2 results are unchanged. The script refuses to overwrite an existing output directory.

Documentation: `docs/E2_MATCHED_PAYLOAD_TRAIN_AUDIT.md`.

Verify the published artifacts:

`(cd results/e2_matched_payload_train_v1 && sha256sum -c SHA256SUMS)`

`sha256sum scripts/e2_matched_payload_train_audit.py`

### E2 detector-level matched-L2 follow-up (TRAIN-only)

The follow-up uses `scripts/run_e2_matched_l2_internal.py` and `scripts/finalize_e2_matched_l2_internal.py`. The completed local run is `$HOME/mlsec-local/runs/e2/matched_l2_internal_repeat10_seed20261208/`; it partitions the 600 E1/E2 TRAIN identities into a support pool of 200, calibration of 100 and evaluation of 300, and uses 10 fit repeats. It does not index VALIDATION or TEST. Finalize without retraining:

~~~bash
PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
OUT="$HOME/mlsec-local/runs/e2/matched_l2_internal_repeat10_seed20261208"
"$PY" scripts/finalize_e2_matched_l2_internal.py --out-dir "$OUT" --bootstrap 1000
~~~

Published aggregate transcriptions are under `results/e2/matched_l2_detector_train_only_v1/`. The raw `run_config.json`, per-fit metrics, per-identity score pairs and coding audit remain local; the repository does not contain all raw run outputs. The run is a TRAIN-only development follow-up, not a held-out confirmation. The matched-L2 design does not match payload redundancy (4,117 X-LSB repeats versus 16 spread-spectrum codes).

## 4. Historical paths and protocol integrity

Do not move or rename the E1/E2 entry points that remain directly in scripts/. Frozen E2 integrity gates check exact paths, hashes and historical Git provenance. Relocating them would require a new protocol version and new audits, not a cosmetic cleanup.

Likewise, results/test/, results/replicas/, results/e2_final/ and results/e3_final/ retain historical identifiers referenced by scripts, tests and provenance records. Code, manifests, results and tests are grouped by experiment where frozen paths permit it.

The E2 runner has a historical local branch-name guard. Its temporary local alias is described in Appendix A of the report; do not publish extra branches or bypass integrity gates.

### E4 supplementary TRAIN-only diagnostics

These post-freeze follow-ups use only the 3,583 E4 TRAIN identities and do not read VALIDATION or TEST vectors. Aggregate CSVs and interpretation are in `results/e4/train_only_diagnostics_v2/`.

- `run_e4_qim_train_only_positive_control.py`: one-fit-per-gamma screening at gamma 0.05, 1 and 5, with per-checkpoint layout; AUROC remains near 0.5 even at large distortion.
- `run_e4_qim_shared_key_replication.py`: five fits comparing X-LSB X=23 with QIM gamma 0.52, 179 repetitions and layout shared across checkpoints. QIM reaches mean AUROC 0.648 centroid / 0.625 1-NN, but this is a distinct, high-redundancy embedding and only a diagnostic positive control.
- `run_e4_sharedkey_bc_noiseaware.py`: five paired fits comparing clean B and noise-aware C on shared-layout QIM; no noise-aware benefit is observed. Its `run_config.json` records `project_worktree_dirty=true`; current hashes for the runner and QIM module were checked against the run record, but this remains an exploratory provenance caveat.

The raw per-identity scores, representation audits and trained fit bundles remain local. Do not mix these TRAIN-only diagnostics with the frozen E4 v1 TEST metrics or claim they provide an independent cohort confirmation.

## 5. Data sources and integrity

The source datasets and derived weight matrices are not stored in Git.

- **E1/E2 — GHRP/STL10 uniform-seed reference:** [Zenodo record 6631784](https://zenodo.org/records/6631784), archive `stl_small_seed.zip`. E1 uses 1,000 checkpoint identities; E2 reuses the E1 source split. The extracted matrix has shape `(1000, 2864)`, dtype `float32` and SHA-256 `5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`.
- **E4 — GHRP/STL10 QIM source pool:** two separate source pools, `stl_small_hyp_fix` and `stl_small_hyp_rand`, from the same [Zenodo record 6631784](https://zenodo.org/records/6631784). `scripts/e4/prepare_e4_dataset.py` excludes E1 model-ID/checkpoint-hash overlaps and duplicate checkpoint hashes across pools, then creates a source-identity-disjoint split. The resulting matrix contains **5,119** identities and has shape `(5119, 2864)`, dtype `float32`, SHA-256 `1e3b24093286d85715e3a2377639e33444d7ad5c9b8449f82ecac4d02b1fb4b0`. The corresponding `e4_source_manifest.csv` SHA-256 is `e6802239d48564654464768ca33af31001de08efb4f63b8d79bba2946fba83b8`. The full row-level source manifest, original checkpoints and matrix remain local; therefore the hash provides an integrity fingerprint, not public row-by-row provenance. The source record's licence applies to the dataset; it is separate from the project-code licence.
- **E5 — CIFAR-10 CNN-small:** [Zenodo record 6620869](https://zenodo.org/records/6620869), DOI `10.5281/zenodo.6620869`, CC BY 4.0. The expected matrix shape is `(1000, 2864)`, dtype `float32` and SHA-256 `26f3646b59f85e798884e120c97bfed95dba195278598fdeb210f960221f2a6f`.

Appendix A of the report gives the acquisition/extraction commands, required directory structure, exact experiment runners and local output locations.


An optional single-pair diagnostic of Model X-Ray on the team's original MaleficNet DenseNet121 smoke-test pair is documented in [docs/MaleficNet_pair_diagnostic.md](docs/MaleficNet_pair_diagnostic.md). It requires the two local PyTorch state_dict files, uses E1 TRAIN and VALIDATION only, and must not report population AUROC/TPR/FPR from the single pair.

## 6. Frozen TEST and local-only artifacts

The E1/E2/E4/E5 held-out evaluations have already been performed under their recorded protocols. Do not reopen, rerun, retune thresholds on, or use these TEST sets for new model selection. The E5 gamma 1/2/5 sweep is restricted to VALIDATION and must remain labelled exploratory. The additional E2/E4 analyses described above use TRAIN only and do not create new held-out TEST results.

The following remain local and are not independently reconstructible from Git alone: original archives/checkpoints and extracted matrices; derived datasets; full per-checkpoint/per-fit scores and predictions for E4/E5 and the E2/E4 TRAIN-only follow-ups; detector bundles, caches and some run ledgers/configuration; intermediate training outputs and logs. The new E2/E4 diagnostic result directories publish aggregate tables, not all raw outputs.

These omissions limit full independent reconstruction; they do not change the reported aggregate results. The exact public/local boundary and its implications are detailed in the report.

## 7. Final report PDF

report/final_report.md is the canonical editable source. The submitted PDF is Beyond_the_X-Ray_final_report.pdf. With Pandoc, XeLaTeX, Inkscape and the required fonts installed, regenerate it with:

    PDF_TMP=$HOME/Beyond_the-X-Ray_final_report.pdf
    bash scripts/export_report_pdf.sh "$PDF_TMP"
    cp "$PDF_TMP" ./Beyond_the_X-Ray_final_report.pdf

Inspect the regenerated PDF before committing it. The PDF must correspond to the current Markdown report.
## 8. Oral presentation (LaTeX Beamer)

The oral presentation source is in `presentation/main.tex`. Build the PDF on the reference Ubuntu environment:

~~~bash
cd presentation
latexmk -pdf -interaction=nonstopmode main.tex
~~~

The expected output is `presentation/main.pdf`. Inspect every slide after compilation, especially the tables and the pipeline diagram. The source and build instructions are part of the repository; the compiled PDF must be generated and checked before submission.

