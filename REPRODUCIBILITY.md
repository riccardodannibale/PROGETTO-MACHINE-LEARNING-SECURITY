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
| E2 — matched-L2 detector development (TRAIN-only) | scripts/run_e2_matched_l2_internal.py and scripts/finalize_e2_matched_l2_internal.py | 600 TRAIN identities partitioned into support/calibration/evaluation; 10 fit repeats; no VAL/TEST vectors indexed | Run outputs are local-only and are not currently published; exploratory, not an external holdout |
| E3 — matched controls | scripts/e3/ | Retrospective paired analysis of E2 outputs | results/e3_final/ |
| E4 — QIM/AWGN | scripts/e4/ | manifests/e4/ and docs/e4/ | results/e4/, including heldout_test_v1/ |
| E5 — CIFAR-10 QIM | scripts/e5/ | manifests/e5/cifar10_seed_v1/ and manifests/e5/cifar10_hyprand_v2/ | results/e5/validation_v1/, heldout_test_v1/, heldout_test_v2/ and exploratory_validation_gamma_1_2_5/ (VALIDATION-only) |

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

### E2 detector-level matched-L2 development (TRAIN-only; local outputs)

The detector-level follow-up is implemented in `scripts/run_e2_matched_l2_internal.py`; `scripts/finalize_e2_matched_l2_internal.py` validates and summarizes an already completed run without retraining. The design partitions the 600 E2 TRAIN identities into disjoint support, calibration and evaluation groups and uses repeated fits. It does not index E2 VALIDATION or TEST vectors. This is useful development evidence, but remains TRAIN-only and must not be described as an independent held-out confirmation. The complete run output is not currently published in Git. Do not copy summary numbers into the final report unless the corresponding raw CSVs, configuration and checksums are made available and audited.

To run a new TRAIN-only development run, use a fresh output directory and the reference environment:

~~~bash
PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
OUT="$HOME/mlsec-local/runs/e2_matched_l2_detector_train_repro_v1"
test ! -e "$OUT"
"$PY" scripts/run_e2_matched_l2_internal.py --out-dir "$OUT" --repeats 10
"$PY" scripts/finalize_e2_matched_l2_internal.py --out-dir "$OUT" --bootstrap 1000
~~~

A run of this script is not required to reproduce the frozen official E2 TEST result and must not be used to tune against VALIDATION/TEST.

### E5 v2 cohort and held-out recovery

E5 v2 uses the second, hash-disjoint cohort extracted from Zenodo record 6620869. The source archive SHA-256 is `e2c1d62b11d733d81346db62486024b6a500042af2716a687f390c8ee8126914`. Of 1,280 requested rows, 1,279 finite checkpoints were retained; one row was rejected because all 2,864 weights were NaN. The retained matrix is `(1279, 2864)`, float32, SHA-256 `4a74da87bdc61630b7febfe0b37ca8b56acee6eed6a36186d395abd099bb906b`; the frozen split is 895 TRAIN / 191 VALIDATION / 193 TEST.

The E5 v2 TEST was first opened on 7 December 2026. The initial evaluation materialized the TEST caches and payload metrics but stopped before exporting detector scores. The missing detector scoring was recovered on 8 December from those existing caches, exported fits and unchanged VALIDATION thresholds, without re-reading source weights, regenerating caches, retraining or changing thresholds. This is a recovery of the original opened TEST, **not** a second independent unblinding. See `results/e5/heldout_test_v2/README.md`, `RECOVERY_COMPLETE.json` and `scripts/e5/recover_e5_hyprand_v2_test.py`.

The E5 v2 metric `relative_l2_clean` is the ratio `||stego-clean||₂ / ||clean||₂`, not a percentage. Thus means 8.2888 and 16.5804 correspond to approximately 828.9% and 1,658.0% relative L2 distortion. E5 v2 does not report host task accuracy; do not claim that CNN functionality is preserved. The raw per-checkpoint prediction file and caches remain local.

## 4. Historical paths and protocol integrity

Do not move or rename the E1/E2 entry points that remain directly in scripts/. Frozen E2 integrity gates check exact paths, hashes and historical Git provenance. Relocating them would require a new protocol version and new audits, not a cosmetic cleanup.

Likewise, results/test/, results/replicas/, results/e2_final/ and results/e3_final/ retain historical identifiers referenced by scripts, tests and provenance records. Code, manifests, results and tests are grouped by experiment where frozen paths permit it.

The E2 runner has a historical local branch-name guard. Its temporary local alias is described in Appendix A of the report; do not publish extra branches or bypass integrity gates.

## 5. Data sources and integrity

The source datasets and derived weight matrices are not stored in Git.

- **E1/E2 — GHRP/STL10 uniform-seed reference:** [Zenodo record 6631784](https://zenodo.org/records/6631784), archive `stl_small_seed.zip`. E1 uses 1,000 checkpoint identities; E2 reuses the E1 source split. The extracted matrix has shape `(1000, 2864)`, dtype `float32` and SHA-256 `5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`.
- **E4 — GHRP/STL10 QIM source pool:** two separate source pools, `stl_small_hyp_fix` and `stl_small_hyp_rand`, from the same [Zenodo record 6631784](https://zenodo.org/records/6631784). `scripts/e4/prepare_e4_dataset.py` excludes E1 model-ID/checkpoint-hash overlaps and duplicate checkpoint hashes across pools, then creates a source-identity-disjoint split. The resulting matrix contains **5,119** identities and has shape `(5119, 2864)`, dtype `float32`, SHA-256 `1e3b24093286d85715e3a2377639e33444d7ad5c9b8449f82ecac4d02b1fb4b0`. The corresponding `e4_source_manifest.csv` SHA-256 is `e6802239d48564654464768ca33af31001de08efb4f63b8d79bba2946fba83b8`. The full row-level source manifest, original checkpoints and matrix remain local; therefore the hash provides an integrity fingerprint, not public row-by-row provenance. The source record's licence applies to the dataset; it is separate from the project-code licence.
- **E5 v1 — CIFAR-10 CNN-small:** [Zenodo record 6620869](https://zenodo.org/records/6620869), DOI `10.5281/zenodo.6620869`, CC BY 4.0. The v1 matrix has shape `(1000, 2864)`, dtype `float32` and SHA-256 `26f3646b59f85e798884e120c97bfed95dba195278598fdeb210f960221f2a6f`.
- **E5 v2 — CIFAR-10 CNN-small, second cohort:** the same Zenodo record and CNN-small family, but hash-disjoint checkpoint identities. The retained matrix has shape `(1279, 2864)`, dtype `float32` and SHA-256 `4a74da87bdc61630b7febfe0b37ca8b56acee6eed6a36186d395abd099bb906b`. The source archive SHA-256, filtering note and split are recorded above and in `manifests/e5/cifar10_hyprand_v2/`.

Appendix A of the report gives the acquisition/extraction commands, required directory structure, exact experiment runners and local output locations.

## 6. Frozen TEST and local-only artifacts

The E1/E2/E4/E5 held-out evaluations have already been performed under their recorded protocols. Do not reopen, rerun, retune thresholds on, or use these TEST sets for new model selection. The E5 gamma 1/2/5 sweep is restricted to VALIDATION and must remain labelled exploratory.

The following remain local and are not independently reconstructible from Git alone: original archives/checkpoints and extracted matrices; derived datasets; full per-checkpoint/per-fit scores and predictions for E4/E5; detector bundles, caches and some run ledgers/configuration; intermediate training outputs and logs.

These omissions limit full independent reconstruction; they do not change the reported aggregate results. The exact public/local boundary and its implications are detailed in the report.

## 7. Final report PDF

report/final_report.md is the canonical editable source. The submitted PDF is Beyond_the_X-Ray_final_report.pdf. With Pandoc, XeLaTeX, Inkscape and the required fonts installed, regenerate it with:

    PDF_TMP=$HOME/Beyond_the-X-Ray_final_report.pdf
    bash scripts/export_report_pdf.sh "$PDF_TMP"
    cp "$PDF_TMP" ./Beyond_the_X-Ray_final_report.pdf

Inspect the regenerated PDF before committing it. The PDF must correspond to the current Markdown report.