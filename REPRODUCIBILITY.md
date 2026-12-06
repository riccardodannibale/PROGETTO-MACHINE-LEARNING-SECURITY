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
| E3 — matched controls | scripts/e3/ | Retrospective paired analysis of E2 outputs | results/e3_final/ |
| E4 — QIM/AWGN | scripts/e4/ | manifests/e4/ and docs/e4/ | results/e4/, including heldout_test_v1/ |
| E5 — CIFAR-10 QIM | scripts/e5/ | manifests/e5/cifar10_seed_v1/ | results/e5/validation_v1/, heldout_test_v1/ and exploratory_validation_gamma_1_2_5/ |

The E5 high-gamma sweep is validation-only and exploratory. It reuses existing fits, does not retrain or recalibrate, and is not an independent held-out test.

## 4. Historical paths and protocol integrity

Do not move or rename the E1/E2 entry points that remain directly in scripts/. Frozen E2 integrity gates check exact paths, hashes and historical Git provenance. Relocating them would require a new protocol version and new audits, not a cosmetic cleanup.

Likewise, results/test/, results/replicas/, results/e2_final/ and results/e3_final/ retain historical identifiers referenced by scripts, tests and provenance records. Code, manifests, results and tests are grouped by experiment where frozen paths permit it.

The E2 runner has a historical local branch-name guard. Its temporary local alias is described in Appendix A of the report; do not publish extra branches or bypass integrity gates.

## 5. Data sources and integrity

The source datasets and derived weight matrices are not stored in Git.

- **E1/E2 — GHRP/STL10 uniform-seed reference:** [Zenodo record 6631784](https://zenodo.org/records/6631784), archive `stl_small_seed.zip`. E1 uses 1,000 checkpoint identities; E2 reuses the E1 source split. The extracted matrix has shape `(1000, 2864)`, dtype `float32` and SHA-256 `5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad`.
- **E4 — GHRP/STL10 QIM source pool:** two separate source pools, `stl_small_hyp_fix` and `stl_small_hyp_rand`, from the same [Zenodo record 6631784](https://zenodo.org/records/6631784). `scripts/e4/prepare_e4_dataset.py` excludes E1 model-ID/checkpoint-hash overlaps and duplicate checkpoint hashes across pools, then creates a source-identity-disjoint split. The resulting matrix contains **5,119** identities and has shape `(5119, 2864)`, dtype `float32`, SHA-256 `1e3b24093286d85715e3a2377639e33444d7ad5c9b8449f82ecac4d02b1fb4b0`. The corresponding `e4_source_manifest.csv` SHA-256 is `e6802239d48564654464768ca33af31001de08efb4f63b8d79bba2946fba83b8`. The full row-level source manifest, original checkpoints and matrix remain local; therefore the hash provides an integrity fingerprint, not public row-by-row provenance. The source record's licence applies to the dataset; it is separate from the project-code licence.
- **E5 — CIFAR-10 CNN-small:** [Zenodo record 6620869](https://zenodo.org/records/6620869), DOI `10.5281/zenodo.6620869`, CC BY 4.0. The expected matrix shape is `(1000, 2864)`, dtype `float32` and SHA-256 `26f3646b59f85e798884e120c97bfed95dba195278598fdeb210f960221f2a6f`.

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