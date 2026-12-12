# Beyond the X-Ray

**Detecting steganographic modifications in neural-network weights**  
Machine Learning Security project by Riccardo D'Annibale and Fabrizio Giuseppe Mazzilli.

This is an empirical study of a few-shot steganalysis detector inspired by Model X-Ray. It evaluates how detector response changes across specific modifications of neural-network weights. It proposes neither a new detector nor a new embedding algorithm. The experiments use inert synthetic payloads only; no malware is embedded or executed.

## Experiments

- **E1 — X-LSB baseline:** in-distribution reference on the GHRP/STL10 checkpoint collection.
- **E1 payload-correlation pilot (`e1_paired`, exploratory TRAIN-only):** completed on 8 December 2026 (40 fits; X=8/23; five repeats). It showed a strong response to exactly aligned sequences, while the upstream-like `batch_A` comparison remained near chance. This is an exploratory pilot; official E1 metrics are unchanged. See `results/e1/payload_correlation_pilot_20261208/`.
- **E1 support-design ablation (`paper_distinct`, exploratory TRAIN-only):** completed on 9 December 2026 (360 fits; X=8/16/23; 30 repeats across four training policies). At X=8, an `aligned_A`-trained centroid detector obtains mean per-fit AUROC 0.9995 on `aligned_A`, 0.7093 on `aligned_B`, and 0.5486 on `independent_permuted`. The two primary paired contrasts are +0.290 [0.252, 0.327] and +0.451 [0.435, 0.466]. The secondary `batch_A` versus `independent_permuted` contrast is +0.0187 [0.0095, 0.0285], between two near-chance conditions. The ablation uses three distinct benign and three distinct stego support identities; it is not a 30-repeat paired comparison against the earlier `e1_paired` pilot. The original E1 discrepancy at X=8/16 therefore remains unresolved. Official E1 metrics and frozen splits are unchanged. See `results/e1/payload_correlation_paper_distinct_20261209/`.
- **E2 — spread-spectrum transfer:** project-specific keyed orthogonal encoder; not the original MaleficNet implementation.
- **E3 — matched controls:** retrospective analysis of paired benign/stego conditions; not a new independent holdout.
- **E4 — QIM/AWGN:** the frozen v1 protocol evaluates detector, decoder and host function. Supplementary TRAIN-only runs show moderate detection for one high-repetition shared-layout configuration and no consistent noise-aware benefit. The published multi-fit comparison does not isolate layout scope (gamma, repetition count and fit count also differ); a controlled one-fit screen exists but is not confirmatory.
- **E5 — CIFAR-10 collections:** QIM and controls on two hash-disjoint CNN-small cohorts from the same CIFAR-10 Model Zoo record. E5 v1 includes a validation-only high-gamma exploration; E5 v2 adds a 1,279-identity hyperparameter-random cohort with 193 TEST identities and ten fits per detector. E5 v2 reports near-chance QIM AUROC, but its recorded TRAIN reference RMS (19.2084) is about 173.5 times the E5 v1 value (0.1107), with very large relative-L2 perturbations. Treat v2 as a separate high-distortion stress test, not as a low-distortion replication of v1; the source of the scale difference remains unresolved.

## Dataset sources and provenance

- **E1/E2 — GHRP/STL10:** checkpoints from the GHRP Small CNN Zoo, Zenodo [record 6631784](https://zenodo.org/records/6631784). E1 uses the uniform-seed collection as its reference; E2 reuses the E1 source split.
- **E4 — QIM/AWGN:** a separate pool of **5,119 source identities** is derived from the fixed-seed and random-seed STL10 pools in the same Zenodo record. The preparation script excludes E1 identity/hash overlaps and duplicate checkpoint hashes. The derived `weights.npy` SHA-256 is `1e3b24093286d85715e3a2377639e33444d7ad5c9b8449f82ecac4d02b1fb4b0`; the E4 source-manifest SHA-256 is `e6802239d48564654464768ca33af31001de08efb4f63b8d79bba2946fba83b8`. The full row-level E4 source manifest remains local, so its public hash documents integrity but does not enable independent reconstruction of every source identity.
- **E5 — CIFAR-10:** CNN-small checkpoints from Zenodo [record 6620869](https://zenodo.org/records/6620869), DOI `10.5281/zenodo.6620869`, CC BY 4.0. E5 v2 uses a hash-disjoint hyperparameter-random cohort from the same record; this is a distinct cohort, not an independent source.

Acquisition commands, extraction rules, checksums and public/local artifact boundaries are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Dataset licences are those declared by their original records and are distinct from the project-code licence.
## Main findings and limits

1. The detector recognizes the strongest tested X-LSB condition (X=23), but this performance does not transfer to the project's spread-spectrum implementation.
2. Payload recovery and detector recognition are distinct properties.
3. In the E5 validation-only high-gamma comparison, QIM gamma=5 and X-LSB X=23 have similar mean relative L2 distortion (0.3074 and 0.3117), while detector A AUROC is approximately 0.507 and 0.790. This suggests perturbation structure matters beyond magnitude alone, but is not an independent held-out confirmation.
4. A detector-level E2 follow-up matches per-checkpoint relative L2 across 300 evaluation identities from TRAIN and ten fit repeats. For an X-LSB-trained detector, matched-L2 spread-spectrum lowers AUROC by 0.268 (centroid) and 0.457 (1-NN); two-level bootstrap intervals exclude zero. The run is TRAIN-only and payload redundancy remains unmatched. See [published aggregate results](results/e2/matched_l2_detector_train_only_v1/README.md).

5. In E5 v2 (193 TEST identities, ten fits per detector), QIM AUROC at `gamma=0.10`, `eta=0` is 0.487–0.520 across A/B/C and centroid/1-NN; TPR at nominal 5% FPR is about 5–6%. However, the recorded `reference_rms_train_only` is 19.2084, versus 0.1107 in E5 v1 (about 173.5×); v2 therefore tests a very different and much higher perturbation scale, not a comparable low-distortion replication. X-LSB X=23 is only a moderate positive control for detector A (AUROC 0.663/0.687); B/C do not detect it reliably. The cache-only recovery and its provenance are published under `results/e5/heldout_test_v2/`.
6. E5 v2 payload recovery is exact for `gamma=0.10` through `eta=0.01` and for `gamma=0.20` through `eta=0.02`, but the reported mean relative-L2 ratios are 8.2888 and 16.5804 (about 829% and 1,658%). These are very large weight perturbations; E5 v2 does not measure host-model accuracy or utility.
7. In E4's supplementary shared-layout QIM diagnostic (gamma 0.52, 179 repetitions, five fits), QIM reaches AUROC 0.648 centroid and 0.625 1-NN with 25.86% mean relative L2. A paired bootstrap gives QIM-minus-X-LSB differences of -0.111 [-0.196, -0.039] for centroid and -0.046 [-0.116, +0.022] for 1-NN. This is a moderate positive control for the complete high-redundancy configuration, not evidence that layout scope alone caused the result or that the frozen E4 v1 QIM is detectable. The separate controlled layout screen uses one fit per condition and is not confirmatory. The paired clean/noise-aware follow-up finds no C advantage.
8. A post-freeze Model X-Ray follow-up on one benign/MaleficNet DenseNet121 pair completed 40 detector fits at X=1,2,3,23. At X=23, E1 validation AUROC is 0.883 (centroid) / 0.802 (1-NN), but the target pair is not separated in any fit; at X=1–3, validation AUROC is near chance. This is a single-pair diagnostic with a CNN-small-to-DenseNet121 architecture shift, not a population generalization estimate. See [the aggregate diagnostic](results/maleficnet_pair_diagnostic_v1/README.md).

A separate upstream MaleficNet smoke test was completed on one DenseNet121 with an inert 256-byte payload and exact byte-level recovery. The subsequent post-freeze Model X-Ray diagnostic (40 detector fits) did not separate that single benign/MaleficNet pair, even though the X=23 E1 validation control remained discriminative; this is a one-pair CNN-small-to-DenseNet121 case study, not a population OOD estimate. The E1 payload pilot shows a strong response to exact checkpoint-aligned sequences, but the upstream-like batch-stream comparison is near chance at X=8. It therefore does not resolve the E1 X=8/16 discrepancy or establish that the paper's payload policy is its cause. See [the detailed report](report/final_report.md), [the diagnostic protocol](docs/PAYLOAD_CORRELATION_EXPERIMENT.md) and [the MaleficNet pair audit](docs/MaleficNet_pair_diagnostic.md).

We do not claim universal undetectability of QIM or spread-spectrum, general preservation of host utility, superiority over other steganalysis systems, or invention of QIM/Model X-Ray.

## Repository map

- **report/** — complete scientific report and figures; the Markdown report is the canonical source.
- **presentation/** — LaTeX Beamer source and build instructions for the oral presentation.
- **scripts/e1, e3, e4, e5/** — experiment-specific helpers and runners.
- **scripts/** root — shared tools and historical E1/E2 entry points whose paths and hashes are frozen. See scripts/e2/INDEX.md.
- **manifests/** — frozen protocols, splits and support selections.
- **results/** — published aggregate results and figures. E1 payload-correlation pilot and `paper_distinct` support-design ablation are in `results/e1/`; E2 detector-level matched-L2 follow-up aggregates are in `results/e2/matched_l2_detector_train_only_v1/`; supplementary E4 TRAIN-only diagnostic aggregates are in `results/e4/train_only_diagnostics_v2/`; the E5 v2 cached-test recovery aggregates and per-fit metrics are in `results/e5/heldout_test_v2/`.
- **tests/** — automated checks grouped by experiment.
- **docs/** — frozen protocol records and technical specifications.
- **configs/** and **external/ModelXRay/** — reference dependency lock and pinned upstream submodule.

Some E1/E2 scripts and result directories retain historical names because integrity gates and verifiers refer to their exact paths. Do not move or rename them as a cosmetic cleanup.

## Reproducibility

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for a clean clone, environment setup, verification commands, dataset hashes, experiment map and limitations of the public artifacts.

Quick setup on the reference platform (Ubuntu 24.04, Python 3.11.17):

    git clone --recurse-submodules https://github.com/riccardodannibale/PROGETTO-MACHINE-LEARNING-SECURITY.git
    cd PROGETTO-MACHINE-LEARNING-SECURITY
    bash scripts/setup_linux.sh
    bash scripts/check_setup.sh

The setup check verifies the pinned submodule, imports, dependencies, published E2/E3 aggregate tables and automated tests. It does not retrain the experiments or reconstruct all metrics from raw per-checkpoint predictions.

## Final report, citation and licence

Read [the full report](report/final_report.md) for the methodology, detailed results, related work, interpretation and limitations. The root PDF [Beyond_the_X-Ray_final_report.pdf](Beyond_the_X-Ray_final_report.pdf) must be regenerated from the current Markdown source before submission using `scripts/export_report_pdf.sh`; the source was updated on 12 December 2026. The Beamer source and build instructions are in `presentation/`. Citation metadata is in [CITATION.cff](CITATION.cff); see [LICENSE](LICENSE) for the project-code licence. Third-party components and datasets retain their own licences.
