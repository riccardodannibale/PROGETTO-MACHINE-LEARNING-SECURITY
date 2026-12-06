# Beyond the X-Ray

**Detecting steganographic modifications in neural-network weights**  
Machine Learning Security project by Riccardo D'Annibale and Fabrizio Giuseppe Mazzilli.

This is an empirical study of a few-shot steganalysis detector inspired by Model X-Ray. It evaluates how detector response changes across specific modifications of neural-network weights. It proposes neither a new detector nor a new embedding algorithm. The experiments use inert synthetic payloads only; no malware is embedded or executed.

## Experiments

- **E1 — X-LSB baseline:** in-distribution reference on the GHRP/STL10 checkpoint collection.
- **E2 — spread-spectrum transfer:** project-specific keyed orthogonal encoder; not the original MaleficNet implementation.
- **E3 — matched controls:** retrospective analysis of paired benign/stego conditions; not a new independent holdout.
- **E4 — QIM/AWGN:** scalar-dithered QIM, noise, payload decoding and a limited host-function audit. The B/C detector and noise-aware-remediation comparison is inconclusive because the detectors are near chance on clean validation and no effective positive control was established.
- **E5 — CIFAR-10 collection:** QIM and controls on a separate CNN-small checkpoint collection. The high-gamma comparison is exploratory and validation-only.

## Main findings and limits

1. The detector recognizes the strongest tested X-LSB condition (X=23), but this performance does not transfer to the project's spread-spectrum implementation.
2. Payload recovery and detector recognition are distinct properties.
3. In the E5 validation-only high-gamma comparison, QIM gamma=5 and X-LSB X=23 have similar mean relative L2 distortion (0.3074 and 0.3117), while detector A AUROC is approximately 0.507 and 0.790. This suggests perturbation structure matters beyond magnitude alone, but is not an independent held-out confirmation.

We do not claim universal undetectability of QIM or spread-spectrum, general preservation of host utility, superiority over other steganalysis systems, or invention of QIM/Model X-Ray.

## Repository map

- **report/** — complete scientific report and figures; the Markdown report is the canonical source.
- **scripts/e1, e3, e4, e5/** — experiment-specific helpers and runners.
- **scripts/** root — shared tools and historical E1/E2 entry points whose paths and hashes are frozen. See scripts/e2/INDEX.md.
- **manifests/** — frozen protocols, splits and support selections.
- **results/** — published aggregate results and figures.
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

Read [the full report](report/final_report.md) for the methodology, detailed results, related work, interpretation and limitations. The submitted PDF is [Beyond_the_X-Ray_final_report.pdf](Beyond_the_X-Ray_final_report.pdf). Citation metadata is in [CITATION.cff](CITATION.cff); see [LICENSE](LICENSE) for the project-code licence. Third-party components and datasets retain their own licences.