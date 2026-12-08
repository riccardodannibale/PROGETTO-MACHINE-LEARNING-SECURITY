# Model X-Ray diagnostic on one MaleficNet DenseNet121 pair

## Scope and protocol

Completed on 8 December 2026 using one benign DenseNet121 checkpoint and its corresponding post-MaleficNet checkpoint from the project's original MaleficNet run. The state-dict ordered float32 tensor-layout check passed.

The diagnostic ran 40 few-shot detector fits: 10 repetitions at each X-LSB training anchor X=1, 2, 3 and 23. Each fit used three TRAIN identities from E1 as support; separate centroid and 1-NN thresholds were calibrated on the frozen 200-identity E1 VALIDATION split and applied unchanged to the two target checkpoints. Target weights were converted with the upstream Model X-Ray Grayscale-Fourpart representation at 50×50 and PIL bicubic resized to 100×100.

No E1 TEST weights were indexed. This follow-up does not modify the official E1/E2 metrics.

## Results

| Detector training anchor | Method | E1 validation AUROC | Mean target score delta (MaleficNet − benign) | Positive deltas | Correct paired decisions |
|---|---|---:|---:|---:|---:|
| X=1 | Centroid | 0.5001 | +5.59×10⁻¹⁰ | 5/10 | 0/10 |
| X=1 | 1-NN | 0.5002 | +1.86×10⁻¹⁰ | 4/10 | 0/10 |
| X=2 | Centroid | 0.5001 | +1.12×10⁻⁹ | 5/10 | 0/10 |
| X=2 | 1-NN | 0.5003 | −4.28×10⁻⁹ | 1/10 | 0/10 |
| X=3 | Centroid | 0.4988 | +1.12×10⁻⁹ | 3/10 | 0/10 |
| X=3 | 1-NN | 0.4995 | −9.31×10⁻¹⁰ | 4/10 | 0/10 |
| X=23 | Centroid | 0.8834 | −9.74×10⁻⁷ | 1/10 | 0/10 |
| X=23 | 1-NN | 0.8019 | −1.28×10⁻⁶ | 0/10 | 0/10 |

For every anchor/method, the benign and MaleficNet checkpoint flag counts are equal and there are zero jointly correct paired decisions (benign not flagged, MaleficNet flagged); consequently, the two checkpoints receive the same binary decision in every fit. At X=23 the E1 validation control is discriminative, but the target pair is not separated. At X=1–3 the E1 validation AUROCs are near chance, so those low-X detectors are not effective positive controls in this source collection.

## Interpretation limits

- There is only one benign and one MaleficNet target checkpoint. Repeated fits vary detector support selection and initialization, not the number of independent MaleficNet samples.
- No target AUROC, TPR or FPR is estimated or reported.
- The detector is trained on E1 small CNN/STL10 checkpoints (2,864 weights) and evaluated on DenseNet121. A negative result therefore combines an architecture/representation shift with the embedding-method difference; it does not isolate a MaleficNet-specific cause.
- This is not a reproduction of the complete Model X-Ray paper Experiment 2.5 and does not establish that Model X-Ray cannot detect MaleficNet generally.

## Artifact boundary

This repository publishes the aggregate summary only. The local `run_config.json`, `per_fit_pair_scores.csv`, checkpoints and full execution logs are retained outside the repository. The local completion marker reported 40/40 fits and 80 score rows. Its recorded SHA-256 values were:

- `summary.json`: `829dc13b9f5ccb6d7b77331c883756cb9ac2817a7545c4af61ce8d462ca581a3`
- `per_fit_pair_scores.csv`: `2acb84ffc4266fa14bf3d54ecda1ec41c98a6db810b3e14f5d75ef0a3ae70f99`

The SHA-256 values above refer to the original local run artifacts, not to this published transcription.
