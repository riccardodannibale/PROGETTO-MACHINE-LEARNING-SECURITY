# E4 Detector B/C — Training Runner

Runner: \`scripts/e4/run_detectors_bc_qim.py\`

## Scope

This runner trains and exports the ten paired fits for Detector B (QIM, clean support) and Detector C (QIM, noise-aware support). It consumes only E4 TRAIN and VALIDATION. It does not evaluate the detector on E4 TEST and does not contain a test-split loading path.

The frozen sources of truth remain:
- \`manifests/e4/e4_protocol_final.json\`
- \`manifests/e4/e4_execution_addendum_v1.json\`
- \`manifests/e4/e4_support_selection_v1.csv\`

## Training contract

For each repeat \(r \in \{0,\ldots,9\}\):
- B and C use the same three E4 TRAIN checkpoint identities and the same fit seed \(2026 + 1000r\).
- B uses eta \([0,0,0]\).
- C uses the frozen, repeat-specific permutation of \([0,0.0025,0.005]\).
- Each identity expands to an interleaved benign/stego pair. The six GF tensors have labels \([0,1,0,1,0,1]\).
- The same post-embedding AWGN realization is applied to benign and stego weights for a given identity and eta.
- The upstream \`train_fsl\` / \`osl_siamese_cnn\` implementation is used with mode \`ub\`, 100 maximum epochs, batch size 16, learning rate \(6\times10^{-5}\), L2 distance, dropout 0.5, 10 triplets per class and the frozen training-loss callback interval [0.1, 0.4].
- Python, NumPy and TensorFlow are seeded with the paired fit seed before each fit.

The upstream \`train_fsl\` implementation adapts its input normalization using only the six support images. Its internal triplets use the support set as the few-shot training/validation source; the separate E4 validation split is not used for gradient updates.

## Validation and thresholds

The shared E4 validation datasets are constructed once for eta 0 and eta 0.005. For every fit and scoring method:
- thresholds are calibrated using only eta=0;
- thresholds maximize validation TPR subject to empirical FPR <= 1% or <= 5%;
- decisions use strict \`score > threshold\`;
- among equal-TPR candidates the largest threshold is retained;
- the same clean-calibrated thresholds are reused unchanged at eta=0.005.

Both centroid and 1-nearest-neighbor score margins are saved. A larger score means more likely stego.

## Artifacts

Default output:
\`$HOME/mlsec-local/runs/e4/detectors_bc_qim_v1/\`

For each detector/repeat:
\`\`\`text
detector_B/fit_00/
  embedding_backbone.keras
  embedding_backbone.weights.h5
  normalization_params.npz
  normalization_params.json
  support_artifacts.npz
  support_manifest.csv
  validation_thresholds.json
  validation_predictions.csv
  training_history.json
  fit_config.json
\`\`\`

Fit exports are staged in a temporary sibling directory. The final \`fit_NN\` directory appears only after all artifacts have been written and live-versus-exported embeddings and scores agree. The runner also records code, upstream, data and frozen-manifest hashes in \`run_config.json\`. A resume skips complete fits and refuses partial fit directories or a mismatched run configuration.

A validation summary is regenerated from all completed fit artifacts after each fit and saved as \`detectors_bc_validation_summary.csv\`.

## Checks before official training

First run the synthetic smoke test. It trains two short (2-epoch) models on generated arrays only, checks artifact export/reload and verifies threshold reuse. It does not load the E4 dataset:

\`\`\`bash
python tests/test_e4_bc_training_runner.py
\`\`\`

Then run the full 10x2 official fits only after the A/B/C runners and evaluation protocol have been reviewed together:

\`\`\`bash
python scripts/e4/run_detectors_bc_qim.py
\`\`\`

Optional partial execution flags are intended for controlled recovery/debugging, not for changing the frozen protocol:

\`\`\`bash
python scripts/e4/run_detectors_bc_qim.py --only-repeat 0
python scripts/e4/run_detectors_bc_qim.py --detectors B
\`\`\`

The instruction above describes the gate that applied before the held-out evaluation. All 30 A/B/C fits were exported, validation thresholds and manifests were frozen, and the dedicated evaluator passed its dry-run before the TEST split was opened on 30 November 2026. The held-out evaluation is complete; see [E4 TEST evaluation](E4_TEST_EVALUATION.md) and the [published aggregate results](../../results/e4/heldout_test_v1/README.md). Do not rerun the write-once evaluator against the same output directory.
