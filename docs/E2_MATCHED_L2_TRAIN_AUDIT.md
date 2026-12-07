# E2 matched-L2 geometry audit — TRAIN-only

**Date:** 2026-12-06
**Status:** exploratory add-on, post-freeze; not part of the official E2 detector protocol.

## Objective

Characterize the geometry of the canonical X-LSB X=23 perturbation and the project-specific keyed spread-spectrum perturbation when their relative L2 norms are matched separately for each source checkpoint.

## Scope and method

- 20 deterministic checkpoint identities sampled from the frozen E1 TRAIN partition (seed 42, repeat 0).
- Canonical X-LSB X=23 perturbation reconstructed with the historical E1 helper and the upstream Model X-Ray pipeline.
- For each identity, spread alpha set to that identity's measured X-LSB relative L2.
- Spread payload: 16 inert synthetic bits, seed 42, repeat 0.
- No detector training or evaluation.
- No validation or test vectors accessed.
- No host-utility evaluation.
- Payload capacity is not matched.

## Results

| Measure | Result |
|---|---:|
| TRAIN identities | 20 |
| Mean X-LSB relative L2 | 0.312615298998 |
| Mean matched spread relative L2 | 0.312615298893 |
| Mean absolute relative-L2 gap | 4.770704054e-10 |
| Maximum absolute relative-L2 gap | 1.353346379e-09 |
| Mean perturbation-delta cosine similarity | -0.008466359 |
| Spread exact payload recovery | 20/20 |
| Spread mean BER | 0 |

The near-zero mean cosine indicates low average alignment of the two perturbation directions within this sample. It does not establish general orthogonality or a causal detector effect.

## Interpretation limits

This audit establishes per-identity matching of relative L2 magnitude for the 20 TRAIN identities. It does not test whether a detector distinguishes the two perturbation families at matched magnitude. Payload capacity remains unmatched: X-LSB modifies bit positions across the weight values, whereas spread carries 16 synthetic bits. The official E2 AUROC results and frozen protocol are unchanged. Existing held-out TEST sets must not be reopened for follow-up tuning or evaluation.

A detector-level matched-intensity study would require a separately approved protocol, capacity-aware controls and a new independent holdout.

## Artifacts

- `results/e2_matched_l2_train/matched_l2_per_model.csv`: per-identity geometry and recovery measures.
- `results/e2_matched_l2_train/matched_l2_summary.json`: compact summary.
- `results/e2_matched_l2_train/matched_l2_config.json`: seeds, identities, code/data hashes and scope metadata.
- `results/e2_matched_l2_train/inputs/`: copied G2 smoke and intensity-audit inputs.
- `results/e2_matched_l2_train/SHA256SUMS`: checksums of the published inputs and outputs.
- `scripts/e2_matched_l2_train_analysis.py`: analysis implementation.

The frozen source document `docs/E2_PROTOCOL_FROZEN.md` and historical E1/E2 runners are not modified by this add-on.
