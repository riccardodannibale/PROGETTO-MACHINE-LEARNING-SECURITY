# E1 payload-correlation: paper_distinct support-design ablation

Execution date: 9 December 2026.

## Design and completion

- TRAIN-only follow-up; support design `paper_distinct`.
- Three distinct benign and three distinct stego support identities per fit.
- X anchors: 8, 16 and 23.
- 30 repeats per training policy.
- Four training policies and six evaluation policies.
- Centroid and 1-NN scoring.
- 360/360 detector fits completed.
- 144 aggregate AUROC rows.
- Three preregistered paired contrasts: two primary and one secondary,
  with 2,000 two-level bootstrap replicates each.

The run uses the existing E1 TRAIN population, partitioned into support
candidates, internal calibration and internal evaluation identities.
Official E1 VALIDATION/TEST and E4/E5 TEST were not indexed.

## Interpretation and scope

This is an ablation of the support-identity design. It is not a new
`e1_paired` run and is not a 30-repeat paired comparison between the two
support designs. The earlier `e1_paired` pilot has five repeats. Therefore,
the two runs must not be used to make a causal claim about the support
design or to assert that it explains the original E1 X=8/16 discrepancy.

Bootstrap intervals are pointwise and are not adjusted for multiple
comparisons. Other anchors, training modes and contrasts remain
descriptive/exploratory.

## Published files

- `summary_auroc.csv`: 144 aggregate AUROC rows.
- `paired_contrasts_bootstrap.csv`: the two primary and one secondary
  preregistered contrasts.
- `run_config.json`: run configuration.
- `RUN_COMPLETE.json`: completion and integrity metadata.
- `payload_A.bin`, `payload_B.bin`: inert synthetic payloads.
- `SHA256SUMS`: checksums of the published files.

Per-fit metrics, per-identity scores and the complete payload manifest
remain in the local run archive. The official E1 metrics and frozen
splits are unchanged.
