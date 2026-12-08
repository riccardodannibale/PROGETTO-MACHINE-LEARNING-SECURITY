# E1 payload-correlation pilot — exploratory TRAIN-only results

Execution date: 8 December 2026.

## Status

Exploratory pilot completed. This artifact records execution and
aggregate outputs; it does not claim that the payload-correlation
hypothesis has been confirmed or rejected.

## Experimental design

- Existing E1 TRAIN partition only.
- 600 TRAIN identities: 100 support candidates, 200 calibration,
  300 evaluation.
- Support design: e1_paired.
- X anchors: 8 and 23.
- Five repetitions per training policy.
- Four training policies: batch_A, aligned_A,
  independent_permuted, independent_random.
- Six evaluation policies.
- 40/40 detector fits completed.
- 2,000 paired-bootstrap replicates in finalization.

E1 VALIDATION/TEST and E4/E5 TEST were not indexed.

## Files

- summary_auroc.csv: aggregate AUROC summary.
- paired_contrasts_bootstrap.csv: paired bootstrap contrasts.
- run_config.json: run configuration and provenance.
- RUN_COMPLETE.json: completion marker.
- payload_A.bin and payload_B.bin: inert synthetic payloads.
- SHA256SUMS: checksums for the files above.

Per-fit metrics, per-identity scores and fit-level payload manifests
remain in the local run archive. The aggregate tables have been audited. They show strong sensitivity to exact aligned sequences, but only a small effect for the upstream-like batch-stream contrast at X=8. The pilot does not resolve the E1 X=8/16 discrepancy; see the interpretation in `report/final_report.md` and the protocol in `docs/PAYLOAD_CORRELATION_EXPERIMENT.md`.

The official E1 metrics and frozen splits are unchanged.
