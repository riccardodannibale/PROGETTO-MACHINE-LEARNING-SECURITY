# E5 v2 held-out TEST recovery artifacts

This folder contains compact and per-fit results for the E5 v2 hyperparameter-random CIFAR-10 cohort.

- `test_summary.csv`: aggregate metrics (396 rows).
- `test_per_fit.csv`: metrics from each of the 30 detector fits (3,960 rows).
- `test_payload_recovery_summary.csv`: TEST payload BER, exact recovery and relative-L2 summary.
- `RECOVERY_COMPLETE.json`: recovery provenance and hashes.
- `recovery_config.json`: fingerprint of the frozen protocol, TEST caches and validation-threshold artifacts.
- `source_run_config.json`: original run configuration snapshot; `test_rows_loaded` and `test_vectors_accessed` are start-time fields, not a statement that TEST remained sealed.
- `TEST_UNBLINDING_STARTED.json`: original write-once marker showing that the source TEST had already been opened.

The original evaluation was interrupted after TEST caches/payload metrics were materialized. Detector scoring was recovered from those existing caches, exported fits and unchanged VALIDATION thresholds. No second source-weight access, cache regeneration, detector retraining, threshold change, or edit to original markers occurred. This is not a second independent test unblinding.

The 68 MB per-checkpoint score/prediction file and all raw caches/checkpoints remain in the local run directory and are not versioned here. The recovery script is `scripts/e5/recover_e5_hyprand_v2_test.py`.
