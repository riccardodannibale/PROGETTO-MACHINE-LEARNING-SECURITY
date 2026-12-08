# E2 detector-level matched-L2 follow-up (TRAIN-only)

This is a post-freeze exploratory follow-up. It is not part of the frozen official E2 TEST metrics and does not replace them.

## Design

- Source population: the 600 identities in the original E1/E2 TRAIN split only.
- Partition: 200 identities in the support pool, 100 disjoint identities for calibration and 300 disjoint identities for evaluation.
- Fits: 10 repeats. Each fit uses three support identities; XLSB and SPREAD_MATCHED detectors are trained separately with paired seeds.
- Evaluation families: X-LSB X=23, per-checkpoint matched-L2 spread-spectrum, plus fixed-alpha spread-spectrum at alpha=0.24 and alpha=0.16.
- Payload: same nominal 16-bit message per checkpoint identity. Per-checkpoint relative-L2 is matched to X-LSB, within the runner tolerance.
- Validation and TEST vectors are not indexed. The evaluation identities are held out from support/calibration but belong to the TRAIN partition; this is therefore an internal TRAIN-only evaluation, not an external holdout.
- Bootstrap: 1,000 two-level paired resamples of checkpoint identities and fit repeats, preserving benign/stego pairs.

## Main result

For the detector trained on X-LSB, matched-L2 spread-spectrum minus X-LSB AUROC is:

| Scoring | Mean paired difference | 95% bootstrap interval |
|---|---:|---:|
| Centroid | -0.267568 | [-0.401676, -0.139525] |
| 1-NN | -0.456663 | [-0.519487, -0.368128] |

For the detector trained on matched-L2 spread-spectrum, the corresponding differences are -0.007244 [-0.158335, 0.151195] for centroid and +0.028026 [-0.121887, 0.198698] for 1-NN. These intervals include zero; importantly, the spread-trained detector's absolute AUROC on its own matched-L2 condition remains modest (about 0.553 centroid and 0.545 1-NN).

The result strengthens the evidence that the X-LSB detector's transfer loss is not explained by relative-L2 magnitude alone. It does not isolate perturbation geometry from payload redundancy: X-LSB repeats the 16-bit message 4,117 times, whereas the spread encoder distributes it over 16 orthogonal codes. It also does not establish a general claim about all spread-spectrum methods.

## Public artifacts and limitations

- `summary.csv`: aggregate metrics by training family, evaluation family and scoring method.
- `primary_paired_auroc_bootstrap_ci.csv`: paired bootstrap intervals for the primary matched-L2 contrasts.
- The run configuration, per-fit metrics, per-identity benign/stego scores and coding audit remain in the local run directory `$HOME/mlsec-local/runs/e2/matched_l2_internal_repeat10_seed20261208/`; the public CSVs are aggregate transcriptions of the completed finalizer output supplied for this submission.
- No validation/test vectors were read; no official E2 TEST result or threshold was modified.

Reproduce the summary from the local run with:

```bash
PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
OUT="$HOME/mlsec-local/runs/e2/matched_l2_internal_repeat10_seed20261208"
"$PY" scripts/finalize_e2_matched_l2_internal.py --out-dir "$OUT" --bootstrap 1000
```
