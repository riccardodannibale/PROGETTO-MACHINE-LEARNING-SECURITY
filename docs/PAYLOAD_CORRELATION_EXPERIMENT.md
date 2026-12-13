# Payload-correlation experiment: preregistered exploratory protocol

## Research question

Does the Model X-Ray few-shot detector recognize a general X-LSB embedding structure, or does it rely on sequence-specific / cross-checkpoint regularities induced by reusing one payload stream?

This experiment isolates three factors that were confounded in the original comparison:

1. payload byte histogram;
2. payload byte order (content sequence);
3. assignment policy across checkpoints (batch stream, same aligned prefix, or independent permutation).

It uses synthetic inert payloads only. It does not contain malware or executable code.

## Important scope correction: synthetic batch stream versus original payload

The existing `batch_A` / `batch_B` detector experiment uses a deliberately constructed 69-block (24,702-byte) synthetic stream. It reproduces the upstream mechanics of tiling/truncating one file and assigning consecutive byte segments to batch rows, but it does **not** reproduce the unknown length or contents of the malware payload used for the paper's reported result. The exact payload length matters: Model X-Ray repeats the whole file only when it is shorter than the total bytes requested by a batch; otherwise it truncates to the requested prefix. Row boundaries then fall at successive multiples of `X * 358` bytes. A different file length can therefore change which sequence each support/evaluation checkpoint receives.

Before interpreting `batch_A` as evidence about the paper's original data-generation path, run [`scripts/e1/audit_e1_upstream_payload_semantics.py`](../scripts/e1/audit_e1_upstream_payload_semantics.py). It invokes the pinned upstream `MalBytes.get_bytes()` implementation and reports segment hashes for batch sizes 3, 200 and 300 across synthetic payload lengths (or a locally supplied original payload file). It does not load model weights or train a detector. This audit establishes the exact segmentation effect; it does not by itself resolve the detector-performance discrepancy.

## Why this protocol is needed

The upstream x_lsb_attack does not simply copy one payload from offset zero into every row of a batch. It requests enough bytes for the entire batch, tiles the configured payload to that length, reshapes the stream into one consecutive segment per row, then writes each segment into the corresponding checkpoint. For a batch of three checkpoints, rows therefore receive consecutive portions of one repeated stream.

The project E1 runner instead embeds each checkpoint separately with a deterministic payload keyed by checkpoint identity. These are different embedding policies. See the pinned upstream implementation:

- [Model X-Ray embedding_procs.py](https://github.com/danigil/ModelXRay/blob/rev/model_xray/procedures/embedding_procs.py)
- [Model X-Ray Experiment 1](https://github.com/danigil/ModelXRay/blob/rev/scripts/experiments/run_exp1_scz_oml.py)

## Payload construction

A deterministic 358-byte inert base payload A is generated. Payload B is a permutation of exactly the same 358 bytes. Therefore A and B have exactly the same byte histogram and bit counts; only their byte order differs.

The value 358 is chosen deliberately: the X-LSB capacities for the 2,864-parameter E1 host are exactly 8, 16 and 23 blocks of 358 bytes at X=8, X=16 and X=23 respectively. This makes the byte histogram of every effective per-checkpoint payload segment exactly match across the controlled conditions, with no partial final block.

The runner defines two shared-stream policies. For batch_A / batch_B, it constructs a 69-block stream (24,702 bytes). Every block is a deterministic permutation of the exact 358-byte base payload. The upstream batch implementation assigns consecutive blocks to each checkpoint. At the three X anchors, each checkpoint receives exactly 8, 16 or 23 complete blocks. Consequently, every checkpoint segment has exactly the same byte histogram, although the sequence and block order differ between checkpoints. During large calibration/evaluation batches, the upstream function tiles this stream; segment boundaries remain aligned to 358-byte blocks.

For aligned_A / aligned_B, each checkpoint is embedded individually from offset zero of the same 358-byte payload, repeated to capacity. All checkpoints therefore receive the same sequence. For independent_permuted, each checkpoint receives a distinct deterministic permutation of A, repeated to capacity. Every checkpoint has exactly the same byte histogram as the shared conditions, but no common byte sequence. This is the primary controlled contrast for cross-checkpoint correlation.

The independent_random policy reproduces the historical project E1 policy: a separate deterministic pseudo-random payload is generated per checkpoint. It is an ecological comparison to the old E1 result, but not part of the exact-marginal primary contrast.

The payload files are inert random bytes, not malware. The batch stream is a controlled synthetic stream engineered to match effective byte histograms exactly; it reproduces the upstream batch segmentation mechanics, not the contents or length of the paper's malware file.
## Dataset and split discipline

The runner uses only rows assigned to E1's existing TRAIN partition. It does not index E1 VALIDATION or TEST weights and has no option to open them.

The 600 TRAIN identities are partitioned deterministically and disjointly into:

- 100 candidate support identities;
- 200 internal calibration identities;
- 300 internal evaluation identities.

The primary run uses support_design=e1_paired: each fit samples three candidate identities and uses each host in both its benign and stego form. This preserves the support construction of the project's existing E1 runner, so the payload policy is the primary changed factor. An optional support_design=paper_distinct ablation samples six distinct identities (three benign and three stego), matching the 3+3 identity structure in the upstream Experiment 1 runner. The support design is recorded in run_config.json and must not be changed within a paired comparison.

The calibration/evaluation pools are reused across paired conditions. These are internal TRAIN-only holdouts, not new external data and not a replacement for the already-opened official E1 TEST.

## Paired detector design

For every X anchor and repeat, the same support identities, fit seed, calibration identities and evaluation identities are used across training policies. In e1_paired the same three hosts supply both benign and stego support examples; in paper_distinct the six support hosts are disjoint.

Default training policies:

- batch_A: controlled 69-block synthetic shared stream; upstream batch segmentation mechanics are reproduced, but the original malware-file length/content are not;
- aligned_A: same payload sequence aligned at offset zero in every checkpoint;
- independent_permuted: unique per-checkpoint permutation with exactly matched byte histogram;
- independent_random: the historical E1 per-checkpoint PRNG policy.

Each trained detector is scored on all evaluation policies:

- batch_A, batch_B;
- aligned_A, aligned_B;
- independent_permuted;
- independent_random.

Calibration thresholds are estimated separately on the internal calibration identities for each evaluation policy and scoring method. AUROC is the primary metric because it does not depend on the selected threshold. AUPRC, accuracy, TPR/FPR and centroid/1-NN are secondary.

The runner writes configuration and payload manifests, per-fit metrics and per-identity scores. Inference comparisons are paired by fit and source identity. The finalizer reports paired AUROC differences with a two-level bootstrap: resample detector fits and source identities as paired clusters, using the same identity resample for benign and stego versions. The intervals are pointwise (not multiplicity-adjusted), so the primary contrasts are fixed in advance: at X=8, centroid, aligned_A-trained detector, compare aligned_A vs aligned_B (payload sequence content, at exactly matched byte histogram) and aligned_A vs independent_permuted (cross-checkpoint sequence sharing versus independent permutations). The batch_A-trained comparison against independent_permuted is a secondary test of upstream batch-stream segmentation. Other anchors, training modes and contrasts are exploratory.

## X anchors and run stages

- Initial sanity pilot: X=8 and X=23, 5 repeats.
- Extended pilot, conditional on passing the sanity checks: X=8 and X=23, 10 repeats.
- Support-design ablation (completed 9 December 2026): X=8, X=16 and X=23, 30 repeats using `paper_distinct`.

X=8 is the primary discrepancy anchor; X=23 is the existing positive-control anchor. X=16 is a secondary discrepancy anchor.

Both payload-correlation runs are exploratory and TRAIN-only. The first-stage pilot uses `e1_paired`, preserving the project's original E1 support construction. A separate `paper_distinct` support-design ablation was completed on 9 December 2026 with 30 repeats at X=8/16/23. It matches the upstream 3+3 support-identity structure, but it is not a 30-repeat paired comparison against `e1_paired`: the earlier `e1_paired` pilot has five repeats. The two runs therefore do not isolate the causal effect of support design. Do not select or alter payload policies after looking at official E1 VALIDATION/TEST. Do not reopen E1 TEST, E4 TEST or E5 TEST.


## Recorded support-design ablation (`paper_distinct`, 9 December 2026)

The separate ablation completed **360/360 fits** using the existing E1 TRAIN partition:

- Support design: `paper_distinct`, with three distinct benign and three distinct stego support identities per fit.
- X anchors: 8, 16 and 23.
- 30 repeats for each of four training policies: `batch_A`, `aligned_A`, `independent_permuted` and `independent_random`.
- Six evaluation policies and two scoring methods (centroid and 1-NN).
- 144 aggregate AUROC rows.
- The two primary and one secondary preregistered contrasts were finalized with 2,000 two-level bootstrap replicates each.

The run uses the 600 E1 TRAIN identities, partitioned into 100 support candidates, 200 internal calibration identities and 300 internal evaluation identities. Official E1 VALIDATION/TEST and E4/E5 TEST were not indexed.

At X=8, for the centroid detector trained on `aligned_A`, mean per-fit AUROC is 0.9995 ± 0.0013 on `aligned_A`, 0.7093 ± 0.1043 on `aligned_B` and 0.5486 ± 0.0200 on `independent_permuted`.

| Preregistered contrast at X=8 | Delta AUROC | Pointwise two-level bootstrap 95% CI |
|---|---:|---:|
| `aligned_A - aligned_B` (primary) | +0.2902 | [0.2519; 0.3272] |
| `aligned_A - independent_permuted` (primary) | +0.4510 | [0.4347; 0.4663] |
| `batch_A - independent_permuted` (secondary; `batch_A`-trained detector) | +0.0187 | [0.0095; 0.0285] |

For the `batch_A`-trained detector, the corresponding X=8 mean per-fit AUROCs are 0.5287 ± 0.0305 on `batch_A` and 0.5101 ± 0.0228 on `independent_permuted`. The secondary contrast is small even though its pointwise interval excludes zero: both conditions remain close to chance.

At X=16, the `aligned_A`-trained detector obtains AUROC 1.000 on `aligned_A`, while `aligned_B` and `independent_permuted` are near chance (0.5213 and 0.5156). At X=23, the positive control remains strong: `aligned_A` evaluation is 1.000, `aligned_B` 0.8954 and `independent_permuted` 0.8297. The `batch_A`-trained detector also performs strongly on `batch_A` at X=23 (0.99997).

This result supports sensitivity to exactly aligned sequence structure under the controlled conditions. It does **not** show that the upstream-like shared batch stream explains the original E1 X=8/16 discrepancy: at X=8 its two compared conditions remain near chance. The discrepancy remains unresolved.

This is a support-design ablation, not a 30-repeat paired comparison against `e1_paired`. The earlier `e1_paired` pilot has five repeats and uses a different support construction. The two runs must not be compared as if support design were the only changed factor in an otherwise paired design. Bootstrap intervals are pointwise and not adjusted for multiple comparisons.

Published aggregate artifacts are in `results/e1/payload_correlation_paper_distinct_20261209/`. The per-fit metrics, per-identity scores and complete payload manifest remain in the local run archive. The official E1 metrics and frozen splits are unchanged.

## MaleficNet transfer follow-up (second stage)

The second-stage runner is `scripts/run_maleficnet_payload_transfer.py`. It trains the same payload-policy detector families on E1 TRAIN identities, calibrates each fit on the frozen E1 VALIDATION identities, and scores the same locally supplied original-MaleficNet benign/attacked checkpoint pairs. It records every fit and every pair score.

**Important scope distinction:** this follow-up uses the project's E1 STL10 small-CNN source pool. It is a controlled comparison of payload-policy training under an OOD architecture/source shift; it is not a reproduction of Model X-Ray Experiment 2.5, which uses the Famous Small CNN source collection. The final interpretation must preserve that distinction.

The manifest is a CSV with one row per benign/attacked checkpoint pair:

```csv
pair_id,host_id,architecture,benign_checkpoint,maleficnet_checkpoint
d121_seed2026,DenseNet121_seed2026,DenseNet121,/absolute/path/benign_state_dict.pt,/absolute/path/maleficnet_attacked_state_dict.pt
```

`host_id` identifies the independent benign source checkpoint. Multiple MaleficNet payload variants may share one `host_id`; they are averaged within host and never counted as independent hosts. The runner rejects reuse of a benign or attacked checkpoint hash under different host IDs. Tensor layout and flattened vector shape must match within each pair.

A one-pair pilot can use the DenseNet121 state_dicts generated by the project's original MaleficNet smoke test. It is a case study only; the runner deliberately suppresses target AUROC/TPR/FPR until at least 20 independent host IDs are supplied. Twenty is only a minimum output gate, not a guarantee of statistical power. A population-level claim also requires uncertainty intervals over hosts and detector fits, and should include more than one architecture.

Example pilot after the stage-one payload checks have passed:

```bash
BASE="$HOME/mlsec-local/runs/e5/maleficnet_original_runs/densenet121_seed_2026_retry1"
MANIFEST="$HOME/mlsec-local/runs/maleficnet_payload_pairs.csv"
cat > "$MANIFEST" <<EOF
pair_id,host_id,architecture,benign_checkpoint,maleficnet_checkpoint
d121_seed2026,DenseNet121_seed2026,DenseNet121,$BASE/benign_state_dict.pt,$BASE/maleficnet_attacked_state_dict.pt
EOF

OUT="$HOME/mlsec-local/runs/maleficnet_payload_transfer_pilot_20261208"
"$PY" scripts/run_maleficnet_payload_transfer.py \
  --pair-manifest "$MANIFEST" \
  --out-dir "$OUT" \
  --support-design e1_paired \
  --x-anchors 8 23 \
  --n-repeats 2
```

With this single host, inspect `scores_per_pair.csv` and per-fit validation AUROC as descriptive evidence only. Do not interpret the repeated fits as extra MaleficNet samples. For a more representative study, first assemble at least 20 genuinely distinct benign host checkpoints with corresponding original-MaleficNet attacks, then freeze and hash the manifest before running the detector comparison.


## Interpretation rules fixed in advance

- batch_A -> batch_A high, but batch_A -> batch_B low: evidence of sensitivity to the exact byte sequence, beyond the byte histogram.
- shared training policies perform well on shared evaluation, but lose performance on independent_permuted: evidence that cross-checkpoint sequence sharing matters.
- batch_A differs from aligned_A: the upstream batch segmentation / offset policy itself matters.
- all policies perform similarly: the payload policy is not a sufficient explanation of the E1 discrepancy; inspect other protocol differences.
- all policies near chance, including X=23: invalid/failed positive control; do not interpret the null comparisons.

These are associations within the specified pipeline. A result does not establish that the detector literally memorizes payload bytes; it establishes sensitivity to the controlled sequence/correlation manipulation.

## MaleficNet connection: second-stage experiment

The existing single DenseNet121 pair remains a pilot only. Two target checkpoints and repeated detector fits do not provide a population-level OOD estimate.

After the first-stage payload experiment passes its positive controls, train two paired detector families using (a) upstream-like shared-batch X-LSB and (b) independent-per-checkpoint X-LSB. Keep architecture, support identities, fit seeds, preprocessing and calibration fixed. Evaluate both families on the same MaleficNet-original benign/attacked host pairs, with every fit reported.

For a defensible OOD claim, increase the number of independent host checkpoints and include multiple architectures where feasible. Repeated payload injections on one host are repeated measurements, not independent hosts. Do not calculate population AUROC/TPR/FPR from one benign and one attacked checkpoint.

The upstream Model X-Ray Experiment 2.5 should be treated as the reference protocol for source training and MaleficNet preprocessing:

- [Model X-Ray Experiment 2.5 runner](https://github.com/danigil/ModelXRay/blob/rev/scripts/experiments/run_exp2_5_maleficnet_ood.py)
- [Model X-Ray reproduction guide](https://github.com/danigil/ModelXRay/blob/rev/REPRODUCING.md)

If the required Famous Small CNN source pool and multiple MaleficNet hosts are not locally available, the current one-pair diagnostic can only be reported as a qualitative case study. It must not be presented as a replication of Experiment 2.5.

## Acceptance checks before scientific interpretation

1. Verify A and B have identical byte histograms and exact byte length.
2. Verify each independent payload is a permutation of A.
3. Verify all embedded rows have the same X-LSB capacity and expected byte count.
4. Verify the upstream batch call and per-checkpoint call produce the intended byte streams on a tiny synthetic array; inspect effective-segment histogram hashes and bit-one fractions rather than assuming that source-file histograms imply identical truncated segments.
5. Verify no weight row outside E1 TRAIN is indexed.
6. Verify all policies use the same host checkpoint identities and equal bit marginals.
7. Confirm X=23 gives a positive in-distribution control before interpreting X=8/16.
8. Preserve all per-fit and per-identity scores, including failed/poor fits.


## First local run

From a clean checkout, use the research branch (the official main branch and frozen result directories are not modified):

```bash
git fetch origin
git switch --track -c research/payload-correlation origin/research/payload-correlation

PY="$HOME/mlsec-local/venvs/modelxray/bin/python"
"$PY" -m pytest tests/e1/test_payload_correlation_protocol.py -q

OUT="$HOME/mlsec-local/runs/e1_payload_correlation_pilot_20261208"

"$PY" scripts/run_e1_payload_correlation.py \
  --out-dir "$OUT" \
  --support-design e1_paired \
  --x-anchors 8 23 \
  --n-repeats 5 \
  --process-per-fit

"$PY" scripts/finalize_e1_payload_correlation.py \
  --run-dir "$OUT" \
  --n-bootstrap 2000
```

## Recorded pilot execution (8 December 2026)

The first-stage pilot described above has now been executed successfully on the local reference environment with `--process-per-fit`. The parent runner resumed the already completed fits, launched one fresh Python process for each missing fit and verified the complete matrix: 2 X anchors (8 and 23) × 5 repeats × 4 training policies = **40/40 completed fits**. The finalizer ran with 2,000 bootstrap replicates and wrote `summary_auroc.csv` and `paired_contrasts_bootstrap.csv`.

The run directory was `$HOME/mlsec-local/runs/e1_payload_correlation_pilot_20261208`. `RUN_COMPLETE.json` was present, 40 complete fit directories were verified, and no `.partial` fit directory remained. The runner reported that E1 VALIDATION/TEST and E4/E5 TEST were not indexed. The two aggregate CSVs, run configuration, completion marker and inert payload files are published under `results/e1/payload_correlation_pilot_20261208/`. Per-fit metrics, per-identity scores and fit-level payload manifests remain in the local run archive. The aggregate tables have been audited at the level of the published per-fit summaries and paired contrasts. The aligned-sequence contrasts are large, while the upstream-like `batch_A` versus `independent_permuted` contrast is small and both evaluation conditions remain near chance at X=8. This does **not** establish that the paper's shared-batch payload policy explains the E1 X=8/16 discrepancy. The five-repeat run is exploratory; pointwise bootstrap intervals are not multiplicity-adjusted, and X=16 has not been run in this follow-up. Official E1 metrics and frozen splits remain unchanged.

The `--process-per-fit` option starts one child Python process per detector fit and exits that process after its outputs have been written. It is an execution/memory-management mode; it does not change the split, support design, payload policies, fit seeds, detector, metrics or bootstrap protocol. Completed fit directories are skipped on a safe rerun.

If the process stops, completed fit directories are retained and are skipped on rerun with the same configuration. If a directory ending in `.partial` remains, inspect it before removing it; it does not represent a completed fit. Never alter the frozen E1 split files or run with a TEST stage.


## Audited exploratory result and current status

The exploratory pilot completed on 8 December 2026 (40/40 fits; 2,000 paired-bootstrap replicates). The aggregate CSVs, run configuration, completion marker and inert payloads are published in `results/e1/payload_correlation_pilot_20261208/`.

At X=8, for the centroid detector trained on `aligned_A`, mean per-fit AUROC is 1.000 on `aligned_A`, 0.846 on `aligned_B`, and 0.560 on `independent_permuted`. The preregistered contrasts are +0.154 [0.104, 0.221] and +0.440 [0.408, 0.472], respectively. For the upstream-like `batch_A`-trained detector, `batch_A` evaluation is 0.513 ± 0.036 and the secondary `batch_A - independent_permuted` contrast is +0.026 [0.001, 0.050]. This is a small difference between two near-chance conditions, not evidence that the upstream-like batch stream creates the strong aligned-sequence signature.

The result supports sensitivity to exact byte sequence and cross-checkpoint alignment under the controlled conditions, but does not resolve the original X=8/16 discrepancy. `aligned_A` resets the same sequence at offset zero for every checkpoint, whereas `batch_A` segments consecutive blocks from a shared stream as the upstream batch path does. These policies must not be conflated. The five-repeat pilot is exploratory, intervals are pointwise, and X=16 plus a larger confirmatory run remain future work. No official validation/test metric was changed and no held-out test partition was accessed.
