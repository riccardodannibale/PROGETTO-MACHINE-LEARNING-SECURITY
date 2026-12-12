# E4 supplementary TRAIN-only diagnostics (exploratory v2)

These analyses are addenda to the frozen E4 v1 protocol. They use only the 3,583 E4 TRAIN identities; no E4 VALIDATION or TEST weight vectors were indexed. They must not be presented as a re-analysis of, or a replacement for, the frozen E4 v1 held-out TEST.

## 1. Per-checkpoint-layout QIM screening

The screening runner `scripts/e4/run_e4_qim_train_only_positive_control.py` evaluated gamma 0.05, 1.0 and 5.0 with one fit per gamma, 200 disjoint calibration identities and 500 disjoint evaluation identities. The QIM layout is checkpoint-specific in this runner. The mean relative-L2 ratios were 0.006295, 0.125823 and 0.628799. Centroid/1-NN AUROC stayed close to chance (0.496–0.512) despite 100% exact payload recovery. This is a single-fit screening pilot, not a replicated positive control.

## 2. Shared-layout QIM diagnostic

The runner `scripts/e4/run_e4_qim_shared_key_replication.py` compared X-LSB X=23 against QIM with gamma=0.52, 179 repetitions and keyed positions/dithers shared across checkpoint identities; payload bits remained independent per identity. It used three support identities per fit, 200 disjoint TRAIN calibration identities, 500 disjoint TRAIN evaluation identities and five fit repeats.

- Mean relative L2: QIM 0.258577 (25.86%); X-LSB 0.310244 (31.02%).
- QIM exact payload recovery: 100%.
- QIM AUROC: 0.6484 centroid and 0.6254 1-NN.
- QIM TPR at thresholds calibrated to 5% FPR: 0.1232 centroid and 0.0992 1-NN (mean observed FPR 0.0400 and 0.0480).
- Paired bootstrap QIM-minus-X-LSB AUROC: centroid -0.110728, 95% CI [-0.195518, -0.038944]; 1-NN -0.046451, 95% CI [-0.115663, 0.022079].

This demonstrates moderate detectability for this specific high-repetition shared-layout QIM variant. It is not evidence that the original checkpoint-specific-layout QIM configuration in E4 v1 is detectable, and does not show that the frozen E4 v1 B/C remediation question has been resolved.

## 3. Shared-layout QIM clean vs noise-aware training

The run `e4_sharedkey_qim_bc_noiseaware_trainonly_v2` uses gamma=0.52, 179 repetitions and shared layout. B uses clean QIM support; C uses noise-aware support with support etas 0, 0.01 and 0.02. Five paired fit repeats use disjoint support, calibration and evaluation identities within TRAIN. Thresholds are calibrated at eta=0 and reused at eta=0, 0.005, 0.01 and 0.02.

At eta=0, C-B AUROC is negative for both scoring methods: centroid -0.099645 (95% bootstrap CI [-0.166157, -0.043765]) and 1-NN -0.036010 ([-0.073165, -0.001737]). At eta=0.005, 0.01 and 0.02, the C-B intervals include zero for both methods. Both detectors' AUROC degrades toward chance as noise increases. The experiment does not show a benefit from noise-aware training in this configuration.

## Provenance caveat

The run configuration records project commit `3065afc6028dd68fed533d53be3b313f349b7be3`, the pinned Model X-Ray submodule `a880e332f556fc71faf8d3753931005d5d019339`, the E4 weights hash `1e3b24093286d85715e3a2377639e33444d7ad5c9b8449f82ecac4d02b1fb4b0` and manifest hash `e6802239d48564654464768ca33af31001de08efb4f63b8d79bba2946fba83b8`. The user subsequently verified that the current `qim_embedding.py`, shared-key replication runner and shared-key B/C runner hashes match the values recorded by these runs. The B/C run also records `project_worktree_dirty=true`; therefore its full execution environment is treated as exploratory rather than a fully hermetic reproduction.

The original per-fit/identity-level CSVs, representation audits and trained fit bundles remain in the local run folders; these published CSVs preserve the aggregate tables and bootstrap intervals, not all raw outputs.

## Interpretation caveat: layout is not isolated by the published multi-fit comparison

The published checkpoint-specific screening and shared-layout replication are not a controlled comparison of layout scope. The checkpoint-specific screen uses gamma=5, 8 repetitions and one fit; the shared-layout replication uses gamma=0.52, 179 repetitions and five fits. Layout scope, perturbation strength, redundancy and fit count therefore change together. The AUROC 0.6484/0.6254 result supports moderate detectability of the complete high-repetition shared-layout configuration, not a causal claim that shared layout alone makes QIM detectable.

The repository also contains `scripts/e4/run_e4_qim_shared_key_ablation.py`, which sets both QIM layouts to gamma=0.52 and 179 repetitions and varies the layout scope while retaining checkpoint-specific inert payload bits. It is explicitly a one-fit-per-condition TRAIN-only diagnostic screen. Its code is available, but a replicated aggregate result is not included in this published bundle; it should not be treated as confirmatory evidence.
