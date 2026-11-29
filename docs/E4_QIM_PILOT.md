# E4 — Scalar Dithered QIM pilot (protocol draft)

**Status:** implementation candidate; not yet a frozen confirmatory protocol.
**Scope:** inert synthetic bits only. The payload is embedded in the float32 weights of a host CNN checkpoint. Model X-Ray remains a separate detector and is not modified by the embedding.

## 1. Method

The candidate is scalar dithered Quantization Index Modulation (QIM). For each payload bit, the encoder selects `R` distinct weight coordinates using a deterministic, keyed permutation. Each selected coordinate gets a deterministic dither `d_i` in `[0, Δ)`. For bit `b ∈ {0,1}`, the encoder projects the weight onto the corresponding coset:

\[
\Lambda_b(d_i,\Delta)=\{d_i+\Delta(k+b/2): k\in\mathbb Z\}.
\]

The encoded value is the nearest point in the selected coset. The same bit is repeated over `R` distinct coordinates. The decoder needs the same `Δ`, key/seed, repetition count, repetition index and source-checkpoint row identifier; it does not need the clean host weights. It classifies each coordinate by its circular distance to phase 0 or phase 1/2 modulo `Δ`, then uses strict majority voting (ties resolve to bit 0).

The project-specific implementation is `scripts/e4/qim_embedding.py`. It does not modify the upstream Model X-Ray submodule and does not write payload into the detector.

## 2. Scale and pilot calibration

`Δ` is an absolute scalar shared by the experiment, not recomputed from each stego checkpoint. Candidate values will be derived from a reference RMS scale calculated using **training-split checkpoints only**:

\[
s_{ref}=\sqrt{\operatorname{mean}(W_{train}^2)},\qquad \Delta=\gamma s_{ref}.
\]

The pilot must report both `γ` and the resulting absolute `Δ`. A possible initial grid is `γ ∈ {0.02, 0.05, 0.10, 0.20}`; this grid is exploratory and must be fixed in the run configuration before looking at validation/test results. Do not select `γ` using a test set.

The proposed initial payload is 16 bits and the proposed repetition count is 8, requiring 128 distinct weight positions per checkpoint. These are pilot defaults, not final protocol commitments.

## 3. Required pilot measurements

For each training checkpoint and each candidate `Δ`, record:

- BER and exact-recovery rate immediately after embedding;
- relative L2 distortion `||w'−w||₂ / ||w||₂`;
- maximum absolute weight change;
- number and fraction of changed coordinates;
- finite-value checks;
- source model identifier, checkpoint SHA-256, seed, row index and code SHA-256.

The pilot is **not** a detector experiment and must not read validation or test checkpoint vectors. It must not be used to claim robustness to a noisy channel; that is measured in a later, separately frozen E4 protocol.

## 4. Important numerical considerations

- The host vector must be finite, one-dimensional `float32` and have the expected parameter signature.
- `Δ` must be large enough relative to float32 ULP at the selected weight magnitudes; otherwise quantization can be lost when cast back to float32.
- The decoder must use exactly the same `Δ`, keyed coordinate schedule and dither generation as the encoder.
- The pilot must test no-noise round-trip on both Ubuntu and Mac M4 and compare bitwise outputs and metrics. Floating-point differences must be investigated, not silently rounded away.
- This is a keyed educational embedding prototype, not a claim of cryptographic security or an implementation of a production watermarking system.

## 5. Data requirements

Do not reuse the E1/E2 test identities as an independent E4 test set. Build a new E4 source manifest from the fixed-seed and/or random-seed STL10 small-CNN pools. Verify checkpoint SHA-256 uniqueness against E1, architecture/parameter signature equality, and split disjointness before creating an E4 pilot. The pilot may sample only from the E4 training split.

The repository's `scripts/extract_d1_real_weights.py` can create `weights.npy`, `checkpoint_manifest.csv` and `extraction_summary.json` from each source directory. Retain the extraction summary and manifest outside Git if they contain local paths; publish only appropriately sanitized metadata.

## 6. Preparing a source-disjoint E4 pool

First extract the fixed-seed and random-seed source pools separately (do not overwrite existing directories):

```bash
BASE="$HOME/mlsec-local/datasets/ghrp_zoos"

python scripts/extract_d1_real_weights.py \
  --input-root "$BASE/tune_zoo_stl_small_hyperparameter_10_fixed_seeds" \
  --output-dir "$BASE/e4_fixed_extracted"

python scripts/extract_d1_real_weights.py \
  --input-root "$BASE/tune_zoo_stl_small_hyperparameter_10_random_seeds" \
  --output-dir "$BASE/e4_random_extracted"

python scripts/e4/prepare_e4_dataset.py \
  --fixed-dir "$BASE/e4_fixed_extracted" \
  --random-dir "$BASE/e4_random_extracted" \
  --e1-dir "$BASE/d1_uniform_real" \
  --out-dir "$BASE/e4_qim_v1"
```

The preparation script compares parameter signatures with E1, excludes E1 model identities/checkpoint hashes, removes exact cross-pool duplicate checkpoint hashes, and creates a deterministic split stratified by source pool. It writes `weights.npy`, `e4_source_manifest.csv` and `e4_protocol.json`. The output is local and is not committed to Git because it contains model-derived data and machine-specific extraction artifacts.

## 7. Running the clean QIM pilot

Run the same command on Ubuntu and Mac M4, using the same E4 files, code commit and parameters; only change the output directory name:

```bash
python scripts/e4/run_qim_pilot.py \
  --weights "$BASE/e4_qim_v1/weights.npy" \
  --manifest "$BASE/e4_qim_v1/e4_source_manifest.csv" \
  --out-dir "$HOME/mlsec-local/runs/e4/qim_pilot_ubuntu"
```

On Fabrizio's Mac, use `qim_pilot_mac_m4` as the output directory. Compare `weights_sha256`, `manifest_sha256`, selected row indices, `reference_rms_train_only`, and the absolute Delta values in the two `qim_pilot_config.json` files before comparing CSV metrics. If the hashes differ, stop: the two machines are not running on identical inputs.

The pilot defaults are 16 bits, 8 repetitions and `gamma ∈ {0.02, 0.05, 0.10, 0.20}`. It selects at most 20 training checkpoints and computes the reference RMS using the complete E4 training split only. It never indexes validation/test weight vectors.

## 8. Status and next gate

The QIM formulation follows the dither-modulation family introduced by Chen and Wornell (2001), but this scalar, repeated-bit adaptation to CNN weights is our project-specific implementation: [DOI: 10.1109/18.923725](https://doi.org/10.1109/18.923725).

This document and implementation are a **pilot draft**, not the final E4 protocol. Before a full noisy-channel study:

1. Verify and freeze the E4 source checkpoint collection and split.
2. Run the clean QIM pilot on training identities on Ubuntu and Mac M4.
3. Select `γ` based on clean recovery/distortion and host-model utility measured on training/validation data only.
4. Review the algorithm, payload capacity and numerical stability jointly.
5. Freeze `E4_PROTOCOL.md` before testing noisy-channel generalization or training the noise-aware detector.
