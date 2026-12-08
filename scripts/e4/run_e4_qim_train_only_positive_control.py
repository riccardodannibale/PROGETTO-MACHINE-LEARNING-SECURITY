#!/usr/bin/env python3
"""TRAIN-only E4 pilot to identify a QIM intensity that Model X-Ray can detect.

This is a diagnostic pilot, NOT the frozen E4 confirmatory protocol. It partitions
only the existing E4 TRAIN identities into disjoint support, calibration and
held-out evaluation subsets. It never indexes E4 validation or test weight rows.

For each gamma, it trains a small number of independent few-shot Model X-Ray fits
on clean QIM pairs, calibrates thresholds on a disjoint TRAIN calibration subset,
and reports metrics on a disjoint TRAIN evaluation subset. Gamma selection based
on these results must be recorded as exploratory; a later confirmation needs a
new untouched cohort/protocol.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "ModelXRay"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

from scripts.e4.qim_embedding import (  # noqa: E402
    ALGORITHM_ID,
    decode_qim,
    embed_qim,
    generate_inert_payload,
    relative_l2,
)
from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    DEFAULT_E4_DATA_DIR,
    EXPECTED_IMSIZE,
    EXPECTED_N_WEIGHTS,
    upstream_gf_converter,
)
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    calc_binary_metrics,
    compute_margin_scores,
    select_threshold_max_tpr_at_fpr,
)

DEFAULT_MANIFEST = PROJECT_ROOT / "manifests/e4/e4_source_manifest.csv"
TARGET_FPRS = (0.01, 0.05)
N_BITS = 16
REPETITIONS = 8
MASTER_SEED = 2026
KEY_REPEAT = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def parse_gammas(raw: str) -> list[float]:
    try:
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--gammas must be comma-separated numbers") from exc
    if not vals or len(vals) != len(set(vals)) or any(not np.isfinite(x) or x <= 0 for x in vals):
        raise argparse.ArgumentTypeError("gamma values must be unique, finite and > 0")
    return vals


def load_train_only(weights_path: Path, manifest_path: Path) -> tuple[np.ndarray, pd.DataFrame, float, str, str]:
    manifest = pd.read_csv(
        manifest_path,
        dtype={"model_id": str, "checkpoint_sha256": str, "source_pool": str, "split": str},
    )
    required = {"row_index", "model_id", "checkpoint_sha256", "source_pool", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"E4 source manifest missing columns: {sorted(missing)}")
    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(int)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)
    if manifest["row_index"].tolist() != list(range(len(manifest))):
        raise ValueError("Manifest row_index must be contiguous 0..N-1")
    if manifest["model_id"].duplicated().any() or manifest["checkpoint_sha256"].duplicated().any():
        raise ValueError("Duplicate model_id/checkpoint_sha256 in E4 source manifest")
    if set(manifest["split"].astype(str)) != {"train", "val", "test"}:
        raise ValueError("Expected train/val/test split labels")

    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.ndim != 2 or weights.shape[1] != EXPECTED_N_WEIGHTS or weights.dtype != np.float32:
        raise ValueError(f"Expected float32 (N,{EXPECTED_N_WEIGHTS}) weights, got {weights.shape}/{weights.dtype}")
    if len(manifest) != weights.shape[0]:
        raise ValueError("Manifest and weights.npy row counts differ")

    # Critical isolation: only row indices whose manifest split is exactly TRAIN
    # are touched below. VAL/TEST vectors are not indexed or loaded.
    train = manifest.loc[manifest["split"].astype(str) == "train"].copy().reset_index(drop=True)
    train_rows = train["row_index"].to_numpy(dtype=np.int64)
    rms_by_row = []
    for idx in train_rows:
        w = np.asarray(weights[int(idx)], dtype=np.float64)
        if not np.isfinite(w).all():
            raise ValueError(f"Non-finite TRAIN vector at row_index={idx}")
        rms_by_row.append(float(np.sqrt(np.mean(w * w, dtype=np.float64))))
    reference_rms = float(np.median(np.asarray(rms_by_row, dtype=np.float64)))
    if not np.isfinite(reference_rms) or reference_rms <= 0:
        raise ValueError("Invalid TRAIN-only median checkpoint RMS")
    return weights, train, reference_rms, sha256_file(weights_path), sha256_file(manifest_path)


def _allocate_proportionally(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """Allocate an exact sample count across source pools by largest remainder."""
    denom = sum(sizes.values())
    if total < 0 or total > denom or denom <= 0:
        raise ValueError("Invalid stratified allocation request")
    exact = {k: total * v / denom for k, v in sizes.items()}
    alloc = {k: int(np.floor(v)) for k, v in exact.items()}
    left = total - sum(alloc.values())
    order = sorted(sizes, key=lambda k: (exact[k] - alloc[k], sizes[k], k), reverse=True)
    for key in order[:left]:
        alloc[key] += 1
    return alloc


def make_partition(train: pd.DataFrame, *, seed: int, n_calibration: int, n_evaluation: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(train) < (n_calibration + n_evaluation + 3):
        raise ValueError("Not enough TRAIN identities for requested disjoint partitions")
    rng = np.random.Generator(np.random.PCG64(seed))
    pool_col = "source_pool" if "source_pool" in train.columns else None
    if pool_col is None:
        groups = {"all": rng.permutation(train["row_index"].to_numpy(dtype=np.int64))}
    else:
        groups = {
            str(name): rng.permutation(grp["row_index"].to_numpy(dtype=np.int64))
            for name, grp in train.groupby(pool_col, sort=True)
        }

    cal_alloc = _allocate_proportionally(n_calibration, {k: len(v) for k, v in groups.items()})
    cal_parts: list[np.ndarray] = []
    remaining: dict[str, np.ndarray] = {}
    for key, values in groups.items():
        n_take = cal_alloc[key]
        cal_parts.append(values[:n_take])
        remaining[key] = values[n_take:]
    cal = rng.permutation(np.concatenate(cal_parts))

    eval_alloc = _allocate_proportionally(n_evaluation, {k: len(v) for k, v in remaining.items()})
    eval_parts: list[np.ndarray] = []
    support_parts: list[np.ndarray] = []
    for key, values in remaining.items():
        n_take = eval_alloc[key]
        eval_parts.append(values[:n_take])
        support_parts.append(values[n_take:])
    evl = rng.permutation(np.concatenate(eval_parts))
    support_pool = rng.permutation(np.concatenate(support_parts))
    return support_pool, cal, evl


def build_pairs(
    weights: np.ndarray,
    rows: np.ndarray,
    *,
    gamma: float,
    reference_rms: float,
    converter: Any,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[float]]:
    weight_batch: list[np.ndarray] = []
    labels: list[int] = []
    records: list[dict[str, Any]] = []
    distortions: list[float] = []
    delta = gamma * reference_rms
    for row_index in np.asarray(rows, dtype=np.int64):
        benign = np.asarray(weights[int(row_index)], dtype=np.float32).copy()
        payload = generate_inert_payload(
            N_BITS, master_seed=MASTER_SEED, repeat=KEY_REPEAT, row_index=int(row_index)
        )
        stego = embed_qim(
            benign, payload, delta=delta, repetitions=REPETITIONS,
            master_seed=MASTER_SEED, repeat=KEY_REPEAT, row_index=int(row_index),
        )
        decoded = decode_qim(
            stego, n_bits=N_BITS, delta=delta, repetitions=REPETITIONS,
            master_seed=MASTER_SEED, repeat=KEY_REPEAT, row_index=int(row_index),
        )
        ber = float(np.count_nonzero(payload != decoded) / N_BITS)
        rel = relative_l2(benign, stego)
        weight_batch.extend([benign, stego])
        labels.extend([0, 1])
        records.append({"row_index": int(row_index), "ber": ber, "exact_recovery": int(ber == 0.0), "relative_l2": rel})
        distortions.append(rel)
    images = converter(np.stack(weight_batch, axis=0).astype(np.float32, copy=False))
    labels_array = np.asarray(labels, dtype=np.int64)
    if images.shape != (2 * len(rows), EXPECTED_IMSIZE, EXPECTED_IMSIZE):
        raise ValueError(f"Unexpected GF image shape: {images.shape}")
    if labels_array.tolist() != [v for _ in rows for v in (0, 1)]:
        raise AssertionError("Pair label ordering mismatch")
    if not np.isfinite(images).all():
        raise FloatingPointError("Non-finite GF representations")
    return images, labels_array, records, distortions


def batched_embeddings(model: Any, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
    chunks = [np.asarray(model.get_embeddings(images[i:i + batch_size]), dtype=np.float32)
              for i in range(0, len(images), batch_size)]
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite detector embeddings")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_E4_DATA_DIR / "weights.npy")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_E4_DATA_DIR / "e4_source_manifest.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gammas", default="0.05,1.0,5.0")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Independent few-shot fits per gamma; use 1 for screening, >=3 for a more stable pilot")
    parser.add_argument("--calibration-models", type=int, default=200)
    parser.add_argument("--evaluation-models", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()

    gammas = parse_gammas(args.gammas)
    if args.repeats < 1 or args.epochs < 1:
        parser.error("--repeats and --epochs must be positive")
    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    weights_path = args.weights.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    weights, train, reference_rms, weights_hash, manifest_hash = load_train_only(weights_path, manifest_path)
    support_pool, cal_rows, eval_rows = make_partition(
        train, seed=args.seed,
        n_calibration=args.calibration_models,
        n_evaluation=args.evaluation_models,
    )
    if len(np.intersect1d(cal_rows, eval_rows)) or len(np.intersect1d(support_pool, cal_rows)) or len(np.intersect1d(support_pool, eval_rows)):
        raise AssertionError("TRAIN partitions overlap")

    # Three support identities per fit are sampled from a disjoint TRAIN-only pool.
    converter = upstream_gf_converter(imsize=EXPECTED_IMSIZE)
    cal_images_by_gamma: dict[float, tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[float]]] = {}
    eval_images_by_gamma: dict[float, tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[float]]] = {}
    for gamma in gammas:
        cal_images_by_gamma[gamma] = build_pairs(
            weights, cal_rows, gamma=gamma, reference_rms=reference_rms, converter=converter
        )
        eval_images_by_gamma[gamma] = build_pairs(
            weights, eval_rows, gamma=gamma, reference_rms=reference_rms, converter=converter
        )

    run_config = {
        "purpose": "E4 TRAIN-only QIM positive-control screening pilot; exploratory, not confirmatory",
        "split_policy": "Only E4 TRAIN row indices were used. Support, calibration and evaluation identities are disjoint.",
        "algorithm_id": ALGORITHM_ID,
        "gammas": gammas,
        "n_bits": N_BITS,
        "repetitions": REPETITIONS,
        "master_seed_for_qim": MASTER_SEED,
        "qim_key_repeat": KEY_REPEAT,
        "reference_rms_median_checkpoint_train_only": reference_rms,
        "n_train_identities": int(len(train)),
        "support_pool_rows_sha256": hashlib.sha256(np.asarray(support_pool, dtype=np.int64).tobytes()).hexdigest(),
        "calibration_rows": [int(x) for x in cal_rows],
        "evaluation_rows": [int(x) for x in eval_rows],
        "support_pool_rows": [int(x) for x in support_pool],
        "weights_sha256": weights_hash,
        "manifest_sha256": manifest_hash,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "qim_source_sha256": sha256_file(PROJECT_ROOT / "scripts/e4/qim_embedding.py"),
        "data_generator_sha256": sha256_file(PROJECT_ROOT / "scripts/e4/e4_bc_data_generator.py"),
        "upstream_modelxray_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        "project_commit": git_value("rev-parse", "HEAD"),
        "git_branch": git_value("branch", "--show-current"),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "epochs": int(args.epochs),
        "repeats_per_gamma": int(args.repeats),
        "calibration_models": int(args.calibration_models),
        "evaluation_models": int(args.evaluation_models),
        "threshold_targets_fpr": list(TARGET_FPRS),
        "validation_or_test_vectors_accessed": False,
    }
    (output / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    fit_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    import tensorflow as tf
    from model_xray.fsl.train import train_fsl
    from model_xray.models.siamese import MyThresholdCallback

    for gamma_idx, gamma in enumerate(gammas):
        cal_images, cal_labels, cal_records, cal_distortions = cal_images_by_gamma[gamma]
        eval_images, eval_labels, eval_records, eval_distortions = eval_images_by_gamma[gamma]
        for repeat in range(args.repeats):
            fit_seed = int(args.seed + 1000 * repeat)
            support_rng = np.random.Generator(np.random.PCG64(args.seed + 10000 * repeat))
            support_rows = support_rng.choice(support_pool, size=3, replace=False).astype(np.int64)
            support_images, support_labels, support_records, support_distortions = build_pairs(
                weights, support_rows, gamma=gamma, reference_rms=reference_rms, converter=converter
            )
            random.seed(fit_seed)
            np.random.seed(fit_seed)
            tf.keras.utils.set_random_seed(fit_seed)
            callback = MyThresholdCallback(ub_mode=True, threshold_lower=0.1, threshold_upper=0.4)
            started = time.monotonic()
            model = None
            try:
                print(f"[gamma={gamma:g}] fit {repeat + 1}/{args.repeats}, support={support_rows.tolist()}", flush=True)
                model = train_fsl(
                    support_images, support_labels,
                    model_arch="osl_siamese_cnn", imsize=EXPECTED_IMSIZE, mode="ub",
                    epochs=args.epochs, batch_size=16, lr=6e-5, dist="l2",
                    dropout_rate=0.5, triplets_per_class=10,
                    callbacks=[callback], verbose=args.verbose,
                )
                support_embeddings = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
                support_labels_model = np.asarray(model.train_data["y"], dtype=np.int64)
                cal_embeddings = batched_embeddings(model, cal_images)
                eval_embeddings = batched_embeddings(model, eval_images)
                cal_scores = compute_margin_scores(cal_embeddings, support_embeddings, support_labels_model)
                eval_scores = compute_margin_scores(eval_embeddings, support_embeddings, support_labels_model)
                history_obj = getattr(model, "history", None)
                hist = getattr(history_obj, "history", {}) if history_obj is not None else {}
                epochs_run = len(hist.get("loss", []))

                for method in ("centroid", "nn"):
                    thresholds = {}
                    for target_fpr in TARGET_FPRS:
                        thr_info = select_threshold_max_tpr_at_fpr(
                            cal_labels, cal_scores[method], target_fpr
                        )
                        thresholds[target_fpr] = float(thr_info["threshold"])
                    metrics_by_target = {
                        f"fpr_{target_fpr:.2f}": calc_binary_metrics(
                            eval_labels, eval_scores[method], thresholds[target_fpr]
                        )
                        for target_fpr in TARGET_FPRS
                    }
                    # Threshold-independent ranking metrics are also reported at
                    # threshold 0 (classification threshold used by the original margins).
                    zero_metrics = calc_binary_metrics(eval_labels, eval_scores[method], 0.0)
                    fit_rows.append({
                        "gamma": gamma,
                        "delta_absolute": gamma * reference_rms,
                        "repeat": repeat,
                        "fit_seed": fit_seed,
                        "method": method,
                        "epochs_run": int(epochs_run),
                        "elapsed_sec": round(time.monotonic() - started, 3),
                        "support_row_indices": ";".join(str(int(x)) for x in support_rows),
                        "mean_support_relative_l2": float(np.mean(support_distortions)),
                        "mean_calibration_relative_l2": float(np.mean(cal_distortions)),
                        "mean_evaluation_relative_l2": float(np.mean(eval_distortions)),
                        "calibration_models": int(len(cal_rows)),
                        "evaluation_models": int(len(eval_rows)),
                        "cal_threshold_fpr_0.01": thresholds[0.01],
                        "cal_threshold_fpr_0.05": thresholds[0.05],
                        "eval_auroc": zero_metrics["auroc"],
                        "eval_auprc": zero_metrics["auprc"],
                        "eval_balanced_accuracy_at_zero": zero_metrics["balanced_accuracy"],
                        "eval_fpr_at_cal_fpr_0.01": metrics_by_target["fpr_0.01"]["fpr"],
                        "eval_tpr_at_cal_fpr_0.01": metrics_by_target["fpr_0.01"]["recall"],
                        "eval_fnr_at_cal_fpr_0.01": metrics_by_target["fpr_0.01"]["fnr"],
                        "eval_fpr_at_cal_fpr_0.05": metrics_by_target["fpr_0.05"]["fpr"],
                        "eval_tpr_at_cal_fpr_0.05": metrics_by_target["fpr_0.05"]["recall"],
                        "eval_fnr_at_cal_fpr_0.05": metrics_by_target["fpr_0.05"]["fnr"],
                        "support_exact_recovery_rate": float(np.mean([r["exact_recovery"] for r in support_records])),
                        "calibration_exact_recovery_rate": float(np.mean([r["exact_recovery"] for r in cal_records])),
                        "evaluation_exact_recovery_rate": float(np.mean([r["exact_recovery"] for r in eval_records])),
                    })
                    for i, record in enumerate(eval_records):
                        score_rows.append({
                            "gamma": gamma,
                            "repeat": repeat,
                            "fit_seed": fit_seed,
                            "method": method,
                            "row_index": int(record["row_index"]),
                            "benign_score": float(eval_scores[method][2 * i]),
                            "stego_score": float(eval_scores[method][2 * i + 1]),
                            "paired_margin_stego_minus_benign": float(eval_scores[method][2 * i + 1] - eval_scores[method][2 * i]),
                            "relative_l2": float(record["relative_l2"]),
                            "ber": float(record["ber"]),
                        })
                print(
                    f"[gamma={gamma:g}] repeat={repeat:02d} done; "
                    f"epochs={epochs_run}; elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
            finally:
                if model is not None:
                    del model
                tf.keras.backend.clear_session()
                gc.collect()

            pd.DataFrame(fit_rows).to_csv(output / "metrics_per_fit.csv", index=False, lineterminator="\n")
            pd.DataFrame(score_rows).to_csv(output / "evaluation_scores_per_identity.csv", index=False, lineterminator="\n")

    fit_df = pd.DataFrame(fit_rows)
    summary = (
        fit_df.groupby(["gamma", "method"], as_index=False)
        .agg(
            n_fits=("repeat", "nunique"),
            mean_relative_l2=("mean_evaluation_relative_l2", "mean"),
            auroc_mean=("eval_auroc", "mean"),
            auroc_sd=("eval_auroc", "std"),
            auprc_mean=("eval_auprc", "mean"),
            balanced_accuracy_mean=("eval_balanced_accuracy_at_zero", "mean"),
            fpr_at_5pct_cal_mean=("eval_fpr_at_cal_fpr_0.05", "mean"),
            tpr_at_5pct_cal_mean=("eval_tpr_at_cal_fpr_0.05", "mean"),
            fnr_at_5pct_cal_mean=("eval_fnr_at_cal_fpr_0.05", "mean"),
            exact_recovery_mean=("evaluation_exact_recovery_rate", "mean"),
        )
    )
    summary.to_csv(output / "summary.csv", index=False, lineterminator="\n")
    checksums = {
        p.name: sha256_file(p)
        for p in (output / "run_config.json", output / "metrics_per_fit.csv", output / "evaluation_scores_per_identity.csv", output / "summary.csv")
    }
    (output / "SHA256SUMS.json").write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\nTRAIN-ONLY QIM POSITIVE-CONTROL PILOT SUMMARY")
    print(summary.to_string(index=False))
    print(f"\nOutput: {output}")
    print("No E4 validation/test weight vectors were indexed.")


if __name__ == "__main__":
    main()
