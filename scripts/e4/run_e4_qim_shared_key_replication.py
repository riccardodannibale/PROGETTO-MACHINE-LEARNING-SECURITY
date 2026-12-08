#!/usr/bin/env python3
"""TRAIN-only replication of the shared-key QIM positive-control ablation.

Compares X-LSB X=23 with QIM using 179 repetitions, gamma=0.52 and a secret
layout (positions+dithers) shared across checkpoint identities. The inert
payload remains independently generated per checkpoint. Uses disjoint TRAIN
support (3), calibration and evaluation identities; validation/test vectors
are never indexed. Repeats use distinct support identities and fit seeds.

This is an internal replication, not an independent-cohort confirmation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "ModelXRay"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

from scripts.e4.qim_embedding import embed_qim, generate_inert_payload, decode_qim, relative_l2  # noqa: E402
from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    DEFAULT_E4_DATA_DIR, EXPECTED_IMSIZE, EXPECTED_N_WEIGHTS, upstream_gf_converter,
)
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    calc_binary_metrics, compute_margin_scores, select_threshold_max_tpr_at_fpr,
)
from model_xray.baselines.byte_attack import attacked_weights  # noqa: E402

N_BITS = 16
QIM_SEED = 2026
QIM_KEY_REPEAT = 0
XLSB_X = 23
QIM_REPETITIONS = 179
QIM_GAMMA = 0.52
TARGET_FPR = 0.05
CONDITIONS = (
    {"name": "XLSB23", "kind": "xlsb", "layout_scope": "not_applicable"},
    {"name": "QIM_sharedkey_r179_g0p52", "kind": "qim", "layout_scope": "shared_across_checkpoints"},
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def row_rng(seed: int, domain: str, row_index: int) -> np.random.Generator:
    raw = hashlib.sha256(f"E4-SHARED-KEY-REPLICATION|{domain}|{seed}|{row_index}".encode()).digest()[:16]
    return np.random.Generator(np.random.PCG64(int.from_bytes(raw, "big")))


def load_train(weights_path: Path, manifest_path: Path):
    manifest = pd.read_csv(manifest_path, dtype={"model_id": str, "checkpoint_sha256": str,
                                                 "source_pool": str, "split": str})
    required = {"row_index", "model_id", "checkpoint_sha256", "source_pool", "split"}
    if required - set(manifest.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(manifest.columns))}")
    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(int)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)
    if manifest["row_index"].tolist() != list(range(len(manifest))):
        raise ValueError("Manifest row_index is not contiguous")
    if manifest["model_id"].duplicated().any() or manifest["checkpoint_sha256"].duplicated().any():
        raise ValueError("Duplicate model_id/checkpoint_sha256")
    if set(manifest["split"].astype(str)) != {"train", "val", "test"}:
        raise ValueError("Expected train/val/test splits")
    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.shape != (len(manifest), EXPECTED_N_WEIGHTS) or weights.dtype != np.float32:
        raise ValueError(f"Expected float32 (N,{EXPECTED_N_WEIGHTS}), got {weights.shape}/{weights.dtype}")
    train = manifest.loc[manifest["split"].astype(str) == "train"].copy().reset_index(drop=True)
    # Only train rows are indexed here. Reference RMS is TRAIN-only.
    rms = []
    for idx in train["row_index"].to_numpy(dtype=np.int64):
        w = np.asarray(weights[int(idx)], dtype=np.float64)
        if not np.isfinite(w).all():
            raise ValueError(f"Non-finite TRAIN vector row={idx}")
        rms.append(float(np.sqrt(np.mean(w * w, dtype=np.float64))))
    ref_rms = float(np.median(np.asarray(rms, dtype=np.float64)))
    return weights, train, ref_rms


def allocate(total: int, sizes: dict[str, int]) -> dict[str, int]:
    denom = sum(sizes.values())
    exact = {k: total * v / denom for k, v in sizes.items()}
    out = {k: int(np.floor(v)) for k, v in exact.items()}
    left = total - sum(out.values())
    order = sorted(sizes, key=lambda k: (exact[k] - out[k], sizes[k], k), reverse=True)
    for k in order[:left]:
        out[k] += 1
    return out


def partition(train: pd.DataFrame, seed: int, n_cal: int, n_eval: int):
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = {str(k): rng.permutation(v["row_index"].to_numpy(dtype=np.int64))
              for k, v in train.groupby("source_pool", sort=True)}
    cal_alloc = allocate(n_cal, {k: len(v) for k, v in groups.items()})
    cal_parts, remain = [], {}
    for k, v in groups.items():
        cal_parts.append(v[:cal_alloc[k]])
        remain[k] = v[cal_alloc[k]:]
    cal = rng.permutation(np.concatenate(cal_parts))
    eval_alloc = allocate(n_eval, {k: len(v) for k, v in remain.items()})
    eval_parts, sup_parts = [], []
    for k, v in remain.items():
        eval_parts.append(v[:eval_alloc[k]])
        sup_parts.append(v[eval_alloc[k]:])
    return rng.permutation(np.concatenate(sup_parts)), cal, rng.permutation(np.concatenate(eval_parts))


def embed_one(benign: np.ndarray, row_index: int, condition: dict, ref_rms: float, seed: int):
    if condition["kind"] == "qim":
        bits = generate_inert_payload(N_BITS, master_seed=QIM_SEED,
                                      repeat=QIM_KEY_REPEAT, row_index=row_index)
        delta = QIM_GAMMA * ref_rms
        # Same secret positions/dithers across checkpoints; payload is still per-host.
        layout_row_index = 0
        stego = embed_qim(benign, bits, delta=delta, repetitions=QIM_REPETITIONS,
                          master_seed=QIM_SEED, repeat=QIM_KEY_REPEAT,
                          row_index=layout_row_index)
        decoded = decode_qim(stego, n_bits=N_BITS, delta=delta,
                             repetitions=QIM_REPETITIONS, master_seed=QIM_SEED,
                             repeat=QIM_KEY_REPEAT, row_index=layout_row_index)
        ber = float(np.count_nonzero(bits != decoded) / N_BITS)
    else:
        rng = row_rng(seed, "xlsb_payload", row_index)
        bits = rng.integers(0, 2, size=XLSB_X * benign.size, dtype=np.uint8)
        stego = attacked_weights(benign, XLSB_X, bits)
        ber = float("nan")
    return np.asarray(stego, dtype=np.float32), ber, relative_l2(benign, stego)


def build_pairs(weights: np.ndarray, rows: np.ndarray, *, condition: dict, ref_rms: float,
                converter: Any, seed: int):
    raw_rows, labels, records = [], [], []
    for row in np.asarray(rows, dtype=np.int64):
        benign = np.asarray(weights[int(row)], dtype=np.float32).copy()
        stego, ber, rel = embed_one(benign, int(row), condition, ref_rms, seed)
        raw_rows.extend((benign, stego))
        labels.extend((0, 1))
        records.append({"row_index": int(row), "relative_l2": float(rel), "ber": ber,
                        "layout_scope": condition.get("layout_scope", "not_applicable"),
                        "layout_seed_row_index": 0 if condition.get("kind") == "qim" else None})
    imgs = converter(np.stack(raw_rows).astype(np.float32, copy=False))
    labels_arr = np.asarray(labels, dtype=np.int64)
    if imgs.shape != (2 * len(rows), EXPECTED_IMSIZE, EXPECTED_IMSIZE) or not np.isfinite(imgs).all():
        raise ValueError(f"Bad GF image batch: {imgs.shape}")
    for i, rec in enumerate(records):
        diff = np.asarray(imgs[2*i+1], dtype=np.float64) - np.asarray(imgs[2*i], dtype=np.float64)
        rec["gf_changed_pixel_fraction"] = float(np.mean(diff != 0.0))
        rec["gf_mean_abs_delta"] = float(np.mean(np.abs(diff)))
        rec["gf_rms_delta"] = float(np.sqrt(np.mean(diff * diff)))
    return imgs, labels_arr, records


def embeddings(model: Any, images: np.ndarray, batch_size: int = 128):
    chunks = [np.asarray(model.get_embeddings(images[i:i+batch_size]), dtype=np.float32)
              for i in range(0, len(images), batch_size)]
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite embeddings")
    return out


def paired_auc(rows: pd.DataFrame, identity_indices: np.ndarray) -> float:
    chosen = rows.iloc[identity_indices]
    y = np.tile(np.array([0, 1], dtype=np.int64), len(chosen))
    scores = np.column_stack([chosen["benign_score"].to_numpy(),
                              chosen["stego_score"].to_numpy()]).reshape(-1)
    return float(roc_auc_score(y, scores))


def bootstrap_summary(score_df: pd.DataFrame, repeats: int, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.Generator(np.random.PCG64(seed))
    rows_out = []
    methods = sorted(score_df["method"].unique())
    for method in methods:
        pivot = {cond: {int(rep): sub.sort_values("row_index").reset_index(drop=True)
                        for rep, sub in score_df.loc[(score_df.method == method) &
                                                     (score_df.condition == cond)].groupby("repeat")}
                 for cond in ("XLSB23", "QIM_sharedkey_r179_g0p52")}
        eval_n = len(next(iter(pivot["XLSB23"].values())))
        auc_samples = {cond: [] for cond in pivot}
        delta_samples = []
        reps = np.arange(repeats)
        for _ in range(n_boot):
            sampled_reps = rng.choice(reps, size=repeats, replace=True)
            sampled_ids = rng.integers(0, eval_n, size=eval_n)
            auc_this = {cond: [] for cond in pivot}
            for rep in sampled_reps:
                for cond in pivot:
                    auc_this[cond].append(paired_auc(pivot[cond][int(rep)], sampled_ids))
            means = {cond: float(np.mean(vals)) for cond, vals in auc_this.items()}
            for cond, val in means.items():
                auc_samples[cond].append(val)
            delta_samples.append(means["QIM_sharedkey_r179_g0p52"] - means["XLSB23"])
        for cond, vals in auc_samples.items():
            rows_out.append({"method": method, "quantity": f"{cond}_AUROC",
                             "bootstrap_mean": float(np.mean(vals)),
                             "ci95_low": float(np.quantile(vals, 0.025)),
                             "ci95_high": float(np.quantile(vals, 0.975)),
                             "bootstrap_replicates": n_boot, "n_fit_repeats": repeats,
                             "resampling": "paired evaluation identities and fit repeats"})
        rows_out.append({"method": method, "quantity": "QIM_shared_minus_XLSB_AUROC",
                         "bootstrap_mean": float(np.mean(delta_samples)),
                         "ci95_low": float(np.quantile(delta_samples, 0.025)),
                         "ci95_high": float(np.quantile(delta_samples, 0.975)),
                         "bootstrap_replicates": n_boot, "n_fit_repeats": repeats,
                         "resampling": "paired evaluation identities and fit repeats"})
    return pd.DataFrame(rows_out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT_E4_DATA_DIR / "weights.npy")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--calibration-models", type=int, default=200)
    p.add_argument("--evaluation-models", type=int, default=500)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bootstrap-replicates", type=int, default=2000)
    p.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    a = p.parse_args()
    if not 2 <= a.repeats <= 10:
        raise ValueError("--repeats must be between 2 and 10")
    if a.calibration_models < 50 or a.evaluation_models < 100:
        raise ValueError("Use at least 50 calibration and 100 evaluation identities")
    if a.bootstrap_replicates < 200:
        raise ValueError("Use at least 200 bootstrap replicates")
    out = a.out_dir.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    weights_path = a.weights.expanduser().resolve(strict=True)
    manifest_path = a.manifest.expanduser().resolve(strict=True)
    weights, train, ref_rms = load_train(weights_path, manifest_path)
    support_pool, cal_rows, eval_rows = partition(train, a.seed, a.calibration_models, a.evaluation_models)
    if len(support_pool) < a.repeats * 3:
        raise ValueError("Insufficient disjoint TRAIN support identities for requested repeats")
    # Fixed disjoint calibration/evaluation identities; new, non-overlapping support trio per fit.
    support_order = np.random.Generator(np.random.PCG64(a.seed + 10000)).permutation(support_pool)
    support_by_repeat = [support_order[i*3:(i+1)*3].astype(np.int64) for i in range(a.repeats)]
    support_flat = np.concatenate(support_by_repeat)
    if len(set(support_flat) & set(cal_rows)) or len(set(support_flat) & set(eval_rows)):
        raise AssertionError("Support overlaps calibration/evaluation")
    converter = upstream_gf_converter(imsize=EXPECTED_IMSIZE)

    config = {
        "purpose": "E4 TRAIN-only replication of QIM shared-key positive control; exploratory, not independent-cohort confirmation",
        "comparison": "X-LSB X=23 versus QIM gamma=0.52, repetitions=179, shared keyed positions+dithers, per-checkpoint payload",
        "shared_layout_semantics": "layout derived with row_index=0 for every checkpoint; inert payload remains derived from each source row_index",
        "conditions": list(CONDITIONS), "qim_gamma": QIM_GAMMA, "qim_repetitions": QIM_REPETITIONS,
        "x_lsb_x": XLSB_X, "train_reference_rms_median": ref_rms,
        "train_identities": int(len(train)), "support_rows_by_repeat": [x.tolist() for x in support_by_repeat],
        "calibration_rows": cal_rows.tolist(), "evaluation_rows": eval_rows.tolist(),
        "repeats": a.repeats, "seed": a.seed, "epochs": a.epochs,
        "weights_sha256": sha256_file(weights_path), "manifest_sha256": sha256_file(manifest_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "qim_source_sha256": sha256_file(PROJECT_ROOT / "scripts/e4/qim_embedding.py"),
        "project_commit": git_value("rev-parse", "HEAD"),
        "upstream_modelxray_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        "validation_test_vectors_accessed": False,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    import tensorflow as tf
    from model_xray.fsl.train import train_fsl
    from model_xray.models.siamese import MyThresholdCallback

    metrics_rows, score_rows, representation_rows = [], [], []
    for repeat, support_rows in enumerate(support_by_repeat):
        fit_seed = int(a.seed + 1000 * repeat)
        for cond in CONDITIONS:
            name = cond["name"]
            print(f"\n[{name}] repeat={repeat:02d}/{a.repeats-1:02d}; support={support_rows.tolist()}", flush=True)
            sup_img, sup_y, sup_rec = build_pairs(weights, support_rows, condition=cond, ref_rms=ref_rms, converter=converter, seed=a.seed)
            cal_img, cal_y, cal_rec = build_pairs(weights, cal_rows, condition=cond, ref_rms=ref_rms, converter=converter, seed=a.seed)
            eval_img, eval_y, eval_rec = build_pairs(weights, eval_rows, condition=cond, ref_rms=ref_rms, converter=converter, seed=a.seed)
            for split_name, recs in (("support", sup_rec), ("calibration", cal_rec), ("evaluation", eval_rec)):
                for rec in recs:
                    representation_rows.append({"repeat": repeat, "condition": name, "split": split_name, **rec})

            random.seed(fit_seed)
            np.random.seed(fit_seed)
            tf.keras.utils.set_random_seed(fit_seed)
            callback = MyThresholdCallback(ub_mode=True, threshold_lower=0.1, threshold_upper=0.4)
            model = None
            started = time.monotonic()
            try:
                model = train_fsl(
                    sup_img, sup_y, model_arch="osl_siamese_cnn", imsize=EXPECTED_IMSIZE,
                    mode="ub", epochs=a.epochs, batch_size=16, lr=6e-5, dist="l2",
                    dropout_rate=0.5, triplets_per_class=10, callbacks=[callback], verbose=a.verbose,
                )
                sup_emb = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
                sup_labels = np.asarray(model.train_data["y"], dtype=np.int64)
                cal_emb = embeddings(model, cal_img)
                eval_emb = embeddings(model, eval_img)
                cal_scores = compute_margin_scores(cal_emb, sup_emb, sup_labels)
                eval_scores = compute_margin_scores(eval_emb, sup_emb, sup_labels)
                history = getattr(getattr(model, "history", None), "history", {})
                epochs_run = len(history.get("loss", []))

                for method in ("centroid", "nn"):
                    threshold = float(select_threshold_max_tpr_at_fpr(cal_y, cal_scores[method], TARGET_FPR)["threshold"])
                    zero = calc_binary_metrics(eval_y, eval_scores[method], 0.0)
                    calibrated = calc_binary_metrics(eval_y, eval_scores[method], threshold)
                    metrics_rows.append({
                        "repeat": repeat, "fit_seed": fit_seed, "condition": name, "method": method,
                        "n_fits": 1, "epochs_run": epochs_run,
                        "mean_relative_l2_support": float(np.mean([r["relative_l2"] for r in sup_rec])),
                        "mean_relative_l2_calibration": float(np.mean([r["relative_l2"] for r in cal_rec])),
                        "mean_relative_l2_evaluation": float(np.mean([r["relative_l2"] for r in eval_rec])),
                        "mean_gf_changed_pixel_fraction_evaluation": float(np.mean([r["gf_changed_pixel_fraction"] for r in eval_rec])),
                        "mean_gf_rms_delta_evaluation": float(np.mean([r["gf_rms_delta"] for r in eval_rec])),
                        "eval_auroc": zero["auroc"], "eval_auprc": zero["auprc"],
                        "eval_balanced_accuracy_at_zero": zero["balanced_accuracy"],
                        "eval_fpr_at_cal_fpr_0p05": calibrated["fpr"],
                        "eval_tpr_at_cal_fpr_0p05": calibrated["recall"],
                        "eval_fnr_at_cal_fpr_0p05": calibrated["fnr"],
                        "calibration_threshold_fpr_0p05": threshold,
                        "exact_qim_recovery_evaluation": float(np.mean([r["ber"] == 0.0 for r in eval_rec])) if cond["kind"] == "qim" else float("nan"),
                        "elapsed_sec": round(time.monotonic() - started, 3),
                    })
                    for i, rec in enumerate(eval_rec):
                        score_rows.append({
                            "repeat": repeat, "condition": name, "method": method,
                            "row_index": int(rec["row_index"]),
                            "benign_score": float(eval_scores[method][2*i]),
                            "stego_score": float(eval_scores[method][2*i+1]),
                            "paired_score_delta": float(eval_scores[method][2*i+1] - eval_scores[method][2*i]),
                            "relative_l2": float(rec["relative_l2"]),
                            "gf_changed_pixel_fraction": float(rec["gf_changed_pixel_fraction"]),
                            "gf_rms_delta": float(rec["gf_rms_delta"]),
                        })
                print(f"[{name}] repeat={repeat:02d} done epochs={epochs_run} elapsed={time.monotonic()-started:.1f}s", flush=True)
            finally:
                if model is not None:
                    del model
                tf.keras.backend.clear_session()
                gc.collect()

            # Persist incrementally so an interrupted campaign retains completed fits.
            pd.DataFrame(metrics_rows).to_csv(out / "metrics_per_fit.csv", index=False, lineterminator="\n")
            pd.DataFrame(score_rows).to_csv(out / "paired_scores_per_identity.csv", index=False, lineterminator="\n")
            pd.DataFrame(representation_rows).to_csv(out / "representation_audit.csv", index=False, lineterminator="\n")

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(out / "metrics_per_fit.csv", index=False, lineterminator="\n")
    aggregate = metrics.groupby(["condition", "method"], as_index=False).agg(
        n_fits=("eval_auroc", "count"), auroc_mean=("eval_auroc", "mean"), auroc_sd=("eval_auroc", "std"),
        auprc_mean=("eval_auprc", "mean"), balanced_accuracy_mean=("eval_balanced_accuracy_at_zero", "mean"),
        fpr_mean=("eval_fpr_at_cal_fpr_0p05", "mean"), tpr_mean=("eval_tpr_at_cal_fpr_0p05", "mean"),
        fnr_mean=("eval_fnr_at_cal_fpr_0p05", "mean"), l2_mean=("mean_relative_l2_evaluation", "mean"),
        gf_changed_pixel_fraction_mean=("mean_gf_changed_pixel_fraction_evaluation", "mean"),
    )
    aggregate.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    scores = pd.DataFrame(score_rows)
    ci = bootstrap_summary(scores, a.repeats, a.bootstrap_replicates, a.seed + 987654)
    ci.to_csv(out / "bootstrap_ci.csv", index=False, lineterminator="\n")
    print("\nTRAIN-ONLY SHARED-KEY QIM REPLICATION SUMMARY")
    print(aggregate.to_string(index=False), flush=True)
    print("\nBOOTSTRAP CIs (paired identities and fit repeats)")
    print(ci.to_string(index=False), flush=True)
    print(f"\nOutput: {out}")
    print("No E4 validation/test weight vectors were indexed.")


if __name__ == "__main__":
    main()
