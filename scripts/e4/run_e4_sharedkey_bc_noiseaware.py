#!/usr/bin/env python3
"""TRAIN-only paired E4 v2 experiment: clean (B) vs noise-aware (C).

Uses scalar dithered QIM with shared secret layout (positions+dithers shared
across checkpoints; inert payload remains checkpoint-specific), gamma=0.52,
179 repetitions. Splits E4 TRAIN identities into disjoint support, calibration
and evaluation pools. Calibration identities are used only to set the 5% FPR
threshold; evaluation identities are separate. No validation/test vectors are
indexed.

B is trained on clean QIM pairs. C is trained on paired benign/stego examples
with one support identity at each of eta in {0, 0.01, 0.02}. Both are evaluated
on the same evaluation identities at eta in {0, 0.005, 0.01, 0.02}, using the
same deterministic AWGN realization per identity/eta for both detectors.

This is a TRAIN-only internal v2 experiment, not an independent-cohort
confirmation. It does not overwrite or alter the frozen E4 v1 protocol.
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
from types import SimpleNamespace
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

from scripts.e4.qim_embedding import (  # noqa: E402
    embed_qim, generate_inert_payload, decode_qim, relative_l2,
)
from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    DEFAULT_E4_DATA_DIR, EXPECTED_IMSIZE, EXPECTED_N_WEIGHTS, upstream_gf_converter,
)
from scripts.e4.run_qim_awgn_pilot import sample_awgn, apply_awgn  # noqa: E402
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    calc_binary_metrics, compute_margin_scores, select_threshold_max_tpr_at_fpr,
    verify_live_vs_exported,
)
from scripts.e4.run_detectors_bc_qim import export_detector_fit  # noqa: E402
from model_xray.baselines.byte_attack import attacked_weights  # noqa: E402

N_BITS = 16
QIM_MASTER_SEED = 2026
QIM_KEY_REPEAT = 0
QIM_LAYOUT_ROW_INDEX = 0  # shared positions/dithers across all checkpoint identities
QIM_REPETITIONS = 179
QIM_GAMMA = 0.52
XLSB_X = 23
TARGET_FPR = 0.05
TRAIN_ETAS_C = (0.0, 0.01, 0.02)
EVAL_ETAS = (0.0, 0.005, 0.01, 0.02)
NOISE_MASTER_SEED = 20261211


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


def allocate(total: int, sizes: dict[str, int]) -> dict[str, int]:
    denom = sum(sizes.values())
    exact = {k: total * v / denom for k, v in sizes.items()}
    out = {k: int(np.floor(v)) for k, v in exact.items()}
    left = total - sum(out.values())
    order = sorted(sizes, key=lambda k: (exact[k] - out[k], sizes[k], k), reverse=True)
    for k in order[:left]:
        out[k] += 1
    return out


def load_train(weights_path: Path, manifest_path: Path):
    manifest = pd.read_csv(
        manifest_path,
        dtype={"model_id": str, "checkpoint_sha256": str, "source_pool": str, "split": str},
    )
    required = {"row_index", "model_id", "checkpoint_sha256", "source_pool", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(int)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)
    if manifest["row_index"].tolist() != list(range(len(manifest))):
        raise ValueError("Manifest row_index must be contiguous 0..N-1")
    if manifest["model_id"].duplicated().any() or manifest["checkpoint_sha256"].duplicated().any():
        raise ValueError("Duplicate model_id/checkpoint_sha256 in manifest")
    if set(manifest["split"].astype(str)) != {"train", "val", "test"}:
        raise ValueError("Manifest must contain train/val/test splits")

    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.shape != (len(manifest), EXPECTED_N_WEIGHTS) or weights.dtype != np.float32:
        raise ValueError(
            f"Expected float32 weights shape (N,{EXPECTED_N_WEIGHTS}), got {weights.shape}/{weights.dtype}"
        )
    train = manifest.loc[manifest["split"].astype(str) == "train"].copy().reset_index(drop=True)
    if len(train) < 3 + 50 + 100:
        raise ValueError("Too few E4 TRAIN identities for disjoint support/calibration/evaluation")

    # Reference scale is computed exclusively from TRAIN vectors.
    rms = []
    for idx in train["row_index"].to_numpy(dtype=np.int64):
        w = np.asarray(weights[int(idx)], dtype=np.float64)
        if not np.isfinite(w).all():
            raise ValueError(f"Non-finite TRAIN vector row={idx}")
        rms.append(float(np.sqrt(np.mean(w * w, dtype=np.float64))))
    ref_rms = float(np.median(np.asarray(rms, dtype=np.float64)))
    if not np.isfinite(ref_rms) or ref_rms <= 0:
        raise ValueError("Invalid TRAIN-only median checkpoint RMS")
    return weights, train, ref_rms


def partition_train(train: pd.DataFrame, seed: int, n_cal: int, n_eval: int):
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = {
        str(k): rng.permutation(v["row_index"].to_numpy(dtype=np.int64))
        for k, v in train.groupby("source_pool", sort=True)
    }
    cal_alloc = allocate(n_cal, {k: len(v) for k, v in groups.items()})
    cal_parts, remaining = [], {}
    for key, values in groups.items():
        cal_parts.append(values[:cal_alloc[key]])
        remaining[key] = values[cal_alloc[key]:]
    cal_rows = rng.permutation(np.concatenate(cal_parts))
    eval_alloc = allocate(n_eval, {k: len(v) for k, v in remaining.items()})
    eval_parts, support_parts = [], []
    for key, values in remaining.items():
        eval_parts.append(values[:eval_alloc[key]])
        support_parts.append(values[eval_alloc[key]:])
    support_pool = rng.permutation(np.concatenate(support_parts))
    eval_rows = rng.permutation(np.concatenate(eval_parts))
    return support_pool, cal_rows, eval_rows


def lookup_meta(train: pd.DataFrame) -> dict[int, dict[str, str]]:
    return {
        int(r.row_index): {
            "model_id": str(r.model_id),
            "checkpoint_sha256": str(r.checkpoint_sha256),
            "source_pool": str(r.source_pool),
            "split": "train",
        }
        for r in train.itertuples(index=False)
    }


def qim_stego(benign: np.ndarray, row_index: int, ref_rms: float):
    bits = generate_inert_payload(
        N_BITS, master_seed=QIM_MASTER_SEED, repeat=QIM_KEY_REPEAT, row_index=int(row_index)
    )
    delta = QIM_GAMMA * ref_rms
    stego = embed_qim(
        benign, bits, delta=delta, repetitions=QIM_REPETITIONS,
        master_seed=QIM_MASTER_SEED, repeat=QIM_KEY_REPEAT,
        row_index=QIM_LAYOUT_ROW_INDEX,
    )
    return np.asarray(stego, dtype=np.float32), bits, delta


def build_pair_batch(
    weights: np.ndarray,
    rows: np.ndarray,
    *,
    train: pd.DataFrame,
    ref_rms: float,
    eta_by_row: dict[int, float] | None,
    default_eta: float,
    noise_repeat: int,
    noise_master_seed: int,
    converter: Any,
    split_name: str,
    fit_repeat: int,
):
    meta = lookup_meta(train)
    raw, labels, records = [], [], []
    for row_raw in np.asarray(rows, dtype=np.int64):
        row = int(row_raw)
        if row not in meta:
            raise PermissionError(f"Attempted non-TRAIN row access: {row}")
        benign = np.asarray(weights[row], dtype=np.float32).copy()
        if benign.shape != (EXPECTED_N_WEIGHTS,) or not np.isfinite(benign).all():
            raise ValueError(f"Invalid TRAIN vector at row_index={row}")
        stego_clean, bits, delta = qim_stego(benign, row, ref_rms)
        eta = float(eta_by_row[row]) if eta_by_row is not None else float(default_eta)
        sigma = eta * ref_rms
        noise = sample_awgn(
            benign.size, sigma=sigma, master_seed=noise_master_seed,
            repeat=int(noise_repeat), row_index=row, noise_ratio=eta,
        )
        benign_noisy = apply_awgn(benign, noise)
        stego_noisy = apply_awgn(stego_clean, noise)
        decoded = decode_qim(
            stego_noisy, n_bits=N_BITS, delta=delta, repetitions=QIM_REPETITIONS,
            master_seed=QIM_MASTER_SEED, repeat=QIM_KEY_REPEAT,
            row_index=QIM_LAYOUT_ROW_INDEX,
        )
        ber = float(np.count_nonzero(bits != decoded) / N_BITS)
        raw.extend((benign_noisy, stego_noisy))
        labels.extend((0, 1))
        records.append({
            "row_index": row,
            "model_id": meta[row]["model_id"],
            "checkpoint_sha256": meta[row]["checkpoint_sha256"],
            "source_pool": meta[row]["source_pool"],
            "split": split_name,
            "repeat": int(fit_repeat),
            "eta": eta,
            "sigma": sigma,
            "delta_absolute": delta,
            "relative_l2_clean_qim": relative_l2(benign, stego_clean),
            "decoder_ber_noisy": ber,
            "exact_recovery_noisy": int(ber == 0.0),
            "payload_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
            "noise_sha256": hashlib.sha256(noise.tobytes()).hexdigest(),
            "layout_scope": "shared_across_checkpoints",
            "layout_row_index": QIM_LAYOUT_ROW_INDEX,
        })
    images = converter(np.stack(raw).astype(np.float32, copy=False))
    labels_arr = np.asarray(labels, dtype=np.int64)
    if images.shape != (2 * len(rows), EXPECTED_IMSIZE, EXPECTED_IMSIZE):
        raise ValueError(f"Unexpected GF image shape: {images.shape}")
    if labels_arr.tolist() != [v for _ in rows for v in (0, 1)]:
        raise AssertionError("Unexpected support/evaluation label order")
    if not np.isfinite(images).all():
        raise FloatingPointError("Non-finite GF representation")
    for i, rec in enumerate(records):
        diff = images[2*i+1].astype(np.float64) - images[2*i].astype(np.float64)
        rec["gf_changed_pixel_fraction"] = float(np.mean(diff != 0.0))
        rec["gf_rms_delta"] = float(np.sqrt(np.mean(diff * diff)))
    return images, labels_arr, records


def embed_in_batches(model: Any, images: np.ndarray, batch_size: int = 128):
    pieces = []
    for start in range(0, len(images), batch_size):
        part = np.asarray(model.get_embeddings(images[start:start+batch_size]), dtype=np.float32)
        if not np.isfinite(part).all():
            raise FloatingPointError("Non-finite model embeddings")
        pieces.append(part)
    return np.concatenate(pieces, axis=0)


def save_csv_append(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    write_header = not path.exists()
    frame.to_csv(path, mode="a", header=write_header, index=False, lineterminator="\n")


def fit_complete(path: Path) -> bool:
    required = (
        "embedding_backbone.keras", "embedding_backbone.weights.h5",
        "normalization_params.npz", "normalization_params.json",
        "support_artifacts.npz", "support_manifest.csv",
        "validation_thresholds.json", "training_history.json",
        "fit_config.json", "validation_predictions.csv",
    )
    return path.is_dir() and all((path / name).is_file() for name in required)


def train_one_detector(
    *, detector: str, repeat: int, fit_seed: int, support_rows: np.ndarray,
    support_etas: dict[int, float], calibration_images: np.ndarray,
    calibration_labels: np.ndarray, calibration_records: list[dict],
    eval_images_by_eta: dict[float, np.ndarray], eval_labels: np.ndarray,
    eval_records_by_eta: dict[float, list[dict]], converter: Any,
    weights: np.ndarray, train: pd.DataFrame, ref_rms: float,
    out_dir: Path, run_config: dict, epochs: int, verbose: int,
):
    import tensorflow as tf
    from model_xray.fsl.train import train_fsl
    from model_xray.models.siamese import MyThresholdCallback

    fit_dir = out_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
    fit_dir.parent.mkdir(parents=True, exist_ok=True)
    if fit_complete(fit_dir):
        print(f"[Detector {detector}] fit_{repeat:02d} already complete; skipping", flush=True)
        return [], [], []
    if fit_dir.exists():
        raise RuntimeError(f"Incomplete fit directory already exists: {fit_dir}")

    eta_mapping = support_etas if detector == "C" else {int(r): 0.0 for r in support_rows}
    support_images, support_labels, support_records = build_pair_batch(
        weights, support_rows, train=train, ref_rms=ref_rms,
        eta_by_row=eta_mapping, default_eta=0.0,
        noise_repeat=10000 + repeat,
        noise_master_seed=NOISE_MASTER_SEED + 1000,
        converter=converter, split_name="train_support", fit_repeat=repeat,
    )
    # Match the exact six-example few-shot data contract of the upstream E4 runner.
    if support_images.shape != (6, 100, 100) or support_labels.tolist() != [0, 1, 0, 1, 0, 1]:
        raise ValueError("Support set must be six alternating benign/stego GF images")
    support_manifest_records = []
    for i, rec in enumerate(support_records):
        for label, example_type in ((0, "benign"), (1, "stego")):
            # Keep one manifest record per support image, aligned to alternating labels.
            support_manifest_records.append({
                **rec, "example_index": 2*i + label, "support_position": i,
                "example_type": example_type, "label": label,
                "training_eta": float(rec["eta"]),
            })
    support_manifest = pd.DataFrame(support_manifest_records)
    support_ds = SimpleNamespace(
        detector=detector, repeat=repeat, fit_seed=fit_seed,
        images=support_images, labels=support_labels,
        records=support_manifest_records,
        noise_sha256_by_position=[str(r["noise_sha256"]) for r in support_records],
        images_sha256=hashlib.sha256(np.ascontiguousarray(support_images).tobytes()).hexdigest(),
    )

    random.seed(fit_seed)
    np.random.seed(fit_seed)
    tf.keras.utils.set_random_seed(fit_seed)
    callback = MyThresholdCallback(ub_mode=True, threshold_lower=0.1, threshold_upper=0.4)
    started = time.monotonic()
    model = None
    metrics_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    try:
        model = train_fsl(
            support_images, support_labels,
            model_arch="osl_siamese_cnn", imsize=EXPECTED_IMSIZE, mode="ub",
            epochs=epochs, batch_size=16, lr=6e-5, dist="l2",
            dropout_rate=0.5, triplets_per_class=10,
            callbacks=[callback], verbose=verbose,
        )
        support_embeddings = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
        support_y = np.asarray(model.train_data["y"], dtype=np.int64)
        cal_emb = embed_in_batches(model, calibration_images)
        cal_scores = compute_margin_scores(cal_emb, support_embeddings, support_y)
        thresholds: dict[str, Any] = {
            "calibration_source": "E4 TRAIN-only disjoint calibration identities; eta=0",
            "target_fpr": TARGET_FPR,
            "qim_gamma": QIM_GAMMA,
            "qim_repetitions": QIM_REPETITIONS,
            "layout_scope": "shared_across_checkpoints",
            "methods": {},
        }
        threshold_lookup: dict[str, float] = {}
        cal_pred_rows = []
        for method in ("centroid", "nn"):
            selected = select_threshold_max_tpr_at_fpr(
                calibration_labels, cal_scores[method], TARGET_FPR
            )
            threshold = float(selected["threshold"])
            threshold_lookup[method] = threshold
            thresholds[method] = {"fpr_0.05": {**selected, "threshold": threshold}}
            cal_metrics = calc_binary_metrics(calibration_labels, cal_scores[method], threshold)
            thresholds["methods"][method] = {
                "threshold": threshold,
                "calibration_metrics_at_threshold": cal_metrics,
            }
            for i, label in enumerate(calibration_labels):
                rec = calibration_records[i // 2]
                score = float(cal_scores[method][i])
                cal_pred_rows.append({
                    "detector": detector, "repeat": repeat, "fit_seed": fit_seed,
                    "method": method, "row_index": int(rec["row_index"]),
                    "example_type": "benign" if int(label) == 0 else "stego",
                    "label": int(label), "score_margin": score,
                    "threshold_fpr_0.05": threshold,
                    "prediction_fpr_0.05": int(score > threshold),
                    "calibration_eta": 0.0,
                })

        history_obj = getattr(model, "history", None)
        history_raw = getattr(history_obj, "history", {}) if history_obj is not None else {}
        history = {str(k): [float(v) for v in values] for k, values in history_raw.items()}
        epochs_run = len(history.get("loss", []))
        training_history = {
            "mode": "ub", "epochs_requested": int(epochs), "epochs_run": int(epochs_run),
            "last_loss": float(callback.last_loss) if callback.last_loss is not None else None,
            "history": history, "elapsed_sec": round(time.monotonic() - started, 3),
        }
        fit_cfg = {
            **run_config, "detector": detector, "repeat": repeat,
            "fit_seed": fit_seed, "support_rows": [int(x) for x in support_rows],
            "support_training_eta_by_row": {str(k): float(v) for k, v in eta_mapping.items()},
            "support_images_sha256": support_ds.images_sha256,
            "calibration_images_sha256": hashlib.sha256(np.ascontiguousarray(calibration_images).tobytes()).hexdigest(),
        }
        export_detector_fit(
            detector=detector, model=model, fit_dir=fit_dir, repeat=repeat,
            fit_seed=fit_seed, support_dataset=support_ds,
            validation_thresholds=thresholds,
            validation_predictions=pd.DataFrame(cal_pred_rows),
            training_history=training_history, fit_config=fit_cfg,
        )
        verify_live_vs_exported(
            live_model=model, fit_dir=fit_dir,
            probe_images=calibration_images[: min(32, len(calibration_images))], atol=1e-5,
        )

        for eta, eval_images in eval_images_by_eta.items():
            eval_emb = embed_in_batches(model, eval_images)
            eval_scores = compute_margin_scores(eval_emb, support_embeddings, support_y)
            records = eval_records_by_eta[float(eta)]
            labels_eta = eval_labels
            for method in ("centroid", "nn"):
                threshold = threshold_lookup[method]
                met = calc_binary_metrics(labels_eta, eval_scores[method], threshold)
                metrics_rows.append({
                    "detector": detector, "repeat": repeat, "fit_seed": fit_seed,
                    "method": method, "evaluation_eta": float(eta),
                    "n_fits": 1, "epochs_run": epochs_run,
                    "auroc": float(met["auroc"]), "auprc": float(met["auprc"]),
                    "balanced_accuracy": float(met["balanced_accuracy"]),
                    "fpr": float(met["fpr"]), "tpr": float(met["recall"]),
                    "fnr": float(met["fnr"]), "threshold": threshold,
                    "calibration_fpr": float(thresholds["methods"][method]["calibration_metrics_at_threshold"]["fpr"]),
                    "calibration_tpr": float(thresholds["methods"][method]["calibration_metrics_at_threshold"]["recall"]),
                    "mean_relative_l2_clean_qim": float(np.mean([r["relative_l2_clean_qim"] for r in records])),
                    "mean_decoder_ber": float(np.mean([r["decoder_ber_noisy"] for r in records])),
                    "exact_recovery_rate": float(np.mean([r["exact_recovery_noisy"] for r in records])),
                })
                for i, rec in enumerate(records):
                    score_rows.append({
                        "detector": detector, "repeat": repeat, "fit_seed": fit_seed,
                        "method": method, "evaluation_eta": float(eta),
                        "row_index": int(rec["row_index"]),
                        "benign_score": float(eval_scores[method][2*i]),
                        "stego_score": float(eval_scores[method][2*i+1]),
                        "paired_score_delta": float(eval_scores[method][2*i+1] - eval_scores[method][2*i]),
                        "threshold": threshold,
                        "relative_l2_clean_qim": float(rec["relative_l2_clean_qim"]),
                        "decoder_ber_noisy": float(rec["decoder_ber_noisy"]),
                    })
        for rec in support_records:
            audit_rows.append({"detector": detector, "repeat": repeat, "split": "support", **rec})
        for rec in calibration_records:
            audit_rows.append({"detector": detector, "repeat": repeat, "split": "calibration", **rec})
        for eta, recs in eval_records_by_eta.items():
            for rec in recs:
                audit_rows.append({"detector": detector, "repeat": repeat, "split": "evaluation", **rec})

        print(
            f"[Detector {detector}] repeat={repeat:02d} complete; epochs={epochs_run}; "
            f"elapsed={time.monotonic()-started:.1f}s", flush=True,
        )
    finally:
        if model is not None:
            del model
        tf.keras.backend.clear_session()
        gc.collect()
    return metrics_rows, score_rows, audit_rows


def paired_bootstrap(scores: pd.DataFrame, repeats: int, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for method in sorted(scores["method"].unique()):
        for eta in sorted(scores["evaluation_eta"].unique()):
            subset = scores.loc[(scores.method == method) & (scores.evaluation_eta == eta)]
            by_det_rep = {}
            for det in ("B", "C"):
                by_det_rep[det] = {
                    int(rep): df.sort_values("row_index").reset_index(drop=True)
                    for rep, df in subset.loc[subset.detector == det].groupby("repeat")
                }
            available = sorted(set(by_det_rep["B"]) & set(by_det_rep["C"]))
            if len(available) != repeats:
                raise ValueError(f"Expected {repeats} paired repeats for {method} eta={eta}, got {available}")
            n_ids = len(by_det_rep["B"][available[0]])
            if any(len(by_det_rep[d][r]) != n_ids for d in ("B", "C") for r in available):
                raise ValueError("Unequal evaluation identity counts across paired fits")
            delta_samples = []
            auc_b_samples, auc_c_samples = [], []
            for _ in range(n_boot):
                sampled_repeats = rng.choice(available, size=repeats, replace=True)
                sampled_ids = rng.integers(0, n_ids, size=n_ids)
                aucs = {"B": [], "C": []}
                for rep in sampled_repeats:
                    for det in ("B", "C"):
                        frame = by_det_rep[det][int(rep)].iloc[sampled_ids]
                        y = np.tile(np.array([0, 1], dtype=np.int64), len(frame))
                        s = np.column_stack((frame.benign_score.to_numpy(), frame.stego_score.to_numpy())).reshape(-1)
                        aucs[det].append(float(roc_auc_score(y, s)))
                mean_b, mean_c = float(np.mean(aucs["B"])), float(np.mean(aucs["C"]))
                auc_b_samples.append(mean_b)
                auc_c_samples.append(mean_c)
                delta_samples.append(mean_c - mean_b)
            for name, vals in (("B_AUROC", auc_b_samples), ("C_AUROC", auc_c_samples), ("C_minus_B_AUROC", delta_samples)):
                out.append({
                    "method": method, "evaluation_eta": float(eta), "quantity": name,
                    "bootstrap_mean": float(np.mean(vals)),
                    "ci95_low": float(np.quantile(vals, 0.025)),
                    "ci95_high": float(np.quantile(vals, 0.975)),
                    "bootstrap_replicates": int(n_boot), "fit_repeats": repeats,
                    "resampling": "paired fit repeats and paired evaluation checkpoint identities",
                })
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT_E4_DATA_DIR / "weights.npy")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--calibration-models", type=int, default=200)
    p.add_argument("--evaluation-models", type=int, default=500)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261212)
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
    protocol_path = PROJECT_ROOT / "manifests/e4/e4_protocol_final.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        source_cfg = protocol.get("source_dataset", {})
        actual_weights_sha = sha256_file(weights_path)
        actual_manifest_sha = sha256_file(manifest_path)
        if source_cfg.get("weights_sha256") and actual_weights_sha != source_cfg["weights_sha256"]:
            raise ValueError("E4 weights SHA-256 does not match the frozen source protocol")
        if source_cfg.get("source_manifest_sha256") and actual_manifest_sha != source_cfg["source_manifest_sha256"]:
            raise ValueError("E4 source manifest SHA-256 does not match the frozen source protocol")
        split_sizes = source_cfg.get("split_sizes", {})
        if split_sizes:
            actual_sizes = {
                "train": int((train["split"].astype(str) == "train").sum()),
                "validation": int((pd.read_csv(manifest_path, usecols=["split"])["split"].astype(str) == "val").sum()),
                "test": int((pd.read_csv(manifest_path, usecols=["split"])["split"].astype(str) == "test").sum()),
            }
            for key, actual in actual_sizes.items():
                if key in split_sizes and int(split_sizes[key]) != int(actual):
                    raise ValueError(f"E4 split size mismatch for {key}: {actual} != {split_sizes[key]}")
    support_pool, cal_rows, eval_rows = partition_train(
        train, a.seed, a.calibration_models, a.evaluation_models
    )
    if len(support_pool) < a.repeats * 3:
        raise ValueError("Insufficient disjoint TRAIN support identities for requested repeats")
    support_order = np.random.Generator(np.random.PCG64(a.seed + 10000)).permutation(support_pool)
    support_by_repeat = [support_order[i*3:(i+1)*3].astype(np.int64) for i in range(a.repeats)]
    support_flat = np.concatenate(support_by_repeat)
    if len(np.unique(support_flat)) != len(support_flat):
        raise AssertionError("Support identities are reused across fit repeats")
    if set(support_flat) & set(cal_rows) or set(support_flat) & set(eval_rows) or set(cal_rows) & set(eval_rows):
        raise AssertionError("Support/calibration/evaluation identity overlap")

    meta = lookup_meta(train)
    converter = upstream_gf_converter(imsize=EXPECTED_IMSIZE)
    # Fixed disjoint calibration dataset, eta=0; only used to set thresholds.
    cal_images, cal_labels, cal_records = build_pair_batch(
        weights, cal_rows, train=train, ref_rms=ref_rms,
        eta_by_row=None, default_eta=0.0, noise_repeat=30000,
        noise_master_seed=NOISE_MASTER_SEED + 2000,
        converter=converter, split_name="train_calibration", fit_repeat=-1,
    )
    eval_images_by_eta, eval_records_by_eta = {}, {}
    for eta_idx, eta in enumerate(EVAL_ETAS):
        imgs, labels, records = build_pair_batch(
            weights, eval_rows, train=train, ref_rms=ref_rms,
            eta_by_row=None, default_eta=float(eta),
            noise_repeat=40000 + eta_idx,
            noise_master_seed=NOISE_MASTER_SEED + 3000,
            converter=converter, split_name="train_evaluation", fit_repeat=-1,
        )
        eval_images_by_eta[float(eta)] = imgs
        eval_records_by_eta[float(eta)] = records
    eval_labels = np.tile(np.array([0, 1], dtype=np.int64), len(eval_rows))

    run_config = {
        "run_id": "e4_sharedkey_qim_bc_noiseaware_trainonly_v2",
        "purpose": "Paired clean-vs-noise-aware detector comparison using shared-layout QIM; TRAIN split only",
        "protocol_status": "new exploratory v2; does not alter frozen E4 v1 protocol",
        "qim": {
            "algorithm": "scalar-dithered-qim-v1",
            "gamma": QIM_GAMMA, "repetitions": QIM_REPETITIONS, "n_bits": N_BITS,
            "master_seed": QIM_MASTER_SEED, "key_repeat": QIM_KEY_REPEAT,
            "layout_scope": "shared_across_checkpoints",
            "layout_row_index": QIM_LAYOUT_ROW_INDEX,
            "payload_scope": "independent inert payload per checkpoint identity",
        },
        "reference_scale": {"definition": "median checkpoint RMS over E4 TRAIN identities only", "value": ref_rms},
        "noise": {
            "channel": "iid AWGN applied in raw weight space before GF representation",
            "paired_benign_stego_noise": True,
            "C_training_eta_by_support_identity": list(TRAIN_ETAS_C),
            "evaluation_eta": list(EVAL_ETAS),
            "threshold_calibration_eta": 0.0,
            "noise_master_seed": NOISE_MASTER_SEED,
        },
        "detectors": {
            "B": {"training": "clean QIM; eta=0 for all 3 support identities"},
            "C": {"training": "noise-aware QIM; one support identity at each eta in {0,0.01,0.02}"},
        },
        "scoring": {"methods": ["centroid", "nn"], "target_fpr": TARGET_FPR, "threshold_source": "disjoint TRAIN calibration identities at eta=0"},
        "split": {
            "source_split": "train",
            "n_train_identities": int(len(train)),
            "support_rows_by_repeat": [x.tolist() for x in support_by_repeat],
            "calibration_rows": cal_rows.tolist(),
            "evaluation_rows": eval_rows.tolist(),
            "all_identity_sets_disjoint": True,
            "evaluation_examples_per_eta": int(2 * len(eval_rows)),
        },
        "training": {
            "architecture": "osl_siamese_cnn", "mode": "ub", "epochs": int(a.epochs),
            "batch_size": 16, "learning_rate": 6e-5, "distance": "l2",
            "dropout_rate": 0.5, "triplets_per_class": 10,
            "support_identities_per_fit": 3,
            "paired_initialization_seed_rule": "seed + 1000*repeat; same B/C seed per repeat",
            "fit_repeats": int(a.repeats),
        },
        "provenance": {
            "weights_sha256": sha256_file(weights_path),
            "manifest_sha256": sha256_file(manifest_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "qim_module_sha256": sha256_file(PROJECT_ROOT / "scripts/e4/qim_embedding.py"),
            "upstream_submodule_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
            "project_commit": git_value("rev-parse", "HEAD"),
            "project_worktree_dirty": bool(git_value("status", "--porcelain")),
        },
        "validation_test_access": {"validation_vectors_indexed": False, "test_vectors_indexed": False},
        "seed": int(a.seed), "bootstrap_replicates": int(a.bootstrap_replicates),
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame({"row_index": cal_rows}).to_csv(out / "calibration_rows.csv", index=False)
    pd.DataFrame({"row_index": eval_rows}).to_csv(out / "evaluation_rows.csv", index=False)

    all_metrics, all_scores, all_audit = [], [], []
    for repeat, support_rows in enumerate(support_by_repeat):
        fit_seed = int(a.seed + 1000 * repeat)
        # Distinct but paired C eta assignment per support identity; B is all-clean.
        eta_rng = np.random.Generator(np.random.PCG64(a.seed + 50000 + repeat))
        assigned = eta_rng.permutation(np.asarray(TRAIN_ETAS_C, dtype=np.float64))
        support_etas = {int(row): float(eta) for row, eta in zip(support_rows, assigned)}
        print(f"\n=== paired fit {repeat+1}/{a.repeats}; support={support_rows.tolist()}; C etas={list(support_etas.values())} ===", flush=True)
        for detector in ("B", "C"):
            fit_dir = out / f"detector_{detector}" / f"fit_{repeat:02d}"
            if fit_complete(fit_dir):
                print(f"[Detector {detector}] fit_{repeat:02d} already complete, skip", flush=True)
                continue
            if fit_dir.exists():
                raise RuntimeError(f"Partial fit directory exists: {fit_dir}")
            metrics_rows, score_rows, audit_rows = train_one_detector(
                detector=detector, repeat=repeat, fit_seed=fit_seed,
                support_rows=support_rows, support_etas=support_etas,
                calibration_images=cal_images, calibration_labels=cal_labels,
                calibration_records=cal_records,
                eval_images_by_eta=eval_images_by_eta, eval_labels=eval_labels,
                eval_records_by_eta=eval_records_by_eta, converter=converter,
                weights=weights, train=train, ref_rms=ref_rms,
                out_dir=out, run_config=run_config, epochs=a.epochs, verbose=a.verbose,
            )
            if metrics_rows:
                all_metrics.extend(metrics_rows)
                all_scores.extend(score_rows)
                all_audit.extend(audit_rows)
                save_csv_append(out / "metrics_per_fit.csv", metrics_rows)
                save_csv_append(out / "paired_scores_per_identity.csv", score_rows)
                save_csv_append(out / "representation_audit.csv", audit_rows)

    # Rebuild aggregates from persisted files, supporting restart after fully completed fits.
    metrics_path, scores_path = out / "metrics_per_fit.csv", out / "paired_scores_per_identity.csv"
    if not metrics_path.exists() or not scores_path.exists():
        raise RuntimeError("No fit metrics persisted; inspect fit directories before retrying")
    metrics_df = pd.read_csv(metrics_path)
    scores_df = pd.read_csv(scores_path)
    expected_fits = 2 * a.repeats
    completed = metrics_df[["detector", "repeat"]].drop_duplicates().shape[0]
    if completed != expected_fits:
        raise RuntimeError(f"Expected {expected_fits} completed detector fits, found {completed}")
    summary = metrics_df.groupby(["detector", "method", "evaluation_eta"], as_index=False).agg(
        n_fits=("auroc", "count"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        auprc_mean=("auprc", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"),
        fpr_mean=("fpr", "mean"), tpr_mean=("tpr", "mean"), fnr_mean=("fnr", "mean"),
        decoder_ber_mean=("mean_decoder_ber", "mean"), exact_recovery_mean=("exact_recovery_rate", "mean"),
        relative_l2_mean=("mean_relative_l2_clean_qim", "mean"),
    )
    summary.to_csv(out / "summary_by_detector.csv", index=False, lineterminator="\n")
    ci = paired_bootstrap(scores_df, a.repeats, a.bootstrap_replicates, a.seed + 8675309)
    ci.to_csv(out / "paired_bc_auroc_bootstrap_ci.csv", index=False, lineterminator="\n")
    print("\nE4 SHARED-KEY QIM B/C TRAIN-ONLY SUMMARY")
    print(summary.to_string(index=False), flush=True)
    print("\nPAIRED B/C AUROC BOOTSTRAP")
    print(ci.to_string(index=False), flush=True)
    print(f"\nOutput: {out}")
    print("No E4 validation/test weight vectors were indexed.")


if __name__ == "__main__":
    main()
