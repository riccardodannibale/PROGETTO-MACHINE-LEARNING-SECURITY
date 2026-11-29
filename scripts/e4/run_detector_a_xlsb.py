#!/usr/bin/env python3
"""Reproduce the 10 E1 X-LSB (X=23) fits for E4 Detector A and export full inference artifacts.

Protocol alignment:
- manifests/e4/e4_protocol_final.json (Detector A: X-LSB X=23 transfer baseline)
- manifests/e4/e4_execution_addendum_v1.json (A_reproduction & validation rules)
- manifests/e4/e4_support_selection_v1.csv (frozen 30 support selections for A)

Does NOT access E4 test data. Does NOT run automatically on import.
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
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import euclidean_distances

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "ModelXRay"
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

DEFAULT_E1_WEIGHTS = Path.home() / "mlsec-local/datasets/ghrp_zoos/d1_uniform_real/weights.npy"
DEFAULT_E1_SPLIT_DIR = PROJECT_ROOT / "manifests/e1_uniform_v1"
DEFAULT_E4_MANIFEST_DIR = PROJECT_ROOT / "manifests/e4"
DEFAULT_OUT_DIR = Path.home() / "mlsec-local/runs/e4/detector_a_xlsb_x23_v1"

PAYLOAD_NBYTES = 16_384
PAYLOAD_SCHEME = "sha256-keyed-uint8-pcg64-per-model-v1"
DETECTOR_ID = "A"
E1_MASTER_SEED = 42
E1_X_SEVERITY = 23
E1_IMSIZE = 100
E1_N_REPEATS = 10
E1_SUPPORT_IDENTITIES = 3
TARGET_FPRS = (0.01, 0.05)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def deterministic_payload(*, master_seed: int, repeat: int, x: int, row_index: int) -> bytes:
    """Uniform synthetic bytes with stable domain-separated per-source seeds."""
    key = f"{PAYLOAD_SCHEME}|{master_seed}|{repeat}|{x}|{row_index}".encode("ascii")
    seed = int.from_bytes(hashlib.sha256(key).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, 256, size=PAYLOAD_NBYTES, dtype=np.uint8).tobytes()


def verify_and_load_e1_splits(
    split_dir: Path, weights_path: Path | None = None
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    protocol_path = split_dir / "protocol.json"
    splits_path = split_dir / "splits.csv"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    if sha256(splits_path) != protocol["splits_sha256"]:
        raise ValueError("E1 splits.csv SHA-256 differs from protocol.json")
    if weights_path is not None and sha256(weights_path) != protocol["weights_sha256"]:
        raise ValueError("E1 weights.npy SHA-256 differs from protocol.json")

    df = pd.read_csv(splits_path, dtype={"model_id": str, "checkpoint_sha256": str})
    required = {"row_index", "model_id", "checkpoint_sha256", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"E1 splits missing columns: {sorted(missing)}")
    if df["row_index"].tolist() != list(range(protocol["n_models"])):
        raise ValueError("E1 row_index is not contiguous 0..n_models-1")
    if df["model_id"].duplicated().any() or df["checkpoint_sha256"].duplicated().any():
        raise ValueError("Duplicate model_id or checkpoint_sha256 in E1 splits")
    if set(df["split"]) != {"train", "val", "test"}:
        raise ValueError("Unexpected split names in E1 splits")

    splits = {
        k: df.loc[df["split"] == k].sort_values("row_index").reset_index(drop=True)
        for k in ("train", "val", "test")
    }
    for k, part in splits.items():
        if len(part) != protocol["partition_sizes"][k]:
            raise ValueError(f"E1 split '{k}' count mismatch: {len(part)}")
    return protocol, splits


def verify_detector_a_support_manifest(
    e4_manifest_dir: Path,
    e1_train_df: pd.DataFrame,
    n_repeats: int = E1_N_REPEATS,
) -> pd.DataFrame:
    """Verify frozen Detector A support selections against deterministic PCG64 draws."""
    addendum = json.loads((e4_manifest_dir / "e4_execution_addendum_v1.json").read_text(encoding="utf-8"))
    support_csv = e4_manifest_dir / "e4_support_selection_v1.csv"
    support_json = json.loads((e4_manifest_dir / "e4_support_selection_v1.json").read_text(encoding="utf-8"))

    if addendum["status"] != "frozen_before_detector_training":
        raise ValueError("e4_execution_addendum_v1.json is not frozen")
    if sha256(support_csv) != support_json["selection_csv_sha256"]:
        raise ValueError("e4_support_selection_v1.csv SHA-256 mismatch against JSON metadata")

    full_sel = pd.read_csv(
        support_csv,
        dtype={"detector": str, "model_id": str, "checkpoint_sha256": str, "split": str},
    )
    sel_a = (
        full_sel.loc[full_sel["detector"] == DETECTOR_ID]
        .sort_values(["repeat", "support_position"])
        .reset_index(drop=True)
    )
    if len(sel_a) != n_repeats * E1_SUPPORT_IDENTITIES:
        raise ValueError(f"Expected {n_repeats * E1_SUPPORT_IDENTITIES} Detector A support rows, got {len(sel_a)}")

    train_rows = e1_train_df["row_index"].to_numpy(dtype=np.int64)
    lookup = e1_train_df.set_index("row_index", verify_integrity=True)

    for rep in range(n_repeats):
        expected_rows = np.random.default_rng(E1_MASTER_SEED + rep).choice(
            train_rows, size=E1_SUPPORT_IDENTITIES, replace=False
        ).astype(np.int64)
        expected_seed = E1_MASTER_SEED + 1000 * rep + E1_X_SEVERITY

        sub = sel_a.loc[sel_a["repeat"] == rep].sort_values("support_position")
        if sub["support_position"].tolist() != [0, 1, 2]:
            raise ValueError(f"Detector A repeat {rep}: invalid support_position order")
        if sub["row_index"].to_numpy(dtype=np.int64).tolist() != expected_rows.tolist():
            raise ValueError(f"Detector A repeat {rep}: support row_index mismatch vs PCG64(42+{rep})")
        if set(sub["fit_seed"].astype(int)) != {expected_seed}:
            raise ValueError(f"Detector A repeat {rep}: fit_seed mismatch (expected {expected_seed})")

        for _, row in sub.iterrows():
            r_idx = int(row["row_index"])
            src = lookup.loc[r_idx]
            if str(row["model_id"]) != str(src["model_id"]):
                raise ValueError(f"Detector A repeat {rep} row {r_idx}: model_id mismatch")
            if str(row["checkpoint_sha256"]) != str(src["checkpoint_sha256"]):
                raise ValueError(f"Detector A repeat {rep} row {r_idx}: checkpoint_sha256 mismatch")

    return sel_a


def make_pair_images(
    weights: np.ndarray,
    indices: np.ndarray,
    *,
    x: int = E1_X_SEVERITY,
    imsize: int = E1_IMSIZE,
    master_seed: int = E1_MASTER_SEED,
    repeat: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Generate paired benign (X=0) and stego (X=23) GF images using upstream X-LSB."""
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack

    indices = np.asarray(indices, dtype=np.int64)
    base = np.asarray(weights[indices], dtype=np.float32)
    if base.ndim != 2 or base.shape[1] != 2864:
        raise ValueError(f"Unsupported D1 weights shape: {base.shape}")

    covers = img_pp_xlsb_attack(base.copy(), imsize=imsize, x=0, payload_filepath=None)
    stegos_list: list[np.ndarray] = []
    payload_manifest: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="e4_det_a_payload_") as temporary:
        scratch = Path(temporary)
        for local_idx, row in enumerate(indices):
            data = deterministic_payload(
                master_seed=master_seed, repeat=repeat, x=x, row_index=int(row)
            )
            path = scratch / f"synthetic_x{x:02d}_row{int(row):05d}.bin"
            path.write_bytes(data)
            rep_img = img_pp_xlsb_attack(
                base[local_idx : local_idx + 1].copy(),
                imsize=imsize,
                x=x,
                payload_filepath=str(path),
            )
            if rep_img.shape != (1, imsize, imsize):
                raise ValueError(f"Unexpected upstream GF shape: {rep_img.shape}")
            stegos_list.append(rep_img[0])
            payload_manifest.append({
                "row_index": int(row),
                "X": int(x),
                "repeat": int(repeat),
                "payload_sha256": hashlib.sha256(data).hexdigest(),
                "payload_nbytes": len(data),
                "payload_scheme": PAYLOAD_SCHEME,
            })

    stegos = np.stack(stegos_list, axis=0)
    if covers.shape != stegos.shape:
        raise ValueError("Benign/stego image shape mismatch")
    if not np.isfinite(covers).all() or not np.isfinite(stegos).all():
        raise ValueError("Non-finite GF representations encountered")

    images = np.concatenate([covers, stegos], axis=0)
    labels = np.concatenate([
        np.zeros(len(indices), dtype=np.int64),
        np.ones(len(indices), dtype=np.int64),
    ])
    rows = np.concatenate([indices, indices])
    return images, labels, rows, payload_manifest


def compute_margin_scores(
    query_embeddings: np.ndarray,
    support_embeddings: np.ndarray,
    support_labels: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute Euclidean margins (d_benign - d_stego) for centroid and 1-NN.

    Higher score means more likely stego (> 0 corresponds to closer to stego).
    """
    q = np.asarray(query_embeddings, dtype=np.float32)
    s = np.asarray(support_embeddings, dtype=np.float32)
    y = np.asarray(support_labels, dtype=np.int64)

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Expected binary support labels {{0, 1}}, got {np.unique(y)}")
    if not np.isfinite(q).all() or not np.isfinite(s).all():
        raise ValueError("Non-finite embeddings encountered during scoring")

    centers = np.stack([s[y == 0].mean(axis=0), s[y == 1].mean(axis=0)], axis=0)
    dc = euclidean_distances(q, centers)
    centroid_scores = np.asarray(dc[:, 0] - dc[:, 1], dtype=np.float64)

    dr = euclidean_distances(q, s)
    d0 = np.min(dr[:, y == 0], axis=1)
    d1 = np.min(dr[:, y == 1], axis=1)
    nn_scores = np.asarray(d0 - d1, dtype=np.float64)

    return {
        "centroid": centroid_scores,
        "nn": nn_scores,
    }


def select_threshold_max_tpr_at_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_fpr: float,
) -> dict[str, float]:
    """Select strict '>' threshold maximizing TPR subject to empirical FPR <= target_fpr.

    Deterministic conservative tie-breaking:
    1. Consider all candidate thresholds derived from unique validation scores
       (plus +inf for the all-negative conservative fallback).
    2. Keep candidates whose strict decision `(scores > thr)` yields `FPR <= target_fpr`.
    3. Maximize `TPR`.
    4. Among candidates achieving maximum `TPR`, select the **largest** threshold
       (most conservative against false positives on unseen data).
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y_true and scores must be 1-D arrays of equal length")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite scores in threshold selection")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both classes must be present for threshold calibration")

    uniq = np.unique(s)
    # Using midpoints/nextafter below each unique score plus +inf covers every distinct
    # partition achievable by `(s > thr)` on finite validation scores.
    below_uniq = np.nextafter(uniq, -np.inf)
    max_above = float(np.nextafter(np.max(uniq), np.inf))
    candidates = np.unique(np.concatenate([uniq, below_uniq, [max_above]]))

    best_thr = max_above
    best_tpr = -1.0
    best_fpr = 0.0

    # Iterate descending so the first candidate at a given TPR is the largest (most conservative)
    for thr in candidates[::-1]:
        pred = s > thr
        fp = int(np.sum(pred & (y == 0)))
        fpr = fp / n_neg
        if fpr <= target_fpr + 1e-12:
            tp = int(np.sum(pred & (y == 1)))
            tpr = tp / n_pos
            if tpr > best_tpr + 1e-12:
                best_tpr = tpr
                best_fpr = fpr
                best_thr = float(thr)

    return {
        "target_fpr": float(target_fpr),
        "threshold": float(best_thr),
        "empirical_tpr": float(best_tpr),
        "empirical_fpr": float(best_fpr),
    }


def calc_binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s > threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "n": int(len(y)),
        "n_benign": int(tn + fp),
        "n_stego": int(tp + fn),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)),
        "fnr": float(fn / (fn + tp)),
        "specificity": float(tn / (tn + fp)),
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _extract_normalization_params(norm_layer: Any) -> dict[str, Any]:
    mean = np.asarray(norm_layer.mean.numpy(), dtype=np.float32)
    variance = np.asarray(norm_layer.variance.numpy(), dtype=np.float32)
    count = int(norm_layer.count.numpy()) if hasattr(norm_layer, "count") else 0
    axis = norm_layer.axis
    if isinstance(axis, (tuple, list)):
        axis_list = [int(a) for a in axis]
    else:
        axis_list = [int(axis)]
    return {
        "axis": axis_list,
        "invert": bool(getattr(norm_layer, "invert", False)),
        "count": count,
        "mean": mean,
        "variance": variance,
    }


def _prepare_images_for_normalization(images: np.ndarray) -> np.ndarray:
    x = np.asarray(images)
    if x.ndim == 3:
        x = np.expand_dims(x, axis=-1)
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    else:
        x = x.astype(np.float32, copy=False)
    return x


def export_detector_a_fit(
    *,
    model: Any,
    fit_dir: Path,
    repeat: int,
    fit_seed: int,
    support_manifest_df: pd.DataFrame,
    support_row_indices: np.ndarray,
    support_labels: np.ndarray,
    validation_thresholds: dict[str, Any],
    training_history: dict[str, Any],
    fit_config: dict[str, Any],
) -> None:
    """Persist complete standalone inference state for one Detector A fit."""
    fit_dir.mkdir(parents=True, exist_ok=False)

    # 1. Embedding backbone (Sequential CNN without Lambda closure) + weights backup
    backbone = model.embedding.layers[0]
    backbone_path = fit_dir / "embedding_backbone.keras"
    backbone_weights_path = fit_dir / "embedding_backbone.weights.h5"
    backbone.save(backbone_path)
    backbone.save_weights(backbone_weights_path)

    # 2. Normalization layer parameters
    norm_params = _extract_normalization_params(model.normalization_layer)
    np.savez(
        fit_dir / "normalization_params.npz",
        mean=norm_params["mean"],
        variance=norm_params["variance"],
        axis=np.asarray(norm_params["axis"], dtype=np.int64),
        count=np.asarray(norm_params["count"], dtype=np.int64),
        invert=np.asarray(norm_params["invert"], dtype=bool),
    )
    (fit_dir / "normalization_params.json").write_text(
        json.dumps(
            {
                "layer_class": "tf.keras.layers.Normalization",
                "axis": norm_params["axis"],
                "invert": norm_params["invert"],
                "count": norm_params["count"],
                "mean_shape": list(norm_params["mean"].shape),
                "variance_shape": list(norm_params["variance"].shape),
                "mean_values": norm_params["mean"].reshape(-1).tolist(),
                "variance_values": norm_params["variance"].reshape(-1).tolist(),
                "l2_normalize_output": True,
                "l2_normalize_axis": 1,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Support embeddings, labels, and class centroids
    support_embeddings = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
    support_labels_arr = np.asarray(support_labels, dtype=np.int64)
    support_rows_arr = np.asarray(support_row_indices, dtype=np.int64)
    centroids = np.stack(
        [
            support_embeddings[support_labels_arr == 0].mean(axis=0),
            support_embeddings[support_labels_arr == 1].mean(axis=0),
        ],
        axis=0,
    ).astype(np.float32)

    np.savez(
        fit_dir / "support_artifacts.npz",
        support_embeddings=support_embeddings,
        support_labels=support_labels_arr,
        support_row_indices=support_rows_arr,
        centroids=centroids,
    )

    # 4. Support checkpoint manifest (with per-example label & role)
    support_manifest_df.to_csv(fit_dir / "support_manifest.csv", index=False, lineterminator="\n")

    # 5. Validation thresholds
    (fit_dir / "validation_thresholds.json").write_text(
        json.dumps(validation_thresholds, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 6. Training history
    (fit_dir / "training_history.json").write_text(
        json.dumps(training_history, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 7. Fit configuration & artifact checksums
    artifact_checksums = {
        "embedding_backbone.keras": sha256(backbone_path),
        "embedding_backbone.weights.h5": sha256(backbone_weights_path),
        "normalization_params.npz": sha256(fit_dir / "normalization_params.npz"),
        "normalization_params.json": sha256(fit_dir / "normalization_params.json"),
        "support_artifacts.npz": sha256(fit_dir / "support_artifacts.npz"),
        "support_manifest.csv": sha256(fit_dir / "support_manifest.csv"),
        "validation_thresholds.json": sha256(fit_dir / "validation_thresholds.json"),
        "training_history.json": sha256(fit_dir / "training_history.json"),
    }
    full_fit_config = {
        **fit_config,
        "detector": DETECTOR_ID,
        "repeat": int(repeat),
        "fit_seed": int(fit_seed),
        "artifact_sha256": artifact_checksums,
    }
    (fit_dir / "fit_config.json").write_text(
        json.dumps(full_fit_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@dataclass
class LoadedDetectorAFit:
    """Self-contained loaded inference bundle for one Detector A fit."""

    fit_dir: Path
    normalization_layer: Any
    embedding_backbone: Any
    support_embeddings: np.ndarray
    support_labels: np.ndarray
    support_row_indices: np.ndarray
    centroids: np.ndarray
    validation_thresholds: dict[str, Any]
    fit_config: dict[str, Any]

    def embed(self, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
        x = _prepare_images_for_normalization(images)
        x_norm = self.normalization_layer(x)
        raw_emb = self.embedding_backbone.predict(x_norm, batch_size=batch_size, verbose=0)
        raw_emb = np.asarray(raw_emb, dtype=np.float32)
        norms = np.linalg.norm(raw_emb, ord=2, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return raw_emb / norms

    def score(self, images: np.ndarray, batch_size: int = 32) -> dict[str, np.ndarray]:
        emb = self.embed(images, batch_size=batch_size)
        return compute_margin_scores(emb, self.support_embeddings, self.support_labels)

    def predict(
        self,
        images: np.ndarray,
        *,
        method: str = "centroid",
        fpr_key: str = "fpr_0.01",
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        scores = self.score(images, batch_size=batch_size)[method]
        thr = float(self.validation_thresholds[method][fpr_key]["threshold"])
        preds = (scores > thr).astype(np.int64)
        return scores, preds, thr


def load_detector_a_fit(fit_dir: Path) -> LoadedDetectorAFit:
    """Load an exported Detector A fit directory for standalone E4 evaluation."""
    import tensorflow as tf

    fit_dir = Path(fit_dir).expanduser().resolve()
    fit_config = json.loads((fit_dir / "fit_config.json").read_text(encoding="utf-8"))
    validation_thresholds = json.loads(
        (fit_dir / "validation_thresholds.json").read_text(encoding="utf-8")
    )

    with np.load(fit_dir / "normalization_params.npz") as norm_npz:
        axis = tuple(int(a) for a in norm_npz["axis"].tolist())
        mean = np.asarray(norm_npz["mean"], dtype=np.float32)
        variance = np.asarray(norm_npz["variance"], dtype=np.float32)
        invert = bool(norm_npz["invert"].item())

    norm_layer = tf.keras.layers.Normalization(
        axis=axis, mean=mean, variance=variance, invert=invert
    )

    backbone = tf.keras.models.load_model(
        fit_dir / "embedding_backbone.keras", compile=False
    )

    with np.load(fit_dir / "support_artifacts.npz") as sup_npz:
        support_embeddings = np.asarray(sup_npz["support_embeddings"], dtype=np.float32)
        support_labels = np.asarray(sup_npz["support_labels"], dtype=np.int64)
        support_row_indices = np.asarray(sup_npz["support_row_indices"], dtype=np.int64)
        centroids = np.asarray(sup_npz["centroids"], dtype=np.float32)

    return LoadedDetectorAFit(
        fit_dir=fit_dir,
        normalization_layer=norm_layer,
        embedding_backbone=backbone,
        support_embeddings=support_embeddings,
        support_labels=support_labels,
        support_row_indices=support_row_indices,
        centroids=centroids,
        validation_thresholds=validation_thresholds,
        fit_config=fit_config,
    )


def verify_live_vs_exported(
    *,
    live_model: Any,
    fit_dir: Path,
    probe_images: np.ndarray,
    atol: float = 1e-5,
) -> None:
    """Verify exact numerical equivalence between in-memory Siamese and reloaded artifact."""
    live_emb = np.asarray(live_model.get_embeddings(probe_images), dtype=np.float32)
    live_scores = compute_margin_scores(
        live_emb,
        np.asarray(live_model.train_data["x_train_embeddings"], dtype=np.float32),
        np.asarray(live_model.train_data["y"], dtype=np.int64),
    )

    loaded = load_detector_a_fit(fit_dir)
    loaded_emb = loaded.embed(probe_images)
    loaded_scores = compute_margin_scores(
        loaded_emb, loaded.support_embeddings, loaded.support_labels
    )

    if not np.allclose(live_emb, loaded_emb, atol=atol, rtol=1e-5):
        max_diff = float(np.max(np.abs(live_emb - loaded_emb)))
        raise AssertionError(f"Exported embedding mismatch vs live model: max_diff={max_diff}")

    for method in ("centroid", "nn"):
        if not np.allclose(live_scores[method], loaded_scores[method], atol=atol, rtol=1e-5):
            max_diff = float(np.max(np.abs(live_scores[method] - loaded_scores[method])))
            raise AssertionError(
                f"Exported {method} score mismatch vs live model: max_diff={max_diff}"
            )


def run_single_fit(
    *,
    repeat: int,
    weights: np.ndarray,
    splits: dict[str, pd.DataFrame],
    sel_a_df: pd.DataFrame,
    out_dir: Path,
    base_config: dict[str, Any],
    mode: str = "ub",
    epochs: int | None = None,
) -> dict[str, Any]:
    """Train, calibrate on E1 validation (X=23), verify, and export one Detector A fit."""
    import tensorflow as tf
    from model_xray.models.siamese import MyThresholdCallback
    from model_xray.fsl.train import train_fsl

    fit_dir = out_dir / f"fit_{repeat:02d}"
    required_files = [
        fit_dir / "embedding_backbone.keras",
        fit_dir / "embedding_backbone.weights.h5",
        fit_dir / "normalization_params.npz",
        fit_dir / "normalization_params.json",
        fit_dir / "support_artifacts.npz",
        fit_dir / "support_manifest.csv",
        fit_dir / "validation_thresholds.json",
        fit_dir / "training_history.json",
        fit_dir / "fit_config.json",
        fit_dir / "validation_predictions.csv",
    ]
    if all(p.is_file() for p in required_files):
        print(f"[Detector A] skip already completed repeat={repeat:02d}", flush=True)
        return json.loads((fit_dir / "validation_thresholds.json").read_text(encoding="utf-8"))
    if fit_dir.exists() and any(fit_dir.iterdir()):
        raise ValueError(f"Partial fit directory exists; clean before retry: {fit_dir}")

    rep_sel = sel_a_df.loc[sel_a_df["repeat"] == repeat].sort_values("support_position")
    train_ids = rep_sel["row_index"].to_numpy(dtype=np.int64)
    fit_seed = int(rep_sel["fit_seed"].iloc[0])

    val_ids = splits["val"]["row_index"].to_numpy(dtype=np.int64)
    test_ids = splits["test"]["row_index"].to_numpy(dtype=np.int64)
    if set(train_ids) & (set(val_ids) | set(test_ids)):
        raise AssertionError(f"Repeat {repeat}: train/val/test identity leakage detected")

    random.seed(fit_seed)
    np.random.seed(fit_seed)
    tf.keras.utils.set_random_seed(fit_seed)

    Xtr, ytr, tr_rows, tr_payloads = make_pair_images(
        weights, train_ids, x=E1_X_SEVERITY, imsize=E1_IMSIZE,
        master_seed=E1_MASTER_SEED, repeat=repeat,
    )
    Xval, yval, val_rows, _ = make_pair_images(
        weights, val_ids, x=E1_X_SEVERITY, imsize=E1_IMSIZE,
        master_seed=E1_MASTER_SEED, repeat=repeat,
    )

    # Build detailed 6-row support manifest aligned with Xtr / ytr order:
    # [benign_0, benign_1, benign_2, stego_0, stego_1, stego_2]
    payload_by_row = {int(p["row_index"]): p for p in tr_payloads}
    support_rows_records: list[dict[str, Any]] = []
    for label_val, condition in ((0, "benign"), (1, "stego")):
        for _, srow in rep_sel.iterrows():
            r_idx = int(srow["row_index"])
            pinfo = payload_by_row[r_idx]
            support_rows_records.append({
                "detector": DETECTOR_ID,
                "repeat": int(repeat),
                "fit_seed": int(fit_seed),
                "support_position": int(srow["support_position"]),
                "example_index": len(support_rows_records),
                "condition": condition,
                "label": int(label_val),
                "row_index": r_idx,
                "model_id": str(srow["model_id"]),
                "checkpoint_sha256": str(srow["checkpoint_sha256"]),
                "source_pool": "E1",
                "split": "train",
                "X": int(E1_X_SEVERITY if label_val == 1 else 0),
                "payload_sha256": pinfo["payload_sha256"] if label_val == 1 else "",
            })
    support_manifest_df = pd.DataFrame(support_rows_records)

    t0 = time.monotonic()
    model = None
    try:
        cb = MyThresholdCallback(
            ub_mode=(mode == "ub"),
            threshold_lower=0.1,
            threshold_upper=0.4,
        )
        model = train_fsl(
            Xtr,
            ytr,
            model_arch="osl_siamese_cnn",
            imsize=E1_IMSIZE,
            mode=mode,
            epochs=epochs,
            callbacks=[cb],
        )

        # Verify against upstream Siamese inference methods on E1 validation
        val_emb = np.asarray(model.get_embeddings(Xval), dtype=np.float32)
        sup_emb = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
        val_scores = compute_margin_scores(val_emb, sup_emb, ytr)

        upstream_centroid = np.asarray(
            model.inference_centroid(Xval, x_test_embeddings=val_emb, apply_transforms="NA"),
            dtype=np.int64,
        )
        upstream_nn = np.asarray(
            model.inference_nn(Xval, x_test_embeddings=val_emb, k=1, metric="euclidean"),
            dtype=np.int64,
        )
        if np.any((val_scores["centroid"] > 0).astype(np.int64) != upstream_centroid):
            raise AssertionError(f"Repeat {repeat}: centroid margin sign disagrees with upstream")
        if np.any((val_scores["nn"] > 0).astype(np.int64) != upstream_nn):
            raise AssertionError(f"Repeat {repeat}: 1-NN margin sign disagrees with upstream")

        # Threshold calibration on E1 validation (X=23) following E4 rule:
        # max TPR subject to empirical FPR <= target_fpr, conservative tie-breaking.
        thresholds_summary: dict[str, Any] = {
            "detector": DETECTOR_ID,
            "repeat": int(repeat),
            "fit_seed": int(fit_seed),
            "calibration_dataset": "E1 validation split, X-LSB X=23",
            "n_validation_examples": int(len(yval)),
        }
        for method in ("centroid", "nn"):
            sc = val_scores[method]
            method_entry: dict[str, Any] = {
                "original_zero": calc_binary_metrics(yval, sc, 0.0),
            }
            for target_fpr in TARGET_FPRS:
                key = f"fpr_{target_fpr:.2f}"
                sel_thr = select_threshold_max_tpr_at_fpr(yval, sc, target_fpr)
                method_entry[key] = {
                    **sel_thr,
                    "validation_metrics": calc_binary_metrics(yval, sc, sel_thr["threshold"]),
                }
            thresholds_summary[method] = method_entry

        hist_dict: dict[str, list[float]] = {}
        if getattr(model, "history", None) is not None and getattr(model.history, "history", None):
            hist_dict = {
                k: [float(v) for v in vals] for k, vals in model.history.history.items()
            }
        epochs_run = len(hist_dict.get("loss", []))
        training_history = {
            "mode": mode,
            "epochs_run": int(epochs_run),
            "last_loss": float(cb.last_loss) if cb.last_loss is not None else None,
            "history": hist_dict,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }

        export_detector_a_fit(
            model=model,
            fit_dir=fit_dir,
            repeat=repeat,
            fit_seed=fit_seed,
            support_manifest_df=support_manifest_df,
            support_row_indices=tr_rows,
            support_labels=ytr,
            validation_thresholds=thresholds_summary,
            training_history=training_history,
            fit_config=base_config,
        )

        # Save E1 validation predictions for auditability
        val_lookup = splits["val"].set_index("row_index")
        pred_rows = []
        for method in ("centroid", "nn"):
            sc = val_scores[method]
            thr_01 = thresholds_summary[method]["fpr_0.01"]["threshold"]
            thr_05 = thresholds_summary[method]["fpr_0.05"]["threshold"]
            for idx in range(len(yval)):
                r_id = int(val_rows[idx])
                pred_rows.append({
                    "detector": DETECTOR_ID,
                    "repeat": int(repeat),
                    "fit_seed": int(fit_seed),
                    "method": method,
                    "row_index": r_id,
                    "model_id": val_lookup.at[r_id, "model_id"],
                    "checkpoint_sha256": val_lookup.at[r_id, "checkpoint_sha256"],
                    "label": int(yval[idx]),
                    "score_margin": float(sc[idx]),
                    "pred_zero": int(sc[idx] > 0.0),
                    "pred_fpr_0.01": int(sc[idx] > thr_01),
                    "pred_fpr_0.05": int(sc[idx] > thr_05),
                })
        pd.DataFrame(pred_rows).to_csv(
            fit_dir / "validation_predictions.csv", index=False, lineterminator="\n"
        )

        # Round-trip verification on a validation slice before freeing live model
        verify_live_vs_exported(
            live_model=model,
            fit_dir=fit_dir,
            probe_images=Xval[:32],
            atol=1e-5,
        )
        print(
            f"[Detector A] exported & verified fit_{repeat:02d} "
            f"(epochs={epochs_run}, elapsed={time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return thresholds_summary
    finally:
        del model
        tf.keras.backend.clear_session()
        gc.collect()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--e1-weights", type=Path, default=DEFAULT_E1_WEIGHTS)
    ap.add_argument("--e1-split-dir", type=Path, default=DEFAULT_E1_SPLIT_DIR)
    ap.add_argument("--e4-manifest-dir", type=Path, default=DEFAULT_E4_MANIFEST_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-repeats", type=int, default=E1_N_REPEATS)
    ap.add_argument("--only-repeat", type=int, default=None)
    ap.add_argument("--mode", choices=["ub", "es", "st"], default="ub")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if os.environ.get("MODELXRAY_PAYLOAD_FILE"):
        raise RuntimeError("Unset MODELXRAY_PAYLOAD_FILE: inert synthetic payloads only")
    if args.only_repeat is not None and not (0 <= args.only_repeat < args.n_repeats):
        raise ValueError("--only-repeat must be between 0 and n-repeats-1")

    weights_path = args.e1_weights.expanduser().resolve(strict=True)
    split_dir = args.e1_split_dir.expanduser().resolve(strict=True)
    e4_manifest_dir = args.e4_manifest_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()

    dirty_status = git_value("status", "--porcelain")
    if dirty_status:
        raise RuntimeError(
            "Official Detector A training requires a clean Git worktree; "
            "commit or discard local changes before running."
        )
    e4_protocol = json.loads(
        (e4_manifest_dir / "e4_protocol_final.json").read_text(encoding="utf-8")
    )
    expected_upstream = str(e4_protocol["upstream"]["commit"])
    actual_upstream = git_value(
        "-C", "external/ModelXRay", "rev-parse", "HEAD"
    )
    if actual_upstream != expected_upstream:
        raise RuntimeError(
            f"ModelXRay submodule commit mismatch: {actual_upstream} != {expected_upstream}"
        )

    e1_protocol, splits = verify_and_load_e1_splits(split_dir, weights_path)
    sel_a_df = verify_detector_a_support_manifest(
        e4_manifest_dir, splits["train"], n_repeats=args.n_repeats
    )

    w = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if w.shape != (e1_protocol["n_models"], e1_protocol["n_parameters_per_model"]):
        raise ValueError(f"E1 weights shape mismatch: {w.shape}")
    if w.dtype != np.float32:
        raise ValueError(f"Expected float32 E1 weights, found {w.dtype}")

    import tensorflow as tf

    base_config = {
        "runner": "scripts/e4/run_detector_a_xlsb.py",
        "runner_sha256": sha256(Path(__file__).resolve()),
        "detector": DETECTOR_ID,
        "training_source": "E1 seed_reference dataset",
        "e1_protocol_id": e1_protocol["protocol_id"],
        "e1_weights_sha256": e1_protocol["weights_sha256"],
        "e1_splits_sha256": e1_protocol["splits_sha256"],
        "e1_checkpoint_manifest_sha256": e1_protocol.get("checkpoint_manifest_sha256"),
        "e4_protocol_sha256": sha256(e4_manifest_dir / "e4_protocol_final.json"),
        "e4_execution_addendum_sha256": sha256(e4_manifest_dir / "e4_execution_addendum_v1.json"),
        "e4_support_selection_csv_sha256": sha256(e4_manifest_dir / "e4_support_selection_v1.csv"),
        "e4_support_selection_json_sha256": sha256(e4_manifest_dir / "e4_support_selection_v1.json"),
        "embedding": "X-LSB",
        "x": E1_X_SEVERITY,
        "imsize": E1_IMSIZE,
        "mode": args.mode,
        "master_seed": E1_MASTER_SEED,
        "payload_scheme": PAYLOAD_SCHEME,
        "payload_nbytes": PAYLOAD_NBYTES,
        "target_fprs": list(TARGET_FPRS),
        "threshold_rule": "max_tpr_subject_to_fpr_le_target_conservative_tie_break",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "tensorflow_version": tf.__version__,
        "keras_version": importlib.metadata.version("keras"),
        "scikit_learn_version": importlib.metadata.version("scikit-learn"),
        "torch_version": importlib.metadata.version("torch"),
        "project_commit": git_value("rev-parse", "HEAD"),
        "project_branch": git_value("branch", "--show-current"),
        "git_worktree_clean": True,
        "upstream_submodule_commit": actual_upstream,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    run_config_path = out_dir / "run_config.json"
    if run_config_path.exists():
        existing = json.loads(run_config_path.read_text(encoding="utf-8"))
        if existing != base_config:
            raise ValueError(f"Existing run_config.json in {out_dir} differs from current config")
    else:
        run_config_path.write_text(
            json.dumps(base_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    repeats = [args.only_repeat] if args.only_repeat is not None else list(range(args.n_repeats))
    summaries = []
    for rep in repeats:
        thr_summary = run_single_fit(
            repeat=rep,
            weights=w,
            splits=splits,
            sel_a_df=sel_a_df,
            out_dir=out_dir,
            base_config=base_config,
            mode=args.mode,
        )
        for method in ("centroid", "nn"):
            m_zero = thr_summary[method]["original_zero"]
            m_01 = thr_summary[method]["fpr_0.01"]["validation_metrics"]
            m_05 = thr_summary[method]["fpr_0.05"]["validation_metrics"]
            summaries.append({
                "repeat": rep,
                "fit_seed": thr_summary["fit_seed"],
                "method": method,
                "val_auroc": m_zero["auroc"],
                "val_auprc": m_zero["auprc"],
                "val_acc_zero": m_zero["accuracy"],
                "thr_fpr_0.01": m_01["threshold"],
                "val_tpr_at_fpr_0.01": m_01["recall"],
                "val_fpr_at_fpr_0.01": m_01["fpr"],
                "thr_fpr_0.05": m_05["threshold"],
                "val_tpr_at_fpr_0.05": m_05["recall"],
                "val_fpr_at_fpr_0.05": m_05["fpr"],
            })

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "detector_a_validation_summary.csv", index=False, lineterminator="\n")
    print("\nDETECTOR A VALIDATION SUMMARY (E1 X=23)")
    print(summary_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
