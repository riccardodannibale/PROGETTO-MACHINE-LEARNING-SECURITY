#!/usr/bin/env python3
"""Evaluate frozen E4 detectors on the held-out TEST split exactly once.

The script first reruns the no-TEST preflight, validates host-audit inputs,
then creates a write-once access ledger before indexing any TEST weight row.
All detector thresholds are reused verbatim from validation.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    DEFAULT_E4_DATA_DIR,
    DEFAULT_E4_MANIFEST_DIR,
    TEST_NOISE_REPEAT,
    upstream_gf_converter,
    verify_and_load_specs,
)
from scripts.e4.preflight_e4_test_evaluation import (  # noqa: E402
    DEFAULT_A_RUN_DIR,
    DEFAULT_BC_RUN_DIR,
    run_preflight,
    sha256_file,
)
from scripts.e4.qim_embedding import (  # noqa: E402
    decode_qim,
    embed_qim,
    generate_inert_payload,
    relative_l2,
)
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    calc_binary_metrics,
    load_detector_a_fit,
)
from scripts.e4.run_qim_awgn_pilot import (  # noqa: E402
    CHANNEL_MODEL_ID,
    apply_awgn,
    sample_awgn,
)

DEFAULT_E1_EXTRACTION_DIR = Path.home() / "mlsec-local/datasets/ghrp_zoos/d1_uniform_real"
FROZEN_HOST_DATASET_SHA256 = "7afdccfe4d5418d3645e1a42f149c377cdc9088a9283cfd8288924c3a2e0b434"
FROZEN_HOST_SAMPLE_INDICES_SHA256 = "30a57e0d12a75ce7499bb383f5bca109c2757214f56575a281b158ec909abb8f"
FROZEN_HOST_N_IMAGES = 256
FROZEN_HOST_IMAGE_SEED = 2026
FROZEN_HOST_VALSET_SIZE = 800
DEFAULT_OUT_DIR = Path.home() / "mlsec-local/runs/e4/e4_heldout_test_v1"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261129
BOOTSTRAP_LEVEL = 0.95
TEST_BATCH_SIZE = 64
DETECTORS = ("A", "B", "C")
METHODS = ("centroid", "nn")
TARGET_FPRS = (0.01, 0.05)


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def eta_key(eta: float) -> str:
    return f"{float(eta):g}"


def _fit_dir(detector: str, repeat: int, a_dir: Path, bc_dir: Path) -> Path:
    if detector == "A":
        return a_dir / f"fit_{repeat:02d}"
    return bc_dir / f"detector_{detector}" / f"fit_{repeat:02d}"


def _read_fit_threshold(
    threshold_payload: dict[str, Any],
    *,
    detector: str,
    method: str,
    target_fpr: float,
) -> float:
    key = f"fpr_{target_fpr:.2f}"
    if detector == "A":
        entry = threshold_payload[method][key]
    else:
        entry = threshold_payload["methods"][method][key]
    threshold = float(entry["threshold"])
    if not math.isfinite(threshold):
        raise ValueError(f"Non-finite frozen threshold: {detector}/{method}/{key}")
    return threshold


def _read_e1_extraction_summary(e1_extraction_dir: Path) -> tuple[dict[str, Any], Path]:
    summary_path = (
        e1_extraction_dir.expanduser().resolve(strict=True) / "extraction_summary.json"
    )
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing E1 extraction summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    source_root_raw = summary.get("source_root")
    if not source_root_raw:
        raise ValueError(f"E1 extraction summary is missing source_root: {summary_path}")
    source_root = Path(str(source_root_raw)).expanduser().resolve(strict=True)
    return summary, source_root


def _read_e1_parameter_signature(e1_extraction_dir: Path) -> list[tuple[str, tuple[int, ...]]]:
    summary, _source_root = _read_e1_extraction_summary(e1_extraction_dir)
    if (
        int(summary.get("n_parameters_per_model", -1)) != 2864
        or str(summary.get("dtype")) != "float32"
    ):
        raise ValueError("E1 extraction summary has an unexpected weight shape or dtype")
    raw_signature = summary.get("parameter_signature")
    if not isinstance(raw_signature, list) or not raw_signature:
        raise ValueError("E1 extraction summary is missing parameter_signature")
    signature = [
        (str(item["name"]), tuple(int(dim) for dim in item["shape"]))
        for item in raw_signature
    ]
    if sum(int(np.prod(shape, dtype=np.int64)) for _, shape in signature) != 2864:
        raise ValueError("E1 parameter signature does not contain exactly 2864 parameters")
    return signature


def _resolve_host_source(
    source_dir: Path,
    *,
    pool_label: str,
    e1_signature: list[tuple[str, tuple[int, ...]]],
) -> tuple[Path, list[tuple[str, tuple[int, ...]]], str]:
    from scripts.e4.eval_qim_awgn_host_accuracy import resolve_pool_source_root

    path = source_dir.expanduser().resolve(strict=True)
    summary_path = path / "extraction_summary.json"
    if summary_path.is_file():
        source_root, signature = resolve_pool_source_root(path, pool_label=pool_label)
        source_kind = "extraction_output"
    else:
        # The original GHRP source directory is also accepted directly. Its
        # architecture signature is anchored to the verified E1 extraction;
        # the E4 source manifest supplies model and checkpoint-relative paths.
        if not (path / "dataset.pt").is_file():
            raise FileNotFoundError(
                f"{pool_label}: expected extraction_summary.json or raw GHRP dataset.pt in {path}"
            )
        source_root = path
        signature = e1_signature
        source_kind = "raw_source_root"
    if signature != e1_signature:
        raise ValueError(f"{pool_label}: parameter signature differs from the E1 reference")
    return source_root, signature, source_kind


def _prepare_host_inputs(
    fixed_extraction_dir: Path,
    random_extraction_dir: Path,
    dataset_arg: Path | None,
    *,
    e1_extraction_dir: Path = DEFAULT_E1_EXTRACTION_DIR,
    n_images: int,
    image_seed: int,
) -> dict[str, Any]:
    # Import the already-tested safe host reconstruction helpers lazily.
    from scripts.e4.eval_qim_awgn_host_accuracy import load_val_images_only

    fixed_input_dir = fixed_extraction_dir.expanduser().resolve(strict=True)
    random_input_dir = random_extraction_dir.expanduser().resolve(strict=True)
    e1_signature = _read_e1_parameter_signature(e1_extraction_dir)
    fixed_root, fixed_signature, fixed_kind = _resolve_host_source(
        fixed_input_dir, pool_label="fixed_seed", e1_signature=e1_signature
    )
    random_root, random_signature, random_kind = _resolve_host_source(
        random_input_dir, pool_label="random_seed", e1_signature=e1_signature
    )
    if fixed_signature != random_signature:
        raise ValueError("fixed_seed and random_seed parameter signatures differ")

    _e1_summary, e1_source_root = _read_e1_extraction_summary(e1_extraction_dir)
    if dataset_arg is not None:
        dataset_path = dataset_arg.expanduser().resolve(strict=True)
    else:
        dataset_path = (e1_source_root / "dataset.pt").resolve(strict=True)

    dataset_sha256 = sha256_file(dataset_path)
    if dataset_sha256 != FROZEN_HOST_DATASET_SHA256:
        raise ValueError(
            "STL-10 dataset.pt SHA-256 differs from the E4 host-audit reference: "
            f"{dataset_sha256} != {FROZEN_HOST_DATASET_SHA256}"
        )
    if n_images != FROZEN_HOST_N_IMAGES or image_seed != FROZEN_HOST_IMAGE_SEED:
        raise ValueError(
            f"Host audit image sample is frozen at n_images={FROZEN_HOST_N_IMAGES}, "
            f"image_seed={FROZEN_HOST_IMAGE_SEED}"
        )

    x, y, sample_indices, valset_total = load_val_images_only(
        dataset_path, count=n_images, seed=image_seed
    )
    sample_indices_sha256 = hashlib.sha256(
        np.asarray(sample_indices.tolist(), dtype="<i8").tobytes()
    ).hexdigest()
    if (
        valset_total != FROZEN_HOST_VALSET_SIZE
        or sample_indices_sha256 != FROZEN_HOST_SAMPLE_INDICES_SHA256
    ):
        raise ValueError(
            "STL-10 valset size or deterministic 256-image sample differs from the "
            "previously audited E4 host pilot"
        )
    return {
        "fixed_input_dir": fixed_input_dir,
        "random_input_dir": random_input_dir,
        "fixed_source_root": fixed_root,
        "random_source_root": random_root,
        "fixed_source_kind": fixed_kind,
        "random_source_kind": random_kind,
        "e1_parameter_signature": e1_signature,
        "fixed_signature": fixed_signature,
        "dataset_path": dataset_path,
        "dataset_sha256": dataset_sha256,
        "e1_source_root": e1_source_root,
        "e1_extraction_summary_sha256": sha256_file(
            e1_extraction_dir.expanduser().resolve(strict=True) / "extraction_summary.json"
        ),
        "images": x,
        "labels": y,
        "sample_indices": sample_indices,
        "valset_total": int(valset_total),
        "sample_indices_sha256": sample_indices_sha256,
    }


def _verify_test_checkpoint_inventory(
    *,
    e4_data_dir: Path,
    source_roots: dict[str, Path],
    expected_test_count: int,
) -> dict[str, Any]:
    """Stat TEST source checkpoint paths only; do not read checkpoint contents."""
    manifest_path = e4_data_dir / "e4_source_manifest.csv"
    manifest = pd.read_csv(
        manifest_path,
        dtype={
            "source_model_id": str,
            "source_pool": str,
            "checkpoint_relpath": str,
            "split": str,
        },
    )
    test_rows = manifest.loc[manifest["split"].astype(str) == "test"]
    if len(test_rows) != expected_test_count:
        raise ValueError(
            f"Expected {expected_test_count} TEST source rows, found {len(test_rows)}"
        )
    verified = 0
    by_pool: dict[str, int] = {}
    for row in test_rows.itertuples(index=False):
        pool = str(row.source_pool)
        if pool not in source_roots:
            raise ValueError(f"Unknown source pool in TEST manifest: {pool!r}")
        model_rel = Path(str(row.source_model_id))
        checkpoint_rel = Path(str(row.checkpoint_relpath))
        for candidate in (model_rel, checkpoint_rel):
            if candidate.is_absolute() or ".." in candidate.parts or not str(candidate):
                raise RuntimeError(f"Unsafe TEST checkpoint path at source row {row.row_index}")
        root = source_roots[pool]
        model_dir = (root / model_rel).resolve(strict=True)
        checkpoint_path = (root / checkpoint_rel).resolve(strict=True)
        if not checkpoint_path.is_relative_to(model_dir):
            raise RuntimeError(
                f"TEST checkpoint path escapes source model directory at row {row.row_index}"
            )
        if not (model_dir / "params.json").is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing TEST host checkpoint metadata or state_dict at source row {row.row_index}"
            )
        verified += 1
        by_pool[pool] = by_pool.get(pool, 0) + 1
    return {
        "test_checkpoint_paths_verified": verified,
        "test_checkpoint_paths_by_pool": by_pool,
        "checkpoint_contents_read": False,
    }


def _train_only_rms_deciles(
    weights: np.ndarray,
    train_rows: np.ndarray,
    test_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute decile boundaries from TRAIN identities only."""
    train_rms_parts: list[np.ndarray] = []
    for start in range(0, len(train_rows), 256):
        block = np.asarray(weights[train_rows[start : start + 256]], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("Non-finite values encountered in E4 TRAIN while computing RMS strata")
        train_rms_parts.append(
            np.sqrt(np.mean(np.square(block), axis=1, dtype=np.float64))
        )
    train_rms = np.concatenate(train_rms_parts)
    if train_rms.size != len(train_rows) or not np.isfinite(train_rms).all():
        raise ValueError("Invalid TRAIN RMS values")
    boundaries = np.quantile(train_rms, np.arange(0.1, 1.0, 0.1))
    test_rms = np.sqrt(
        np.mean(np.square(test_weights.astype(np.float64)), axis=1, dtype=np.float64)
    )
    if not np.isfinite(test_rms).all():
        raise ValueError("Invalid TEST checkpoint RMS values")
    return np.asarray(boundaries, dtype=np.float64), np.asarray(test_rms, dtype=np.float64)


def _make_stratified_bootstrap_indices(
    strata: list[tuple[str, int]],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Resample checkpoint identities within source_pool × TRAIN-RMS-decile strata."""
    if not strata:
        raise ValueError("Cannot bootstrap an empty TEST split")
    grouped: dict[tuple[str, int], list[int]] = {}
    for idx, key in enumerate(strata):
        grouped.setdefault(key, []).append(idx)
    rng = np.random.Generator(np.random.PCG64(seed))
    sizes = [len(v) for _, v in sorted(grouped.items())]
    n = len(strata)
    sampled = np.empty((n_replicates, n), dtype=np.int32)
    cursor = 0
    for key in sorted(grouped):
        members = np.asarray(grouped[key], dtype=np.int32)
        count = len(members)
        sampled[:, cursor : cursor + count] = rng.choice(
            members, size=(n_replicates, count), replace=True
        )
        cursor += count
    if cursor != n or sum(sizes) != n:
        raise AssertionError("Stratified bootstrap size mismatch")
    return sampled


def _bootstrap_rank_metrics(
    scores_by_identity: np.ndarray,
    bootstrap_indices: np.ndarray,
    *,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized paired-identity bootstrap AUROC and average precision.

    Each identity contributes a matched benign/stego pair. Tied scores receive
    average ranks for AUROC and are handled as a single threshold group for AP.
    """
    scores = np.asarray(scores_by_identity, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != 2:
        raise ValueError("scores_by_identity must have shape (n_identities, 2)")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite detector scores")
    n_replicates, n_ids = bootstrap_indices.shape
    auc_out = np.empty(n_replicates, dtype=np.float64)
    ap_out = np.empty(n_replicates, dtype=np.float64)
    n_values = 2 * n_ids
    labels = np.tile(np.asarray([0, 1], dtype=np.int8), n_ids)
    rank_positions = np.broadcast_to(
        np.arange(1, n_values + 1, dtype=np.float64), (min(batch_size, n_replicates), n_values)
    )

    for start in range(0, n_replicates, batch_size):
        stop = min(start + batch_size, n_replicates)
        idx = bootstrap_indices[start:stop]
        sampled = scores[idx].reshape(stop - start, n_values)

        # AUROC from the Mann-Whitney rank statistic, with average ranks for ties.
        order = np.argsort(sampled, axis=1, kind="mergesort")
        sorted_scores = np.take_along_axis(sampled, order, axis=1)
        batch_positions = rank_positions[: stop - start]
        starts = np.concatenate(
            [
                np.ones((stop - start, 1), dtype=bool),
                sorted_scores[:, 1:] != sorted_scores[:, :-1],
            ],
            axis=1,
        )
        ends = np.concatenate(
            [
                sorted_scores[:, :-1] != sorted_scores[:, 1:],
                np.ones((stop - start, 1), dtype=bool),
            ],
            axis=1,
        )
        start_pos = np.maximum.accumulate(
            np.where(starts, batch_positions, 0.0), axis=1
        )
        end_pos = np.minimum.accumulate(
            np.where(ends, batch_positions, float(n_values) + 1.0)[:, ::-1],
            axis=1,
        )[:, ::-1]
        sorted_ranks = (start_pos + end_pos) / 2.0
        ranks = np.empty_like(sorted_ranks)
        np.put_along_axis(ranks, order, sorted_ranks, axis=1)
        positive_rank_sum = ranks[:, 1::2].sum(axis=1)
        auc_out[start:stop] = (
            positive_rank_sum - n_ids * (n_ids + 1) / 2.0
        ) / float(n_ids * n_ids)

        # Average precision: a whole tied-score block enters at one threshold.
        order_desc = np.argsort(-sampled, axis=1, kind="mergesort")
        sorted_desc = np.take_along_axis(sampled, order_desc, axis=1)
        label_matrix = np.broadcast_to(labels, sorted_desc.shape)
        sorted_labels = np.take_along_axis(label_matrix, order_desc, axis=1)
        cumulative_tp = np.cumsum(sorted_labels, axis=1, dtype=np.int64)
        positions_int = np.broadcast_to(
            np.arange(1, n_values + 1, dtype=np.int64), sorted_desc.shape
        )
        group_end = np.concatenate(
            [
                sorted_desc[:, :-1] != sorted_desc[:, 1:],
                np.ones((stop - start, 1), dtype=bool),
            ],
            axis=1,
        )
        tp_at_end = np.where(group_end, cumulative_tp, 0)
        tp_before = np.concatenate(
            [
                np.zeros((stop - start, 1), dtype=np.int64),
                np.maximum.accumulate(tp_at_end, axis=1)[:, :-1],
            ],
            axis=1,
        )
        group_tp = np.where(group_end, cumulative_tp - tp_before, 0)
        precision_at_end = cumulative_tp / positions_int
        ap_out[start:stop] = (
            (precision_at_end * group_tp).sum(axis=1) / float(n_ids)
        )

    return auc_out, ap_out


def _bootstrap_rank_metrics_across_fits(
    scores_by_fit: np.ndarray,
    bootstrap_indices: np.ndarray,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap fit-macro AUROC/AP, keeping all fits paired by resampled identity."""
    scores = np.asarray(scores_by_fit, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[2] != 2:
        raise ValueError("scores_by_fit must have shape (n_fits, n_identities, 2)")
    if scores.shape[1] != bootstrap_indices.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Invalid fit score stack or bootstrap identity dimension")
    n_fits, n_ids, _ = scores.shape
    n_replicates = bootstrap_indices.shape[0]
    n_values = 2 * n_ids
    labels = np.tile(np.asarray([0, 1], dtype=np.int8), n_ids)
    auc_out = np.empty(n_replicates, dtype=np.float64)
    ap_out = np.empty(n_replicates, dtype=np.float64)
    positions = np.arange(1, n_values + 1, dtype=np.float64)[None, None, :]

    for start in range(0, n_replicates, batch_size):
        stop = min(start + batch_size, n_replicates)
        idx = bootstrap_indices[start:stop]
        sampled = scores[:, idx, :].reshape(n_fits, stop - start, n_values).transpose(1, 0, 2)

        # AUROC per fit, with average ranks for tied scores.
        order = np.argsort(sampled, axis=2, kind="mergesort")
        sorted_scores = np.take_along_axis(sampled, order, axis=2)
        starts = np.concatenate(
            [
                np.ones((stop - start, n_fits, 1), dtype=bool),
                sorted_scores[:, :, 1:] != sorted_scores[:, :, :-1],
            ],
            axis=2,
        )
        ends = np.concatenate(
            [
                sorted_scores[:, :, :-1] != sorted_scores[:, :, 1:],
                np.ones((stop - start, n_fits, 1), dtype=bool),
            ],
            axis=2,
        )
        rank_positions = np.broadcast_to(positions, sorted_scores.shape)
        start_pos = np.maximum.accumulate(
            np.where(starts, rank_positions, 0.0), axis=2
        )
        end_pos = np.minimum.accumulate(
            np.where(ends, rank_positions, float(n_values) + 1.0)[:, :, ::-1],
            axis=2,
        )[:, :, ::-1]
        sorted_ranks = (start_pos + end_pos) / 2.0
        ranks = np.empty_like(sorted_ranks)
        np.put_along_axis(ranks, order, sorted_ranks, axis=2)
        positive_rank_sum = ranks[:, :, 1::2].sum(axis=2)
        auc_per_fit = (
            positive_rank_sum - n_ids * (n_ids + 1) / 2.0
        ) / float(n_ids * n_ids)

        # Average precision per fit; tied scores enter as one threshold group.
        order_desc = np.argsort(-sampled, axis=2, kind="mergesort")
        sorted_desc = np.take_along_axis(sampled, order_desc, axis=2)
        label_matrix = np.broadcast_to(labels, sorted_desc.shape)
        sorted_labels = np.take_along_axis(label_matrix, order_desc, axis=2)
        cumulative_tp = np.cumsum(sorted_labels, axis=2, dtype=np.int64)
        positions_int = np.broadcast_to(
            np.arange(1, n_values + 1, dtype=np.int64), sorted_desc.shape
        )
        group_end = np.concatenate(
            [
                sorted_desc[:, :, :-1] != sorted_desc[:, :, 1:],
                np.ones((stop - start, n_fits, 1), dtype=bool),
            ],
            axis=2,
        )
        tp_at_end = np.where(group_end, cumulative_tp, 0)
        tp_before = np.concatenate(
            [
                np.zeros((stop - start, n_fits, 1), dtype=np.int64),
                np.maximum.accumulate(tp_at_end, axis=2)[:, :, :-1],
            ],
            axis=2,
        )
        group_tp = np.where(group_end, cumulative_tp - tp_before, 0)
        precision_at_end = cumulative_tp / positions_int
        ap_per_fit = (
            (precision_at_end * group_tp).sum(axis=2) / float(n_ids)
        )

        auc_out[start:stop] = auc_per_fit.mean(axis=1)
        ap_out[start:stop] = ap_per_fit.mean(axis=1)

    return auc_out, ap_out


def _bootstrap_mean(
    values: np.ndarray, bootstrap_indices: np.ndarray
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Bootstrap mean expects a finite 1D vector")
    return arr[bootstrap_indices].mean(axis=1)


def _ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(
        np.asarray(values, dtype=np.float64),
        [(1.0 - BOOTSTRAP_LEVEL) / 2.0, 1.0 - (1.0 - BOOTSTRAP_LEVEL) / 2.0],
    )
    return float(low), float(high)


def _score_predictions(
    *,
    fit_obj: Any,
    detector: str,
    repeat: int,
    eta: float,
    images: np.ndarray,
    test_metadata: pd.DataFrame,
    score_store: dict[tuple[str, int, str, str], np.ndarray],
    score_writer: csv.DictWriter,
    metrics_per_fit: list[dict[str, Any]],
) -> None:
    threshold_payload = fit_obj.validation_thresholds
    scores_by_method = fit_obj.score(images, batch_size=64)
    labels = np.tile(np.asarray([0, 1], dtype=np.int64), len(test_metadata))
    y_flat = labels
    score_arrays: dict[str, np.ndarray] = {}

    for method in METHODS:
        scores = np.asarray(scores_by_method[method], dtype=np.float64)
        if scores.shape != (2 * len(test_metadata),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid {method} scores from Detector {detector} fit_{repeat:02d}")
        paired = scores.reshape(len(test_metadata), 2)
        score_store[(detector, repeat, eta_key(eta), method)] = paired
        score_arrays[method] = paired

        thresholds = {
            target: _read_fit_threshold(
                threshold_payload, detector=detector, method=method, target_fpr=target
            )
            for target in TARGET_FPRS
        }
        predictions = {
            target: (scores > threshold).astype(np.int64)
            for target, threshold in thresholds.items()
        }

        for idx, record in enumerate(test_metadata.itertuples(index=False)):
            common = {
                "detector": detector,
                "repeat": repeat,
                "fit_seed": int(fit_obj.fit_config["fit_seed"]),
                "eta": float(eta),
                "row_index": int(record.row_index),
                "model_id": str(record.model_id),
                "checkpoint_sha256": str(record.checkpoint_sha256),
                "source_pool": str(record.source_pool),
                "rms_decile_train_reference": int(record.rms_decile_train_reference),
            }
            for pair_pos, (condition, label) in enumerate((("benign", 0), ("stego", 1))):
                flat_pos = 2 * idx + pair_pos
                score_writer.writerow(
                    {
                        **common,
                        "method": method,
                        "condition": condition,
                        "label": label,
                        "score_margin": float(scores[flat_pos]),
                        "threshold_fpr_0.01": thresholds[0.01],
                        "prediction_fpr_0.01": int(predictions[0.01][flat_pos]),
                        "threshold_fpr_0.05": thresholds[0.05],
                        "prediction_fpr_0.05": int(predictions[0.05][flat_pos]),
                    }
                )

        for target in TARGET_FPRS:
            threshold = thresholds[target]
            metrics = calc_binary_metrics(y_flat, scores, threshold)
            metrics_per_fit.append(
                {
                    "detector": detector,
                    "repeat": repeat,
                    "fit_seed": int(fit_obj.fit_config["fit_seed"]),
                    "eta": float(eta),
                    "method": method,
                    "target_fpr": target,
                    "threshold": threshold,
                    "AUROC": metrics["auroc"],
                    "AUPRC": metrics["auprc"],
                    "TPR_at_FPR_target": metrics["recall"],
                    "FPR": metrics["fpr"],
                    "FNR": metrics["fnr"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "n_test_identities": int(len(test_metadata)),
                    "n_test_examples": int(len(y_flat)),
                }
            )


def _aggregate_detector_metrics(
    *,
    score_store: dict[tuple[str, int, str, str], np.ndarray],
    test_metadata: pd.DataFrame,
    bootstrap_indices: np.ndarray,
    metrics_per_fit: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], dict[str, np.ndarray]]]:
    aggregate_rows: list[dict[str, Any]] = []
    bootstrap_store: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    n_ids = len(test_metadata)
    y_flat = np.tile(np.asarray([0, 1], dtype=np.int64), n_ids)

    for detector in DETECTORS:
        for eta in (0.0, 0.005, 0.0075, 0.01, 0.02):
            ekey = eta_key(eta)
            for method in METHODS:
                per_fit = [
                    score_store[(detector, repeat, ekey, method)]
                    for repeat in range(10)
                ]
                stack = np.stack(per_fit, axis=0)
                point_auroc = float(
                    np.mean([roc_auc_score(y_flat, fit_scores.reshape(-1)) for fit_scores in per_fit])
                )
                point_auprc = float(
                    np.mean([average_precision_score(y_flat, fit_scores.reshape(-1)) for fit_scores in per_fit])
                )
                boot_auc, boot_ap = _bootstrap_rank_metrics_across_fits(
                    stack, bootstrap_indices
                )
                pred_rates_by_target: dict[float, np.ndarray] = {}

                for target in TARGET_FPRS:
                    pred_stack = np.stack(
                        [
                            (per_fit[repeat] > _threshold_for_repeat(
                                metrics_per_fit,
                                detector=detector,
                                repeat=repeat,
                                eta=eta,
                                method=method,
                                target=target,
                            )).astype(np.float64)
                            for repeat in range(10)
                        ],
                        axis=0,
                    )
                    pred_rates = pred_stack.mean(axis=0)
                    pred_rates_by_target[target] = pred_rates
                    point_fpr = float(pred_rates[:, 0].mean())
                    point_tpr = float(pred_rates[:, 1].mean())
                    point_fnr = 1.0 - point_tpr
                    point_balanced = 0.5 * (point_tpr + 1.0 - point_fpr)

                    sampled = pred_rates[bootstrap_indices]
                    boot_fpr = sampled[:, :, 0].mean(axis=1)
                    boot_tpr = sampled[:, :, 1].mean(axis=1)
                    boot_fnr = 1.0 - boot_tpr
                    boot_balanced = 0.5 * (boot_tpr + 1.0 - boot_fpr)
                    boot_values = {
                        "AUROC": boot_auc,
                        "AUPRC": boot_ap,
                        "TPR_at_FPR_target": boot_tpr,
                        "FPR": boot_fpr,
                        "FNR": boot_fnr,
                        "balanced_accuracy": boot_balanced,
                    }
                    bootstrap_store[(detector, ekey, f"{method}:{target:.2f}")] = boot_values

                    ci_values = {
                        name: _ci(values) for name, values in boot_values.items()
                    }
                    aggregate_rows.append(
                        {
                            "detector": detector,
                            "eta": eta,
                            "method": method,
                            "target_fpr": target,
                            "AUROC": point_auroc,
                            "AUROC_ci95_low": ci_values["AUROC"][0],
                            "AUROC_ci95_high": ci_values["AUROC"][1],
                            "AUPRC": point_auprc,
                            "AUPRC_ci95_low": ci_values["AUPRC"][0],
                            "AUPRC_ci95_high": ci_values["AUPRC"][1],
                            "TPR_at_FPR_target": point_tpr,
                            "TPR_ci95_low": ci_values["TPR_at_FPR_target"][0],
                            "TPR_ci95_high": ci_values["TPR_at_FPR_target"][1],
                            "FPR": point_fpr,
                            "FPR_ci95_low": ci_values["FPR"][0],
                            "FPR_ci95_high": ci_values["FPR"][1],
                            "FNR": point_fnr,
                            "FNR_ci95_low": ci_values["FNR"][0],
                            "FNR_ci95_high": ci_values["FNR"][1],
                            "balanced_accuracy": point_balanced,
                            "balanced_accuracy_ci95_low": ci_values["balanced_accuracy"][0],
                            "balanced_accuracy_ci95_high": ci_values["balanced_accuracy"][1],
                            "aggregation": (
                                "arithmetic mean of the 10 fit-level AUROC/AUPRC values; "
                                "mean of the 10 fit-specific frozen-threshold votes for "
                                "TPR/FPR/FNR/balanced_accuracy"
                            ),
                            "bootstrap_unit": "source checkpoint identity",
                            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                            "bootstrap_seed": BOOTSTRAP_SEED,
                            "bootstrap_strata": "source_pool x TRAIN-only RMS decile",
                        }
                    )
    return pd.DataFrame(aggregate_rows), bootstrap_store


def _threshold_for_repeat(
    metrics_per_fit: pd.DataFrame,
    *,
    detector: str,
    repeat: int,
    eta: float,
    method: str,
    target: float,
) -> float:
    match = metrics_per_fit.loc[
        (metrics_per_fit["detector"] == detector)
        & (metrics_per_fit["repeat"] == repeat)
        & np.isclose(metrics_per_fit["eta"].astype(float), eta)
        & (metrics_per_fit["method"] == method)
        & np.isclose(metrics_per_fit["target_fpr"].astype(float), target)
    ]
    if len(match) != 1:
        raise ValueError(
            f"Expected exactly one threshold row for {detector}/{repeat}/{eta}/{method}/{target}"
        )
    return float(match.iloc[0]["threshold"])


def _paired_bc_differences(
    aggregate: pd.DataFrame,
    bootstrap_store: dict[tuple[str, str, str], dict[str, np.ndarray]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metrics = (
        "AUROC", "AUPRC", "TPR_at_FPR_target", "FPR", "FNR", "balanced_accuracy"
    )
    for eta in (0.0, 0.005, 0.0075, 0.01, 0.02):
        for method in METHODS:
            for target in TARGET_FPRS:
                b = bootstrap_store[("B", eta_key(eta), f"{method}:{target:.2f}")]
                c = bootstrap_store[("C", eta_key(eta), f"{method}:{target:.2f}")]
                b_row = aggregate.loc[
                    (aggregate["detector"] == "B")
                    & np.isclose(aggregate["eta"].astype(float), eta)
                    & (aggregate["method"] == method)
                    & np.isclose(aggregate["target_fpr"].astype(float), target)
                ].iloc[0]
                c_row = aggregate.loc[
                    (aggregate["detector"] == "C")
                    & np.isclose(aggregate["eta"].astype(float), eta)
                    & (aggregate["method"] == method)
                    & np.isclose(aggregate["target_fpr"].astype(float), target)
                ].iloc[0]
                for metric in metrics:
                    diff_boot = c[metric] - b[metric]
                    low, high = _ci(diff_boot)
                    rows.append(
                        {
                            "eta": eta,
                            "method": method,
                            "target_fpr": target,
                            "comparison": "Detector C minus Detector B",
                            "metric": metric,
                            "difference_C_minus_B": float(c_row[metric] - b_row[metric]),
                            "ci95_low": low,
                            "ci95_high": high,
                            "bootstrap_unit": "paired source checkpoint identity",
                            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                            "bootstrap_seed": BOOTSTRAP_SEED,
                        }
                    )
    return pd.DataFrame(rows)


def _summarize_identity_metrics(
    *,
    frame: pd.DataFrame,
    metric_columns: list[str],
    bootstrap_indices: np.ndarray,
    group_column: str,
    group_values: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    indexed = frame.sort_values("row_index").reset_index(drop=True)
    for group_value in group_values:
        subset = indexed.loc[np.isclose(indexed[group_column].astype(float), group_value)]
        if len(subset) != bootstrap_indices.shape[1]:
            raise ValueError(
                f"Expected {bootstrap_indices.shape[1]} identities for {group_column}={group_value}, "
                f"found {len(subset)}"
            )
        for metric in metric_columns:
            values = subset[metric].to_numpy(dtype=np.float64)
            boot = _bootstrap_mean(values, bootstrap_indices)
            low, high = _ci(boot)
            rows.append(
                {
                    group_column: group_value,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_unit": "source checkpoint identity",
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    return pd.DataFrame(rows)


def _evaluate_host_function(
    *,
    weights_by_test: np.ndarray,
    stego_by_test: np.ndarray,
    test_metadata: pd.DataFrame,
    source_roots: dict[str, Path],
    host_inputs: dict[str, Any],
    reference_rms: float,
    noise_master_seed: int,
    etas: list[float],
) -> pd.DataFrame:
    """Reconstruct each original host checkpoint and audit STL-10 validation accuracy."""
    import torch

    from scripts.e4.eval_qim_awgn_host_accuracy import (
        ACT,
        SmallZooCNN,
        evaluate_model,
        reshaped_state_from_flat,
    )

    x = host_inputs["images"]
    y = host_inputs["labels"]
    expected_signature = host_inputs["fixed_signature"]
    rows: list[dict[str, Any]] = []

    for idx, meta in enumerate(test_metadata.itertuples(index=False)):
        if idx % 25 == 0 or idx + 1 == len(test_metadata):
            print(
                f"Host-function audit: checkpoint {idx + 1}/{len(test_metadata)}",
                flush=True,
            )
        source_pool = str(meta.source_pool)
        if source_pool not in source_roots:
            raise ValueError(f"Unknown source_pool {source_pool!r} in TEST manifest")
        root = source_roots[source_pool]
        source_model_rel = Path(str(meta.source_model_id))
        checkpoint_rel = Path(str(meta.checkpoint_relpath))
        if (
            source_model_rel.is_absolute()
            or checkpoint_rel.is_absolute()
            or ".." in source_model_rel.parts
            or ".." in checkpoint_rel.parts
        ):
            raise RuntimeError(f"Unsafe checkpoint path at E4 row_index={meta.row_index}")
        model_dir = (root / source_model_rel).resolve(strict=True)
        checkpoint_path = (root / checkpoint_rel).resolve(strict=True)
        if not checkpoint_path.is_relative_to(model_dir):
            raise RuntimeError(f"Checkpoint path escapes model directory at row_index={meta.row_index}")
        if sha256_file(checkpoint_path) != str(meta.checkpoint_sha256):
            raise RuntimeError(f"Source checkpoint SHA-256 mismatch at row_index={meta.row_index}")

        params_path = model_dir / "params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"Missing params.json at {params_path}")
        params = json.loads(params_path.read_text(encoding="utf-8"))
        if (
            params.get("model::type") != "CNN"
            or int(params.get("model::channels_in", -1)) != 3
            or "model::nlin" not in params
            or "model::dropout" not in params
        ):
            raise ValueError(f"Unexpected SmallZooCNN params at row_index={meta.row_index}")
        activation = str(params["model::nlin"])
        dropout = float(params["model::dropout"])
        if activation not in ACT:
            raise ValueError(f"Unsupported host activation {activation!r}")
        net = SmallZooCNN(activation=activation, dropout=dropout)

        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise TypeError(f"Checkpoint is not a state_dict at row_index={meta.row_index}")
        actual_signature = [(k, tuple(v.shape)) for k, v in state.items()]
        if actual_signature != expected_signature:
            raise ValueError(f"Host checkpoint parameter signature mismatch at row_index={meta.row_index}")
        flat_checkpoint = np.concatenate(
            [
                tensor.detach().cpu().contiguous().numpy().reshape(-1)
                for tensor in state.values()
            ]
        ).astype(np.float32, copy=False)
        benign = np.asarray(weights_by_test[idx], dtype=np.float32)
        if not np.array_equal(flat_checkpoint, benign):
            raise RuntimeError(
                f"Source checkpoint values differ from weights.npy at row_index={meta.row_index}"
            )
        stego = np.asarray(stego_by_test[idx], dtype=np.float32)

        benign_correct, n_total, _ = evaluate_model(net, state, x, y)
        benign_accuracy = benign_correct / n_total
        stego_correct, _, _ = evaluate_model(
            net, reshaped_state_from_flat(state, stego), x, y
        )
        stego_accuracy = stego_correct / n_total

        for eta in etas:
            noise = sample_awgn(
                benign.size,
                sigma=float(eta) * float(reference_rms),
                master_seed=noise_master_seed,
                repeat=TEST_NOISE_REPEAT,
                row_index=int(meta.row_index),
                noise_ratio=float(eta),
            )
            benign_noisy = apply_awgn(benign, noise)
            stego_noisy = apply_awgn(stego, noise)
            if eta == 0.0:
                benign_awgn_accuracy = benign_accuracy
                stego_awgn_accuracy = stego_accuracy
            else:
                b_correct, _, _ = evaluate_model(
                    net, reshaped_state_from_flat(state, benign_noisy), x, y
                )
                s_correct, _, _ = evaluate_model(
                    net, reshaped_state_from_flat(state, stego_noisy), x, y
                )
                benign_awgn_accuracy = b_correct / n_total
                stego_awgn_accuracy = s_correct / n_total

            rows.append(
                {
                    "row_index": int(meta.row_index),
                    "model_id": str(meta.model_id),
                    "checkpoint_sha256": str(meta.checkpoint_sha256),
                    "source_pool": source_pool,
                    "rms_decile_train_reference": int(meta.rms_decile_train_reference),
                    "eta": float(eta),
                    "host_activation": activation,
                    "host_dropout": dropout,
                    "n_images": int(n_total),
                    "benign_accuracy": benign_accuracy,
                    "stego_accuracy": stego_accuracy,
                    "benign_awgn_accuracy": benign_awgn_accuracy,
                    "stego_awgn_accuracy": stego_awgn_accuracy,
                    "delta_stego_vs_benign": stego_accuracy - benign_accuracy,
                    "delta_benign_awgn_vs_benign": benign_awgn_accuracy - benign_accuracy,
                    "delta_stego_awgn_vs_benign": stego_awgn_accuracy - benign_accuracy,
                    "delta_stego_awgn_vs_benign_awgn": stego_awgn_accuracy - benign_awgn_accuracy,
                    "stego_clean_relative_l2": relative_l2(benign, stego),
                    "benign_noisy_relative_l2": relative_l2(benign, benign_noisy),
                    "stego_noisy_vs_stego_relative_l2": relative_l2(stego, stego_noisy),
                    "stego_noisy_vs_benign_relative_l2": relative_l2(benign, stego_noisy),
                    "noisy_pair_relative_l2": relative_l2(benign_noisy, stego_noisy),
                    "all_finite": bool(
                        np.isfinite(benign_noisy).all() and np.isfinite(stego_noisy).all()
                    ),
                }
            )
        del net, state

    return pd.DataFrame(rows)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def run(args: argparse.Namespace) -> None:
    data_dir = args.e4_data_dir.expanduser().resolve(strict=True)
    manifest_dir = args.manifest_dir.expanduser().resolve(strict=True)
    a_dir = args.detector_a_dir.expanduser().resolve(strict=True)
    bc_dir = args.detectors_bc_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()

    if args.n_images < 16 or args.n_images > 2000:
        raise ValueError("--n-images must be between 16 and 2000")
    if args.dry_run == args.execute_held_out_test:
        raise ValueError("Specify exactly one of --dry-run or --execute-held-out-test")
    dirty_status = git_value("status", "--porcelain")
    if dirty_status:
        raise RuntimeError(
            "E4 held-out evaluation requires a clean Git worktree; "
            "commit or discard local changes before running."
        )
    if args.dry_run:
        if out_dir.exists():
            raise FileExistsError(f"Output directory already exists: {out_dir}")
    else:
        if out_dir.exists():
            raise FileExistsError(
                f"Output directory already exists; refusing to overwrite or repeat TEST evaluation: {out_dir}"
            )

    # Re-run the no-TEST gate in the same process, immediately before any access.
    preflight = run_preflight(
        e4_data_dir=data_dir,
        manifest_dir=manifest_dir,
        detector_a_dir=a_dir,
        detectors_bc_dir=bc_dir,
    )
    if preflight.get("eligible_to_open_test_split") is not True:
        raise RuntimeError("Held-out TEST preflight did not authorize evaluation")

    specs = verify_and_load_specs(manifest_dir)
    ci_cfg = specs.protocol["evaluation"]["confidence_intervals"]
    if (
        float(ci_cfg["level"]) != BOOTSTRAP_LEVEL
        or int(ci_cfg["bootstrap_replicates"]) != BOOTSTRAP_REPLICATES
        or int(ci_cfg["seed"]) != BOOTSTRAP_SEED
        or str(ci_cfg["unit"]) != "source checkpoint identity"
    ):
        raise ValueError("Bootstrap settings differ from the frozen E4 protocol")

    host_inputs = _prepare_host_inputs(
        args.fixed_extraction_dir,
        args.random_extraction_dir,
        args.dataset,
        e1_extraction_dir=args.e1_extraction_dir,
        n_images=args.n_images,
        image_seed=args.image_seed,
    )

    host_path_audit = _verify_test_checkpoint_inventory(
        e4_data_dir=data_dir,
        source_roots={
            "fixed_seed": host_inputs["fixed_source_root"],
            "random_seed": host_inputs["random_source_root"],
        },
        expected_test_count=int(
            verify_and_load_specs(manifest_dir).protocol["source_dataset"]["split_sizes"]["test"]
        ),
    )

    if args.dry_run:
        print("E4 TEST EVALUATION DRY-RUN OK")
        print(f"Preflight status: {preflight['status']}")
        print(f"Verified detector fits: {preflight['detector_fits_verified']}")
        print(f"STL-10 validation images selected: {args.n_images}/{host_inputs['valset_total']}")
        print(f"Dataset: {host_inputs['dataset_path']}")
        print(f"Fixed source root: {host_inputs['fixed_source_root']}")
        print(f"Random source root: {host_inputs['random_source_root']}")
        print(f"Source input kinds: fixed={host_inputs['fixed_source_kind']}, "
              f"random={host_inputs['random_source_kind']}")
        print(f"E1 parameter signature: {len(host_inputs['e1_parameter_signature'])} tensors")
        print(f"TEST source checkpoint files present: {host_path_audit['test_checkpoint_paths_verified']}")
        print(f"TEST source paths by pool: {host_path_audit['test_checkpoint_paths_by_pool']}")
        print("No E4 TEST weight vectors or checkpoint contents were read.")
        return

    # Create output and the write-once ledger before indexing a TEST vector.
    print("Preflight and host-input dry checks passed; opening the frozen TEST split.", flush=True)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=False, exist_ok=False)
    ledger_path = out_dir / "test_access_ledger.json"
    ledger = {
        "evaluation_id": "e4_qim_model_xray_noise_robustness_test_v1",
        "status": "started",
        "started_unix": time.time(),
        "test_access_authorized_by_preflight": True,
        "preflight_project_commit": preflight["project_commit_at_preflight"],
        "test_vectors_accessed": True,
        "re_run_policy": "write-once output directory; no overwrite or test-based tuning",
    }
    with ledger_path.open("x", encoding="utf-8") as stream:
        json.dump(ledger, stream, indent=2, sort_keys=True)
        stream.write("\n")

    protocol = specs.protocol
    source_manifest_path = data_dir / "e4_source_manifest.csv"
    manifest = pd.read_csv(
        source_manifest_path,
        dtype={
            "model_id": str, "source_model_id": str, "source_pool": str,
            "checkpoint_sha256": str, "split": str,
        },
    )
    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(int)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)
    test_metadata = manifest.loc[manifest["split"].astype(str) == "test"].copy()
    test_metadata = test_metadata.sort_values("row_index").reset_index(drop=True)
    test_rows = test_metadata["row_index"].to_numpy(dtype=np.int64)
    if len(test_rows) != int(protocol["source_dataset"]["split_sizes"]["test"]):
        raise ValueError("Unexpected E4 TEST identity count after access gate")

    weights_mmap = np.load(data_dir / "weights.npy", mmap_mode="r", allow_pickle=False)
    test_weights = np.asarray(weights_mmap[test_rows], dtype=np.float32)
    if test_weights.shape != (len(test_rows), 2864) or not np.isfinite(test_weights).all():
        raise ValueError("Invalid TEST weight matrix")
    train_rows = manifest.loc[
        manifest["split"].astype(str) == "train", "row_index"
    ].to_numpy(dtype=np.int64)
    rms_boundaries, test_rms = _train_only_rms_deciles(
        weights_mmap, train_rows, test_weights
    )
    test_metadata["checkpoint_rms"] = test_rms
    test_metadata["rms_decile_train_reference"] = (
        np.searchsorted(rms_boundaries, test_rms, side="right") + 1
    ).astype(int)
    test_metadata["row_index"] = test_metadata["row_index"].astype(int)
    _write_csv(test_metadata, out_dir / "test_identity_metadata.csv")

    qim_cfg = protocol["qim"]
    noise_cfg = protocol["noise_channel"]
    etas = [float(x) for x in noise_cfg["test_eta"]]
    master_seed = int(qim_cfg["master_seed"])
    qim_repeat = int(qim_cfg["repeat"])
    n_bits = int(qim_cfg["n_bits"])
    repetitions = int(qim_cfg["repetitions"])
    delta_absolute = float(qim_cfg["delta_absolute"])
    reference_rms = float(qim_cfg["reference_rms"])
    awgn_addendum = specs.addendum["awgn"]
    noise_master_seed = int(awgn_addendum["master_seed"])
    expected_test_noise_repeat = int(awgn_addendum["seed_repeat_domains"]["test"])
    if TEST_NOISE_REPEAT != 200 or expected_test_noise_repeat != TEST_NOISE_REPEAT:
        raise ValueError(
            f"Unexpected frozen TEST noise domain: constant={TEST_NOISE_REPEAT}, "
            f"addendum={expected_test_noise_repeat}"
        )

    stego_weights = np.empty_like(test_weights)
    payloads = np.empty((len(test_rows), n_bits), dtype=np.uint8)
    for idx, row_index in enumerate(test_rows):
        payload = generate_inert_payload(
            n_bits=n_bits,
            master_seed=master_seed,
            repeat=qim_repeat,
            row_index=int(row_index),
        )
        payloads[idx] = payload
        stego_weights[idx] = embed_qim(
            test_weights[idx],
            payload,
            delta=delta_absolute,
            repetitions=repetitions,
            master_seed=master_seed,
            repeat=qim_repeat,
            row_index=int(row_index),
        )

    work_dir = out_dir / ".work"
    work_dir.mkdir()
    converter = upstream_gf_converter(imsize=100)
    gf_paths: dict[str, Path] = {}
    decoder_rows: list[dict[str, Any]] = []
    gf_hashes: dict[str, str] = {}

    for eta in etas:
        print(f"Building paired TEST GF images for eta={eta:g} ...", flush=True)
        ekey = eta_key(eta)
        image_path = work_dir / f"test_gf_eta_{ekey.replace('.', 'p')}.npy"
        gf_memmap = np.lib.format.open_memmap(
            image_path,
            mode="w+",
            dtype=np.float32,
            shape=(2 * len(test_rows), 100, 100),
        )
        gf_paths[ekey] = image_path
        for start in range(0, len(test_rows), TEST_BATCH_SIZE):
            stop = min(start + TEST_BATCH_SIZE, len(test_rows))
            weight_pairs: list[np.ndarray] = []
            pending_records: list[dict[str, Any]] = []
            for local_idx in range(start, stop):
                row_index = int(test_rows[local_idx])
                benign = test_weights[local_idx]
                stego = stego_weights[local_idx]
                sigma = eta * reference_rms
                noise = sample_awgn(
                    benign.size,
                    sigma=sigma,
                    master_seed=noise_master_seed,
                    repeat=TEST_NOISE_REPEAT,
                    row_index=row_index,
                    noise_ratio=eta,
                )
                benign_noisy = apply_awgn(benign, noise)
                stego_noisy = apply_awgn(stego, noise)
                decoded = decode_qim(
                    stego_noisy,
                    n_bits=n_bits,
                    delta=delta_absolute,
                    repetitions=repetitions,
                    master_seed=master_seed,
                    repeat=qim_repeat,
                    row_index=row_index,
                )
                bit_errors = int(np.count_nonzero(payloads[local_idx] != decoded))
                noise_sha = hashlib.sha256(noise.tobytes()).hexdigest()
                pending_records.append(
                    {
                        "row_index": row_index,
                        "model_id": str(test_metadata.iloc[local_idx]["model_id"]),
                        "checkpoint_sha256": str(test_metadata.iloc[local_idx]["checkpoint_sha256"]),
                        "source_pool": str(test_metadata.iloc[local_idx]["source_pool"]),
                        "rms_decile_train_reference": int(
                            test_metadata.iloc[local_idx]["rms_decile_train_reference"]
                        ),
                        "eta": eta,
                        "sigma": sigma,
                        "noise_repeat": TEST_NOISE_REPEAT,
                        "noise_sha256": noise_sha,
                        "payload_sha256": hashlib.sha256(payloads[local_idx].tobytes()).hexdigest(),
                        "bit_errors": bit_errors,
                        "ber": bit_errors / n_bits,
                        "exact_recovery": int(bit_errors == 0),
                        "stego_clean_relative_l2": relative_l2(benign, stego),
                        "benign_noisy_relative_l2": relative_l2(benign, benign_noisy),
                        "stego_noisy_vs_stego_relative_l2": relative_l2(stego, stego_noisy),
                        "stego_noisy_vs_benign_relative_l2": relative_l2(benign, stego_noisy),
                        "noisy_pair_relative_l2": relative_l2(benign_noisy, stego_noisy),
                        "all_finite": bool(
                            np.isfinite(benign_noisy).all() and np.isfinite(stego_noisy).all()
                        ),
                    }
                )
                weight_pairs.extend((benign_noisy, stego_noisy))

            images = converter(np.stack(weight_pairs, axis=0).astype(np.float32, copy=False))
            if images.shape != (2 * (stop - start), 100, 100):
                raise ValueError(f"Unexpected GF image shape at eta={eta}: {images.shape}")
            gf_memmap[2 * start : 2 * stop] = images
            decoder_rows.extend(pending_records)
        gf_memmap.flush()
        del gf_memmap
        gf_hashes[ekey] = sha256_file(image_path)

    del weights_mmap

    # Detector inference: the 30 frozen fits all see the exact same cached TEST GF tensors.
    score_store: dict[tuple[str, int, str, str], np.ndarray] = {}
    fit_metrics_rows: list[dict[str, Any]] = []
    prediction_path = out_dir / "detector_scores_per_checkpoint.csv.gz"
    prediction_fields = [
        "detector", "repeat", "fit_seed", "eta", "row_index", "model_id",
        "checkpoint_sha256", "source_pool", "rms_decile_train_reference",
        "method", "condition", "label", "score_margin",
        "threshold_fpr_0.01", "prediction_fpr_0.01",
        "threshold_fpr_0.05", "prediction_fpr_0.05",
    ]
    with gzip.open(prediction_path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=prediction_fields)
        writer.writeheader()
        for detector in DETECTORS:
            for repeat in range(10):
                print(f"Scoring Detector {detector}, fit_{repeat:02d} ...", flush=True)
                fit_dir = _fit_dir(detector, repeat, a_dir, bc_dir)
                fit_obj = load_detector_a_fit(fit_dir)
                try:
                    for eta in etas:
                        images = np.load(
                            gf_paths[eta_key(eta)], mmap_mode="r", allow_pickle=False
                        )
                        _score_predictions(
                            fit_obj=fit_obj,
                            detector=detector,
                            repeat=repeat,
                            eta=eta,
                            images=images,
                            test_metadata=test_metadata,
                            score_store=score_store,
                            score_writer=writer,
                            metrics_per_fit=fit_metrics_rows,
                        )
                        del images
                    stream.flush()
                finally:
                    del fit_obj
                    try:
                        import tensorflow as tf
                        tf.keras.backend.clear_session()
                        gc.collect()
                    except Exception:
                        pass

    fit_metrics = pd.DataFrame(fit_metrics_rows)
    _write_csv(fit_metrics, out_dir / "detector_metrics_per_fit.csv")

    strata = [
        (str(pool), int(decile))
        for pool, decile in zip(
            test_metadata["source_pool"].astype(str),
            test_metadata["rms_decile_train_reference"].astype(int),
        )
    ]
    bootstrap_indices = _make_stratified_bootstrap_indices(strata)
    aggregate, bootstrap_store = _aggregate_detector_metrics(
        score_store=score_store,
        test_metadata=test_metadata,
        bootstrap_indices=bootstrap_indices,
        metrics_per_fit=fit_metrics,
    )
    _write_csv(aggregate, out_dir / "detector_metrics_aggregate.csv")
    paired = _paired_bc_differences(aggregate, bootstrap_store)
    _write_csv(paired, out_dir / "detector_paired_BC_differences.csv")

    print("Detector inference finished; computing bootstrap intervals ...", flush=True)
    decoder_frame = pd.DataFrame(decoder_rows).sort_values(
        ["eta", "row_index"]
    ).reset_index(drop=True)
    _write_csv(decoder_frame, out_dir / "decoder_per_checkpoint.csv")
    decoder_summary = _summarize_identity_metrics(
        frame=decoder_frame,
        metric_columns=[
            "ber", "exact_recovery", "stego_clean_relative_l2",
            "benign_noisy_relative_l2", "stego_noisy_vs_stego_relative_l2",
            "stego_noisy_vs_benign_relative_l2", "noisy_pair_relative_l2",
        ],
        bootstrap_indices=bootstrap_indices,
        group_column="eta",
        group_values=etas,
    )
    _write_csv(decoder_summary, out_dir / "decoder_summary_with_ci.csv")

    print("Running the STL-10 host-function audit on all 769 TEST checkpoints ...", flush=True)
    host_frame = _evaluate_host_function(
        weights_by_test=test_weights,
        stego_by_test=stego_weights,
        test_metadata=test_metadata,
        source_roots={
            "fixed_seed": host_inputs["fixed_source_root"],
            "random_seed": host_inputs["random_source_root"],
        },
        host_inputs=host_inputs,
        reference_rms=reference_rms,
        noise_master_seed=noise_master_seed,
        etas=etas,
    )
    _write_csv(host_frame, out_dir / "host_function_per_checkpoint.csv")
    host_summary = _summarize_identity_metrics(
        frame=host_frame,
        metric_columns=[
            "benign_accuracy", "stego_accuracy", "benign_awgn_accuracy",
            "stego_awgn_accuracy", "delta_stego_vs_benign",
            "delta_benign_awgn_vs_benign", "delta_stego_awgn_vs_benign",
            "delta_stego_awgn_vs_benign_awgn", "stego_clean_relative_l2",
            "benign_noisy_relative_l2", "stego_noisy_vs_stego_relative_l2",
            "stego_noisy_vs_benign_relative_l2", "noisy_pair_relative_l2",
        ],
        bootstrap_indices=bootstrap_indices,
        group_column="eta",
        group_values=etas,
    )
    _write_csv(host_summary, out_dir / "host_function_summary_with_ci.csv")

    package_versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "tensorflow", "torch"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = "not-installed"

    summary_config = {
        "evaluation_id": "e4_qim_model_xray_noise_robustness_test_v1",
        "package_versions": package_versions,
        "status": "completed",
        "project_commit": git_value("rev-parse", "HEAD"),
        "upstream_submodule_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(manifest_dir / "e4_protocol_final.json"),
        "execution_addendum_sha256": sha256_file(manifest_dir / "e4_execution_addendum_v1.json"),
        "preflight_project_commit": preflight["project_commit_at_preflight"],
        "preflight_report": preflight,
        "host_source_inventory": host_path_audit,
        "test_split": {
            "n_identities": int(len(test_metadata)),
            "source_pool_counts": {
                str(k): int(v)
                for k, v in test_metadata["source_pool"].value_counts().items()
            },
            "row_index_sha256": hashlib.sha256(
                np.asarray(test_rows, dtype="<i8").tobytes()
            ).hexdigest(),
            "weights_dtype": "float32",
            "weights_shape": list(test_weights.shape),
        },
        "rms_stratification": {
            "source": "E4 TRAIN only",
            "quantile_method": "numpy.quantile default linear method at 0.1..0.9",
            "train_decile_boundaries": rms_boundaries.tolist(),
            "bootstrap_strata": "source_pool x TRAIN-only RMS decile",
        },
        "qim": {
            "algorithm": protocol["qim"]["algorithm_id"],
            "master_seed": master_seed,
            "repeat": qim_repeat,
            "n_bits": n_bits,
            "repetitions": repetitions,
            "gamma": float(qim_cfg["gamma"]),
            "delta_absolute": delta_absolute,
            "reference_rms_train_only": reference_rms,
        },
        "awgn": {
            "channel_model": CHANNEL_MODEL_ID,
            "etas": etas,
            "sigma_rule": "eta * frozen E4 TRAIN reference RMS",
            "noise_master_seed": noise_master_seed,
            "noise_repeat_domain": TEST_NOISE_REPEAT,
            "same_noise_for_benign_stego": True,
            "noise_reused_across_all_detectors_and_fits": True,
        },
        "detectors": {
            "fits_per_detector": 10,
            "scoring_methods": list(METHODS),
            "thresholds": "per-fit validation thresholds; no TEST recalibration",
            "aggregation": (
                "arithmetic mean of fit-level AUROC/AUPRC; average of the 10 fit-specific "
                "frozen-threshold binary votes for TPR/FPR/FNR/balanced accuracy"
            ),
        },
        "bootstrap": {
            "level": BOOTSTRAP_LEVEL,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "resample_indices_sha256": hashlib.sha256(
                np.asarray(bootstrap_indices, dtype="<i4").tobytes()
            ).hexdigest(),
            "unit": "source checkpoint identity",
            "stratification": "source_pool x RMS decile with boundaries TRAIN-only",
            "same_identity_resamples_across_noise_conditions": True,
            "paired_B_vs_C": True,
        },
        "host_function": {
            "dataset_path_local_only": str(host_inputs["dataset_path"]),
            "dataset_sha256": host_inputs["dataset_sha256"],
            "e1_source_root_local_only": str(host_inputs["e1_source_root"]),
            "e1_extraction_summary_sha256": host_inputs["e1_extraction_summary_sha256"],
            "fixed_source_root_local_only": str(host_inputs["fixed_source_root"]),
            "random_source_root_local_only": str(host_inputs["random_source_root"]),
            "fixed_source_kind": host_inputs["fixed_source_kind"],
            "random_source_kind": host_inputs["random_source_kind"],
            "e1_parameter_signature_sha256": hashlib.sha256(
                json.dumps(
                    [(name, list(shape)) for name, shape in host_inputs["e1_parameter_signature"]],
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "dataset_valset_total": host_inputs["valset_total"],
            "n_images": args.n_images,
            "image_seed": args.image_seed,
            "sample_indices_sha256": host_inputs["sample_indices_sha256"],
            "checkpoint_sha256_and_flat_weights_verified": True,
        },
        "artifact_hashes": {
            "test_gf_images_by_eta": gf_hashes,
            "preflight_script_sha256": sha256_file(
                PROJECT_ROOT / "scripts/e4/preflight_e4_test_evaluation.py"
            ),
            "evaluator_sha256": sha256_file(Path(__file__).resolve()),
        },
        "test_access": {
            "test_vectors_accessed": True,
            "test_vectors_loaded": int(len(test_metadata)),
            "write_once_ledger": True,
        },
    }
    config_path = out_dir / "test_evaluation_config.json"
    config_path.write_text(
        json.dumps(summary_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Remove temporary GF representations only after every requested metric is saved.
    for path in gf_paths.values():
        path.unlink()
    work_dir.rmdir()

    ledger.update(
        {
            "status": "completed",
            "completed_unix": time.time(),
            "test_identities_evaluated": int(len(test_metadata)),
            "test_eta_conditions": etas,
            "output_config_sha256": sha256_file(config_path),
            "detector_metrics_sha256": sha256_file(out_dir / "detector_metrics_aggregate.csv"),
            "host_function_summary_sha256": sha256_file(
                out_dir / "host_function_summary_with_ci.csv"
            ),
        }
    )
    ledger_path.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("E4 HELD-OUT TEST EVALUATION COMPLETED")
    print(f"Results: {out_dir}")
    print(f"Detector aggregate: {out_dir / 'detector_metrics_aggregate.csv'}")
    print(f"Paired B/C: {out_dir / 'detector_paired_BC_differences.csv'}")
    print(f"Decoder: {out_dir / 'decoder_summary_with_ci.csv'}")
    print(f"Host function: {out_dir / 'host_function_summary_with_ci.csv'}")
    print("TEST was evaluated with the frozen validation thresholds; no thresholds were tuned.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e4-data-dir", type=Path, default=DEFAULT_E4_DATA_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_E4_MANIFEST_DIR)
    parser.add_argument("--detector-a-dir", type=Path, default=DEFAULT_A_RUN_DIR)
    parser.add_argument("--detectors-bc-dir", type=Path, default=DEFAULT_BC_RUN_DIR)
    parser.add_argument("--fixed-extraction-dir", type=Path, required=True)
    parser.add_argument("--random-extraction-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--e1-extraction-dir", type=Path, default=DEFAULT_E1_EXTRACTION_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-images", type=int, default=256)
    parser.add_argument("--image-seed", type=int, default=2026)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute-held-out-test", action="store_true")
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
