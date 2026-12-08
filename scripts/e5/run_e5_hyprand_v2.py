#!/usr/bin/env python3
"""E5 v2 few-shot detector experiment on the frozen CIFAR-10 hyperparameter-random population.

Stages:
  train: build validation conditions, train A/B/C on TRAIN support only, and
         calibrate/score on VALIDATION. TEST rows are never indexed.
  test:  evaluate all completed frozen fits on TEST once. Requires --unblind-test.

Detector A is an in-domain X-LSB X=23 positive control. B is clean-support
QIM. C is noise-aware-support QIM. B/C train at gamma=0.10; all detectors are
evaluated over the frozen gamma x AWGN grid, X-LSB, and L2-matched random
perturbation controls.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external" / "ModelXRay"
for p in (ROOT, UPSTREAM):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.e4.qim_embedding import decode_qim, embed_qim, generate_inert_payload, relative_l2  # noqa: E402
from scripts.e4.run_qim_awgn_pilot import (  # noqa: E402
    CHANNEL_MODEL_ID,
    apply_awgn,
    sample_awgn,
)
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    TARGET_FPRS,
    calc_binary_metrics,
    compute_margin_scores,
    deterministic_payload,
    export_detector_a_fit,
    load_detector_a_fit,
    make_pair_images as make_xlsb_pair_images,
    select_threshold_max_tpr_at_fpr,
    verify_live_vs_exported,
)
from scripts.e4.run_detectors_bc_qim import export_detector_fit  # noqa: E402

DEFAULT_DATA = Path.home() / "mlsec-local/datasets/e5_cifar10_small_hyprand_v2"
DEFAULT_MANIFEST = ROOT / "manifests/e5/cifar10_hyprand_v2/splits.csv"
DEFAULT_PROTOCOL_DIR = ROOT / "manifests/e5/cifar10_hyprand_v2"
DEFAULT_OUT = Path.home() / "mlsec-local/runs/e5/cifar10_hyprand_v2_detectors_v1"
FIT_FILES = (
    "embedding_backbone.keras",
    "embedding_backbone.weights.h5",
    "normalization_params.npz",
    "normalization_params.json",
    "support_artifacts.npz",
    "support_manifest.csv",
    "validation_thresholds.json",
    "training_history.json",
    "fit_config.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def gamma_key(gamma: float) -> str:
    return f"{float(gamma):g}".replace(".", "p")


def eta_key(eta: float) -> str:
    return f"{float(eta):g}".replace(".", "p")


def load_inputs(data_dir: Path, manifest_path: Path, protocol_dir: Path):
    protocol_path = protocol_dir / "e5_detector_protocol_v1.json"
    support_path = protocol_dir / "e5_support_selection_v1.csv"
    for p in (protocol_path, support_path, manifest_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_detector_training_and_validation_analysis":
        raise RuntimeError("E5 detector protocol is not frozen")
    implementation = protocol.get("implementation", {}).get("sha256", {})
    implementation_paths = {
        "detector_runner": Path(__file__).resolve(),
        "qim_embedding": ROOT / "scripts/e4/qim_embedding.py",
        "awgn_channel": ROOT / "scripts/e4/run_qim_awgn_pilot.py",
        "xlsb_detector_helpers": ROOT / "scripts/e4/run_detector_a_xlsb.py",
        "few_shot_export_helpers": ROOT / "scripts/e4/run_detectors_bc_qim.py",
    }
    for key, path in implementation_paths.items():
        if key not in implementation or sha256_file(path) != implementation[key]:
            raise ValueError(f"Frozen implementation hash mismatch: {key}")
    if sha256_file(support_path) != protocol["support_selection"]["csv_sha256"]:
        raise ValueError("E5 support selection SHA-256 mismatch")
    if sha256_file(manifest_path) != protocol["source"]["source_splits_sha256"]:
        raise ValueError("E5 source splits SHA-256 mismatch")
    weights_path = data_dir / "weights/weights.npy"
    if sha256_file(weights_path) != protocol["source"]["weights_sha256"]:
        raise ValueError("E5 weights SHA-256 mismatch")
    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.shape != (1279, 2864) or weights.dtype != np.float32:
        raise ValueError(f"Unexpected E5 weights array: {weights.shape}/{weights.dtype}")
    table = pd.read_csv(
        manifest_path,
        dtype={"model_id": str, "checkpoint_sha256": str, "source_id": str, "split": str},
    )
    if table["row_index"].astype(int).tolist() != list(range(1279)):
        raise ValueError("E5 manifest row_index alignment failure")
    if table["checkpoint_sha256"].duplicated().any() or table["source_id"].duplicated().any():
        raise ValueError("Duplicate E5 identity/checkpoint in source manifest")
    if set(table["split"].astype(str)) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split labels in canonical E5 manifest")
    return weights, table, protocol, support_path, weights_path, protocol_path


def compute_reference_rms(weights: np.ndarray, table: pd.DataFrame) -> float:
    train_ids = table.loc[table["split"] == "train", "row_index"].to_numpy(dtype=np.int64)
    if len(train_ids) != 895:
        raise ValueError("E5 TRAIN row count mismatch")
    # Only TRAIN rows are indexed here.
    train = np.asarray(weights[train_ids], dtype=np.float64)
    if not np.isfinite(train).all():
        raise ValueError("Non-finite TRAIN weights")
    value = float(np.sqrt(np.mean(np.square(train), dtype=np.float64)))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Invalid TRAIN-only pooled RMS")
    return value


def upstream_gf(images_or_weights: np.ndarray) -> np.ndarray:
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack

    arr = np.asarray(images_or_weights, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2864:
        raise ValueError(f"GF converter expected (N,2864), got {arr.shape}")
    out = np.asarray(
        img_pp_xlsb_attack(arr.copy(), imsize=100, x=0, payload_filepath=None),
        dtype=np.float32,
    )
    if out.shape != (len(arr), 100, 100) or not np.isfinite(out).all():
        raise ValueError(f"Invalid GF output shape/values: {out.shape}")
    return out


def random_matched_perturbation(
    benign: np.ndarray, qim_stego: np.ndarray, *, seed: int, gamma: float, row_index: int
) -> np.ndarray:
    delta_qim = qim_stego.astype(np.float64) - benign.astype(np.float64)
    target_norm = float(np.linalg.norm(delta_qim))
    material = f"e5-random-l2-matched-v1|{seed}|{gamma:.12g}|{row_index}".encode("ascii")
    local_seed = int.from_bytes(hashlib.sha256(material).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(local_seed))
    direction = rng.normal(size=benign.size)
    direction_norm = float(np.linalg.norm(direction))
    if not np.isfinite(direction_norm) or direction_norm <= 0:
        raise FloatingPointError("Invalid random-control direction")
    perturb = direction * (target_norm / direction_norm)
    modified = (benign.astype(np.float64) + perturb).astype(np.float32)
    if not np.isfinite(modified).all():
        raise FloatingPointError("Non-finite random-matched checkpoint")
    return modified


def cache_metadata(cache_dir: Path, name: str, images: np.ndarray, labels: np.ndarray,
                   row_ids: list[int], condition: dict[str, Any]) -> Path:
    image_path = cache_dir / f"{name}.npy"
    np.save(image_path, np.asarray(images, dtype=np.float32), allow_pickle=False)
    meta = {
        **condition,
        "name": name,
        "source_row_indices": [int(x) for x in row_ids],
        "n_source_identities": len(row_ids),
        "n_examples": int(len(labels)),
        "labels_order": "all benign (0), then all modified (1)",
        "image_shape": list(images.shape),
        "labels": np.asarray(labels, dtype=np.int64).tolist(),
        "images_sha256": sha256_file(image_path),
    }
    meta_path = cache_dir / f"{name}.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta_path


def build_qim_or_random_cache(
    *, weights: np.ndarray, row_ids: list[int], reference_rms: float,
    protocol: dict[str, Any], gamma: float, eta: float, kind: str,
    cache_dir: Path, source_split: str, noise_repeat: int,
) -> None:
    seed = int(protocol["qim"]["master_seed"])
    bits_n = int(protocol["qim"]["bits"])
    reps = int(protocol["qim"]["repetitions"])
    delta = gamma * reference_rms
    sigma = eta * reference_rms
    benign_rows, modified_rows = [], []
    random_l2 = []
    payload_records = []
    for row_index in row_ids:
        benign = np.asarray(weights[row_index], dtype=np.float32).copy()
        bits = generate_inert_payload(bits_n, master_seed=seed, repeat=0, row_index=row_index)
        qim = embed_qim(
            benign, bits, delta=delta, repetitions=reps,
            master_seed=seed, repeat=0, row_index=row_index,
        )
        if kind == "qim":
            modified = qim
        elif kind == "random":
            modified = random_matched_perturbation(
                benign, qim, seed=seed, gamma=gamma, row_index=row_index
            )
            random_l2.append(relative_l2(benign, modified))
        else:
            raise ValueError(kind)
        noise = sample_awgn(
            benign.size, sigma=sigma, master_seed=seed, repeat=noise_repeat,
            row_index=row_index, noise_ratio=eta,
        )
        benign_noisy = apply_awgn(benign, noise)
        modified_noisy = apply_awgn(modified, noise)
        benign_rows.append(benign_noisy)
        modified_rows.append(modified_noisy)
        if kind == "qim":
            decoded = decode_qim(
                modified_noisy, n_bits=bits_n, delta=delta, repetitions=reps,
                master_seed=seed, repeat=0, row_index=row_index,
            )
            benign_decoded = decode_qim(
                benign_noisy, n_bits=bits_n, delta=delta, repetitions=reps,
                master_seed=seed, repeat=0, row_index=row_index,
            )
            errors = int(np.count_nonzero(bits != decoded))
            benign_errors = int(np.count_nonzero(bits != benign_decoded))
            payload_records.append({
                "row_index": int(row_index), "source_split": source_split,
                "gamma": float(gamma), "eta": float(eta),
                "bit_errors": errors, "ber": errors / bits_n,
                "exact_recovery": int(errors == 0),
                "benign_blind_bit_errors": benign_errors,
                "benign_blind_ber": benign_errors / bits_n,
                "relative_l2_clean": relative_l2(benign, qim),
                "relative_l2_noisy_pair": relative_l2(benign_noisy, modified_noisy),
                "payload_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
                "noise_repeat": int(noise_repeat),
            })
    matrix = np.stack(benign_rows + modified_rows).astype(np.float32, copy=False)
    images = upstream_gf(matrix)
    labels = np.asarray([0] * len(row_ids) + [1] * len(row_ids), dtype=np.int64)
    name = f"{kind}_g{gamma_key(gamma)}_eta{eta_key(eta)}"
    condition = {
        "condition_type": kind,
        "gamma": float(gamma),
        "eta": float(eta),
        "reference_rms_train_only": float(reference_rms),
        "delta_absolute": float(delta),
        "noise_sigma": float(sigma),
        "noise_repeat": int(noise_repeat),
        "source_split": source_split,
        "mean_random_l2_relative": float(np.mean(random_l2)) if random_l2 else None,
    }
    meta_path = cache_metadata(cache_dir, name, images, labels, row_ids, condition)
    if kind == "qim":
        payload_path = cache_dir / f"{name}_payload.csv"
        pd.DataFrame(payload_records).to_csv(payload_path, index=False, lineterminator="\n")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["payload_metrics_file"] = payload_path.name
        meta["payload_metrics_sha256"] = sha256_file(payload_path)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_xlsb_cache(
    *, weights: np.ndarray, row_ids: list[int], cache_dir: Path, source_split: str
) -> None:
    # Existing E1 helper uses the canonical upstream X-LSB X=23 implementation
    # and deterministic synthetic per-checkpoint payloads.
    images, labels, returned_rows, payload_meta = make_xlsb_pair_images(
        weights, np.asarray(row_ids, dtype=np.int64), x=23, imsize=100,
        master_seed=42, repeat=0,
    )
    if returned_rows.tolist() != row_ids + row_ids:
        raise AssertionError("X-LSB cache row order mismatch")
    cache_metadata(
        cache_dir, "xlsb_x23_eta0", images, labels, row_ids,
        {
            "condition_type": "xlsb_x23",
            "x_lsb_x": 23,
            "gamma": None,
            "eta": 0.0,
            "source_split": source_split,
            "payload_manifest_sha256": hashlib.sha256(
                json.dumps(payload_meta, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        },
    )


def expected_cache_names(protocol: dict[str, Any]) -> list[str]:
    names = ["xlsb_x23_eta0"]
    for gamma in protocol["qim"]["evaluation_gamma_grid"]:
        for eta in protocol["awgn"]["eta_grid"]:
            names.append(f"qim_g{gamma_key(gamma)}_eta{eta_key(eta)}")
            names.append(f"random_g{gamma_key(gamma)}_eta{eta_key(eta)}")
    return names


def ensure_caches(*, split: str, weights: np.ndarray, table: pd.DataFrame,
                  protocol: dict[str, Any], out_dir: Path, reference_rms: float,
                  allow_test: bool = False) -> Path:
    if split == "test" and not allow_test:
        raise PermissionError("TEST cache generation requires explicit --unblind-test")
    if split not in ("validation", "test"):
        raise ValueError(split)
    cache_dir = out_dir / "cache" / split
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = table.loc[table["split"] == split, "row_index"].astype(int).tolist()
    expected_n = {"validation": 191, "test": 193}[split]
    if len(rows) != expected_n:
        raise ValueError(f"Expected 150 {split} identities, found {len(rows)}")

    names = expected_cache_names(protocol)
    complete = all((cache_dir / f"{n}.npy").is_file() and (cache_dir / f"{n}.json").is_file() for n in names)
    if complete:
        for n in names:
            meta = json.loads((cache_dir / f"{n}.json").read_text(encoding="utf-8"))
            if meta.get("source_split") != split or meta.get("n_source_identities") != expected_n:
                raise ValueError(f"Cache metadata mismatch in {n}")
            if meta.get("images_sha256") != sha256_file(cache_dir / f"{n}.npy"):
                raise ValueError(f"Cache SHA-256 mismatch in {n}")
            if n.startswith("qim_"):
                payload_file = cache_dir / str(meta.get("payload_metrics_file", ""))
                if not payload_file.is_file() or meta.get("payload_metrics_sha256") != sha256_file(payload_file):
                    raise ValueError(f"Payload metrics missing/hash mismatch in {n}")
        return cache_dir
    if any(cache_dir.iterdir()):
        raise RuntimeError(f"Partial {split} cache exists; inspect before continuing: {cache_dir}")

    # Only rows assigned to the requested split are indexed below.
    build_xlsb_cache(weights=weights, row_ids=rows, cache_dir=cache_dir, source_split=split)
    noise_repeat = int(protocol["awgn"]["validation_noise_repeat"] if split == "validation"
                       else protocol["awgn"]["test_noise_repeat"])
    for gamma in protocol["qim"]["evaluation_gamma_grid"]:
        for eta in protocol["awgn"]["eta_grid"]:
            for kind in ("qim", "random"):
                build_qim_or_random_cache(
                    weights=weights, row_ids=rows, reference_rms=reference_rms,
                    protocol=protocol, gamma=float(gamma), eta=float(eta), kind=kind,
                    cache_dir=cache_dir, source_split=split, noise_repeat=noise_repeat,
                )
    return cache_dir


def load_cache(cache_dir: Path, name: str):
    meta_path = cache_dir / f"{name}.json"
    image_path = cache_dir / f"{name}.npy"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["images_sha256"] != sha256_file(image_path):
        raise ValueError(f"Cache images hash mismatch: {name}")
    images = np.load(image_path, mmap_mode="r", allow_pickle=False)
    labels = np.asarray(meta["labels"], dtype=np.int64)
    rows = meta["source_row_indices"]
    if images.shape != tuple(meta["image_shape"]) or len(images) != len(labels):
        raise ValueError(f"Cache shape mismatch: {name}")
    return images, labels, rows, meta


def create_support_dataset(*, detector: str, repeat: int, weights: np.ndarray,
                           table: pd.DataFrame, protocol: dict[str, Any],
                           support_table: pd.DataFrame, reference_rms: float):
    rows = (support_table[(support_table.detector == detector) &
                          (support_table.repeat.astype(int) == repeat)]
            .sort_values("support_position"))
    if len(rows) != 3 or set(rows["split"]) != {"train"}:
        raise ValueError(f"Invalid {detector} support selection for repeat {repeat}")
    row_ids = rows["row_index"].astype(int).tolist()
    table_lookup = table.set_index("row_index", verify_integrity=True)
    for r in rows.itertuples(index=False):
        src = table_lookup.loc[int(r.row_index)]
        if str(src.model_id) != str(r.model_id) or str(src.checkpoint_sha256) != str(r.checkpoint_sha256):
            raise ValueError("Support manifest/source identity mismatch")
        if str(src.split) != "train":
            raise PermissionError("Non-TRAIN support row blocked")

    if detector == "A":
        images, labels, returned_rows, payload_meta = make_xlsb_pair_images(
            weights, np.asarray(row_ids, dtype=np.int64), x=23, imsize=100,
            master_seed=42, repeat=0,
        )
        if returned_rows.tolist() != row_ids + row_ids:
            raise AssertionError("X-LSB support row order mismatch")
        records = []
        payload_by_row = {int(x["row_index"]): x for x in payload_meta}
        # The canonical X-LSB helper returns all covers followed by all stegos.
        for kind, label in (("benign", 0), ("stego", 1)):
            for pos, r in enumerate(rows.itertuples(index=False)):
                payload_sha = payload_by_row[int(r.row_index)]["payload_sha256"] if label == 1 else None
                records.append({
                    "detector": detector, "repeat": repeat, "fit_seed": int(r.fit_seed),
                    "support_position": pos, "row_index": int(r.row_index),
                    "model_id": str(r.model_id), "checkpoint_sha256": str(r.checkpoint_sha256),
                    "split": "train", "example_type": kind, "label": label,
                    "training_condition": "xlsb_x23", "training_eta": 0.0,
                    "payload_sha256": payload_sha,
                })
        return images, labels, records, row_ids + row_ids, payload_meta

    seed = int(protocol["qim"]["master_seed"])
    gamma = float(protocol["qim"]["training_gamma"])
    bits_n = int(protocol["qim"]["bits"])
    reps = int(protocol["qim"]["repetitions"])
    delta = gamma * reference_rms
    weight_batch, labels, records, noise_hashes = [], [], [], []
    for pos, r in enumerate(rows.itertuples(index=False)):
        row_index = int(r.row_index)
        eta = float(r.training_eta)
        benign = np.asarray(weights[row_index], dtype=np.float32).copy()
        bits = generate_inert_payload(bits_n, master_seed=seed, repeat=0, row_index=row_index)
        stego = embed_qim(
            benign, bits, delta=delta, repetitions=reps,
            master_seed=seed, repeat=0, row_index=row_index,
        )
        noise = sample_awgn(
            benign.size, sigma=eta * reference_rms, master_seed=seed,
            repeat=repeat, row_index=row_index, noise_ratio=eta,
        )
        noise_hash = hashlib.sha256(noise.tobytes()).hexdigest()
        noise_hashes.append(noise_hash)
        for kind, label, vector in (("benign", 0, benign), ("stego", 1, stego)):
            noisy = apply_awgn(vector, noise)
            weight_batch.append(noisy)
            labels.append(label)
            records.append({
                "detector": detector, "repeat": repeat, "fit_seed": int(r.fit_seed),
                "support_position": pos, "row_index": row_index,
                "model_id": str(r.model_id), "checkpoint_sha256": str(r.checkpoint_sha256),
                "split": "train", "example_type": kind, "label": label,
                "training_condition": "qim", "training_gamma": gamma,
                "training_eta": eta, "noise_sha256": noise_hash,
            })
    images = upstream_gf(np.stack(weight_batch).astype(np.float32))
    labels_arr = np.asarray(labels, dtype=np.int64)
    if labels_arr.tolist() != [0, 1, 0, 1, 0, 1]:
        raise AssertionError("Support label order mismatch")
    return images, labels_arr, records, row_ids, noise_hashes


def evaluate_model_on_cache(model: Any, cache_dir: Path, names: list[str],
                            calibration_name: str, detector: str, repeat: int,
                            fit_seed: int):
    calibration_images, calibration_y, _, _ = load_cache(cache_dir, calibration_name)
    calibration_embeddings = np.asarray(model.get_embeddings(calibration_images), dtype=np.float32)
    support_embeddings = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
    support_labels = np.asarray(model.train_data["y"], dtype=np.int64)
    calibration_scores = compute_margin_scores(calibration_embeddings, support_embeddings, support_labels)

    thresholds: dict[str, dict[str, Any]] = {}
    for method in ("centroid", "nn"):
        thresholds[method] = {}
        for target in TARGET_FPRS:
            selected = select_threshold_max_tpr_at_fpr(calibration_y, calibration_scores[method], target)
            thresholds[method][f"fpr_{target:.2f}"] = selected

    metrics_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    per_condition_metrics: dict[str, Any] = {}
    for name in names:
        images, labels, row_ids, meta = load_cache(cache_dir, name)
        emb = calibration_embeddings if name == calibration_name else np.asarray(model.get_embeddings(images), dtype=np.float32)
        scores_by_method = compute_margin_scores(emb, support_embeddings, support_labels)
        per_condition_metrics[name] = {}
        n_ids = len(row_ids)
        for method in ("centroid", "nn"):
            score = scores_by_method[method]
            per_condition_metrics[name][method] = {}
            for target in TARGET_FPRS:
                fpr_key = f"fpr_{target:.2f}"
                threshold = float(thresholds[method][fpr_key]["threshold"])
                metrics = calc_binary_metrics(labels, score, threshold)
                per_condition_metrics[name][method][fpr_key] = metrics
                metrics_rows.append({
                    "detector": detector, "repeat": repeat, "fit_seed": fit_seed,
                    "condition": name, "condition_type": meta["condition_type"],
                    "gamma": meta.get("gamma"), "eta": meta.get("eta"),
                    "method": method, "target_fpr": target,
                    "threshold": threshold, "n_source_identities": n_ids,
                    "auroc": metrics["auroc"], "auprc": metrics["auprc"],
                    "tpr": metrics["recall"], "fpr": metrics["fpr"],
                    "fnr": metrics["fnr"], "balanced_accuracy": metrics["balanced_accuracy"],
                })
            chosen_threshold = float(thresholds[method]["fpr_0.01"]["threshold"])
            pred = (score > chosen_threshold).astype(np.int64)
            prediction_frames.append(pd.DataFrame({
                "detector": detector, "repeat": repeat, "fit_seed": fit_seed,
                "condition": name, "condition_type": meta["condition_type"],
                "gamma": meta.get("gamma"), "eta": meta.get("eta"),
                "row_index": row_ids + row_ids,
                "label": labels,
                "method": method,
                "score_margin": score,
                "threshold_fpr_0.01": chosen_threshold,
                "prediction_fpr_0.01": pred,
            }))
    threshold_payload = {
        "detector": detector,
        "repeat": int(repeat),
        "fit_seed": int(fit_seed),
        "calibration_condition": calibration_name,
        "calibration_split": "validation",
        "target_fprs": list(TARGET_FPRS),
        "threshold_rule": "max TPR subject to empirical FPR <= target; strict score > threshold; conservative largest-threshold tie-break",
        "methods": thresholds,
        "validation_metrics_by_condition": per_condition_metrics,
    }
    predictions = pd.concat(prediction_frames, ignore_index=True)
    return threshold_payload, pd.DataFrame(metrics_rows), predictions


def fit_complete(path: Path) -> bool:
    return path.is_dir() and all((path / x).is_file() for x in FIT_FILES)


def train_one_fit(*, detector: str, repeat: int, support_images: np.ndarray,
                  support_labels: np.ndarray, support_records: list[dict],
                  support_row_ids: list[int], support_aux: list[str],
                  fit_seed: int, validation_cache: Path, cache_names: list[str],
                  protocol: dict[str, Any], protocol_sha: str,
                  weights_sha: str, manifest_sha: str, out_dir: Path,
                  verbose: int = 0):
    import tensorflow as tf
    from model_xray.fsl.train import train_fsl
    from model_xray.models.siamese import MyThresholdCallback

    fit_dir = out_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
    fit_dir.parent.mkdir(parents=True, exist_ok=True)
    if fit_complete(fit_dir):
        print(f"[E5 {detector}] skip complete fit_{repeat:02d}", flush=True)
        return None
    if fit_dir.exists():
        raise RuntimeError(f"Partial fit directory exists; inspect manually: {fit_dir}")

    random.seed(fit_seed)
    np.random.seed(fit_seed)
    tf.keras.utils.set_random_seed(fit_seed)
    callback = MyThresholdCallback(ub_mode=True, threshold_lower=0.1, threshold_upper=0.4)
    started = time.monotonic()
    model = None
    try:
        model = train_fsl(
            support_images, support_labels,
            model_arch="osl_siamese_cnn", imsize=100, mode="ub", epochs=100,
            batch_size=16, lr=6e-5, dist="l2", dropout_rate=0.5,
            triplets_per_class=10, callbacks=[callback], verbose=verbose,
        )
        calibration_name = "xlsb_x23_eta0" if detector == "A" else f"qim_g{gamma_key(protocol['qim']['training_gamma'])}_eta0"
        thresholds, metrics, predictions = evaluate_model_on_cache(
            model, validation_cache, cache_names, calibration_name, detector, repeat, fit_seed
        )
        hist_obj = getattr(model, "history", None)
        hist_raw = getattr(hist_obj, "history", {}) if hist_obj is not None else {}
        history = {str(k): [float(v) for v in values] for k, values in hist_raw.items()}
        training_history = {
            "mode": "ub", "epochs_requested": 100,
            "epochs_run": len(history.get("loss", [])),
            "last_loss": float(callback.last_loss) if callback.last_loss is not None else None,
            "history": history, "elapsed_sec": round(time.monotonic() - started, 3),
        }
        fit_config = {
            "experiment_id": protocol["protocol_id"],
            "protocol_sha256": protocol_sha,
            "weights_sha256": weights_sha,
            "source_splits_sha256": manifest_sha,
            "detector_role": protocol["detectors"][detector]["role"],
            "calibration_condition": calibration_name,
            "support_selection_sha256": protocol["support_selection"]["csv_sha256"],
            "qim_training_gamma": protocol["qim"]["training_gamma"] if detector in ("B", "C") else None,
            "awgn_eta_grid": protocol["awgn"]["eta_grid"],
            "evaluation_gamma_grid": protocol["qim"]["evaluation_gamma_grid"],
            "validation_cache_sha256": {
                n: json.loads((validation_cache / f"{n}.json").read_text())["images_sha256"]
                for n in cache_names
            },
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "upstream_submodule_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
            "training": protocol["training"],
        }
        with tempfile.TemporaryDirectory(prefix=f".{fit_dir.name}.tmp.", dir=fit_dir.parent) as temp:
            staged = Path(temp) / "fit_artifacts"
            if detector == "A":
                export_detector_a_fit(
                    model=model, fit_dir=staged, repeat=repeat, fit_seed=fit_seed,
                    support_manifest_df=pd.DataFrame(support_records),
                    support_row_indices=np.asarray(support_row_ids, dtype=np.int64),
                    support_labels=np.asarray(support_labels, dtype=np.int64),
                    validation_thresholds=thresholds,
                    training_history=training_history, fit_config=fit_config,
                )
            else:
                support_dataset = SimpleNamespace(
                    detector=detector, repeat=repeat, fit_seed=fit_seed,
                    images=support_images, labels=support_labels,
                    records=support_records,
                    noise_sha256_by_position=support_aux,
                    images_sha256=hashlib.sha256(np.ascontiguousarray(support_images).tobytes()).hexdigest(),
                )
                export_detector_fit(
                    detector=detector, model=model, fit_dir=staged, repeat=repeat,
                    fit_seed=fit_seed, support_dataset=support_dataset,
                    validation_thresholds=thresholds,
                    validation_predictions=predictions,
                    training_history=training_history, fit_config=fit_config,
                )
            probe, _, _, _ = load_cache(validation_cache, calibration_name)
            verify_live_vs_exported(live_model=model, fit_dir=staged, probe_images=np.asarray(probe[:32]), atol=1e-5)
            predictions.to_csv(staged / "validation_predictions.csv", index=False, lineterminator="\n")
            metrics.to_csv(staged / "validation_metrics.csv", index=False, lineterminator="\n")
            os.replace(staged, fit_dir)
        print(f"[E5 {detector}] fit_{repeat:02d} PASS; epochs={training_history['epochs_run']}; {time.monotonic()-started:.1f}s", flush=True)
        return metrics
    finally:
        if model is not None:
            del model
        tf.keras.backend.clear_session()
        gc.collect()


def collect_payload_metrics(cache_dir: Path, protocol: dict[str, Any], split: str, out_dir: Path) -> None:
    frames = []
    for gamma in protocol["qim"]["evaluation_gamma_grid"]:
        for eta in protocol["awgn"]["eta_grid"]:
            name = f"qim_g{gamma_key(gamma)}_eta{eta_key(eta)}"
            meta = json.loads((cache_dir / f"{name}.json").read_text(encoding="utf-8"))
            path = cache_dir / meta["payload_metrics_file"]
            if meta["payload_metrics_sha256"] != sha256_file(path):
                raise ValueError(f"Payload metrics SHA-256 mismatch: {path}")
            frames.append(pd.read_csv(path))
    per_model = pd.concat(frames, ignore_index=True)
    per_model.to_csv(out_dir / f"{split}_payload_recovery_per_model.csv", index=False, lineterminator="\n")
    summary = (per_model.groupby(["gamma", "eta"], as_index=False)
               .agg(n_models=("row_index", "nunique"), mean_ber=("ber", "mean"),
                    exact_recovery_rate=("exact_recovery", "mean"),
                    mean_benign_blind_ber=("benign_blind_ber", "mean"),
                    mean_relative_l2_clean=("relative_l2_clean", "mean"),
                    mean_relative_l2_noisy_pair=("relative_l2_noisy_pair", "mean")))
    summary.to_csv(out_dir / f"{split}_payload_recovery_summary.csv", index=False, lineterminator="\n")


def run_train(args) -> None:
    data_dir = args.data_dir.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    protocol_dir = args.protocol_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    weights, table, protocol, support_path, weights_path, protocol_path = load_inputs(data_dir, manifest_path, protocol_dir)
    reference_rms = compute_reference_rms(weights, table)
    weights_sha = sha256_file(weights_path)
    manifest_sha = sha256_file(manifest_path)
    protocol_sha = sha256_file(protocol_path)
    support_table = pd.read_csv(support_path, dtype={"detector": str, "model_id": str, "checkpoint_sha256": str, "split": str})

    run_config = {
        "experiment_id": protocol["protocol_id"], "protocol_sha256": protocol_sha,
        "support_manifest_sha256": protocol["support_selection"]["csv_sha256"],
        "weights_sha256": weights_sha, "source_splits_sha256": manifest_sha,
        "reference_rms_train_only": reference_rms,
        "validation_rows_loaded": 0, "test_rows_loaded": 0,
        "test_vectors_accessed": False,
        "project_commit": git_value("rev-parse", "HEAD"),
        "upstream_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "tensorflow": importlib.metadata.version("tensorflow"),
        "training": protocol["training"],
    }
    config_path = out_dir / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != run_config:
            raise RuntimeError("Existing E5 run_config.json does not match this frozen run")
    else:
        config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n")

    cache_dir = ensure_caches(
        split="validation", weights=weights, table=table, protocol=protocol,
        out_dir=out_dir, reference_rms=reference_rms,
    )
    names = expected_cache_names(protocol)
    collect_payload_metrics(cache_dir, protocol, "validation", out_dir)
    repeats = [args.only_repeat] if args.only_repeat is not None else list(range(10))
    all_metric_frames = []
    for repeat in repeats:
        for detector in args.detectors:
            support_images, support_labels, support_records, support_rows, support_aux = create_support_dataset(
                detector=detector, repeat=repeat, weights=weights, table=table,
                protocol=protocol, support_table=support_table, reference_rms=reference_rms,
            )
            fit_seed = int(support_records[0]["fit_seed"])
            frame = train_one_fit(
                detector=detector, repeat=repeat, support_images=support_images,
                support_labels=support_labels, support_records=support_records,
                support_row_ids=support_rows, support_aux=support_aux,
                fit_seed=fit_seed, validation_cache=cache_dir, cache_names=names,
                protocol=protocol, protocol_sha=protocol_sha, weights_sha=weights_sha,
                manifest_sha=manifest_sha, out_dir=out_dir, verbose=args.verbose,
            )
            if frame is not None:
                all_metric_frames.append(frame)
    # Rebuild a complete summary from fit artifacts, allowing safe resume.
    frames = []
    for d in args.detectors:
        for r in range(10):
            p = out_dir / f"detector_{d}" / f"fit_{r:02d}" / "validation_metrics.csv"
            if p.is_file():
                frames.append(pd.read_csv(p))
    if frames:
        per_fit = pd.concat(frames, ignore_index=True)
        per_fit.to_csv(out_dir / "validation_per_fit.csv", index=False, lineterminator="\n")
        aggregate = (per_fit.groupby(["detector", "condition", "condition_type", "gamma", "eta", "method", "target_fpr"], dropna=False)
                    .agg(n_fits=("repeat", "nunique"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                         auprc_mean=("auprc", "mean"), tpr_mean=("tpr", "mean"), fpr_mean=("fpr", "mean"),
                         fnr_mean=("fnr", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"))
                    .reset_index())
        aggregate.to_csv(out_dir / "validation_summary.csv", index=False, lineterminator="\n")
        print("\nE5 VALIDATION SUMMARY (mean across completed fits)")
        print(aggregate.to_string(index=False), flush=True)
    completed = {d: sum(fit_complete(out_dir / f"detector_{d}" / f"fit_{r:02d}") for r in range(10)) for d in args.detectors}
    print(json.dumps({"completed_fits": completed, "validation_cache": str(cache_dir), "test_rows_loaded": 0}, indent=2))


def run_test(args) -> None:
    if not args.unblind_test:
        raise PermissionError("Final TEST evaluation requires explicit --unblind-test")
    data_dir = args.data_dir.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    protocol_dir = args.protocol_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve(strict=True)
    weights, table, protocol, support_path, weights_path, protocol_path = load_inputs(data_dir, manifest_path, protocol_dir)
    protocol_sha = sha256_file(protocol_path)
    config = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    marker_path = out_dir / "TEST_UNBLINDED_MARKER.json"
    started_marker = out_dir / "TEST_UNBLINDING_STARTED.json"
    if marker_path.exists() or started_marker.exists():
        raise RuntimeError("TEST has already been opened/started; refusing a second unblinding")
    if config.get("protocol_sha256") != protocol_sha or config.get("test_vectors_accessed") is not False:
        raise RuntimeError("Run config does not match frozen protocol or TEST state is not sealed")
    detectors = args.detectors
    for d in detectors:
        for r in range(10):
            fit_dir = out_dir / f"detector_{d}" / f"fit_{r:02d}"
            if not fit_complete(fit_dir) or not (fit_dir / "validation_metrics.csv").is_file():
                raise RuntimeError(f"Cannot unblind TEST: incomplete fit/validation artifacts {fit_dir}")
    # Irrevocable marker is created before any TEST row is indexed. If this run
    # is interrupted, do not repeat the unblinding; investigate the partial run.
    started_marker.write_text(json.dumps({
        "test_unblinding_started": True, "protocol_sha256": protocol_sha,
        "evaluated_detectors": detectors, "fits_per_detector": 10,
    }, indent=2, sort_keys=True) + "\n")
    reference_rms = compute_reference_rms(weights, table)
    # This is the first point in the program that selects/indexes E5 TEST weights.
    test_cache = ensure_caches(
        split="test", weights=weights, table=table, protocol=protocol,
        out_dir=out_dir, reference_rms=reference_rms, allow_test=True,
    )
    names = expected_cache_names(protocol)
    collect_payload_metrics(test_cache, protocol, "test", out_dir)
    from scripts.e4.run_detector_a_xlsb import load_detector_a_fit
    metric_frames, prediction_frames = [], []
    for detector in detectors:
        for repeat in range(10):
            fit_dir = out_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
            fit = load_detector_a_fit(fit_dir)
            thresholds = fit.validation_thresholds
            support_embeddings = fit.support_embeddings
            support_labels = fit.support_labels
            calibration = thresholds["calibration_condition"]
            for name in names:
                images, labels, row_ids, meta = load_cache(test_cache, name)
                embeddings = fit.embed(images)
                scores = compute_margin_scores(embeddings, support_embeddings, support_labels)
                for method in ("centroid", "nn"):
                    for target in TARGET_FPRS:
                        fpr_key = f"fpr_{target:.2f}"
                        threshold = float(thresholds["methods"][method][fpr_key]["threshold"])
                        m = calc_binary_metrics(labels, scores[method], threshold)
                        metric_frames.append({
                            "detector": detector, "repeat": repeat, "condition": name,
                            "condition_type": meta["condition_type"], "gamma": meta.get("gamma"),
                            "eta": meta.get("eta"), "method": method, "target_fpr": target,
                            "calibration_condition": calibration, "threshold": threshold,
                            "n_source_identities": len(row_ids), "auroc": m["auroc"],
                            "auprc": m["auprc"], "tpr": m["recall"], "fpr": m["fpr"],
                            "fnr": m["fnr"], "balanced_accuracy": m["balanced_accuracy"],
                        })
                    threshold = float(thresholds["methods"][method]["fpr_0.01"]["threshold"])
                    pred = (scores[method] > threshold).astype(np.int64)
                    prediction_frames.append(pd.DataFrame({
                        "detector": detector, "repeat": repeat, "condition": name,
                        "condition_type": meta["condition_type"], "gamma": meta.get("gamma"),
                        "eta": meta.get("eta"), "row_index": row_ids + row_ids,
                        "label": labels, "method": method, "score_margin": scores[method],
                        "threshold_fpr_0.01": threshold, "prediction_fpr_0.01": pred,
                    }))
    per_fit = pd.DataFrame(metric_frames)
    per_fit.to_csv(out_dir / "test_per_fit.csv", index=False, lineterminator="\n")
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(out_dir / "test_predictions.csv", index=False, lineterminator="\n")
    summary = (per_fit.groupby(["detector", "condition", "condition_type", "gamma", "eta", "method", "target_fpr"], dropna=False)
               .agg(n_fits=("repeat", "nunique"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                    auprc_mean=("auprc", "mean"), tpr_mean=("tpr", "mean"), fpr_mean=("fpr", "mean"),
                    fnr_mean=("fnr", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"))
               .reset_index())
    summary.to_csv(out_dir / "test_summary.csv", index=False, lineterminator="\n")
    # Append-only marker; future calls refuse to re-open/test or recalibrate.
    marker = {
        "test_opened": True, "protocol_sha256": protocol_sha,
        "test_split_manifest_sha256": sha256_file(manifest_path),
        "test_cache_conditions": names,
        "test_cache_sha256": {n: json.loads((test_cache / f"{n}.json").read_text())["images_sha256"] for n in names},
        "evaluated_detectors": detectors,
        "fits_per_detector": 10,
        "evaluation_timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds_reused_from_validation_without_change": True,
    }
    marker_path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    print("\nE5 FINAL TEST SUMMARY")
    print(summary.to_string(index=False), flush=True)
    print("TEST unblinded exactly once; thresholds were not modified.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("train", "test"), required=True)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--detectors", nargs="+", choices=("A", "B", "C"), default=("A", "B", "C"))
    ap.add_argument("--only-repeat", type=int, default=None)
    ap.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--unblind-test", action="store_true")
    args = ap.parse_args()
    if args.only_repeat is not None and not 0 <= args.only_repeat < 10:
        ap.error("--only-repeat must be between 0 and 9")
    if len(set(args.detectors)) != len(args.detectors):
        ap.error("Detector list contains duplicates")
    if args.stage == "test":
        run_test(args)
    else:
        if args.unblind_test:
            ap.error("--unblind-test is only valid with --stage test")
        run_train(args)


if __name__ == "__main__":
    main()
