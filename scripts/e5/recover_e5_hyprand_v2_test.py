#!/usr/bin/env python3
"""Recover E5 v2 detector metrics from already-materialized TEST caches.

This recovery utility NEVER loads the source weight matrix, regenerates caches,
retrains detectors, changes validation thresholds, or edits the original TEST
unblinding markers. It reads only:
  * frozen protocol JSON and existing unblinding-started marker;
  * existing cache/test/*.npy + sidecar JSON/CSV files;
  * the 30 exported detector fit directories and their validation thresholds.

Outputs are isolated under <RUN>/recovery_cached_test/.
Each detector/repeat runs in its own subprocess so TensorFlow memory is released
between fits. Completed fit parts are fingerprinted and skipped on resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_RUN = Path.home() / "mlsec-local/runs/e5/cifar10_hyprand_v2_detectors_v1"
DEFAULT_PROTOCOL = ROOT / "manifests/e5/cifar10_hyprand_v2/e5_detector_protocol_v1.json"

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
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def gamma_key(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def eta_key(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def expected_cache_names(protocol: dict[str, Any]) -> list[str]:
    names = ["xlsb_x23_eta0"]
    for gamma in protocol["qim"]["evaluation_gamma_grid"]:
        for eta in protocol["awgn"]["eta_grid"]:
            names.append(f"qim_g{gamma_key(gamma)}_eta{eta_key(eta)}")
            names.append(f"random_g{gamma_key(gamma)}_eta{eta_key(eta)}")
    return names


def load_and_validate_cache(cache_dir: Path, name: str,
                            expected_rows: list[int] | None = None):
    meta_path = cache_dir / f"{name}.json"
    image_path = cache_dir / f"{name}.npy"
    if not meta_path.is_file() or not image_path.is_file():
        raise FileNotFoundError(f"Missing TEST cache pair for {name}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("source_split") != "test":
        raise RuntimeError(f"Cache {name} is not marked source_split=test")
    if meta.get("n_source_identities") != 193 or meta.get("n_examples") != 386:
        raise RuntimeError(f"Unexpected TEST cache population in {name}")
    if meta.get("images_sha256") != sha256_file(image_path):
        raise RuntimeError(f"TEST cache SHA-256 mismatch: {name}")
    if name.startswith("qim_"):
        payload_name = meta.get("payload_metrics_file")
        if not payload_name:
            raise RuntimeError(f"Missing payload metrics sidecar declaration: {name}")
        payload_path = cache_dir / str(payload_name)
        if not payload_path.is_file() or meta.get("payload_metrics_sha256") != sha256_file(payload_path):
            raise RuntimeError(f"Payload sidecar missing/hash mismatch: {name}")
    images = np.load(image_path, mmap_mode="r", allow_pickle=False)
    labels = np.asarray(meta.get("labels", []), dtype=np.int64)
    rows = [int(x) for x in meta.get("source_row_indices", [])]
    if tuple(images.shape) != tuple(meta.get("image_shape", [])):
        raise RuntimeError(f"Cache shape does not match metadata: {name}")
    if images.shape != (386, 100, 100) or labels.shape != (386,) or len(rows) != 193:
        raise RuntimeError(f"Unexpected cache tensor/label/row shape: {name}")
    if not np.all(labels[:193] == 0) or not np.all(labels[193:] == 1):
        raise RuntimeError(f"Unexpected label ordering in {name}")
    if len(set(rows)) != 193:
        raise RuntimeError(f"Duplicate source identities in {name}")
    if expected_rows is not None and rows != expected_rows:
        raise RuntimeError(f"Source row order differs between TEST caches: {name}")
    return images, labels, rows, meta


def validate_run(run_dir: Path, protocol_path: Path):
    protocol_path = protocol_path.resolve(strict=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = sha256_file(protocol_path)
    run_config_path = run_dir / "run_config.json"
    started_path = run_dir / "TEST_UNBLINDING_STARTED.json"
    final_marker = run_dir / "TEST_UNBLINDED_MARKER.json"
    if not run_config_path.is_file() or not started_path.is_file():
        raise RuntimeError("Run config or TEST_UNBLINDING_STARTED marker is absent")
    if final_marker.exists():
        raise RuntimeError("Original TEST_UNBLINDED_MARKER exists; inspect the original completed run instead")
    config = json.loads(run_config_path.read_text(encoding="utf-8"))
    started = json.loads(started_path.read_text(encoding="utf-8"))
    if started.get("test_unblinding_started") is not True:
        raise RuntimeError("The original run has no confirmed TEST unblinding-started marker")
    if started.get("protocol_sha256") != protocol_sha or config.get("protocol_sha256") != protocol_sha:
        raise RuntimeError("Protocol SHA-256 does not match run config and original marker")
    if config.get("experiment_id") != "e5_cifar10_hyprand_v2_qim_detectability_v1":
        raise RuntimeError("Unexpected E5 experiment_id in run_config.json")

    names = expected_cache_names(protocol)
    if len(names) != 33 or len(set(names)) != 33:
        raise RuntimeError(f"Expected 33 unique cache conditions; protocol generated {len(names)}")
    cache_dir = run_dir / "cache" / "test"
    missing = [n for n in names if not (cache_dir / f"{n}.npy").is_file() or not (cache_dir / f"{n}.json").is_file()]
    if missing:
        raise RuntimeError("Missing TEST caches: " + ", ".join(missing))

    reference_rows = None
    cache_hashes: dict[str, str] = {}
    for name in names:
        images, labels, rows, meta = load_and_validate_cache(cache_dir, name, reference_rows)
        if reference_rows is None:
            reference_rows = rows
        cache_hashes[name] = str(meta["images_sha256"])
        del images, labels
    if reference_rows is None:
        raise RuntimeError("No TEST source identities found")

    fit_paths = []
    for detector in ("A", "B", "C"):
        for repeat in range(10):
            fit_dir = run_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
            absent = [f for f in FIT_FILES if not (fit_dir / f).is_file()]
            if absent:
                raise RuntimeError(f"Incomplete fit {detector}/{repeat:02d}: {absent}")
            thresholds = json.loads((fit_dir / "validation_thresholds.json").read_text(encoding="utf-8"))
            target_fprs = [float(x) for x in thresholds.get("target_fprs", [])]
            if not target_fprs:
                raise RuntimeError(f"Missing target_fprs in {fit_dir}")
            for method in ("centroid", "nn"):
                if method not in thresholds.get("methods", {}):
                    raise RuntimeError(f"Missing frozen {method} thresholds in {fit_dir}")
                for target in target_fprs:
                    key = f"fpr_{target:.2f}"
                    if key not in thresholds["methods"][method] or "threshold" not in thresholds["methods"][method][key]:
                        raise RuntimeError(f"Missing {method}/{key} threshold in {fit_dir}")
            fit_paths.append(fit_dir)

    fingerprint = {
        "protocol_sha256": protocol_sha,
        "cache_images_sha256": cache_hashes,
        "fit_validation_threshold_sha256": {
            f"{d}_{r:02d}": sha256_file(run_dir / f"detector_{d}" / f"fit_{r:02d}" / "validation_thresholds.json")
            for d in ("A", "B", "C") for r in range(10)
        },
    }
    fingerprint["recovery_fingerprint_sha256"] = canonical_json_hash(fingerprint)
    return protocol, names, cache_hashes, fingerprint


def part_paths(recovery_dir: Path, detector: str, repeat: int):
    stem = f"detector_{detector}_fit_{repeat:02d}"
    parts = recovery_dir / "parts"
    return (parts / f"{stem}_metrics.csv",
            parts / f"{stem}_predictions.csv",
            parts / f"{stem}.complete.json")


def part_is_complete(recovery_dir: Path, detector: str, repeat: int, fingerprint_sha: str) -> bool:
    metrics_path, pred_path, complete_path = part_paths(recovery_dir, detector, repeat)
    if not (metrics_path.is_file() and pred_path.is_file() and complete_path.is_file()):
        return False
    try:
        payload = json.loads(complete_path.read_text(encoding="utf-8"))
        return (payload.get("recovery_fingerprint_sha256") == fingerprint_sha
                and payload.get("metrics_sha256") == sha256_file(metrics_path)
                and payload.get("predictions_sha256") == sha256_file(pred_path))
    except Exception:
        return False


def worker(run_dir: Path, protocol_path: Path, recovery_dir: Path,
           detector: str, repeat: int, expected_fingerprint_sha: str) -> None:
    # All TEST inputs are the pre-existing cache; no source model weights are loaded.
    from scripts.e4.run_detector_a_xlsb import (
        calc_binary_metrics, compute_margin_scores, load_detector_a_fit,
    )

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    names = expected_cache_names(protocol)
    cache_dir = run_dir / "cache" / "test"
    fit_dir = run_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
    metrics_path, pred_path, complete_path = part_paths(recovery_dir, detector, repeat)
    if part_is_complete(recovery_dir, detector, repeat, expected_fingerprint_sha):
        print(f"[RECOVERY] skip complete {detector}/{repeat:02d}", flush=True)
        return

    fit = load_detector_a_fit(fit_dir)
    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    for name in names:
        images, labels, row_ids, meta = load_and_validate_cache(cache_dir, name)
        # Same exported-fit embedding and margin-scoring path as the original runner.
        embeddings = fit.embed(np.asarray(images, dtype=np.float32))
        scores = compute_margin_scores(embeddings, fit.support_embeddings, fit.support_labels)
        for method in ("centroid", "nn"):
            for target in fit.validation_thresholds["target_fprs"]:
                fpr_key = f"fpr_{float(target):.2f}"
                threshold = float(fit.validation_thresholds["methods"][method][fpr_key]["threshold"])
                m = calc_binary_metrics(labels, scores[method], threshold)
                metric_rows.append({
                    "detector": detector,
                    "repeat": repeat,
                    "condition": name,
                    "condition_type": meta["condition_type"],
                    "gamma": meta.get("gamma"),
                    "eta": meta.get("eta"),
                    "method": method,
                    "target_fpr": float(target),
                    "calibration_condition": fit.validation_thresholds["calibration_condition"],
                    "threshold": threshold,
                    "n_source_identities": len(row_ids),
                    "auroc": m["auroc"],
                    "auprc": m["auprc"],
                    "tpr": m["recall"],
                    "fpr": m["fpr"],
                    "fnr": m["fnr"],
                    "balanced_accuracy": m["balanced_accuracy"],
                })
            threshold = float(fit.validation_thresholds["methods"][method]["fpr_0.01"]["threshold"])
            pred = (scores[method] > threshold).astype(np.int64)
            prediction_frames.append(pd.DataFrame({
                "detector": detector,
                "repeat": repeat,
                "condition": name,
                "condition_type": meta["condition_type"],
                "gamma": meta.get("gamma"),
                "eta": meta.get("eta"),
                "row_index": row_ids + row_ids,
                "label": labels,
                "method": method,
                "score_margin": scores[method],
                "threshold_fpr_0.01": threshold,
                "prediction_fpr_0.01": pred,
            }))
        del images, labels, embeddings, scores

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_tmp = metrics_path.with_suffix(metrics_path.suffix + ".tmp")
    pred_tmp = pred_path.with_suffix(pred_path.suffix + ".tmp")
    metrics.to_csv(metrics_tmp, index=False, lineterminator="\n")
    predictions.to_csv(pred_tmp, index=False, lineterminator="\n")
    os.replace(metrics_tmp, metrics_path)
    os.replace(pred_tmp, pred_path)
    complete_payload = {
        "detector": detector,
        "repeat": repeat,
        "n_conditions": len(names),
        "metric_rows": len(metrics),
        "prediction_rows": len(predictions),
        "recovery_fingerprint_sha256": expected_fingerprint_sha,
        "metrics_sha256": sha256_file(metrics_path),
        "predictions_sha256": sha256_file(pred_path),
        "completed_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    complete_tmp = complete_path.with_suffix(complete_path.suffix + ".tmp")
    complete_tmp.write_text(json.dumps(complete_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(complete_tmp, complete_path)
    print(f"[RECOVERY] PASS {detector}/{repeat:02d}: {len(names)} conditions, "
          f"{len(metrics)} metric rows, {len(predictions)} prediction rows", flush=True)


def finalize(recovery_dir: Path, detectors: tuple[str, ...], repeats: int,
             names: list[str], cache_hashes: dict[str, str], fingerprint: dict[str, Any]) -> None:
    fingerprint_sha = fingerprint["recovery_fingerprint_sha256"]
    metric_frames, prediction_frames = [], []
    for detector in detectors:
        for repeat in range(repeats):
            if not part_is_complete(recovery_dir, detector, repeat, fingerprint_sha):
                raise RuntimeError(f"Recovery part incomplete: {detector}/{repeat:02d}")
            metrics_path, pred_path, _ = part_paths(recovery_dir, detector, repeat)
            metric_frames.append(pd.read_csv(metrics_path))
            prediction_frames.append(pd.read_csv(pred_path))
    per_fit = pd.concat(metric_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = (per_fit.groupby(
        ["detector", "condition", "condition_type", "gamma", "eta", "method", "target_fpr"],
        dropna=False,
    ).agg(
        n_fits=("repeat", "nunique"),
        auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", "std"),
        auprc_mean=("auprc", "mean"),
        tpr_mean=("tpr", "mean"),
        fpr_mean=("fpr", "mean"),
        fnr_mean=("fnr", "mean"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
    ).reset_index())

    out_per_fit = recovery_dir / "test_recovered_per_fit.csv"
    out_predictions = recovery_dir / "test_recovered_predictions.csv"
    out_summary = recovery_dir / "test_recovered_summary.csv"
    per_fit.to_csv(out_per_fit, index=False, lineterminator="\n")
    predictions.to_csv(out_predictions, index=False, lineterminator="\n")
    summary.to_csv(out_summary, index=False, lineterminator="\n")

    manifest = {
        "recovery_status": "complete",
        "recovery_type": "post_interruption_evaluation_from_existing_test_caches",
        "original_test_unblinding_started": True,
        "new_unblinding_or_source_test_weight_access": False,
        "test_caches_regenerated": False,
        "detectors_retrained": False,
        "validation_thresholds_changed": False,
        "evaluated_detectors": list(detectors),
        "fits_per_detector": repeats,
        "total_fits": len(detectors) * repeats,
        "conditions_per_fit": len(names),
        "metric_rows": len(per_fit),
        "prediction_rows": len(predictions),
        "protocol_sha256": fingerprint["protocol_sha256"],
        "recovery_fingerprint_sha256": fingerprint_sha,
        "test_cache_images_sha256": cache_hashes,
        "outputs": {
            "per_fit": {"file": out_per_fit.name, "sha256": sha256_file(out_per_fit)},
            "predictions": {"file": out_predictions.name, "sha256": sha256_file(out_predictions)},
            "summary": {"file": out_summary.name, "sha256": sha256_file(out_summary)},
        },
        "completed_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    marker = recovery_dir / "RECOVERY_COMPLETE.json"
    tmp = marker.with_suffix(marker.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, marker)
    print("\nE5 V2 CACHED TEST RECOVERY COMPLETE")
    print(f"Fits: {len(detectors) * repeats}/{len(detectors) * repeats}")
    print(f"Metrics: {out_per_fit}")
    print(f"Summary: {out_summary}")
    print(f"Predictions: {out_predictions}")
    print(f"Recovery manifest: {marker}")
    print("Original unblinding markers and cache files were not modified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--detectors", nargs="+", choices=("A", "B", "C"), default=("A", "B", "C"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--detector", choices=("A", "B", "C"), help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--fingerprint", help=argparse.SUPPRESS)
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve(strict=True)
    protocol_path = args.protocol.expanduser().resolve(strict=True)
    recovery_dir = run_dir / "recovery_cached_test"
    parts_dir = recovery_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        if args.detector is None or args.repeat is None or args.fingerprint is None:
            parser.error("Internal worker arguments missing")
        worker(run_dir, protocol_path, recovery_dir, args.detector, args.repeat, args.fingerprint)
        return

    if not 1 <= args.repeats <= 10:
        parser.error("--repeats must be between 1 and 10")
    if len(set(args.detectors)) != len(args.detectors):
        parser.error("Duplicate detector specified")

    protocol, names, cache_hashes, fingerprint = validate_run(run_dir, protocol_path)
    fingerprint_sha = fingerprint["recovery_fingerprint_sha256"]
    config_path = recovery_dir / "recovery_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("recovery_fingerprint_sha256") != fingerprint_sha:
            raise RuntimeError("Existing recovery directory belongs to different protocol/cache/threshold artifacts")
    else:
        config_path.write_text(json.dumps(fingerprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    total = len(args.detectors) * args.repeats
    completed = 0
    for detector in args.detectors:
        for repeat in range(args.repeats):
            if part_is_complete(recovery_dir, detector, repeat, fingerprint_sha):
                print(f"[RECOVERY] already complete {detector}/{repeat:02d}", flush=True)
                completed += 1
                continue
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--run-dir", str(run_dir), "--protocol", str(protocol_path),
                "--worker", "--detector", detector, "--repeat", str(repeat),
                "--fingerprint", fingerprint_sha,
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)
            if not part_is_complete(recovery_dir, detector, repeat, fingerprint_sha):
                raise RuntimeError(f"Worker did not produce a verified recovery part for {detector}/{repeat:02d}")
            completed += 1
            print(f"[RECOVERY] progress {completed}/{total}", flush=True)

    finalize(recovery_dir, tuple(args.detectors), args.repeats, names, cache_hashes, fingerprint)


if __name__ == "__main__":
    main()
