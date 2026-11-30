#!/usr/bin/env python3
"""Evaluate frozen E1/X-LSB detector fits on original-MaleficNet model pairs.

Inputs are local outputs of run_original_maleficnet.py. No detector is trained
or recalibrated here. Every source model is represented using the pinned
Model X-Ray GF pipeline and scored with the frozen Detector A inference
bundles and validation thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "ModelXRay"
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

EXPECTED_UPSTREAM_COMMIT = "a880e332f556fc71faf8d3753931005d5d019339"
METHODS = ("centroid", "nn")
TARGET_FPRS = (0.01, 0.05)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model_runs(root: Path, minimum_models: int) -> list[dict[str, Any]]:
    runs = []
    for config_path in sorted(root.glob("*/run_config.json")):
        run_dir = config_path.parent
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("experiment_id") != "E5-original-maleficnet-inert-payload-v1":
            continue
        if config.get("upstream_commit") != EXPECTED_UPSTREAM_COMMIT:
            raise ValueError(f"{run_dir}: unexpected upstream commit")
        if config.get("payload_is_executed") is not False:
            raise ValueError(f"{run_dir}: payload execution flag is not false")
        if config.get("arbitrary_payload_file_accepted") is not False:
            raise ValueError(f"{run_dir}: arbitrary payload input guard is absent")
        if config.get("extraction_byte_exact_match") is not True:
            raise ValueError(f"{run_dir}: original extractor did not recover payload byte-exactly")
        if config.get("payload_type") != "printable ASCII synthetic inert bytes":
            raise ValueError(f"{run_dir}: unexpected payload type")
        if config.get("payload_is_executed") is not False:
            raise ValueError(f"{run_dir}: payload execution is not explicitly disabled")
        if config.get("arbitrary_payload_file_accepted") is not False:
            raise ValueError(f"{run_dir}: arbitrary payload input is not disabled")
        payload_path = run_dir / "payload" / "synthetic_inert_payload.bin"
        extracted_path = run_dir / "extraction" / "synthetic_inert_payload.bin.no_execute"
        if not payload_path.is_file() or not extracted_path.is_file():
            raise ValueError(f"{run_dir}: missing original payload or extractor output")
        payload_bytes = payload_path.read_bytes()
        extracted_bytes = extracted_path.read_bytes()
        if payload_bytes != extracted_bytes:
            raise ValueError(f"{run_dir}: payload/extracted bytes differ")
        payload_hash = hashlib.sha256(payload_bytes).hexdigest()
        if payload_hash != config.get("payload_sha256"):
            raise ValueError(f"{run_dir}: payload SHA-256 mismatch")
        if hashlib.sha256(extracted_bytes).hexdigest() != config.get("extracted_payload_sha256"):
            raise ValueError(f"{run_dir}: extracted payload SHA-256 mismatch")
        if len(payload_bytes) != config.get("payload_bytes"):
            raise ValueError(f"{run_dir}: payload length mismatch")
        if not payload_bytes or any(byte < 32 or byte > 126 for byte in payload_bytes):
            raise ValueError(f"{run_dir}: payload is not printable inert ASCII")
        if b"NOT EXECUTABLE" not in payload_bytes:
            raise ValueError(f"{run_dir}: inert payload marker is missing")
        for state_name, state_hash in (
            ("benign_state_dict.pt", "benign_state_dict_sha256"),
            ("maleficnet_attacked_state_dict.pt", "attacked_state_dict_sha256"),
        ):
            state_path = run_dir / state_name
            if not state_path.is_file() or sha256_file(state_path) != config.get(state_hash):
                raise ValueError(f"{run_dir}: missing or hash-mismatched {state_name}")
        if config.get("execution_class") != "protocol_candidate":
            raise ValueError(f"{run_dir}: smoke/development run cannot be used for OOD evaluation")
        if config.get("epochs_initial_training_and_finetuning") != 10:
            raise ValueError(f"{run_dir}: expected 10 upstream epochs for initial training and fine-tuning")
        if abs(float(config.get("gamma", -1.0)) - 0.0009) > 1e-12:
            raise ValueError(f"{run_dir}: gamma differs from the frozen original-method setting")
        if int(config.get("chunk_factor", -1)) != 6:
            raise ValueError(f"{run_dir}: chunk_factor differs from the frozen original-method setting")

        benign_path = run_dir / "benign_detector_weights.npy"
        attacked_path = run_dir / "maleficnet_attacked_detector_weights.npy"
        for path, key in (
            (benign_path, "benign_detector_weights_sha256"),
            (attacked_path, "attacked_detector_weights_sha256"),
        ):
            if not path.is_file() or sha256_file(path) != config.get(key):
                raise ValueError(f"{run_dir}: missing or hash-mismatched {path.name}")
        benign = np.load(benign_path, allow_pickle=False)
        attacked = np.load(attacked_path, allow_pickle=False)
        if (
            benign.ndim != 1
            or attacked.shape != benign.shape
            or benign.dtype != np.float32
            or attacked.dtype != np.float32
            or not np.isfinite(benign).all()
            or not np.isfinite(attacked).all()
        ):
            raise ValueError(f"{run_dir}: invalid detector vectors")
        runs.append({
            "run_dir": run_dir,
            "config": config,
            "benign": benign,
            "attacked": attacked,
        })
    if len(runs) < minimum_models:
        raise ValueError(
            f"found {len(runs)} valid model pairs; at least {minimum_models} are required"
        )
    architectures = {r["config"]["architecture"] for r in runs}
    lengths = {r["benign"].size for r in runs}
    if len(architectures) != 1 or len(lengths) != 1:
        raise ValueError(
            "all runs must use the same architecture and detector-vector length; "
            f"got architectures={architectures}, lengths={lengths}"
        )
    seeds = [int(r["config"]["seed_model_training"]) for r in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate model-training seeds found")
    return runs


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (scores > threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    tpr = float(tp / (tp + fn)) if tp + fn else float("nan")
    fpr = float(fp / (fp + tn)) if fp + tn else float("nan")
    fnr = float(fn / (fn + tp)) if fn + tp else float("nan")
    return {
        "AUROC": float(roc_auc_score(labels, scores)),
        "AUPRC": float(average_precision_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "TPR": tpr,
        "FPR": fpr,
        "FNR": fnr,
    }


def main(args: argparse.Namespace) -> None:
    runs_root = args.runs_root.expanduser().resolve(strict=True)
    fit_root = args.detector_a_root.expanduser().resolve(strict=True)
    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output}")

    from model_xray.data.attack_pipeline import image_rep_ws
    from scripts.e4.run_detector_a_xlsb import load_detector_a_fit

    runs = load_model_runs(runs_root, args.minimum_models)
    model_ids = list(range(len(runs)))
    all_benign = np.stack([r["benign"] for r in runs]).astype(np.float32)
    all_attacked = np.stack([r["attacked"] for r in runs]).astype(np.float32)
    if not np.isfinite(all_benign).all() or not np.isfinite(all_attacked).all():
        raise ValueError("non-finite detector weights")

    # Use the official pinned Model X-Ray representation and exactly the
    # image size used by the frozen E1/E4 Detector A fits.
    all_vectors = np.concatenate([all_benign, all_attacked], axis=0)
    gf_images = image_rep_ws(all_vectors, imsize=100, image_rep="gf")
    gf_images = np.asarray(gf_images)
    if gf_images.shape[0] != 2 * len(runs) or gf_images.shape[1:3] != (100, 100):
        raise RuntimeError(f"unexpected GF representation shape: {gf_images.shape}")
    labels = np.tile(np.asarray([0, 1], dtype=np.int64), len(runs))
    paired_images = np.empty((2 * len(runs),) + gf_images.shape[1:], dtype=gf_images.dtype)
    for index in model_ids:
        paired_images[2 * index] = gf_images[index]
        paired_images[2 * index + 1] = gf_images[len(runs) + index]

    score_rows = []
    fit_rows = []
    scores_by_fit: dict[tuple[int, str], np.ndarray] = {}
    loaded_fits = []
    for repeat in range(10):
        fit_dir = fit_root / f"fit_{repeat:02d}"
        fit_obj = load_detector_a_fit(fit_dir)
        loaded_fits.append(fit_obj)
        scored = fit_obj.score(paired_images, batch_size=args.batch_size)
        for method in METHODS:
            scores = np.asarray(scored[method], dtype=np.float64)
            if scores.shape != labels.shape or not np.isfinite(scores).all():
                raise RuntimeError(f"invalid scores: fit={repeat}, method={method}")
            scores_by_fit[(repeat, method)] = scores
            for index, run in enumerate(runs):
                score_rows.append({
                    "fit": repeat,
                    "model_index": index,
                    "architecture": run["config"]["architecture"],
                    "training_seed": run["config"]["seed_model_training"],
                    "payload_sha256": run["config"]["payload_sha256"],
                    "method": method,
                    "benign_score": float(scores[2 * index]),
                    "maleficnet_score": float(scores[2 * index + 1]),
                })
            threshold_payload = fit_obj.validation_thresholds
            for target in TARGET_FPRS:
                key = f"fpr_{target:.2f}"
                threshold = float(threshold_payload[method][key]["threshold"])
                metrics = binary_metrics(labels, scores, threshold)
                fit_rows.append({
                    "fit": repeat,
                    "method": method,
                    "target_fpr": target,
                    "validation_threshold": threshold,
                    **metrics,
                    "n_model_pairs": len(runs),
                })

    # Macro-average detector fits; identities are the independent resampling unit.
    rng = np.random.Generator(np.random.PCG64(args.bootstrap_seed))
    n_models = len(runs)
    bootstrap_idx = rng.integers(0, n_models, size=(args.bootstrap_replicates, n_models))
    ci_rows = []
    metric_names = ("AUROC", "AUPRC", "accuracy", "balanced_accuracy", "TPR", "FPR", "FNR")
    for method in METHODS:
        for target in TARGET_FPRS:
            fit_bootstrap = {name: [] for name in metric_names}
            for repeat, fit_obj in enumerate(loaded_fits):
                scores = scores_by_fit[(repeat, method)]
                threshold = float(
                    fit_obj.validation_thresholds[method][f"fpr_{target:.2f}"]["threshold"]
                )
                samples = {name: np.empty(args.bootstrap_replicates, dtype=np.float64)
                           for name in metric_names}
                for b, selected in enumerate(bootstrap_idx):
                    selected_positions = np.column_stack((2 * selected, 2 * selected + 1)).reshape(-1)
                    metrics = binary_metrics(labels[selected_positions], scores[selected_positions], threshold)
                    for name in metric_names:
                        samples[name][b] = metrics[name]
                for name in metric_names:
                    fit_bootstrap[name].append(samples[name])
            for name in metric_names:
                macro = np.mean(np.stack(fit_bootstrap[name], axis=0), axis=0)
                ci_rows.append({
                    "method": method,
                    "target_fpr": target,
                    "metric": name,
                    "mean_over_fit_metrics": float(np.mean([
                        next(row[name] for row in fit_rows
                             if row["fit"] == fit_index and row["method"] == method
                             and row["target_fpr"] == target)
                        for fit_index in range(10)
                    ])),
                    "ci95_low": float(np.quantile(macro, 0.025)),
                    "ci95_high": float(np.quantile(macro, 0.975)),
                    "bootstrap_replicates": args.bootstrap_replicates,
                    "bootstrap_seed": args.bootstrap_seed,
                })

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(score_rows).to_csv(output / "maleficnet_ood_scores_per_model.csv", index=False)
    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(output / "maleficnet_ood_metrics_per_fit.csv", index=False)
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(output / "maleficnet_ood_metrics_summary_ci.csv", index=False)

    config = {
        "experiment_id": "E5-original-maleficnet-detector-ood-v1",
        "status": "OOD evaluation of frozen E1 Detector A; requires review of composite shift",
        "method": "original pinned MaleficNet injector/extractor, inert synthetic payload",
        "upstream_commit": EXPECTED_UPSTREAM_COMMIT,
        "n_model_pairs": len(runs),
        "architecture": runs[0]["config"]["architecture"],
        "detector_weight_vector": "all float32 state_dict tensors, Model X-Ray extract_weights_pytorch order",
        "image_representation": "pinned Model X-Ray GF, imsize=100",
        "detector_fit_root": str(fit_root),
        "detector_fit_count": len(loaded_fits),
        "detector_fit_configs_sha256": [
            sha256_file(fit_root / f"fit_{i:02d}" / "fit_config.json")
            for i in range(10)
        ],
        "run_dirs": [str(r["run_dir"]) for r in runs],
        "run_config_sha256": [sha256_file(r["run_dir"] / "run_config.json") for r in runs],
        "thresholds": "reused unchanged from E1 validation for each frozen fit and score method",
        "test_based_tuning": False,
        "bootstrap_unit": "MaleficNet host-model pair",
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "important_scope_limit": (
            "MaleficNet CIFAR-10 pretrained CNN hosts differ in architecture/task from the "
            "GHRP small-CNN hosts used to train Detector A; this is a composite OOD shift, "
            "not an isolated embedding-family comparison."
        ),
        "scores_sha256": sha256_file(output / "maleficnet_ood_scores_per_model.csv"),
        "metrics_per_fit_sha256": sha256_file(output / "maleficnet_ood_metrics_per_fit.csv"),
        "metrics_summary_sha256": sha256_file(output / "maleficnet_ood_metrics_summary_ci.csv"),
    }
    (output / "evaluation_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"MALEFICNET OOD EVALUATION OK: models={len(runs)}, frozen A fits={len(loaded_fits)}")
    print(f"Output: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="Directory containing one subdirectory per original-MaleficNet model run")
    parser.add_argument("--detector-a-root", type=Path,
                        default=Path.home() / "mlsec-local/runs/e4/detector_a_xlsb_x23_v1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--minimum-models", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.minimum_models < 10 or args.batch_size < 1 or args.bootstrap_replicates < 100:
        parser.error("minimum models >= 10, batch size >= 1, bootstrap >= 100 required")
    return args


if __name__ == "__main__":
    main(parse_args())
