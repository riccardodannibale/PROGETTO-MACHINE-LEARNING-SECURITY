#!/usr/bin/env python3
"""Train and export the ten paired E4 QIM fits for Detectors B and C.

The runner consumes only E4 TRAIN and VALIDATION. It never requests or indexes
E4 TEST rows. Validation thresholds are calibrated at eta=0 and reused at all
validation noise levels.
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

from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    DEFAULT_E4_DATA_DIR,
    DEFAULT_E4_MANIFEST_DIR,
    N_REPEATS,
    E4FrozenSpecs,
    E4NonTestPool,
    SupportFitDataset,
    ValidationSplitDataset,
    build_fit_support_dataset,
    build_shared_validation_datasets,
    load_verified_e4_non_test_pool,
    verify_and_load_specs,
)
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    calc_binary_metrics,
    compute_margin_scores,
    select_threshold_max_tpr_at_fpr,
    verify_live_vs_exported,
)

DEFAULT_OUT_DIR = Path.home() / "mlsec-local/runs/e4/detectors_bc_qim_v1"
TARGET_FPRS = (0.01, 0.05)
CALIBRATION_ETA = 0.0
REQUIRED_FIT_FILES = (
    "embedding_backbone.keras",
    "embedding_backbone.weights.h5",
    "normalization_params.npz",
    "normalization_params.json",
    "support_artifacts.npz",
    "support_manifest.csv",
    "validation_thresholds.json",
    "training_history.json",
    "fit_config.json",
    "validation_predictions.csv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def eta_key(eta: float) -> str:
    return f"{float(eta):g}"


def extract_normalization_params(norm_layer: Any) -> dict[str, Any]:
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


def export_detector_fit(
    *,
    detector: str,
    model: Any,
    fit_dir: Path,
    repeat: int,
    fit_seed: int,
    support_dataset: SupportFitDataset,
    validation_thresholds: dict[str, Any],
    validation_predictions: pd.DataFrame,
    training_history: dict[str, Any],
    fit_config: dict[str, Any],
) -> None:
    """Export a standalone embedding model, normalization, support and audit state."""
    if detector not in {"B", "C"}:
        raise ValueError(f"Unsupported detector {detector!r}")
    fit_dir.mkdir(parents=True, exist_ok=False)

    backbone = model.embedding.layers[0]
    backbone_path = fit_dir / "embedding_backbone.keras"
    backbone_weights_path = fit_dir / "embedding_backbone.weights.h5"
    backbone.save(backbone_path)
    backbone.save_weights(backbone_weights_path)

    norm = extract_normalization_params(model.normalization_layer)
    np.savez(
        fit_dir / "normalization_params.npz",
        mean=norm["mean"],
        variance=norm["variance"],
        axis=np.asarray(norm["axis"], dtype=np.int64),
        count=np.asarray(norm["count"], dtype=np.int64),
        invert=np.asarray(norm["invert"], dtype=bool),
    )
    (fit_dir / "normalization_params.json").write_text(
        json.dumps(
            {
                "layer_class": "tf.keras.layers.Normalization",
                "axis": norm["axis"],
                "invert": norm["invert"],
                "count": norm["count"],
                "mean_shape": list(norm["mean"].shape),
                "variance_shape": list(norm["variance"].shape),
                "mean_values": norm["mean"].reshape(-1).tolist(),
                "variance_values": norm["variance"].reshape(-1).tolist(),
                "l2_normalize_output": True,
                "l2_normalize_axis": 1,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    support_embeddings = np.asarray(
        model.train_data["x_train_embeddings"], dtype=np.float32
    )
    support_labels = np.asarray(support_dataset.labels, dtype=np.int64)
    support_rows = np.asarray(
        [int(record["row_index"]) for record in support_dataset.records],
        dtype=np.int64,
    )
    if support_embeddings.shape[0] != len(support_labels):
        raise ValueError("Support embedding/label count mismatch")
    centroids = np.stack(
        [
            support_embeddings[support_labels == 0].mean(axis=0),
            support_embeddings[support_labels == 1].mean(axis=0),
        ],
        axis=0,
    ).astype(np.float32)

    np.savez(
        fit_dir / "support_artifacts.npz",
        support_embeddings=support_embeddings,
        support_labels=support_labels,
        support_row_indices=support_rows,
        centroids=centroids,
    )
    pd.DataFrame(support_dataset.records).to_csv(
        fit_dir / "support_manifest.csv", index=False, lineterminator="\n"
    )
    (fit_dir / "validation_thresholds.json").write_text(
        json.dumps(validation_thresholds, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (fit_dir / "training_history.json").write_text(
        json.dumps(training_history, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validation_predictions.to_csv(
        fit_dir / "validation_predictions.csv", index=False, lineterminator="\n"
    )

    artifact_checksums = {
        name: sha256_file(fit_dir / name)
        for name in REQUIRED_FIT_FILES
        if name != "fit_config.json"
    }
    full_config = {
        **fit_config,
        "detector": detector,
        "repeat": int(repeat),
        "fit_seed": int(fit_seed),
        "artifact_sha256": artifact_checksums,
    }
    (fit_dir / "fit_config.json").write_text(
        json.dumps(full_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def evaluate_validation(
    *,
    model: Any,
    detector: str,
    repeat: int,
    fit_seed: int,
    validation_datasets: dict[float, ValidationSplitDataset],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Calibrate on eta=0 only; apply those unchanged thresholds to all etas."""
    eta_lookup = {eta_key(eta): ds for eta, ds in validation_datasets.items()}
    clean_key = eta_key(CALIBRATION_ETA)
    if clean_key not in eta_lookup:
        raise ValueError("Validation datasets must include calibration eta=0.0")

    score_by_eta: dict[str, dict[str, np.ndarray]] = {}
    metrics_by_eta: dict[str, dict[str, Any]] = {}
    for key, dataset in eta_lookup.items():
        labels = np.asarray(dataset.labels, dtype=np.int64)
        if labels.ndim != 1 or len(labels) != len(dataset.images):
            raise ValueError(f"Invalid validation labels for eta={key}")
        embeddings = np.asarray(model.get_embeddings(dataset.images), dtype=np.float32)
        score_by_eta[key] = compute_margin_scores(
            embeddings,
            np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32),
            np.asarray(model.train_data["y"], dtype=np.int64),
        )

    clean_labels = np.asarray(eta_lookup[clean_key].labels, dtype=np.int64)
    clean_scores = score_by_eta[clean_key]
    method_thresholds: dict[str, dict[str, Any]] = {}
    for method in ("centroid", "nn"):
        method_entry: dict[str, Any] = {
            "original_zero": calc_binary_metrics(
                clean_labels, clean_scores[method], 0.0
            )
        }
        for target_fpr in TARGET_FPRS:
            key = f"fpr_{target_fpr:.2f}"
            selected = select_threshold_max_tpr_at_fpr(
                clean_labels, clean_scores[method], target_fpr
            )
            method_entry[key] = {
                **selected,
                "validation_metrics": calc_binary_metrics(
                    clean_labels, clean_scores[method], selected["threshold"]
                ),
            }
        method_thresholds[method] = method_entry

    prediction_rows: list[dict[str, Any]] = []
    for key, dataset in eta_lookup.items():
        labels = np.asarray(dataset.labels, dtype=np.int64)
        metrics_by_eta[key] = {}
        for method in ("centroid", "nn"):
            scores = score_by_eta[key][method]
            thresholds = {
                "fpr_0.01": float(method_thresholds[method]["fpr_0.01"]["threshold"]),
                "fpr_0.05": float(method_thresholds[method]["fpr_0.05"]["threshold"]),
            }
            method_metrics: dict[str, Any] = {
                "original_zero": calc_binary_metrics(labels, scores, 0.0)
            }
            for fpr_key, threshold in thresholds.items():
                method_metrics[f"at_{fpr_key}"] = calc_binary_metrics(
                    labels, scores, threshold
                )
            metrics_by_eta[key][method] = method_metrics

            for idx, record in enumerate(dataset.records):
                score = float(scores[idx])
                prediction_rows.append(
                    {
                        "detector": detector,
                        "repeat": int(repeat),
                        "fit_seed": int(fit_seed),
                        "method": method,
                        "validation_eta": float(dataset.eta),
                        "row_index": int(record["row_index"]),
                        "model_id": str(record["model_id"]),
                        "checkpoint_sha256": str(record["checkpoint_sha256"]),
                        "source_pool": str(record["source_pool"]),
                        "example_type": str(record["example_type"]),
                        "label": int(labels[idx]),
                        "score_margin": score,
                        "pred_zero": int(score > 0.0),
                        "threshold_fpr_0.01": thresholds["fpr_0.01"],
                        "pred_fpr_0.01": int(score > thresholds["fpr_0.01"]),
                        "threshold_fpr_0.05": thresholds["fpr_0.05"],
                        "pred_fpr_0.05": int(score > thresholds["fpr_0.05"]),
                    }
                )

    thresholds_summary = {
        "detector": detector,
        "repeat": int(repeat),
        "fit_seed": int(fit_seed),
        "calibration_dataset": "E4 validation, QIM gamma=0.05, eta=0.0",
        "calibration_eta": CALIBRATION_ETA,
        "n_validation_examples_calibration": int(len(clean_labels)),
        "threshold_rule": (
            "max_tpr_subject_to_empirical_fpr_le_target; strict score > threshold; "
            "largest threshold among equal-TPR candidates"
        ),
        "thresholds_reused_at_validation_eta": sorted(
            float(v) for v in validation_datasets
        ),
        "methods": method_thresholds,
        "validation_metrics_by_eta": metrics_by_eta,
    }
    return thresholds_summary, pd.DataFrame(prediction_rows)


def train_fit_and_export(
    *,
    detector: str,
    repeat: int,
    fit_seed: int,
    support_dataset: SupportFitDataset,
    validation_datasets: dict[float, ValidationSplitDataset],
    fit_dir: Path,
    run_config: dict[str, Any],
    training_epochs: int | None = None,
    verbose: int = 0,
) -> dict[str, Any]:
    """Train one fit, calibrate, export atomically, and verify export round-trip."""
    import tensorflow as tf
    from model_xray.fsl.train import train_fsl
    from model_xray.models.siamese import MyThresholdCallback

    fit_dir = Path(fit_dir).expanduser().resolve()
    fit_dir.parent.mkdir(parents=True, exist_ok=True)
    if fit_dir.exists():
        raise FileExistsError(f"Fit output already exists: {fit_dir}")

    if support_dataset.detector != detector or support_dataset.repeat != repeat:
        raise ValueError("Support dataset detector/repeat does not match requested fit")
    if support_dataset.fit_seed != fit_seed:
        raise ValueError("Support dataset fit_seed mismatch")
    if support_dataset.images.shape != (6, 100, 100):
        raise ValueError(f"Unexpected support image shape: {support_dataset.images.shape}")
    if support_dataset.labels.tolist() != [0, 1, 0, 1, 0, 1]:
        raise ValueError("Support labels/order differ from frozen E4 addendum")
    if not np.isfinite(support_dataset.images).all():
        raise ValueError("Non-finite support GF values")

    random.seed(fit_seed)
    np.random.seed(fit_seed)
    tf.keras.utils.set_random_seed(fit_seed)

    callback = MyThresholdCallback(
        ub_mode=True, threshold_lower=0.1, threshold_upper=0.4
    )
    t0 = time.monotonic()
    model = None
    try:
        model = train_fsl(
            support_dataset.images,
            support_dataset.labels,
            model_arch="osl_siamese_cnn",
            imsize=100,
            mode="ub",
            epochs=training_epochs,
            batch_size=16,
            lr=6e-5,
            dist="l2",
            dropout_rate=0.5,
            triplets_per_class=10,
            callbacks=[callback],
            verbose=verbose,
        )

        validation_thresholds, validation_predictions = evaluate_validation(
            model=model,
            detector=detector,
            repeat=repeat,
            fit_seed=fit_seed,
            validation_datasets=validation_datasets,
        )

        history_obj = getattr(model, "history", None)
        history_raw = getattr(history_obj, "history", {}) if history_obj is not None else {}
        history = {
            str(k): [float(v) for v in values]
            for k, values in history_raw.items()
        }
        epochs_run = len(history.get("loss", []))
        training_history = {
            "mode": "ub",
            "epochs_requested": training_epochs if training_epochs is not None else 100,
            "epochs_run": int(epochs_run),
            "last_loss": (
                float(callback.last_loss)
                if callback.last_loss is not None
                else None
            ),
            "history": history,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }

        support_manifest = pd.DataFrame(support_dataset.records)
        support_config = {
            **run_config,
            "detector": detector,
            "repeat": int(repeat),
            "fit_seed": int(fit_seed),
            "support_row_indices": [
                int(support_dataset.records[2 * pos]["row_index"])
                for pos in range(3)
            ],
            "support_training_etas": [
                float(support_dataset.records[2 * pos]["training_eta"])
                for pos in range(3)
            ],
            "support_images_sha256": support_dataset.images_sha256,
            "calibration_eta": CALIBRATION_ETA,
            "training_epochs_override_for_test_only": training_epochs,
            "scoring": {
                "primary": "centroid",
                "secondary": "1-nearest-neighbor",
                "score_direction": "higher means more likely stego",
            },
        }

        # Write into a temporary sibling directory. The final fit directory only
        # appears after every artifact and the live-vs-exported check have passed.
        with tempfile.TemporaryDirectory(
            prefix=f".{fit_dir.name}.tmp.", dir=fit_dir.parent
        ) as temp_root:
            staged_fit_dir = Path(temp_root) / "fit_artifacts"
            export_detector_fit(
                detector=detector,
                model=model,
                fit_dir=staged_fit_dir,
                repeat=repeat,
                fit_seed=fit_seed,
                support_dataset=support_dataset,
                validation_thresholds=validation_thresholds,
                validation_predictions=validation_predictions,
                training_history=training_history,
                fit_config=support_config,
            )
            probe = validation_datasets[CALIBRATION_ETA].images[:32]
            verify_live_vs_exported(
                live_model=model,
                fit_dir=staged_fit_dir,
                probe_images=probe,
                atol=1e-5,
            )
            os.replace(staged_fit_dir, fit_dir)

        print(
            f"[Detector {detector}] exported and round-trip verified "
            f"fit_{repeat:02d} (epochs={epochs_run}, "
            f"elapsed={time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return validation_thresholds
    finally:
        if model is not None:
            del model
        tf.keras.backend.clear_session()
        gc.collect()


def fit_is_complete(fit_dir: Path) -> bool:
    return fit_dir.is_dir() and all((fit_dir / name).is_file() for name in REQUIRED_FIT_FILES)


def build_run_config(
    *,
    specs: E4FrozenSpecs,
    pool: E4NonTestPool,
    validation_datasets: dict[float, ValidationSplitDataset],
    manifest_dir: Path,
) -> dict[str, Any]:
    import tensorflow as tf

    protocol_path = manifest_dir / "e4_protocol_final.json"
    addendum_path = manifest_dir / "e4_execution_addendum_v1.json"
    support_csv_path = manifest_dir / "e4_support_selection_v1.csv"
    generator_path = PROJECT_ROOT / "scripts/e4/e4_bc_data_generator.py"
    qim_source_path = PROJECT_ROOT / "scripts/e4/qim_embedding.py"
    awgn_source_path = PROJECT_ROOT / "scripts/e4/run_qim_awgn_pilot.py"
    a_runner_path = PROJECT_ROOT / "scripts/e4/run_detector_a_xlsb.py"
    runner_path = Path(__file__).resolve()
    worktree_status = git_value("status", "--porcelain")
    if worktree_status:
        raise RuntimeError(
            "Official B/C training requires a clean Git worktree; "
            "commit or discard local changes before running."
        )
    upstream_commit = git_value(
        "-C", "external/ModelXRay", "rev-parse", "HEAD"
    )
    expected_upstream = str(specs.protocol["upstream"]["commit"])
    if upstream_commit != expected_upstream:
        raise RuntimeError(
            f"ModelXRay submodule commit mismatch: {upstream_commit} != {expected_upstream}"
        )
    return {
        "run_id": "e4_detectors_bc_qim_training_v1",
        "run_type": "official_detector_training",
        "expected_detectors": ["B", "C"],
        "expected_fits_per_detector": N_REPEATS,
        "runner": str(runner_path.relative_to(PROJECT_ROOT)),
        "runner_sha256": sha256_file(runner_path),
        "data_generator_sha256": sha256_file(generator_path),
        "qim_embedding_sha256": sha256_file(qim_source_path),
        "awgn_channel_sha256": sha256_file(awgn_source_path),
        "a_scoring_runner_sha256": sha256_file(a_runner_path),
        "protocol_sha256": sha256_file(protocol_path),
        "execution_addendum_sha256": sha256_file(addendum_path),
        "support_selection_csv_sha256": sha256_file(support_csv_path),
        "support_selection_json_sha256": sha256_file(manifest_dir / "e4_support_selection_v1.json"),
        "e4_source_manifest_sha256": pool.manifest_sha256,
        "e4_weights_sha256": pool.weights_sha256,
        "upstream_submodule_commit": upstream_commit,
        "project_commit": git_value("rev-parse", "HEAD"),
        "git_branch": git_value("branch", "--show-current"),
        "git_worktree_dirty": False,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "tensorflow_version": tf.__version__,
        "keras_version": importlib.metadata.version("keras"),
        "scikit_learn_version": importlib.metadata.version("scikit-learn"),
        "torch_version": importlib.metadata.version("torch"),
        "training": {
            "architecture": "osl_siamese_cnn",
            "imsize": 100,
            "mode": "ub",
            "max_epochs": 100,
            "batch_size": 16,
            "learning_rate": 0.00006,
            "distance": "l2",
            "dropout_rate": 0.5,
            "triplets_per_class": 10,
            "early_stop_training_loss_range": [0.1, 0.4],
            "support_examples": 6,
            "support_label_order": [0, 1, 0, 1, 0, 1],
            "fit_seed_rule": "2026 + 1000 * repeat",
            "seeded_rngs": ["Python random", "NumPy", "TensorFlow"],
        },
        "qim": specs.protocol["qim"],
        "noise_channel": specs.protocol["noise_channel"],
        "validation": {
            "eta_levels": sorted(float(v) for v in validation_datasets),
            "threshold_calibration_eta": CALIBRATION_ETA,
            "threshold_targets": list(TARGET_FPRS),
            "validation_images_sha256": {
                eta_key(eta): ds.images_sha256
                for eta, ds in sorted(validation_datasets.items())
            },
            "thresholds_reused_across_validation_noise": True,
        },
        "test_access": {
            "test_rows_loaded": 0,
            "test_vectors_accessed": False,
            "test_access_allowed": False,
        },
    }


def rebuild_validation_summary(out_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for detector in ("B", "C"):
        for repeat in range(N_REPEATS):
            fit_dir = out_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
            if not fit_is_complete(fit_dir):
                continue
            thresholds = json.loads(
                (fit_dir / "validation_thresholds.json").read_text(encoding="utf-8")
            )
            for eta_key_value, methods in thresholds["validation_metrics_by_eta"].items():
                for method, method_metrics in methods.items():
                    for target_fpr in TARGET_FPRS:
                        fpr_key = f"fpr_{target_fpr:.2f}"
                        metrics = method_metrics[f"at_{fpr_key}"]
                        threshold = thresholds["methods"][method][fpr_key]["threshold"]
                        rows.append(
                            {
                                "detector": detector,
                                "repeat": repeat,
                                "fit_seed": int(thresholds["fit_seed"]),
                                "method": method,
                                "validation_eta": float(eta_key_value),
                                "calibration_eta": CALIBRATION_ETA,
                                "target_fpr": target_fpr,
                                "threshold": float(threshold),
                                "n": int(metrics["n"]),
                                "auroc": float(metrics["auroc"]),
                                "auprc": float(metrics["auprc"]),
                                "tpr": float(metrics["recall"]),
                                "fpr": float(metrics["fpr"]),
                                "fnr": float(metrics["fnr"]),
                                "balanced_accuracy": float(metrics["balanced_accuracy"]),
                            }
                        )
    columns = [
        "detector", "repeat", "fit_seed", "method", "validation_eta",
        "calibration_eta", "target_fpr", "threshold", "n", "auroc",
        "auprc", "tpr", "fpr", "fnr", "balanced_accuracy",
    ]
    return pd.DataFrame(rows, columns=columns)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e4-data-dir", type=Path, default=DEFAULT_E4_DATA_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_E4_MANIFEST_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--detectors", nargs="+", choices=("B", "C"), default=("B", "C")
    )
    parser.add_argument("--only-repeat", type=int, default=None)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args(argv)

    if args.only_repeat is not None and not 0 <= args.only_repeat < N_REPEATS:
        raise ValueError(f"--only-repeat must be in 0..{N_REPEATS - 1}")
    detectors = list(dict.fromkeys(args.detectors))
    if not detectors:
        raise ValueError("At least one detector (B or C) is required")

    data_dir = args.e4_data_dir.expanduser().resolve(strict=True)
    manifest_dir = args.manifest_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = verify_and_load_specs(manifest_dir)
    pool = load_verified_e4_non_test_pool(
        data_dir, specs=specs, verify_hashes=True
    )
    validation_datasets = build_shared_validation_datasets(
        specs, pool, etas=(0.0, 0.005)
    )
    run_config = build_run_config(
        specs=specs,
        pool=pool,
        validation_datasets=validation_datasets,
        manifest_dir=manifest_dir,
    )

    run_config_path = out_dir / "run_config.json"
    if run_config_path.exists():
        existing = json.loads(run_config_path.read_text(encoding="utf-8"))
        if existing != run_config:
            raise ValueError(
                f"Existing run_config.json in {out_dir} differs from this frozen run"
            )
    else:
        run_config_path.write_text(
            json.dumps(run_config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    repeats = (
        [args.only_repeat]
        if args.only_repeat is not None
        else list(range(N_REPEATS))
    )
    for repeat in repeats:
        for detector in detectors:
            fit_dir = out_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
            if fit_is_complete(fit_dir):
                print(
                    f"[Detector {detector}] skip complete fit_{repeat:02d}",
                    flush=True,
                )
                continue
            if fit_dir.exists():
                raise RuntimeError(
                    f"Partial fit directory exists; inspect and remove manually: {fit_dir}"
                )

            support_dataset = build_fit_support_dataset(
                specs, pool, detector=detector, repeat=repeat
            )
            fit_seed = int(support_dataset.fit_seed)
            print(
                f"[Detector {detector}] training repeat={repeat:02d}, "
                f"support_rows={[r['row_index'] for r in support_dataset.records[::2]]}, "
                f"etas={[r['training_eta'] for r in support_dataset.records[::2]]}",
                flush=True,
            )
            train_fit_and_export(
                detector=detector,
                repeat=repeat,
                fit_seed=fit_seed,
                support_dataset=support_dataset,
                validation_datasets=validation_datasets,
                fit_dir=fit_dir,
                run_config=run_config,
                training_epochs=None,
                verbose=args.verbose,
            )

            summary = rebuild_validation_summary(out_dir)
            summary.to_csv(
                out_dir / "detectors_bc_validation_summary.csv",
                index=False,
                lineterminator="\n",
            )

    summary = rebuild_validation_summary(out_dir)
    summary.to_csv(
        out_dir / "detectors_bc_validation_summary.csv",
        index=False,
        lineterminator="\n",
    )
    print("\nE4 DETECTORS B/C — VALIDATION SUMMARY")
    if not summary.empty:
        print(summary.to_string(index=False), flush=True)
    else:
        print("No completed fits found.", flush=True)
    print(
        f"\nCompleted fits: {sum(fit_is_complete(out_dir / f'detector_{d}' / f'fit_{r:02d}') for d in ('B', 'C') for r in range(N_REPEATS))}/20",
        flush=True,
    )


if __name__ == "__main__":
    main()
