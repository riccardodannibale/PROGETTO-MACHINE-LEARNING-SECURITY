#!/usr/bin/env python3
"""Exploratory high-gamma QIM sweep on E5 VALIDATION only.

This is deliberately separate from the frozen E5 protocol. It does not retrain
detectors, recalibrate thresholds, modify official caches, or access TEST
weight rows. It reuses the 30 existing A/B/C fit bundles and evaluates
QIM gamma={1, 2, 5} at eta=0, together with per-checkpoint L2-matched random
controls and the already-generated X-LSB validation positive control.

Outputs are written only to:
  $HOME/mlsec-local/runs/e5/cifar10_detectors_v1/
    validation_exploratory_gamma_1_2_5_v1/

The run is exploratory and shares the same 150 VALIDATION identities across
all fits and conditions. It cannot establish a universal QIM detectability
threshold or replace the frozen held-out TEST results.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.e5 import run_e5_detector_experiment as e5
from scripts.e4.run_detector_a_xlsb import load_detector_a_fit


DETECTORS = ("A", "B", "C")
REPEATS = range(10)
GAMMAS = (1.0, 2.0, 5.0)
ETA = 0.0
OUT_NAME = "validation_exploratory_gamma_1_2_5_v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=e5.DEFAULT_DATA)
    ap.add_argument("--manifest", type=Path, default=e5.DEFAULT_MANIFEST)
    ap.add_argument("--protocol-dir", type=Path, default=e5.DEFAULT_PROTOCOL_DIR)
    ap.add_argument("--run-dir", type=Path, default=e5.DEFAULT_OUT)
    ap.add_argument(
        "--confirm-validation-only",
        action="store_true",
        help="Required acknowledgement: exploratory VALIDATION only; never TEST.",
    )
    args = ap.parse_args()

    if not args.confirm_validation_only:
        ap.error("Pass --confirm-validation-only to acknowledge the VALIDATION-only exploratory run.")

    data_dir = args.data_dir.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    protocol_dir = args.protocol_dir.expanduser().resolve(strict=True)
    run_dir = args.run_dir.expanduser().resolve(strict=True)
    exp_dir = run_dir / OUT_NAME
    if exp_dir.exists():
        raise FileExistsError(
            f"Exploratory output already exists; inspect it rather than overwriting: {exp_dir}"
        )

    marker_path = run_dir / "TEST_UNBLINDED_MARKER.json"
    config_path = run_dir / "run_config.json"
    if not marker_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("Expected completed E5 TEST marker and run_config in the existing run directory.")

    # Read the TEST marker only as provenance metadata; no TEST cache or weight
    # row is read or opened anywhere in this script.
    marker_sha_before = sha256(marker_path)
    marker = read_json(marker_path)
    config_sha_before = sha256(config_path)
    run_config = read_json(config_path)
    if marker.get("test_opened") is not True:
        raise RuntimeError("The original E5 TEST marker is not a completed unblinding marker.")
    if marker.get("thresholds_reused_from_validation_without_change") is not True:
        raise RuntimeError("The original E5 TEST marker does not attest unchanged validation thresholds.")

    weights, table, protocol, support_path, weights_path, protocol_path = e5.load_inputs(
        data_dir, manifest_path, protocol_dir
    )
    reference_rms = e5.compute_reference_rms(weights, table)
    protocol_sha = sha256(protocol_path)
    split_sha = sha256(manifest_path)
    support_sha = sha256(support_path)
    weights_sha = sha256(weights_path)

    expected_config = {
        "protocol_sha256": protocol_sha,
        "source_splits_sha256": split_sha,
        "support_manifest_sha256": support_sha,
        "weights_sha256": weights_sha,
    }
    for key, value in expected_config.items():
        if run_config.get(key) != value:
            raise RuntimeError(f"Existing run_config mismatch for {key}.")
    if run_config.get("test_vectors_accessed") is not False:
        raise RuntimeError("Training run_config does not preserve the sealed pre-TEST state.")

    # Only VALIDATION rows are selected. The TEST split remains metadata-only.
    val_rows = table.loc[table["split"].astype(str) == "validation", "row_index"].astype(int).tolist()
    if len(val_rows) != 150 or len(set(val_rows)) != 150:
        raise RuntimeError(f"Expected 150 unique VALIDATION rows; found {len(val_rows)}.")

    # Confirm all 30 existing fits and record the original threshold artifacts.
    threshold_hashes_before: dict[str, str] = {}
    for detector in DETECTORS:
        for repeat in REPEATS:
            fit_dir = run_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
            if not e5.fit_complete(fit_dir):
                raise RuntimeError(f"Incomplete frozen fit bundle: {fit_dir}")
            threshold_file = fit_dir / "validation_thresholds.json"
            threshold_hashes_before[f"{detector}/{repeat:02d}"] = sha256(threshold_file)

    # Reuse the already-generated validation X-LSB positive-control cache.
    official_val_cache = run_dir / "cache" / "validation"
    xlsb_name = "xlsb_x23_eta0"
    xlsb_images, xlsb_labels, xlsb_rows, xlsb_meta = e5.load_cache(official_val_cache, xlsb_name)
    if xlsb_meta.get("source_split") != "validation" or len(xlsb_rows) != 150:
        raise RuntimeError("Existing X-LSB reference cache is not the expected VALIDATION cache.")
    if list(map(int, xlsb_rows)) != val_rows:
        raise RuntimeError("X-LSB validation cache row order does not match the frozen validation split.")

    # Compute the actual X-LSB X=23 weight-space distortion on these same
    # VALIDATION identities (not the TEST split), using the exact payload
    # generator and upstream embedding routine used for the positive-control cache.
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack
    xlsb_l2_values: list[float] = []
    with tempfile.TemporaryDirectory(prefix="e5_xlsb_l2_validation_") as tmp:
        tmp_dir = Path(tmp)
        for row_index in val_rows:
            benign = np.asarray(weights[int(row_index)], dtype=np.float32).copy()
            payload = e5.deterministic_payload(
                master_seed=42, repeat=0, x=23, row_index=int(row_index)
            )
            payload_path = tmp_dir / f"xlsb_x23_row_{int(row_index):04d}.bin"
            payload_path.write_bytes(payload)
            modified = img_pp_xlsb_attack(
                benign[None, :].copy(),
                imsize=100,
                x=23,
                payload_filepath=str(payload_path),
                image_rep=None,
            )
            modified = np.asarray(modified, dtype=np.float32)
            if modified.shape != (1, 2864) or not np.isfinite(modified).all():
                raise RuntimeError(f"Unexpected X-LSB modified weight shape/values for row {row_index}.")
            xlsb_l2_values.append(e5.relative_l2(benign, modified[0]))
    xlsb_l2_mean = float(np.mean(xlsb_l2_values))
    xlsb_l2_sd = float(np.std(xlsb_l2_values, ddof=1))

    # Create a completely separate exploratory cache; official E5 caches are untouched.
    exp_dir.mkdir(parents=True, exist_ok=False)
    cache_dir = exp_dir / "cache"
    cache_dir.mkdir()
    noise_repeat = int(protocol["awgn"]["validation_noise_repeat"])
    conditions: list[str] = [xlsb_name]

    for gamma in GAMMAS:
        for kind in ("qim", "random"):
            e5.build_qim_or_random_cache(
                weights=weights,
                row_ids=val_rows,
                reference_rms=reference_rms,
                protocol=protocol,
                gamma=float(gamma),
                eta=ETA,
                kind=kind,
                cache_dir=cache_dir,
                source_split="validation",
                noise_repeat=noise_repeat,
            )
            conditions.append(
                f"{kind}_g{e5.gamma_key(gamma)}_eta{e5.eta_key(ETA)}"
            )

    # Record the realized L2 and payload-recovery behavior of each condition.
    condition_rows: list[dict] = []
    for name in conditions:
        if name == xlsb_name:
            condition_rows.append({
                "condition": name,
                "condition_type": "xlsb_x23",
                "gamma": None,
                "eta": 0.0,
                "n_source_identities": 150,
                "mean_relative_l2_clean": xlsb_l2_mean,
                "sd_relative_l2_clean": xlsb_l2_sd,
                "mean_ber": None,
                "exact_recovery_rate": None,
            })
            continue

        meta = read_json(cache_dir / f"{name}.json")
        if meta.get("source_split") != "validation" or meta.get("n_source_identities") != 150:
            raise RuntimeError(f"Exploratory cache metadata mismatch: {name}")
        row = {
            "condition": name,
            "condition_type": meta["condition_type"],
            "gamma": float(meta["gamma"]),
            "eta": float(meta["eta"]),
            "n_source_identities": int(meta["n_source_identities"]),
            "mean_relative_l2_clean": meta.get("mean_random_l2_relative"),
            "sd_relative_l2_clean": None,
            "mean_ber": None,
            "exact_recovery_rate": None,
        }
        if meta["condition_type"] == "qim":
            payload_path = cache_dir / str(meta["payload_metrics_file"])
            if sha256(payload_path) != meta["payload_metrics_sha256"]:
                raise RuntimeError(f"QIM payload metrics hash mismatch: {payload_path}")
            payload = pd.read_csv(payload_path)
            row["mean_relative_l2_clean"] = float(payload["relative_l2_clean"].mean())
            row["sd_relative_l2_clean"] = float(payload["relative_l2_clean"].std(ddof=1))
            row["mean_ber"] = float(payload["ber"].mean())
            row["exact_recovery_rate"] = float(payload["exact_recovery"].mean())
        condition_rows.append(row)

    # Existing exported detector weights/supports are used as-is. The threshold
    # JSON files are read by the loader, but no threshold selection or mutation
    # is performed; primary exploratory metrics are threshold-free AUROC/AUPRC.
    metric_rows: list[dict] = []
    for detector in DETECTORS:
        for repeat in REPEATS:
            fit_dir = run_dir / f"detector_{detector}" / f"fit_{repeat:02d}"
            fit = load_detector_a_fit(fit_dir)
            support_rows = np.asarray(fit.support_row_indices, dtype=np.int64).tolist()
            split_by_row = table.set_index("row_index")["split"].astype(str).to_dict()
            if any(split_by_row.get(int(row)) != "train" for row in support_rows):
                raise PermissionError(f"Detector {detector} fit {repeat} has non-TRAIN support rows.")

            for name in conditions:
                if name == xlsb_name:
                    images, labels = xlsb_images, xlsb_labels
                    meta = xlsb_meta
                else:
                    images, labels, rows, meta = e5.load_cache(cache_dir, name)
                    if len(rows) != 150 or list(map(int, rows)) != val_rows:
                        raise RuntimeError(f"Validation identity/order mismatch for {name}.")
                scores_by_method = fit.score(images)
                for method, scores in scores_by_method.items():
                    metric_rows.append({
                        "detector": detector,
                        "repeat": int(repeat),
                        "condition": name,
                        "condition_type": meta["condition_type"],
                        "gamma": meta.get("gamma"),
                        "eta": float(meta.get("eta", 0.0)),
                        "method": method,
                        "n_source_identities": 150,
                        "auroc": float(roc_auc_score(labels, scores)),
                        "auprc": float(average_precision_score(labels, scores)),
                        "threshold_recalibrated": False,
                    })
            del fit
            gc.collect()
            try:
                import tensorflow as tf
                tf.keras.backend.clear_session()
            except Exception:
                pass
            print(f"Scored detector {detector}, fit {repeat + 1}/10", flush=True)

    per_fit = pd.DataFrame(metric_rows)
    summary = (
        per_fit.groupby(
            ["detector", "condition", "condition_type", "gamma", "eta", "method"],
            dropna=False,
        )
        .agg(
            n_fits=("repeat", "nunique"),
            n_source_identities=("n_source_identities", "first"),
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            auprc_mean=("auprc", "mean"),
            auprc_sd=("auprc", "std"),
        )
        .reset_index()
    )
    conditions_df = pd.DataFrame(condition_rows)

    per_fit_path = exp_dir / "validation_exploratory_per_fit.csv"
    summary_path = exp_dir / "validation_exploratory_summary.csv"
    conditions_path = exp_dir / "validation_exploratory_conditions.csv"
    per_fit.to_csv(per_fit_path, index=False, lineterminator="\n")
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    conditions_df.to_csv(conditions_path, index=False, lineterminator="\n")

    # Verify no sealed artifacts or saved thresholds changed during this run.
    threshold_hashes_after = {
        key: sha256(run_dir / f"detector_{key.split('/')[0]}" / f"fit_{key.split('/')[1]}" / "validation_thresholds.json")
        for key in threshold_hashes_before
    }
    marker_sha_after = sha256(marker_path)
    config_sha_after = sha256(config_path)
    if threshold_hashes_after != threshold_hashes_before:
        raise RuntimeError("A frozen validation threshold file changed during exploratory evaluation.")
    if marker_sha_after != marker_sha_before or config_sha_after != config_sha_before:
        raise RuntimeError("The original E5 TEST marker or run_config changed unexpectedly.")

    metadata = {
        "experiment_id": "e5_high_gamma_validation_exploratory_v1",
        "status": "exploratory_validation_only",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gammas": list(GAMMAS),
        "eta": ETA,
        "n_validation_identities": 150,
        "detectors": list(DETECTORS),
        "fits_per_detector": 10,
        "detector_retrained": False,
        "thresholds_recalibrated": False,
        "threshold_files_unchanged": True,
        "official_protocol_modified": False,
        "official_validation_cache_modified": False,
        "test_weight_rows_indexed": False,
        "test_cache_accessed": False,
        "test_marker_sha256_before": marker_sha_before,
        "test_marker_sha256_after": marker_sha_after,
        "run_config_sha256_before": config_sha_before,
        "run_config_sha256_after": config_sha_after,
        "threshold_hashes_before": threshold_hashes_before,
        "threshold_hashes_after": threshold_hashes_after,
        "protocol_sha256": protocol_sha,
        "splits_sha256": split_sha,
        "support_manifest_sha256": support_sha,
        "weights_sha256": weights_sha,
        "reference_rms_train_only": float(reference_rms),
        "conditions": conditions,
        "interpretation": (
            "Exploratory score sweep on the frozen VALIDATION identities using "
            "existing fit bundles. The first observed AUROC departure from chance "
            "is a condition-specific crossover, not a universal or confirmatory threshold."
        ),
    }
    metadata_path = exp_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\nEXPLORATORY VALIDATION SUMMARY (mean ± SD across ten fits)")
    print(summary.to_string(index=False), flush=True)
    print("\nCONDITION DISTORTION / PAYLOAD SUMMARY")
    print(conditions_df.to_string(index=False), flush=True)
    print(f"\nEXPLORATORY RUN COMPLETE: {exp_dir}")
    print(f"X-LSB X=23 mean relative L2 on the same VALIDATION identities: {xlsb_l2_mean:.6f} ± {xlsb_l2_sd:.6f}")
    print("No TEST split rows were indexed and no TEST cache was accessed; the full weights file was hashed for integrity only. No fits or thresholds were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
