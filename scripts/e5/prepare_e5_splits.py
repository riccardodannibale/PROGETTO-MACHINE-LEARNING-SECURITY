#!/usr/bin/env python3
"""Freeze source-identity splits for the E5 CIFAR10 CNN-small cohort.

This script reads metadata and the weights.npy header only. It does not index
or load any model-weight row, run a pilot, train a detector, or evaluate TEST.
It refuses to overwrite an existing E5 split/protocol.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path.home() / "mlsec-local/datasets/e5_cifar10_small_seed"
WEIGHTS_DIR = DATA_ROOT / "weights"
INVENTORY_PATH = DATA_ROOT / "e5_source_inventory.json"
OUT_DIR = PROJECT_ROOT / "manifests/e5/cifar10_seed_v1"

SPLIT_SEED = 20261204
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite an existing E5 split: {OUT_DIR}. "
            "Inspect the prior freeze and create a new protocol version instead."
        )

    for path in (
        INVENTORY_PATH,
        WEIGHTS_DIR / "weights.npy",
        WEIGHTS_DIR / "checkpoint_manifest.csv",
        WEIGHTS_DIR / "extraction_summary.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing E5 source artifact: {path}")

    inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    if inventory.get("status") != "PASS":
        raise RuntimeError("E5 source inventory is not PASS; do not create splits.")
    if not all(inventory.get("checks", {}).values()):
        raise RuntimeError("One or more E5 source integrity checks failed.")

    weights_path = WEIGHTS_DIR / "weights.npy"
    manifest_path = WEIGHTS_DIR / "checkpoint_manifest.csv"
    summary_path = WEIGHTS_DIR / "extraction_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    source = pd.read_csv(
        manifest_path,
        dtype={"model_id": str, "checkpoint_sha256": str, "checkpoint_relpath": str},
    ).sort_values("row_index").reset_index(drop=True)

    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    n_models = int(weights.shape[0])
    n_parameters = int(weights.shape[1])
    if weights.dtype != np.float32 or weights.ndim != 2:
        raise ValueError(f"Unexpected E5 weights matrix: shape={weights.shape}, dtype={weights.dtype}")
    if len(source) != n_models:
        raise ValueError("E5 checkpoint manifest row count does not match weights.npy")
    if source["row_index"].astype(int).tolist() != list(range(n_models)):
        raise ValueError("E5 row_index is not contiguous from 0 to N-1")
    required = {"model_id", "checkpoint_sha256", "checkpoint_relpath"}
    if required - set(source.columns):
        raise ValueError(f"E5 source manifest missing columns: {sorted(required - set(source.columns))}")
    if source["model_id"].duplicated().any() or source["checkpoint_sha256"].duplicated().any():
        raise ValueError("Duplicate model IDs or checkpoint hashes in E5 source cohort")
    if not (source["checkpoint_sha256"].str.fullmatch(r"[0-9a-f]{64}")).all():
        raise ValueError("Invalid checkpoint SHA-256 values in E5 source manifest")

    n_train = int(np.floor(n_models * TRAIN_FRACTION))
    n_val = int(np.floor(n_models * VALIDATION_FRACTION))
    n_test = n_models - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError(f"Not enough source identities for split: {n_models}")

    rng = np.random.Generator(np.random.PCG64(SPLIT_SEED))
    permutation = rng.permutation(n_models)
    split_by_row = np.full(n_models, "test", dtype=object)
    split_by_row[permutation[:n_train]] = "train"
    split_by_row[permutation[n_train : n_train + n_val]] = "validation"

    frozen = source.copy()
    frozen["source_dataset_id"] = "modelzoo_cifar10_cnn_small_seed_zenodo_6620869"
    frozen["source_pool"] = "cifar10_seed"
    frozen["source_model_id"] = frozen["model_id"].astype(str)
    frozen["source_id"] = frozen["checkpoint_sha256"].map(
        lambda value: f"cifar10_seed:{value}"
    )
    frozen["split"] = [str(split_by_row[i]) for i in range(n_models)]
    frozen = frozen[
        [
            "row_index",
            "source_dataset_id",
            "source_pool",
            "source_id",
            "model_id",
            "source_model_id",
            "checkpoint_number",
            "checkpoint_relpath",
            "checkpoint_sha256",
            "split",
        ]
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    csv_path = OUT_DIR / "splits.csv"
    frozen.to_csv(csv_path, index=False, lineterminator="\n")

    protocol = {
        "protocol_id": "e5_cifar10_qim_detectability_v1",
        "split_freeze_status": "source_split_frozen_before_pilot",
        "full_experiment_protocol_status": "draft_pending_pilot_grid_and_detector_controls",
        "source_dataset": {
            "dataset_id": "modelzoo_cifar10_cnn_small_seed_zenodo_6620869",
            "record_url": "https://zenodo.org/records/6620869",
            "doi": "10.5281/zenodo.6620869",
            "license": "CC-BY-4.0",
            "archive": "cifar_small_seed.zip",
            "archive_md5": "6ee3e8b200f33b11a7b4e8147d5f1b7f",
            "archive_sha256": inventory["archive_sha256"],
            "weights_sha256": sha256_file(weights_path),
            "source_manifest_sha256": sha256_file(manifest_path),
            "extraction_summary_sha256": sha256_file(summary_path),
            "n_models": n_models,
            "n_parameters_per_model": n_parameters,
            "dtype": "float32",
            "parameter_signature": summary["parameter_signature"],
            "parameter_signature_matches_e1": True,
            "checkpoint_identity": "SHA-256 of each selected final checkpoint",
            "overlap_with_e1_by_checkpoint_sha256": 0,
            "overlap_with_e4_by_checkpoint_sha256": 0,
        },
        "split": {
            "unit": "source checkpoint identity",
            "rng": "NumPy PCG64",
            "seed": SPLIT_SEED,
            "fractions": {
                "train": TRAIN_FRACTION,
                "validation": VALIDATION_FRACTION,
                "test": n_test / n_models,
            },
            "counts": {
                "train": n_train,
                "validation": n_val,
                "test": n_test,
            },
            "source_disjoint": True,
            "split_csv_sha256": sha256_file(csv_path),
            "no_checkpoint_weight_rows_read_by_splitter": True,
        },
        "research_questions": [
            "How does few-shot detectability vary with QIM embedding distortion?",
            "How does AWGN affect detector performance and blind payload recovery?",
            "Does noise-aware support training improve detection under a fixed false-positive constraint?",
            "How much does embedding perturb the CIFAR10 host model's task accuracy?",
            "How well do STL10-trained detectors transfer to the CIFAR10 model population?",
        ],
        "planned_controls": [
            "benign negative control",
            "X-LSB X=23 positive control",
            "higher-strength QIM positive-control condition",
            "L2-matched random perturbation control (subject to finalized implementation)",
        ],
        "important_boundary": "This split manifest is frozen before pilot analysis. E5 TEST weights must remain unopened until detector fits, calibration thresholds, gamma grid, metrics and evaluator are frozen.",
    }
    protocol_path = OUT_DIR / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "E5_SOURCE_SPLIT_FROZEN",
        "protocol": str(protocol_path),
        "splits": str(csv_path),
        "protocol_sha256": sha256_file(protocol_path),
        "splits_sha256": sha256_file(csv_path),
        "counts": protocol["split"]["counts"],
        "n_parameters": n_parameters,
        "weights_sha256": protocol["source_dataset"]["weights_sha256"],
        "note": "No E5 model-weight row was read by this splitter; do not open E5 TEST until the full E5 evaluator and training artifacts are frozen.",
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"E5 split preparation failed: {exc}", file=sys.stderr)
        raise
