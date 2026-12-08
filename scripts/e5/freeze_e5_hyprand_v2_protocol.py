#!/usr/bin/env python3
"""Freeze E5 hyperparameter-random v2 detector protocol and adapt runner.

Reads only metadata and hashes from the new cohort plus frozen source splits.
Does not read VALIDATION/TEST weight rows, run pilots, train detectors, or score.
Creates a separate v2 runner derived from the canonical E5 runner; the original
runner remains untouched. Re-run is idempotent only when every artifact matches.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home() / "mlsec-local/datasets/e5_cifar10_small_hyprand_v2"
OUT = ROOT / "manifests/e5/cifar10_hyprand_v2"
RUNS = Path.home() / "mlsec-local/runs/e5/cifar10_hyprand_v2_detectors_v1"
SOURCE_RUNNER = ROOT / "scripts/e5/run_e5_detector_experiment.py"
V2_RUNNER = ROOT / "scripts/e5/run_e5_hyprand_v2.py"

SEED = 20261207
REPEATS = 10
SUPPORT_N = 3
TRAIN_GAMMA = 0.10
GAMMAS = (0.025, 0.05, 0.10, 0.20)
ETAS = (0.0, 0.005, 0.01, 0.02)
C_TRAINING_ETAS = (0.0, 0.005, 0.01)
TARGET_FPRS = (0.01, 0.05)
EXPECTED_COUNTS = {"train": 895, "validation": 191, "test": 193}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def immutable(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Refusing to overwrite frozen artifact: {path}")
    else:
        path.write_text(text, encoding="utf-8", newline="")
    return sha256(path)


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def adapt_runner() -> None:
    if not SOURCE_RUNNER.is_file():
        raise FileNotFoundError(SOURCE_RUNNER)
    original = SOURCE_RUNNER.read_text(encoding="utf-8")
    replacements = [
        (
            'DEFAULT_DATA = Path.home() / "mlsec-local/datasets/e5_cifar10_small_seed"',
            'DEFAULT_DATA = Path.home() / "mlsec-local/datasets/e5_cifar10_small_hyprand_v2"',
        ),
        (
            'DEFAULT_MANIFEST = ROOT / "manifests/e5/cifar10_seed_v1/splits.csv"',
            'DEFAULT_MANIFEST = ROOT / "manifests/e5/cifar10_hyprand_v2/splits.csv"',
        ),
        (
            'DEFAULT_PROTOCOL_DIR = ROOT / "manifests/e5/cifar10_seed_v1"',
            'DEFAULT_PROTOCOL_DIR = ROOT / "manifests/e5/cifar10_hyprand_v2"',
        ),
        (
            'DEFAULT_OUT = Path.home() / "mlsec-local/runs/e5/cifar10_detectors_v1"',
            'DEFAULT_OUT = Path.home() / "mlsec-local/runs/e5/cifar10_hyprand_v2_detectors_v1"',
        ),
        ('if weights.shape != (1000, 2864) or weights.dtype != np.float32:',
         'if weights.shape != (1279, 2864) or weights.dtype != np.float32:'),
        ('if table["row_index"].astype(int).tolist() != list(range(1000)):',
         'if table["row_index"].astype(int).tolist() != list(range(1279)):'),
        ('if len(train_ids) != 700:', 'if len(train_ids) != 895:'),
        ('    expected_n = 150\n', '    expected_n = {"validation": 191, "test": 193}[split]\n'),
        ('meta.get("n_source_identities") != 150', 'meta.get("n_source_identities") != expected_n'),
    ]
    adapted = original
    for old, new in replacements:
        count = adapted.count(old)
        if count != 1:
            raise RuntimeError(
                f"Runner patch anchor count must be exactly 1, found {count}: {old!r}. "
                "Local source differs from the audited upstream version; stop rather than patching blindly."
            )
        adapted = adapted.replace(old, new, 1)
    # Add a small v2 identity marker to the docstring without altering experiment logic.
    adapted = adapted.replace(
        '"""E5 few-shot detector experiment on the frozen CIFAR-10 checkpoint population.',
        '"""E5 v2 few-shot detector experiment on the frozen CIFAR-10 hyperparameter-random population.',
        1,
    )
    if V2_RUNNER.exists():
        if V2_RUNNER.read_text(encoding="utf-8") != adapted:
            raise RuntimeError(f"Refusing to overwrite existing v2 runner: {V2_RUNNER}")
    else:
        V2_RUNNER.write_text(adapted, encoding="utf-8", newline="")
    compile(adapted, str(V2_RUNNER), "exec")


def main() -> None:
    inventory_path = DATA / "source_inventory.json"
    weights_path = DATA / "weights/weights.npy"
    source_manifest_path = DATA / "weights/checkpoint_manifest.csv"
    extraction_path = DATA / "weights/extraction_summary.json"
    splits_path = OUT / "splits.csv"
    split_protocol_path = OUT / "split_protocol.json"
    for p in (inventory_path, weights_path, source_manifest_path, extraction_path,
              splits_path, split_protocol_path, SOURCE_RUNNER):
        if not p.is_file():
            raise FileNotFoundError(p)

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    split_protocol = json.loads(split_protocol_path.read_text(encoding="utf-8"))
    extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
    if inventory.get("status") != "PASS" or not all(inventory.get("checks", {}).values()):
        raise RuntimeError("New E5 source inventory is not PASS")
    if inventory.get("valid_models") != 1279 or inventory.get("rejected_nonfinite_models") != 1:
        raise RuntimeError("Unexpected audited source-cohort counts")
    if sha256(weights_path) != inventory.get("weights_sha256"):
        raise RuntimeError("weights.npy hash differs from source inventory")
    if sha256(source_manifest_path) != inventory.get("manifest_sha256"):
        raise RuntimeError("Source checkpoint manifest hash differs from inventory")
    if extraction.get("n_models") != 1279 or extraction.get("n_parameters_per_model") != 2864:
        raise RuntimeError("Extraction summary does not match expected v2 cohort shape")
    if extraction.get("dtype") != "float32":
        raise RuntimeError("Unexpected source weights dtype")
    if sha256(splits_path) != split_protocol.get("split", {}).get("splits_sha256"):
        raise RuntimeError("Frozen splits hash differs from split protocol")
    if sha256(weights_path) != split_protocol.get("source", {}).get("weights_sha256"):
        raise RuntimeError("Split protocol references another weights matrix")

    # Metadata-only manifest inspection. Do not load any weights.npy rows.
    table = pd.read_csv(
        splits_path,
        dtype={"model_id": str, "checkpoint_sha256": str, "source_id": str, "split": str},
    )
    table["row_index"] = pd.to_numeric(table["row_index"], errors="raise").astype(np.int64)
    table = table.sort_values("row_index", kind="stable").reset_index(drop=True)
    if len(table) != 1279 or table["row_index"].tolist() != list(range(1279)):
        raise RuntimeError("Frozen v2 split manifest is not aligned with the 1,279-row weights matrix")
    counts = Counter(table["split"].astype(str))
    if dict(counts) != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected frozen split counts: {dict(counts)}")
    if table["checkpoint_sha256"].duplicated().any() or table["source_id"].duplicated().any():
        raise RuntimeError("Duplicate checkpoint/source identity in split manifest")
    if (table.groupby("source_id")["split"].nunique() > 1).any():
        raise RuntimeError("A source identity crosses split boundaries")

    # Build paired deterministic few-shot support selection using TRAIN only.
    train_rows = table.loc[table["split"] == "train", "row_index"].to_numpy(dtype=np.int64)
    lookup = table.set_index("row_index", verify_integrity=True)
    records: list[dict] = []
    for repeat in range(REPEATS):
        selected = np.random.Generator(np.random.PCG64(SEED + repeat)).choice(
            train_rows, size=SUPPORT_N, replace=False
        ).astype(int).tolist()
        fit_seed = SEED + 1000 * repeat
        c_etas = np.random.Generator(np.random.PCG64(SEED + 10000 + repeat)).permutation(
            np.asarray(C_TRAINING_ETAS, dtype=np.float64)
        ).astype(float).tolist()
        for detector in ("A", "B", "C"):
            for position, row_index in enumerate(selected):
                source = lookup.loc[row_index]
                records.append({
                    "detector": detector,
                    "repeat": repeat,
                    "fit_seed": fit_seed,
                    "support_position": position,
                    "row_index": row_index,
                    "model_id": str(source["model_id"]),
                    "checkpoint_sha256": str(source["checkpoint_sha256"]),
                    "source_id": str(source["source_id"]),
                    "split": "train",
                    "training_condition": "xlsb_x23" if detector == "A" else "qim",
                    "training_gamma": "" if detector == "A" else TRAIN_GAMMA,
                    "training_eta": 0.0 if detector in ("A", "B") else c_etas[position],
                })

    support = pd.DataFrame(records).sort_values(
        ["detector", "repeat", "support_position"]
    ).reset_index(drop=True)
    if len(support) != REPEATS * 3 * SUPPORT_N:
        raise AssertionError("Unexpected support manifest length")
    for repeat in range(REPEATS):
        blocks = {
            d: support[(support.detector == d) & (support.repeat == repeat)]
            .sort_values("support_position") for d in ("A", "B", "C")
        }
        base_rows = blocks["A"]["row_index"].tolist()
        if any(blocks[d]["row_index"].tolist() != base_rows for d in ("B", "C")):
            raise AssertionError(f"A/B/C support identities are not paired for repeat {repeat}")
        if any(blocks[d]["split"].tolist() != ["train"] * SUPPORT_N for d in blocks):
            raise AssertionError("Non-TRAIN support row")
        if sorted(blocks["C"]["training_eta"].astype(float).tolist()) != list(C_TRAINING_ETAS):
            raise AssertionError("Detector C noise-level assignment mismatch")

    support_path = OUT / "e5_support_selection_v1.csv"
    support_sha = immutable(support_path, support.to_csv(index=False, lineterminator="\n"))

    # Create a separate v2 runner; hash it and every material dependency.
    adapt_runner()
    implementation_paths = {
        "detector_runner": V2_RUNNER,
        "qim_embedding": ROOT / "scripts/e4/qim_embedding.py",
        "awgn_channel": ROOT / "scripts/e4/run_qim_awgn_pilot.py",
        "xlsb_detector_helpers": ROOT / "scripts/e4/run_detector_a_xlsb.py",
        "few_shot_export_helpers": ROOT / "scripts/e4/run_detectors_bc_qim.py",
    }
    missing = [str(p) for p in implementation_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing implementation dependencies: {missing}")
    implementation_hashes = {k: sha256(v) for k, v in implementation_paths.items()}

    protocol = {
        "protocol_id": "e5_cifar10_hyprand_v2_qim_detectability_v1",
        "status": "frozen_before_detector_training_and_validation_analysis",
        "frozen_date": "2026-12-07",
        "design_basis": "Evaluation gamma/eta grid and few-shot architecture are carried forward unchanged from the prior E5 protocol; no v2 validation or test observations were used to set them.",
        "implementation": {
            "sha256": implementation_hashes,
            "project_commit_at_freeze": git_value("rev-parse", "HEAD"),
            "model_xray_submodule_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        },
        "source": {
            "dataset_id": inventory["dataset_id"],
            "archive": inventory["archive"],
            "archive_sha256": inventory["archive_sha256"],
            "source_inventory_sha256": sha256(inventory_path),
            "weights_sha256": sha256(weights_path),
            "source_manifest_sha256": sha256(source_manifest_path),
            "source_splits_sha256": sha256(splits_path),
            "split_protocol_sha256": sha256(split_protocol_path),
            "n_models": 1279,
            "n_parameters": 2864,
            "dtype": "float32",
            "split_counts": dict(counts),
            "split_unit": "source checkpoint identity / checkpoint SHA-256",
            "overlap_with_old_e5_seed": 0,
            "overlap_with_e1": 0,
            "overlap_with_e4": 0,
        },
        "qim": {
            "algorithm_id": "scalar-dithered-qim-v1",
            "training_gamma": TRAIN_GAMMA,
            "evaluation_gamma_grid": list(GAMMAS),
            "bits": 16,
            "repetitions": 8,
            "master_seed": SEED,
            "payload": "deterministic inert per-checkpoint synthetic payload",
        },
        "awgn": {
            "channel_model_id": "iid-awgn-train-rms-scaled-v1",
            "eta_grid": list(ETAS),
            "scale_mode": "pooled-rms",
            "reference_rms_source": "all and only E5 v2 TRAIN checkpoint weights",
            "paired_noise": "identical realization added to benign and modified member of each pair",
            "support_noise_repeat_domain": "repeat index",
            "validation_noise_repeat": 100,
            "test_noise_repeat": 200,
        },
        "detectors": {
            "A": {"role": "CIFAR-10 in-domain positive control", "support_condition": "upstream Model X-Ray X-LSB X=23"},
            "B": {"role": "QIM few-shot baseline", "support_condition": "QIM gamma=0.10, eta=0 for all 3 support identities"},
            "C": {"role": "QIM noise-aware few-shot detector", "support_condition": "QIM gamma=0.10, one each at eta=0,0.005,0.01"},
        },
        "matched_random_control": {
            "enabled": True,
            "definition": "independent isotropic Gaussian perturbation rescaled per checkpoint to exactly match the clean QIM perturbation L2 norm for the corresponding gamma; same AWGN realization as its benign pair",
            "purpose": "test whether detection is specific to QIM structure or responds to generic weight perturbation",
        },
        "support_selection": {
            "csv": support_path.name,
            "csv_sha256": support_sha,
            "selection_rng": "NumPy PCG64",
            "seed_rule": f"{SEED} + repeat",
            "fits_per_detector": REPEATS,
            "support_identities_per_fit": SUPPORT_N,
            "fit_seed_rule": f"{SEED} + 1000 * repeat",
            "A_B_C_share_support_identities_and_fit_seed": True,
            "C_eta_assignment_seed_rule": f"{SEED} + 10000 + repeat",
        },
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
        },
        "validation": {
            "source_split": "validation",
            "n_source_identities": 191,
            "conditions": ["xlsb_x23_eta0", "qim_gamma_grid_x_awgn_eta_grid", "random_l2_matched_gamma_grid_x_awgn_eta_grid"],
            "threshold_calibration": {
                "A": "X-LSB X=23, eta=0 validation condition",
                "B": "QIM gamma=0.10, eta=0 validation condition",
                "C": "QIM gamma=0.10, eta=0 validation condition",
                "target_fpr": list(TARGET_FPRS),
                "threshold_rule": "max TPR subject to empirical FPR <= target, strict score > threshold, conservative largest-threshold tie-break",
                "thresholds_reused_unchanged_across_all_gamma_eta_and_random-control_conditions": True,
            },
        },
        "test": {
            "source_split": "test",
            "n_source_identities": 193,
            "access_before_all_training_and_validation_artifacts_frozen": False,
            "evaluation_allowed_only_with_explicit_unblind_flag": True,
            "single_final_evaluation": True,
        },
        "primary_metrics": ["AUROC", "AUPRC", "TPR_at_validation_calibrated_FPR_0.01", "FPR", "BER", "exact_payload_recovery", "relative_L2_distortion"],
        "scope_limitations": [
            "Synthetic inert payloads; not a claim of malicious payload functionality.",
            "CIFAR-10 source population is one CNN architecture/family with 2,864 flattened parameters.",
            "The cohort is checkpoint-disjoint from E1/E4/old E5 but remains from the same Model Zoo source record.",
            "Detector A is an in-domain CIFAR-10 X-LSB positive control, not the STL10-to-CIFAR10 transfer result.",
        ],
    }
    protocol_path = OUT / "e5_detector_protocol_v1.json"
    protocol_sha = immutable(protocol_path, json.dumps(protocol, indent=2, sort_keys=True) + "\n")

    RUNS.mkdir(parents=True, exist_ok=True)
    print(json.dumps({
        "status": "E5_V2_DETECTOR_PROTOCOL_FROZEN",
        "protocol": str(protocol_path),
        "protocol_sha256": protocol_sha,
        "support_manifest": str(support_path),
        "support_manifest_sha256": support_sha,
        "runner": str(V2_RUNNER),
        "runner_sha256": sha256(V2_RUNNER),
        "run_output": str(RUNS),
        "fits_per_detector": REPEATS,
        "detectors": ["A", "B", "C"],
        "validation_rows_read": 0,
        "test_rows_read": 0,
        "test_unblinded": False,
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"E5 v2 protocol freeze failed: {exc}", file=sys.stderr)
        raise
