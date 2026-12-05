#!/usr/bin/env python3
"""Freeze the E5 detector protocol and deterministic few-shot support manifest.

This script reads metadata/manifests and the already completed TRAIN-only QIM
pilot. It does NOT index any checkpoint row from VALIDATION or TEST and does
NOT train/evaluate a detector.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path.home() / "mlsec-local/datasets/e5_cifar10_small_seed"
DEFAULT_PILOT = Path.home() / "mlsec-local/runs/e5/cifar10_awgn_pilot_v1"
DEFAULT_MANIFEST = ROOT / "manifests/e5/cifar10_seed_v1/splits.csv"
DEFAULT_OUT = ROOT / "manifests/e5/cifar10_seed_v1"

SEED = 20261205
REPEATS = 10
SUPPORT_N = 3
TRAIN_GAMMA = 0.10
GAMMAS = (0.025, 0.05, 0.10, 0.20)
ETAS = (0.0, 0.005, 0.01, 0.02)
C_TRAINING_ETAS = (0.0, 0.005, 0.01)
TARGET_FPRS = (0.01, 0.05)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_immutable(path: Path, payload: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if old != payload:
            raise RuntimeError(f"Refusing to overwrite frozen artifact with different content: {path}")
    else:
        path.write_text(payload, encoding="utf-8", newline="")
    return sha256(path)


def subprocess_check(command: list[str], cwd: Path) -> str:
    import subprocess
    try:
        return subprocess.check_output(command, cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    data_dir = args.data_dir.expanduser().resolve(strict=True)
    pilot_dir = args.pilot_dir.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()
    weights_path = data_dir / "weights/weights.npy"
    extraction_path = data_dir / "weights/extraction_summary.json"
    pilot_config_path = pilot_dir / "qim_awgn_pilot_config.json"
    pilot_summary_path = pilot_dir / "qim_awgn_pilot_summary.csv"
    for p in (weights_path, extraction_path, pilot_config_path, pilot_summary_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_config_path.read_text(encoding="utf-8"))
    weights_hash = sha256(weights_path)
    manifest_hash = sha256(manifest_path)
    if extraction.get("weights_sha256") != weights_hash:
        raise ValueError("weights.npy SHA-256 differs from extraction_summary.json")
    if pilot.get("weights_sha256") != weights_hash:
        raise ValueError("Pilot weights SHA-256 differs from E5 weights")
    if int(extraction.get("n_models", -1)) != 1000 or int(extraction.get("n_parameters_per_model", -1)) != 2864:
        raise ValueError("Unexpected E5 source population/dimension")
    if extraction.get("dtype") != "float32":
        raise ValueError("E5 source dtype is not float32")

    table = pd.read_csv(manifest_path, dtype={"model_id": str, "checkpoint_sha256": str, "split": str})
    required = {"row_index", "model_id", "checkpoint_sha256", "split"}
    if required - set(table.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(table.columns))}")
    if len(table) != 1000 or table["row_index"].astype(int).tolist() != list(range(1000)):
        raise ValueError("Manifest row indices do not cover the 1,000-row weights array")
    if table["checkpoint_sha256"].duplicated().any() or table["source_id"].duplicated().any():
        raise ValueError("Duplicate checkpoint/source identity in E5 manifest")
    counts = Counter(table["split"].astype(str))
    if counts != {"train": 700, "validation": 150, "test": 150}:
        raise ValueError(f"Unexpected source split sizes: {dict(counts)}")

    if pilot.get("manifest_sha256") is None:
        raise ValueError("Pilot config has no manifest hash")
    pilot_rows = [int(x) for x in pilot.get("selected_train_row_indices", [])]
    if len(pilot_rows) != 100 or len(set(pilot_rows)) != 100:
        raise ValueError("Pilot does not contain 100 unique selected rows")
    split_by_row = table.set_index("row_index")["split"].to_dict()
    if any(split_by_row.get(i) != "train" for i in pilot_rows):
        raise ValueError("Pilot selected a row outside E5 TRAIN")
    if sorted(float(x) for x in pilot.get("delta_ratios_gamma", [])) != list(GAMMAS):
        raise ValueError("Pilot gamma grid differs from the intended E5 grid")
    if sorted(float(x) for x in pilot.get("noise_ratios_eta", [])) != list(ETAS):
        raise ValueError("Pilot eta grid differs from the intended E5 grid")
    if int(pilot.get("n_selected_models", -1)) != 100:
        raise ValueError("Pilot selected-model count mismatch")

    # Deterministic paired support plan. A/B/C use identical identities and fit
    # seeds within each repeat; only the perturbation/support-noise policy differs.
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
            for pos, row_index in enumerate(selected):
                src = lookup.loc[row_index]
                records.append({
                    "detector": detector,
                    "repeat": repeat,
                    "fit_seed": fit_seed,
                    "support_position": pos,
                    "row_index": row_index,
                    "model_id": str(src["model_id"]),
                    "checkpoint_sha256": str(src["checkpoint_sha256"]),
                    "source_id": str(src["source_id"]),
                    "split": "train",
                    "training_condition": "xlsb_x23" if detector == "A" else "qim",
                    "training_gamma": "" if detector == "A" else TRAIN_GAMMA,
                    "training_eta": 0.0 if detector in ("A", "B") else c_etas[pos],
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
            raise AssertionError("C training eta assignment mismatch")

    support_csv = support.to_csv(index=False, lineterminator="\n")
    support_path = out_dir / "e5_support_selection_v1.csv"
    support_sha = write_immutable(support_path, support_csv)

    # Summaries from the completed TRAIN-only pilot are attached for provenance;
    # no validation/test scores are used to choose the protocol.
    pilot_summary = pd.read_csv(pilot_summary_path)
    summary_rows = []
    for gamma in GAMMAS:
        for eta in ETAS:
            r = pilot_summary[
                (pilot_summary["delta_ratio_gamma"].astype(float) == gamma)
                & (pilot_summary["noise_ratio_eta"].astype(float) == eta)
            ]
            if len(r) != 1:
                raise ValueError(f"Pilot summary missing/duplicated gamma={gamma}, eta={eta}")
            row = r.iloc[0]
            summary_rows.append({
                "gamma": gamma,
                "eta": eta,
                "mean_ber": float(row["mean_ber"]),
                "exact_recovery_rate": float(row["exact_recovery_rate"]),
                "mean_stego_clean_relative_l2": float(row["mean_stego_clean_relative_l2"]),
                "n_models": int(row["n_models"]),
            })

    implementation_paths = {
        "freeze_script": Path(__file__).resolve(),
        "detector_runner": ROOT / "scripts/e5/run_e5_detector_experiment.py",
        "qim_embedding": ROOT / "scripts/e4/qim_embedding.py",
        "awgn_channel": ROOT / "scripts/e4/run_qim_awgn_pilot.py",
        "xlsb_detector_helpers": ROOT / "scripts/e4/run_detector_a_xlsb.py",
        "few_shot_export_helpers": ROOT / "scripts/e4/run_detectors_bc_qim.py",
    }
    missing_implementation = [str(p) for p in implementation_paths.values() if not p.is_file()]
    if missing_implementation:
        raise FileNotFoundError(f"Missing E5/E4 implementation dependencies: {missing_implementation}")
    implementation_hashes = {key: sha256(path) for key, path in implementation_paths.items()}

    protocol = {
        "protocol_id": "e5_cifar10_qim_detectability_v1",
        "status": "frozen_before_detector_training_and_validation_analysis",
        "frozen_at_utc_date": "2026-12-05",
        "research_questions": [
            "How does few-shot detectability vary across QIM embedding strength?",
            "How does AWGN affect QIM detection and blind payload recovery?",
            "Does noise-aware support training improve detection under a fixed false-positive constraint?",
            "Can detectors distinguish QIM from a generic perturbation with matched L2 distortion?",
            "How does CIFAR-10 in-domain X-LSB performance compare with QIM and cross-family baselines?",
        ],
        "implementation": {
            "sha256": implementation_hashes,
            "project_commit_at_freeze": subprocess_check(["git", "rev-parse", "HEAD"], ROOT),
            "model_xray_submodule_commit": subprocess_check(["git", "-C", "external/ModelXRay", "rev-parse", "HEAD"], ROOT),
        },
        "source": {
            "dataset_id": extraction.get("dataset_id"),
            "doi": "10.5281/zenodo.6620869",
            "weights_sha256": weights_hash,
            "source_splits_sha256": manifest_hash,
            "source_inventory_sha256": sha256(data_dir / "e5_source_inventory.json"),
            "n_models": 1000,
            "n_parameters": 2864,
            "dtype": "float32",
            "split_counts": dict(counts),
            "split_unit": "source checkpoint identity / checkpoint SHA-256",
        },
        "pilot": {
            "pilot_config_sha256": sha256(pilot_config_path),
            "pilot_summary_sha256": sha256(pilot_summary_path),
            "pilot_manifest_sha256": pilot["manifest_sha256"],
            "n_train_models": 100,
            "seed": int(pilot["seed"]),
            "gamma_eta_results": summary_rows,
            "interpretation_rule": "descriptive TRAIN-only design evidence; not detector validation and not TEST evidence",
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
            "reference_rms_source": "all and only E5 TRAIN checkpoint weights",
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
            "n_source_identities": 150,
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
            "n_source_identities": 150,
            "access_before_all_training_and_validation_artifacts_frozen": False,
            "evaluation_allowed_only_with_explicit_unblind_flag": True,
            "single_final_evaluation": True,
        },
        "primary_metrics": ["AUROC", "AUPRC", "TPR_at_validation_calibrated_FPR_0.01", "FPR", "BER", "exact_payload_recovery", "relative_L2_distortion"],
        "scope_limitations": [
            "Synthetic inert payloads; not a claim of malicious payload functionality.",
            "CIFAR-10 source population is one CNN architecture/family with 2,864 flattened parameters.",
            "Detector A is an in-domain CIFAR-10 X-LSB positive control, not the STL10-to-CIFAR10 transfer result.",
            "Host task-accuracy analysis is a separate secondary evaluation and is not included in this detector protocol.",
        ],
    }
    protocol_text = json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    protocol_path = out_dir / "e5_detector_protocol_v1.json"
    protocol_sha = write_immutable(protocol_path, protocol_text)

    print(json.dumps({
        "status": "E5_DETECTOR_PROTOCOL_FROZEN",
        "protocol": str(protocol_path),
        "protocol_sha256": protocol_sha,
        "support_manifest": str(support_path),
        "support_manifest_sha256": support_sha,
        "support_rows": len(support),
        "fits_per_detector": REPEATS,
        "detectors": ["A", "B", "C"],
        "training_gamma": TRAIN_GAMMA,
        "evaluation_gammas": GAMMAS,
        "evaluation_etas": ETAS,
        "test_weights_read": False,
        "validation_weights_read": False,
    }, indent=2))


if __name__ == "__main__":
    main()
