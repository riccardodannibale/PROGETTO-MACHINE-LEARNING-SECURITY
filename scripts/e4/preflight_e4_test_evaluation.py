#!/usr/bin/env python3
"""Verify frozen E4 TEST prerequisites without indexing any TEST weight vectors.

The preflight scans the weights.npy file for its frozen SHA-256 and inspects
only array metadata. It validates manifests, all 30 detector fits, artifact
checksums and validation-calibrated thresholds. It never indexes weights.npy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    DEFAULT_E4_DATA_DIR,
    DEFAULT_E4_MANIFEST_DIR,
    N_REPEATS,
    verify_and_load_specs,
)

DEFAULT_A_RUN_DIR = Path.home() / "mlsec-local/runs/e4/detector_a_xlsb_x23_v1"
DEFAULT_BC_RUN_DIR = Path.home() / "mlsec-local/runs/e4/detectors_bc_qim_v1"
DEFAULT_REPORT = Path.home() / "mlsec-local/runs/e4/e4_test_preflight_v1.json"

A_REQUIRED_FILES = (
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
BC_REQUIRED_FILES = A_REQUIRED_FILES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _require_hash(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != str(expected):
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def validate_threshold_payload(
    payload: dict[str, Any], *, detector: str, repeat: int, fit_seed: int
) -> dict[str, float]:
    """Return all frozen thresholds after checking detector-specific schema."""
    if str(payload.get("detector")) != detector:
        raise ValueError(f"Detector {detector} fit_{repeat:02d}: threshold detector mismatch")
    if int(payload.get("repeat", -1)) != repeat:
        raise ValueError(f"Detector {detector} fit_{repeat:02d}: threshold repeat mismatch")
    if int(payload.get("fit_seed", -1)) != fit_seed:
        raise ValueError(f"Detector {detector} fit_{repeat:02d}: threshold fit_seed mismatch")

    if detector == "A":
        calibration = str(payload.get("calibration_dataset", ""))
        if "E1 validation" not in calibration:
            raise ValueError(f"Detector A fit_{repeat:02d}: unexpected calibration source {calibration!r}")
        method_entries = {m: payload.get(m) for m in ("centroid", "nn")}
    else:
        calibration = str(payload.get("calibration_dataset", ""))
        if "E4 validation" not in calibration:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: unexpected calibration source {calibration!r}")
        if float(payload.get("calibration_eta", math.nan)) != 0.0:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: thresholds not calibrated at eta=0")
        method_entries = payload.get("methods", {})

    selected: dict[str, float] = {}
    for method in ("centroid", "nn"):
        entry = method_entries.get(method) if isinstance(method_entries, dict) else None
        if not isinstance(entry, dict):
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: missing {method} thresholds")
        for fpr_key in ("fpr_0.01", "fpr_0.05"):
            selected_key = f"{method}:{fpr_key}"
            item = entry.get(fpr_key)
            if not isinstance(item, dict) or "threshold" not in item:
                raise ValueError(f"Detector {detector} fit_{repeat:02d}: missing {selected_key}")
            threshold = float(item["threshold"])
            if not math.isfinite(threshold):
                raise ValueError(f"Detector {detector} fit_{repeat:02d}: non-finite {selected_key}")
            selected[selected_key] = threshold
    return selected


def _validate_run_config(
    run_config: dict[str, Any],
    *,
    detector_group: str,
    protocol_sha: str,
    addendum_sha: str,
    support_csv_sha: str,
    support_json_sha: str,
    expected_upstream: str,
    manifest_sha: str,
    weights_sha: str,
) -> None:
    if str(run_config.get("upstream_submodule_commit")) != expected_upstream:
        raise ValueError(f"{detector_group} run_config has unexpected ModelXRay submodule commit")
    if detector_group == "A":
        checks = {
            "e4_protocol_sha256": protocol_sha,
            "e4_execution_addendum_sha256": addendum_sha,
            "e4_support_selection_csv_sha256": support_csv_sha,
            "e4_support_selection_json_sha256": support_json_sha,
        }
    else:
        checks = {
            "protocol_sha256": protocol_sha,
            "execution_addendum_sha256": addendum_sha,
            "support_selection_csv_sha256": support_csv_sha,
            "support_selection_json_sha256": support_json_sha,
            "e4_source_manifest_sha256": manifest_sha,
            "e4_weights_sha256": weights_sha,
        }
    for key, expected in checks.items():
        if str(run_config.get(key)) != expected:
            raise ValueError(f"{detector_group} run_config {key} mismatch")
    if detector_group == "BC":
        test_access = run_config.get("test_access", {})
        if test_access.get("test_vectors_accessed") is not False:
            raise ValueError("B/C training run_config does not certify TEST-vector isolation")


def _validate_one_fit(
    fit_dir: Path,
    *,
    detector: str,
    repeat: int,
    run_config: dict[str, Any],
    source_manifest: pd.DataFrame,
) -> dict[str, Any]:
    required = A_REQUIRED_FILES if detector == "A" else BC_REQUIRED_FILES
    missing = [name for name in required if not (fit_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Detector {detector} fit_{repeat:02d} missing files: {', '.join(missing)}"
        )

    config = json.loads((fit_dir / "fit_config.json").read_text(encoding="utf-8"))
    thresholds = json.loads((fit_dir / "validation_thresholds.json").read_text(encoding="utf-8"))
    if str(config.get("detector")) != detector or int(config.get("repeat", -1)) != repeat:
        raise ValueError(f"Detector {detector} fit_{repeat:02d}: fit_config identity mismatch")

    expected_seed = (42 + 1000 * repeat + 23) if detector == "A" else (2026 + 1000 * repeat)
    fit_seed = int(config.get("fit_seed", -1))
    if fit_seed != expected_seed:
        raise ValueError(
            f"Detector {detector} fit_{repeat:02d}: fit_seed {fit_seed} != {expected_seed}"
        )
    if int(thresholds.get("fit_seed", -1)) != fit_seed:
        raise ValueError(f"Detector {detector} fit_{repeat:02d}: thresholds fit_seed mismatch")

    # The per-fit configuration must point to the exact run configuration used at training.
    for key in ("project_commit", "upstream_submodule_commit"):
        if str(config.get(key)) != str(run_config.get(key)):
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: {key} differs from run_config")

    artifact_hashes = config.get("artifact_sha256")
    if not isinstance(artifact_hashes, dict) or not artifact_hashes:
        raise ValueError(f"Detector {detector} fit_{repeat:02d}: missing artifact_sha256")
    verified_artifacts = []
    for name, expected in artifact_hashes.items():
        artifact_path = fit_dir / str(name)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Detector {detector} fit_{repeat:02d}: hashed artifact missing: {name}"
            )
        _require_hash(artifact_path, str(expected), f"Detector {detector} fit_{repeat:02d}/{name}")
        verified_artifacts.append(str(name))

    selected_thresholds = validate_threshold_payload(
        thresholds, detector=detector, repeat=repeat, fit_seed=fit_seed
    )

    support_manifest = pd.read_csv(fit_dir / "support_manifest.csv")
    if detector in {"B", "C"}:
        required_support_cols = {"row_index", "split", "label", "support_position", "training_eta"}
        if required_support_cols - set(support_manifest.columns):
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: malformed support_manifest.csv")
        if len(support_manifest) != 6 or set(support_manifest["split"].astype(str)) != {"train"}:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: support set is not six TRAIN examples")
        if support_manifest["label"].astype(int).tolist() != [0, 1, 0, 1, 0, 1]:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: support label order mismatch")
        if support_manifest["support_position"].astype(int).tolist() != [0, 0, 1, 1, 2, 2]:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: support-position order mismatch")
        support_rows = support_manifest["row_index"].astype(int).tolist()[::2]
        support_etas = support_manifest["training_eta"].astype(float).tolist()[::2]
        if len(set(support_rows)) != 3:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: duplicated support identity")
        source_lookup = source_manifest.set_index("row_index", verify_integrity=True)
        for support_record in support_manifest.iloc[::2].itertuples(index=False):
            source_record = source_lookup.loc[int(support_record.row_index)]
            if str(source_record["split"]) != "train":
                raise PermissionError(
                    f"Detector {detector} fit_{repeat:02d}: support row is not E4 TRAIN"
                )
            for field in ("model_id", "checkpoint_sha256", "source_pool"):
                if str(getattr(support_record, field)) != str(source_record[field]):
                    raise ValueError(
                        f"Detector {detector} fit_{repeat:02d}: support {field} mismatch"
                    )
        train_rows = source_manifest.loc[
            source_manifest["split"].astype(str) == "train", "row_index"
        ].to_numpy(dtype=np.int64)
        expected_rows = np.random.Generator(
            np.random.PCG64(2026 + repeat)
        ).choice(train_rows, size=3, replace=False).astype(int).tolist()
        if support_rows != expected_rows:
            raise ValueError(
                f"Detector {detector} fit_{repeat:02d}: support rows differ from frozen PCG64 selection"
            )
        config_rows = [int(x) for x in config.get("support_row_indices", [])]
        config_etas = [float(x) for x in config.get("support_training_etas", [])]
        if support_rows != config_rows or len(config_etas) != 3:
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: support config/manifest mismatch")
        if any(abs(a - b) > 1e-12 for a, b in zip(support_etas, config_etas)):
            raise ValueError(f"Detector {detector} fit_{repeat:02d}: support eta config mismatch")
        if detector == "B" and support_etas != [0.0, 0.0, 0.0]:
            raise ValueError(f"Detector B fit_{repeat:02d}: expected clean support only")
        if detector == "C":
            expected_etas = (
                np.random.Generator(np.random.PCG64(2026 + 10000 + repeat))
                .permutation(np.asarray([0.0, 0.0025, 0.005], dtype=np.float64))
                .astype(float).tolist()
            )
            if any(abs(a - b) > 1e-12 for a, b in zip(support_etas, expected_etas)):
                raise ValueError(
                    f"Detector C fit_{repeat:02d}: eta assignment differs from frozen PCG64 rule"
                )
    return {
        "detector": detector,
        "repeat": repeat,
        "fit_seed": fit_seed,
        "fit_dir": fit_dir.name,
        "artifact_count_verified": len(verified_artifacts),
        "artifact_names_verified": sorted(verified_artifacts),
        "thresholds": selected_thresholds,
        "support_row_indices": (
            support_rows if detector in {"B", "C"} else None
        ),
        "support_training_etas": (
            support_etas if detector in {"B", "C"} else None
        ),
    }


def run_preflight(
    *,
    e4_data_dir: Path = DEFAULT_E4_DATA_DIR,
    manifest_dir: Path = DEFAULT_E4_MANIFEST_DIR,
    detector_a_dir: Path = DEFAULT_A_RUN_DIR,
    detectors_bc_dir: Path = DEFAULT_BC_RUN_DIR,
) -> dict[str, Any]:
    data_dir = Path(e4_data_dir).expanduser().resolve(strict=True)
    manifests = Path(manifest_dir).expanduser().resolve(strict=True)
    a_dir = Path(detector_a_dir).expanduser().resolve(strict=True)
    bc_dir = Path(detectors_bc_dir).expanduser().resolve(strict=True)

    specs = verify_and_load_specs(manifests)
    protocol_path = manifests / "e4_protocol_final.json"
    addendum_path = manifests / "e4_execution_addendum_v1.json"
    support_csv = manifests / "e4_support_selection_v1.csv"
    support_json = manifests / "e4_support_selection_v1.json"
    protocol_sha = sha256_file(protocol_path)
    addendum_sha = sha256_file(addendum_path)
    support_csv_sha = sha256_file(support_csv)
    support_json_obj = json.loads(support_json.read_text(encoding="utf-8"))
    support_json_sha = sha256_file(support_json)

    weights_path = data_dir / "weights.npy"
    source_manifest_path = data_dir / "e4_source_manifest.csv"
    if not weights_path.is_file() or not source_manifest_path.is_file():
        raise FileNotFoundError("E4 weights.npy or e4_source_manifest.csv is missing")
    source_manifest_sha = _require_hash(
        source_manifest_path,
        specs.protocol["source_dataset"]["source_manifest_sha256"],
        "E4 source manifest",
    )
    weights_sha = _require_hash(
        weights_path,
        specs.protocol["source_dataset"]["weights_sha256"],
        "E4 weights.npy",
    )

    # mmap creation reads only the NPY header. No row is indexed in preflight.
    weights_meta = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights_meta.ndim != 2 or weights_meta.shape[1] != 2864 or weights_meta.dtype != np.float32:
        raise ValueError(f"Unexpected weights.npy metadata: {weights_meta.shape}/{weights_meta.dtype}")

    manifest = pd.read_csv(
        source_manifest_path,
        dtype={
            "model_id": str, "source_model_id": str, "source_pool": str,
            "checkpoint_sha256": str, "split": str,
        },
    )
    required_cols = {
        "row_index", "model_id", "source_model_id", "source_pool",
        "checkpoint_sha256", "checkpoint_relpath", "split",
    }
    missing_cols = required_cols - set(manifest.columns)
    if missing_cols:
        raise ValueError(f"E4 source manifest missing columns: {sorted(missing_cols)}")
    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(int)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)
    if len(manifest) != weights_meta.shape[0]:
        raise ValueError("E4 source manifest row count differs from weights.npy")
    if manifest["row_index"].tolist() != list(range(weights_meta.shape[0])):
        raise ValueError("E4 source manifest row_index is not contiguous")
    for col in ("model_id", "checkpoint_sha256"):
        if manifest[col].duplicated().any():
            raise ValueError(f"E4 source manifest contains duplicate {col}")
    if set(manifest["split"].astype(str)) != {"train", "val", "test"}:
        raise ValueError("E4 source manifest split labels differ from frozen protocol")
    expected = specs.protocol["source_dataset"]["split_sizes"]
    split_counts = {
        "train": int((manifest["split"] == "train").sum()),
        "val": int((manifest["split"] == "val").sum()),
        "test": int((manifest["split"] == "test").sum()),
    }
    if split_counts != {
        "train": int(expected["train"]),
        "val": int(expected["validation"]),
        "test": int(expected["test"]),
    }:
        raise ValueError(f"E4 source split counts differ from protocol: {split_counts}")
    if set(manifest["source_pool"].astype(str)) != {"fixed_seed", "random_seed"}:
        raise ValueError("Unexpected E4 source_pool labels")
    for row in manifest.loc[manifest["split"] == "test"].itertuples(index=False):
        for raw in (str(row.source_model_id), str(row.checkpoint_relpath)):
            candidate = Path(raw)
            if candidate.is_absolute() or ".." in candidate.parts or not raw.strip():
                raise ValueError(f"Unsafe or empty source checkpoint path at test row {row.row_index}")

    a_run_config = json.loads((a_dir / "run_config.json").read_text(encoding="utf-8"))
    bc_run_config = json.loads((bc_dir / "run_config.json").read_text(encoding="utf-8"))
    _validate_run_config(
        a_run_config, detector_group="A", protocol_sha=protocol_sha,
        addendum_sha=addendum_sha, support_csv_sha=support_csv_sha,
        support_json_sha=support_json_sha,
        expected_upstream=str(specs.protocol["upstream"]["commit"]),
        manifest_sha=source_manifest_sha, weights_sha=weights_sha,
    )
    _validate_run_config(
        bc_run_config, detector_group="BC", protocol_sha=protocol_sha,
        addendum_sha=addendum_sha, support_csv_sha=support_csv_sha,
        support_json_sha=support_json_sha,
        expected_upstream=str(specs.protocol["upstream"]["commit"]),
        manifest_sha=source_manifest_sha, weights_sha=weights_sha,
    )
    code_hashes = (
        (a_dir / "run_config.json", a_run_config, {
            "runner_sha256": PROJECT_ROOT / "scripts/e4/run_detector_a_xlsb.py",
        }),
        (bc_dir / "run_config.json", bc_run_config, {
            "runner_sha256": PROJECT_ROOT / "scripts/e4/run_detectors_bc_qim.py",
            "data_generator_sha256": PROJECT_ROOT / "scripts/e4/e4_bc_data_generator.py",
            "qim_embedding_sha256": PROJECT_ROOT / "scripts/e4/qim_embedding.py",
            "awgn_channel_sha256": PROJECT_ROOT / "scripts/e4/run_qim_awgn_pilot.py",
            "a_scoring_runner_sha256": PROJECT_ROOT / "scripts/e4/run_detector_a_xlsb.py",
        }),
    )
    for _config_path, cfg, mapping in code_hashes:
        for key, source_path in mapping.items():
            _require_hash(
                source_path, str(cfg.get(key, "")),
                f"{_config_path.parent.name}/{key}",
            )

    fits: list[dict[str, Any]] = []
    for repeat in range(N_REPEATS):
        fits.append(_validate_one_fit(
            a_dir / f"fit_{repeat:02d}", detector="A", repeat=repeat,
            run_config=a_run_config, source_manifest=manifest,
        ))
        for detector in ("B", "C"):
            fits.append(_validate_one_fit(
                bc_dir / f"detector_{detector}" / f"fit_{repeat:02d}",
                detector=detector, repeat=repeat, run_config=bc_run_config,
                source_manifest=manifest,
            ))

    paired: list[dict[str, Any]] = []
    for repeat in range(N_REPEATS):
        b = next(x for x in fits if x["detector"] == "B" and x["repeat"] == repeat)
        c = next(x for x in fits if x["detector"] == "C" and x["repeat"] == repeat)
        if b["fit_seed"] != c["fit_seed"] or b["support_row_indices"] != c["support_row_indices"]:
            raise ValueError(f"B/C paired fit mismatch at repeat={repeat}")
        paired.append({
            "repeat": repeat,
            "fit_seed": b["fit_seed"],
            "support_row_indices": b["support_row_indices"],
            "C_training_eta_assignment": c["support_training_etas"],
        })

    if str(a_run_config.get("project_commit")) == "unknown" or str(bc_run_config.get("project_commit")) == "unknown":
        raise ValueError("Training run configuration is missing a reproducible project commit")
    actual_upstream = git_value("-C", "external/ModelXRay", "rev-parse", "HEAD")
    expected_upstream = str(specs.protocol["upstream"]["commit"])
    if actual_upstream != expected_upstream:
        raise ValueError(
            f"Current ModelXRay submodule commit mismatch: {actual_upstream} != {expected_upstream}"
        )

    package_names = ("numpy", "pandas", "scikit-learn", "tensorflow", "torch")
    versions = {}
    for package in package_names:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"

    return {
        "preflight_id": "e4_test_evaluation_preflight_v1",
        "status": "ready_for_held_out_test_evaluation",
        "protocol_id": specs.protocol["protocol_id"],
        "addendum_id": specs.addendum["addendum_id"],
        "project_commit_at_preflight": git_value("rev-parse", "HEAD"),
        "upstream_submodule_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        "frozen_upstream_commit_expected": specs.protocol["upstream"]["commit"],
        "frozen_hashes_verified": {
            "protocol_sha256": protocol_sha,
            "execution_addendum_sha256": addendum_sha,
            "support_selection_csv_sha256": support_csv_sha,
            "support_selection_json_sha256": support_json_sha,
            "source_manifest_sha256": source_manifest_sha,
            "weights_file_sha256": weights_sha,
        },
        "array_metadata": {
            "shape": list(weights_meta.shape),
            "dtype": str(weights_meta.dtype),
            "rows_indexed": 0,
            "test_weight_vectors_loaded": 0,
        },
        "split_counts": split_counts,
        "detector_fits_verified": {
            "A": 10, "B": 10, "C": 10, "total": len(fits),
        },
        "fits": fits,
        "paired_B_C_fits": paired,
        "run_config_project_commits": {
            "A": a_run_config.get("project_commit"),
            "B_C": bc_run_config.get("project_commit"),
        },
        "package_versions": versions,
        "test_threshold_policy": (
            "Use the per-fit thresholds calibrated on A's E1 validation and B/C's "
            "E4 clean validation (eta=0); strict score > threshold; no TEST recalibration."
        ),
        "test_vectors_accessed": False,
        "eligible_to_open_test_split": True,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e4-data-dir", type=Path, default=DEFAULT_E4_DATA_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_E4_MANIFEST_DIR)
    parser.add_argument("--detector-a-dir", type=Path, default=DEFAULT_A_RUN_DIR)
    parser.add_argument("--detectors-bc-dir", type=Path, default=DEFAULT_BC_RUN_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    report = run_preflight(
        e4_data_dir=args.e4_data_dir,
        manifest_dir=args.manifest_dir,
        detector_a_dir=args.detector_a_dir,
        detectors_bc_dir=args.detectors_bc_dir,
    )
    report_path = args.report.expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    report_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    print(f"\nPreflight report written to: {report_path}")
    print("No TEST weight vectors were indexed or loaded.")


if __name__ == "__main__":
    main()
