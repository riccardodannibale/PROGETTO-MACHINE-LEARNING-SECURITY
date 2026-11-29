#!/usr/bin/env python3
"""Strict preflight for E4 Detector A/B/C official training.

Verifies the frozen protocol, exact source dataset hashes, all 30 support
selections, the pinned ModelXRay submodule, the training environment, and
fresh output directories. It loads only E4 TRAIN/VALIDATION vectors through
the guarded loader and explicitly verifies that TEST access is blocked.
No detector training or test evaluation is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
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
    load_verified_e4_non_test_pool,
    verify_and_load_specs,
    verify_bc_fit_support_plan,
)
from scripts.e4.run_detector_a_xlsb import (  # noqa: E402
    DEFAULT_E1_SPLIT_DIR,
    DEFAULT_E1_WEIGHTS,
    DEFAULT_OUT_DIR as DEFAULT_A_OUT_DIR,
    verify_and_load_e1_splits,
    verify_detector_a_support_manifest,
)

DEFAULT_BC_OUT_DIR = Path.home() / "mlsec-local/runs/e4/detectors_bc_qim_v1"
DEFAULT_REPORT = Path.home() / "mlsec-local/runs/e4/detector_training_preflight_v1.json"
EXPECTED_BRANCH = "phase2/riccardo-awgn-replication"
EXPECTED_ENV = {
    "numpy": "1.26.4",
    "pandas": "2.2.2",
    "tensorflow": "2.15.1",
    "scikit-learn": "1.5.1",
    "keras": "2.15.0",
    "torch": "2.4.0",
}
EXPECTED_PYTHON = "3.11.17"
EXPECTED_SUPPORT_CSV_SHA256 = "0f5d374fb2c1096b446f8be4de1099e6482156a9e6bb72753a8f85ea286e694e"
EXPECTED_SUPPORT_JSON_SHA256 = "0ba8a6ea600b48a46fdb2ec0cdb6c12cc33d1b297c6431e3a8270425d2046189"


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
    ).strip()


def package_version(name: str) -> str:
    try:
        # Ignore local build suffixes such as torch's "+cpu".
        return importlib.metadata.version(name).split("+", 1)[0]
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Required package is not installed: {name}") from exc


def count_existing_fits(*roots: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for root in roots:
        root = root.expanduser()
        entries: list[str] = []
        if root.exists():
            if (root / "run_config.json").is_file():
                entries.append("run_config.json")
            if (root / "detector_a_validation_summary.csv").is_file():
                entries.append("detector_a_validation_summary.csv")
            if (root / "detectors_bc_validation_summary.csv").is_file():
                entries.append("detectors_bc_validation_summary.csv")
            if root.name == "detector_a_xlsb_x23_v1":
                entries.extend(
                    p.name for p in sorted(root.glob("fit_*")) if p.is_dir()
                )
            else:
                for detector in ("B", "C"):
                    entries.extend(
                        f"{detector}/{p.name}"
                        for p in sorted((root / f"detector_{detector}").glob("fit_*"))
                        if p.is_dir()
                    )
        found[str(root)] = entries
    return found


def run_preflight(
    *,
    e1_weights: Path = DEFAULT_E1_WEIGHTS,
    e1_split_dir: Path = DEFAULT_E1_SPLIT_DIR,
    e4_data_dir: Path = DEFAULT_E4_DATA_DIR,
    manifest_dir: Path = DEFAULT_E4_MANIFEST_DIR,
    a_out_dir: Path = DEFAULT_A_OUT_DIR,
    bc_out_dir: Path = DEFAULT_BC_OUT_DIR,
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    evidence: dict[str, Any] = {}

    # Project identity, clean source tree and pinned upstream dependency.
    branch = git("branch", "--show-current")
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain")
    checks["expected_project_branch"] = branch == EXPECTED_BRANCH
    checks["clean_project_worktree"] = not bool(dirty)
    if dirty:
        raise RuntimeError(
            "Project worktree is dirty. Commit or discard changes before preflight:\n"
            + dirty
        )
    if branch != EXPECTED_BRANCH:
        raise RuntimeError(
            f"Expected branch {EXPECTED_BRANCH!r}, currently on {branch!r}"
        )

    manifest_dir = manifest_dir.expanduser().resolve(strict=True)
    support_csv_sha = hashlib.sha256(
        (manifest_dir / "e4_support_selection_v1.csv").read_bytes()
    ).hexdigest()
    support_json_sha = hashlib.sha256(
        (manifest_dir / "e4_support_selection_v1.json").read_bytes()
    ).hexdigest()
    if support_csv_sha != EXPECTED_SUPPORT_CSV_SHA256:
        raise RuntimeError(
            f"Frozen support CSV SHA-256 mismatch: {support_csv_sha}"
        )
    if support_json_sha != EXPECTED_SUPPORT_JSON_SHA256:
        raise RuntimeError(
            f"Frozen support JSON SHA-256 mismatch: {support_json_sha}"
        )

    specs = verify_and_load_specs(manifest_dir)
    expected_upstream = str(specs.protocol["upstream"]["commit"])
    upstream = git("-C", "external/ModelXRay", "rev-parse", "HEAD")
    checks["pinned_upstream_commit"] = upstream == expected_upstream
    if upstream != expected_upstream:
        raise RuntimeError(
            f"ModelXRay submodule commit mismatch: {upstream} != {expected_upstream}"
        )

    submodule_status = git("submodule", "status", "--", "external/ModelXRay")
    if submodule_status.startswith(("-", "+", "U")):
        raise RuntimeError(f"ModelXRay submodule is not clean/pinned: {submodule_status}")

    # Environment: this is the canonical Ubuntu CPU training environment.
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "tensorflow": package_version("tensorflow"),
        "scikit-learn": package_version("scikit-learn"),
        "keras": package_version("keras"),
        "torch": package_version("torch"),
    }
    version_checks = {
        name: versions[name] == expected
        for name, expected in EXPECTED_ENV.items()
    }
    version_checks["python"] = versions["python"] == EXPECTED_PYTHON
    checks["pinned_python_and_packages"] = all(version_checks.values())
    os_release = platform.freedesktop_os_release()
    system = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "distribution_id": os_release.get("ID", "unknown"),
        "distribution_version": os_release.get("VERSION_ID", "unknown"),
    }
    checks["ubuntu_linux_x86_64"] = (
        system["system"] == "Linux"
        and system["machine"] == "x86_64"
        and system["distribution_id"].lower() == "ubuntu"
    )
    import tensorflow as tf
    gpu_devices = [device.name for device in tf.config.list_physical_devices("GPU")]
    checks["tensorflow_cpu_only"] = not gpu_devices
    if gpu_devices:
        raise RuntimeError(
            "Canonical E4 training is CPU-only, but TensorFlow sees GPU devices: "
            f"{gpu_devices}"
        )
    if not checks["pinned_python_and_packages"]:
        raise RuntimeError(
            "Environment version mismatch. Expected exact versions "
            f"{EXPECTED_ENV} and Python {EXPECTED_PYTHON}; got {versions}"
        )
    if not checks["ubuntu_linux_x86_64"]:
        raise RuntimeError(f"Canonical training host must be Linux x86_64, got {system}")

    if os.environ.get("MODELXRAY_PAYLOAD_FILE"):
        raise RuntimeError(
            "MODELXRAY_PAYLOAD_FILE is set; unset it. Only inert synthetic payloads are allowed."
        )

    # E1 baseline source: verify full D1 weights and E1 split hashes; no E1 TEST
    # weight vectors are indexed by these metadata/manifest checks.
    e1_weights = e1_weights.expanduser().resolve(strict=True)
    e1_protocol, e1_splits = verify_and_load_e1_splits(
        e1_split_dir.expanduser().resolve(strict=True),
        e1_weights,
    )
    e1_checkpoint_manifest = e1_weights.parent / "checkpoint_manifest.csv"
    if not e1_checkpoint_manifest.is_file():
        raise FileNotFoundError(
            f"E1 checkpoint manifest not found: {e1_checkpoint_manifest}"
        )
    e1_checkpoint_manifest_sha = hashlib.sha256(
        e1_checkpoint_manifest.read_bytes()
    ).hexdigest()
    if e1_checkpoint_manifest_sha != e1_protocol["checkpoint_manifest_sha256"]:
        raise RuntimeError(
            "E1 checkpoint_manifest.csv SHA-256 differs from E1 protocol"
        )
    support_a = verify_detector_a_support_manifest(
        manifest_dir.expanduser().resolve(strict=True),
        e1_splits["train"],
        n_repeats=N_REPEATS,
    )

    # E4 source: hash-check the complete file, but index/copy only TRAIN and VAL
    # vectors through the guarded loader. The TEST vectors remain inaccessible.
    pool = load_verified_e4_non_test_pool(
        e4_data_dir.expanduser().resolve(strict=True),
        specs=specs,
        verify_hashes=True,
    )

    support_all = specs.support_selection
    counts = {
        detector: int((support_all["detector"] == detector).sum())
        for detector in ("A", "B", "C")
    }
    if counts != {"A": 30, "B": 30, "C": 30}:
        raise RuntimeError(f"Unexpected support selection row counts: {counts}")
    checks["all_30_support_selections_present"] = True

    for detector in ("B", "C"):
        for repeat in range(N_REPEATS):
            verify_bc_fit_support_plan(
                specs, pool, detector=detector, repeat=repeat
            )
    checks["B_C_support_ids_seeds_and_etas_verified"] = True
    checks["A_support_ids_and_seeds_verified"] = len(support_a) == 30

    split_counts = {
        "train": int(pool.train_row_indices.size),
        "validation": int(pool.val_row_indices.size),
        "test_excluded": int(len(pool.test_row_indices_excluded)),
    }
    expected_split_counts = {
        "train": 3583,
        "validation": 767,
        "test_excluded": 769,
    }
    if split_counts != expected_split_counts:
        raise RuntimeError(
            f"E4 split sizes mismatch: {split_counts} != {expected_split_counts}"
        )

    if pool.test_row_indices_excluded:
        probe_test_row = int(pool.test_row_indices_excluded[0])
        try:
            pool.get_weights(probe_test_row, expected_split="test")
        except PermissionError:
            test_blocked = True
        else:
            test_blocked = False
    else:
        test_blocked = False
    checks["E4_test_vector_access_blocked"] = test_blocked
    if not test_blocked:
        raise RuntimeError("The E4 TEST access guard did not block a test row")

    # Official training outputs must be fresh. Synthetic unit-test outputs are
    # created in temporary directories and are not found here.
    existing_fits = count_existing_fits(a_out_dir, bc_out_dir)
    no_existing_fits = not any(existing_fits.values())
    checks["no_existing_official_fit_directories"] = no_existing_fits
    if not no_existing_fits:
        raise RuntimeError(
            "Official fit directories already exist; do not overwrite. "
            f"Inspect them explicitly: {existing_fits}"
        )

    # The B/C runner independently enforces the same worktree and submodule
    # checks before saving its run_config and beginning its first fit.
    evidence = {
        "preflight_id": "e4_detector_training_preflight_v1",
        "project": {
            "branch": branch,
            "commit": commit,
            "worktree_clean": True,
            "upstream_submodule_commit": upstream,
            "upstream_submodule_status": submodule_status,
        },
        "environment": {
            **system,
            "python": versions["python"],
            "packages": {k: v for k, v in versions.items() if k != "python"},
            "expected_versions": {
                **EXPECTED_ENV,
                "python": EXPECTED_PYTHON,
            },
        },
        "code_sha256": {
            "detector_a_runner": hashlib.sha256(
                (PROJECT_ROOT / "scripts/e4/run_detector_a_xlsb.py").read_bytes()
            ).hexdigest(),
            "detectors_bc_runner": hashlib.sha256(
                (PROJECT_ROOT / "scripts/e4/run_detectors_bc_qim.py").read_bytes()
            ).hexdigest(),
            "bc_data_generator": hashlib.sha256(
                (PROJECT_ROOT / "scripts/e4/e4_bc_data_generator.py").read_bytes()
            ).hexdigest(),
            "qim_embedding": hashlib.sha256(
                (PROJECT_ROOT / "scripts/e4/qim_embedding.py").read_bytes()
            ).hexdigest(),
            "awgn_channel": hashlib.sha256(
                (PROJECT_ROOT / "scripts/e4/run_qim_awgn_pilot.py").read_bytes()
            ).hexdigest(),
            "preflight": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        },
        "sources": {
            "e1_protocol_id": e1_protocol["protocol_id"],
            "e1_weights_sha256": e1_protocol["weights_sha256"],
            "e1_splits_sha256": e1_protocol["splits_sha256"],
            "e1_checkpoint_manifest_sha256": e1_checkpoint_manifest_sha,
            "e4_protocol_id": specs.protocol["protocol_id"],
            "e4_protocol_sha256": hashlib.sha256(
                (manifest_dir.expanduser().resolve() / "e4_protocol_final.json").read_bytes()
            ).hexdigest(),
            "e4_execution_addendum_sha256": hashlib.sha256(
                (manifest_dir.expanduser().resolve() / "e4_execution_addendum_v1.json").read_bytes()
            ).hexdigest(),
            "e4_weights_sha256": pool.weights_sha256,
            "e4_source_manifest_sha256": pool.manifest_sha256,
            "e4_support_selection_csv_sha256": support_csv_sha,
            "e4_support_selection_json_sha256": support_json_sha,
            "split_counts": split_counts,
            "support_selection_rows": counts,
        },
        "outputs": {
            "detector_a": str(a_out_dir.expanduser()),
            "detectors_bc": str(bc_out_dir.expanduser()),
            "existing_fit_directories": existing_fits,
        },
        "checks": checks,
        "official_training_started": False,
        "e4_test_vectors_accessed": False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"One or more preflight checks failed: {checks}")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-weights", type=Path, default=DEFAULT_E1_WEIGHTS)
    parser.add_argument("--e1-split-dir", type=Path, default=DEFAULT_E1_SPLIT_DIR)
    parser.add_argument("--e4-data-dir", type=Path, default=DEFAULT_E4_DATA_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_E4_MANIFEST_DIR)
    parser.add_argument("--a-out-dir", type=Path, default=DEFAULT_A_OUT_DIR)
    parser.add_argument("--bc-out-dir", type=Path, default=DEFAULT_BC_OUT_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report = run_preflight(
        e1_weights=args.e1_weights,
        e1_split_dir=args.e1_split_dir,
        e4_data_dir=args.e4_data_dir,
        manifest_dir=args.manifest_dir,
        a_out_dir=args.a_out_dir,
        bc_out_dir=args.bc_out_dir,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out_path = args.output_json.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(rendered, flush=True)
    print(f"Preflight report saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
