#!/usr/bin/env python3
"""Create deterministic few-shot support selections for E4 detectors A, B and C.

Reads only protocol and split manifests. Does not load checkpoint weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "manifests/e4"
E4_DATA = Path.home() / "mlsec-local/derived/e4_qim/dataset_v1"

ADDENDUM_PATH = MANIFESTS / "e4_execution_addendum_v1.json"
E4_PROTOCOL_PATH = MANIFESTS / "e4_protocol_final.json"
E1_PROTOCOL_PATH = ROOT / "manifests/e1_uniform_v1/protocol.json"
E4_SOURCE_PATH = E4_DATA / "e4_source_manifest.csv"
E1_SPLITS_PATH = ROOT / "manifests/e1_uniform_v1/splits.csv"

OUTPUT_CSV = MANIFESTS / "e4_support_selection_v1.csv"
OUTPUT_JSON = MANIFESTS / "e4_support_selection_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def read_split_manifest(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} manifest not found: {path}")

    frame = pd.read_csv(
        path,
        dtype={"model_id": str, "checkpoint_sha256": str},
    )
    required = {"row_index", "model_id", "checkpoint_sha256", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")

    frame["row_index"] = pd.to_numeric(
        frame["row_index"], errors="raise"
    ).astype(np.int64)
    frame["split"] = frame["split"].astype(str)

    if frame["row_index"].duplicated().any():
        raise ValueError(f"{label}: duplicate row_index")
    if frame["model_id"].duplicated().any():
        raise ValueError(f"{label}: duplicate model_id")
    if frame["checkpoint_sha256"].duplicated().any():
        raise ValueError(f"{label}: duplicate checkpoint_sha256")
    if not set(frame["split"]).issubset({"train", "val", "test"}):
        raise ValueError(f"{label}: unexpected split labels")

    return frame.sort_values("row_index").reset_index(drop=True)


def choose_support(train_rows: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    selected = rng.choice(train_rows, size=3, replace=False)
    return selected.astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--e4-data-dir",
        type=Path,
        default=E4_DATA,
        help="Directory containing e4_source_manifest.csv",
    )
    args = parser.parse_args()

    e4_source_path = args.e4_data_dir.expanduser().resolve() / "e4_source_manifest.csv"

    for path in (
        ADDENDUM_PATH,
        E4_PROTOCOL_PATH,
        E1_PROTOCOL_PATH,
        E1_SPLITS_PATH,
        e4_source_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    addendum = json.loads(ADDENDUM_PATH.read_text(encoding="utf-8"))
    e4_protocol = json.loads(E4_PROTOCOL_PATH.read_text(encoding="utf-8"))
    e1_protocol = json.loads(E1_PROTOCOL_PATH.read_text(encoding="utf-8"))

    if addendum["status"] != "frozen_before_detector_training":
        raise ValueError("Execution addendum is not frozen")
    if addendum["parent_protocol_id"] != e4_protocol["protocol_id"]:
        raise ValueError("Addendum parent protocol ID mismatch")

    # Verify the exact frozen input manifests before sampling.
    e4_manifest_hash = sha256(e4_source_path)
    e1_splits_hash = sha256(E1_SPLITS_PATH)
    if e4_manifest_hash != e4_protocol["source_dataset"]["source_manifest_sha256"]:
        raise ValueError("E4 source manifest SHA256 differs from frozen protocol")
    if e1_splits_hash != e1_protocol["splits_sha256"]:
        raise ValueError("E1 splits SHA256 differs from frozen protocol")

    e4 = read_split_manifest(e4_source_path, "E4")
    e1 = read_split_manifest(E1_SPLITS_PATH, "E1")
    e4_train = e4.loc[e4["split"] == "train"].copy()
    e1_train = e1.loc[e1["split"] == "train"].copy()

    expected_e4_train = e4_protocol["source_dataset"]["split_sizes"]["train"]
    expected_e1_train = e1_protocol["partition_sizes"]["train"]
    if len(e4_train) != expected_e4_train:
        raise ValueError(f"E4 TRAIN count mismatch: {len(e4_train)}")
    if len(e1_train) != expected_e1_train:
        raise ValueError(f"E1 TRAIN count mismatch: {len(e1_train)}")

    e4_train_rows = e4_train["row_index"].to_numpy(dtype=np.int64)
    e1_train_rows = e1_train["row_index"].to_numpy(dtype=np.int64)

    e4_lookup = e4.set_index("row_index", verify_integrity=True)
    e1_lookup = e1.set_index("row_index", verify_integrity=True)

    records: list[dict] = []

    def append_fit(
        detector: str,
        repeat: int,
        selected_rows: np.ndarray,
        fit_seed: int,
        eta_values: list[float] | None,
    ) -> None:
        lookup = e1_lookup if detector == "A" else e4_lookup
        for position, row_index in enumerate(selected_rows):
            row_index = int(row_index)
            source = lookup.loc[row_index]
            if source["split"] != "train":
                raise AssertionError(
                    f"{detector} selected non-TRAIN row {row_index}"
                )
            records.append({
                "detector": detector,
                "repeat": repeat,
                "fit_seed": fit_seed,
                "support_position": position,
                "row_index": row_index,
                "model_id": str(source["model_id"]),
                "checkpoint_sha256": str(source["checkpoint_sha256"]),
                "source_pool": (
                    str(source["source_pool"]) if detector != "A" else "E1"
                ),
                "split": str(source["split"]),
                "training_eta": (
                    "" if eta_values is None else float(eta_values[position])
                ),
            })

    for repeat in range(10):
        # A: reproduce the E1 few-shot identity sampling for X=23.
        a_rows = choose_support(e1_train_rows, seed=42 + repeat)
        append_fit(
            "A",
            repeat,
            a_rows,
            fit_seed=42 + 1000 * repeat + 23,
            eta_values=None,
        )

        # B and C share exactly the same E4 support identities and fit seed.
        bc_rows = choose_support(e4_train_rows, seed=2026 + repeat)
        fit_seed = 2026 + 1000 * repeat
        append_fit("B", repeat, bc_rows, fit_seed, [0.0, 0.0, 0.0])

        eta_rng = np.random.Generator(np.random.PCG64(2026 + 10000 + repeat))
        c_etas = eta_rng.permutation(
            np.asarray([0.0, 0.0025, 0.005], dtype=np.float64)
        )
        append_fit("C", repeat, bc_rows, fit_seed, c_etas.tolist())

    selection = pd.DataFrame(records).sort_values(
        ["detector", "repeat", "support_position"]
    ).reset_index(drop=True)

    # Structural and paired-design checks.
    if len(selection) != 90:
        raise AssertionError(f"Expected 90 rows, got {len(selection)}")
    if selection.groupby(["detector", "repeat"]).size().ne(3).any():
        raise AssertionError("Every detector fit must have exactly 3 support rows")
    if selection.groupby(["detector", "repeat"])["row_index"].nunique().ne(3).any():
        raise AssertionError("Support identities must be unique within each fit")
    if not (selection["split"] == "train").all():
        raise AssertionError("A non-TRAIN identity entered the support manifest")

    for repeat in range(10):
        b = selection.query("detector == 'B' and repeat == @repeat")
        c = selection.query("detector == 'C' and repeat == @repeat")
        if b["row_index"].tolist() != c["row_index"].tolist():
            raise AssertionError(f"B/C support mismatch in repeat {repeat}")
        if b["fit_seed"].tolist() != c["fit_seed"].tolist():
            raise AssertionError(f"B/C fit seed mismatch in repeat {repeat}")
        if sorted(c["training_eta"].astype(float).tolist()) != [0.0, 0.0025, 0.005]:
            raise AssertionError(f"C eta assignment mismatch in repeat {repeat}")

    csv_text = selection.to_csv(index=False, lineterminator="\n")
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.write_text(csv_text, encoding="utf-8", newline="")

    config = {
        "manifest_id": "e4_support_selection_v1",
        "parent_protocol_id": addendum["addendum_id"],
        "n_rows": int(len(selection)),
        "fits_per_detector": 10,
        "support_identities_per_fit": 3,
        "detectors": ["A", "B", "C"],
        "selection_rng": "numpy.random.Generator(PCG64)",
        "selection_rules": {
            "A": "PCG64 seed 42+repeat; 3 from E1 TRAIN",
            "B_C": "PCG64 seed 2026+repeat; 3 from E4 TRAIN",
            "C_eta": "PCG64 seed 2026+10000+repeat; permutation of [0,0.0025,0.005]",
            "B_C_fit_seed": "2026+1000*repeat",
            "A_fit_seed": "42+1000*repeat+23",
        },
        "input_sha256": {
            "execution_addendum": sha256(ADDENDUM_PATH),
            "e4_source_manifest": e4_manifest_hash,
            "e1_splits": e1_splits_hash,
        },
        "generator": {
            "path": str(Path(__file__).relative_to(ROOT)),
            "sha256": sha256(Path(__file__).resolve()),
        },
        "generation_project_commit": git_value("rev-parse", "HEAD"),
        "upstream_submodule_commit": git_value(
            "-C", "external/ModelXRay", "rev-parse", "HEAD"
        ),
        "selection_csv_sha256": sha256(OUTPUT_CSV),
        "test_weight_vectors_loaded": False,
        "detector_training_started": False,
    }
    OUTPUT_JSON.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("SUPPORT SELECTION MANIFEST: OK")
    print(selection.groupby("detector").size().to_string())
    print(f"E4 TRAIN identities: {len(e4_train)}")
    print(f"E1 TRAIN identities: {len(e1_train)}")
    print(f"CSV SHA256: {sha256(OUTPUT_CSV)}")
    print(f"Generator SHA256: {config['generator']['sha256']}")
    print(f"Generation commit: {config['generation_project_commit']}")
    print(f"Created: {OUTPUT_CSV}")
    print(f"Created: {OUTPUT_JSON}")
    print("No checkpoint weight vectors loaded; no detector training started.")


if __name__ == "__main__":
    main()
