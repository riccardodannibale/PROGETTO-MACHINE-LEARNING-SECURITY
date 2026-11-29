#!/usr/bin/env python3
"""Deterministic support and validation dataset generator for E4 Detectors B and C."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "ModelXRay"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

from scripts.e4.qim_embedding import (  # noqa: E402
    ALGORITHM_ID as QIM_ALGORITHM_ID,
    embed_qim,
    generate_inert_payload,
)
from scripts.e4.run_qim_awgn_pilot import (  # noqa: E402
    CHANNEL_MODEL_ID,
    apply_awgn,
    sample_awgn,
)

DEFAULT_E4_DATA_DIR = Path.home() / "mlsec-local/derived/e4_qim/dataset_v1"
DEFAULT_E4_MANIFEST_DIR = PROJECT_ROOT / "manifests/e4"

EXPECTED_N_WEIGHTS = 2864
EXPECTED_IMSIZE = 100
N_REPEATS = 10
SUPPORT_IDENTITIES_PER_FIT = 3
EXAMPLES_PER_FIT = 6

QIM_MASTER_SEED = 2026
QIM_KEY_REPEAT = 0
QIM_N_BITS = 16
QIM_REPETITIONS = 8
QIM_GAMMA = 0.05
EXPECTED_REFERENCE_RMS = 0.17732535733442825
EXPECTED_DELTA_ABSOLUTE = 0.008866267866721412

SUPPORT_SELECTION_SEED = 2026
C_ETA_SEED_OFFSET = 10000
C_TRAINING_ETAS = (0.0, 0.0025, 0.005)
B_TRAINING_ETAS = (0.0, 0.0, 0.0)
VALIDATION_ETAS = (0.0, 0.005)
VALIDATION_NOISE_REPEAT = 100
TEST_NOISE_REPEAT = 200

GFConverter = Callable[[np.ndarray], np.ndarray]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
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


def upstream_gf_converter(imsize: int = EXPECTED_IMSIZE) -> GFConverter:
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack

    def _convert(weights_2d: np.ndarray) -> np.ndarray:
        arr = np.asarray(weights_2d, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != EXPECTED_N_WEIGHTS:
            raise ValueError(f"Expected (N, {EXPECTED_N_WEIGHTS}) float32, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Input weight matrix to GF converter contains non-finite values")
        imgs = img_pp_xlsb_attack(arr.copy(), imsize=imsize, x=0, payload_filepath=None)
        imgs_f32 = np.asarray(imgs, dtype=np.float32)
        if imgs_f32.shape != (arr.shape[0], imsize, imsize):
            raise ValueError(f"Unexpected GF output shape {imgs_f32.shape}")
        if not np.isfinite(imgs_f32).all():
            raise FloatingPointError("GF converter produced non-finite values")
        return imgs_f32

    return _convert


@dataclass(frozen=True)
class E4FrozenSpecs:
    protocol: dict[str, Any]
    addendum: dict[str, Any]
    support_selection: pd.DataFrame
    support_meta: dict[str, Any]
    reference_rms: float
    delta_absolute: float


@dataclass
class E4NonTestPool:
    manifest: pd.DataFrame
    _weights_by_row: dict[int, np.ndarray]
    _split_by_row: dict[int, str]
    _meta_by_row: dict[int, dict[str, Any]]
    train_row_indices: np.ndarray
    val_row_indices: np.ndarray
    test_row_indices_excluded: tuple[int, ...]
    weights_sha256: str
    manifest_sha256: str

    def get_weights(self, row_index: int, *, expected_split: str) -> np.ndarray:
        idx = int(row_index)
        if expected_split not in {"train", "val"}:
            raise PermissionError(f"Access to split {expected_split!r} is strictly prohibited")
        split = self._split_by_row.get(idx)
        if split is None:
            if idx in self.test_row_indices_excluded:
                raise PermissionError(f"Blocked access to E4 TEST checkpoint row_index={idx}")
            raise KeyError(f"Unknown E4 row_index={idx}")
        if split == "test":
            raise PermissionError(f"Blocked access to E4 TEST checkpoint row_index={idx}")
        if split != expected_split:
            raise ValueError(f"Split mismatch at row_index={idx}: expected {expected_split!r}, got {split!r}")
        return self._weights_by_row[idx].copy()

    def get_metadata(self, row_index: int) -> dict[str, Any]:
        idx = int(row_index)
        if idx in self.test_row_indices_excluded or self._split_by_row.get(idx) == "test":
            raise PermissionError(f"Blocked metadata access to E4 TEST checkpoint row_index={idx}")
        if idx not in self._meta_by_row:
            raise KeyError(f"Unknown E4 row_index={idx}")
        return dict(self._meta_by_row[idx])


@dataclass(frozen=True)
class SupportFitDataset:
    detector: str
    repeat: int
    fit_seed: int
    images: np.ndarray
    labels: np.ndarray
    records: list[dict[str, Any]]
    noise_sha256_by_position: list[str]
    images_sha256: str


@dataclass(frozen=True)
class ValidationSplitDataset:
    eta: float
    sigma: float
    noise_repeat: int
    images: np.ndarray
    labels: np.ndarray
    records: list[dict[str, Any]]
    images_sha256: str


def verify_and_load_specs(manifest_dir: Path = DEFAULT_E4_MANIFEST_DIR) -> E4FrozenSpecs:
    manifest_dir = manifest_dir.expanduser().resolve()
    protocol_path = manifest_dir / "e4_protocol_final.json"
    addendum_path = manifest_dir / "e4_execution_addendum_v1.json"
    support_csv_path = manifest_dir / "e4_support_selection_v1.csv"
    support_json_path = manifest_dir / "e4_support_selection_v1.json"

    for path in (protocol_path, addendum_path, support_csv_path, support_json_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required frozen manifest: {path}")

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    addendum = json.loads(addendum_path.read_text(encoding="utf-8"))
    support_meta = json.loads(support_json_path.read_text(encoding="utf-8"))

    if protocol.get("status") != "frozen_before_detector_training":
        raise ValueError("e4_protocol_final.json is not frozen")
    if addendum.get("status") != "frozen_before_detector_training":
        raise ValueError("e4_execution_addendum_v1.json is not frozen")
    if addendum.get("parent_protocol_id") != protocol.get("protocol_id"):
        raise ValueError("Addendum parent_protocol_id mismatch")
    if sha256_file(support_csv_path) != support_meta.get("selection_csv_sha256"):
        raise ValueError("e4_support_selection_v1.csv SHA-256 mismatch")

    qim_cfg = protocol["qim"]
    if qim_cfg["algorithm_id"] != QIM_ALGORITHM_ID:
        raise ValueError(f"Unexpected QIM algorithm_id: {qim_cfg['algorithm_id']}")
    if int(qim_cfg["master_seed"]) != QIM_MASTER_SEED or int(qim_cfg["repeat"]) != QIM_KEY_REPEAT:
        raise ValueError("QIM master_seed/repeat mismatch")
    if int(qim_cfg["n_bits"]) != QIM_N_BITS or int(qim_cfg["repetitions"]) != QIM_REPETITIONS:
        raise ValueError("QIM n_bits/repetitions mismatch")
    if not math.isclose(float(qim_cfg["gamma"]), QIM_GAMMA, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("QIM gamma mismatch")

    ref_rms = float(qim_cfg["reference_rms"])
    delta_abs = float(qim_cfg["delta_absolute"])
    if not math.isclose(ref_rms, EXPECTED_REFERENCE_RMS, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"reference_rms mismatch: {ref_rms}")
    if not math.isclose(delta_abs, EXPECTED_DELTA_ABSOLUTE, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"delta_absolute mismatch: {delta_abs}")
    if not math.isclose(delta_abs, QIM_GAMMA * ref_rms, rel_tol=1e-14, abs_tol=1e-15):
        raise ValueError("delta_absolute != gamma * reference_rms")

    support_df = pd.read_csv(
        support_csv_path,
        dtype={
            "detector": str,
            "model_id": str,
            "checkpoint_sha256": str,
            "source_pool": str,
            "split": str,
        },
    )
    for col in ("repeat", "fit_seed", "support_position", "row_index"):
        support_df[col] = pd.to_numeric(support_df[col], errors="raise").astype(int)

    bc_df = support_df.loc[support_df["detector"].isin(["B", "C"])].copy()
    if len(bc_df) != 2 * N_REPEATS * SUPPORT_IDENTITIES_PER_FIT:
        raise ValueError(f"Expected 60 B/C support rows, got {len(bc_df)}")
    if not (bc_df["split"] == "train").all():
        raise PermissionError("Support selection manifest contains non-train rows for B/C")

    return E4FrozenSpecs(
        protocol=protocol,
        addendum=addendum,
        support_selection=support_df.sort_values(
            ["detector", "repeat", "support_position"]
        ).reset_index(drop=True),
        support_meta=support_meta,
        reference_rms=ref_rms,
        delta_absolute=delta_abs,
    )


def load_verified_e4_non_test_pool(
    data_dir: Path = DEFAULT_E4_DATA_DIR,
    specs: E4FrozenSpecs | None = None,
    *,
    verify_hashes: bool = True,
) -> E4NonTestPool:
    data_dir = data_dir.expanduser().resolve()
    weights_path = data_dir / "weights.npy"
    manifest_path = data_dir / "e4_source_manifest.csv"
    if not weights_path.is_file():
        raise FileNotFoundError(f"E4 weights not found: {weights_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"E4 source manifest not found: {manifest_path}")

    manifest_hash = sha256_file(manifest_path)
    weights_hash = sha256_file(weights_path) if verify_hashes else "skipped"

    if specs is not None:
        src_cfg = specs.protocol["source_dataset"]
        if manifest_hash != src_cfg["source_manifest_sha256"]:
            raise ValueError("e4_source_manifest.csv SHA-256 differs from frozen protocol")
        if verify_hashes and weights_hash != src_cfg["weights_sha256"]:
            raise ValueError("E4 weights.npy SHA-256 differs from frozen protocol")

    manifest = pd.read_csv(
        manifest_path,
        dtype={"model_id": str, "checkpoint_sha256": str, "source_pool": str, "split": str},
    )
    required_cols = {"row_index", "model_id", "checkpoint_sha256", "source_pool", "split"}
    missing = required_cols - set(manifest.columns)
    if missing:
        raise ValueError(f"e4_source_manifest.csv missing columns: {sorted(missing)}")

    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(int)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)

    if manifest["row_index"].duplicated().any():
        raise ValueError("Duplicate row_index in e4_source_manifest.csv")
    if manifest["model_id"].duplicated().any():
        raise ValueError("Duplicate model_id in e4_source_manifest.csv")
    if manifest["checkpoint_sha256"].duplicated().any():
        raise ValueError("Duplicate checkpoint_sha256 in e4_source_manifest.csv")
    if set(manifest["split"]) != {"train", "val", "test"}:
        raise ValueError(f"Unexpected split labels: {sorted(set(manifest['split']))}")

    weights_mmap = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights_mmap.ndim != 2 or weights_mmap.shape[1] != EXPECTED_N_WEIGHTS:
        raise ValueError(f"Unexpected E4 weights shape: {weights_mmap.shape}")
    if weights_mmap.dtype != np.float32:
        raise ValueError(f"Expected float32 E4 weights, got {weights_mmap.dtype}")
    if len(manifest) != weights_mmap.shape[0]:
        raise ValueError("Manifest row count != weights rows")
    if manifest["row_index"].tolist() != list(range(weights_mmap.shape[0])):
        raise ValueError("Manifest row_index is not contiguous 0..N-1")

    if specs is not None:
        split_sizes = specs.protocol["source_dataset"]["split_sizes"]
        if int((manifest["split"] == "train").sum()) != int(split_sizes["train"]):
            raise ValueError("E4 train split size mismatch")
        if int((manifest["split"] == "val").sum()) != int(split_sizes["validation"]):
            raise ValueError("E4 validation split size mismatch")
        if int((manifest["split"] == "test").sum()) != int(split_sizes["test"]):
            raise ValueError("E4 test split size mismatch")

    weights_by_row: dict[int, np.ndarray] = {}
    split_by_row: dict[int, str] = {}
    meta_by_row: dict[int, dict[str, Any]] = {}
    train_rows: list[int] = []
    val_rows: list[int] = []
    test_rows: list[int] = []

    for row in manifest.itertuples(index=False):
        r_idx = int(row.row_index)
        split = str(row.split)
        if split == "test":
            test_rows.append(r_idx)
            continue
        vec = np.array(weights_mmap[r_idx], dtype=np.float32, copy=True)
        if not np.isfinite(vec).all():
            raise ValueError(f"Non-finite weights in non-test row_index={r_idx} ({split})")
        weights_by_row[r_idx] = vec
        split_by_row[r_idx] = split
        meta_by_row[r_idx] = {
            "row_index": r_idx,
            "model_id": str(row.model_id),
            "checkpoint_sha256": str(row.checkpoint_sha256),
            "source_pool": str(row.source_pool),
            "split": split,
        }
        if split == "train":
            train_rows.append(r_idx)
        elif split == "val":
            val_rows.append(r_idx)

    del weights_mmap

    non_test_manifest = (
        manifest.loc[manifest["split"].isin(["train", "val"])]
        .sort_values("row_index")
        .reset_index(drop=True)
    )
    return E4NonTestPool(
        manifest=non_test_manifest,
        _weights_by_row=weights_by_row,
        _split_by_row=split_by_row,
        _meta_by_row=meta_by_row,
        train_row_indices=np.asarray(sorted(train_rows), dtype=np.int64),
        val_row_indices=np.asarray(sorted(val_rows), dtype=np.int64),
        test_row_indices_excluded=tuple(sorted(test_rows)),
        weights_sha256=weights_hash,
        manifest_sha256=manifest_hash,
    )


def verify_bc_fit_support_plan(
    specs: E4FrozenSpecs,
    pool: E4NonTestPool,
    *,
    detector: str,
    repeat: int,
) -> pd.DataFrame:
    if detector not in {"B", "C"}:
        raise ValueError(f"Detector must be 'B' or 'C', got {detector!r}")
    if not 0 <= int(repeat) < N_REPEATS:
        raise ValueError(f"repeat must be in 0..{N_REPEATS - 1}, got {repeat}")
    repeat = int(repeat)

    expected_rows = (
        np.random.Generator(np.random.PCG64(SUPPORT_SELECTION_SEED + repeat))
        .choice(pool.train_row_indices, size=SUPPORT_IDENTITIES_PER_FIT, replace=False)
        .astype(int)
        .tolist()
    )
    expected_fit_seed = SUPPORT_SELECTION_SEED + 1000 * repeat

    if detector == "B":
        expected_etas = list(B_TRAINING_ETAS)
    else:
        expected_etas = (
            np.random.Generator(np.random.PCG64(SUPPORT_SELECTION_SEED + C_ETA_SEED_OFFSET + repeat))
            .permutation(np.asarray(C_TRAINING_ETAS, dtype=np.float64))
            .astype(float)
            .tolist()
        )

    sub = (
        specs.support_selection.loc[
            (specs.support_selection["detector"] == detector)
            & (specs.support_selection["repeat"] == repeat)
        ]
        .sort_values("support_position")
        .reset_index(drop=True)
    )
    if len(sub) != SUPPORT_IDENTITIES_PER_FIT:
        raise ValueError(f"Detector {detector} repeat {repeat}: expected 3 rows, got {len(sub)}")
    if sub["support_position"].tolist() != [0, 1, 2]:
        raise ValueError(f"Detector {detector} repeat {repeat}: invalid support_position order")
    if sub["row_index"].tolist() != expected_rows:
        raise ValueError(f"Detector {detector} repeat {repeat}: row_index mismatch vs PCG64")
    if len(set(expected_rows)) != SUPPORT_IDENTITIES_PER_FIT:
        raise ValueError(f"Detector {detector} repeat {repeat}: duplicate support row_index")
    if set(sub["fit_seed"].tolist()) != {expected_fit_seed}:
        raise ValueError(f"Detector {detector} repeat {repeat}: fit_seed mismatch")

    actual_etas = [float(v) for v in sub["training_eta"].tolist()]
    if len(actual_etas) != len(expected_etas) or any(
        not math.isclose(a, e, rel_tol=0.0, abs_tol=1e-15)
        for a, e in zip(actual_etas, expected_etas)
    ):
        raise ValueError(f"Detector {detector} repeat {repeat}: training_eta {actual_etas} != {expected_etas}")

    for row in sub.itertuples(index=False):
        r_idx = int(row.row_index)
        meta = pool.get_metadata(r_idx)
        if meta["split"] != "train" or str(row.split) != "train":
            raise PermissionError(f"Non-train row_index={r_idx} in support set")
        if str(row.model_id) != meta["model_id"]:
            raise ValueError(f"model_id mismatch at row_index={r_idx}")
        if str(row.checkpoint_sha256) != meta["checkpoint_sha256"]:
            raise ValueError(f"checkpoint_sha256 mismatch at row_index={r_idx}")
        if str(row.source_pool) != meta["source_pool"]:
            raise ValueError(f"source_pool mismatch at row_index={r_idx}")

    return sub


def _build_paired_benign_stego_weights(
    w_benign: np.ndarray,
    *,
    row_index: int,
    eta: float,
    reference_rms: float,
    delta_absolute: float,
    noise_repeat: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = generate_inert_payload(
        n_bits=QIM_N_BITS,
        master_seed=QIM_MASTER_SEED,
        repeat=QIM_KEY_REPEAT,
        row_index=row_index,
    )
    w_stego_clean = embed_qim(
        w_benign,
        payload,
        delta=delta_absolute,
        repetitions=QIM_REPETITIONS,
        master_seed=QIM_MASTER_SEED,
        repeat=QIM_KEY_REPEAT,
        row_index=row_index,
    )
    sigma = float(eta) * float(reference_rms)
    noise = sample_awgn(
        w_benign.size,
        sigma=sigma,
        master_seed=QIM_MASTER_SEED,
        repeat=int(noise_repeat),
        row_index=int(row_index),
        noise_ratio=float(eta),
    )
    return apply_awgn(w_benign, noise), apply_awgn(w_stego_clean, noise), noise


def build_fit_support_dataset(
    specs: E4FrozenSpecs,
    pool: E4NonTestPool,
    *,
    detector: str,
    repeat: int,
    gf_converter: GFConverter | None = None,
) -> SupportFitDataset:
    sub = verify_bc_fit_support_plan(specs, pool, detector=detector, repeat=repeat)
    converter = gf_converter if gf_converter is not None else upstream_gf_converter()
    fit_seed = int(sub["fit_seed"].iloc[0])

    weight_rows: list[np.ndarray] = []
    labels: list[int] = []
    records: list[dict[str, Any]] = []
    noise_hashes: list[str] = []

    for row in sub.itertuples(index=False):
        pos = int(row.support_position)
        r_idx = int(row.row_index)
        eta = float(row.training_eta)
        w_benign = pool.get_weights(r_idx, expected_split="train")

        w_b_noisy, w_s_noisy, noise = _build_paired_benign_stego_weights(
            w_benign,
            row_index=r_idx,
            eta=eta,
            reference_rms=specs.reference_rms,
            delta_absolute=specs.delta_absolute,
            noise_repeat=int(repeat),
        )
        noise_hash = hashlib.sha256(noise.tobytes()).hexdigest()
        noise_hashes.append(noise_hash)

        for example_type, label, w_vec in (("benign", 0, w_b_noisy), ("stego", 1, w_s_noisy)):
            example_index = len(weight_rows)
            weight_rows.append(w_vec)
            labels.append(label)
            records.append(
                {
                    "detector": detector,
                    "repeat": int(repeat),
                    "fit_seed": fit_seed,
                    "example_index": example_index,
                    "support_position": pos,
                    "row_index": r_idx,
                    "model_id": str(row.model_id),
                    "checkpoint_sha256": str(row.checkpoint_sha256),
                    "source_pool": str(row.source_pool),
                    "split": "train",
                    "example_type": example_type,
                    "label": label,
                    "training_eta": eta,
                    "sigma": eta * specs.reference_rms,
                    "noise_repeat_domain": int(repeat),
                    "noise_sha256": noise_hash,
                }
            )

    weights_batch = np.stack(weight_rows, axis=0).astype(np.float32, copy=False)
    images = converter(weights_batch)
    labels_arr = np.asarray(labels, dtype=np.int64)

    if images.shape != (EXAMPLES_PER_FIT, EXPECTED_IMSIZE, EXPECTED_IMSIZE):
        raise ValueError(f"Unexpected support images shape: {images.shape}")
    if labels_arr.tolist() != [0, 1, 0, 1, 0, 1]:
        raise AssertionError(f"Unexpected support label sequence: {labels_arr.tolist()}")

    return SupportFitDataset(
        detector=detector,
        repeat=int(repeat),
        fit_seed=fit_seed,
        images=images,
        labels=labels_arr,
        records=records,
        noise_sha256_by_position=noise_hashes,
        images_sha256=hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest(),
    )


def build_shared_validation_datasets(
    specs: E4FrozenSpecs,
    pool: E4NonTestPool,
    *,
    etas: Sequence[float] = VALIDATION_ETAS,
    gf_converter: GFConverter | None = None,
    batch_size: int = 256,
) -> dict[float, ValidationSplitDataset]:
    converter = gf_converter if gf_converter is not None else upstream_gf_converter()
    val_rows = pool.val_row_indices.tolist()
    expected_val = int(specs.protocol["source_dataset"]["split_sizes"]["validation"])
    if len(val_rows) != expected_val:
        raise ValueError(f"Validation count mismatch: got {len(val_rows)}, expected {expected_val}")

    datasets: dict[float, ValidationSplitDataset] = {}
    for eta_raw in etas:
        eta = float(eta_raw)
        sigma = eta * specs.reference_rms
        all_weight_rows: list[np.ndarray] = []
        labels: list[int] = []
        records: list[dict[str, Any]] = []

        for r_idx in val_rows:
            meta = pool.get_metadata(r_idx)
            w_benign = pool.get_weights(r_idx, expected_split="val")
            w_b_noisy, w_s_noisy, noise = _build_paired_benign_stego_weights(
                w_benign,
                row_index=r_idx,
                eta=eta,
                reference_rms=specs.reference_rms,
                delta_absolute=specs.delta_absolute,
                noise_repeat=VALIDATION_NOISE_REPEAT,
            )
            noise_hash = hashlib.sha256(noise.tobytes()).hexdigest()

            for example_type, label, w_vec in (("benign", 0, w_b_noisy), ("stego", 1, w_s_noisy)):
                example_index = len(all_weight_rows)
                all_weight_rows.append(w_vec)
                labels.append(label)
                records.append(
                    {
                        "example_index": example_index,
                        "row_index": r_idx,
                        "model_id": meta["model_id"],
                        "checkpoint_sha256": meta["checkpoint_sha256"],
                        "source_pool": meta["source_pool"],
                        "split": "val",
                        "example_type": example_type,
                        "label": label,
                        "validation_eta": eta,
                        "sigma": sigma,
                        "noise_repeat_domain": VALIDATION_NOISE_REPEAT,
                        "noise_sha256": noise_hash,
                    }
                )

        weights_matrix = np.stack(all_weight_rows, axis=0).astype(np.float32, copy=False)
        image_chunks = [
            converter(weights_matrix[start : start + batch_size])
            for start in range(0, weights_matrix.shape[0], batch_size)
        ]
        images = np.concatenate(image_chunks, axis=0)
        labels_arr = np.asarray(labels, dtype=np.int64)

        expected_examples = 2 * len(val_rows)
        if images.shape != (expected_examples, EXPECTED_IMSIZE, EXPECTED_IMSIZE):
            raise ValueError(f"Unexpected validation images shape: {images.shape}")

        datasets[eta] = ValidationSplitDataset(
            eta=eta,
            sigma=sigma,
            noise_repeat=VALIDATION_NOISE_REPEAT,
            images=images,
            labels=labels_arr,
            records=records,
            images_sha256=hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest(),
        )

    return datasets


def run_dry_run_audit(
    *,
    e4_data_dir: Path = DEFAULT_E4_DATA_DIR,
    manifest_dir: Path = DEFAULT_E4_MANIFEST_DIR,
    verify_weights_hash: bool = True,
    gf_converter: GFConverter | None = None,
) -> dict[str, Any]:
    specs = verify_and_load_specs(manifest_dir)
    pool = load_verified_e4_non_test_pool(
        e4_data_dir, specs=specs, verify_hashes=verify_weights_hash
    )
    converter = gf_converter if gf_converter is not None else upstream_gf_converter()

    fits_summary: list[dict[str, Any]] = []
    for repeat in range(N_REPEATS):
        fit_b = build_fit_support_dataset(
            specs, pool, detector="B", repeat=repeat, gf_converter=converter
        )
        fit_c = build_fit_support_dataset(
            specs, pool, detector="C", repeat=repeat, gf_converter=converter
        )

        if [r["row_index"] for r in fit_b.records] != [r["row_index"] for r in fit_c.records]:
            raise AssertionError(f"Repeat {repeat}: B and C support row ordering diverged")
        if fit_b.fit_seed != fit_c.fit_seed:
            raise AssertionError(f"Repeat {repeat}: B and C fit_seed diverged")
        if fit_b.labels.tolist() != [0, 1, 0, 1, 0, 1] or fit_c.labels.tolist() != [0, 1, 0, 1, 0, 1]:
            raise AssertionError(f"Repeat {repeat}: support labels diverged")

        c_etas_per_pos = [
            fit_c.records[2 * pos]["training_eta"] for pos in range(SUPPORT_IDENTITIES_PER_FIT)
        ]
        for det_fit in (fit_b, fit_c):
            for pos in range(SUPPORT_IDENTITIES_PER_FIT):
                rb, rs = det_fit.records[2 * pos], det_fit.records[2 * pos + 1]
                if rb["training_eta"] != rs["training_eta"] or rb["noise_sha256"] != rs["noise_sha256"]:
                    raise AssertionError("Benign/stego pair mismatch within support position")

        zero_pos = c_etas_per_pos.index(0.0)
        if not np.array_equal(
            fit_b.images[2 * zero_pos : 2 * zero_pos + 2],
            fit_c.images[2 * zero_pos : 2 * zero_pos + 2],
        ):
            raise AssertionError(f"Repeat {repeat}: B and C eta=0.0 pair not bit-identical")

        fits_summary.append(
            {
                "repeat": repeat,
                "fit_seed": fit_b.fit_seed,
                "support_row_indices": [fit_b.records[2 * pos]["row_index"] for pos in range(3)],
                "B_training_etas": [0.0, 0.0, 0.0],
                "C_training_etas": c_etas_per_pos,
                "B_images_sha256": fit_b.images_sha256,
                "C_images_sha256": fit_c.images_sha256,
            }
        )

    val_datasets = build_shared_validation_datasets(
        specs, pool, etas=VALIDATION_ETAS, gf_converter=converter
    )
    val_summary: dict[str, Any] = {}
    for eta, ds in val_datasets.items():
        for i in range(len(pool.val_row_indices)):
            rb, rs = ds.records[2 * i], ds.records[2 * i + 1]
            if rb["row_index"] != rs["row_index"] or rb["noise_sha256"] != rs["noise_sha256"]:
                raise AssertionError(f"Validation eta={eta}: pair mismatch at val index {i}")
        val_summary[f"{eta:g}"] = {
            "eta": eta,
            "sigma": ds.sigma,
            "noise_repeat": ds.noise_repeat,
            "n_examples": int(ds.images.shape[0]),
            "shape": list(ds.images.shape),
            "images_sha256": ds.images_sha256,
        }

    test_blocked = False
    if pool.test_row_indices_excluded:
        try:
            pool.get_weights(pool.test_row_indices_excluded[0], expected_split="test")
        except PermissionError:
            test_blocked = True
        if not test_blocked:
            raise AssertionError("Test split isolation check failed!")

    return {
        "audit_id": "e4_bc_data_generator_dry_run_v1",
        "protocol_id": specs.protocol["protocol_id"],
        "addendum_id": specs.addendum["addendum_id"],
        "project_commit": git_value("rev-parse", "HEAD"),
        "upstream_submodule_commit": git_value("-C", "external/ModelXRay", "rev-parse", "HEAD"),
        "dataset_hashes": {
            "weights_sha256": pool.weights_sha256,
            "e4_source_manifest_sha256": pool.manifest_sha256,
            "e4_support_selection_csv_sha256": specs.support_meta["selection_csv_sha256"],
        },
        "split_counts": {
            "train_loaded": int(pool.train_row_indices.size),
            "val_loaded": int(pool.val_row_indices.size),
            "test_excluded": len(pool.test_row_indices_excluded),
            "test_access_blocked": test_blocked,
        },
        "qim_and_awgn": {
            "qim_algorithm": QIM_ALGORITHM_ID,
            "channel_model": CHANNEL_MODEL_ID,
            "reference_rms": specs.reference_rms,
            "delta_absolute": specs.delta_absolute,
            "training_noise_repeat_domain": "0..9 (matching fit repeat)",
            "validation_noise_repeat_domain": VALIDATION_NOISE_REPEAT,
        },
        "fits": fits_summary,
        "shared_validation": val_summary,
        "official_training_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--e4-data-dir", type=Path, default=DEFAULT_E4_DATA_DIR)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_E4_MANIFEST_DIR)
    parser.add_argument("--skip-weights-hash", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    summary = run_dry_run_audit(
        e4_data_dir=args.e4_data_dir,
        manifest_dir=args.manifest_dir,
        verify_weights_hash=not args.skip_weights_hash,
    )
    rendered = json.dumps(summary, indent=2)
    if args.output_json is not None:
        out_path = args.output_json.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
