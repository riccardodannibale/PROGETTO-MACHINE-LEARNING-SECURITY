#!/usr/bin/env python3
"""Merge two candidate CNN pools into a new identity-disjoint E4 dataset.

Inputs must be outputs of scripts/extract_d1_real_weights.py. E1 checkpoint
identities/hashes are excluded. The resulting source manifest is stratified by
source pool and contains train/val/test partitions at checkpoint identity level.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_extracted_pool(name: str, root: Path, expected_signature: list | None):
    weights_path = root / "weights.npy"
    manifest_path = root / "checkpoint_manifest.csv"
    summary_path = root / "extraction_summary.json"
    for path in (weights_path, manifest_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"{name}: missing required extraction artifact {path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    manifest = pd.read_csv(manifest_path, dtype={"model_id": str, "checkpoint_sha256": str})
    if weights.ndim != 2 or weights.shape[1] != 2864 or weights.dtype != np.float32:
        raise ValueError(f"{name}: expected (N, 2864) float32, got {weights.shape}/{weights.dtype}")
    if summary.get("n_models") != weights.shape[0] or summary.get("n_parameters_per_model") != 2864:
        raise ValueError(f"{name}: extraction_summary does not match weights.npy")
    if summary.get("dtype") != "float32" or summary.get("weights_sha256") != sha256_file(weights_path):
        raise ValueError(f"{name}: dtype or weights SHA-256 mismatch")
    signature = summary.get("parameter_signature")
    if not isinstance(signature, list) or not signature:
        raise ValueError(f"{name}: missing parameter_signature")
    if expected_signature is not None and signature != expected_signature:
        raise ValueError(f"{name}: parameter signature differs from the other source pools/E1")

    required = {"row_index", "model_id", "checkpoint_sha256"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"{name}: checkpoint manifest missing {sorted(missing)}")
    if len(manifest) != weights.shape[0]:
        raise ValueError(f"{name}: manifest row count differs from weights.npy")
    if sorted(manifest["row_index"].astype(int).tolist()) != list(range(weights.shape[0])):
        raise ValueError(f"{name}: row_index must cover weights.npy from 0 to N-1")
    if manifest["model_id"].duplicated().any() or manifest["checkpoint_sha256"].duplicated().any():
        raise ValueError(f"{name}: duplicate model_id or checkpoint SHA-256 in source pool")
    signature_bytes = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return weights, manifest, summary, {
        "weights_sha256": sha256_file(weights_path),
        "manifest_sha256": sha256_file(manifest_path),
        "parameter_signature_sha256": hashlib.sha256(signature_bytes).hexdigest(),
    }


def split_pool_indices(indices: list[int], *, seed: int, train_fraction: float, val_fraction: float) -> dict[int, str]:
    if len(indices) < 3:
        raise ValueError("each retained source pool needs at least 3 unique checkpoints")
    material = f"e4-source-split-v1|{seed}|{len(indices)}".encode("ascii")
    pool_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    permutation = np.random.Generator(np.random.PCG64(pool_seed)).permutation(indices).tolist()
    n_train = max(1, int(math.floor(len(indices) * train_fraction)))
    n_val = max(1, int(math.floor(len(indices) * val_fraction)))
    if n_train + n_val >= len(indices):
        n_train = max(1, len(indices) - 2)
        n_val = 1
    assignment = {}
    for item in permutation[:n_train]:
        assignment[item] = "train"
    for item in permutation[n_train:n_train + n_val]:
        assignment[item] = "val"
    for item in permutation[n_train + n_val:]:
        assignment[item] = "test"
    return assignment


def prepare(args: argparse.Namespace) -> None:
    fixed_dir = args.fixed_dir.expanduser().resolve(strict=True)
    random_dir = args.random_dir.expanduser().resolve(strict=True)
    e1_dir = args.e1_dir.expanduser().resolve(strict=True)
    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output}")

    e1_manifest_path = e1_dir / "checkpoint_manifest.csv"
    e1_summary_path = e1_dir / "extraction_summary.json"
    if not e1_manifest_path.is_file() or not e1_summary_path.is_file():
        raise FileNotFoundError("E1 directory must contain checkpoint_manifest.csv and extraction_summary.json")
    e1_manifest = pd.read_csv(e1_manifest_path, dtype={"model_id": str, "checkpoint_sha256": str})
    e1_summary = json.loads(e1_summary_path.read_text(encoding="utf-8"))
    e1_ids = set(e1_manifest["model_id"].astype(str))
    e1_hashes = set(e1_manifest["checkpoint_sha256"].astype(str))
    e1_signature = e1_summary.get("parameter_signature")
    if not e1_signature:
        raise ValueError("E1 extraction summary has no parameter_signature")

    fixed_weights, fixed_manifest, fixed_summary, fixed_hashes = read_extracted_pool(
        "fixed_seed", fixed_dir, e1_signature
    )
    random_weights, random_manifest, random_summary, random_hashes = read_extracted_pool(
        "random_seed", random_dir, e1_signature
    )

    entries: list[dict] = []
    seen_hashes: set[str] = set()
    seen_model_ids: dict[str, str] = {}
    exclusions = {"e1_identity_or_hash": 0, "duplicate_across_candidate_pools": 0}
    source_specs = [
        ("fixed_seed", fixed_weights, fixed_manifest),
        ("random_seed", random_weights, random_manifest),
    ]
    for pool_name, matrix, manifest in source_specs:
        for row in manifest.itertuples(index=False):
            source_model_id = str(row.model_id)
            checkpoint_hash = str(row.checkpoint_sha256)
            if source_model_id in e1_ids or checkpoint_hash in e1_hashes:
                exclusions["e1_identity_or_hash"] += 1
                continue
            previous_hash = seen_model_ids.get(source_model_id)
            if previous_hash is not None and previous_hash != checkpoint_hash:
                raise ValueError(
                    f"ambiguous model_id {source_model_id!r} appears across pools with different checkpoint hashes"
                )
            if checkpoint_hash in seen_hashes:
                exclusions["duplicate_across_candidate_pools"] += 1
                continue
            seen_model_ids[source_model_id] = checkpoint_hash
            seen_hashes.add(checkpoint_hash)
            record = {
                "source_pool": pool_name,
                "source_model_id": source_model_id,
                "model_id": source_model_id,
                "source_row_index": int(row.row_index),
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint_number": int(getattr(row, "checkpoint_number", -1)),
                "checkpoint_relpath": str(getattr(row, "checkpoint_relpath", "")),
                "matrix": matrix,
            }
            entries.append(record)

    if not entries:
        raise ValueError("no eligible E4 checkpoint remains after excluding E1 overlaps")
    pool_positions = {
        name: [i for i, record in enumerate(entries) if record["source_pool"] == name]
        for name in ("fixed_seed", "random_seed")
    }
    split_by_position: dict[int, str] = {}
    for pool_name, positions in pool_positions.items():
        if not positions:
            continue
        split_by_position.update(split_pool_indices(
            positions,
            seed=args.seed + (0 if pool_name == "fixed_seed" else 1),
            train_fraction=args.train_fraction,
            val_fraction=args.val_fraction,
        ))

    output.mkdir(parents=True, exist_ok=True)
    weights_output = output / "weights.npy"
    manifest_output = output / "e4_source_manifest.csv"
    protocol_output = output / "e4_protocol.json"
    fd, temp_path = tempfile.mkstemp(prefix=".e4_weights_", suffix=".npy", dir=output)
    os.close(fd)
    try:
        mmap = np.lib.format.open_memmap(
            temp_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(entries), 2864),
        )
        output_rows = []
        for new_index, record in enumerate(entries):
            vector = np.asarray(record["matrix"][record["source_row_index"]], dtype=np.float32)
            if vector.shape != (2864,) or not np.isfinite(vector).all():
                raise ValueError(f"invalid weights for {record['source_pool']}:{record['source_model_id']}")
            mmap[new_index] = vector
            output_rows.append({
                "row_index": new_index,
                "model_id": record["model_id"],
                "source_model_id": record["source_model_id"],
                "source_pool": record["source_pool"],
                "source_row_index": record["source_row_index"],
                "checkpoint_number": record["checkpoint_number"],
                "checkpoint_relpath": record["checkpoint_relpath"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "split": split_by_position[new_index],
            })
        mmap.flush()
        del mmap
        os.replace(temp_path, weights_output)

        pd.DataFrame(output_rows).to_csv(manifest_output, index=False)
        pool_counts = {
            name: {
                "total": len(positions),
                "train": sum(split_by_position[p] == "train" for p in positions),
                "val": sum(split_by_position[p] == "val" for p in positions),
                "test": sum(split_by_position[p] == "test" for p in positions),
            }
            for name, positions in pool_positions.items()
        }
        protocol = {
            "protocol_id": "e4_qim_source_pool_v1",
            "status": "source manifest prepared; QIM pilot only; not a frozen noisy-channel protocol",
            "seed": args.seed,
            "split_unit": "source checkpoint identity; stratified within source pool",
            "train_fraction_target": args.train_fraction,
            "validation_fraction_target": args.val_fraction,
            "test_fraction_target": 1.0 - args.train_fraction - args.val_fraction,
            "n_models": len(entries),
            "n_parameters_per_model": 2864,
            "dtype": "float32",
            "parameter_signature_matches_e1": True,
            "e1_checkpoint_manifest_sha256": sha256_file(e1_manifest_path),
            "e1_parameter_signature_sha256": hashlib.sha256(json.dumps(e1_signature, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "candidate_sources": {
                "fixed_seed": fixed_hashes,
                "random_seed": random_hashes,
            },
            "exclusions": exclusions,
            "pool_counts": pool_counts,
            "weights_sha256": sha256_file(weights_output),
            "source_manifest_sha256": sha256_file(manifest_output),
            "noise_channel_applied": False,
            "detector_trained": False,
        }
        protocol_output.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    print(f"E4 source dataset prepared: {len(entries)} unique eligible checkpoints")
    print(f"Excluded vs E1: {exclusions['e1_identity_or_hash']}")
    print(f"Duplicate across pools: {exclusions['duplicate_across_candidate_pools']}")
    for name, counts in pool_counts.items():
        print(f"{name}: {counts}")
    print(f"weights: {weights_output}")
    print(f"manifest: {manifest_output}")
    print(f"protocol: {protocol_output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-dir", type=Path, required=True,
                        help="extractor output for tune_zoo_stl_small_hyperparameter_10_fixed_seeds")
    parser.add_argument("--random-dir", type=Path, required=True,
                        help="extractor output for tune_zoo_stl_small_hyperparameter_10_random_seeds")
    parser.add_argument("--e1-dir", type=Path, required=True,
                        help="d1_uniform_real extractor output used by E1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be non-negative")
    if not 0 < args.train_fraction < 1 or not 0 < args.val_fraction < 1:
        parser.error("split fractions must be between 0 and 1")
    if args.train_fraction + args.val_fraction >= 1:
        parser.error("train_fraction + val_fraction must be less than 1")
    prepare(args)


if __name__ == "__main__":
    main()
