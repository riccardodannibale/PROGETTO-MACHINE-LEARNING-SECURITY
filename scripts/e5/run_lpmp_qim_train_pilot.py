#!/usr/bin/env python3
"""TRAIN-only feasibility pilot comparing LPMP-QIM with scalar dithered QIM.

The script indexes TRAIN rows only. Validation and TEST vectors are never read.
It uses one TRAIN calibration subset to select the LPMP layer-step multiplier
that matches scalar-QIM relative L2 distortion, and a disjoint TRAIN diagnostic
subset to measure clean/noisy payload recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.e4.qim_embedding import (  # noqa: E402
    decode_qim,
    embed_qim,
    generate_inert_payload,
    relative_l2 as scalar_relative_l2,
)
from scripts.e5.lpmp_qim import (  # noqa: E402
    decode_lpmp_qim,
    embed_lpmp_qim,
    layer_pair_sum_error,
    relative_l2 as lpmp_relative_l2,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def layer_slices_from_extraction_summary(
    path: Path, n_weights: int
) -> tuple[tuple[int, int], ...]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    signature = summary.get("parameter_signature")
    if not isinstance(signature, list) or not signature:
        raise ValueError("extraction_summary.json has no parameter_signature")
    slices = []
    cursor = 0
    for entry in signature:
        if not isinstance(entry, dict) or not isinstance(entry.get("shape"), list):
            raise ValueError("invalid parameter_signature entry")
        name = str(entry.get("name", ""))
        shape = entry["shape"]
        if not name or not shape:
            raise ValueError("parameter signature has an empty name or shape")
        size = 1
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                raise ValueError(f"invalid shape in layer {name!r}: {shape}")
            size *= dim
        slices.append((cursor, cursor + size))
        cursor += size
    if cursor != n_weights:
        raise ValueError(
            f"parameter signature covers {cursor} weights, array has {n_weights}"
        )
    return tuple(slices)


def split_train_calibration_pilot(
    manifest: pd.DataFrame,
    *,
    calibration_models: int,
    pilot_models: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    required = {"row_index", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    if manifest["row_index"].duplicated().any():
        raise ValueError("manifest has duplicate row_index values")
    split_values = set(manifest["split"].astype(str))
    if split_values != {"train", "val", "test"}:
        raise ValueError(f"expected train/val/test labels, got {sorted(split_values)}")
    train_ids = np.sort(
        manifest.loc[manifest["split"].astype(str) == "train", "row_index"]
        .astype(int)
        .to_numpy()
    )
    if calibration_models < 8 or pilot_models < 8:
        raise ValueError("calibration_models and pilot_models must both be >= 8")
    if calibration_models + pilot_models > len(train_ids):
        raise ValueError(
            f"need {calibration_models + pilot_models} TRAIN rows, only {len(train_ids)} exist"
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(train_ids)
    return (
        np.sort(order[:calibration_models].astype(np.int64)),
        np.sort(order[calibration_models:calibration_models + pilot_models].astype(np.int64)),
    )


def parse_float_list(value: str, *, label: str, allow_zero: bool = False) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be comma-separated numbers") from exc
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{label} must contain unique values")
    lower_ok = (lambda x: x >= 0.0) if allow_zero else (lambda x: x > 0.0)
    if any(not math.isfinite(x) or not lower_ok(x) for x in values):
        raise argparse.ArgumentTypeError(f"{label} contains out-of-range values")
    return values


def checkpoint_rms(vector: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(vector.astype(np.float64)), dtype=np.float64)))


def layer_rms_medians(
    calibration_weights: np.ndarray,
    layer_slices: tuple[tuple[int, int], ...],
) -> np.ndarray:
    values = np.empty((len(calibration_weights), len(layer_slices)), dtype=np.float64)
    for row_index, vector in enumerate(calibration_weights):
        for layer_index, (start, stop) in enumerate(layer_slices):
            values[row_index, layer_index] = checkpoint_rms(vector[start:stop])
    medians = np.median(values, axis=0)
    if not np.isfinite(medians).all() or np.any(medians <= 0):
        raise ValueError("invalid TRAIN-only per-layer RMS medians")
    return medians


def noise_vector(*, n: int, seed: int, row_index: int, eta: float, sigma: float) -> np.ndarray:
    material = f"E5-LPMP-AWGN|{seed}|{row_index}|{eta:.12g}".encode("ascii")
    derived = int.from_bytes(hashlib.sha256(material).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(derived))
    return rng.normal(0.0, sigma, size=n).astype(np.float64)


def choose_distortion_matched_gamma(
    calibration_weights: np.ndarray,
    calibration_ids: np.ndarray,
    *,
    layer_slices: tuple[tuple[int, int], ...],
    layer_scales: np.ndarray,
    bits: int,
    repetitions: int,
    seed: int,
    scalar_gamma: float,
    lpmp_gamma_grid: list[float],
) -> tuple[float, float, dict[str, float]]:
    reference_rms = float(
        np.median([checkpoint_rms(vector) for vector in calibration_weights])
    )
    scalar_delta = scalar_gamma * reference_rms
    target_distortions = []
    for vector, row_id in zip(calibration_weights, calibration_ids):
        payload = generate_inert_payload(
            bits, master_seed=seed, repeat=0, row_index=int(row_id)
        )
        scalar_encoded = embed_qim(
            vector, payload, delta=scalar_delta, repetitions=repetitions,
            master_seed=seed, repeat=0, row_index=int(row_id),
        )
        target_distortions.append(scalar_relative_l2(vector, scalar_encoded))
    target_mean = float(np.mean(target_distortions))

    grid_means: dict[str, float] = {}
    for gamma in lpmp_gamma_grid:
        deltas = gamma * layer_scales
        distortions = []
        for vector, row_id in zip(calibration_weights, calibration_ids):
            payload = generate_inert_payload(
                bits, master_seed=seed, repeat=0, row_index=int(row_id)
            )
            encoded = embed_lpmp_qim(
                vector, payload, layer_slices=layer_slices,
                delta_by_layer=deltas, repetitions=repetitions,
                master_seed=seed, repeat=0, row_index=int(row_id),
            )
            distortions.append(lpmp_relative_l2(vector, encoded))
        grid_means[f"{gamma:.12g}"] = float(np.mean(distortions))

    selected_gamma = min(
        lpmp_gamma_grid,
        key=lambda gamma: abs(grid_means[f"{gamma:.12g}"] - target_mean),
    )
    return selected_gamma, target_mean, grid_means


def run(args: argparse.Namespace) -> None:
    weights_path = args.weights.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    signature_path = args.extraction_summary.expanduser().resolve(strict=True)
    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output}")

    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.ndim != 2 or weights.shape[1] < 128 or weights.dtype != np.float32:
        raise ValueError(f"expected (N, D>=128) float32 weights, got {weights.shape}/{weights.dtype}")
    manifest = pd.read_csv(manifest_path)
    if len(manifest) != weights.shape[0]:
        raise ValueError("manifest rows do not match weights.npy")
    if sorted(manifest["row_index"].astype(int).tolist()) != list(range(weights.shape[0])):
        raise ValueError("manifest row_index must cover weights.npy exactly")

    layer_slices = layer_slices_from_extraction_summary(signature_path, weights.shape[1])
    calibration_ids, diagnostic_ids = split_train_calibration_pilot(
        manifest,
        calibration_models=args.calibration_models,
        pilot_models=args.models,
        seed=args.seed,
    )
    # Only these two disjoint TRAIN-only subsets are ever indexed below.
    calibration_weights = np.asarray(weights[calibration_ids], dtype=np.float32)
    diagnostic_weights = np.asarray(weights[diagnostic_ids], dtype=np.float32)
    if not np.isfinite(calibration_weights).all() or not np.isfinite(diagnostic_weights).all():
        raise ValueError("selected TRAIN weights contain non-finite values")

    layer_scales = layer_rms_medians(calibration_weights, layer_slices)
    selected_gamma, scalar_target_l2, lpmp_grid_l2 = choose_distortion_matched_gamma(
        calibration_weights,
        calibration_ids,
        layer_slices=layer_slices,
        layer_scales=layer_scales,
        bits=args.bits,
        repetitions=args.repetitions,
        seed=args.seed,
        scalar_gamma=args.scalar_gamma,
        lpmp_gamma_grid=args.lpmp_gamma_grid,
    )
    reference_rms = float(
        np.median([checkpoint_rms(vector) for vector in calibration_weights])
    )
    scalar_delta = args.scalar_gamma * reference_rms
    lpmp_deltas = selected_gamma * layer_scales

    records: list[dict] = []
    for vector, row_id in zip(diagnostic_weights, diagnostic_ids):
        row_id = int(row_id)
        payload = generate_inert_payload(
            args.bits, master_seed=args.seed, repeat=0, row_index=row_id
        )
        scalar_clean = embed_qim(
            vector, payload, delta=scalar_delta, repetitions=args.repetitions,
            master_seed=args.seed, repeat=0, row_index=row_id,
        )
        lpmp_clean = embed_lpmp_qim(
            vector, payload, layer_slices=layer_slices,
            delta_by_layer=lpmp_deltas, repetitions=args.repetitions,
            master_seed=args.seed, repeat=0, row_index=row_id,
        )
        scalar_l2 = scalar_relative_l2(vector, scalar_clean)
        lpmp_l2 = lpmp_relative_l2(vector, lpmp_clean)
        sum_errors = layer_pair_sum_error(vector, lpmp_clean, layer_slices)

        for eta in args.eta_values:
            noise = noise_vector(
                n=vector.size, seed=args.seed, row_index=row_id,
                eta=eta, sigma=eta * reference_rms,
            )
            scalar_noisy = (scalar_clean.astype(np.float64) + noise).astype(np.float32)
            lpmp_noisy = (lpmp_clean.astype(np.float64) + noise).astype(np.float32)
            scalar_decoded = decode_qim(
                scalar_noisy, n_bits=args.bits, delta=scalar_delta,
                repetitions=args.repetitions, master_seed=args.seed,
                repeat=0, row_index=row_id,
            )
            lpmp_decoded = decode_lpmp_qim(
                lpmp_noisy, n_bits=args.bits, layer_slices=layer_slices,
                delta_by_layer=lpmp_deltas, repetitions=args.repetitions,
                master_seed=args.seed, repeat=0, row_index=row_id,
            )
            scalar_errors = int(np.count_nonzero(payload != scalar_decoded))
            lpmp_errors = int(np.count_nonzero(payload != lpmp_decoded))
            records.append({
                "row_index": row_id,
                "source_pool": str(manifest.loc[manifest["row_index"] == row_id, "source_pool"].iloc[0])
                    if "source_pool" in manifest.columns else "unknown",
                "checkpoint_sha256": str(manifest.loc[manifest["row_index"] == row_id, "checkpoint_sha256"].iloc[0])
                    if "checkpoint_sha256" in manifest.columns else "unknown",
                "split": "train_diagnostic",
                "algorithm": "scalar-dithered-qim-v1",
                "eta": eta,
                "bit_errors": scalar_errors,
                "ber": scalar_errors / args.bits,
                "exact_recovery": int(scalar_errors == 0),
                "relative_l2_clean": scalar_l2,
                "delta_absolute": scalar_delta,
                "gamma": args.scalar_gamma,
                "pair_sum_error_max": 0.0,
            })
            records.append({
                "row_index": row_id,
                "source_pool": str(manifest.loc[manifest["row_index"] == row_id, "source_pool"].iloc[0])
                    if "source_pool" in manifest.columns else "unknown",
                "checkpoint_sha256": str(manifest.loc[manifest["row_index"] == row_id, "checkpoint_sha256"].iloc[0])
                    if "checkpoint_sha256" in manifest.columns else "unknown",
                "split": "train_diagnostic",
                "algorithm": "layer-balanced-pair-sum-qim-v0.1",
                "eta": eta,
                "bit_errors": lpmp_errors,
                "ber": lpmp_errors / args.bits,
                "exact_recovery": int(lpmp_errors == 0),
                "relative_l2_clean": lpmp_l2,
                "delta_absolute": None,
                "gamma": selected_gamma,
                "pair_sum_error_max": float(np.max(sum_errors)),
            })

    output.mkdir(parents=True, exist_ok=True)
    per_model_path = output / "lpmp_qim_train_pilot_per_model.csv"
    pd.DataFrame(records).to_csv(per_model_path, index=False)
    table = pd.DataFrame(records)
    summary = (
        table.groupby(["algorithm", "eta"], as_index=False)
        .agg(
            n_models=("row_index", "nunique"),
            mean_ber=("ber", "mean"),
            exact_recovery_rate=("exact_recovery", "mean"),
            mean_relative_l2_clean=("relative_l2_clean", "mean"),
            mean_pair_sum_error_max=("pair_sum_error_max", "mean"),
        )
    )
    summary.to_csv(output / "lpmp_qim_train_pilot_summary.csv", index=False)

    config = {
        "experiment_id": "E5-LPMP-QIM-TRAIN-PILOT-v1",
        "status": "TRAIN-only feasibility pilot; not validation or held-out test",
        "seed": args.seed,
        "bits": args.bits,
        "repetitions": args.repetitions,
        "calibration_row_indices": calibration_ids.tolist(),
        "diagnostic_row_indices": diagnostic_ids.tolist(),
        "calibration_and_diagnostic_disjoint": not bool(set(calibration_ids) & set(diagnostic_ids)),
        "train_only": True,
        "validation_vectors_read": False,
        "test_vectors_read": False,
        "weights_sha256": sha256_file(weights_path),
        "manifest_sha256": sha256_file(manifest_path),
        "extraction_summary_sha256": sha256_file(signature_path),
        "layer_slices": [list(item) for item in layer_slices],
        "layer_rms_medians_train_calibration": layer_scales.tolist(),
        "reference_rms_train_calibration": reference_rms,
        "scalar_baseline_algorithm": "scalar-dithered-qim-v1",
        "scalar_gamma": args.scalar_gamma,
        "scalar_delta": scalar_delta,
        "scalar_mean_relative_l2_calibration": scalar_target_l2,
        "lpmp_gamma_grid": args.lpmp_gamma_grid,
        "lpmp_grid_mean_relative_l2_calibration": lpmp_grid_l2,
        "selected_lpmp_gamma": selected_gamma,
        "selected_lpmp_delta_by_layer": lpmp_deltas.tolist(),
        "eta_values": args.eta_values,
        "noise_sigma_rule": "eta * median checkpoint RMS over calibration TRAIN rows",
        "same_noise_vector_used_for_both_algorithms": True,
        "pilot_rows": len(records),
        "per_model_csv_sha256": sha256_file(per_model_path),
        "notes": [
            "The E4 scalar-QIM baseline is reused only as a known comparator; no E4 TEST vectors are read.",
            "LPMP-QIM is a research candidate, not a proven novelty claim.",
            "No detector training or host-accuracy evaluation is performed by this pilot.",
        ],
    }
    (output / "lpmp_qim_train_pilot_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"E5 TRAIN-ONLY PILOT OK: calibration={len(calibration_ids)}, "
        f"diagnostic={len(diagnostic_ids)}, selected LPMP gamma={selected_gamma:g}"
    )
    print(f"Output: {output}")
    print("No validation/test vectors were read; no detector was trained.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--extraction-summary", type=Path, required=True,
                        help="E1 extraction_summary.json containing ordered parameter_signature")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calibration-models", type=int, default=128)
    parser.add_argument("--models", type=int, default=256)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--scalar-gamma", type=float, default=0.05)
    parser.add_argument("--lpmp-gamma-grid", default="0.01,0.02,0.05,0.10,0.20")
    parser.add_argument("--eta-values", default="0,0.005,0.01,0.02")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    args.lpmp_gamma_grid = parse_float_list(
        args.lpmp_gamma_grid, label="lpmp-gamma-grid"
    )
    args.eta_values = parse_float_list(
        args.eta_values, label="eta-values", allow_zero=True
    )
    if args.calibration_models < 8 or args.models < 8:
        parser.error("--calibration-models and --models must be >= 8")
    if args.bits < 1 or args.bits > 32 or args.repetitions < 1:
        parser.error("invalid bits/repetitions")
    if args.scalar_gamma <= 0 or not math.isfinite(args.scalar_gamma):
        parser.error("--scalar-gamma must be finite and positive")
    return args


if __name__ == "__main__":
    run(parse_args())
