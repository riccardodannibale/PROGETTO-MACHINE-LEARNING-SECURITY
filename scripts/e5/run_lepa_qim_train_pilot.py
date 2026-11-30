#!/usr/bin/env python3
"""TRAIN-only scalar-QIM vs LEPA-QIM pilot with distortion matching.

LEPA-QIM is Layer-balanced Energy-Preserving Angular QIM: bits are embedded
in angles of keyed within-layer coefficient pairs while preserving each
selected pair's Euclidean radius. The script reads TRAIN rows only, chooses
the angular quantization level on a disjoint TRAIN calibration subset to
match scalar-QIM relative-L2 distortion, then measures recovery on a second
TRAIN-only subset under common AWGN realizations.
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
from scripts.e5.lepa_qim import (  # noqa: E402
    decode_lepa_qim,
    embed_lepa_qim,
    layer_squared_norms,
    relative_l2 as lepa_relative_l2,
)
from scripts.e5.run_lpmp_qim_train_pilot import (  # noqa: E402
    checkpoint_rms,
    layer_slices_from_extraction_summary,
    noise_vector,
    split_train_calibration_pilot,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_levels(
    calibration_weights: np.ndarray,
    calibration_ids: np.ndarray,
    *,
    layer_slices: tuple[tuple[int, int], ...],
    bits: int,
    repetitions: int,
    seed: int,
    scalar_gamma: float,
    levels_grid: list[int],
) -> tuple[int, float, dict[str, float]]:
    reference_rms = float(
        np.median([checkpoint_rms(vector) for vector in calibration_weights])
    )
    scalar_delta = scalar_gamma * reference_rms
    scalar_distortions = []
    for vector, row_id in zip(calibration_weights, calibration_ids):
        payload = generate_inert_payload(
            bits, master_seed=seed, repeat=0, row_index=int(row_id)
        )
        embedded = embed_qim(
            vector, payload, delta=scalar_delta, repetitions=repetitions,
            master_seed=seed, repeat=0, row_index=int(row_id),
        )
        scalar_distortions.append(scalar_relative_l2(vector, embedded))
    target_l2 = float(np.mean(scalar_distortions))

    level_means: dict[str, float] = {}
    for levels in levels_grid:
        values = []
        for vector, row_id in zip(calibration_weights, calibration_ids):
            payload = generate_inert_payload(
                bits, master_seed=seed, repeat=0, row_index=int(row_id)
            )
            embedded = embed_lepa_qim(
                vector, payload, layer_slices=layer_slices, levels=levels,
                repetitions=repetitions, master_seed=seed, repeat=0,
                row_index=int(row_id),
            )
            values.append(lepa_relative_l2(vector, embedded))
        level_means[str(levels)] = float(np.mean(values))

    selected = min(levels_grid, key=lambda x: abs(level_means[str(x)] - target_l2))
    return selected, target_l2, level_means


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
    # Only disjoint TRAIN rows are indexed. Validation and TEST vectors are
    # never loaded or sliced by this runner.
    calibration = np.asarray(weights[calibration_ids], dtype=np.float32)
    diagnostic = np.asarray(weights[diagnostic_ids], dtype=np.float32)
    if not np.isfinite(calibration).all() or not np.isfinite(diagnostic).all():
        raise ValueError("selected TRAIN rows contain non-finite weights")

    levels, scalar_target_l2, grid_distortions = choose_levels(
        calibration, calibration_ids,
        layer_slices=layer_slices,
        bits=args.bits,
        repetitions=args.repetitions,
        seed=args.seed,
        scalar_gamma=args.scalar_gamma,
        levels_grid=args.levels_grid,
    )
    reference_rms = float(np.median([checkpoint_rms(x) for x in calibration]))
    scalar_delta = args.scalar_gamma * reference_rms

    records: list[dict] = []
    for vector, row_id in zip(diagnostic, diagnostic_ids):
        row_id = int(row_id)
        payload = generate_inert_payload(
            args.bits, master_seed=args.seed, repeat=0, row_index=row_id
        )
        scalar_clean = embed_qim(
            vector, payload, delta=scalar_delta, repetitions=args.repetitions,
            master_seed=args.seed, repeat=0, row_index=row_id,
        )
        lepa_clean = embed_lepa_qim(
            vector, payload, layer_slices=layer_slices, levels=levels,
            repetitions=args.repetitions, master_seed=args.seed,
            repeat=0, row_index=row_id,
        )
        scalar_l2 = scalar_relative_l2(vector, scalar_clean)
        lepa_l2 = lepa_relative_l2(vector, lepa_clean)
        norms_before = layer_squared_norms(vector, layer_slices)
        norms_after = layer_squared_norms(lepa_clean, layer_slices)
        layer_norm_errors = np.abs(norms_after - norms_before)

        common = {
            "row_index": row_id,
            "source_pool": (
                str(manifest.loc[manifest["row_index"] == row_id, "source_pool"].iloc[0])
                if "source_pool" in manifest.columns else "unknown"
            ),
            "checkpoint_sha256": (
                str(manifest.loc[manifest["row_index"] == row_id, "checkpoint_sha256"].iloc[0])
                if "checkpoint_sha256" in manifest.columns else "unknown"
            ),
            "split": "train_diagnostic",
        }
        for eta in args.eta_values:
            noise = noise_vector(
                n=vector.size, seed=args.seed, row_index=row_id,
                eta=eta, sigma=eta * reference_rms,
            )
            scalar_noisy = (scalar_clean.astype(np.float64) + noise).astype(np.float32)
            lepa_noisy = (lepa_clean.astype(np.float64) + noise).astype(np.float32)
            scalar_decoded = decode_qim(
                scalar_noisy, n_bits=args.bits, delta=scalar_delta,
                repetitions=args.repetitions, master_seed=args.seed,
                repeat=0, row_index=row_id,
            )
            lepa_decoded = decode_lepa_qim(
                lepa_noisy, n_bits=args.bits, layer_slices=layer_slices,
                levels=levels, repetitions=args.repetitions,
                master_seed=args.seed, repeat=0, row_index=row_id,
            )
            scalar_errors = int(np.count_nonzero(payload != scalar_decoded))
            lepa_errors = int(np.count_nonzero(payload != lepa_decoded))
            records.extend([
                {
                    **common,
                    "algorithm": "scalar-dithered-qim-v1",
                    "eta": eta,
                    "bit_errors": scalar_errors,
                    "ber": scalar_errors / args.bits,
                    "exact_recovery": int(scalar_errors == 0),
                    "relative_l2_clean": scalar_l2,
                    "scalar_delta": scalar_delta,
                    "angular_levels": None,
                    "max_layer_squared_norm_error": 0.0,
                },
                {
                    **common,
                    "algorithm": "layer-balanced-pairwise-angular-qim-v0.1",
                    "eta": eta,
                    "bit_errors": lepa_errors,
                    "ber": lepa_errors / args.bits,
                    "exact_recovery": int(lepa_errors == 0),
                    "relative_l2_clean": lepa_l2,
                    "scalar_delta": None,
                    "angular_levels": levels,
                    "max_layer_squared_norm_error": float(np.max(layer_norm_errors)),
                },
            ])

    output.mkdir(parents=True, exist_ok=True)
    per_model_path = output / "lepa_qim_train_pilot_per_model.csv"
    pd.DataFrame(records).to_csv(per_model_path, index=False)
    table = pd.DataFrame(records)
    summary = (
        table.groupby(["algorithm", "eta"], as_index=False)
        .agg(
            n_models=("row_index", "nunique"),
            mean_ber=("ber", "mean"),
            exact_recovery_rate=("exact_recovery", "mean"),
            mean_relative_l2_clean=("relative_l2_clean", "mean"),
            max_layer_squared_norm_error=("max_layer_squared_norm_error", "max"),
        )
    )
    summary.to_csv(output / "lepa_qim_train_pilot_summary.csv", index=False)

    config = {
        "experiment_id": "E5-LEPA-QIM-TRAIN-PILOT-v1",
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
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "lepa_module_sha256": sha256_file(PROJECT_ROOT / "scripts/e5/lepa_qim.py"),
        "scalar_module_sha256": sha256_file(PROJECT_ROOT / "scripts/e4/qim_embedding.py"),
        "pilot_helper_sha256": sha256_file(PROJECT_ROOT / "scripts/e5/run_lpmp_qim_train_pilot.py"),
        "layer_slices": [list(x) for x in layer_slices],
        "scalar_baseline_algorithm": "scalar-dithered-qim-v1",
        "scalar_gamma": args.scalar_gamma,
        "scalar_mean_relative_l2_calibration": scalar_target_l2,
        "angular_levels_grid": args.levels_grid,
        "angular_level_means_calibration": grid_distortions,
        "selected_angular_levels": levels,
        "selected_angular_step_radians": 2.0 * math.pi / levels,
        "eta_values": args.eta_values,
        "noise_sigma_rule": "eta * median checkpoint RMS over calibration TRAIN rows",
        "same_noise_vector_used_for_both_algorithms": True,
        "per_model_csv_sha256": sha256_file(per_model_path),
        "notes": [
            "The selected angular level is chosen only on the calibration TRAIN subset to match scalar-QIM mean relative-L2 distortion.",
            "The diagnostic subset is disjoint and is also drawn only from TRAIN.",
            "The angular encoder preserves each selected pair radius; layer squared-L2 norms are therefore preserved up to float32 rounding.",
            "No detector training, host-accuracy evaluation, validation access or TEST access is performed.",
            "This is a candidate method; novelty is not established by this pilot.",
        ],
    }
    (output / "lepa_qim_train_pilot_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"E5 LEPA-QIM TRAIN-ONLY PILOT OK: calibration={len(calibration_ids)}, "
        f"diagnostic={len(diagnostic_ids)}, selected angular levels={levels}"
    )
    print(f"Output: {output}")
    print("No validation/test vectors were read; no detector was trained.")


def parse_int_list(value: str) -> list[int]:
    try:
        values = [int(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("levels-grid must be comma-separated integers") from exc
    if not values or len(values) != len(set(values)) or any(x < 4 or x > 8192 for x in values):
        raise argparse.ArgumentTypeError("levels-grid must be unique integers in [4,8192]")
    return values


def parse_float_list(value: str) -> list[float]:
    try:
        values = [float(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("eta-values must be comma-separated numbers") from exc
    if not values or len(values) != len(set(values)) or any(not math.isfinite(x) or x < 0 for x in values):
        raise argparse.ArgumentTypeError("eta-values must be unique finite non-negative numbers")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--extraction-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calibration-models", type=int, default=128)
    parser.add_argument("--models", type=int, default=256)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--scalar-gamma", type=float, default=0.05)
    parser.add_argument("--levels-grid", default="64,80,96,112,128,160,192,256,320,512")
    parser.add_argument("--eta-values", default="0,0.005,0.01,0.02")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    args.levels_grid = parse_int_list(args.levels_grid)
    args.eta_values = parse_float_list(args.eta_values)
    if args.calibration_models < 8 or args.models < 8:
        parser.error("calibration-models and models must be >= 8")
    if args.bits < 1 or args.bits > 32 or args.repetitions < 1:
        parser.error("invalid bits/repetitions")
    if args.scalar_gamma <= 0 or not math.isfinite(args.scalar_gamma):
        parser.error("scalar-gamma must be finite and positive")
    return args


if __name__ == "__main__":
    run(parse_args())
