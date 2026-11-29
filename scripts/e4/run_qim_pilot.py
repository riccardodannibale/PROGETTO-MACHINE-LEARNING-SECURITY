#!/usr/bin/env python3
"""Run a TRAIN-only clean-channel pilot for scalar dithered QIM.

This pilot measures embedding distortion and exact payload recovery only. It
does not train/evaluate Model X-Ray, access validation/test weight vectors,
or measure noisy-channel robustness.
"""
from __future__ import annotations

import argparse
import csv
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
    ALGORITHM_ID,
    decode_qim,
    embed_qim,
    generate_inert_payload,
    relative_l2,
)
from scripts.e4.run_qim_awgn_pilot import DEFAULT_SCALE_MODE, SCALE_MODES, compute_train_reference_rms  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_ratios(value: str) -> list[float]:
    try:
        ratios = [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("delta ratios must be comma-separated numbers") from exc
    if not ratios or len(ratios) != len(set(ratios)) or any(not math.isfinite(x) or x <= 0 for x in ratios):
        raise argparse.ArgumentTypeError("delta ratios must be unique, finite and > 0")
    return ratios


def load_train_manifest(path: Path, n_weights: int) -> pd.DataFrame:
    table = pd.read_csv(path, dtype={"model_id": str, "checkpoint_sha256": str})
    required = {"row_index", "model_id", "checkpoint_sha256", "split"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"manifest missing required columns: {sorted(missing)}")
    if table["row_index"].duplicated().any() or table["model_id"].duplicated().any():
        raise ValueError("manifest contains duplicated row_index or model_id")
    if table["checkpoint_sha256"].duplicated().any():
        raise ValueError("manifest contains duplicated checkpoint SHA-256")
    expected_rows = list(range(n_weights))
    if sorted(table["row_index"].astype(int).tolist()) != expected_rows:
        raise ValueError("manifest row_index must cover weights.npy exactly from 0 to N-1")
    if set(table["split"].astype(str)) != {"train", "val", "test"}:
        raise ValueError("manifest must contain exactly train, val and test splits")
    # Only the TRAIN rows are returned. The pilot never indexes VAL/TEST vectors.
    train = table.loc[table["split"].astype(str) == "train"].copy()
    if len(train) < 20:
        raise ValueError("at least 20 E4 training checkpoints are required for the pilot")
    return train.sort_values("row_index").reset_index(drop=True)


def run(args: argparse.Namespace) -> None:
    weights_path = args.weights.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output}")

    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.ndim != 2 or weights.shape[1] != 2864 or weights.dtype != np.float32:
        raise ValueError(f"expected (N, 2864) float32 weights, got {weights.shape}/{weights.dtype}")
    if weights.shape[0] < 20:
        raise ValueError("at least 20 source checkpoints are required")

    train = load_train_manifest(manifest_path, weights.shape[0])
    train_ids = train["row_index"].to_numpy(dtype=np.int64)
    scale_mode = str(getattr(args, "scale_mode", DEFAULT_SCALE_MODE))
    reference_rms = compute_train_reference_rms(weights, train_ids, scale_mode=scale_mode)

    selection_rng = np.random.Generator(np.random.PCG64(args.seed))
    selected_positions = np.sort(selection_rng.choice(len(train), size=min(args.models, len(train)), replace=False))
    selected = train.iloc[selected_positions].copy()
    ratios = parse_ratios(args.delta_ratios)

    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for row in selected.itertuples(index=False):
        row_index = int(row.row_index)
        original = np.asarray(weights[row_index], dtype=np.float32).copy()
        if not np.isfinite(original).all():
            raise ValueError(f"non-finite host weights at row_index={row_index}")
        bits = generate_inert_payload(
            args.bits, master_seed=args.seed, repeat=args.repeat, row_index=row_index
        )
        for ratio in ratios:
            delta = ratio * reference_rms
            encoded = embed_qim(
                original,
                bits,
                delta=delta,
                repetitions=args.repetitions,
                master_seed=args.seed,
                repeat=args.repeat,
                row_index=row_index,
            )
            decoded = decode_qim(
                encoded,
                n_bits=args.bits,
                delta=delta,
                repetitions=args.repetitions,
                master_seed=args.seed,
                repeat=args.repeat,
                row_index=row_index,
            )
            bit_errors = int(np.count_nonzero(bits != decoded))
            delta_weights = encoded.astype(np.float64) - original.astype(np.float64)
            ulp = np.spacing(np.abs(original).astype(np.float32)).astype(np.float64)
            selected_positions_for_record = np.count_nonzero(delta_weights)
            records.append({
                "row_index": row_index,
                "model_id": str(row.model_id),
                "checkpoint_sha256": str(row.checkpoint_sha256),
                "source_split": "train",
                "repeat": args.repeat,
                "seed": args.seed,
                "n_bits": args.bits,
                "repetitions": args.repetitions,
                "scale_mode": scale_mode,
            "delta_ratio_gamma": ratio,
                "scale_mode": scale_mode,
                "scale_mode": scale_mode,
        "reference_rms_train_only": reference_rms,
                "delta_absolute": delta,
                "bit_errors": bit_errors,
                "ber": bit_errors / args.bits,
                "exact_recovery": int(bit_errors == 0),
                "relative_l2": relative_l2(original, encoded),
                "max_abs_delta": float(np.max(np.abs(delta_weights))),
                "changed_weights": int(selected_positions_for_record),
                "selected_weight_count": int(args.bits * args.repetitions),
                "max_weight_ulp_over_delta": float(np.max(ulp) / delta),
                "payload_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
                "all_finite": bool(np.isfinite(encoded).all()),
            })

    per_model_path = output / "qim_pilot_per_model.csv"
    summary_path = output / "qim_pilot_summary.csv"
    config_path = output / "qim_pilot_config.json"
    fields = list(records[0].keys())
    with per_model_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    summary_records = []
    for ratio in ratios:
        subset = [r for r in records if r["delta_ratio_gamma"] == ratio]
        summary_records.append({
            "delta_ratio_gamma": ratio,
            "delta_absolute": ratio * reference_rms,
            "n_models": len(subset),
            "mean_ber": float(np.mean([r["ber"] for r in subset])),
            "exact_recovery_rate": float(np.mean([r["exact_recovery"] for r in subset])),
            "mean_relative_l2": float(np.mean([r["relative_l2"] for r in subset])),
            "max_relative_l2": float(np.max([r["relative_l2"] for r in subset])),
            "mean_changed_weights": float(np.mean([r["changed_weights"] for r in subset])),
            "all_finite": bool(all(r["all_finite"] for r in subset)),
        })
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_records[0]))
        writer.writeheader()
        writer.writerows(summary_records)

    config = {
        "purpose": "E4_QIM clean-channel pilot; TRAIN split only; no detector training; no validation/test vectors read",
        "algorithm": ALGORITHM_ID,
        "weights_path_local_only": str(weights_path),
        "weights_sha256": sha256_file(weights_path),
        "manifest_sha256": sha256_file(manifest_path),
        "qim_module_sha256": sha256_file(Path(__file__).with_name("qim_embedding.py")),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "n_source_models": int(weights.shape[0]),
        "n_train_models": int(len(train)),
        "selected_train_row_indices": [int(x) for x in selected["row_index"].tolist()],
        "seed": args.seed,
        "repeat": args.repeat,
        "n_bits": args.bits,
        "repetitions": args.repetitions,
        "scale_mode": scale_mode,
        "delta_ratios_gamma": ratios,
        "reference_rms_train_only": reference_rms,
        "absolute_delta_values": [r * reference_rms for r in ratios],
        "noisy_channel_applied": False,
        "detector_trained": False,
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"QIM PILOT OK: {len(selected)} TRAIN checkpoints × {len(ratios)} delta values")
    print(f"Reference RMS (TRAIN only, scale_mode={scale_mode}): {reference_rms:.9g}")
    for row in summary_records:
        print(
            f"gamma={row['delta_ratio_gamma']:.4f} delta={row['delta_absolute']:.9g} "
            f"BER={row['mean_ber']:.4f} exact={row['exact_recovery_rate']:.3f} "
            f"relative_L2={row['mean_relative_l2']:.6f}"
        )
    print(f"Results: {output}")
    print("PILOT ONLY: no validation/test checkpoint vectors or detector scores were accessed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="E4 manifest with row_index/model_id/checkpoint_sha256/split")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", type=int, default=20)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--delta-ratios", default="0.02,0.05,0.10,0.20")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--scale-mode", choices=SCALE_MODES, default=DEFAULT_SCALE_MODE)
    args = parser.parse_args()
    if not 1 <= args.models <= 100:
        parser.error("--models must be between 1 and 100")
    if not 1 <= args.bits <= 32 or args.repetitions < 1:
        parser.error("invalid payload size or repetitions")
    if args.seed < 0 or args.repeat < 0:
        parser.error("seed and repeat must be non-negative")
    args.delta_ratios = ",".join(str(x) for x in parse_ratios(args.delta_ratios))
    run(args)


if __name__ == "__main__":
    main()
