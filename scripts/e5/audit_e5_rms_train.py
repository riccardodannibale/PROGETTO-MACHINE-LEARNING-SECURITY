#!/usr/bin/env python3
"""TRAIN-only audit of per-checkpoint RMS for E5 v2.

This diagnostic reads only rows assigned to the frozen E5 TRAIN split.
It does not load validation/test weight vectors, train detectors, or alter
any frozen protocol. Outputs are local artifacts; do not commit raw per-row
measurements unless they are needed for a reported aggregate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.e5.run_e5_hyprand_v2 import load_inputs  # noqa: E402


def summarize(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a non-empty finite vector")
    q = np.quantile(x, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    names = ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max")
    out = {name: float(value) for name, value in zip(names, q)}
    out.update(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)) if x.size > 1 else 0.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--e5-v1-reference-rms",
        type=float,
        default=0.1107339084449532,
        help="Published E5 v1 TRAIN pooled RMS, used only as a numeric comparator.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {out_dir}")

    weights, table, protocol, _support_path, weights_path, protocol_path = load_inputs(
        args.data_dir.expanduser().resolve(strict=True),
        args.manifest.expanduser().resolve(strict=True),
        args.protocol_dir.expanduser().resolve(strict=True),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    train = table.loc[table["split"].astype(str) == "train"].copy()
    rows = train["row_index"].to_numpy(dtype=np.int64)
    if len(rows) != 895 or len(np.unique(rows)) != len(rows):
        raise ValueError("Unexpected E5 TRAIN identity set")

    signature = protocol["source"].get("parameter_signature", [])
    layer_slices: list[tuple[str, int, int]] = []
    cursor = 0
    for item in signature:
        name = str(item["name"])
        size = int(np.prod(item["shape"], dtype=np.int64))
        if size < 1:
            raise ValueError(f"Invalid parameter group size for {name}")
        layer_slices.append((name, cursor, cursor + size))
        cursor += size
    if cursor != 2864 or len({name for name, _, _ in layer_slices}) != len(layer_slices):
        raise ValueError(f"Parameter signature does not partition 2,864 weights: {cursor}")

    # Read one TRAIN checkpoint at a time; validation/test rows are never indexed.
    records: list[dict] = []
    pooled_sum_sq = 0.0
    pooled_count = 0
    layer_sum_sq = {name: 0.0 for name, _, _ in layer_slices}
    for metadata in train.itertuples(index=False):
        row = int(metadata.row_index)
        vector = np.asarray(weights[row], dtype=np.float64)
        if vector.shape != (2864,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid TRAIN vector at row_index={row}")
        squares = np.square(vector)
        rms = float(np.sqrt(np.mean(squares, dtype=np.float64)))
        pooled_sum_sq += float(np.sum(squares, dtype=np.float64))
        pooled_count += int(vector.size)
        record = {
            "row_index": row,
            "model_id": str(metadata.model_id),
            "source_id": str(metadata.source_id),
            "checkpoint_rms": rms,
            "checkpoint_mean": float(np.mean(vector)),
            "checkpoint_std": float(np.std(vector)),
            "checkpoint_mean_abs": float(np.mean(np.abs(vector))),
            "checkpoint_max_abs": float(np.max(np.abs(vector))),
            "checkpoint_p99_abs": float(np.quantile(np.abs(vector), 0.99)),
            "checkpoint_min": float(np.min(vector)),
            "checkpoint_max": float(np.max(vector)),
            "sum_sq": float(np.sum(squares, dtype=np.float64)),
        }
        for name, start, stop in layer_slices:
            layer_weights = vector[start:stop]
            layer_sq = np.square(layer_weights)
            layer_sum_sq[name] += float(np.sum(layer_sq, dtype=np.float64))
            record[f"layer_rms::{name}"] = float(np.sqrt(np.mean(layer_sq, dtype=np.float64)))
        records.append(record)

    per_model = pd.DataFrame.from_records(records).sort_values("row_index")
    pooled_rms = float(np.sqrt(pooled_sum_sq / pooled_count))
    per_row_rms = per_model["checkpoint_rms"].to_numpy(dtype=np.float64)
    median_row_rms = float(np.median(per_row_rms))
    layer_summary = pd.DataFrame.from_records([
        {
            "parameter_group": name,
            "n_parameters": int(stop - start),
            "pooled_rms": float(np.sqrt(layer_sum_sq[name] / (len(per_model) * (stop - start)))),
            "median_checkpoint_rms": float(per_model[f"layer_rms::{name}"].median()),
            "p95_checkpoint_rms": float(per_model[f"layer_rms::{name}"].quantile(0.95)),
            "max_checkpoint_rms": float(per_model[f"layer_rms::{name}"].max()),
            "share_of_total_squared_energy": float(layer_sum_sq[name] / pooled_sum_sq),
        }
        for name, start, stop in layer_slices
    ])
    reference_v1 = float(args.e5_v1_reference_rms)
    if reference_v1 <= 0 or not np.isfinite(reference_v1):
        raise ValueError("E5 v1 reference RMS must be positive and finite")

    # Quantify how much of pooled squared energy is contributed by the largest
    # per-checkpoint RMS values. This is a diagnostic, not outlier deletion.
    ranked = per_model.sort_values("sum_sq", ascending=False).reset_index(drop=True)
    energy = ranked["sum_sq"].to_numpy(dtype=np.float64)
    total_energy = float(energy.sum())
    top_energy = {
        f"top_{k}_checkpoints_energy_fraction": float(energy[:k].sum() / total_energy)
        for k in (1, 5, 10, 25, 50)
    }
    source_summary = (
        per_model.groupby("source_id", as_index=False)
        .agg(n_checkpoints=("row_index", "size"),
             median_checkpoint_rms=("checkpoint_rms", "median"),
             mean_checkpoint_rms=("checkpoint_rms", "mean"),
             max_checkpoint_rms=("checkpoint_rms", "max"))
        .sort_values("median_checkpoint_rms", ascending=False)
    )

    summary = {
        "experiment_id": "e5_v2_train_rms_distribution_audit",
        "scope": "TRAIN only; each indexed weight vector belongs to frozen E5 TRAIN",
        "validation_rows_indexed": 0,
        "test_rows_indexed": 0,
        "n_train_checkpoints": int(len(per_model)),
        "n_parameters_per_checkpoint": 2864,
        "pooled_train_rms_recomputed": pooled_rms,
        "median_of_per_checkpoint_rms": median_row_rms,
        "per_checkpoint_rms_distribution": summarize(per_row_rms),
        "per_checkpoint_mean_abs_distribution": summarize(per_model["checkpoint_mean_abs"].to_numpy()),
        "per_checkpoint_max_abs_distribution": summarize(per_model["checkpoint_max_abs"].to_numpy()),
        "parameter_group_rms": layer_summary.to_dict("records"),
        "pooled_rms_over_e5_v1_reference_ratio": pooled_rms / reference_v1,
        "median_checkpoint_rms_over_e5_v1_reference_ratio": median_row_rms / reference_v1,
        "e5_v1_reference_rms": reference_v1,
        "top_checkpoint_energy_concentration": top_energy,
        "largest_checkpoint_by_rms": per_model.sort_values("checkpoint_rms", ascending=False)
            [["row_index", "model_id", "source_id", "checkpoint_rms"]].head(10).to_dict("records"),
        "largest_checkpoint_by_energy": ranked[
            ["row_index", "model_id", "source_id", "checkpoint_rms", "sum_sq"]
        ].head(10).to_dict("records"),
        "weights_sha256": protocol["source"]["weights_sha256"],
        "source_splits_sha256": protocol["source"]["source_splits_sha256"],
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "support_selection_sha256": protocol["support_selection"]["csv_sha256"],
        "pooled_rms_definition": "sqrt(sum of squared TRAIN weights / (895 * 2864))",
        "per_checkpoint_rms_definition": "sqrt(mean of squared float64 weights within one checkpoint)",
        "interpretation_note": (
            "Do not replace the frozen E5 v2 reference RMS or rerun detectors based on "
            "this audit. Use the distribution to determine whether the pooled scale is "
            "broadly representative or dominated by a small number of TRAIN checkpoints."
        ),
    }

    per_model.drop(columns=["sum_sq"]).to_csv(
        out_dir / "e5_v2_train_per_checkpoint_rms.csv", index=False, lineterminator="\n"
    )
    source_summary.to_csv(
        out_dir / "e5_v2_train_rms_by_source.csv", index=False, lineterminator="\n"
    )
    layer_summary.to_csv(
        out_dir / "e5_v2_train_rms_by_parameter_group.csv", index=False, lineterminator="\n"
    )
    (out_dir / "e5_v2_train_rms_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
