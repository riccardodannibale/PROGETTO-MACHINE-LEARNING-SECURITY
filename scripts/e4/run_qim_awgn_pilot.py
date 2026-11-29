#!/usr/bin/env python3
"""Run a TRAIN-only AWGN channel pilot for scalar dithered QIM.

This pilot embeds inert payloads with QIM, applies identical i.i.d. AWGN
realizations (scaled to the TRAIN-only reference weight scale) to matched benign
and stego checkpoint pairs, and records BER, exact recovery, relative L2
distortion, finiteness checks, and full provenance hashes. It supports either
random TRAIN sampling (--models) or a stratified TRAIN selection manifest
(--selection-manifest) with per-RMS-band and fixed/random pool breakdowns. It
never accesses validation/test weight vectors or trains/evaluates Model X-Ray.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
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

CHANNEL_MODEL_ID = "iid-awgn-train-rms-scaled-v1"
SCALE_MODES = ("pooled-rms", "median-checkpoint-rms")
DEFAULT_SCALE_MODE = "pooled-rms"
RMS_BAND_CANDIDATE_COLUMNS = (
    "rms_band",
    "rms_fascia",
    "rms_bin",
    "rms_stratum",
    "rms_tier",
    "rms_bucket",
    "rms_group",
    "band",
    "stratum",
)
_POOL_ALIASES = {
    "fixed": "fixed_seed",
    "fixed_seed": "fixed_seed",
    "random": "random_seed",
    "random_seed": "random_seed",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def get_code_version(repo_root: Path) -> dict[str, object]:
    """Return git commit, branch, and dirty state if available."""
    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )
            return proc.stdout.strip()
        except Exception:
            return None

    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_commit": commit or "unknown",
        "git_branch": branch or "unknown",
        "git_worktree_dirty": None if status is None else bool(status),
    }


def parse_positive_ratios(value: str, *, label: str) -> list[float]:
    try:
        ratios = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be comma-separated numbers") from exc
    if not ratios or len(ratios) != len(set(ratios)) or any(not math.isfinite(x) or x <= 0.0 for x in ratios):
        raise argparse.ArgumentTypeError(f"{label} must be unique, finite and > 0")
    return ratios


def parse_nonnegative_ratios(value: str, *, label: str) -> list[float]:
    try:
        ratios = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be comma-separated numbers") from exc
    if not ratios or len(ratios) != len(set(ratios)) or any(not math.isfinite(x) or x < 0.0 for x in ratios):
        raise argparse.ArgumentTypeError(f"{label} must be unique, finite and >= 0")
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
    # Strict isolation: only TRAIN rows are returned; VAL/TEST vectors are never indexed.
    train = table.loc[table["split"].astype(str) == "train"].copy()
    if len(train) < 20:
        raise ValueError("at least 20 E4 training checkpoints are required for the pilot")
    return train.sort_values("row_index").reset_index(drop=True)


def normalize_pool_name(value: str) -> str:
    cleaned = str(value).strip()
    return _POOL_ALIASES.get(cleaned, cleaned or "unknown")


def ordered_pool_names(pools: set[str]) -> list[str]:
    priority = {"fixed_seed": 0, "random_seed": 1}
    return sorted(pools, key=lambda p: (priority.get(p, 99), p))


def load_selection_manifest(
    path: Path,
    train: pd.DataFrame,
    *,
    rms_band_column: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load and strictly validate a TRAIN-only stratified selection manifest."""
    sel = pd.read_csv(path, dtype=str)
    if sel.empty:
        raise ValueError("selection manifest is empty")
    if "row_index" not in sel.columns:
        raise ValueError("selection manifest missing required 'row_index' column")
    if sel["row_index"].isna().any():
        raise ValueError("selection manifest contains missing row_index values")
    try:
        row_indices = [int(str(v).strip()) for v in sel["row_index"].tolist()]
    except ValueError as exc:
        raise ValueError("selection manifest row_index values must be integers") from exc
    if len(set(row_indices)) != len(row_indices):
        raise ValueError("selection manifest contains duplicated row_index values")

    if rms_band_column is not None:
        if rms_band_column not in sel.columns:
            raise ValueError(
                f"selection manifest missing requested --rms-band-column {rms_band_column!r}; "
                f"available columns: {list(sel.columns)}"
            )
        band_col = rms_band_column
    else:
        matches = [col for col in RMS_BAND_CANDIDATE_COLUMNS if col in sel.columns]
        if len(matches) == 1:
            band_col = matches[0]
        elif not matches:
            raise ValueError(
                "selection manifest must contain an RMS band column "
                f"(one of {RMS_BAND_CANDIDATE_COLUMNS}) or specify --rms-band-column; "
                f"available columns: {list(sel.columns)}"
            )
        else:
            raise ValueError(
                f"selection manifest contains multiple candidate RMS band columns {matches}; "
                "specify --rms-band-column explicitly"
            )

    if sel[band_col].isna().any() or any(not str(v).strip() for v in sel[band_col].tolist()):
        raise ValueError(f"selection manifest contains empty values in {band_col!r}")

    if "split" in sel.columns:
        splits = {str(v).strip() for v in sel["split"].fillna("").tolist()}
        if splits != {"train"}:
            raise ValueError(
                f"selection manifest must reference 'train' split only, got {sorted(splits)}"
            )

    train_by_row = train.set_index("row_index", verify_integrity=True)
    missing_from_train = [idx for idx in row_indices if idx not in train_by_row.index]
    if missing_from_train:
        raise ValueError(
            "selection manifest contains row_index values outside TRAIN split: "
            f"{missing_from_train[:10]}"
        )

    matched = train_by_row.loc[row_indices].copy()
    matched["rms_band"] = [str(v).strip() for v in sel[band_col].tolist()]

    for col in ("model_id", "checkpoint_sha256"):
        if col in sel.columns and col in matched.columns:
            provided = [str(v).strip() for v in sel[col].fillna("").tolist()]
            expected = [str(v).strip() for v in matched[col].tolist()]
            for r_idx, prov, exp in zip(row_indices, provided, expected):
                if prov and prov != exp:
                    raise ValueError(
                        f"selection manifest {col} mismatch at row_index={r_idx}: "
                        f"got {prov!r}, expected {exp!r}"
                    )

    if "source_pool" in matched.columns:
        matched["source_pool"] = [normalize_pool_name(v) for v in matched["source_pool"].tolist()]
        if "source_pool" in sel.columns:
            provided_pools = [str(v).strip() for v in sel["source_pool"].fillna("").tolist()]
            for r_idx, prov, exp in zip(row_indices, provided_pools, matched["source_pool"].tolist()):
                if prov and normalize_pool_name(prov) != exp:
                    raise ValueError(
                        f"selection manifest source_pool mismatch at row_index={r_idx}: "
                        f"got {prov!r}, expected {exp!r}"
                    )
    elif "source_pool" in sel.columns:
        matched["source_pool"] = [
            normalize_pool_name(v) for v in sel["source_pool"].fillna("").tolist()
        ]
    else:
        matched["source_pool"] = "unknown"

    matched = matched.reset_index().sort_values("row_index").reset_index(drop=True)
    return matched, band_col


def summarize_selected_counts(selected: pd.DataFrame) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for band in sorted({str(v) for v in selected["rms_band"].tolist()}):
        band_df = selected.loc[selected["rms_band"].astype(str) == band]
        pool_counts = {"all": int(len(band_df))}
        for pool in ordered_pool_names({str(v) for v in band_df["source_pool"].tolist()}):
            pool_counts[pool] = int((band_df["source_pool"].astype(str) == pool).sum())
        counts[band] = pool_counts
    return counts


def compute_train_reference_rms(
    weights: np.ndarray, train_ids: np.ndarray, *, scale_mode: str = DEFAULT_SCALE_MODE
) -> float:
    """Compute TRAIN-only reference scale ('pooled-rms' or 'median-checkpoint-rms')."""
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unsupported scale_mode {scale_mode!r}")
    if train_ids.ndim != 1 or train_ids.size == 0:
        raise ValueError("train_ids must be a non-empty 1D array")
    train_weights = np.asarray(weights[train_ids], dtype=np.float64)
    if not np.isfinite(train_weights).all():
        raise ValueError("training weights contain non-finite values")
    if scale_mode == "pooled-rms":
        rms = float(np.sqrt(np.mean(np.square(train_weights), dtype=np.float64)))
    else:
        rms = float(np.median(np.sqrt(np.mean(np.square(train_weights), axis=1, dtype=np.float64))))
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError("invalid training-only reference RMS")
    return rms


def _derive_channel_seed(*, master_seed: int, repeat: int, row_index: int, noise_ratio: float) -> int:
    if master_seed < 0 or repeat < 0 or row_index < 0:
        raise ValueError("master_seed, repeat and row_index must be non-negative")
    if not math.isfinite(noise_ratio) or noise_ratio < 0.0:
        raise ValueError("noise_ratio must be finite and >= 0")
    material = (
        f"{CHANNEL_MODEL_ID}|awgn|{master_seed}|{repeat}|{row_index}|{float(noise_ratio):.12g}"
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(material).digest()[:16], "big")


def sample_awgn(
    n_weights: int,
    *,
    sigma: float,
    master_seed: int,
    repeat: int,
    row_index: int,
    noise_ratio: float,
) -> np.ndarray:
    """Sample deterministic i.i.d. N(0, sigma^2) noise in float64."""
    if n_weights <= 0:
        raise ValueError("n_weights must be positive")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and >= 0")
    if sigma == 0.0:
        return np.zeros(n_weights, dtype=np.float64)
    seed = _derive_channel_seed(
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
        noise_ratio=noise_ratio,
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    noise = rng.normal(loc=0.0, scale=float(sigma), size=n_weights)
    if not np.isfinite(noise).all():
        raise FloatingPointError("sampled AWGN contains non-finite values")
    return noise


def apply_awgn(weights: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Apply additive float64 noise and return a new finite float32 vector."""
    carrier = np.asarray(weights)
    if carrier.ndim != 1 or carrier.dtype != np.float32:
        raise ValueError("weights must be a 1D float32 vector")
    if noise.shape != carrier.shape or noise.dtype != np.float64:
        raise ValueError("noise must be a 1D float64 vector matching weights shape")
    if not np.isfinite(carrier).all() or not np.isfinite(noise).all():
        raise ValueError("weights and noise must contain only finite values")
    noisy = (carrier.astype(np.float64) + noise).astype(np.float32)
    if not np.isfinite(noisy).all():
        raise FloatingPointError("noisy weights contain non-finite float32 values")
    return noisy


def _aggregate_awgn_subset(
    subset: list[dict],
    *,
    scale_mode: str,
    delta_ratio: float,
    noise_ratio: float,
    reference_rms: float,
    rms_band: str | None = None,
    source_pool: str | None = None,
) -> dict:
    row: dict[str, object] = {"scale_mode": scale_mode}
    if rms_band is not None:
        row["rms_band"] = rms_band
    if source_pool is not None:
        row["source_pool"] = source_pool
    row.update({
        "delta_ratio_gamma": delta_ratio,
        "noise_ratio_eta": noise_ratio,
        "delta_absolute": delta_ratio * reference_rms,
        "noise_sigma_target": noise_ratio * reference_rms,
        "n_models": len(subset),
    })
    if rms_band is not None:
        row["mean_checkpoint_rms"] = float(np.mean([r["checkpoint_rms"] for r in subset]))
        row["median_checkpoint_rms"] = float(np.median([r["checkpoint_rms"] for r in subset]))
    row.update({
        "mean_ber": float(np.mean([r["ber"] for r in subset])),
        "exact_recovery_rate": float(np.mean([r["exact_recovery"] for r in subset])),
        "mean_benign_blind_ber": float(np.mean([r["benign_blind_ber"] for r in subset])),
        "mean_stego_clean_relative_l2": float(np.mean([r["stego_clean_relative_l2"] for r in subset])),
        "mean_benign_noisy_relative_l2": float(np.mean([r["benign_noisy_relative_l2"] for r in subset])),
        "mean_stego_noisy_vs_stego_relative_l2": float(
            np.mean([r["stego_noisy_vs_stego_relative_l2"] for r in subset])
        ),
        "mean_stego_noisy_vs_benign_relative_l2": float(
            np.mean([r["stego_noisy_vs_benign_relative_l2"] for r in subset])
        ),
        "max_stego_noisy_vs_benign_relative_l2": float(
            np.max([r["stego_noisy_vs_benign_relative_l2"] for r in subset])
        ),
        "all_finite": bool(all(r["all_finite"] for r in subset)),
    })
    return row


def run(args: argparse.Namespace) -> None:
    weights_path = args.weights.expanduser().resolve(strict=True)
    manifest_path = args.manifest.expanduser().resolve(strict=True)
    selection_manifest_arg = getattr(args, "selection_manifest", None)
    selection_manifest_path = (
        Path(selection_manifest_arg).expanduser().resolve(strict=True)
        if selection_manifest_arg is not None
        else None
    )
    rms_band_column_arg = getattr(args, "rms_band_column", None)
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

    if selection_manifest_path is not None:
        selected, resolved_band_col = load_selection_manifest(
            selection_manifest_path,
            train,
            rms_band_column=rms_band_column_arg,
        )
        selection_mode = "selection-manifest"
    else:
        n_models = 20 if getattr(args, "models", None) is None else int(args.models)
        selection_rng = np.random.Generator(np.random.PCG64(args.seed))
        selected_positions = np.sort(
            selection_rng.choice(len(train), size=min(n_models, len(train)), replace=False)
        )
        selected = train.iloc[selected_positions].copy()
        selected["rms_band"] = "unstratified"
        if "source_pool" in selected.columns:
            selected["source_pool"] = [normalize_pool_name(v) for v in selected["source_pool"].tolist()]
        else:
            selected["source_pool"] = "unknown"
        resolved_band_col = None
        selection_mode = "random-train-sample"

    delta_ratios = parse_positive_ratios(args.delta_ratios, label="delta-ratios")
    noise_ratios = parse_nonnegative_ratios(args.noise_ratios, label="noise-ratios")

    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for row in selected.itertuples(index=False):
        row_index = int(row.row_index)
        source_pool = str(row.source_pool)
        rms_band = str(row.rms_band)
        benign = np.asarray(weights[row_index], dtype=np.float32).copy()
        if not np.isfinite(benign).all():
            raise ValueError(f"non-finite host weights at row_index={row_index}")
        checkpoint_rms = float(np.sqrt(np.mean(np.square(benign.astype(np.float64)), dtype=np.float64)))
        bits = generate_inert_payload(
            args.bits, master_seed=args.seed, repeat=args.repeat, row_index=row_index
        )
        payload_sha = hashlib.sha256(bits.tobytes()).hexdigest()

        # Pre-generate one noise realization per (checkpoint, noise_ratio) so benign
        # and stego receive the exact same noise vector epsilon for every pair.
        noise_by_ratio: dict[float, tuple[float, np.ndarray, np.ndarray]] = {}
        for noise_ratio in noise_ratios:
            sigma = noise_ratio * reference_rms
            noise = sample_awgn(
                benign.size,
                sigma=sigma,
                master_seed=args.seed,
                repeat=args.repeat,
                row_index=row_index,
                noise_ratio=noise_ratio,
            )
            benign_noisy = apply_awgn(benign, noise)
            noise_by_ratio[noise_ratio] = (sigma, noise, benign_noisy)

        for delta_ratio in delta_ratios:
            delta = delta_ratio * reference_rms
            stego = embed_qim(
                benign,
                bits,
                delta=delta,
                repetitions=args.repetitions,
                master_seed=args.seed,
                repeat=args.repeat,
                row_index=row_index,
            )
            stego_clean_rel_l2 = relative_l2(benign, stego)

            for noise_ratio in noise_ratios:
                sigma, noise, benign_noisy = noise_by_ratio[noise_ratio]
                stego_noisy = apply_awgn(stego, noise)

                decoded_stego = decode_qim(
                    stego_noisy,
                    n_bits=args.bits,
                    delta=delta,
                    repetitions=args.repetitions,
                    master_seed=args.seed,
                    repeat=args.repeat,
                    row_index=row_index,
                )
                decoded_benign = decode_qim(
                    benign_noisy,
                    n_bits=args.bits,
                    delta=delta,
                    repetitions=args.repetitions,
                    master_seed=args.seed,
                    repeat=args.repeat,
                    row_index=row_index,
                )
                bit_errors = int(np.count_nonzero(bits != decoded_stego))
                benign_bit_errors = int(np.count_nonzero(bits != decoded_benign))
                benign_finite = bool(np.isfinite(benign_noisy).all())
                stego_finite = bool(np.isfinite(stego_noisy).all())
                if not (benign_finite and stego_finite):
                    raise FloatingPointError(f"non-finite noisy weights at row_index={row_index}")

                records.append({
                    "row_index": row_index,
                    "model_id": str(row.model_id),
                    "source_pool": source_pool,
                    "rms_band": rms_band,
                    "checkpoint_sha256": str(row.checkpoint_sha256),
                    "source_split": "train",
                    "checkpoint_rms": checkpoint_rms,
                    "repeat": args.repeat,
                    "seed": args.seed,
                    "n_bits": args.bits,
                    "repetitions": args.repetitions,
                    "delta_ratio_gamma": delta_ratio,
                    "noise_ratio_eta": noise_ratio,
                    "scale_mode": scale_mode,
                    "reference_rms_train_only": reference_rms,
                    "delta_absolute": delta,
                    "noise_sigma_target": sigma,
                    "noise_rms_realized": float(np.sqrt(np.mean(np.square(noise), dtype=np.float64))),
                    "bit_errors": bit_errors,
                    "ber": bit_errors / args.bits,
                    "exact_recovery": int(bit_errors == 0),
                    "benign_blind_ber": benign_bit_errors / args.bits,
                    "stego_clean_relative_l2": stego_clean_rel_l2,
                    "benign_noisy_relative_l2": relative_l2(benign, benign_noisy),
                    "stego_noisy_vs_stego_relative_l2": relative_l2(stego, stego_noisy),
                    "stego_noisy_vs_benign_relative_l2": relative_l2(benign, stego_noisy),
                    "noisy_pair_relative_l2": relative_l2(benign_noisy, stego_noisy),
                    "payload_sha256": payload_sha,
                    "benign_all_finite": benign_finite,
                    "stego_all_finite": stego_finite,
                    "all_finite": bool(benign_finite and stego_finite),
                })

    per_model_path = output / "qim_awgn_pilot_per_model.csv"
    summary_path = output / "qim_awgn_pilot_summary.csv"
    stratified_summary_path = output / "qim_awgn_pilot_stratified_summary.csv"
    config_path = output / "qim_awgn_pilot_config.json"

    with per_model_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary_records = []
    for delta_ratio in delta_ratios:
        for noise_ratio in noise_ratios:
            subset = [
                r for r in records
                if r["delta_ratio_gamma"] == delta_ratio and r["noise_ratio_eta"] == noise_ratio
            ]
            summary_records.append(
                _aggregate_awgn_subset(
                    subset,
                    scale_mode=scale_mode,
                    delta_ratio=delta_ratio,
                    noise_ratio=noise_ratio,
                    reference_rms=reference_rms,
                )
            )

    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_records[0].keys()))
        writer.writeheader()
        writer.writerows(summary_records)

    bands = sorted({str(r["rms_band"]) for r in records})
    pools = ordered_pool_names({str(r["source_pool"]) for r in records})
    pool_groups = ["all", *pools]
    stratified_records = []
    for band in bands:
        for pool_group in pool_groups:
            for delta_ratio in delta_ratios:
                for noise_ratio in noise_ratios:
                    subset = [
                        r for r in records
                        if r["rms_band"] == band
                        and (pool_group == "all" or r["source_pool"] == pool_group)
                        and r["delta_ratio_gamma"] == delta_ratio
                        and r["noise_ratio_eta"] == noise_ratio
                    ]
                    if not subset:
                        continue
                    stratified_records.append(
                        _aggregate_awgn_subset(
                            subset,
                            scale_mode=scale_mode,
                            delta_ratio=delta_ratio,
                            noise_ratio=noise_ratio,
                            reference_rms=reference_rms,
                            rms_band=band,
                            source_pool=pool_group,
                        )
                    )

    with stratified_summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stratified_records[0].keys()))
        writer.writeheader()
        writer.writerows(stratified_records)

    config = {
        "purpose": "E4_QIM_AWGN pilot; TRAIN split only; paired benign/stego noise; no detector training; no validation/test vectors read",
        "algorithm": ALGORITHM_ID,
        "channel_model": CHANNEL_MODEL_ID,
        "code_version": get_code_version(PROJECT_ROOT),
        "weights_path_local_only": str(weights_path),
        "manifest_path_local_only": str(manifest_path),
        "selection_mode": selection_mode,
        "selection_manifest_path_local_only": (
            str(selection_manifest_path) if selection_manifest_path is not None else None
        ),
        "selection_manifest_sha256": (
            sha256_file(selection_manifest_path) if selection_manifest_path is not None else None
        ),
        "rms_band_column": resolved_band_col,
        "selected_rms_bands": bands,
        "selected_counts_by_band_and_pool": summarize_selected_counts(selected),
        "weights_sha256": sha256_file(weights_path),
        "manifest_sha256": sha256_file(manifest_path),
        "qim_module_sha256": sha256_file(Path(__file__).with_name("qim_embedding.py")),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "n_source_models": int(weights.shape[0]),
        "n_train_models": int(len(train)),
        "n_selected_models": int(len(selected)),
        "selected_train_row_indices": [int(x) for x in selected["row_index"].tolist()],
        "seed": args.seed,
        "repeat": args.repeat,
        "n_bits": args.bits,
        "repetitions": args.repetitions,
        "scale_mode": scale_mode,
        "delta_ratios_gamma": delta_ratios,
        "noise_ratios_eta": noise_ratios,
        "reference_rms_train_only": reference_rms,
        "absolute_delta_values": [r * reference_rms for r in delta_ratios],
        "absolute_noise_sigma_values": [r * reference_rms for r in noise_ratios],
        "same_noise_realization_per_pair": True,
        "noisy_channel_applied": True,
        "detector_trained": False,
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"QIM AWGN PILOT OK ({selection_mode}): {len(selected)} TRAIN checkpoints × "
        f"{len(delta_ratios)} delta × {len(noise_ratios)} noise levels"
    )
    print(f"Reference RMS (TRAIN only, scale_mode={scale_mode}): {reference_rms:.9g}")
    for row in summary_records:
        print(
            f"gamma={row['delta_ratio_gamma']:.4f} eta={row['noise_ratio_eta']:.4f} "
            f"sigma={row['noise_sigma_target']:.9g} BER={row['mean_ber']:.4f} "
            f"exact={row['exact_recovery_rate']:.3f} "
            f"rel_L2(stego_noisy,benign)={row['mean_stego_noisy_vs_benign_relative_l2']:.6f}"
        )
    print(f"Results: {output}")
    print("PILOT ONLY: no validation/test checkpoint vectors or detector scores were accessed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="E4 manifest with row_index/model_id/checkpoint_sha256/split")
    parser.add_argument("--selection-manifest", type=Path, default=None,
                        help="Optional TRAIN-only stratified selection manifest with row_index and RMS band")
    parser.add_argument("--rms-band-column", default=None,
                        help="Optional RMS band column name in --selection-manifest")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", type=int, default=None)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--delta-ratios", default="0.02,0.05,0.10,0.20")
    parser.add_argument("--noise-ratios", default="0.0,0.005,0.01,0.02,0.05")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--scale-mode", choices=SCALE_MODES, default=DEFAULT_SCALE_MODE)
    args = parser.parse_args()
    if args.selection_manifest is not None and args.models is not None:
        parser.error("--models cannot be combined with --selection-manifest")
    if args.selection_manifest is None:
        if args.models is None:
            args.models = 20
        if not 1 <= args.models <= 100:
            parser.error("--models must be between 1 and 100")
    if not 1 <= args.bits <= 32 or args.repetitions < 1:
        parser.error("invalid payload size or repetitions")
    if args.seed < 0 or args.repeat < 0:
        parser.error("seed and repeat must be non-negative")
    args.delta_ratios = ",".join(str(x) for x in parse_positive_ratios(args.delta_ratios, label="delta-ratios"))
    args.noise_ratios = ",".join(str(x) for x in parse_nonnegative_ratios(args.noise_ratios, label="noise-ratios"))
    run(args)


if __name__ == "__main__":
    main()
