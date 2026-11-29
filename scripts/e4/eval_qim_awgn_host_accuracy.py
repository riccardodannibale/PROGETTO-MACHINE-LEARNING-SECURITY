#!/usr/bin/env python3
"""Evaluate TRAIN-only host CNN task accuracy before and after QIM and AWGN.

Reconstructs each sampled TRAIN SmallZooCNN checkpoint from its source directory,
verifies checkpoint SHA-256 and bit-exact weight agreement with weights.npy, and
evaluates STL-10 image classification accuracy across four matched conditions:
benign, stego (QIM), benign + AWGN, and stego + AWGN (using the identical noise
realization per checkpoint and noise level).

Supports either random TRAIN sampling (--models) or a stratified TRAIN
selection manifest (--selection-manifest), producing stratified breakdowns by
RMS band and source pool (all, fixed_seed, random_seed). Does NOT modify RMS
normalization, does NOT declare eta values definitive, does NOT access
validation/test checkpoint vectors, and does NOT train or evaluate Model X-Ray.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset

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
from scripts.e4.run_qim_awgn_pilot import (  # noqa: E402
    CHANNEL_MODEL_ID,
    DEFAULT_SCALE_MODE,
    SCALE_MODES,
    apply_awgn,
    compute_train_reference_rms,
    get_code_version,
    load_selection_manifest,
    load_train_manifest,
    normalize_pool_name,
    ordered_pool_names,
    parse_nonnegative_ratios,
    parse_positive_ratios,
    sample_awgn,
    sha256_file,
    summarize_selected_counts,
)

ACT: dict[str, type[nn.Module]] = {
    "leakyrelu": nn.LeakyReLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "elu": nn.ELU,
}


class SmallZooCNN(nn.Module):
    """Structural reconstruction of the GHRP Small CNN Zoo architecture."""

    def __init__(self, *, activation: str, dropout: float):
        super().__init__()
        if activation not in ACT:
            raise ValueError(f"Unknown model::nlin {activation!r}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"Invalid model::dropout {dropout!r}")
        self.dropout = float(dropout)
        act_cls = ACT[activation]
        self.module_list = nn.ModuleList([
            nn.Conv2d(3, 8, 5),
            nn.MaxPool2d(2, 2),
            act_cls(),
            nn.Conv2d(8, 6, 5),
            nn.MaxPool2d(2, 2),
            act_cls(),
            nn.Conv2d(6, 4, 2),
            act_cls(),
            nn.Flatten(),
            nn.Linear(36, 20),
            act_cls(),
            nn.Linear(20, 10),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, layer in enumerate(self.module_list):
            x = layer(x)
            if self.dropout > 0.0 and idx in (2, 5, 10):
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


def resolve_pool_source_root(extraction_dir: Path, *, pool_label: str) -> tuple[Path, list[tuple[str, tuple[int, ...]]]]:
    summary_path = extraction_dir.expanduser().resolve(strict=True) / "extraction_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"{pool_label}: missing extraction_summary.json in {extraction_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    source_root_raw = summary.get("source_root")
    if not source_root_raw:
        raise ValueError(f"{pool_label}: extraction_summary.json missing source_root")
    source_root = Path(source_root_raw).expanduser().resolve(strict=True)
    raw_sig = summary.get("parameter_signature")
    if not isinstance(raw_sig, list) or not raw_sig:
        raise ValueError(f"{pool_label}: extraction_summary.json missing parameter_signature")
    signature = [(str(item["name"]), tuple(int(d) for d in item["shape"])) for item in raw_sig]
    return source_root, signature


def load_val_images_only(
    dataset_path: Path, *, count: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Load preprocessed STL-10 valset images/labels safely with weights_only=True."""
    serialization = torch.serialization
    if not all(
        hasattr(serialization, name)
        for name in ("add_safe_globals", "get_safe_globals", "clear_safe_globals")
    ):
        raise RuntimeError("required torch.serialization safe globals API unavailable")
    previous = list(serialization.get_safe_globals())
    try:
        serialization.add_safe_globals([TensorDataset])
        obj = torch.load(dataset_path, map_location="cpu", weights_only=True)
    finally:
        serialization.clear_safe_globals()
        serialization.add_safe_globals(previous)

    if type(obj) is not dict or "valset" not in obj or type(obj["valset"]) is not TensorDataset:
        raise RuntimeError("dataset.pt does not contain expected TensorDataset 'valset'")
    valset = obj["valset"]
    if len(valset.tensors) != 2:
        raise RuntimeError("valset must contain (images, labels)")
    images, labels = valset.tensors
    if (
        images.ndim != 4
        or tuple(images.shape[1:]) != (3, 28, 28)
        or images.dtype != torch.float32
        or labels.dtype != torch.int64
        or labels.ndim != 1
        or images.shape[0] != labels.shape[0]
        or images.shape[0] < count
    ):
        raise RuntimeError(
            f"unexpected valset shape/dtype: {tuple(images.shape)}/{images.dtype}, "
            f"{tuple(labels.shape)}/{labels.dtype}"
        )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    sample_indices = torch.randperm(len(images), generator=gen)[:count].sort().values
    x = images[sample_indices].contiguous()
    y = labels[sample_indices].contiguous()
    if (
        not bool(torch.isfinite(x).all())
        or float(x.min()) < -1.00001
        or float(x.max()) > 1.00001
        or not bool(((y >= 0) & (y < 10)).all())
    ):
        raise RuntimeError("STL-10 image normalization or class labels out of expected range")
    return x, y, sample_indices, int(len(images))


def reshaped_state_from_flat(template: dict[str, torch.Tensor], flat: np.ndarray) -> OrderedDict[str, torch.Tensor]:
    if flat.shape != (2864,) or flat.dtype != np.float32 or not np.isfinite(flat).all():
        raise ValueError("expected finite 2864-dimensional float32 vector")
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    offset = 0
    for name, tensor in template.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise ValueError("unexpected state_dict entry")
        numel = tensor.numel()
        out[name] = torch.from_numpy(flat[offset : offset + numel].reshape(tuple(tensor.shape)).copy())
        offset += numel
    if offset != flat.size:
        raise ValueError(f"parameter count mismatch: {offset} vs {flat.size}")
    return out


def evaluate_model(
    net: nn.Module,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    batch_size: int = 64,
) -> tuple[int, int, float]:
    net.load_state_dict(state, strict=True)
    net.eval()
    correct = 0
    total_loss = 0.0
    n_total = int(y.shape[0])
    with torch.inference_mode():
        for start in range(0, n_total, batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = net(xb)
            if logits.ndim != 2 or logits.shape[1] != 10 or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("network produced non-finite or invalid logits")
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
    return correct, n_total, total_loss / n_total


def summarize_rms_distribution(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
        "pooled_rms": float(np.sqrt(np.mean(np.square(arr), dtype=np.float64))),
    }


def _aggregate_host_subset(
    subset: list[dict],
    *,
    scale_mode: str,
    delta_ratio: float,
    noise_ratio: float,
    reference_rms: float,
    n_images: int,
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
        "n_images_per_model": n_images,
    })
    if rms_band is not None:
        row["mean_checkpoint_rms"] = float(np.mean([r["checkpoint_rms"] for r in subset]))
        row["median_checkpoint_rms"] = float(np.median([r["checkpoint_rms"] for r in subset]))
    row.update({
        "mean_benign_accuracy": float(np.mean([r["benign_accuracy"] for r in subset])),
        "mean_stego_accuracy": float(np.mean([r["stego_accuracy"] for r in subset])),
        "mean_benign_awgn_accuracy": float(np.mean([r["benign_awgn_accuracy"] for r in subset])),
        "mean_stego_awgn_accuracy": float(np.mean([r["stego_awgn_accuracy"] for r in subset])),
        "mean_acc_delta_stego_vs_benign": float(np.mean([r["acc_delta_stego_vs_benign"] for r in subset])),
        "mean_acc_delta_benign_awgn_vs_benign": float(
            np.mean([r["acc_delta_benign_awgn_vs_benign"] for r in subset])
        ),
        "mean_acc_delta_stego_awgn_vs_benign": float(
            np.mean([r["acc_delta_stego_awgn_vs_benign"] for r in subset])
        ),
        "mean_acc_delta_stego_awgn_vs_benign_awgn": float(
            np.mean([r["acc_delta_stego_awgn_vs_benign_awgn"] for r in subset])
        ),
        "mean_ber": float(np.mean([r["ber"] for r in subset])),
        "exact_recovery_rate": float(np.mean([r["exact_recovery"] for r in subset])),
        "mean_stego_clean_relative_l2": float(np.mean([r["stego_clean_relative_l2"] for r in subset])),
        "mean_benign_noisy_relative_l2": float(np.mean([r["benign_noisy_relative_l2"] for r in subset])),
        "mean_stego_noisy_vs_stego_relative_l2": float(
            np.mean([r["stego_noisy_vs_stego_relative_l2"] for r in subset])
        ),
        "mean_stego_noisy_vs_benign_relative_l2": float(
            np.mean([r["stego_noisy_vs_benign_relative_l2"] for r in subset])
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
    dataset_path = args.dataset.expanduser().resolve(strict=True)
    output = args.out_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output}")

    fixed_root, fixed_sig = resolve_pool_source_root(args.fixed_extraction_dir, pool_label="fixed_seed")
    random_root, random_sig = resolve_pool_source_root(args.random_extraction_dir, pool_label="random_seed")
    if fixed_sig != random_sig:
        raise ValueError("fixed_seed and random_seed parameter signatures differ")
    expected_signature = fixed_sig
    source_roots = {"fixed_seed": fixed_root, "random_seed": random_root}

    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.ndim != 2 or weights.shape[1] != 2864 or weights.dtype != np.float32:
        raise ValueError(f"expected (N, 2864) float32 weights, got {weights.shape}/{weights.dtype}")

    train = load_train_manifest(manifest_path, weights.shape[0])
    required_extra = {"source_pool", "source_model_id", "checkpoint_relpath"}
    missing_extra = required_extra - set(train.columns)
    if missing_extra:
        raise ValueError(f"manifest missing required columns for checkpoint reconstruction: {sorted(missing_extra)}")

    train_ids = train["row_index"].to_numpy(dtype=np.int64)
    # Keep exact same TRAIN-only reference scale across all TRAIN checkpoints.
    scale_mode = str(getattr(args, "scale_mode", DEFAULT_SCALE_MODE))
    reference_rms = compute_train_reference_rms(weights, train_ids, scale_mode=scale_mode)

    # Read-only diagnostic distribution of per-checkpoint RMS across TRAIN checkpoints.
    train_matrix = np.asarray(weights[train_ids], dtype=np.float64)
    per_model_rms = np.sqrt(np.mean(np.square(train_matrix), axis=1, dtype=np.float64))
    del train_matrix
    rms_diagnostics = {
        "train_all": summarize_rms_distribution(per_model_rms),
        "train_fixed_seed": summarize_rms_distribution(
            per_model_rms[train["source_pool"].astype(str).to_numpy() == "fixed_seed"]
        ),
        "train_random_seed": summarize_rms_distribution(
            per_model_rms[train["source_pool"].astype(str).to_numpy() == "random_seed"]
        ),
    }

    x, y, sample_indices, valset_total = load_val_images_only(
        dataset_path, count=args.n_images, seed=args.image_seed
    )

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
        selected["source_pool"] = [normalize_pool_name(v) for v in selected["source_pool"].tolist()]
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
        if source_pool not in source_roots:
            raise ValueError(f"unknown source_pool {source_pool!r} at row_index={row_index}")
        root = source_roots[source_pool]
        source_model_rel = Path(str(row.source_model_id))
        ckpt_rel = Path(str(row.checkpoint_relpath))
        if (
            source_model_rel.is_absolute()
            or ckpt_rel.is_absolute()
            or ".." in source_model_rel.parts
            or ".." in ckpt_rel.parts
        ):
            raise RuntimeError(f"unexpected checkpoint path traversal at row_index={row_index}")
        model_dir = (root / source_model_rel).resolve(strict=True)
        ckpt_path = (root / ckpt_rel).resolve(strict=True)
        if not ckpt_path.is_relative_to(model_dir):
            raise RuntimeError(f"checkpoint path escapes model directory at row_index={row_index}")
        if sha256_file(ckpt_path) != str(row.checkpoint_sha256):
            raise RuntimeError(f"source checkpoint SHA-256 mismatch at row_index={row_index}")

        params_path = model_dir / "params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"missing params.json at {params_path}")
        params = json.loads(params_path.read_text(encoding="utf-8"))
        if (
            params.get("model::type") != "CNN"
            or int(params.get("model::channels_in", -1)) != 3
            or "model::nlin" not in params
            or "model::dropout" not in params
        ):
            raise ValueError(f"unexpected CNN params.json at row_index={row_index}")

        nlin = str(params["model::nlin"])
        dropout = float(params["model::dropout"])
        net = SmallZooCNN(activation=nlin, dropout=dropout)
        if [(k, tuple(v.shape)) for k, v in net.state_dict().items()] != expected_signature:
            raise ValueError(f"reconstructed SmallZooCNN signature mismatch at row_index={row_index}")

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or [(k, tuple(v.shape)) for k, v in state.items()] != expected_signature:
            raise ValueError(f"checkpoint state_dict signature mismatch at row_index={row_index}")
        flat_ckpt = np.concatenate([t.detach().cpu().contiguous().numpy().reshape(-1) for t in state.values()])
        benign = np.asarray(weights[row_index], dtype=np.float32).copy()
        if not np.array_equal(flat_ckpt, benign):
            raise RuntimeError(f"checkpoint weights differ from weights.npy at row_index={row_index}")

        checkpoint_rms = float(np.sqrt(np.mean(np.square(benign.astype(np.float64)), dtype=np.float64)))
        benign_correct, n_total, benign_loss = evaluate_model(net, state, x, y)
        benign_acc = benign_correct / n_total

        bits = generate_inert_payload(
            args.bits, master_seed=args.seed, repeat=args.repeat, row_index=row_index
        )

        # Evaluate benign + AWGN once per (checkpoint, noise_ratio).
        noisy_benign_cache: dict[float, tuple[float, np.ndarray, np.ndarray, int, float]] = {}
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
            if noise_ratio == 0.0:
                benign_noisy = benign.copy()
                b_noisy_correct, b_noisy_loss = benign_correct, benign_loss
            else:
                benign_noisy = apply_awgn(benign, noise)
                b_noisy_correct, _, b_noisy_loss = evaluate_model(
                    net, reshaped_state_from_flat(state, benign_noisy), x, y
                )
            noisy_benign_cache[noise_ratio] = (sigma, noise, benign_noisy, b_noisy_correct, b_noisy_loss)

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
            stego_correct, _, stego_loss = evaluate_model(
                net, reshaped_state_from_flat(state, stego), x, y
            )
            stego_acc = stego_correct / n_total
            stego_clean_rel_l2 = relative_l2(benign, stego)

            for noise_ratio in noise_ratios:
                sigma, noise, benign_noisy, b_noisy_correct, b_noisy_loss = noisy_benign_cache[noise_ratio]
                b_noisy_acc = b_noisy_correct / n_total

                if noise_ratio == 0.0:
                    stego_noisy = stego.copy()
                    s_noisy_correct, s_noisy_loss = stego_correct, stego_loss
                else:
                    stego_noisy = apply_awgn(stego, noise)
                    s_noisy_correct, _, s_noisy_loss = evaluate_model(
                        net, reshaped_state_from_flat(state, stego_noisy), x, y
                    )
                s_noisy_acc = s_noisy_correct / n_total

                decoded_stego = decode_qim(
                    stego_noisy,
                    n_bits=args.bits,
                    delta=delta,
                    repetitions=args.repetitions,
                    master_seed=args.seed,
                    repeat=args.repeat,
                    row_index=row_index,
                )
                bit_errors = int(np.count_nonzero(bits != decoded_stego))
                all_finite = bool(np.isfinite(benign_noisy).all() and np.isfinite(stego_noisy).all())

                records.append({
                    "row_index": row_index,
                    "model_id": str(row.model_id),
                    "source_pool": source_pool,
                    "rms_band": rms_band,
                    "checkpoint_sha256": str(row.checkpoint_sha256),
                    "source_split": "train",
                    "activation": nlin,
                    "dropout": dropout,
                    "checkpoint_rms": checkpoint_rms,
                    "scale_mode": scale_mode,
                    "reference_rms_train_only": reference_rms,
                    "delta_ratio_gamma": delta_ratio,
                    "noise_ratio_eta": noise_ratio,
                    "delta_absolute": delta,
                    "noise_sigma_target": sigma,
                    "n_images": n_total,
                    "benign_correct": benign_correct,
                    "benign_accuracy": benign_acc,
                    "benign_loss": benign_loss,
                    "stego_correct": stego_correct,
                    "stego_accuracy": stego_acc,
                    "stego_loss": stego_loss,
                    "benign_awgn_correct": b_noisy_correct,
                    "benign_awgn_accuracy": b_noisy_acc,
                    "benign_awgn_loss": b_noisy_loss,
                    "stego_awgn_correct": s_noisy_correct,
                    "stego_awgn_accuracy": s_noisy_acc,
                    "stego_awgn_loss": s_noisy_loss,
                    "acc_delta_stego_vs_benign": stego_acc - benign_acc,
                    "acc_delta_benign_awgn_vs_benign": b_noisy_acc - benign_acc,
                    "acc_delta_stego_awgn_vs_benign": s_noisy_acc - benign_acc,
                    "acc_delta_stego_awgn_vs_benign_awgn": s_noisy_acc - b_noisy_acc,
                    "bit_errors": bit_errors,
                    "ber": bit_errors / args.bits,
                    "exact_recovery": int(bit_errors == 0),
                    "stego_clean_relative_l2": stego_clean_rel_l2,
                    "benign_noisy_relative_l2": relative_l2(benign, benign_noisy),
                    "stego_noisy_vs_stego_relative_l2": relative_l2(stego, stego_noisy),
                    "stego_noisy_vs_benign_relative_l2": relative_l2(benign, stego_noisy),
                    "all_finite": all_finite,
                })

    per_model_path = output / "host_accuracy_per_model.csv"
    summary_path = output / "host_accuracy_summary.csv"
    stratified_summary_path = output / "host_accuracy_stratified_summary.csv"
    config_path = output / "host_accuracy_config.json"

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
                _aggregate_host_subset(
                    subset,
                    scale_mode=scale_mode,
                    delta_ratio=delta_ratio,
                    noise_ratio=noise_ratio,
                    reference_rms=reference_rms,
                    n_images=args.n_images,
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
                        _aggregate_host_subset(
                            subset,
                            scale_mode=scale_mode,
                            delta_ratio=delta_ratio,
                            noise_ratio=noise_ratio,
                            reference_rms=reference_rms,
                            n_images=args.n_images,
                            rms_band=band,
                            source_pool=pool_group,
                        )
                    )

    with stratified_summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stratified_records[0].keys()))
        writer.writeheader()
        writer.writerows(stratified_records)

    config = {
        "purpose": "E4_QIM_AWGN exploratory host CNN task accuracy audit; TRAIN split only; normalization unchanged; eta provisional",
        "algorithm": ALGORITHM_ID,
        "channel_model": CHANNEL_MODEL_ID,
        "normalization_modified": False,
        "eta_values_definitive": False,
        "detector_trained": False,
        "code_version": get_code_version(PROJECT_ROOT),
        "weights_sha256": sha256_file(weights_path),
        "manifest_sha256": sha256_file(manifest_path),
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
        "dataset_sha256": sha256_file(dataset_path),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "n_train_models_total": int(len(train)),
        "n_selected_models": int(len(selected)),
        "selected_train_row_indices": [int(x) for x in selected["row_index"].tolist()],
        "seed": args.seed,
        "repeat": args.repeat,
        "image_seed": args.image_seed,
        "n_images": args.n_images,
        "image_valset_total_size": valset_total,
        "image_sample_indices_sha256": hashlib.sha256(
            np.asarray(sample_indices.tolist(), dtype="<i8").tobytes()
        ).hexdigest(),
        "n_bits": args.bits,
        "repetitions": args.repetitions,
        "scale_mode": scale_mode,
        "delta_ratios_gamma": delta_ratios,
        "noise_ratios_eta": noise_ratios,
        "reference_rms_train_only": reference_rms,
        "train_per_model_rms_distribution": rms_diagnostics,
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"E4 HOST ACCURACY AUDIT OK ({selection_mode}): {len(selected)} TRAIN checkpoints × "
        f"{len(delta_ratios)} delta × {len(noise_ratios)} noise levels ({args.n_images} STL-10 images)"
    )
    print(
        f"Reference RMS (TRAIN {scale_mode}): {reference_rms:.6f} | "
        f"Per-model median RMS: {rms_diagnostics['train_all']['median']:.6f} "
        f"(p10={rms_diagnostics['train_all']['p10']:.6f}, p90={rms_diagnostics['train_all']['p90']:.6f}, "
        f"max={rms_diagnostics['train_all']['max']:.6f})"
    )
    for row in summary_records:
        print(
            f"gamma={row['delta_ratio_gamma']:.4f} eta={row['noise_ratio_eta']:.4f} | "
            f"acc benign={row['mean_benign_accuracy']:.4f} stego={row['mean_stego_accuracy']:.4f} "
            f"benign+AWGN={row['mean_benign_awgn_accuracy']:.4f} stego+AWGN={row['mean_stego_awgn_accuracy']:.4f} | "
            f"BER={row['mean_ber']:.4f}"
        )
    print(f"Results: {output}")
    print("EXPLORATORY TRAIN-ONLY AUDIT: no validation/test checkpoint vectors accessed; eta values provisional.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, default=None,
                        help="Optional TRAIN-only stratified selection manifest with row_index and RMS band")
    parser.add_argument("--rms-band-column", default=None,
                        help="Optional RMS band column name in --selection-manifest")
    parser.add_argument("--fixed-extraction-dir", type=Path, required=True)
    parser.add_argument("--random-extraction-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to preprocessed STL-10 dataset.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", type=int, default=None)
    parser.add_argument("--n-images", type=int, default=256)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--delta-ratios", default="0.02,0.05,0.10,0.20")
    parser.add_argument("--noise-ratios", default="0.0,0.005,0.01,0.02,0.05")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--image-seed", type=int, default=2026)
    parser.add_argument("--scale-mode", choices=SCALE_MODES, default=DEFAULT_SCALE_MODE)
    args = parser.parse_args()
    if args.selection_manifest is not None and args.models is not None:
        parser.error("--models cannot be combined with --selection-manifest")
    if args.selection_manifest is None:
        if args.models is None:
            args.models = 20
        if not 1 <= args.models <= 100:
            parser.error("--models must be between 1 and 100")
    if not 16 <= args.n_images <= 2000:
        parser.error("--n-images must be between 16 and 2000")
    if not 1 <= args.bits <= 32 or args.repetitions < 1:
        parser.error("invalid payload size or repetitions")
    if args.seed < 0 or args.repeat < 0 or args.image_seed < 0:
        parser.error("seeds and repeat must be non-negative")
    args.delta_ratios = ",".join(str(x) for x in parse_positive_ratios(args.delta_ratios, label="delta-ratios"))
    args.noise_ratios = ",".join(str(x) for x in parse_nonnegative_ratios(args.noise_ratios, label="noise-ratios"))
    run(args)


if __name__ == "__main__":
    main()
