#!/usr/bin/env python3
"""TRAIN-only controlled test of payload content and cross-checkpoint correlation."""

from __future__ import annotations

import argparse
import gc
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
UPSTREAM = ROOT / "external" / "ModelXRay"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(UPSTREAM))

from run_e1_final_v2 import (  # noqa: E402
    calc_metrics,
    deterministic_payload,
    margins_and_reference_preds,
    sha256,
    split_ids,
    validation_threshold,
)

EXPECTED_UPSTREAM = "a880e332f556fc71faf8d3753931005d5d019339"
DEFAULT_WEIGHTS = Path.home() / "mlsec-local/datasets/ghrp_zoos/d1_uniform_real/weights.npy"
DEFAULT_SPLITS = ROOT / "manifests/e1_uniform_v1"
BASE_PAYLOAD_NBYTES = 358
BATCH_STREAM_BLOCKS = 69

TRAIN_MODES = ("batch_A", "aligned_A", "independent_permuted", "independent_random")
EVAL_MODES = (
    "batch_A",
    "batch_B",
    "aligned_A",
    "aligned_B",
    "independent_permuted",
    "independent_random",
)
ROLE_CODES = {"support": 11, "calibration": 23, "evaluation": 37}


def keyed_rng(*parts: object) -> np.random.Generator:
    material = "|".join(str(p) for p in parts).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(material).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(seed))


def make_base_payloads(master_seed: int) -> tuple[bytes, bytes]:
    """A and B contain exactly the same bytes in a different order."""
    a = keyed_rng("payload-correlation", master_seed, "base-A").integers(
        0, 256, size=BASE_PAYLOAD_NBYTES, dtype=np.uint8
    )
    b = a[keyed_rng("payload-correlation", master_seed, "permute-B").permutation(
        BASE_PAYLOAD_NBYTES
    )]
    payload_a, payload_b = a.tobytes(), b.tobytes()
    if len(payload_a) != BASE_PAYLOAD_NBYTES or len(payload_b) != BASE_PAYLOAD_NBYTES:
        raise AssertionError("Unexpected base payload length")
    if not np.array_equal(np.sort(np.frombuffer(payload_a, dtype=np.uint8)),
                          np.sort(np.frombuffer(payload_b, dtype=np.uint8))):
        raise AssertionError("A and B must have exactly the same byte histogram")
    if payload_a == payload_b:
        raise AssertionError("A and B unexpectedly have identical byte order")
    return payload_a, payload_b



def shared_batch_segment(source: bytes, position: int, per_row_bytes: int) -> tuple[int, bytes]:
    """Exact per-row byte segment assigned by upstream batch-stream X-LSB."""
    if not source or position < 0 or per_row_bytes < 1:
        raise ValueError("Invalid source payload, batch position or row capacity")
    offset = (position * per_row_bytes) % len(source)
    repeated = source * ((offset + per_row_bytes + len(source) - 1) // len(source))
    return offset, repeated[offset:offset + per_row_bytes]




def make_batch_stream(payload_base: bytes, *, master_seed: int, repeat: int,
                     x: int, variant: str) -> bytes:
    """Build a shared byte stream from equal-histogram 358-byte permuted blocks.

    Each block is a permutation of the exact base payload. Per-row capacities
    at X in {8,16,23} are exactly 8,16,23 blocks, so every assigned row segment
    has exactly the same byte histogram, regardless of its stream offset.
    """
    if len(payload_base) != BASE_PAYLOAD_NBYTES:
        raise ValueError("Batch stream base payload must be exactly 358 bytes")
    if variant not in ("A", "B"):
        raise ValueError("Batch stream variant must be A or B")
    base = np.frombuffer(payload_base, dtype=np.uint8)
    blocks = []
    for block_index in range(BATCH_STREAM_BLOCKS):
        permutation = keyed_rng(
            "payload-correlation-batch-stream", master_seed, repeat, x,
            variant, block_index,
        ).permutation(len(base))
        blocks.append(base[permutation].tobytes())
    stream = b"".join(blocks)
    if len(stream) != BASE_PAYLOAD_NBYTES * BATCH_STREAM_BLOCKS:
        raise AssertionError("Unexpected shared batch stream length")
    return stream


def segment_audit(segment: bytes) -> dict:
    """Summarize the bytes that are actually assigned to one checkpoint."""
    values = np.frombuffer(segment, dtype=np.uint8)
    histogram = np.bincount(values, minlength=256).astype(np.uint32)
    bit_ones = int(np.unpackbits(values).sum())
    return {
        "effective_segment_sha256": hashlib.sha256(segment).hexdigest(),
        "effective_byte_histogram_sha256": hashlib.sha256(histogram.tobytes()).hexdigest(),
        "effective_bit_one_fraction": float(bit_ones / (len(segment) * 8)),
    }


def payload_for(mode: str, *, payload_a: bytes, payload_b: bytes,
                master_seed: int, repeat: int, x: int, row_index: int | None) -> bytes:
    if mode.endswith("_A"):
        return payload_a
    if mode.endswith("_B"):
        return payload_b
    if mode == "independent_random":
        if row_index is None:
            raise ValueError("independent_random requires row_index")
        return deterministic_payload(
            master_seed=master_seed, repeat=repeat, x=x, row_index=row_index
        )
    if mode == "independent_permuted":
        if row_index is None:
            raise ValueError("independent_permuted requires row_index")
        base = np.frombuffer(payload_a, dtype=np.uint8)
        perm = keyed_rng("payload-correlation", master_seed, repeat, x,
                         "independent", row_index).permutation(len(base))
        return base[perm].tobytes()
    raise ValueError(f"Unknown payload mode: {mode}")


def apply_policy(
    weights: np.ndarray,
    indices: np.ndarray,
    *,
    x: int,
    imsize: int,
    mode: str,
    payload_a: bytes,
    payload_b: bytes,
    master_seed: int,
    repeat: int,
    order_seed: int,
) -> tuple[np.ndarray, list[dict]]:
    """Return stego images in original identity order plus a per-identity manifest."""
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack

    ids = np.asarray(indices, dtype=int)
    base = np.asarray(weights[ids], dtype=np.float32)
    if base.ndim != 2 or base.shape[1] != 2864:
        raise ValueError(f"Expected E1 D1 vectors (n,2864), got {base.shape}")
    per_row_bytes = (x * base.shape[1] + 7) // 8
    if per_row_bytes < 1:
        raise ValueError("Invalid X-LSB capacity")

    # For batch-stream policies, shuffle identities before embedding and restore
    # their original order afterwards. This prevents a fixed source identity
    # from always receiving the same stream segment.
    permutation = np.random.default_rng(order_seed).permutation(len(ids))
    ordered_ids = ids[permutation]
    ordered_base = base[permutation]
    records: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="payload_correlation_") as tmp:
        tmpdir = Path(tmp)

        if mode in ("batch_A", "batch_B"):
            variant = "A" if mode.endswith("_A") else "B"
            stream_base = payload_a if variant == "A" else payload_b
            source = make_batch_stream(
                stream_base, master_seed=master_seed, repeat=repeat,
                x=x, variant=variant,
            )
            payload_path = tmpdir / "shared_stream.bin"
            payload_path.write_bytes(source)
            attacked = img_pp_xlsb_attack(
                ordered_base.copy(), imsize=imsize, x=x,
                payload_filepath=str(payload_path),
            )
            if attacked.shape != (len(ids), imsize, imsize):
                raise ValueError(f"Unexpected batch image shape: {attacked.shape}")
            stego = np.empty_like(attacked)
            stego[permutation] = attacked
            for position, row_index in enumerate(ordered_ids):
                offset, row_payload = shared_batch_segment(source, position, per_row_bytes)
                # The upstream function tiles the short payload to the full batch
                # capacity, then assigns this complete consecutive segment to row.
                records.append({
                    "row_index": int(row_index),
                    "mode": mode,
                    "batch_position": int(position),
                    "stream_offset_mod_payload_bytes": int(offset),
                    "payload_source_sha256": hashlib.sha256(source).hexdigest(),
                    "payload_segment_sha256": hashlib.sha256(row_payload).hexdigest(),
                    **segment_audit(row_payload),
                    "per_row_capacity_bytes": int(per_row_bytes),
                })
            return stego.astype(np.float32, copy=False), records

        stego_ordered = []
        for position, row_index in enumerate(ordered_ids):
            row_payload = payload_for(
                mode, payload_a=payload_a, payload_b=payload_b,
                master_seed=master_seed, repeat=repeat, x=x,
                row_index=int(row_index),
            )
            payload_path = tmpdir / f"payload_{position:04d}.bin"
            payload_path.write_bytes(row_payload)
            attacked = img_pp_xlsb_attack(
                ordered_base[position:position + 1].copy(),
                imsize=imsize, x=x, payload_filepath=str(payload_path),
            )
            if attacked.shape != (1, imsize, imsize):
                raise ValueError(f"Unexpected single-row image shape: {attacked.shape}")
            stego_ordered.append(attacked[0])
            n_repeats = (per_row_bytes + len(row_payload) - 1) // len(row_payload)
            effective_segment = (row_payload * n_repeats)[:per_row_bytes]
            records.append({
                "row_index": int(row_index),
                "mode": mode,
                "batch_position": int(position),
                "payload_sha256": hashlib.sha256(row_payload).hexdigest(),
                "payload_source_sha256": hashlib.sha256(row_payload).hexdigest(),
                **segment_audit(effective_segment),
                "per_row_capacity_bytes": int(per_row_bytes),
                "payload_is_per_checkpoint_permutation": mode == "independent_permuted",
            })

    ordered_stego = np.stack(stego_ordered, axis=0)
    stego = np.empty_like(ordered_stego)
    stego[permutation] = ordered_stego
    return stego.astype(np.float32, copy=False), records



def make_support_data(
    weights: np.ndarray,
    benign_indices: np.ndarray,
    stego_indices: np.ndarray,
    *,
    x: int,
    imsize: int,
    mode: str,
    payload_a: bytes,
    payload_b: bytes,
    master_seed: int,
    repeat: int,
    order_seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Paper-sized support set: 3 benign and 3 distinct attacked host identities."""
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack

    benign_ids = np.asarray(benign_indices, dtype=int)
    stego_ids = np.asarray(stego_indices, dtype=int)
    if len(benign_ids) != 3 or len(stego_ids) != 3:
        raise ValueError("Support must contain exactly three benign and three stego hosts")
    if set(benign_ids) & set(stego_ids):
        raise ValueError("Benign and stego support hosts must be distinct")
    benign = np.asarray(weights[benign_ids], dtype=np.float32)
    covers = img_pp_xlsb_attack(benign.copy(), imsize=imsize, x=0)
    stegos, manifest = apply_policy(
        weights, stego_ids, x=x, imsize=imsize, mode=mode,
        payload_a=payload_a, payload_b=payload_b,
        master_seed=master_seed, repeat=repeat, order_seed=order_seed,
    )
    if covers.shape != stegos.shape:
        raise ValueError("Support cover/stego representation shape mismatch")
    images = np.concatenate([covers, stegos], axis=0).astype(np.float32, copy=False)
    labels = np.concatenate([
        np.zeros(len(benign_ids), dtype=np.int32),
        np.ones(len(stego_ids), dtype=np.int32),
    ])
    for record in manifest:
        record["x_anchor"] = int(x)
        record["repeat"] = int(repeat)
        record["support_class"] = "stego"
    return images, labels, manifest


def make_pairs(
    weights: np.ndarray,
    indices: np.ndarray,
    *,
    x: int,
    imsize: int,
    mode: str,
    payload_a: bytes,
    payload_b: bytes,
    master_seed: int,
    repeat: int,
    order_seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack

    ids = np.asarray(indices, dtype=int)
    base = np.asarray(weights[ids], dtype=np.float32)
    covers = img_pp_xlsb_attack(base.copy(), imsize=imsize, x=0)
    stegos, manifest = apply_policy(
        weights, ids, x=x, imsize=imsize, mode=mode,
        payload_a=payload_a, payload_b=payload_b,
        master_seed=master_seed, repeat=repeat, order_seed=order_seed,
    )
    if covers.shape != stegos.shape:
        raise ValueError("Cover/stego representation shape mismatch")
    if not np.isfinite(covers).all() or not np.isfinite(stegos).all():
        raise ValueError("Non-finite Model X-Ray representation")
    images = np.concatenate([covers, stegos], axis=0).astype(np.float32, copy=False)
    labels = np.concatenate([
        np.zeros(len(ids), dtype=np.int32),
        np.ones(len(ids), dtype=np.int32),
    ])
    for record in manifest:
        record["x_anchor"] = int(x)
        record["repeat"] = int(repeat)
    return images, labels, manifest


def score_rows(
    *,
    scores: dict,
    y_true: np.ndarray,
    identity_ids: np.ndarray,
    train_mode: str,
    eval_mode: str,
    x: int,
    repeat: int,
) -> list[dict]:
    identities = np.concatenate([identity_ids, identity_ids])
    rows = []
    for method, (margin, _) in scores.items():
        for i, score in enumerate(margin):
            rows.append({
                "train_mode": train_mode,
                "eval_mode": eval_mode,
                "x_anchor": int(x),
                "repeat": int(repeat),
                "method": method,
                "row_index": int(identities[i]),
                "label": int(y_true[i]),
                "score_margin": float(score),
            })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--x-anchors", nargs="+", type=int, default=[8, 23])
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--n-support", type=int, default=3)
    parser.add_argument("--support-design", choices=["e1_paired", "paper_distinct"], default="e1_paired")
    parser.add_argument("--support-pool-size", type=int, default=100)
    parser.add_argument("--n-calibration", type=int, default=200)
    parser.add_argument("--n-evaluation", type=int, default=300)
    parser.add_argument("--imsize", type=int, default=100)
    parser.add_argument("--mode", choices=["ub", "es", "st"], default="ub")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--train-modes", nargs="+", default=list(TRAIN_MODES))
    parser.add_argument("--eval-modes", nargs="+", default=list(EVAL_MODES))
    parser.add_argument(
        "--process-per-fit", action="store_true",
        help="Run each detector fit in a fresh Python process to release TensorFlow memory.",
    )
    parser.add_argument(
        "--single-fit", nargs=3, metavar=("X", "REPEAT", "TRAIN_MODE"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.n_repeats < 1 or args.n_support != 3:
        parser.error("Use positive repeats and exactly 3 few-shot support identities per class")
    if not args.x_anchors or any(x not in (8, 16, 23) for x in args.x_anchors):
        parser.error("This protocol allows X anchors 8, 16 and 23 only")
    if len(args.x_anchors) != len(set(args.x_anchors)):
        parser.error("Duplicate X anchors")
    if any(m not in TRAIN_MODES for m in args.train_modes):
        parser.error(f"train-modes must be selected from {TRAIN_MODES}")
    if any(m not in EVAL_MODES for m in args.eval_modes):
        parser.error(f"eval-modes must be selected from {EVAL_MODES}")
    if not args.train_modes or not args.eval_modes:
        parser.error("At least one train mode and one eval mode are required")
    if args.process_per_fit and args.single_fit is not None:
        parser.error("--process-per-fit cannot be combined with internal --single-fit")
    if args.single_fit is not None:
        try:
            single_x, single_repeat = int(args.single_fit[0]), int(args.single_fit[1])
        except ValueError:
            parser.error("--single-fit X and REPEAT must be integers")
        single_mode = args.single_fit[2]
        if single_x not in args.x_anchors:
            parser.error("--single-fit X must be included in --x-anchors")
        if single_repeat < 0 or single_repeat >= args.n_repeats:
            parser.error("--single-fit REPEAT must be in [0, n-repeats)")
        if single_mode not in args.train_modes:
            parser.error("--single-fit TRAIN_MODE must be included in --train-modes")
        args.single_fit = (single_x, single_repeat, single_mode)
    if os.environ.get("MODELXRAY_PAYLOAD_FILE"):
        parser.error("Unset MODELXRAY_PAYLOAD_FILE: this experiment uses inert synthetic payloads")
    return args


def load_and_validate(args: argparse.Namespace):
    weights_path = args.weights.expanduser().resolve(strict=True)
    split_dir = args.split_dir.expanduser().resolve(strict=True)
    split_protocol = json.loads((split_dir / "protocol.json").read_text())
    weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if weights.shape != (1000, 2864) or weights.dtype != np.float32:
        raise ValueError(f"Unexpected E1 weights matrix: shape={weights.shape}, dtype={weights.dtype}")
    splits = split_ids(split_dir / "splits.csv", split_protocol, weights_path)
    train_ids = splits["train"]["row_index"].to_numpy(dtype=int)
    required = args.support_pool_size + args.n_calibration + args.n_evaluation
    if len(train_ids) != 600 or required != len(train_ids):
        raise ValueError(
            f"Expected an exact partition of 600 E1 TRAIN identities; got "
            f"{len(train_ids)} and requested {required}"
        )
    upstream = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if upstream != EXPECTED_UPSTREAM:
        raise ValueError(f"Unexpected Model X-Ray submodule {upstream}")
    return weights, splits, weights_path, split_dir, split_protocol, upstream


def aggregate_outputs(out_dir: Path) -> None:
    metrics_frames = []
    score_frames = []
    manifest_frames = []
    for fit_dir in sorted(out_dir.glob("fit_x*_rep*_train_*")):
        if fit_dir.name.endswith(".partial"):
            continue
        for name, sink in (
            ("metrics.csv", metrics_frames),
            ("scores_per_identity.csv", score_frames),
            ("payload_manifest.csv", manifest_frames),
        ):
            path = fit_dir / name
            if path.exists():
                sink.append(pd.read_csv(path))
    if metrics_frames:
        pd.concat(metrics_frames, ignore_index=True).to_csv(out_dir / "metrics_per_fit.csv", index=False)
    if score_frames:
        pd.concat(score_frames, ignore_index=True).to_csv(
            out_dir / "scores_per_identity.csv.gz", index=False, compression="gzip"
        )
    if manifest_frames:
        pd.concat(manifest_frames, ignore_index=True).to_csv(
            out_dir / "payload_manifest.csv", index=False
        )


def main() -> None:
    args = parse_args()
    weights, splits, weights_path, split_dir, split_protocol, upstream = load_and_validate(args)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "experiment_id": "payload_correlation_train_only_v1",
        "scope": "exploratory internal E1 TRAIN-only; E1 VALIDATION/TEST and E4/E5 TEST are never indexed",
        "weights_sha256": split_protocol["weights_sha256"],
        "splits_sha256": split_protocol["splits_sha256"],
        "upstream_commit": upstream,
        "x_anchors": args.x_anchors,
        "n_repeats": args.n_repeats,
        "n_support": args.n_support,
        "support_pool_size": args.support_pool_size,
        "n_calibration": args.n_calibration,
        "n_evaluation": args.n_evaluation,
        "imsize": args.imsize,
        "model_mode": args.mode,
        "seed": args.seed,
        "train_modes": args.train_modes,
        "eval_modes": args.eval_modes,
        "base_payload_bytes": BASE_PAYLOAD_NBYTES,
        "payload_A_B_relation": "B is a permutation of the exact 358 bytes in A; byte histograms identical",
        "batch_stream": "69 deterministic 358-byte blocks; each block is a permutation of A; per-row capacities at X=8/16/23 are exactly 8/16/23 blocks so every row's effective batch segment has exactly the same byte histogram",
        "independent_permuted": "one deterministic permutation of A per source checkpoint; repeated to capacity; exact byte histogram preserved for X=8/16/23",
        "independent_random": "same deterministic per-checkpoint PRNG payload policy as historical E1 runner",
        "partition": "E1 TRAIN only, deterministic 100 support candidates / 200 internal calibration / 300 internal evaluation",
        "few_shot_support": "3 paired host identities (E1 protocol)" if args.support_design == "e1_paired" else "3 benign + 3 stego examples from six distinct host identities (paper-style support)",
        "support_design": args.support_design,
        "primary_metric": "AUROC",
        "threshold": "Youden threshold estimated separately on internal TRAIN calibration for each eval mode and method",
        "project_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    }
    config_path = out_dir / "run_config.json"
    if config_path.exists():
        existing_config = json.loads(config_path.read_text())
        if existing_config != config:
            existing_without_commit = dict(existing_config)
            requested_without_commit = dict(config)
            existing_commit = existing_without_commit.pop("project_commit", None)
            requested_commit = requested_without_commit.pop("project_commit", None)
            execution_only_resume = (
                (args.process_per_fit or args.single_fit is not None)
                and existing_without_commit == requested_without_commit
                and existing_commit is not None
                and requested_commit is not None
            )
            if not execution_only_resume:
                raise ValueError(
                    "Existing output directory has a different run_config; use a new OUT directory"
                )
            # Preserve the original code commit recorded by the first fit. The
            # process-isolation change affects execution lifecycle only, not
            # the payload, split, support, model or scoring protocol.
            config = existing_config
    else:
        if any(out_dir.iterdir()):
            raise ValueError("Output directory is non-empty but run_config.json is missing")
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    payload_a, payload_b = make_base_payloads(args.seed)
    (out_dir / "payload_A.bin").write_bytes(payload_a)
    (out_dir / "payload_B.bin").write_bytes(payload_b)
    if not np.array_equal(np.sort(np.frombuffer(payload_a, dtype=np.uint8)),
                          np.sort(np.frombuffer(payload_b, dtype=np.uint8))):
        raise AssertionError("Payload byte histograms differ")

    train_all = splits["train"]["row_index"].to_numpy(dtype=int)
    partition_rng = np.random.default_rng(args.seed + 99173)
    partition = partition_rng.permutation(train_all)
    support_candidates = partition[:args.support_pool_size]
    calibration_ids = partition[
        args.support_pool_size:args.support_pool_size + args.n_calibration
    ]
    evaluation_ids = partition[
        args.support_pool_size + args.n_calibration:
    ]
    if len(evaluation_ids) != args.n_evaluation:
        raise AssertionError("Internal TRAIN partition size mismatch")
    if set(support_candidates) & set(calibration_ids) or set(support_candidates) & set(evaluation_ids):
        raise AssertionError("TRAIN internal partition overlap")
    if set(calibration_ids) & set(evaluation_ids):
        raise AssertionError("Calibration/evaluation overlap")

    # In process-isolated mode, keep this parent process free of TensorFlow
    # training state. Each child executes exactly one fit and exits, returning
    # TensorFlow allocator memory to the operating system.
    if args.process_per_fit:
        worker_args = [
            value for value in sys.argv[1:] if value != "--process-per-fit"
        ]
        for x in args.x_anchors:
            for repeat in range(args.n_repeats):
                for train_mode in args.train_modes:
                    fit_dir = out_dir / f"fit_x{x:02d}_rep{repeat:02d}_train_{train_mode}"
                    if all((fit_dir / name).is_file() for name in (
                        "metrics.csv", "scores_per_identity.csv",
                        "payload_manifest.csv", "fit_config.json",
                    )):
                        print(f"PARENT: already complete {fit_dir.name}", flush=True)
                        continue
                    command = [
                        sys.executable, str(Path(__file__).resolve()),
                        *worker_args,
                        "--single-fit", str(x), str(repeat), train_mode,
                    ]
                    print(
                        f"PARENT: launching isolated fit X={x} repeat={repeat} "
                        f"train={train_mode}",
                        flush=True,
                    )
                    subprocess.run(command, check=True)

        expected_fit_dirs = [
            out_dir / f"fit_x{x:02d}_rep{repeat:02d}_train_{train_mode}"
            for x in args.x_anchors
            for repeat in range(args.n_repeats)
            for train_mode in args.train_modes
        ]
        incomplete = [
            str(path) for path in expected_fit_dirs
            if not all((path / name).is_file() for name in (
                "metrics.csv", "scores_per_identity.csv",
                "payload_manifest.csv", "fit_config.json",
            ))
        ]
        if incomplete:
            raise RuntimeError(
                "Cannot mark run complete; missing or incomplete fits: "
                + ", ".join(incomplete[:10])
            )
        aggregate_outputs(out_dir)
        completion = {
            "complete": True,
            "n_completed_fits": len(expected_fit_dirs),
            "n_expected_fits": len(expected_fit_dirs),
            "run_config_sha256": sha256(config_path),
            "metrics_per_fit_sha256": sha256(out_dir / "metrics_per_fit.csv"),
            "scores_per_identity_sha256": sha256(out_dir / "scores_per_identity.csv.gz"),
            "payload_manifest_sha256": sha256(out_dir / "payload_manifest.csv"),
            "official_e1_validation_indexed": False,
            "official_e1_test_indexed": False,
            "e4_e5_test_indexed": False,
            "execution_mode": "one fresh Python process per detector fit",
        }
        (out_dir / "RUN_COMPLETE.json").write_text(
            json.dumps(completion, indent=2, sort_keys=True) + "\n"
        )
        print(f"All requested fits complete or already present. Outputs: {out_dir}", flush=True)
        print("Official E1 VALIDATION/TEST and E4/E5 TEST were not indexed.", flush=True)
        return

    if args.single_fit is None:
        fit_x_values = args.x_anchors
        fit_repeat_values = range(args.n_repeats)
        fit_train_modes = args.train_modes
    else:
        fit_x_values = [args.single_fit[0]]
        fit_repeat_values = [args.single_fit[1]]
        fit_train_modes = [args.single_fit[2]]

    from model_xray.fsl.train import train_fsl
    import tensorflow as tf

    print(
        f"TRAIN-only payload experiment: support candidates={len(support_candidates)}, "
        f"calibration={len(calibration_ids)}, evaluation={len(evaluation_ids)}",
        flush=True,
    )
    print(f"X={args.x_anchors}; repeats={args.n_repeats}; "
          f"train modes={args.train_modes}; eval modes={args.eval_modes}", flush=True)

    for x in fit_x_values:
        per_row_bytes = (x * 2864 + 7) // 8
        if per_row_bytes != x * BASE_PAYLOAD_NBYTES:
            raise AssertionError("Selected X anchor is not an exact multiple of the 358-byte payload block")
        if len(make_batch_stream(
            payload_a, master_seed=args.seed, repeat=0, x=x, variant="A"
        )) < 3 * per_row_bytes:
            raise AssertionError("Shared batch stream is shorter than the 3-row support capacity")
        for repeat in fit_repeat_values:
            support_rng = np.random.default_rng(args.seed + repeat)
            if args.support_design == "e1_paired":
                support_benign_ids = support_rng.choice(
                    support_candidates, size=args.n_support, replace=False
                )
                support_stego_ids = support_benign_ids.copy()
            else:
                support_sample = support_rng.choice(
                    support_candidates, size=2 * args.n_support, replace=False
                )
                support_benign_ids = support_sample[:args.n_support]
                support_stego_ids = support_sample[args.n_support:]
            fit_seed = args.seed + repeat * 1000 + x
            order_base = args.seed + repeat * 100000 + x * 1000

            # Build the calibration/evaluation images once; every training
            # policy sees exactly the same images and identity order.
            eval_cache = {}
            payload_records = []
            for eval_mode in args.eval_modes:
                for role, ids, role_code in (
                    ("calibration", calibration_ids, ROLE_CODES["calibration"]),
                    ("evaluation", evaluation_ids, ROLE_CODES["evaluation"]),
                ):
                    images, labels, records = make_pairs(
                        weights, ids, x=x, imsize=args.imsize, mode=eval_mode,
                        payload_a=payload_a, payload_b=payload_b,
                        master_seed=args.seed, repeat=repeat,
                        order_seed=order_base + role_code,
                    )
                    eval_cache[(eval_mode, role)] = (images, labels)
                    payload_records.extend([
                        {"split_role": role, **record} for record in records
                    ])

            for train_mode in fit_train_modes:
                fit_dir = out_dir / f"fit_x{x:02d}_rep{repeat:02d}_train_{train_mode}"
                required_files = (
                    fit_dir / "metrics.csv",
                    fit_dir / "scores_per_identity.csv",
                    fit_dir / "payload_manifest.csv",
                    fit_dir / "fit_config.json",
                )
                if all(path.is_file() for path in required_files):
                    print(f"SKIP complete {fit_dir.name}", flush=True)
                    continue
                if fit_dir.exists():
                    raise RuntimeError(f"Incomplete fit directory exists; inspect before retry: {fit_dir}")

                partial_dir = fit_dir.with_name(fit_dir.name + ".partial")
                if partial_dir.exists():
                    partial_required = (
                        partial_dir / "metrics.csv",
                        partial_dir / "scores_per_identity.csv",
                        partial_dir / "payload_manifest.csv",
                        partial_dir / "fit_config.json",
                    )
                    if all(path.is_file() for path in partial_required):
                        saved = json.loads((partial_dir / "fit_config.json").read_text())
                        expected_saved = {
                            "x_anchor": x,
                            "repeat": repeat,
                            "fit_seed": fit_seed,
                            "train_mode": train_mode,
                            "support_design": args.support_design,
                            "support_benign_identity_indices": [int(v) for v in support_benign_ids],
                            "support_stego_identity_indices": [int(v) for v in support_stego_ids],
                            "calibration_identity_indices": [int(v) for v in calibration_ids],
                            "evaluation_identity_indices": [int(v) for v in evaluation_ids],
                            "validation_rows_indexed": False,
                            "test_rows_indexed": False,
                        }
                        if any(saved.get(key) != value for key, value in expected_saved.items()):
                            raise RuntimeError(
                                f"Complete-looking partial fit has mismatched provenance: {partial_dir}"
                            )
                        partial_dir.rename(fit_dir)
                        print(f"Recovered fully written fit directory {fit_dir.name}", flush=True)
                        continue
                    raise RuntimeError(
                        f"Incomplete partial fit exists; inspect and remove only if incomplete: {partial_dir}"
                    )
                partial_dir.mkdir(parents=True)

                random.seed(fit_seed)
                np.random.seed(fit_seed)
                tf.keras.utils.set_random_seed(fit_seed)
                if args.support_design == "e1_paired":
                    Xtr, ytr, train_manifest = make_pairs(
                        weights, support_benign_ids, x=x, imsize=args.imsize,
                        mode=train_mode, payload_a=payload_a, payload_b=payload_b,
                        master_seed=args.seed, repeat=repeat,
                        order_seed=order_base + ROLE_CODES["support"],
                    )
                else:
                    Xtr, ytr, train_manifest = make_support_data(
                        weights, support_benign_ids, support_stego_ids,
                        x=x, imsize=args.imsize, mode=train_mode,
                        payload_a=payload_a, payload_b=payload_b,
                        master_seed=args.seed, repeat=repeat,
                        order_seed=order_base + ROLE_CODES["support"],
                    )
                payload_rows = [
                    {"split_role": "support", **record} for record in train_manifest
                ] + payload_records
                t0 = time.monotonic()
                model = None
                metric_rows = []
                prediction_rows = []
                try:
                    model = train_fsl(
                        Xtr, ytr, model_arch="osl_siamese_cnn",
                        imsize=args.imsize, mode=args.mode,
                    )
                    for eval_mode in args.eval_modes:
                        Xcal, ycal = eval_cache[(eval_mode, "calibration")]
                        Xeval, yeval = eval_cache[(eval_mode, "evaluation")]
                        calibration_outputs = margins_and_reference_preds(model, Xcal)
                        eval_outputs = margins_and_reference_preds(model, Xeval)
                        for method, (cal_scores, _) in calibration_outputs.items():
                            threshold = validation_threshold(ycal, cal_scores)
                            eval_scores, _ = eval_outputs[method]
                            metrics = calc_metrics(yeval, eval_scores, threshold)
                            metric_rows.append({
                                "train_mode": train_mode,
                                "eval_mode": eval_mode,
                                "x_anchor": int(x),
                                "repeat": int(repeat),
                                "fit_seed": int(fit_seed),
                                "method": method,
                                "calibration_auroc": float(roc_auc_score(ycal, cal_scores)),
                                "threshold": float(threshold),
                                **metrics,
                                "elapsed_sec_so_far": round(time.monotonic() - t0, 3),
                            })
                        prediction_rows.extend(score_rows(
                            scores=eval_outputs, y_true=yeval,
                            identity_ids=evaluation_ids,
                            train_mode=train_mode, eval_mode=eval_mode,
                            x=x, repeat=repeat,
                        ))
                finally:
                    if model is not None:
                        del model
                    tf.keras.backend.clear_session()
                    gc.collect()

                pd.DataFrame(metric_rows).to_csv(partial_dir / "metrics.csv", index=False)
                pd.DataFrame(prediction_rows).to_csv(
                    partial_dir / "scores_per_identity.csv", index=False
                )
                pd.DataFrame(payload_rows).to_csv(
                    partial_dir / "payload_manifest.csv", index=False
                )
                (partial_dir / "fit_config.json").write_text(json.dumps({
                    "x_anchor": x,
                    "repeat": repeat,
                    "fit_seed": fit_seed,
                    "train_mode": train_mode,
                    "support_design": args.support_design,
                    "support_benign_identity_indices": [int(v) for v in support_benign_ids],
                    "support_stego_identity_indices": [int(v) for v in support_stego_ids],
                    "calibration_identity_indices": [int(v) for v in calibration_ids],
                    "evaluation_identity_indices": [int(v) for v in evaluation_ids],
                    "validation_rows_indexed": False,
                    "test_rows_indexed": False,
                    "elapsed_sec": round(time.monotonic() - t0, 3),
                }, indent=2, sort_keys=True) + "\n")
                partial_dir.rename(fit_dir)
                print(
                    f"COMPLETE X={x} repeat={repeat} train={train_mode} "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
                del Xtr, ytr
                gc.collect()

            del eval_cache, payload_records
            gc.collect()

    if args.single_fit is not None:
        print(
            f"Worker completed X={args.single_fit[0]} repeat={args.single_fit[1]} "
            f"train={args.single_fit[2]}",
            flush=True,
        )
        return

    expected_fit_dirs = [
        out_dir / f"fit_x{x:02d}_rep{repeat:02d}_train_{train_mode}"
        for x in args.x_anchors
        for repeat in range(args.n_repeats)
        for train_mode in args.train_modes
    ]
    incomplete = [
        str(path) for path in expected_fit_dirs
        if not all((path / name).is_file() for name in (
            "metrics.csv", "scores_per_identity.csv", "payload_manifest.csv", "fit_config.json"
        ))
    ]
    if incomplete:
        raise RuntimeError(
            "Cannot mark run complete; missing or incomplete fits: " + ", ".join(incomplete[:10])
        )
    aggregate_outputs(out_dir)
    completion = {
        "complete": True,
        "n_completed_fits": len(expected_fit_dirs),
        "n_expected_fits": len(expected_fit_dirs),
        "run_config_sha256": sha256(config_path),
        "metrics_per_fit_sha256": sha256(out_dir / "metrics_per_fit.csv"),
        "scores_per_identity_sha256": sha256(out_dir / "scores_per_identity.csv.gz"),
        "payload_manifest_sha256": sha256(out_dir / "payload_manifest.csv"),
        "official_e1_validation_indexed": False,
        "official_e1_test_indexed": False,
        "e4_e5_test_indexed": False,
    }
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")
    print(f"All requested fits complete or already present. Outputs: {out_dir}", flush=True)
    print("Official E1 VALIDATION/TEST and E4/E5 TEST were not indexed.", flush=True)


if __name__ == "__main__":
    main()
