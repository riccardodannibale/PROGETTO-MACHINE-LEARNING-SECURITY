#!/usr/bin/env python3
"""Audit exact upstream X-LSB batch payload segmentation without training a detector.

The script calls Model X-Ray's own MalBytes.get_bytes() implementation, then
records the byte segment assigned to each batch row. It is a cheap E1 protocol
diagnostic: it quantifies how payload file length changes cross-checkpoint
sequence reuse for support/calibration/evaluation batch sizes.

By default, only deterministic synthetic inert payloads are generated. An
optional --payload-file can be used to inspect the length/segmentation of a
locally available original payload; the file is read but never copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "external" / "ModelXRay"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from model_xray.configs.models import EmbedPayloadConfig  # noqa: E402
from model_xray.procedures.embedding_procs import MalBytes  # noqa: E402

N_WEIGHTS = 2864
BYTES_PER_BLOCK = N_WEIGHTS // 8
EXPECTED_UPSTREAM = "a880e332f556fc71faf8d3753931005d5d019339"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def deterministic_payload(n_bytes: int, seed: int) -> bytes:
    material = f"e1-upstream-payload-length-audit-v1|{seed}|{n_bytes}".encode("ascii")
    local_seed = int.from_bytes(hashlib.sha256(material).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(local_seed))
    return rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes()


def get_upstream_segments(payload_path: Path, *, n_models: int, x: int) -> tuple[list[bytes], int]:
    bytes_per_row = math.ceil(x * N_WEIGHTS / 8)
    total_bytes = n_models * bytes_per_row
    cfg = EmbedPayloadConfig.ret_filebytes_x_lsb_attack_fill_config(x, str(payload_path))
    # Upstream MalBytes tiles a short file but does not truncate a long one;
    # _x_lsb_attack_numpy_bin subsequently slices the leading batch prefix.
    raw_payload = MalBytes(embed_payload_config=cfg, appended_bytes=None).get_bytes(n_bytes=total_bytes)
    if len(raw_payload) < total_bytes:
        raise AssertionError(f"Upstream MalBytes returned only {len(raw_payload)} bytes, expected at least {total_bytes}")
    flattened = raw_payload[:total_bytes]
    matrix = np.frombuffer(flattened, dtype=np.uint8).reshape(n_models, bytes_per_row)
    return [matrix[i].tobytes() for i in range(n_models)], bytes_per_row


def shortest_hash_period(hashes: list[str]) -> int | None:
    for period in range(1, len(hashes) + 1):
        if all(hashes[i] == hashes[i % period] for i in range(len(hashes))):
            return period
    return None


def audit_payload(
    payload_path: Path,
    *,
    payload_kind: str,
    payload_blocks: int | None,
    payload_sha: str,
    payload_nbytes: int,
    batch_sizes: list[int],
    x_anchors: list[int],
) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict] = []
    segment_rows: list[dict] = []
    for n_models in batch_sizes:
        for x in x_anchors:
            segments, bytes_per_row = get_upstream_segments(
                payload_path, n_models=n_models, x=x
            )
            hashes = [sha256_bytes(segment) for segment in segments]
            unique_hashes = len(set(hashes))
            offsets = [(i * bytes_per_row) % payload_nbytes for i in range(n_models)]
            ones_fraction = [
                float(np.unpackbits(np.frombuffer(segment, dtype=np.uint8)).mean())
                for segment in segments
            ]
            repeated_fraction = 1.0 - unique_hashes / len(hashes)
            summary_rows.append({
                "payload_kind": payload_kind,
                "payload_blocks_of_358_bytes": payload_blocks,
                "payload_nbytes": payload_nbytes,
                "payload_sha256": payload_sha,
                "batch_size": n_models,
                "X": x,
                "bytes_per_checkpoint": bytes_per_row,
                "total_batch_bytes_requested": n_models * bytes_per_row,
                "payload_repeated_by_upstream": payload_nbytes < n_models * bytes_per_row,
                "n_unique_checkpoint_segments": unique_hashes,
                "fraction_duplicate_segments": repeated_fraction,
                "shortest_exact_segment_period": shortest_hash_period(hashes),
                "mean_segment_bit_one_fraction": float(np.mean(ones_fraction)),
                "min_segment_bit_one_fraction": float(np.min(ones_fraction)),
                "max_segment_bit_one_fraction": float(np.max(ones_fraction)),
            })
            for position, (segment, digest, offset, bit_fraction) in enumerate(
                zip(segments, hashes, offsets, ones_fraction)
            ):
                segment_rows.append({
                    "payload_kind": payload_kind,
                    "payload_blocks_of_358_bytes": payload_blocks,
                    "payload_nbytes": payload_nbytes,
                    "batch_size": n_models,
                    "X": x,
                    "batch_position": position,
                    "payload_offset_mod_length": offset,
                    "segment_sha256": digest,
                    "segment_bit_one_fraction": bit_fraction,
                })
    return summary_rows, segment_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--payload-file", type=Path, default=None,
        help="Optional local original payload file; inspected in place and never copied.",
    )
    parser.add_argument(
        "--payload-blocks", type=int, nargs="+", default=[1, 3, 23, 69, 300, 6900],
        help="Synthetic payload lengths in multiples of 358 bytes (ignored with --payload-file).",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[3, 200, 300])
    parser.add_argument("--x-anchors", type=int, nargs="+", default=[8, 16, 23])
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    if any(v < 1 for v in args.batch_sizes + args.payload_blocks):
        parser.error("Batch sizes and payload block counts must be positive")
    if any(x not in (8, 16, 23) for x in args.x_anchors):
        parser.error("X anchors must be chosen from 8, 16, 23")
    if not args.x_anchors or len(set(args.x_anchors)) != len(args.x_anchors):
        parser.error("Provide unique X anchors")
    if not args.batch_sizes or len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error("Provide unique batch sizes")

    actual_upstream = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_upstream != EXPECTED_UPSTREAM:
        raise RuntimeError(
            f"Unexpected Model X-Ray submodule revision: {actual_upstream}; "
            f"expected {EXPECTED_UPSTREAM}"
        )

    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summary: list[dict] = []
    all_segments: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="e1_payload_length_audit_") as temporary:
        temp = Path(temporary)
        if args.payload_file is not None:
            payload_path = args.payload_file.expanduser().resolve(strict=True)
            payload_nbytes = payload_path.stat().st_size
            if payload_nbytes < 1:
                raise ValueError("Payload file is empty")
            digest = sha256_bytes(payload_path.read_bytes())
            summary, segments = audit_payload(
                payload_path, payload_kind="provided_file", payload_blocks=None,
                payload_sha=digest, payload_nbytes=payload_nbytes,
                batch_sizes=args.batch_sizes, x_anchors=args.x_anchors,
            )
            all_summary.extend(summary)
            all_segments.extend(segments)
        else:
            for blocks in args.payload_blocks:
                payload = deterministic_payload(BYTES_PER_BLOCK * blocks, args.seed + blocks)
                payload_path = temp / f"synthetic_{blocks:06d}_blocks.bin"
                payload_path.write_bytes(payload)
                summary, segments = audit_payload(
                    payload_path, payload_kind="synthetic_inert", payload_blocks=blocks,
                    payload_sha=sha256_bytes(payload), payload_nbytes=len(payload),
                    batch_sizes=args.batch_sizes, x_anchors=args.x_anchors,
                )
                all_summary.extend(summary)
                all_segments.extend(segments)

    summary_df = pd.DataFrame(all_summary)
    segments_df = pd.DataFrame(all_segments)
    summary_df.to_csv(out_dir / "e1_upstream_payload_segment_summary.csv", index=False, lineterminator="\n")
    segments_df.to_csv(out_dir / "e1_upstream_payload_segments.csv", index=False, lineterminator="\n")
    config = {
        "experiment_id": "e1_upstream_payload_length_audit_v1",
        "purpose": "deterministically quantify exact upstream batch payload segmentation",
        "upstream_commit": actual_upstream,
        "weights_or_detector_accessed": False,
        "training_performed": False,
        "validation_test_accessed": False,
        "payload_file_used": str(args.payload_file.expanduser().resolve()) if args.payload_file else None,
        "synthetic_payloads_are_inert_random_bytes": args.payload_file is None,
        "payload_blocks": None if args.payload_file else args.payload_blocks,
        "batch_sizes": args.batch_sizes,
        "x_anchors": args.x_anchors,
        "bytes_per_checkpoint_formula": "ceil(X * 2864 / 8) = X * 358",
        "source_semantics": (
            "Model X-Ray MalBytes.get_bytes(n_bytes=batch_size * bytes_per_checkpoint): "
            "tile the whole file only when shorter than the requested batch bytes, "
            "otherwise take the leading prefix; split consecutive bytes by checkpoint."
        ),
        "outputs_are_local_only": True,
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(summary_df.to_string(index=False))
    print(f"\nWrote local diagnostic outputs to {out_dir}")


if __name__ == "__main__":
    main()
