#!/usr/bin/env python3
"""Layer-balanced pair-sum-preserving dither QIM research prototype.

This module is a new E5 research prototype. It is intentionally separate from
scripts/e4/qim_embedding.py, whose scalar-dithered QIM implementation and
frozen E4 results must remain unchanged.

Each payload bit is repeated over keyed pairs of weights within parameter
layers. The contrast (w_i - w_j) is quantized to one of two dithered QIM
cosets. The pair is updated with equal and opposite displacements, preserving
its sum in real arithmetic (up to float32 rounding).
"""
from __future__ import annotations

import hashlib
import math
from typing import Final, Sequence

import numpy as np

ALGORITHM_ID: Final[str] = "layer-balanced-pair-sum-qim-v0.1"


def _derive_seed(
    *, master_seed: int, repeat: int, row_index: int, purpose: str
) -> int:
    for name, value in (
        ("master_seed", master_seed),
        ("repeat", repeat),
        ("row_index", row_index),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    material = (
        f"{ALGORITHM_ID}|{purpose}|{master_seed}|{repeat}|{row_index}"
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(material).digest()[:16], "big")


def _validate_payload(bits: np.ndarray) -> np.ndarray:
    payload = np.asarray(bits)
    if payload.ndim != 1 or payload.size == 0 or payload.size > 32:
        raise ValueError("bits must be a non-empty 1D vector of at most 32 bits")
    if payload.dtype.kind not in "biu" or not np.isin(payload, (0, 1)).all():
        raise ValueError("bits must contain only integer/bool values 0 or 1")
    return payload.astype(np.uint8, copy=False)


def _validate_layer_slices(
    layer_slices: Sequence[tuple[int, int]], n_weights: int
) -> tuple[tuple[int, int], ...]:
    if not isinstance(layer_slices, (list, tuple)) or not layer_slices:
        raise ValueError("layer_slices must be a non-empty sequence of (start, stop)")
    normalized: list[tuple[int, int]] = []
    expected_start = 0
    for index, item in enumerate(layer_slices):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"layer_slices[{index}] must contain (start, stop)")
        start, stop = item
        if (
            isinstance(start, bool)
            or isinstance(stop, bool)
            or not isinstance(start, (int, np.integer))
            or not isinstance(stop, (int, np.integer))
        ):
            raise ValueError(f"layer_slices[{index}] boundaries must be integers")
        start, stop = int(start), int(stop)
        if start != expected_start or stop <= start or stop > n_weights:
            raise ValueError(
                "layer_slices must be ordered, contiguous, non-empty and cover the vector"
            )
        normalized.append((start, stop))
        expected_start = stop
    if expected_start != n_weights:
        raise ValueError("layer_slices must cover every weight exactly once")
    return tuple(normalized)


def _validate_deltas(
    delta_by_layer: Sequence[float], n_layers: int
) -> np.ndarray:
    deltas = np.asarray(delta_by_layer, dtype=np.float64)
    if deltas.ndim != 1 or deltas.size != n_layers:
        raise ValueError("delta_by_layer must contain exactly one step per layer")
    if not np.isfinite(deltas).all() or np.any(deltas <= 0.0):
        raise ValueError("all layer quantization steps must be finite and positive")
    return deltas


def _layout(
    n_weights: int,
    n_bits: int,
    *,
    layer_slices: Sequence[tuple[int, int]],
    delta_by_layer: Sequence[float],
    repetitions: int,
    master_seed: int,
    repeat: int,
    row_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(repetitions, bool) or not isinstance(repetitions, (int, np.integer)):
        raise ValueError("repetitions must be a positive integer")
    if repetitions < 1:
        raise ValueError("repetitions must be a positive integer")

    layers = _validate_layer_slices(layer_slices, n_weights)
    deltas = _validate_deltas(delta_by_layer, len(layers))
    n_slots = int(n_bits) * int(repetitions)

    rng = np.random.Generator(
        np.random.PCG64(
            _derive_seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="pair-positions",
            )
        )
    )

    candidates: list[np.ndarray] = []
    for start, stop in layers:
        indices = rng.permutation(np.arange(start, stop, dtype=np.int64))
        usable = indices[: (indices.size // 2) * 2]
        candidates.append(usable.reshape(-1, 2))

    total_pairs = sum(int(values.shape[0]) for values in candidates)
    if total_pairs < n_slots:
        raise ValueError(
            f"insufficient pair capacity: need {n_slots}, have {total_pairs}"
        )

    # Round-robin allocation keeps repetitions spread across layers instead
    # of concentrating the entire payload in a single large parameter tensor.
    layer_order = rng.permutation(len(layers)).tolist()
    cursors = [0] * len(layers)
    selected_pairs: list[np.ndarray] = []
    selected_layers: list[int] = []
    while len(selected_pairs) < n_slots:
        made_progress = False
        for layer_index in layer_order:
            if cursors[layer_index] >= candidates[layer_index].shape[0]:
                continue
            selected_pairs.append(candidates[layer_index][cursors[layer_index]])
            selected_layers.append(layer_index)
            cursors[layer_index] += 1
            made_progress = True
            if len(selected_pairs) == n_slots:
                break
        if not made_progress:
            raise RuntimeError("pair allocator exhausted candidates unexpectedly")

    pairs = np.asarray(selected_pairs, dtype=np.int64)
    layer_ids = np.asarray(selected_layers, dtype=np.int64)
    dither_rng = np.random.Generator(
        np.random.PCG64(
            _derive_seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="pair-dithers",
            )
        )
    )
    dithers = dither_rng.random(n_slots) * deltas[layer_ids]
    return pairs, layer_ids, dithers


def embed_lpmp_qim(
    weights: np.ndarray,
    bits: np.ndarray,
    *,
    layer_slices: Sequence[tuple[int, int]],
    delta_by_layer: Sequence[float],
    repetitions: int = 8,
    master_seed: int = 2026,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Embed bits in within-layer weight contrasts using keyed pairwise QIM.

    For each selected pair (i, j), the contrast d = w[i] - w[j] is projected
    onto dither + delta_layer * (Z + bit/2). The pair center is held fixed and
    the two values receive opposite half-displacements. No cover weights are
    required by the decoder.
    """
    carrier = np.asarray(weights)
    if carrier.ndim != 1 or carrier.dtype != np.float32:
        raise ValueError("weights must be a 1D float32 vector")
    if not np.isfinite(carrier).all():
        raise ValueError("weights must contain only finite values")
    payload = _validate_payload(bits)
    slices = _validate_layer_slices(layer_slices, carrier.size)
    deltas = _validate_deltas(delta_by_layer, len(slices))
    pairs, layer_ids, dithers = _layout(
        carrier.size,
        payload.size,
        layer_slices=slices,
        delta_by_layer=deltas,
        repetitions=repetitions,
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
    )

    slot_bits = np.repeat(payload.astype(np.float64), int(repetitions))
    pair_values = carrier[pairs].astype(np.float64)
    contrasts = pair_values[:, 0] - pair_values[:, 1]
    slot_deltas = deltas[layer_ids]
    coset_origins = dithers + slot_bits * (slot_deltas / 2.0)
    lattice_indices = np.rint((contrasts - coset_origins) / slot_deltas)
    quantized_contrasts = coset_origins + lattice_indices * slot_deltas

    half_displacements = (quantized_contrasts - contrasts) / 2.0
    encoded64 = carrier.astype(np.float64)
    encoded64[pairs[:, 0]] += half_displacements
    encoded64[pairs[:, 1]] -= half_displacements
    encoded = encoded64.astype(np.float32)
    if not np.isfinite(encoded).all():
        raise FloatingPointError("LPMP-QIM produced non-finite float32 weights")
    return encoded


def decode_lpmp_qim(
    encoded_weights: np.ndarray,
    *,
    n_bits: int,
    layer_slices: Sequence[tuple[int, int]],
    delta_by_layer: Sequence[float],
    repetitions: int = 8,
    master_seed: int = 2026,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Blindly decode pairwise QIM bits by nearest-coset voting."""
    encoded = np.asarray(encoded_weights)
    if encoded.ndim != 1 or encoded.dtype != np.float32:
        raise ValueError("encoded_weights must be a 1D float32 vector")
    if not np.isfinite(encoded).all():
        raise ValueError("encoded_weights must contain only finite values")
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)):
        raise ValueError("n_bits must be an integer between 1 and 32")
    if not 1 <= int(n_bits) <= 32:
        raise ValueError("n_bits must be an integer between 1 and 32")

    slices = _validate_layer_slices(layer_slices, encoded.size)
    deltas = _validate_deltas(delta_by_layer, len(slices))
    pairs, layer_ids, dithers = _layout(
        encoded.size,
        int(n_bits),
        layer_slices=slices,
        delta_by_layer=deltas,
        repetitions=repetitions,
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
    )

    contrasts = (
        encoded[pairs[:, 0]].astype(np.float64)
        - encoded[pairs[:, 1]].astype(np.float64)
    )
    slot_deltas = deltas[layer_ids]
    phases = np.remainder(contrasts - dithers, slot_deltas)
    distance_to_zero = np.minimum(phases, slot_deltas - phases)
    distance_to_one = np.abs(phases - slot_deltas / 2.0)
    votes = (distance_to_one < distance_to_zero).astype(np.uint8)
    vote_matrix = votes.reshape(int(n_bits), int(repetitions))
    return (vote_matrix.sum(axis=1) > (int(repetitions) / 2.0)).astype(np.uint8)


def relative_l2(original: np.ndarray, modified: np.ndarray) -> float:
    """Return ||modified-original||_2 / ||original||_2 in float64 arithmetic."""
    before = np.asarray(original)
    after = np.asarray(modified)
    if before.shape != after.shape or before.ndim != 1:
        raise ValueError("original and modified must be 1D arrays with identical shape")
    a = before.astype(np.float64)
    b = after.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("original and modified weights must be finite")
    denominator = float(np.linalg.norm(a))
    if not math.isfinite(denominator) or denominator == 0.0:
        raise ValueError("original weights must have a finite, non-zero L2 norm")
    return float(np.linalg.norm(b - a) / denominator)


def layer_pair_sum_error(
    original: np.ndarray,
    modified: np.ndarray,
    layer_slices: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Return absolute per-layer sum differences (float64 accumulation)."""
    before = np.asarray(original)
    after = np.asarray(modified)
    if before.ndim != 1 or after.shape != before.shape:
        raise ValueError("original and modified must be 1D arrays with identical shape")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("weights must contain only finite values")
    slices = _validate_layer_slices(layer_slices, before.size)
    return np.asarray(
        [
            abs(
                float(np.sum(after[start:stop], dtype=np.float64))
                - float(np.sum(before[start:stop], dtype=np.float64))
            )
            for start, stop in slices
        ],
        dtype=np.float64,
    )
