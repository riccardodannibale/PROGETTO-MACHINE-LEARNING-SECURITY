#!/usr/bin/env python3
"""Layer-balanced pairwise angular QIM with pair-norm preservation.

This E5 research candidate encodes each bit in the polar angle of keyed pairs
of weights from the same parameter layer. It rotates each pair while holding
its radius constant. Consequently, every selected pair preserves its squared
L2 norm in real arithmetic; the full layer L2 norm is preserved as well,
up to float32 rounding.

This is a research proposal, not a claim of global novelty. It is intentionally
separate from scalar QIM (E4) and the earlier pair-contrast LPMP-QIM prototype.
"""
from __future__ import annotations

import hashlib
import math
from typing import Final, Sequence

import numpy as np

ALGORITHM_ID: Final[str] = "layer-balanced-pairwise-angular-qim-v0.1"
TWO_PI: Final[float] = 2.0 * math.pi


def _seed(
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


def _payload(bits: np.ndarray) -> np.ndarray:
    values = np.asarray(bits)
    if values.ndim != 1 or values.size == 0 or values.size > 32:
        raise ValueError("bits must be a non-empty 1D vector of at most 32 bits")
    if values.dtype.kind not in "biu" or not np.isin(values, (0, 1)).all():
        raise ValueError("bits must contain only integer/bool values 0 or 1")
    return values.astype(np.uint8, copy=False)


def _layers(
    layer_slices: Sequence[tuple[int, int]], n_weights: int
) -> tuple[tuple[int, int], ...]:
    if not isinstance(layer_slices, (list, tuple)) or not layer_slices:
        raise ValueError("layer_slices must be a non-empty sequence")
    result = []
    next_start = 0
    for i, item in enumerate(layer_slices):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"layer_slices[{i}] must be (start, stop)")
        start, stop = item
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in item):
            raise ValueError(f"layer_slices[{i}] boundaries must be integers")
        start, stop = int(start), int(stop)
        if start != next_start or stop <= start or stop > n_weights:
            raise ValueError("layer_slices must be ordered, contiguous and non-empty")
        # A one-coefficient tensor is a valid layer segment; it contributes
        # no pair candidates but remains part of the full layer norm accounting.
        result.append((start, stop))
        next_start = stop
    if next_start != n_weights:
        raise ValueError("layer_slices must cover every coefficient exactly once")
    return tuple(result)


def _angle_step(levels: int) -> float:
    if isinstance(levels, bool) or not isinstance(levels, (int, np.integer)):
        raise ValueError("levels must be an integer")
    if not 4 <= int(levels) <= 8192:
        raise ValueError("levels must be between 4 and 8192")
    return TWO_PI / int(levels)


def _layout(
    n_weights: int,
    n_bits: int,
    *,
    layer_slices: Sequence[tuple[int, int]],
    repetitions: int,
    levels: int,
    master_seed: int,
    repeat: int,
    row_index: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if isinstance(repetitions, bool) or not isinstance(repetitions, (int, np.integer)):
        raise ValueError("repetitions must be a positive integer")
    if int(repetitions) < 1:
        raise ValueError("repetitions must be a positive integer")
    slices = _layers(layer_slices, n_weights)
    n_slots = int(n_bits) * int(repetitions)

    rng = np.random.Generator(
        np.random.PCG64(
            _seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="pair-positions",
            )
        )
    )
    per_layer: list[np.ndarray] = []
    for start, stop in slices:
        permuted = rng.permutation(np.arange(start, stop, dtype=np.int64))
        usable = permuted[: (len(permuted) // 2) * 2]
        per_layer.append(usable.reshape(-1, 2))

    total = sum(len(pairs) for pairs in per_layer)
    if total < n_slots:
        raise ValueError(f"insufficient pair capacity: need {n_slots}, have {total}")

    order = rng.permutation(len(slices)).tolist()
    cursors = [0] * len(slices)
    chosen: list[np.ndarray] = []
    while len(chosen) < n_slots:
        progressed = False
        for layer_id in order:
            if cursors[layer_id] >= len(per_layer[layer_id]):
                continue
            chosen.append(per_layer[layer_id][cursors[layer_id]])
            cursors[layer_id] += 1
            progressed = True
            if len(chosen) == n_slots:
                break
        if not progressed:
            raise RuntimeError("angular QIM pair allocator exhausted unexpectedly")

    pairs = np.asarray(chosen, dtype=np.int64)
    delta = _angle_step(levels)
    dither_rng = np.random.Generator(
        np.random.PCG64(
            _seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="angular-dithers",
            )
        )
    )
    dithers = dither_rng.uniform(0.0, delta, size=n_slots)
    return pairs, dithers, delta


def embed_lepa_qim(
    weights: np.ndarray,
    bits: np.ndarray,
    *,
    layer_slices: Sequence[tuple[int, int]],
    levels: int,
    repetitions: int = 8,
    master_seed: int = 2026,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Embed bits by quantizing keyed pair angles on the circle.

    For each selected pair, radius r=sqrt(w_i**2+w_j**2) is unchanged. The
    angle is projected to one of two dithered circular cosets. Since
    2*pi = levels * delta_theta, circular wrapping preserves the same lattice.
    """
    carrier = np.asarray(weights)
    if carrier.ndim != 1 or carrier.dtype != np.float32:
        raise ValueError("weights must be a 1D float32 vector")
    if not np.isfinite(carrier).all():
        raise ValueError("weights must contain only finite values")
    payload = _payload(bits)
    pairs, dithers, delta = _layout(
        carrier.size,
        payload.size,
        layer_slices=layer_slices,
        repetitions=repetitions,
        levels=levels,
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
    )

    selected = carrier[pairs].astype(np.float64)
    radii = np.hypot(selected[:, 0], selected[:, 1])
    if np.any(radii <= np.finfo(np.float64).tiny):
        raise ValueError("selected pair has zero radius; cannot encode an angle")
    angles = np.arctan2(selected[:, 1], selected[:, 0])
    slot_bits = np.repeat(payload.astype(np.float64), int(repetitions))
    origins = dithers + slot_bits * (delta / 2.0)
    indices = np.rint((angles - origins) / delta)
    quantized_angles = np.remainder(origins + indices * delta, TWO_PI)

    encoded = carrier.astype(np.float64)
    encoded[pairs[:, 0]] = radii * np.cos(quantized_angles)
    encoded[pairs[:, 1]] = radii * np.sin(quantized_angles)
    result = encoded.astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("LEPA-QIM produced non-finite float32 weights")
    return result


def decode_lepa_qim(
    encoded_weights: np.ndarray,
    *,
    n_bits: int,
    layer_slices: Sequence[tuple[int, int]],
    levels: int,
    repetitions: int = 8,
    master_seed: int = 2026,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Blindly decode angular QIM bits from pair angles."""
    encoded = np.asarray(encoded_weights)
    if encoded.ndim != 1 or encoded.dtype != np.float32:
        raise ValueError("encoded_weights must be a 1D float32 vector")
    if not np.isfinite(encoded).all():
        raise ValueError("encoded_weights must contain only finite values")
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)):
        raise ValueError("n_bits must be an integer between 1 and 32")
    if not 1 <= int(n_bits) <= 32:
        raise ValueError("n_bits must be an integer between 1 and 32")
    pairs, dithers, delta = _layout(
        encoded.size,
        int(n_bits),
        layer_slices=layer_slices,
        repetitions=repetitions,
        levels=levels,
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
    )
    selected = encoded[pairs].astype(np.float64)
    if np.any(np.hypot(selected[:, 0], selected[:, 1]) <= np.finfo(np.float64).tiny):
        raise ValueError("received pair has zero radius; cannot decode an angle")
    angles = np.arctan2(selected[:, 1], selected[:, 0])
    phases = np.remainder(angles - dithers, delta)
    d0 = np.minimum(phases, delta - phases)
    d1 = np.abs(phases - delta / 2.0)
    votes = (d1 < d0).astype(np.uint8)
    vote_matrix = votes.reshape(int(n_bits), int(repetitions))
    return (vote_matrix.sum(axis=1) > int(repetitions) / 2.0).astype(np.uint8)


def relative_l2(original: np.ndarray, modified: np.ndarray) -> float:
    before = np.asarray(original)
    after = np.asarray(modified)
    if before.shape != after.shape or before.ndim != 1:
        raise ValueError("original and modified must be 1D arrays with identical shape")
    a = before.astype(np.float64)
    b = after.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("weights must be finite")
    norm = float(np.linalg.norm(a))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("original weights must have a finite non-zero L2 norm")
    return float(np.linalg.norm(b - a) / norm)


def layer_squared_norms(
    weights: np.ndarray,
    layer_slices: Sequence[tuple[int, int]],
) -> np.ndarray:
    values = np.asarray(weights)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("weights must be a finite 1D vector")
    slices = _layers(layer_slices, values.size)
    return np.asarray(
        [
            np.sum(values[start:stop].astype(np.float64) ** 2, dtype=np.float64)
            for start, stop in slices
        ],
        dtype=np.float64,
    )
