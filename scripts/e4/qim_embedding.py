#!/usr/bin/env python3
"""Scalar dithered QIM for inert payloads in float32 CNN weight vectors.

This is a project-specific E4 research implementation. It does not modify
Model X-Ray and does not embed data in the detector. The host CNN weights are
the carrier. The decoder requires the same key/configuration but not the
original cover weights.
"""
from __future__ import annotations

import hashlib
import math
from typing import Final

import numpy as np

ALGORITHM_ID: Final[str] = "scalar-dithered-qim-v1"


def _derive_seed(*, master_seed: int, repeat: int, row_index: int, purpose: str) -> int:
    """Derive a deterministic, domain-separated seed for one host checkpoint."""
    if master_seed < 0 or repeat < 0 or row_index < 0:
        raise ValueError("master_seed, repeat and row_index must be non-negative")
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


def _layout(
    n_weights: int,
    n_bits: int,
    *,
    repetitions: int,
    master_seed: int,
    repeat: int,
    row_index: int,
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    if n_weights <= 0:
        raise ValueError("weight vector must not be empty")
    if isinstance(repetitions, bool) or not isinstance(repetitions, (int, np.integer)) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    n_selected = n_bits * repetitions
    if n_selected > n_weights:
        raise ValueError(
            f"not enough weights: need {n_selected} distinct positions, have {n_weights}"
        )
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite positive scalar")

    index_rng = np.random.Generator(
        np.random.PCG64(
            _derive_seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="positions",
            )
        )
    )
    indices = index_rng.permutation(n_weights)[:n_selected].reshape(n_bits, repetitions)

    dither_rng = np.random.Generator(
        np.random.PCG64(
            _derive_seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="dither",
            )
        )
    )
    dithers = dither_rng.uniform(0.0, delta, size=(n_bits, repetitions))
    return indices, dithers


def embed_qim(
    weights: np.ndarray,
    bits: np.ndarray,
    *,
    delta: float,
    repetitions: int = 8,
    master_seed: int = 42,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Embed bits by quantizing keyed weight positions to alternating QIM cosets.

    For bit b and keyed dither d, the selected scalar is projected onto
    d + delta * (Z + b/2). Each bit is repeated over distinct weight positions.
    The returned array is float32 and the input is never modified.
    """
    carrier = np.asarray(weights)
    if carrier.ndim != 1 or carrier.dtype != np.float32:
        raise ValueError("weights must be a 1D float32 vector")
    if not np.isfinite(carrier).all():
        raise ValueError("weights must contain only finite values")
    payload = _validate_payload(bits)
    indices, dithers = _layout(
        carrier.size,
        payload.size,
        repetitions=repetitions,
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
        delta=delta,
    )

    original = carrier[indices].astype(np.float64)
    bit_offsets = payload.astype(np.float64)[:, None] * (float(delta) / 2.0)
    coset_origins = dithers + bit_offsets
    lattice_index = np.rint((original - coset_origins) / float(delta))
    quantized = coset_origins + lattice_index * float(delta)

    encoded = carrier.copy()
    encoded[indices.reshape(-1)] = quantized.astype(np.float32).reshape(-1)
    if not np.isfinite(encoded).all():
        raise FloatingPointError("QIM produced non-finite float32 weights")
    return encoded


def decode_qim(
    encoded_weights: np.ndarray,
    *,
    n_bits: int,
    delta: float,
    repetitions: int = 8,
    master_seed: int = 42,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Blindly decode bits using keyed positions/dithers and majority voting.

    No original/benign weight vector is required. The decoder must know delta,
    repetitions, master_seed, repeat and row_index used by the encoder.
    """
    encoded = np.asarray(encoded_weights)
    if encoded.ndim != 1 or encoded.dtype != np.float32:
        raise ValueError("encoded_weights must be a 1D float32 vector")
    if not np.isfinite(encoded).all():
        raise ValueError("encoded_weights must contain only finite values")
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or not 1 <= int(n_bits) <= 32:
        raise ValueError("n_bits must be an integer between 1 and 32")
    indices, dithers = _layout(
        encoded.size,
        int(n_bits),
        repetitions=repetitions,
        master_seed=master_seed,
        repeat=repeat,
        row_index=row_index,
        delta=delta,
    )

    values = encoded[indices].astype(np.float64)
    phases = np.remainder(values - dithers, float(delta))
    distance_to_zero = np.minimum(phases, float(delta) - phases)
    distance_to_one = np.abs(phases - float(delta) / 2.0)
    repeated_votes = (distance_to_one < distance_to_zero).astype(np.uint8)
    # Strict majority; an exact tie is resolved to bit 0 deterministically.
    return (repeated_votes.sum(axis=1) > (repetitions / 2.0)).astype(np.uint8)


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


def generate_inert_payload(
    n_bits: int = 16,
    *,
    master_seed: int = 42,
    repeat: int = 0,
    row_index: int = 0,
) -> np.ndarray:
    """Generate deterministic synthetic bits for one source checkpoint."""
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or not 1 <= int(n_bits) <= 32:
        raise ValueError("n_bits must be an integer between 1 and 32")
    rng = np.random.Generator(
        np.random.PCG64(
            _derive_seed(
                master_seed=master_seed,
                repeat=repeat,
                row_index=row_index,
                purpose="payload",
            )
        )
    )
    return rng.integers(0, 2, size=int(n_bits), dtype=np.uint8)
