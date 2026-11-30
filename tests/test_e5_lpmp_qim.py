from __future__ import annotations

import unittest

import numpy as np

from scripts.e5.lpmp_qim import (
    decode_lpmp_qim,
    embed_lpmp_qim,
    layer_pair_sum_error,
    relative_l2,
)


def fixture_weights(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.08, size=2864).astype(np.float32)


LAYER_SLICES = ((0, 512), (512, 1024), (1024, 1800), (1800, 2864))
LAYER_DELTAS = (0.008, 0.009, 0.007, 0.010)
PAYLOAD = np.asarray([0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0], dtype=np.uint8)


class LPMPQIMTests(unittest.TestCase):
    def test_clean_round_trip_and_input_is_unchanged(self):
        weights = fixture_weights()
        original = weights.copy()
        encoded = embed_lpmp_qim(
            weights,
            PAYLOAD,
            layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS,
            repetitions=8,
            master_seed=123,
            repeat=2,
            row_index=17,
        )
        decoded = decode_lpmp_qim(
            encoded,
            n_bits=PAYLOAD.size,
            layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS,
            repetitions=8,
            master_seed=123,
            repeat=2,
            row_index=17,
        )
        np.testing.assert_array_equal(decoded, PAYLOAD)
        np.testing.assert_array_equal(weights, original)
        self.assertEqual(encoded.dtype, np.float32)
        self.assertTrue(np.isfinite(encoded).all())
        self.assertGreater(relative_l2(weights, encoded), 0.0)

    def test_layer_pair_sums_are_preserved_with_float32_rounding_tolerance(self):
        weights = fixture_weights()
        encoded = embed_lpmp_qim(
            weights,
            PAYLOAD,
            layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS,
            master_seed=11,
            row_index=4,
        )
        errors = layer_pair_sum_error(weights, encoded, LAYER_SLICES)
        self.assertEqual(errors.shape, (len(LAYER_SLICES),))
        self.assertLess(float(np.max(errors)), 2e-6)

    def test_same_configuration_is_deterministic(self):
        weights = fixture_weights()
        first = embed_lpmp_qim(
            weights, PAYLOAD, layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS, master_seed=9, row_index=5,
        )
        second = embed_lpmp_qim(
            weights, PAYLOAD, layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS, master_seed=9, row_index=5,
        )
        np.testing.assert_array_equal(first, second)

    def test_wrong_key_changes_decoding_layout(self):
        weights = fixture_weights()
        encoded = embed_lpmp_qim(
            weights, PAYLOAD, layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS, master_seed=10, row_index=8,
        )
        decoded = decode_lpmp_qim(
            encoded, n_bits=PAYLOAD.size, layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS, master_seed=11, row_index=8,
        )
        self.assertFalse(np.array_equal(decoded, PAYLOAD))

    def test_repetitions_tolerate_small_additive_noise(self):
        weights = fixture_weights()
        encoded = embed_lpmp_qim(
            weights, PAYLOAD, layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS, repetitions=8,
            master_seed=123, row_index=4,
        )
        rng = np.random.default_rng(20261130)
        noise = rng.normal(0.0, 0.00005, size=encoded.size)
        noisy = (encoded.astype(np.float64) + noise).astype(np.float32)
        decoded = decode_lpmp_qim(
            noisy, n_bits=PAYLOAD.size, layer_slices=LAYER_SLICES,
            delta_by_layer=LAYER_DELTAS, repetitions=8,
            master_seed=123, row_index=4,
        )
        np.testing.assert_array_equal(decoded, PAYLOAD)

    def test_invalid_layer_layout_and_capacity_are_rejected(self):
        weights = fixture_weights()
        with self.assertRaises(ValueError):
            embed_lpmp_qim(
                weights, PAYLOAD, layer_slices=((0, 100), (101, 2864)),
                delta_by_layer=(0.01, 0.01), row_index=1,
            )
        with self.assertRaises(ValueError):
            embed_lpmp_qim(
                weights, PAYLOAD, layer_slices=LAYER_SLICES,
                delta_by_layer=(0.01, 0.01), row_index=1,
            )
        with self.assertRaises(ValueError):
            embed_lpmp_qim(
                np.ones(64, dtype=np.float32),
                PAYLOAD,
                layer_slices=((0, 16), (16, 32), (32, 48), (48, 64)),
                delta_by_layer=(0.01, 0.01, 0.01, 0.01),
                repetitions=8,
                row_index=1,
            )

    def test_invalid_payload_weights_and_deltas_are_rejected(self):
        weights = fixture_weights()
        with self.assertRaises(ValueError):
            embed_lpmp_qim(
                weights, np.asarray([0, 2]), layer_slices=LAYER_SLICES,
                delta_by_layer=LAYER_DELTAS,
            )
        with self.assertRaises(ValueError):
            embed_lpmp_qim(
                weights, PAYLOAD, layer_slices=LAYER_SLICES,
                delta_by_layer=(0.01, 0.0, 0.01, 0.01),
            )
        with self.assertRaises(ValueError):
            embed_lpmp_qim(
                np.asarray(weights, dtype=np.float64), PAYLOAD,
                layer_slices=LAYER_SLICES, delta_by_layer=LAYER_DELTAS,
            )


if __name__ == "__main__":
    unittest.main()
