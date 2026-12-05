from __future__ import annotations

import unittest
import numpy as np

from scripts.e4.qim_embedding import decode_qim, embed_qim, relative_l2


def fixture_weights(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.08, size=2864).astype(np.float32)


class QIMEmbeddingTests(unittest.TestCase):
    def test_clean_round_trip_and_input_is_unchanged(self):
        weights = fixture_weights()
        original = weights.copy()
        bits = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0], dtype=np.uint8)
        encoded = embed_qim(weights, bits, delta=0.004, repetitions=8,
                            master_seed=123, repeat=2, row_index=17)
        decoded = decode_qim(encoded, n_bits=bits.size, delta=0.004, repetitions=8,
                             master_seed=123, repeat=2, row_index=17)
        np.testing.assert_array_equal(decoded, bits)
        np.testing.assert_array_equal(weights, original)
        self.assertEqual(encoded.dtype, np.float32)
        self.assertTrue(np.isfinite(encoded).all())
        self.assertGreater(relative_l2(weights, encoded), 0.0)

    def test_same_configuration_is_deterministic(self):
        weights = fixture_weights()
        bits = np.array([0, 1, 0, 1], dtype=np.uint8)
        a = embed_qim(weights, bits, delta=0.003, master_seed=9, row_index=5)
        b = embed_qim(weights, bits, delta=0.003, master_seed=9, row_index=5)
        np.testing.assert_array_equal(a, b)

    def test_wrong_key_changes_decoding_layout(self):
        weights = fixture_weights()
        bits = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1], dtype=np.uint8)
        encoded = embed_qim(weights, bits, delta=0.004, master_seed=10, row_index=8)
        wrong = decode_qim(encoded, n_bits=bits.size, delta=0.004,
                           master_seed=11, row_index=8)
        self.assertFalse(np.array_equal(wrong, bits))

    def test_repeated_bits_tolerate_small_additive_noise(self):
        weights = fixture_weights()
        bits = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
        delta = 0.004
        encoded = embed_qim(weights, bits, delta=delta, repetitions=8,
                            master_seed=123, repeat=0, row_index=4)
        rng = np.random.default_rng(2026)
        noisy = (encoded.astype(np.float64) + rng.normal(0.0, delta / 30.0, encoded.size)).astype(np.float32)
        decoded = decode_qim(noisy, n_bits=bits.size, delta=delta, repetitions=8,
                             master_seed=123, repeat=0, row_index=4)
        np.testing.assert_array_equal(decoded, bits)

    def test_invalid_delta_is_rejected(self):
        weights = fixture_weights()
        bits = np.array([0, 1], dtype=np.uint8)
        for bad_delta in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(delta=bad_delta), self.assertRaises(ValueError):
                embed_qim(weights, bits, delta=bad_delta)

    def test_invalid_shapes_types_and_insufficient_capacity_are_rejected(self):
        with self.assertRaises(ValueError):
            embed_qim(np.ones((2, 20), dtype=np.float32), np.array([0, 1]), delta=0.1)
        with self.assertRaises(ValueError):
            embed_qim(np.ones(20, dtype=np.float64), np.array([0, 1]), delta=0.1)
        with self.assertRaises(ValueError):
            embed_qim(np.ones(20, dtype=np.float32), np.array([0, 1]), delta=0.1, repetitions=11)
        with self.assertRaises(ValueError):
            embed_qim(np.ones(20, dtype=np.float32), np.array([0, 2]), delta=0.1)

    def test_zero_or_nonfinite_carrier_is_rejected(self):
        with self.assertRaises(ValueError):
            relative_l2(np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32))
        with self.assertRaises(ValueError):
            embed_qim(np.array([1.0, np.nan], dtype=np.float32), np.array([0]), delta=0.1)
        with self.assertRaises(ValueError):
            relative_l2(np.ones(2), np.array([1.0, np.nan]))


if __name__ == "__main__":
    unittest.main()
