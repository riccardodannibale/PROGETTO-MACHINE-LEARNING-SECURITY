from __future__ import annotations

import unittest

import numpy as np

from scripts.e5.lepa_qim import (
    decode_lepa_qim,
    embed_lepa_qim,
    layer_squared_norms,
    relative_l2,
)


def weights(seed: int = 2026) -> np.ndarray:
    return np.random.default_rng(seed).normal(
        0.0, 0.08, size=2864
    ).astype(np.float32)


LAYERS = ((0, 512), (512, 1024), (1024, 1800), (1800, 2864))
BITS = np.asarray([0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0], dtype=np.uint8)


class LEPAQIMTests(unittest.TestCase):
    def test_clean_round_trip_and_input_is_unchanged(self):
        carrier = weights()
        original = carrier.copy()
        embedded = embed_lepa_qim(
            carrier, BITS, layer_slices=LAYERS, levels=64,
            repetitions=8, master_seed=19, repeat=2, row_index=17,
        )
        decoded = decode_lepa_qim(
            embedded, n_bits=len(BITS), layer_slices=LAYERS, levels=64,
            repetitions=8, master_seed=19, repeat=2, row_index=17,
        )
        np.testing.assert_array_equal(decoded, BITS)
        np.testing.assert_array_equal(carrier, original)
        self.assertEqual(embedded.dtype, np.float32)
        self.assertTrue(np.isfinite(embedded).all())
        self.assertGreater(relative_l2(carrier, embedded), 0.0)

    def test_every_selected_pair_preserves_radius_and_layer_norm(self):
        carrier = weights()
        embedded = embed_lepa_qim(
            carrier, BITS, layer_slices=LAYERS, levels=64,
            repetitions=8, master_seed=22, row_index=7,
        )
        before = layer_squared_norms(carrier, LAYERS)
        after = layer_squared_norms(embedded, LAYERS)
        np.testing.assert_allclose(after, before, rtol=2e-7, atol=2e-7)

    def test_embedding_is_deterministic_for_same_key_and_identity(self):
        carrier = weights()
        first = embed_lepa_qim(
            carrier, BITS, layer_slices=LAYERS, levels=64,
            master_seed=31, row_index=9,
        )
        second = embed_lepa_qim(
            carrier, BITS, layer_slices=LAYERS, levels=64,
            master_seed=31, row_index=9,
        )
        np.testing.assert_array_equal(first, second)

    def test_wrong_key_changes_pair_selection_and_does_not_decode_payload(self):
        carrier = weights()
        embedded = embed_lepa_qim(
            carrier, BITS, layer_slices=LAYERS, levels=64,
            master_seed=40, row_index=4,
        )
        decoded = decode_lepa_qim(
            embedded, n_bits=len(BITS), layer_slices=LAYERS, levels=64,
            master_seed=41, row_index=4,
        )
        self.assertFalse(np.array_equal(decoded, BITS))

    def test_repetition_tolerates_small_awgn(self):
        carrier = weights()
        embedded = embed_lepa_qim(
            carrier, BITS, layer_slices=LAYERS, levels=64,
            repetitions=8, master_seed=12, row_index=5,
        )
        noise = np.random.default_rng(20261130).normal(
            0.0, 0.00005, size=embedded.size
        )
        noisy = (embedded.astype(np.float64) + noise).astype(np.float32)
        decoded = decode_lepa_qim(
            noisy, n_bits=len(BITS), layer_slices=LAYERS, levels=64,
            repetitions=8, master_seed=12, row_index=5,
        )
        np.testing.assert_array_equal(decoded, BITS)

    def test_invalid_layout_levels_payload_and_weight_dtype_are_rejected(self):
        carrier = weights()
        with self.assertRaises(ValueError):
            embed_lepa_qim(
                carrier, BITS, layer_slices=((0, 100), (101, 2864)),
                levels=64,
            )
        with self.assertRaises(ValueError):
            embed_lepa_qim(carrier, BITS, layer_slices=LAYERS, levels=3)
        with self.assertRaises(ValueError):
            embed_lepa_qim(
                carrier, np.asarray([0, 2]), layer_slices=LAYERS, levels=64
            )
        with self.assertRaises(ValueError):
            embed_lepa_qim(
                np.asarray(carrier, dtype=np.float64), BITS,
                layer_slices=LAYERS, levels=64,
            )

    def test_too_few_pairs_are_rejected(self):
        small = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        with self.assertRaises(ValueError):
            embed_lepa_qim(
                small, BITS, layer_slices=((0, 4),), levels=64,
                repetitions=8,
            )


if __name__ == "__main__":
    unittest.main()
