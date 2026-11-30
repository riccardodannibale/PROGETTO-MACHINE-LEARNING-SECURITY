from __future__ import annotations

import unittest

from scripts.e5.run_original_maleficnet import (
    EXPECTED_UPSTREAM_COMMIT,
    flatten_detector_weights,
    flatten_injector_weights,
    synthetic_inert_payload,
)


class OriginalMaleficNetRunnerTests(unittest.TestCase):
    def test_synthetic_payload_is_printable_and_deterministic(self):
        first = synthetic_inert_payload(seed=2026, n_bytes=256)
        second = synthetic_inert_payload(seed=2026, n_bytes=256)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 256)
        self.assertTrue(all(32 <= byte <= 126 for byte in first))
        self.assertIn(b"NOT EXECUTABLE", first)

    def test_payload_seed_changes_content(self):
        first = synthetic_inert_payload(seed=1, n_bytes=128)
        second = synthetic_inert_payload(seed=2, n_bytes=128)
        self.assertNotEqual(first, second)

    def test_payload_size_is_guarded(self):
        for size in (0, 32, 4097):
            with self.subTest(size=size), self.assertRaises(ValueError):
                synthetic_inert_payload(seed=1, n_bytes=size)

    def test_payload_seed_is_guarded(self):
        with self.assertRaises(ValueError):
            synthetic_inert_payload(seed=-1, n_bytes=64)
        with self.assertRaises(ValueError):
            synthetic_inert_payload(seed=True, n_bytes=64)

    def test_injector_and_detector_vector_orders_are_distinct_and_exact(self):
        class FakeTensor:
            def __init__(self, value, dtype="torch.float32"):
                import numpy as np
                self.value = np.asarray(value, dtype=np.float32)
                self.dtype = dtype

            def detach(self):
                return self

            def cpu(self):
                return self

            def contiguous(self):
                return self

            def numpy(self):
                return self.value

        state = {
            "conv.weight": FakeTensor([[1.0, 2.0], [3.0, 4.0]]),
            "conv.bias": FakeTensor([10.0]),
            "head.weight": FakeTensor([[5.0, 6.0]]),
            "counter": FakeTensor([7.0], dtype="torch.int64"),
        }
        injector_vector, injector_layout = flatten_injector_weights(state)
        detector_vector, detector_layout = flatten_detector_weights(state)
        # Upstream injector selects weight keys and drops the final one.
        self.assertEqual(injector_vector.tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual([x["name"] for x in injector_layout], ["conv.weight"])
        # Model X-Ray's extract_weights_pytorch includes all float32 state values.
        self.assertEqual(detector_vector.tolist(), [1.0, 2.0, 3.0, 4.0, 10.0, 5.0, 6.0])
        self.assertEqual(
            [x["name"] for x in detector_layout],
            ["conv.weight", "conv.bias", "head.weight"],
        )

    def test_expected_submodule_commit_is_pinned(self):
        self.assertEqual(len(EXPECTED_UPSTREAM_COMMIT), 40)


if __name__ == "__main__":
    unittest.main()
