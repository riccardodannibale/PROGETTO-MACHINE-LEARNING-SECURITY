#!/usr/bin/env python3
"""Unit and integration tests for scripts/e4/e4_bc_data_generator.py."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.e4.e4_bc_data_generator import (  # noqa: E402
    C_ETA_SEED_OFFSET,
    C_TRAINING_ETAS,
    DEFAULT_E4_DATA_DIR,
    DEFAULT_E4_MANIFEST_DIR,
    EXPECTED_DELTA_ABSOLUTE,
    EXPECTED_IMSIZE,
    EXPECTED_N_WEIGHTS,
    EXPECTED_REFERENCE_RMS,
    N_REPEATS,
    QIM_MASTER_SEED,
    QIM_N_BITS,
    QIM_REPETITIONS,
    SUPPORT_SELECTION_SEED,
    VALIDATION_NOISE_REPEAT,
    build_fit_support_dataset,
    build_shared_validation_datasets,
    load_verified_e4_non_test_pool,
    run_dry_run_audit,
    verify_and_load_specs,
)
from scripts.e4.qim_embedding import (  # noqa: E402
    decode_qim,
    embed_qim,
    generate_inert_payload,
)
from scripts.e4.run_qim_awgn_pilot import apply_awgn, sample_awgn  # noqa: E402


def fast_stub_gf_converter(weights_2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(weights_2d, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite weights reached GF converter")
    padded = np.zeros((arr.shape[0], EXPECTED_IMSIZE * EXPECTED_IMSIZE), dtype=np.float32)
    padded[:, : arr.shape[1]] = arr
    return padded.reshape(arr.shape[0], EXPECTED_IMSIZE, EXPECTED_IMSIZE)


class TestE4BCDataGeneratorUnit(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = verify_and_load_specs(DEFAULT_E4_MANIFEST_DIR)
        self.manifest = pd.read_csv(DEFAULT_E4_DATA_DIR / "e4_source_manifest.csv")
        self.n_models = len(self.manifest)

        rng = np.random.Generator(np.random.PCG64(999))
        weights = rng.normal(0.0, 0.15, size=(self.n_models, EXPECTED_N_WEIGHTS)).astype(
            np.float32
        )
        test_mask = (self.manifest["split"] == "test").to_numpy()
        weights[test_mask] = np.nan

        self._tmp_dir = Path(tempfile.mkdtemp(prefix="test_e4_bc_"))
        np.save(self._tmp_dir / "weights.npy", weights)
        (self._tmp_dir / "e4_source_manifest.csv").write_bytes(
            (DEFAULT_E4_DATA_DIR / "e4_source_manifest.csv").read_bytes()
        )
        self.pool = load_verified_e4_non_test_pool(
            self._tmp_dir, specs=self.specs, verify_hashes=False
        )

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def test_strict_test_split_isolation(self) -> None:
        self.assertEqual(self.pool.train_row_indices.size, 3583)
        self.assertEqual(self.pool.val_row_indices.size, 767)
        self.assertEqual(len(self.pool.test_row_indices_excluded), 769)

        test_row = self.pool.test_row_indices_excluded[0]
        with self.assertRaises(PermissionError):
            self.pool.get_weights(test_row, expected_split="test")
        with self.assertRaises(PermissionError):
            self.pool.get_weights(test_row, expected_split="train")
        with self.assertRaises(PermissionError):
            self.pool.get_metadata(test_row)

    def test_support_order_labels_and_eta_permutations_all_repeats(self) -> None:
        seen_c_permutations = set()
        for repeat in range(N_REPEATS):
            fit_b = build_fit_support_dataset(
                self.specs, self.pool, detector="B", repeat=repeat, gf_converter=fast_stub_gf_converter
            )
            fit_c = build_fit_support_dataset(
                self.specs, self.pool, detector="C", repeat=repeat, gf_converter=fast_stub_gf_converter
            )

            self.assertEqual(fit_b.images.shape, (6, 100, 100))
            self.assertEqual(fit_c.images.shape, (6, 100, 100))
            self.assertEqual(fit_b.labels.tolist(), [0, 1, 0, 1, 0, 1])
            self.assertEqual(fit_c.labels.tolist(), [0, 1, 0, 1, 0, 1])

            self.assertEqual(fit_b.fit_seed, 2026 + 1000 * repeat)
            self.assertEqual(fit_c.fit_seed, fit_b.fit_seed)
            b_rows = [r["row_index"] for r in fit_b.records]
            c_rows = [r["row_index"] for r in fit_c.records]
            self.assertEqual(b_rows, c_rows)
            self.assertEqual(b_rows[0], b_rows[1])
            self.assertEqual(b_rows[2], b_rows[3])
            self.assertEqual(b_rows[4], b_rows[5])
            self.assertEqual(len({b_rows[0], b_rows[2], b_rows[4]}), 3)

            self.assertEqual([r["training_eta"] for r in fit_b.records], [0.0] * 6)

            expected_perm = (
                np.random.Generator(
                    np.random.PCG64(SUPPORT_SELECTION_SEED + C_ETA_SEED_OFFSET + repeat)
                )
                .permutation(np.asarray(C_TRAINING_ETAS, dtype=np.float64))
                .tolist()
            )
            c_pos_etas = [fit_c.records[2 * pos]["training_eta"] for pos in range(3)]
            self.assertEqual(c_pos_etas, expected_perm)
            self.assertEqual(sorted(c_pos_etas), [0.0, 0.0025, 0.005])
            seen_c_permutations.add(tuple(c_pos_etas))

            for pos in range(3):
                self.assertEqual(
                    fit_c.records[2 * pos]["training_eta"],
                    fit_c.records[2 * pos + 1]["training_eta"],
                )
                self.assertEqual(
                    fit_c.records[2 * pos]["noise_sha256"],
                    fit_c.records[2 * pos + 1]["noise_sha256"],
                )

            zero_pos = c_pos_etas.index(0.0)
            np.testing.assert_array_equal(
                fit_b.images[2 * zero_pos : 2 * zero_pos + 2],
                fit_c.images[2 * zero_pos : 2 * zero_pos + 2],
            )

        self.assertGreaterEqual(len(seen_c_permutations), 4)

    def test_deterministic_paired_noise_and_qim_embedding(self) -> None:
        fit_c_0 = build_fit_support_dataset(
            self.specs, self.pool, detector="C", repeat=0, gf_converter=fast_stub_gf_converter
        )
        fit_c_0_again = build_fit_support_dataset(
            self.specs, self.pool, detector="C", repeat=0, gf_converter=fast_stub_gf_converter
        )
        np.testing.assert_array_equal(fit_c_0.images, fit_c_0_again.images)

        nonzero_pos = next(
            pos for pos in range(3) if fit_c_0.records[2 * pos]["training_eta"] > 0.0
        )
        rec_b = fit_c_0.records[2 * nonzero_pos]
        r_idx = int(rec_b["row_index"])
        eta = float(rec_b["training_eta"])

        w_raw = self.pool.get_weights(r_idx, expected_split="train")
        payload = generate_inert_payload(
            n_bits=QIM_N_BITS, master_seed=QIM_MASTER_SEED, repeat=0, row_index=r_idx
        )
        w_stego = embed_qim(
            w_raw,
            payload,
            delta=EXPECTED_DELTA_ABSOLUTE,
            repetitions=QIM_REPETITIONS,
            master_seed=QIM_MASTER_SEED,
            repeat=0,
            row_index=r_idx,
        )
        decoded = decode_qim(
            w_stego,
            n_bits=QIM_N_BITS,
            delta=EXPECTED_DELTA_ABSOLUTE,
            repetitions=QIM_REPETITIONS,
            master_seed=QIM_MASTER_SEED,
            repeat=0,
            row_index=r_idx,
        )
        np.testing.assert_array_equal(decoded, payload)

        noise = sample_awgn(
            w_raw.size,
            sigma=eta * EXPECTED_REFERENCE_RMS,
            master_seed=QIM_MASTER_SEED,
            repeat=0,
            row_index=r_idx,
            noise_ratio=eta,
        )
        expected_b = apply_awgn(w_raw, noise)
        expected_s = apply_awgn(w_stego, noise)

        actual_b = fit_c_0.images[2 * nonzero_pos].reshape(-1)[: EXPECTED_N_WEIGHTS]
        actual_s = fit_c_0.images[2 * nonzero_pos + 1].reshape(-1)[: EXPECTED_N_WEIGHTS]
        np.testing.assert_array_equal(actual_b, expected_b)
        np.testing.assert_array_equal(actual_s, expected_s)

    def test_shared_validation_datasets_and_dry_run_with_poisoned_test_rows(self) -> None:
        val_ds = build_shared_validation_datasets(
            self.specs, self.pool, gf_converter=fast_stub_gf_converter
        )
        self.assertEqual(sorted(val_ds.keys()), [0.0, 0.005])
        for eta in (0.0, 0.005):
            ds = val_ds[eta]
            self.assertEqual(ds.noise_repeat, VALIDATION_NOISE_REPEAT)
            self.assertEqual(ds.images.shape, (767 * 2, 100, 100))
            self.assertEqual(ds.labels.shape, (767 * 2,))
            self.assertEqual(ds.labels[:6].tolist(), [0, 1, 0, 1, 0, 1])
            for i in range(10):
                self.assertEqual(ds.records[2 * i]["row_index"], ds.records[2 * i + 1]["row_index"])
                self.assertEqual(
                    ds.records[2 * i]["noise_sha256"], ds.records[2 * i + 1]["noise_sha256"]
                )

        self.assertFalse(np.array_equal(val_ds[0.0].images, val_ds[0.005].images))

        summary = run_dry_run_audit(
            e4_data_dir=self._tmp_dir,
            manifest_dir=DEFAULT_E4_MANIFEST_DIR,
            verify_weights_hash=False,
            gf_converter=fast_stub_gf_converter,
        )
        self.assertFalse(summary["official_training_started"])
        self.assertTrue(summary["split_counts"]["test_access_blocked"])
        self.assertEqual(summary["split_counts"]["test_excluded"], 769)


class TestE4BCRealUpstreamGFIntegration(unittest.TestCase):
    @unittest.skipUnless(
        (DEFAULT_E4_DATA_DIR / "weights.npy").is_file(),
        "Local E4 dataset not present",
    )
    def test_real_gf_support_fit_0(self) -> None:
        specs = verify_and_load_specs(DEFAULT_E4_MANIFEST_DIR)
        pool = load_verified_e4_non_test_pool(
            DEFAULT_E4_DATA_DIR, specs=specs, verify_hashes=True
        )
        fit_b0 = build_fit_support_dataset(specs, pool, detector="B", repeat=0)
        fit_c0 = build_fit_support_dataset(specs, pool, detector="C", repeat=0)

        self.assertEqual(fit_b0.images.shape, (6, 100, 100))
        self.assertEqual(fit_c0.images.shape, (6, 100, 100))
        self.assertEqual(fit_b0.images.dtype, np.float32)
        self.assertEqual(fit_c0.images.dtype, np.float32)
        self.assertTrue(np.isfinite(fit_b0.images).all())
        self.assertTrue(np.isfinite(fit_c0.images).all())
        self.assertFalse(np.array_equal(fit_b0.images[0], fit_b0.images[1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
