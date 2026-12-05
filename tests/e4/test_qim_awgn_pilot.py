"""Unit tests for the TRAIN-only QIM + AWGN channel pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.e4.qim_embedding import embed_qim, generate_inert_payload
from scripts.e4.run_qim_awgn_pilot import (
    apply_awgn,
    compute_train_reference_rms,
    run,
    sample_awgn,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestQimAwgnPilot(unittest.TestCase):
    def _build_synthetic_e4_dataset(self, root: Path, n_models: int = 30) -> tuple[Path, Path, np.ndarray]:
        rng = np.random.Generator(np.random.PCG64(7))
        weights = rng.normal(loc=0.0, scale=0.08, size=(n_models, 2864)).astype(np.float32)

        splits = ["train"] * 22 + ["val"] * 4 + ["test"] * 4
        # Plant NaNs in val/test rows: if the runner ever accesses val/test, it will fail.
        for idx, split in enumerate(splits):
            if split != "train":
                weights[idx, :] = np.nan

        weights_path = root / "weights.npy"
        np.save(weights_path, weights)

        rows = []
        for idx, split in enumerate(splits):
            rows.append({
                "row_index": idx,
                "model_id": f"model_{idx:04d}",
                "checkpoint_sha256": hashlib.sha256(f"ckpt-{idx}".encode()).hexdigest(),
                "split": split,
            })
        manifest_path = root / "e4_source_manifest.csv"
        pd.DataFrame(rows).to_csv(manifest_path, index=False)
        return weights_path, manifest_path, weights

    def test_train_only_rms_and_paired_noise_realization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_path, manifest_path, weights = self._build_synthetic_e4_dataset(root)
            out_dir = root / "pilot_out"

            args = argparse.Namespace(
                weights=weights_path,
                manifest=manifest_path,
                out_dir=out_dir,
                models=5,
                bits=16,
                repetitions=8,
                delta_ratios="0.05,0.20",
                noise_ratios="0.0,0.01",
                seed=123,
                repeat=0,
            )
            run(args)

            per_model_path = out_dir / "qim_awgn_pilot_per_model.csv"
            summary_path = out_dir / "qim_awgn_pilot_summary.csv"
            config_path = out_dir / "qim_awgn_pilot_config.json"
            self.assertTrue(per_model_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(config_path.is_file())

            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["weights_sha256"], _sha256_file(weights_path))
            self.assertEqual(config["manifest_sha256"], _sha256_file(manifest_path))
            self.assertTrue(config["same_noise_realization_per_pair"])
            self.assertTrue(config["noisy_channel_applied"])
            self.assertFalse(config["detector_trained"])
            self.assertIn("git_commit", config["code_version"])

            # Verify global TRAIN-only RMS matches exact float64 computation over all 22 train rows.
            expected_rms = compute_train_reference_rms(weights, np.arange(22, dtype=np.int64))
            self.assertAlmostEqual(config["reference_rms_train_only"], expected_rms, places=12)

            df = pd.read_csv(per_model_path)
            self.assertEqual(len(df), 5 * 2 * 2)
            self.assertEqual(set(df["source_split"]), {"train"})
            self.assertTrue(df["all_finite"].all())

            # Clean channel (eta=0.0) must achieve 0 BER and exact recovery.
            clean_rows = df[df["noise_ratio_eta"] == 0.0]
            self.assertTrue((clean_rows["ber"] == 0.0).all())
            self.assertTrue((clean_rows["exact_recovery"] == 1).all())

            # Verify identical noise realization is applied to benign and stego pair.
            row_idx = int(config["selected_train_row_indices"][0])
            benign = weights[row_idx].copy()
            bits = generate_inert_payload(16, master_seed=123, repeat=0, row_index=row_idx)
            stego = embed_qim(benign, bits, delta=0.20 * expected_rms, repetitions=8, master_seed=123, repeat=0, row_index=row_idx)
            noise = sample_awgn(benign.size, sigma=0.01 * expected_rms, master_seed=123, repeat=0, row_index=row_idx, noise_ratio=0.01)
            benign_noisy = apply_awgn(benign, noise)
            stego_noisy = apply_awgn(stego, noise)

            # Original cover weights remain untouched.
            self.assertTrue(np.array_equal(benign, weights[row_idx]))
            # Both endpoints received the exact same noise realization before float32 cast.
            self.assertTrue(np.array_equal(benign_noisy, (benign.astype(np.float64) + noise).astype(np.float32)))
            self.assertTrue(np.array_equal(stego_noisy, (stego.astype(np.float64) + noise).astype(np.float32)))



    def test_median_checkpoint_rms_mode_matches_train_median_and_scales_delta_and_sigma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_path, manifest_path, weights = self._build_synthetic_e4_dataset(root)
            # Inject an extreme outlier on TRAIN row 0 to verify median robustness.
            weights[0, :] = 250.0
            np.save(weights_path, weights)
            out_dir = root / "pilot_median_out"

            args = argparse.Namespace(
                weights=weights_path,
                manifest=manifest_path,
                out_dir=out_dir,
                models=5,
                bits=16,
                repetitions=8,
                delta_ratios="0.10",
                noise_ratios="0.01",
                seed=123,
                repeat=0,
                scale_mode="median-checkpoint-rms",
            )
            run(args)

            config = json.loads((out_dir / "qim_awgn_pilot_config.json").read_text(encoding="utf-8"))
            summary = pd.read_csv(out_dir / "qim_awgn_pilot_summary.csv")
            expected_median = compute_train_reference_rms(
                weights, np.arange(22, dtype=np.int64), scale_mode="median-checkpoint-rms"
            )
            self.assertEqual(config["scale_mode"], "median-checkpoint-rms")
            self.assertAlmostEqual(config["reference_rms_train_only"], expected_median, places=12)
            self.assertLess(expected_median, 0.2)
            self.assertAlmostEqual(float(summary.loc[0, "delta_absolute"]), 0.10 * expected_median, places=12)
            self.assertAlmostEqual(float(summary.loc[0, "noise_sigma_target"]), 0.01 * expected_median, places=12)



    def test_selection_manifest_stratified_output_and_fail_closed_split_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.Generator(np.random.PCG64(19))
            n_models = 30
            weights = rng.normal(loc=0.0, scale=0.08, size=(n_models, 2864)).astype(np.float32)
            # Create distinct RMS scales across train rows while planting NaNs in val/test.
            for idx in range(22):
                scale = 0.05 if idx < 8 else (0.18 if idx < 16 else 0.80)
                weights[idx] = rng.normal(loc=0.0, scale=scale, size=2864).astype(np.float32)
            for idx in range(22, n_models):
                weights[idx, :] = np.nan

            weights_path = root / "weights.npy"
            np.save(weights_path, weights)

            rows = []
            for idx in range(n_models):
                split = "train" if idx < 22 else ("val" if idx < 26 else "test")
                rows.append({
                    "row_index": idx,
                    "model_id": f"model_{idx:04d}",
                    "source_pool": "fixed_seed" if idx % 2 == 0 else "random_seed",
                    "checkpoint_sha256": hashlib.sha256(f"ckpt-{idx}".encode()).hexdigest(),
                    "split": split,
                })
            manifest_path = root / "e4_source_manifest.csv"
            pd.DataFrame(rows).to_csv(manifest_path, index=False)

            # Stratified selection manifest over 6 TRAIN rows: 2 low, 2 mid, 2 high (1 fixed + 1 random each).
            sel_rows = [
                {"row_index": 0, "rms_band": "low", "source_pool": "fixed_seed"},
                {"row_index": 1, "rms_band": "low", "source_pool": "random_seed"},
                {"row_index": 8, "rms_band": "mid", "source_pool": "fixed_seed"},
                {"row_index": 9, "rms_band": "mid", "source_pool": "random_seed"},
                {"row_index": 16, "rms_band": "high", "source_pool": "fixed_seed"},
                {"row_index": 17, "rms_band": "high", "source_pool": "random_seed"},
            ]
            sel_path = root / "selection_manifest.csv"
            pd.DataFrame(sel_rows).to_csv(sel_path, index=False)

            out_dir = root / "pilot_stratified_out"
            args = argparse.Namespace(
                weights=weights_path,
                manifest=manifest_path,
                selection_manifest=sel_path,
                rms_band_column=None,
                out_dir=out_dir,
                models=None,
                bits=16,
                repetitions=8,
                delta_ratios="0.10",
                noise_ratios="0.01",
                seed=123,
                repeat=0,
                scale_mode="median-checkpoint-rms",
            )
            run(args)

            config = json.loads((out_dir / "qim_awgn_pilot_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["selection_mode"], "selection-manifest")
            self.assertEqual(config["rms_band_column"], "rms_band")
            self.assertEqual(config["selected_rms_bands"], ["high", "low", "mid"])
            self.assertEqual(config["n_selected_models"], 6)
            expected_median = compute_train_reference_rms(
                weights, np.arange(22, dtype=np.int64), scale_mode="median-checkpoint-rms"
            )
            self.assertAlmostEqual(config["reference_rms_train_only"], expected_median, places=12)

            strat = pd.read_csv(out_dir / "qim_awgn_pilot_stratified_summary.csv")
            # 3 bands x 3 pool groups (all, fixed_seed, random_seed) x 1 gamma x 1 eta = 9 rows
            self.assertEqual(len(strat), 9)
            self.assertEqual(set(strat["source_pool"]), {"all", "fixed_seed", "random_seed"})
            self.assertEqual(set(strat["rms_band"]), {"low", "mid", "high"})
            for col in (
                "mean_ber",
                "exact_recovery_rate",
                "mean_stego_clean_relative_l2",
                "mean_stego_noisy_vs_benign_relative_l2",
            ):
                self.assertIn(col, strat.columns)

            # Fail-closed check: referencing a val/test row_index (22) must raise ValueError.
            bad_sel_path = root / "bad_selection_manifest.csv"
            pd.DataFrame([{"row_index": 22, "rms_band": "high"}]).to_csv(bad_sel_path, index=False)
            bad_args = argparse.Namespace(
                weights=weights_path,
                manifest=manifest_path,
                selection_manifest=bad_sel_path,
                rms_band_column=None,
                out_dir=root / "bad_out",
                models=None,
                bits=16,
                repetitions=8,
                delta_ratios="0.10",
                noise_ratios="0.01",
                seed=123,
                repeat=0,
                scale_mode="median-checkpoint-rms",
            )
            with self.assertRaises(ValueError):
                run(bad_args)


if __name__ == "__main__":
    unittest.main()
