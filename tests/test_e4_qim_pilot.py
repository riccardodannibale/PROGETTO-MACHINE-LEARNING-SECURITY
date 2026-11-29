from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/e4/run_qim_pilot.py"


class QIMPilotTests(unittest.TestCase):
    def test_pilot_uses_only_train_rows_and_writes_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rng = np.random.default_rng(42)
            weights = rng.normal(0, 0.08, size=(30, 2864)).astype(np.float32)
            weights_path = tmp_path / "weights.npy"
            np.save(weights_path, weights, allow_pickle=False)
            manifest_path = tmp_path / "manifest.csv"
            rows = []
            for i in range(30):
                rows.append({
                    "row_index": i,
                    "model_id": f"cnn_{i:03d}",
                    "checkpoint_sha256": f"sha_{i:064d}",
                    "split": "train" if i < 20 else ("val" if i < 25 else "test"),
                })
            pd.DataFrame(rows).to_csv(manifest_path, index=False)
            out = tmp_path / "out"
            subprocess.run([
                sys.executable, str(RUNNER),
                "--weights", str(weights_path),
                "--manifest", str(manifest_path),
                "--out-dir", str(out),
                "--models", "20",
                "--delta-ratios", "0.05,0.1",
            ], check=True, capture_output=True, text=True)

            config = json.loads((out / "qim_pilot_config.json").read_text())
            per_model = pd.read_csv(out / "qim_pilot_per_model.csv")
            summary = pd.read_csv(out / "qim_pilot_summary.csv")
            self.assertEqual(config["n_train_models"], 20)
            self.assertFalse(config["noisy_channel_applied"])
            self.assertFalse(config["detector_trained"])
            self.assertEqual(set(per_model["source_split"]), {"train"})
            self.assertTrue(set(per_model["row_index"]).issubset(set(range(20))))
            self.assertEqual(len(summary), 2)
            self.assertTrue((per_model["ber"] == 0).all())
            self.assertTrue((per_model["exact_recovery"] == 1).all())

    def test_pilot_refuses_missing_manifest_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            np.save(tmp_path / "weights.npy", np.ones((20, 2864), dtype=np.float32), allow_pickle=False)
            pd.DataFrame({"row_index": range(20), "split": ["train"] * 20}).to_csv(tmp_path / "bad.csv", index=False)
            result = subprocess.run([
                sys.executable, str(RUNNER),
                "--weights", str(tmp_path / "weights.npy"),
                "--manifest", str(tmp_path / "bad.csv"),
                "--out-dir", str(tmp_path / "out"),
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

    def test_pilot_refuses_nonempty_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            np.save(tmp_path / "weights.npy", np.ones((20, 2864), dtype=np.float32), allow_pickle=False)
            pd.DataFrame({
                "row_index": range(20),
                "model_id": [f"m{i}" for i in range(20)],
                "checkpoint_sha256": [f"sha{i}" for i in range(20)],
                "split": ["train"] * 20,
            }).to_csv(tmp_path / "manifest.csv", index=False)
            out = tmp_path / "out"
            out.mkdir()
            (out / "old.txt").write_text("do not overwrite")
            result = subprocess.run([
                sys.executable, str(RUNNER),
                "--weights", str(tmp_path / "weights.npy"),
                "--manifest", str(tmp_path / "manifest.csv"),
                "--out-dir", str(out),
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((out / "old.txt").read_text(), "do not overwrite")


if __name__ == "__main__":
    unittest.main()
