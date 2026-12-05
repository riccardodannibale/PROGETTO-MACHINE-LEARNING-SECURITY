from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts/e4/prepare_e4_dataset.py"
SIGNATURE = [{"name": "layer.weight", "shape": [2864]}]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_pool(root: Path, pool_name: str, seed: int, n: int = 10):
    root.mkdir()
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 0.08, size=(n, 2864)).astype(np.float32)
    weights_path = root / "weights.npy"
    np.save(weights_path, weights, allow_pickle=False)
    rows = []
    for i in range(n):
        rows.append({
            "row_index": i,
            "model_id": f"{pool_name}_{i}",
            "checkpoint_sha256": f"{pool_name}_sha_{i}",
            "checkpoint_number": 50,
            "checkpoint_relpath": f"{pool_name}_{i}/checkpoint_50/checkpoints",
        })
    pd.DataFrame(rows).to_csv(root / "checkpoint_manifest.csv", index=False)
    (root / "extraction_summary.json").write_text(json.dumps({
        "n_models": n,
        "n_parameters_per_model": 2864,
        "dtype": "float32",
        "weights_sha256": sha(weights_path),
        "parameter_signature": SIGNATURE,
        "source_root": str(root / "local-path-that-varies-by-platform"),
    }))
    return rows


class PrepareE4DatasetTests(unittest.TestCase):
    def test_merge_excludes_e1_and_splits_by_source_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed = root / "fixed"
            random = root / "random"
            e1 = root / "e1"
            out = root / "out"
            fixed_rows = make_pool(fixed, "fixed", 1)
            random_rows = make_pool(random, "random", 2)
            # Two overlaps with E1: one by model_id and one by checkpoint SHA.
            fixed_rows[0]["model_id"] = "e1_existing_model"
            fixed_rows[1]["checkpoint_sha256"] = "e1_existing_sha"
            pd.DataFrame(fixed_rows).to_csv(fixed / "checkpoint_manifest.csv", index=False)
            random_rows[0]["checkpoint_sha256"] = fixed_rows[2]["checkpoint_sha256"]
            pd.DataFrame(random_rows).to_csv(random / "checkpoint_manifest.csv", index=False)
            e1.mkdir()
            pd.DataFrame([
                {"row_index": 0, "model_id": "e1_existing_model", "checkpoint_sha256": "e1_sha_a"},
                {"row_index": 1, "model_id": "other_e1_model", "checkpoint_sha256": "e1_existing_sha"},
            ]).to_csv(e1 / "checkpoint_manifest.csv", index=False)
            (e1 / "extraction_summary.json").write_text(json.dumps({"parameter_signature": SIGNATURE}))

            subprocess.run([
                sys.executable, str(RUNNER),
                "--fixed-dir", str(fixed),
                "--random-dir", str(random),
                "--e1-dir", str(e1),
                "--out-dir", str(out),
            ], check=True, capture_output=True, text=True)

            weights = np.load(out / "weights.npy", allow_pickle=False)
            manifest = pd.read_csv(out / "e4_source_manifest.csv")
            protocol = json.loads((out / "e4_protocol.json").read_text())
            self.assertEqual(weights.shape, (17, 2864))
            self.assertEqual(len(manifest), 17)
            self.assertEqual(manifest["checkpoint_sha256"].nunique(), 17)
            self.assertFalse(set(manifest["model_id"]) & {"e1_existing_model"})
            self.assertFalse(set(manifest["checkpoint_sha256"]) & {"e1_existing_sha"})
            self.assertEqual(protocol["exclusions"]["e1_identity_or_hash"], 2)
            self.assertEqual(protocol["exclusions"]["duplicate_across_candidate_pools"], 1)
            self.assertEqual(set(manifest["split"]), {"train", "val", "test"})
            self.assertEqual(set(manifest["source_pool"]), {"fixed_seed", "random_seed"})

    def test_rejects_mismatched_architecture_signatures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed = root / "fixed"
            random = root / "random"
            e1 = root / "e1"
            out = root / "out"
            make_pool(fixed, "fixed", 1)
            make_pool(random, "random", 2)
            random_summary = json.loads((random / "extraction_summary.json").read_text())
            random_summary["parameter_signature"] = [{"name": "different.weight", "shape": [2864]}]
            (random / "extraction_summary.json").write_text(json.dumps(random_summary))
            e1.mkdir()
            pd.DataFrame([{"row_index": 0, "model_id": "e1", "checkpoint_sha256": "e1sha"}]).to_csv(e1 / "checkpoint_manifest.csv", index=False)
            (e1 / "extraction_summary.json").write_text(json.dumps({"parameter_signature": SIGNATURE}))
            result = subprocess.run([
                sys.executable, str(RUNNER),
                "--fixed-dir", str(fixed),
                "--random-dir", str(random),
                "--e1-dir", str(e1),
                "--out-dir", str(out),
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
