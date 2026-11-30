from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.e5.run_lpmp_qim_train_pilot import (
    layer_slices_from_extraction_summary,
    split_train_calibration_pilot,
)


class LPMPQIMTrainPilotTests(unittest.TestCase):
    def test_layer_slices_follow_parameter_signature_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "extraction_summary.json"
            path.write_text(json.dumps({
                "parameter_signature": [
                    {"name": "conv.weight", "shape": [2, 3]},
                    {"name": "conv.bias", "shape": [2]},
                    {"name": "head.weight", "shape": [1, 2]},
                ]
            }), encoding="utf-8")
            self.assertEqual(
                layer_slices_from_extraction_summary(path, 10),
                ((0, 6), (6, 8), (8, 10)),
            )

    def test_layer_slices_reject_wrong_total(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "extraction_summary.json"
            path.write_text(json.dumps({
                "parameter_signature": [{"name": "x", "shape": [2, 3]}]
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                layer_slices_from_extraction_summary(path, 7)

    def test_train_calibration_and_diagnostic_sets_are_disjoint(self):
        manifest = pd.DataFrame({
            "row_index": list(range(30)),
            "split": ["train"] * 20 + ["val"] * 5 + ["test"] * 5,
        })
        calibration, pilot = split_train_calibration_pilot(
            manifest, calibration_models=8, pilot_models=8, seed=42
        )
        self.assertEqual(len(set(calibration) & set(pilot)), 0)
        self.assertTrue(set(calibration).issubset(set(range(20))))
        self.assertTrue(set(pilot).issubset(set(range(20))))

    def test_split_reproducibility(self):
        manifest = pd.DataFrame({
            "row_index": list(range(40)),
            "split": ["train"] * 30 + ["val"] * 5 + ["test"] * 5,
        })
        a = split_train_calibration_pilot(
            manifest, calibration_models=10, pilot_models=10, seed=2026
        )
        b = split_train_calibration_pilot(
            manifest, calibration_models=10, pilot_models=10, seed=2026
        )
        self.assertTrue((a[0] == b[0]).all())
        self.assertTrue((a[1] == b[1]).all())


if __name__ == "__main__":
    unittest.main()
