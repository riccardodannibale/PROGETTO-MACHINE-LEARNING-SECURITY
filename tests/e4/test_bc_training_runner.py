from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Direct execution with "python tests/test_*.py" places tests/ at sys.path[0].
# Add the repository root so the scripts namespace package is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.e4.e4_bc_data_generator import (
    SupportFitDataset,
    ValidationSplitDataset,
)
from scripts.e4.run_detectors_bc_qim import (
    REQUIRED_FIT_FILES,
    train_fit_and_export,
)


def make_synthetic_support(detector: str, repeat: int, fit_seed: int) -> SupportFitDataset:
    rng = np.random.default_rng(1000 + (detector == "C"))
    images = rng.normal(0.0, 1.0, size=(6, 100, 100)).astype(np.float32)
    labels = np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int64)
    records = []
    etas = [0.0, 0.0, 0.0] if detector == "B" else [0.0, 0.0025, 0.005]
    for pos in range(3):
        for example_type, label in (("benign", 0), ("stego", 1)):
            records.append(
                {
                    "detector": detector,
                    "repeat": repeat,
                    "fit_seed": fit_seed,
                    "example_index": len(records),
                    "support_position": pos,
                    "row_index": 100 + pos,
                    "model_id": f"synthetic-{pos}",
                    "checkpoint_sha256": hashlib.sha256(
                        f"synthetic-{pos}".encode()
                    ).hexdigest(),
                    "source_pool": "synthetic",
                    "split": "train",
                    "example_type": example_type,
                    "label": label,
                    "training_eta": etas[pos],
                    "sigma": etas[pos] * 0.17732535733442825,
                    "noise_repeat_domain": repeat,
                    "noise_sha256": hashlib.sha256(
                        f"noise-{pos}".encode()
                    ).hexdigest(),
                }
            )
    return SupportFitDataset(
        detector=detector,
        repeat=repeat,
        fit_seed=fit_seed,
        images=images,
        labels=labels,
        records=records,
        noise_sha256_by_position=[
            hashlib.sha256(f"noise-{i}".encode()).hexdigest() for i in range(3)
        ],
        images_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
    )


def make_synthetic_validation() -> dict[float, ValidationSplitDataset]:
    datasets = {}
    for eta, seed in ((0.0, 50), (0.005, 55)):
        rng = np.random.default_rng(seed)
        images = rng.normal(0.0, 1.0, size=(12, 100, 100)).astype(np.float32)
        labels = np.tile(np.asarray([0, 1], dtype=np.int64), 6)
        records = []
        for identity in range(6):
            for example_type, label in (("benign", 0), ("stego", 1)):
                records.append(
                    {
                        "example_index": len(records),
                        "row_index": 500 + identity,
                        "model_id": f"val-{identity}",
                        "checkpoint_sha256": hashlib.sha256(
                            f"val-{identity}".encode()
                        ).hexdigest(),
                        "source_pool": "synthetic",
                        "split": "val",
                        "example_type": example_type,
                        "label": label,
                        "validation_eta": eta,
                        "sigma": eta * 0.17732535733442825,
                        "noise_repeat_domain": 100,
                        "noise_sha256": hashlib.sha256(
                            f"val-noise-{eta}-{identity}".encode()
                        ).hexdigest(),
                    }
                )
        datasets[eta] = ValidationSplitDataset(
            eta=eta,
            sigma=eta * 0.17732535733442825,
            noise_repeat=100,
            images=images,
            labels=labels,
            records=records,
            images_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
        )
    return datasets


class TestE4BCTrainingRunner(unittest.TestCase):
    def test_synthetic_train_export_round_trip_for_b_and_c(self) -> None:
        validation = make_synthetic_validation()
        fit_seed = 2026

        with tempfile.TemporaryDirectory(prefix="e4_bc_runner_test_") as tmp:
            root = Path(tmp)
            for detector in ("B", "C"):
                with self.subTest(detector=detector):
                    fit_dir = root / f"detector_{detector}" / "fit_00"
                    thresholds = train_fit_and_export(
                        detector=detector,
                        repeat=0,
                        fit_seed=fit_seed,
                        support_dataset=make_synthetic_support(
                            detector, repeat=0, fit_seed=fit_seed
                        ),
                        validation_datasets=validation,
                        fit_dir=fit_dir,
                        run_config={
                            "run_id": "synthetic_test_only",
                            "training": {"architecture": "osl_siamese_cnn"},
                        },
                        training_epochs=2,
                        verbose=0,
                    )

                    self.assertTrue(all((fit_dir / name).is_file() for name in REQUIRED_FIT_FILES))
                    fit_config = json.loads(
                        (fit_dir / "fit_config.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(fit_config["detector"], detector)
                    self.assertEqual(fit_config["repeat"], 0)
                    self.assertEqual(fit_config["fit_seed"], fit_seed)
                    self.assertEqual(
                        fit_config["training_epochs_override_for_test_only"], 2
                    )
                    self.assertIn("validation_predictions.csv", fit_config["artifact_sha256"])
                    self.assertEqual(thresholds["calibration_eta"], 0.0)
                    self.assertEqual(set(thresholds["validation_metrics_by_eta"]), {"0", "0.005"})

                    predictions = pd.read_csv(fit_dir / "validation_predictions.csv")
                    self.assertEqual(set(predictions["validation_eta"]), {0.0, 0.005})
                    self.assertEqual(set(predictions["method"]), {"centroid", "nn"})
                    for method in ("centroid", "nn"):
                        clean_thr = thresholds["methods"][method]["fpr_0.01"]["threshold"]
                        eta_thr = set(
                            predictions.loc[
                                (predictions["method"] == method)
                                & (predictions["validation_eta"] == 0.005),
                                "threshold_fpr_0.01",
                            ].tolist()
                        )
                        self.assertEqual(len(eta_thr), 1)
                        self.assertTrue(
                            np.isclose(
                                next(iter(eta_thr)),
                                clean_thr,
                                rtol=0.0,
                                atol=1e-15,
                            ),
                            msg=(
                                f"{detector}/{method}: threshold at eta=0.005 "
                                "must reuse the clean eta=0 threshold"
                            ),
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
