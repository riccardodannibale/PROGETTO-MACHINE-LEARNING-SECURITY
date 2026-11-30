from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.e5.evaluate_maleficnet_ood import (
    EXPECTED_UPSTREAM_COMMIT,
    binary_metrics,
    load_model_runs,
)


def write_valid_run(root: Path, seed: int) -> None:
    run = root / f"seed_{seed}"
    run.mkdir(parents=True)
    benign = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    attacked = np.asarray([0.1, 0.2, 0.31, 0.39], dtype=np.float32)
    benign_path = run / "benign_detector_weights.npy"
    attacked_path = run / "maleficnet_attacked_detector_weights.npy"
    np.save(benign_path, benign, allow_pickle=False)
    np.save(attacked_path, attacked, allow_pickle=False)

    payload_dir = run / "payload"
    extraction_dir = run / "extraction"
    payload_dir.mkdir()
    extraction_dir.mkdir()
    payload_bytes = (
        b"MLS COURSE TEST PAYLOAD | INERT SYNTHETIC DATA | NOT EXECUTABLE | "
        + b"0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ | " * 4
    )[:160]
    payload_path = payload_dir / "synthetic_inert_payload.bin"
    extracted_path = extraction_dir / "synthetic_inert_payload.bin.no_execute"
    payload_path.write_bytes(payload_bytes)
    extracted_path.write_bytes(payload_bytes)

    benign_state_path = run / "benign_state_dict.pt"
    attacked_state_path = run / "maleficnet_attacked_state_dict.pt"
    benign_state_path.write_bytes(b"benign-state-dict")
    attacked_state_path.write_bytes(b"attacked-state-dict")

    payload = {
        "experiment_id": "E5-original-maleficnet-inert-payload-v1",
        "upstream_commit": EXPECTED_UPSTREAM_COMMIT,
        "payload_is_executed": False,
        "arbitrary_payload_file_accepted": False,
        "payload_type": "printable ASCII synthetic inert bytes",
        "payload_bytes": len(payload_bytes),
        "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "extracted_payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "extraction_byte_exact_match": True,
        "execution_class": "protocol_candidate",
        "epochs_initial_training_and_finetuning": 10,
        "gamma": 0.0009,
        "chunk_factor": 6,
        "architecture": "densenet121",
        "seed_model_training": seed,
        "benign_state_dict_sha256": hashlib.sha256(benign_state_path.read_bytes()).hexdigest(),
        "attacked_state_dict_sha256": hashlib.sha256(attacked_state_path.read_bytes()).hexdigest(),
        "benign_detector_weights_sha256": hashlib.sha256(benign_path.read_bytes()).hexdigest(),
        "attacked_detector_weights_sha256": hashlib.sha256(attacked_path.read_bytes()).hexdigest(),
    }
    (run / "run_config.json").write_text(json.dumps(payload), encoding="utf-8")


class MaleficNetOODTests(unittest.TestCase):
    def test_binary_metrics_return_expected_perfect_ranking(self):
        labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
        scores = np.asarray([0.1, 0.9, 0.2, 0.8], dtype=np.float64)
        metrics = binary_metrics(labels, scores, threshold=0.5)
        self.assertAlmostEqual(metrics["AUROC"], 1.0)
        self.assertAlmostEqual(metrics["AUPRC"], 1.0)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["TPR"], 1.0)
        self.assertAlmostEqual(metrics["FPR"], 0.0)

    def test_run_loader_checks_hashes_and_protocol_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for seed in range(10):
                write_valid_run(root, 2026 + seed)
            runs = load_model_runs(root, minimum_models=10)
            self.assertEqual(len(runs), 10)
            self.assertTrue(all(r["config"]["architecture"] == "densenet121" for r in runs))

    def test_run_loader_rejects_smoke_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_valid_run(root, 1)
            config_path = root / "seed_1" / "run_config.json"
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            payload["execution_class"] = "smoke_or_development"
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_runs(root, minimum_models=1)

    def test_run_loader_rejects_wrong_upstream_and_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_valid_run(root, 1)
            config_path = root / "seed_1" / "run_config.json"
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            payload["upstream_commit"] = "0" * 40
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_runs(root, minimum_models=1)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_valid_run(root, 1)
            with (root / "seed_1" / "benign_detector_weights.npy").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaises(ValueError):
                load_model_runs(root, minimum_models=1)


if __name__ == "__main__":
    unittest.main()
