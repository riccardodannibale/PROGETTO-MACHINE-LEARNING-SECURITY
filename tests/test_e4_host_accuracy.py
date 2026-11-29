"""Unit tests for TRAIN-only host CNN task accuracy verification under QIM + AWGN."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from scripts.e4.eval_qim_awgn_host_accuracy import SmallZooCNN, run


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestE4HostAccuracy(unittest.TestCase):
    def _build_synthetic_environment(self, root: Path) -> dict[str, Path]:
        fixed_src = root / "src_fixed"
        random_src = root / "src_random"
        fixed_ext = root / "ext_fixed"
        random_ext = root / "ext_random"
        for d in (fixed_src, random_src, fixed_ext, random_ext):
            d.mkdir(parents=True)

        # Synthetic STL-10 preprocessed valset (32 images, 3x28x28 in [-1, 1]).
        gen = torch.Generator(device="cpu").manual_seed(99)
        images = torch.empty((32, 3, 28, 28), dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen)
        labels = torch.randint(0, 10, (32,), generator=gen, dtype=torch.int64)
        dataset_path = root / "dataset.pt"
        torch.save({"valset": TensorDataset(images, labels)}, dataset_path)

        # Build 22 train models (11 fixed, 11 random) + 4 val + 4 test (with NaNs in weights.npy).
        n_total = 30
        splits = ["train"] * 22 + ["val"] * 4 + ["test"] * 4
        weights = np.full((n_total, 2864), np.nan, dtype=np.float32)
        manifest_rows = []
        signature = None

        for idx in range(n_total):
            pool = "fixed_seed" if idx % 2 == 0 else "random_seed"
            src_root = fixed_src if pool == "fixed_seed" else random_src
            model_id = f"NN_tune_trainable_{idx:04d}"
            ckpt_rel = f"{model_id}/checkpoint_10/checkpoints"
            ckpt_path = src_root / ckpt_rel
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)

            torch.manual_seed(1000 + idx)
            dropout_val = 0.0 if idx % 2 == 0 else 0.5
            net = SmallZooCNN(activation="relu", dropout=dropout_val)
            state = net.state_dict()
            if signature is None:
                signature = [{"name": k, "shape": list(v.shape)} for k, v in state.items()]
            torch.save(state, ckpt_path)
            (src_root / model_id / "params.json").write_text(
                json.dumps({"model::type": "CNN", "model::channels_in": 3, "model::nlin": "relu", "model::dropout": dropout_val}),
                encoding="utf-8",
            )

            if splits[idx] == "train":
                flat = np.concatenate([v.detach().cpu().numpy().reshape(-1) for v in state.values()])
                weights[idx] = flat.astype(np.float32)

            manifest_rows.append({
                "row_index": idx,
                "model_id": model_id,
                "source_model_id": model_id,
                "source_pool": pool,
                "source_row_index": idx // 2,
                "checkpoint_number": 10,
                "checkpoint_relpath": ckpt_rel,
                "checkpoint_sha256": _sha256_file(ckpt_path),
                "split": splits[idx],
            })

        for ext_dir, src_dir in ((fixed_ext, fixed_src), (random_ext, random_src)):
            (ext_dir / "extraction_summary.json").write_text(
                json.dumps({"source_root": str(src_dir), "parameter_signature": signature}),
                encoding="utf-8",
            )

        weights_path = root / "weights.npy"
        np.save(weights_path, weights)
        manifest_path = root / "e4_source_manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

        return {
            "weights": weights_path,
            "manifest": manifest_path,
            "fixed_ext": fixed_ext,
            "random_ext": random_ext,
            "dataset": dataset_path,
        }

    def test_host_accuracy_four_conditions_and_train_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._build_synthetic_environment(root)
            out_dir = root / "host_acc_out"

            args = argparse.Namespace(
                weights=paths["weights"],
                manifest=paths["manifest"],
                fixed_extraction_dir=paths["fixed_ext"],
                random_extraction_dir=paths["random_ext"],
                dataset=paths["dataset"],
                out_dir=out_dir,
                models=4,
                n_images=16,
                bits=16,
                repetitions=8,
                delta_ratios="0.001,0.10",
                noise_ratios="0.0,0.01",
                seed=77,
                repeat=0,
                image_seed=42,
            )
            run(args)

            per_model = pd.read_csv(out_dir / "host_accuracy_per_model.csv")
            summary = pd.read_csv(out_dir / "host_accuracy_summary.csv")
            config = json.loads((out_dir / "host_accuracy_config.json").read_text(encoding="utf-8"))

            self.assertEqual(len(per_model), 4 * 2 * 2)
            self.assertEqual(len(summary), 2 * 2)
            self.assertEqual(set(per_model["source_split"]), {"train"})
            self.assertTrue(per_model["all_finite"].all())
            self.assertFalse(config["normalization_modified"])
            self.assertFalse(config["eta_values_definitive"])
            self.assertFalse(config["detector_trained"])
            self.assertIn("train_per_model_rms_distribution", config)

            # At eta=0.0, benign_awgn must equal benign and stego_awgn must equal stego.
            clean = per_model[per_model["noise_ratio_eta"] == 0.0]
            self.assertTrue(np.allclose(clean["benign_accuracy"], clean["benign_awgn_accuracy"]))
            self.assertTrue(np.allclose(clean["stego_accuracy"], clean["stego_awgn_accuracy"]))
            self.assertTrue((clean["ber"] == 0.0).all())



    def test_host_accuracy_median_checkpoint_rms_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self._build_synthetic_environment(root)
            out_dir = root / "host_acc_median_out"

            args = argparse.Namespace(
                weights=paths["weights"],
                manifest=paths["manifest"],
                fixed_extraction_dir=paths["fixed_ext"],
                random_extraction_dir=paths["random_ext"],
                dataset=paths["dataset"],
                out_dir=out_dir,
                models=4,
                n_images=16,
                bits=16,
                repetitions=8,
                delta_ratios="0.10",
                noise_ratios="0.01",
                seed=77,
                repeat=0,
                image_seed=42,
                scale_mode="median-checkpoint-rms",
            )
            run(args)

            config = json.loads((out_dir / "host_accuracy_config.json").read_text(encoding="utf-8"))
            summary = pd.read_csv(out_dir / "host_accuracy_summary.csv")
            self.assertEqual(config["scale_mode"], "median-checkpoint-rms")
            self.assertAlmostEqual(
                config["reference_rms_train_only"],
                config["train_per_model_rms_distribution"]["train_all"]["median"],
                places=12,
            )
            self.assertEqual(set(summary["scale_mode"]), {"median-checkpoint-rms"})


if __name__ == "__main__":
    unittest.main()
