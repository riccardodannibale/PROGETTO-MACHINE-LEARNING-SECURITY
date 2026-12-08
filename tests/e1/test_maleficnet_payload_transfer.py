from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.run_maleficnet_payload_transfer import (
    aggregate_host_scores,
    host_level_metrics,
    load_pair_manifest,
)


def test_multiple_attack_variants_are_aggregated_within_host():
    pairs = pd.DataFrame([
        {
            "x_anchor": 8, "repeat": 0, "train_mode": "batch_A",
            "fit_seed": 1, "method": "centroid", "host_id": "H1",
            "architecture": "DenseNet121", "pair_id": "H1_p1",
            "benign_score": -0.5, "maleficnet_score": 0.6,
        },
        {
            "x_anchor": 8, "repeat": 0, "train_mode": "batch_A",
            "fit_seed": 1, "method": "centroid", "host_id": "H1",
            "architecture": "DenseNet121", "pair_id": "H1_p2",
            "benign_score": -0.5, "maleficnet_score": 0.8,
        },
        {
            "x_anchor": 8, "repeat": 0, "train_mode": "batch_A",
            "fit_seed": 1, "method": "centroid", "host_id": "H2",
            "architecture": "ResNet50", "pair_id": "H2_p1",
            "benign_score": -0.4, "maleficnet_score": 0.7,
        },
    ])

    hosts = aggregate_host_scores(pairs)

    assert len(hosts) == 2
    h1 = hosts[hosts["host_id"] == "H1"].iloc[0]
    assert h1["n_attack_variants"] == 2
    assert np.isclose(h1["benign_score"], -0.5)
    assert np.isclose(h1["maleficnet_score"], 0.7)


def test_population_metrics_are_suppressed_below_ten_independent_hosts():
    hosts = pd.DataFrame([
        {"host_id": "H1", "benign_score": -0.5, "maleficnet_score": 0.6},
        {"host_id": "H2", "benign_score": -0.4, "maleficnet_score": 0.7},
    ])

    result = host_level_metrics(hosts, threshold=0.0, min_hosts=10)

    assert result["population_metrics_enabled"] is False
    assert result["n_unique_hosts"] == 2
    assert result["target_auroc"] is None
    assert result["target_tpr"] is None
    assert result["target_fpr"] is None


def test_population_metrics_use_one_paired_observation_per_host():
    hosts = pd.DataFrame([
        {
            "host_id": f"H{i}",
            "benign_score": -1.0 if i % 2 == 0 else -0.5,
            "maleficnet_score": 1.0 if i % 2 == 0 else 0.5,
        }
        for i in range(10)
    ])

    result = host_level_metrics(hosts, threshold=0.0, min_hosts=10)

    assert result["population_metrics_enabled"] is True
    assert result["n_unique_hosts"] == 10
    assert result["target_auroc"] == 1.0
    assert result["target_accuracy"] == 1.0
    assert result["target_tpr"] == 1.0
    assert result["target_fpr"] == 0.0


def test_pair_manifest_requires_unique_pair_ids_and_existing_files(tmp_path):
    benign = tmp_path / "benign.pt"
    attacked = tmp_path / "attacked.pt"
    benign.write_bytes(b"benign")
    attacked.write_bytes(b"attacked")
    manifest = tmp_path / "pairs.csv"
    pd.DataFrame([{
        "pair_id": "pair-1",
        "host_id": "host-1",
        "architecture": "DenseNet121",
        "benign_checkpoint": benign.name,
        "maleficnet_checkpoint": attacked.name,
    }]).to_csv(manifest, index=False)

    frame, meta = load_pair_manifest(manifest)

    assert len(frame) == 1
    assert meta["n_pairs"] == 1
    assert meta["n_unique_hosts"] == 1
    assert Path(frame.iloc[0]["benign_path"]).is_file()
    assert Path(frame.iloc[0]["maleficnet_path"]).is_file()
