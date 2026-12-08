import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.run_modelxray_on_maleficnet_pair import (
    continuous_distance_margins,
    requested_fit_jobs,
    summarize_records,
)


def test_single_pair_summary_reports_fit_consistency_not_population_rates():
    records = [
        {
            "x_anchor": 23, "method": "centroid",
            "benign_predicted_stego": 0, "maleficnet_predicted_stego": 1,
            "score_delta_maleficnet_minus_benign": 0.8, "validation_auroc": 0.9,
        },
        {
            "x_anchor": 23, "method": "centroid",
            "benign_predicted_stego": 0, "maleficnet_predicted_stego": 0,
            "score_delta_maleficnet_minus_benign": 0.2, "validation_auroc": 0.85,
        },
        {
            "x_anchor": 23, "method": "nn",
            "benign_predicted_stego": 1, "maleficnet_predicted_stego": 1,
            "score_delta_maleficnet_minus_benign": -0.1, "validation_auroc": 0.8,
        },
    ]

    result = summarize_records(records)
    centroid = result["by_anchor_and_method"]["X23_centroid"]
    nearest = result["by_anchor_and_method"]["X23_nn"]

    assert centroid["n_detector_fits"] == 2
    assert centroid["benign_checkpoint_flagged_count"] == 0
    assert centroid["maleficnet_checkpoint_flagged_count"] == 1
    assert centroid["both_pair_decisions_correct_count"] == 1
    assert centroid["positive_score_delta_count"] == 2
    assert nearest["n_detector_fits"] == 1
    assert "population TPR/FPR estimates" in result["interpretation"]
    assert "AUROC" in result["interpretation"]


def test_single_pair_summary_never_creates_population_auroc():
    records = [
        {
            "x_anchor": 23, "method": "centroid",
            "benign_predicted_stego": 0, "maleficnet_predicted_stego": 1,
            "score_delta_maleficnet_minus_benign": 0.5, "validation_auroc": 0.9,
        },
    ]

    result = summarize_records(records)
    group = result["by_anchor_and_method"]["X23_centroid"]

    assert "auroc" not in group
    assert "tpr" not in group
    assert "fpr" not in group


def test_continuous_distance_margins_accept_exact_1nn_ties():
    class DummyModel:
        train_data = {
            "x_train_embeddings": np.asarray(
                [[0.0, 0.0], [0.0, 2.0], [4.0, 0.0], [4.0, 2.0]],
                dtype=np.float32,
            ),
            "y": np.asarray([0, 0, 1, 1], dtype=np.int64),
        }

        def get_embeddings(self, images):
            return np.asarray(images, dtype=np.float32)

    queries = np.asarray(
        [[0.25, 0.0], [3.75, 2.0], [2.0, 0.0]],
        dtype=np.float32,
    )
    scores = continuous_distance_margins(DummyModel(), queries)

    assert scores["nn"][0] < 0.0
    assert scores["nn"][1] > 0.0
    assert np.isclose(scores["nn"][2], 0.0)
    assert np.isfinite(scores["centroid"]).all()



def test_fit_selection_can_run_one_zero_based_fit_per_process():
    anchors = [1, 2, 3, 23]
    all_jobs = requested_fit_jobs(anchors, 10)
    one_job = requested_fit_jobs(anchors, 10, [3, 4])

    assert len(all_jobs) == 40
    assert one_job == [(3, 4)]
    assert (3, 3) in all_jobs
    assert (3, 4) in all_jobs
    assert (23, 9) in all_jobs
