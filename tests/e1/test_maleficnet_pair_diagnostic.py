import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.run_modelxray_on_maleficnet_pair import summarize_records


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
