import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E5 = ROOT / "results" / "e5"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_e5_detector_summary_grids_are_complete():
    expected_detectors = {"A", "B", "C"}
    expected_types = {"qim", "random", "xlsb_x23"}

    for path in [
        E5 / "validation_v1" / "validation_summary.csv",
        E5 / "heldout_test_v1" / "test_summary.csv",
    ]:
        rows = read_csv(path)
        assert len(rows) == 396
        assert {r["detector"] for r in rows} == expected_detectors
        assert {r["condition_type"] for r in rows} == expected_types
        assert {r["method"] for r in rows} == {"centroid", "nn"}
        assert {r["target_fpr"] for r in rows} == {"0.01", "0.05"}
        assert {r["n_fits"] for r in rows} == {"10"}

        for row in rows:
            value = float(row["auroc_mean"])
            assert math.isfinite(value)
            assert 0.0 <= value <= 1.0


def test_e5_qim_grid_has_all_sixteen_conditions():
    expected_gamma = {"0.025", "0.05", "0.1", "0.2"}
    expected_eta = {"0.0", "0.005", "0.01", "0.02"}

    for path in [
        E5 / "validation_v1" / "validation_summary.csv",
        E5 / "heldout_test_v1" / "test_summary.csv",
    ]:
        rows = [
            r for r in read_csv(path)
            if r["condition_type"] == "qim"
            and r["method"] == "centroid"
            and r["target_fpr"] == "0.05"
        ]
        for detector in ("A", "B", "C"):
            selected = [r for r in rows if r["detector"] == detector]
            assert len(selected) == 16
            assert {r["gamma"] for r in selected} == expected_gamma
            assert {r["eta"] for r in selected} == expected_eta


def test_e5_payload_summaries_cover_all_conditions_and_models():
    for path in [
        E5 / "validation_v1" / "validation_payload_recovery_summary.csv",
        E5 / "heldout_test_v1" / "test_payload_recovery_summary.csv",
    ]:
        rows = read_csv(path)
        assert len(rows) == 16
        assert {r["n_models"] for r in rows} == {"150"}
        assert len({(r["gamma"], r["eta"]) for r in rows}) == 16

        for row in rows:
            ber = float(row["mean_ber"])
            exact = float(row["exact_recovery_rate"])
            l2 = float(row["mean_relative_l2_clean"])
            assert math.isfinite(ber) and 0.0 <= ber <= 1.0
            assert math.isfinite(exact) and 0.0 <= exact <= 1.0
            assert math.isfinite(l2) and l2 > 0.0


def test_e5_test_marker_matches_frozen_protocol_and_split():
    manifest_dir = ROOT / "manifests" / "e5" / "cifar10_seed_v1"
    output_dir = E5 / "heldout_test_v1"

    protocol = manifest_dir / "e5_detector_protocol_v1.json"
    splits = manifest_dir / "splits.csv"
    support = manifest_dir / "e5_support_selection_v1.csv"

    config = json.loads((output_dir / "run_config.json").read_text())
    marker = json.loads(
        (output_dir / "TEST_UNBLINDED_MARKER.json").read_text()
    )

    assert config["protocol_sha256"] == sha256(protocol)
    assert config["source_splits_sha256"] == sha256(splits)
    assert config["support_manifest_sha256"] == sha256(support)

    assert marker["test_opened"] is True
    assert marker["protocol_sha256"] == sha256(protocol)
    assert marker["test_split_manifest_sha256"] == sha256(splits)
    assert marker["thresholds_reused_from_validation_without_change"] is True
    assert marker["evaluated_detectors"] == ["A", "B", "C"]
    assert marker["fits_per_detector"] == 10

    conditions = marker["test_cache_conditions"]
    assert len(conditions) == 33
    assert sum(x.startswith("qim_") for x in conditions) == 16
    assert sum(x.startswith("random_") for x in conditions) == 16
    assert "xlsb_x23_eta0" in conditions
