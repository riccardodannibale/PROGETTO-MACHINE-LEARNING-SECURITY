from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts.e4.preflight_e4_test_evaluation import (
    _validate_run_config,
    validate_threshold_payload,
)


def _threshold_method() -> dict:
    return {
        "fpr_0.01": {"threshold": 0.125},
        "fpr_0.05": {"threshold": -0.25},
    }


def test_detector_a_threshold_schema_uses_e1_validation() -> None:
    payload = {
        "detector": "A",
        "repeat": 2,
        "fit_seed": 2065,
        "calibration_dataset": "E1 validation split, X-LSB X=23",
        "centroid": _threshold_method(),
        "nn": _threshold_method(),
    }
    selected = validate_threshold_payload(
        payload, detector="A", repeat=2, fit_seed=2065
    )
    assert selected == {
        "centroid:fpr_0.01": 0.125,
        "centroid:fpr_0.05": -0.25,
        "nn:fpr_0.01": 0.125,
        "nn:fpr_0.05": -0.25,
    }


@pytest.mark.parametrize("detector", ["B", "C"])
def test_qim_threshold_schema_uses_clean_e4_validation(detector: str) -> None:
    payload = {
        "detector": detector,
        "repeat": 3,
        "fit_seed": 5026,
        "calibration_dataset": "E4 validation, QIM gamma=0.05, eta=0.0",
        "calibration_eta": 0.0,
        "methods": {
            "centroid": _threshold_method(),
            "nn": _threshold_method(),
        },
    }
    selected = validate_threshold_payload(
        payload, detector=detector, repeat=3, fit_seed=5026
    )
    assert len(selected) == 4


def test_qim_threshold_validation_rejects_nonzero_calibration_eta() -> None:
    payload = {
        "detector": "B",
        "repeat": 0,
        "fit_seed": 2026,
        "calibration_dataset": "E4 validation, QIM gamma=0.05, eta=0.005",
        "calibration_eta": 0.005,
        "methods": {"centroid": _threshold_method(), "nn": _threshold_method()},
    }
    with pytest.raises(ValueError, match="eta=0"):
        validate_threshold_payload(payload, detector="B", repeat=0, fit_seed=2026)


def test_threshold_validation_rejects_nonfinite_value() -> None:
    payload = {
        "detector": "A",
        "repeat": 0,
        "fit_seed": 65,
        "calibration_dataset": "E1 validation split, X-LSB X=23",
        "centroid": {
            "fpr_0.01": {"threshold": float("nan")},
            "fpr_0.05": {"threshold": 0.0},
        },
        "nn": _threshold_method(),
    }
    with pytest.raises(ValueError, match="non-finite"):
        validate_threshold_payload(payload, detector="A", repeat=0, fit_seed=65)


def test_threshold_validation_rejects_identity_mismatch() -> None:
    payload = {
        "detector": "A",
        "repeat": 1,
        "fit_seed": 1065,
        "calibration_dataset": "E1 validation split, X-LSB X=23",
        "centroid": _threshold_method(),
        "nn": _threshold_method(),
    }
    with pytest.raises(ValueError, match="repeat mismatch"):
        validate_threshold_payload(payload, detector="A", repeat=0, fit_seed=65)


def test_run_config_hashes_are_checked_by_detector_group() -> None:
    config = {
        "upstream_submodule_commit": "upstream",
        "e4_protocol_sha256": "protocol",
        "e4_execution_addendum_sha256": "addendum",
        "e4_support_selection_csv_sha256": "csv",
        "e4_support_selection_json_sha256": "json",
    }
    _validate_run_config(
        config,
        detector_group="A",
        protocol_sha="protocol",
        addendum_sha="addendum",
        support_csv_sha="csv",
        support_json_sha="json",
        expected_upstream="upstream",
        manifest_sha="manifest",
        weights_sha="weights",
    )


def test_run_config_rejects_mismatched_hash() -> None:
    config = {
        "upstream_submodule_commit": "upstream",
        "e4_protocol_sha256": "wrong",
        "e4_execution_addendum_sha256": "addendum",
        "e4_support_selection_csv_sha256": "csv",
        "e4_support_selection_json_sha256": "json",
    }
    with pytest.raises(ValueError, match="e4_protocol_sha256 mismatch"):
        _validate_run_config(
            config,
            detector_group="A",
            protocol_sha="protocol",
            addendum_sha="addendum",
            support_csv_sha="csv",
            support_json_sha="json",
            expected_upstream="upstream",
            manifest_sha="manifest",
            weights_sha="weights",
        )


