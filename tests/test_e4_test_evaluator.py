from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.e4.evaluate_e4_test import (
    _bootstrap_rank_metrics,
    _bootstrap_rank_metrics_across_fits,
    _make_stratified_bootstrap_indices,
    _read_fit_threshold,
)


def test_stratified_bootstrap_preserves_identity_stratum_sizes_and_is_reproducible() -> None:
    strata = [
        ("fixed_seed", 1),
        ("fixed_seed", 1),
        ("fixed_seed", 2),
        ("random_seed", 1),
        ("random_seed", 1),
        ("random_seed", 3),
    ]
    first = _make_stratified_bootstrap_indices(
        strata, n_replicates=50, seed=1234
    )
    second = _make_stratified_bootstrap_indices(
        strata, n_replicates=50, seed=1234
    )
    assert np.array_equal(first, second)
    assert first.shape == (50, len(strata))
    expected = {
        key: sum(item == key for item in strata)
        for key in set(strata)
    }
    for replicate in first:
        observed = {
            key: sum(strata[int(index)] == key for index in replicate)
            for key in set(strata)
        }
        assert observed == expected


@pytest.mark.parametrize(
    "scores",
    [
        np.asarray(
            [[0.10, 0.90], [0.20, 0.80], [0.40, 0.70], [0.30, 0.60]],
            dtype=np.float64,
        ),
        np.asarray(
            [[0.1, 0.1], [0.2, 0.2], [0.2, 0.8], [0.9, 0.9]],
            dtype=np.float64,
        ),
    ],
)
def test_vectorized_bootstrap_rank_metrics_match_sklearn(
    scores: np.ndarray,
) -> None:
    n_ids = len(scores)
    bootstrap = np.tile(np.arange(n_ids, dtype=np.int32), (3, 1))
    auc, ap = _bootstrap_rank_metrics(scores, bootstrap, batch_size=2)
    labels = np.tile(np.asarray([0, 1]), n_ids)
    flat = scores.reshape(-1)
    assert np.allclose(auc, roc_auc_score(labels, flat), atol=1e-12)
    assert np.allclose(ap, average_precision_score(labels, flat), atol=1e-12)


def test_vectorized_bootstrap_rank_metrics_handles_resampled_identity_duplicates() -> None:
    scores = np.asarray(
        [[0.1, 0.9], [0.2, 0.3], [0.8, 0.7], [0.4, 0.6]],
        dtype=np.float64,
    )
    bootstrap = np.asarray(
        [
            [0, 0, 1, 3],
            [2, 2, 2, 0],
            [1, 3, 1, 0],
        ],
        dtype=np.int32,
    )
    auc, ap = _bootstrap_rank_metrics(scores, bootstrap, batch_size=2)
    for idx, sampled_ids in enumerate(bootstrap):
        flat = scores[sampled_ids].reshape(-1)
        labels = np.tile(np.asarray([0, 1]), len(sampled_ids))
        assert auc[idx] == pytest.approx(roc_auc_score(labels, flat), abs=1e-12)
        assert ap[idx] == pytest.approx(
            average_precision_score(labels, flat), abs=1e-12
        )


def test_read_fit_threshold_supports_detector_a_and_qim_schemas() -> None:
    a = {
        "centroid": {"fpr_0.01": {"threshold": 0.1}},
        "nn": {"fpr_0.05": {"threshold": 0.2}},
    }
    bc = {
        "methods": {
            "centroid": {"fpr_0.01": {"threshold": 0.3}},
            "nn": {"fpr_0.05": {"threshold": 0.4}},
        }
    }
    assert _read_fit_threshold(
        a, detector="A", method="centroid", target_fpr=0.01
    ) == pytest.approx(0.1)
    assert _read_fit_threshold(
        a, detector="A", method="nn", target_fpr=0.05
    ) == pytest.approx(0.2)
    assert _read_fit_threshold(
        bc, detector="B", method="centroid", target_fpr=0.01
    ) == pytest.approx(0.3)
    assert _read_fit_threshold(
        bc, detector="C", method="nn", target_fpr=0.05
    ) == pytest.approx(0.4)


def test_read_fit_threshold_rejects_nonfinite_values() -> None:
    payload = {"centroid": {"fpr_0.01": {"threshold": float("inf")}}}
    with pytest.raises(ValueError, match="Non-finite"):
        _read_fit_threshold(
            payload, detector="A", method="centroid", target_fpr=0.01
        )


def test_fit_macro_bootstrap_matches_mean_of_fit_level_metrics() -> None:
    rng = np.random.default_rng(42)
    scores = rng.normal(size=(3, 5, 2))
    scores[0, 0, :] = 0.25
    bootstrap = np.asarray(
        [
            [0, 1, 2, 3, 4],
            [0, 0, 1, 2, 4],
            [4, 2, 1, 1, 0],
        ],
        dtype=np.int32,
    )
    auc, ap = _bootstrap_rank_metrics_across_fits(
        scores, bootstrap, batch_size=2
    )
    for replicate, sampled_ids in enumerate(bootstrap):
        labels = np.tile(np.asarray([0, 1]), len(sampled_ids))
        auc_by_fit = []
        ap_by_fit = []
        for fit_index in range(scores.shape[0]):
            flat = scores[fit_index, sampled_ids].reshape(-1)
            auc_by_fit.append(roc_auc_score(labels, flat))
            ap_by_fit.append(average_precision_score(labels, flat))
        assert auc[replicate] == pytest.approx(np.mean(auc_by_fit), abs=1e-12)
        assert ap[replicate] == pytest.approx(np.mean(ap_by_fit), abs=1e-12)


def test_e1_signature_can_anchor_direct_raw_ghrp_source_roots(tmp_path) -> None:
    import json

    from scripts.e4.evaluate_e4_test import (
        _read_e1_parameter_signature,
        _resolve_host_source,
    )

    e1_dir = tmp_path / "d1_uniform_real"
    e1_dir.mkdir()
    signature = [
        {"name": "layer.weight", "shape": [2860]},
        {"name": "layer.bias", "shape": [4]},
    ]
    e1_source_root = tmp_path / "tune_zoo_uniform"
    e1_source_root.mkdir()
    (e1_source_root / "dataset.pt").write_bytes(b"e1 fixture")
    (e1_dir / "extraction_summary.json").write_text(
        json.dumps(
            {
                "source_root": str(e1_source_root),
                "n_parameters_per_model": 2864,
                "dtype": "float32",
                "parameter_signature": signature,
            }
        ),
        encoding="utf-8",
    )
    source_root = tmp_path / "tune_zoo_fixed"
    source_root.mkdir()
    (source_root / "dataset.pt").write_bytes(b"fixture")
    resolved_signature = _read_e1_parameter_signature(e1_dir)
    root, actual_signature, source_kind = _resolve_host_source(
        source_root,
        pool_label="fixed_seed",
        e1_signature=resolved_signature,
    )
    assert root == source_root
    assert actual_signature == [("layer.weight", (2860,)), ("layer.bias", (4,))]
    assert source_kind == "raw_source_root"


def test_extraction_output_source_root_must_match_e1_signature(tmp_path) -> None:
    import json

    from scripts.e4.evaluate_e4_test import _resolve_host_source

    source_output = tmp_path / "fixed_extraction"
    source_output.mkdir()
    raw_root = tmp_path / "raw_fixed"
    raw_root.mkdir()
    (raw_root / "dataset.pt").write_bytes(b"fixture")
    (source_output / "extraction_summary.json").write_text(
        json.dumps(
            {
                "source_root": str(raw_root),
                "parameter_signature": [
                    {"name": "layer.weight", "shape": [2860]},
                    {"name": "layer.bias", "shape": [4]},
                ],
            }
        ),
        encoding="utf-8",
    )
    expected = [("layer.weight", (2860,)), ("layer.bias", (4,))]
    root, signature, kind = _resolve_host_source(
        source_output, pool_label="fixed_seed", e1_signature=expected
    )
    assert root == raw_root
    assert signature == expected
    assert kind == "extraction_output"


def test_raw_ghrp_source_root_requires_dataset_pt(tmp_path) -> None:
    from scripts.e4.evaluate_e4_test import _resolve_host_source

    source_root = tmp_path / "not_a_source"
    source_root.mkdir()
    with pytest.raises(FileNotFoundError, match="dataset.pt"):
        _resolve_host_source(
            source_root,
            pool_label="random_seed",
            e1_signature=[("layer.weight", (2864,))],
        )


def test_test_host_inventory_checks_paths_without_reading_checkpoint_contents(tmp_path) -> None:
    import pandas as pd

    from scripts.e4.evaluate_e4_test import _verify_test_checkpoint_inventory

    fixed_root = tmp_path / "fixed"
    random_root = tmp_path / "random"
    for root, model_id in ((fixed_root, "model_fixed"), (random_root, "model_random")):
        model_dir = root / model_id
        checkpoint_dir = model_dir / "checkpoint_1"
        checkpoint_dir.mkdir(parents=True)
        (model_dir / "params.json").write_text("{}", encoding="utf-8")
        (checkpoint_dir / "checkpoints").write_bytes(b"not read by inventory")
    manifest = pd.DataFrame(
        [
            {
                "row_index": 5000,
                "source_pool": "fixed_seed",
                "source_model_id": "model_fixed",
                "checkpoint_relpath": "model_fixed/checkpoint_1/checkpoints",
                "split": "test",
            },
            {
                "row_index": 5001,
                "source_pool": "random_seed",
                "source_model_id": "model_random",
                "checkpoint_relpath": "model_random/checkpoint_1/checkpoints",
                "split": "test",
            },
        ]
    )
    data_dir = tmp_path / "e4"
    data_dir.mkdir()
    manifest.to_csv(data_dir / "e4_source_manifest.csv", index=False)
    audit = _verify_test_checkpoint_inventory(
        e4_data_dir=data_dir,
        source_roots={"fixed_seed": fixed_root, "random_seed": random_root},
        expected_test_count=2,
    )
    assert audit["test_checkpoint_paths_verified"] == 2
    assert audit["test_checkpoint_paths_by_pool"] == {
        "fixed_seed": 1,
        "random_seed": 1,
    }
    assert audit["checkpoint_contents_read"] is False


def test_test_host_inventory_rejects_path_traversal(tmp_path) -> None:
    import pandas as pd

    from scripts.e4.evaluate_e4_test import _verify_test_checkpoint_inventory

    data_dir = tmp_path / "e4"
    data_dir.mkdir()
    pd.DataFrame(
        [
            {
                "row_index": 5000,
                "source_pool": "fixed_seed",
                "source_model_id": "../outside",
                "checkpoint_relpath": "../outside/checkpoints",
                "split": "test",
            }
        ]
    ).to_csv(data_dir / "e4_source_manifest.csv", index=False)
    with pytest.raises(RuntimeError, match="Unsafe TEST checkpoint path"):
        _verify_test_checkpoint_inventory(
            e4_data_dir=data_dir,
            source_roots={"fixed_seed": tmp_path, "random_seed": tmp_path},
            expected_test_count=1,
        )
