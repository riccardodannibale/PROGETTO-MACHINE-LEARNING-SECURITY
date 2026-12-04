#!/usr/bin/env python3
"""Tests for E4 Detector A runner: manifest verification, threshold rule, and round-trip persistence."""
from __future__ import annotations

import gc
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.e4.run_detector_a_xlsb import (
    compute_margin_scores,
    export_detector_a_fit,
    load_detector_a_fit,
    select_threshold_max_tpr_at_fpr,
    verify_and_load_e1_splits,
    verify_detector_a_support_manifest,
    verify_live_vs_exported,
)


def test_detector_a_manifest_and_seed_reproduction() -> None:
    """Verify frozen Detector A support selections match E1 PCG64(42 + repeat) and fit seeds."""
    _, splits = verify_and_load_e1_splits(ROOT / "manifests/e1_uniform_v1", weights_path=None)
    sel_a = verify_detector_a_support_manifest(
        ROOT / "manifests/e4", splits["train"], n_repeats=10
    )
    assert len(sel_a) == 30
    assert sel_a["repeat"].nunique() == 10
    assert (sel_a["split"] == "train").all()
    assert sel_a["fit_seed"].tolist() == [
        42 + 1000 * rep + 23 for rep in range(10) for _ in range(3)
    ]


def test_conservative_threshold_calibration_rule() -> None:
    """Verify max-TPR subject to FPR <= target with conservative tie-breaking."""
    # 10 benign with scores [0.0, 0.1, ..., 0.9], 10 stego with scores [0.55, 0.65, ..., 1.45]
    y_true = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    benign_scores = np.linspace(0.0, 0.9, 10)
    stego_scores = np.linspace(0.55, 1.45, 10)
    scores = np.concatenate([benign_scores, stego_scores])

    # Target FPR = 0.01 -> max 0 false positives out of 10 negatives -> threshold >= 0.9
    res_01 = select_threshold_max_tpr_at_fpr(y_true, scores, target_fpr=0.01)
    assert res_01["empirical_fpr"] == 0.0
    assert res_01["empirical_tpr"] == 0.6  # stego scores > 0.9: 0.95, 1.05, 1.15, 1.25, 1.35, 1.45
    assert 0.9 <= res_01["threshold"] < 0.95 and np.isclose(res_01["threshold"], np.nextafter(0.95, -np.inf), atol=1e-12)

    # Target FPR = 0.05 -> still max 0 FP out of 10 negatives (1/10 = 0.10 > 0.05)
    res_05 = select_threshold_max_tpr_at_fpr(y_true, scores, target_fpr=0.05)
    assert res_05["empirical_fpr"] == 0.0
    assert res_05["empirical_tpr"] == 0.6

    # Target FPR = 0.10 -> allows 1 FP (benign 0.9), so threshold just below 0.9 captures stego 0.85 too (TPR=0.7)
    res_10 = select_threshold_max_tpr_at_fpr(y_true, scores, target_fpr=0.10)
    assert np.isclose(res_10["empirical_fpr"], 0.10)
    assert np.isclose(res_10["empirical_tpr"], 0.70)
    assert 0.85 <= res_10["threshold"] < 0.9


def test_save_reload_and_score_consistency() -> None:
    """Train a 2-epoch synthetic Siamese fit, export all artifacts, reload cleanly, and verify exact score match."""
    import tensorflow as tf
    from model_xray.fsl.train import train_fsl

    rng = np.random.Generator(np.random.PCG64(12345))
    # 3 benign + 3 stego synthetic 100x100 GF images with distinct class shift
    X_support = np.concatenate([
        rng.normal(loc=0.35, scale=0.10, size=(3, 100, 100)).astype(np.float32),
        rng.normal(loc=0.65, scale=0.10, size=(3, 100, 100)).astype(np.float32),
    ], axis=0)
    y_support = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    X_query = np.concatenate([
        rng.normal(loc=0.35, scale=0.10, size=(8, 100, 100)).astype(np.float32),
        rng.normal(loc=0.65, scale=0.10, size=(8, 100, 100)).astype(np.float32),
    ], axis=0)
    y_query = np.array([0] * 8 + [1] * 8, dtype=np.int64)

    tf.keras.utils.set_random_seed(42 + 23)
    model = train_fsl(
        X_support,
        y_support,
        model_arch="osl_siamese_cnn",
        imsize=100,
        mode="es",
        epochs=2,
    )

    live_emb = np.asarray(model.get_embeddings(X_query), dtype=np.float32)
    live_sup_emb = np.asarray(model.train_data["x_train_embeddings"], dtype=np.float32)
    live_scores = compute_margin_scores(live_emb, live_sup_emb, y_support)

    thresholds = {
        "detector": "A",
        "repeat": 0,
        "fit_seed": 65,
        "centroid": {
            "fpr_0.01": select_threshold_max_tpr_at_fpr(y_query, live_scores["centroid"], 0.01),
            "fpr_0.05": select_threshold_max_tpr_at_fpr(y_query, live_scores["centroid"], 0.05),
        },
        "nn": {
            "fpr_0.01": select_threshold_max_tpr_at_fpr(y_query, live_scores["nn"], 0.01),
            "fpr_0.05": select_threshold_max_tpr_at_fpr(y_query, live_scores["nn"], 0.05),
        },
    }

    support_df = pd.DataFrame({
        "example_index": range(6),
        "row_index": [10, 20, 30, 10, 20, 30],
        "label": y_support,
    })

    with tempfile.TemporaryDirectory(prefix="test_det_a_export_") as tmpdir:
        fit_dir = Path(tmpdir) / "fit_00"
        export_detector_a_fit(
            model=model,
            fit_dir=fit_dir,
            repeat=0,
            fit_seed=65,
            support_manifest_df=support_df,
            support_row_indices=np.array([10, 20, 30, 10, 20, 30], dtype=np.int64),
            support_labels=y_support,
            validation_thresholds=thresholds,
            training_history={"epochs_run": 2, "history": {"loss": [0.4, 0.3]}},
            fit_config={"mode": "es", "epochs": 2},
        )

        # Verify built-in live vs exported check before clearing session
        verify_live_vs_exported(
            live_model=model, fit_dir=fit_dir, probe_images=X_query, atol=1e-5
        )

        # Destroy live model and clear Keras session completely
        del model
        tf.keras.backend.clear_session()
        gc.collect()

        # Reload purely from disk artifacts
        loaded = load_detector_a_fit(fit_dir)
        assert loaded.support_embeddings.shape == (6, 4096)
        assert loaded.support_labels.tolist() == [0, 0, 0, 1, 1, 1]
        assert loaded.centroids.shape == (2, 4096)

        reloaded_emb = loaded.embed(X_query)
        reloaded_scores = loaded.score(X_query)

        assert np.allclose(live_emb, reloaded_emb, atol=1e-5, rtol=1e-5)
        for method in ("centroid", "nn"):
            assert np.allclose(live_scores[method], reloaded_scores[method], atol=1e-5, rtol=1e-5)
            for fpr_key in ("fpr_0.01", "fpr_0.05"):
                sc, preds, thr = loaded.predict(X_query, method=method, fpr_key=fpr_key)
                expected_preds = (live_scores[method] > thr).astype(np.int64)
                # Live and reloaded scores are required to agree within the numerical
                # round-trip tolerance above. A binary decision can still flip when a
                # score lies inside that tolerance band around the fixed threshold.
                # Decisions must agree exactly whenever the live score is outside the band.
                score_tolerance = 1e-5 + 1e-5 * np.abs(live_scores[method])
                mismatched = preds != expected_preds
                assert np.all(
                    np.abs(live_scores[method][mismatched] - thr)
                    <= score_tolerance[mismatched]
                ), (
                    f"{method}/{fpr_key}: prediction mismatch outside score tolerance; "
                    f"count={int(mismatched.sum())}"
                )
                assert np.array_equal(
                    preds,
                    (np.asarray(sc, dtype=np.float64) > thr).astype(np.int64),
                )
                assert np.allclose(sc, live_scores[method], atol=1e-5, rtol=1e-5)

        cfg = json.loads((fit_dir / "fit_config.json").read_text(encoding="utf-8"))
        assert len(cfg["artifact_sha256"]) == 8


if __name__ == "__main__":
    test_detector_a_manifest_and_seed_reproduction()
    test_conservative_threshold_calibration_rule()
    test_save_reload_and_score_consistency()
    print("ALL DETECTOR A TESTS: OK")
