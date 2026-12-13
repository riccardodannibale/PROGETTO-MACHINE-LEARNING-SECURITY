#!/usr/bin/env python3
"""Replicate the E4 QIM-layout ablation over paired TRAIN-only detector fits.

Each fit runs the existing single-fit experiment in a fresh process. Within a
fit, the three embedding conditions share the same TRAIN support/calibration/
evaluation identities and detector seed. Across fits, support and internal
TRAIN partitions are regenerated from a deterministic seed schedule.

The script never indexes E4 validation/test weight vectors. All run outputs
are written locally; only code and protocol metadata belong in the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SINGLE_RUNNER = ROOT / "scripts/e4/run_e4_qim_shared_key_ablation.py"
DEFAULT_WEIGHTS = Path.home() / "mlsec-local/derived/e4_qim/dataset_v1/weights.npy"
DEFAULT_MANIFEST = ROOT / "manifests/e4/e4_source_manifest.csv"
CONDITIONS = (
    "XLSB23",
    "QIM_hostkey_r179_g0p52",
    "QIM_sharedkey_r179_g0p52",
)
CONDITION_PAIRS = (
    ("QIM_hostkey_r179_g0p52", "QIM_sharedkey_r179_g0p52"),
    ("QIM_hostkey_r179_g0p52", "XLSB23"),
    ("QIM_sharedkey_r179_g0p52", "XLSB23"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auc_from_pair(frame: pd.DataFrame, sampled_positions: np.ndarray) -> float:
    benign = frame["benign_score"].to_numpy(dtype=float)[sampled_positions]
    stego = frame["stego_score"].to_numpy(dtype=float)[sampled_positions]
    y = np.concatenate([np.zeros(len(benign), dtype=np.int8),
                        np.ones(len(stego), dtype=np.int8)])
    scores = np.concatenate([benign, stego])
    return float(roc_auc_score(y, scores))


def paired_bootstrap(
    scores: pd.DataFrame,
    left: str,
    right: str,
    method: str,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    fit_ids = np.array(sorted(scores["fit_index"].unique()), dtype=int)
    per_fit: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    point_deltas = []
    n_identities: int | None = None

    for fit_id in fit_ids:
        left_frame = scores[
            (scores["fit_index"] == fit_id)
            & (scores["condition"] == left)
            & (scores["method"] == method)
        ].sort_values("row_index").reset_index(drop=True)
        right_frame = scores[
            (scores["fit_index"] == fit_id)
            & (scores["condition"] == right)
            & (scores["method"] == method)
        ].sort_values("row_index").reset_index(drop=True)
        if left_frame.empty or len(left_frame) != len(right_frame):
            raise ValueError(f"Incomplete paired scores: fit={fit_id}, {left}/{right}/{method}")
        if not np.array_equal(left_frame["row_index"], right_frame["row_index"]):
            raise ValueError(f"Evaluation identities differ within fit={fit_id}")
        if left_frame["row_index"].duplicated().any():
            raise ValueError(f"Duplicate evaluation identity within fit={fit_id}")
        if n_identities is None:
            n_identities = len(left_frame)
        elif len(left_frame) != n_identities:
            raise ValueError("Evaluation cohort size differs between fits")
        per_fit[int(fit_id)] = (left_frame, right_frame)
        positions = np.arange(len(left_frame), dtype=int)
        point_deltas.append(
            auc_from_pair(left_frame, positions) - auc_from_pair(right_frame, positions)
        )

    estimate = float(np.mean(point_deltas))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled_fits = rng.choice(fit_ids, size=len(fit_ids), replace=True)
        fit_deltas = []
        for fit_id in sampled_fits:
            left_frame, right_frame = per_fit[int(fit_id)]
            assert n_identities is not None
            sampled_positions = rng.integers(0, n_identities, size=n_identities)
            fit_deltas.append(
                auc_from_pair(left_frame, sampled_positions)
                - auc_from_pair(right_frame, sampled_positions)
            )
        boot[b] = float(np.mean(fit_deltas))

    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "left_condition": left,
        "right_condition": right,
        "method": method,
        "delta_auroc_left_minus_right": estimate,
        "bootstrap_95ci_low": float(low),
        "bootstrap_95ci_high": float(high),
        "n_fits": int(len(fit_ids)),
        "n_evaluation_identities_per_fit": int(n_identities or 0),
        "bootstrap_replicates": int(n_boot),
        "bootstrap": "paired resampling of fit seeds and evaluation identities",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-fits", type=int, default=10)
    parser.add_argument("--calibration-models", type=int, default=200)
    parser.add_argument("--evaluation-models", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()

    if args.n_fits < 5:
        parser.error("--n-fits must be at least 5 for a minimally useful fit-level interval")
    if args.bootstrap_replicates < 1000:
        parser.error("--bootstrap-replicates must be at least 1000")
    weights = args.weights.expanduser().resolve(strict=True)
    manifest = args.manifest.expanduser().resolve(strict=True)
    out = args.out_dir.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    run_config = {
        "experiment_id": "e4_qim_layout_key_multifit_train_only_v1",
        "scope": "TRAIN only; no E4 validation/test weight vectors are indexed",
        "n_fits": int(args.n_fits),
        "calibration_models_per_fit": int(args.calibration_models),
        "evaluation_models_per_fit": int(args.evaluation_models),
        "seed_schedule": "fit_seed = base_seed + fit_index * 1009",
        "conditions": list(CONDITIONS),
        "primary_contrast": "QIM_hostkey_r179_g0p52 - QIM_sharedkey_r179_g0p52",
        "qim_controlled_difference": "only keyed position/dither layout scope; payload bits and QIM parameters remain matched",
        "paired_design": "within each fit, support/calibration/evaluation identities and detector seed are shared across conditions",
        "weights_sha256": sha256_file(weights),
        "manifest_sha256": sha256_file(manifest),
        "single_fit_runner_sha256": sha256_file(SINGLE_RUNNER),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "interpretation": "exploratory TRAIN-only ablation; not a replacement for the frozen E4 held-out evaluation",
    }
    (out / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    metric_frames: list[pd.DataFrame] = []
    score_frames: list[pd.DataFrame] = []
    representation_frames: list[pd.DataFrame] = []

    for fit_index in range(args.n_fits):
        fit_seed = int(args.seed + fit_index * 1009)
        fit_dir = out / f"fit_{fit_index:02d}"
        command = [
            sys.executable, str(SINGLE_RUNNER),
            "--weights", str(weights),
            "--manifest", str(manifest),
            "--out-dir", str(fit_dir),
            "--calibration-models", str(args.calibration_models),
            "--evaluation-models", str(args.evaluation_models),
            "--seed", str(fit_seed),
            "--epochs", str(args.epochs),
            "--verbose", str(args.verbose),
        ]
        print(f"[E4] fit {fit_index + 1}/{args.n_fits}, seed={fit_seed}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

        for filename, sink in (
            ("summary.csv", metric_frames),
            ("paired_scores.csv", score_frames),
            ("representation_audit.csv", representation_frames),
        ):
            path = fit_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Single-fit runner did not produce {path}")
            frame = pd.read_csv(path)
            frame["fit_index"] = fit_index
            frame["fit_seed"] = fit_seed
            sink.append(frame)

    metrics = pd.concat(metric_frames, ignore_index=True)
    scores = pd.concat(score_frames, ignore_index=True)
    representation = pd.concat(representation_frames, ignore_index=True)

    for fit_index, frame in scores.groupby("fit_index"):
        present = set(frame["condition"].unique())
        if present != set(CONDITIONS):
            raise ValueError(f"Fit {fit_index} has conditions {sorted(present)}")
        for method in ("centroid", "nn"):
            method_frame = frame[frame["method"] == method]
            cohorts = [
                set(g["row_index"].astype(int))
                for _, g in method_frame.groupby("condition")
            ]
            if len(cohorts) != len(CONDITIONS) or any(c != cohorts[0] for c in cohorts[1:]):
                raise ValueError(f"Unpaired evaluation identities in fit {fit_index}/{method}")

    metrics.to_csv(out / "metrics_per_fit.csv", index=False, lineterminator="\n")
    scores.to_csv(out / "paired_scores.csv", index=False, lineterminator="\n")
    representation.to_csv(
        out / "representation_audit.csv", index=False, lineterminator="\n"
    )

    summary = (
        metrics.groupby(["condition", "method"], as_index=False)
        .agg(
            n_fits=("eval_auroc", "count"),
            auroc_mean=("eval_auroc", "mean"),
            auroc_sd=("eval_auroc", "std"),
            auprc_mean=("eval_auprc", "mean"),
            auprc_sd=("eval_auprc", "std"),
            tpr_at_cal_fpr_05_mean=("eval_tpr_at_cal_fpr_0p05", "mean"),
            fpr_at_cal_fpr_05_mean=("eval_fpr_at_cal_fpr_0p05", "mean"),
            relative_l2_mean=("mean_relative_l2_evaluation", "mean"),
            relative_l2_sd=("mean_relative_l2_evaluation", "std"),
        )
    )
    summary.to_csv(out / "summary_multifit.csv", index=False, lineterminator="\n")

    contrasts = []
    for method in ("centroid", "nn"):
        for j, (left, right) in enumerate(CONDITION_PAIRS):
            contrasts.append(paired_bootstrap(
                scores, left, right, method,
                n_boot=args.bootstrap_replicates,
                seed=args.seed + 100_000 + j * 100 + (0 if method == "centroid" else 1),
            ))
    pd.DataFrame(contrasts).to_csv(
        out / "paired_condition_contrasts.csv", index=False, lineterminator="\n"
    )

    completion = {
        "complete": True,
        "n_fits": int(args.n_fits),
        "n_metrics_rows": int(len(metrics)),
        "n_paired_score_rows": int(len(scores)),
        "validation_test_weight_vectors_accessed": False,
        "run_config_sha256": sha256_file(out / "run_config.json"),
        "metrics_per_fit_sha256": sha256_file(out / "metrics_per_fit.csv"),
        "paired_scores_sha256": sha256_file(out / "paired_scores.csv"),
        "summary_sha256": sha256_file(out / "summary_multifit.csv"),
        "contrasts_sha256": sha256_file(out / "paired_condition_contrasts.csv"),
    }
    (out / "RUN_COMPLETE.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n[E4] MULTI-FIT SUMMARY (TRAIN-only)")
    print(summary.to_string(index=False))
    print("\n[E4] PAIRED CONDITION CONTRASTS")
    print(pd.DataFrame(contrasts).to_string(index=False))
    print(f"\nOutputs: {out}", flush=True)


if __name__ == "__main__":
    main()
