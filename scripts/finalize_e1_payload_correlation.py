#!/usr/bin/env python3
"""Summarize payload-correlation fits with paired two-level bootstrap intervals."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EVAL_PAIRS = {
    "batch_A_minus_batch_B": ("batch_A", "batch_B"),
    "batch_A_minus_independent_permuted": ("batch_A", "independent_permuted"),
    "aligned_A_minus_aligned_B": ("aligned_A", "aligned_B"),
    "aligned_A_minus_independent_permuted": ("aligned_A", "independent_permuted"),
    "batch_A_minus_aligned_A": ("batch_A", "aligned_A"),
}


PRESPECIFIED_CONTRASTS = {
    (8, "aligned_A", "centroid", "aligned_A_minus_aligned_B"),
    (8, "aligned_A", "centroid", "aligned_A_minus_independent_permuted"),
    (8, "batch_A", "centroid", "batch_A_minus_independent_permuted"),
}

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auc_for(scores: dict, mode: str, positive_idx: np.ndarray,
            negative_idx: np.ndarray) -> float:
    pos = scores[mode]["positive"][positive_idx]
    neg = scores[mode]["negative"][negative_idx]
    y = np.concatenate([np.zeros(len(neg), dtype=np.int8),
                        np.ones(len(pos), dtype=np.int8)])
    s = np.concatenate([neg, pos])
    return float(roc_auc_score(y, s))


def build_fit_arrays(group: pd.DataFrame, modes: tuple[str, str]) -> tuple[dict, np.ndarray, np.ndarray]:
    data = {}
    reference_pos = None
    reference_neg = None
    for mode in modes:
        part = group[group["eval_mode"] == mode]
        neg = part[part["label"] == 0].sort_values("row_index")
        pos = part[part["label"] == 1].sort_values("row_index")
        neg_ids = neg["row_index"].to_numpy(dtype=int)
        pos_ids = pos["row_index"].to_numpy(dtype=int)
        if len(neg_ids) != len(pos_ids) or not np.array_equal(neg_ids, pos_ids):
            raise ValueError(f"Identity pairing mismatch for eval mode {mode}")
        if reference_pos is None:
            reference_pos, reference_neg = pos_ids, neg_ids
        elif not np.array_equal(reference_pos, pos_ids) or not np.array_equal(reference_neg, neg_ids):
            raise ValueError("Evaluation identities differ across paired payload modes")
        data[mode] = {
            "positive": pos["score_margin"].to_numpy(dtype=float),
            "negative": neg["score_margin"].to_numpy(dtype=float),
        }
    assert reference_pos is not None and reference_neg is not None
    return data, reference_pos, reference_neg


def paired_bootstrap(
    per_fit: dict[int, dict],
    modes: tuple[str, str],
    *,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    repeats = np.array(sorted(per_fit), dtype=int)
    if len(repeats) < 2:
        raise ValueError("At least two complete fit repeats are required")
    first = per_fit[int(repeats[0])]
    n_positive = len(first["positive_ids"])
    n_negative = len(first["negative_ids"])
    if n_positive != n_negative or not np.array_equal(
        first["positive_ids"], first["negative_ids"]
    ):
        raise ValueError("Benign/stego evaluation identities are not paired")
    rng = np.random.default_rng(seed)

    # Point estimate: average fit-level AUROC difference on the full fixed cohort.
    full_pos = np.arange(n_positive)
    full_neg = np.arange(n_negative)
    fit_deltas = []
    for repeat in repeats:
        arrays = per_fit[int(repeat)]["arrays"]
        fit_deltas.append(
            auc_for(arrays, modes[0], full_pos, full_neg)
            - auc_for(arrays, modes[1], full_pos, full_neg)
        )
    estimate = float(np.mean(fit_deltas))

    # Two-level bootstrap: resample detector fits and source identities as
    # paired clusters. The same identity resample is used for benign and stego
    # examples because each evaluation host contributes both versions.
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled_repeats = rng.choice(repeats, size=len(repeats), replace=True)
        sampled_identities = rng.integers(0, n_positive, size=n_positive)
        deltas = []
        for repeat in sampled_repeats:
            arrays = per_fit[int(repeat)]["arrays"]
            delta = (
                auc_for(arrays, modes[0], sampled_identities, sampled_identities)
                - auc_for(arrays, modes[1], sampled_identities, sampled_identities)
            )
            deltas.append(delta)
        boot[b] = float(np.mean(deltas))
    low, high = np.quantile(boot, [0.025, 0.975])
    return estimate, float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument(
        "--prespecified-only",
        action="store_true",
        help="Bootstrap only the two primary and one secondary prespecified contrasts",
    )
    args = parser.parse_args()
    if args.n_bootstrap < 200:
        parser.error("Use at least 200 bootstrap replicates")

    run_dir = args.run_dir.expanduser().resolve(strict=True)
    scores_path = run_dir / "scores_per_identity.csv.gz"
    if not scores_path.is_file():
        raise FileNotFoundError(f"Missing {scores_path}; complete the runner first")
    config_path = run_dir / "run_config.json"
    completion_path = run_dir / "RUN_COMPLETE.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {config_path}")
    if not completion_path.is_file():
        raise FileNotFoundError(
            f"Missing {completion_path}; the runner did not certify a complete fit matrix"
        )
    config = json.loads(config_path.read_text())
    completion = json.loads(completion_path.read_text())
    if completion.get("complete") is not True:
        raise ValueError("RUN_COMPLETE.json does not certify a complete run")
    if completion.get("run_config_sha256") != file_sha256(config_path):
        raise ValueError("RUN_COMPLETE config hash mismatch")
    if completion.get("scores_per_identity_sha256") != file_sha256(scores_path):
        raise ValueError("RUN_COMPLETE per-identity score hash mismatch")
    metrics_path = run_dir / "metrics_per_fit.csv"
    manifest_path = run_dir / "payload_manifest.csv"
    for path, key in (
        (metrics_path, "metrics_per_fit_sha256"),
        (manifest_path, "payload_manifest_sha256"),
    ):
        if not path.is_file() or completion.get(key) != file_sha256(path):
            raise ValueError(f"RUN_COMPLETE artifact hash mismatch: {path.name}")
    expected_fit_count = (
        len(config["x_anchors"]) * int(config["n_repeats"]) * len(config["train_modes"])
    )
    if completion.get("n_completed_fits") != expected_fit_count or (
        completion.get("n_expected_fits") != expected_fit_count
    ):
        raise ValueError("RUN_COMPLETE fit count does not match run_config")
    scores = pd.read_csv(scores_path)
    required = {
        "train_mode", "eval_mode", "x_anchor", "repeat", "method",
        "row_index", "label", "score_margin",
    }
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Missing score columns: {sorted(missing)}")
    if not np.isfinite(scores["score_margin"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite score margins")

    expected_fits = {
        (int(x), int(repeat), str(train_mode))
        for x in config["x_anchors"]
        for repeat in range(int(config["n_repeats"]))
        for train_mode in config["train_modes"]
    }
    actual_fits = {
        (int(x), int(repeat), str(train_mode))
        for x, repeat, train_mode in scores[
            ["x_anchor", "repeat", "train_mode"]
        ].drop_duplicates().itertuples(index=False, name=None)
    }
    if actual_fits != expected_fits:
        missing_fits = sorted(expected_fits - actual_fits)
        unexpected_fits = sorted(actual_fits - expected_fits)
        raise ValueError(
            f"Incomplete/unexpected fit set; missing={missing_fits[:10]}, "
            f"unexpected={unexpected_fits[:10]}"
        )
    expected_eval_modes = set(config["eval_modes"])
    for key, frame in scores.groupby(["x_anchor", "repeat", "train_mode"]):
        present_modes = set(frame["eval_mode"].unique())
        if present_modes != expected_eval_modes:
            raise ValueError(
                f"Fit {key} has eval modes {sorted(present_modes)}; "
                f"expected {sorted(expected_eval_modes)}"
            )
        if set(frame["method"].unique()) != {"centroid", "nn"}:
            raise ValueError(f"Fit {key} does not contain centroid and 1-NN")
    if set(scores["label"].unique()) != {0, 1}:
        raise ValueError("Expected both benign and stego evaluation classes")
    for key, frame in scores.groupby(
        ["x_anchor", "repeat", "train_mode", "eval_mode", "method"]
    ):
        negative = frame[frame["label"] == 0]["row_index"]
        positive = frame[frame["label"] == 1]["row_index"]
        if len(negative) != 300 or len(positive) != 300:
            raise ValueError(f"Unexpected evaluation class counts for {key}")
        if negative.duplicated().any() or positive.duplicated().any():
            raise ValueError(f"Duplicate source identity in evaluation scores for {key}")
        if set(negative) != set(positive):
            raise ValueError(f"Benign/stego evaluation identities are not paired for {key}")

    summary = (
        scores.groupby(["x_anchor", "train_mode", "eval_mode", "method"])
        .apply(lambda frame: pd.Series({
            "n_fit_repeats": frame["repeat"].nunique(),
            "pooled_auroc": float(roc_auc_score(frame["label"], frame["score_margin"])),
            "mean_per_fit_auroc": float(np.mean([
                roc_auc_score(g["label"], g["score_margin"])
                for _, g in frame.groupby("repeat")
            ])),
            "sd_per_fit_auroc": float(np.std([
                roc_auc_score(g["label"], g["score_margin"])
                for _, g in frame.groupby("repeat")
            ], ddof=1)),
        }), include_groups=False)
        .reset_index()
    )
    summary.to_csv(run_dir / "summary_auroc.csv", index=False)

    contrasts = []
    top_groups = scores.groupby(["x_anchor", "train_mode", "method"])
    for (x, train_mode, method), group in top_groups:
        available_modes = set(group["eval_mode"].unique())
        for contrast_name, mode_pair in EVAL_PAIRS.items():
            if args.prespecified_only and (
                int(x), str(train_mode), str(method), contrast_name
            ) not in PRESPECIFIED_CONTRASTS:
                continue
            if not set(mode_pair).issubset(available_modes):
                continue
            per_fit = {}
            for repeat, fit_group in group.groupby("repeat"):
                arrays, pos_ids, neg_ids = build_fit_arrays(fit_group, mode_pair)
                per_fit[int(repeat)] = {
                    "arrays": arrays,
                    "positive_ids": pos_ids,
                    "negative_ids": neg_ids,
                }
            estimate, low, high = paired_bootstrap(
                per_fit, mode_pair,
                n_boot=args.n_bootstrap,
                seed=args.seed + int(x) * 100000 + len(contrasts),
            )
            contrasts.append({
                "x_anchor": int(x),
                "train_mode": train_mode,
                "method": method,
                "contrast": contrast_name,
                "left_eval_mode": mode_pair[0],
                "right_eval_mode": mode_pair[1],
                "delta_auroc_left_minus_right": estimate,
                "bootstrap_95ci_low": low,
                "bootstrap_95ci_high": high,
                "n_fit_repeats": len(per_fit),
                "n_positive_identities": len(next(iter(per_fit.values()))["positive_ids"]),
                "n_negative_identities": len(next(iter(per_fit.values()))["negative_ids"]),
                "bootstrap_replicates": args.n_bootstrap,
                "bootstrap": "two-level resample of fit repeats and paired source-identity clusters",
            })
    if not contrasts:
        raise ValueError("No complete paired contrasts found")
    pd.DataFrame(contrasts).to_csv(run_dir / "paired_contrasts_bootstrap.csv", index=False)
    print(f"Wrote {run_dir / 'summary_auroc.csv'}")
    print(f"Wrote {run_dir / 'paired_contrasts_bootstrap.csv'}")


if __name__ == "__main__":
    main()
