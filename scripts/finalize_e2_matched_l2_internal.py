#!/usr/bin/env python3
"""Finalize already-completed E2 TRAIN-only fits without retraining."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TRAIN_FAMILIES = ("XLSB", "SPREAD_MATCHED")
EVAL_FAMILIES = ("XLSB", "SPREAD_MATCHED", "SPREAD_A024", "SPREAD_A016")
METHODS = ("centroid", "nn")

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    out = a.out_dir.expanduser().resolve(strict=True)
    cfg = json.loads((out / "run_config.json").read_text())
    metrics_path = out / "metrics_per_fit.csv"
    scores_path = out / "paired_scores_per_identity.csv"
    coding_path = out / "coding_and_distortion_audit.csv"
    for f in (metrics_path, scores_path, coding_path):
        if not f.is_file() or f.stat().st_size == 0:
            raise RuntimeError(f"Missing/empty completed-run artifact: {f}")
    ids = [int(x) for x in cfg["evaluation_train_ids"]]
    repeats = int(cfg["repeats"])
    seed = int(cfg["seed"])
    if len(ids) != 300 or len(set(ids)) != 300 or repeats < 1:
        raise RuntimeError("Invalid run_config: expected 300 distinct TRAIN evaluation IDs")
    m = pd.read_csv(metrics_path)
    s = pd.read_csv(scores_path, dtype={"model_id": str, "checkpoint_sha256": str})
    required_m = {"repeat", "detector_train_family", "evaluation_family", "method", "auroc", "auprc", "balanced_accuracy", "recall", "fpr", "paired_concordance"}
    required_s = {"repeat", "detector_train_family", "evaluation_family", "method", "row_index", "score_benign", "score_modified"}
    if not required_m.issubset(m.columns) or not required_s.issubset(s.columns):
        raise RuntimeError("Saved metrics/scores schema is incomplete")
    expected_metric_rows = repeats * len(TRAIN_FAMILIES) * len(EVAL_FAMILIES) * len(METHODS)
    if len(m) != expected_metric_rows:
        raise RuntimeError(f"Incomplete metric rows: {len(m)} != {expected_metric_rows}; no retraining attempted")
    expected_score_rows = repeats * len(TRAIN_FAMILIES) * len(EVAL_FAMILIES) * len(METHODS) * len(ids)
    if len(s) != expected_score_rows:
        raise RuntimeError(f"Incomplete paired-score rows: {len(s)} != {expected_score_rows}")
    for rep in range(repeats):
        mr = m[m.repeat == rep]
        if len(mr) != 16:
            raise RuntimeError(f"Repeat {rep} has {len(mr)} metric rows, expected 16")
        for tf in TRAIN_FAMILIES:
            for ef in EVAL_FAMILIES:
                for method in METHODS:
                    g = s[(s.repeat == rep) & (s.detector_train_family == tf) & (s.evaluation_family == ef) & (s.method == method)]
                    if len(g) != len(ids) or set(g.row_index.astype(int)) != set(ids) or g.row_index.duplicated().any():
                        raise RuntimeError(f"Incomplete/duplicated identity scores: repeat={rep}, {tf}, {ef}, {method}")
                    if not np.isfinite(g[["score_benign", "score_modified"]].to_numpy(dtype=float)).all():
                        raise RuntimeError("Non-finite saved score")
    summary = m.groupby(["detector_train_family", "evaluation_family", "method"], as_index=False).agg(
        n_fits=("auroc", "size"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        auprc_mean=("auprc", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"),
        paired_concordance_mean=("paired_concordance", "mean"), fpr_mean=("fpr", "mean"),
        fnr_mean=("recall", lambda x: float(1.0 - x.mean())))
    summary.to_csv(out / "summary.csv", index=False)
    primary = m[m.evaluation_family.isin(["XLSB", "SPREAD_MATCHED"])].pivot_table(
        index=["repeat", "detector_train_family", "method"], columns="evaluation_family", values="auroc", aggfunc="first").reset_index()
    if not {"XLSB", "SPREAD_MATCHED"}.issubset(primary.columns):
        raise RuntimeError("Primary matched-L2 AUROC conditions are incomplete")
    primary["delta_auroc_spread_matched_minus_xlsb"] = primary["SPREAD_MATCHED"] - primary["XLSB"]
    primary.to_csv(out / "primary_paired_auroc_deltas.csv", index=False)
    rng = np.random.Generator(np.random.PCG64(seed + 991))
    boot_records = []
    y_base = np.r_[np.zeros(len(ids), dtype=int), np.ones(len(ids), dtype=int)]
    id_order = list(ids)
    for tf in TRAIN_FAMILIES:
        for method in METHODS:
            per_rep = {}
            for rep in range(repeats):
                pieces = []
                for ef in ("XLSB", "SPREAD_MATCHED"):
                    g = s[(s.repeat == rep) & (s.detector_train_family == tf) & (s.evaluation_family == ef) & (s.method == method)].set_index("row_index").loc[id_order]
                    pieces.append((g.score_benign.to_numpy(float), g.score_modified.to_numpy(float)))
                per_rep[rep] = pieces
            point = float(np.mean([
                roc_auc_score(y_base, np.r_[per_rep[r][1][0], per_rep[r][1][1]]) -
                roc_auc_score(y_base, np.r_[per_rep[r][0][0], per_rep[r][0][1]])
                for r in per_rep
            ]))
            boot = np.empty(a.bootstrap, dtype=float)
            reps_available = list(per_rep)
            for b in range(a.bootstrap):
                sampled = rng.integers(0, len(ids), size=len(ids))
                sampled_reps = rng.choice(reps_available, size=len(reps_available), replace=True)
                ds = []
                y = np.r_[np.zeros(len(sampled), dtype=int), np.ones(len(sampled), dtype=int)]
                for rep in sampled_reps:
                    (xb, xs), (sb, ss) = per_rep[int(rep)]
                    ax = roc_auc_score(y, np.r_[xb[sampled], xs[sampled]])
                    az = roc_auc_score(y, np.r_[sb[sampled], ss[sampled]])
                    ds.append(az - ax)
                boot[b] = float(np.mean(ds))
            boot_records.append({
                "detector_train_family": tf, "method": method,
                "comparison": "SPREAD_MATCHED_minus_XLSB", "mean_delta_auroc": point,
                "bootstrap_ci95_low": float(np.quantile(boot, .025)),
                "bootstrap_ci95_high": float(np.quantile(boot, .975)),
                "bootstrap_replicates": a.bootstrap, "n_fit_repeats": repeats,
                "cluster_unit": "source checkpoint identity; paired benign/stego scores",
                "fit_resampling": "repeat-level bootstrap",
                "warning": "With one fit repeat, CI reflects identity sampling only, not fit-to-fit variability." if repeats == 1 else ""
            })
    pd.DataFrame(boot_records).to_csv(out / "primary_paired_auroc_bootstrap_ci.csv", index=False)
    sums = []
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS":
            sums.append(f"{sha256(f)}  {f.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("FINALIZATION OK — nessun retraining eseguito")
    print("SUMMARY\n", summary.to_string(index=False))
    print("PRIMARY PAIRED DELTAS\n", primary.to_string(index=False))
    print("Output:", out)

if __name__ == "__main__":
    main()
