#!/usr/bin/env python3
"""E2 confirmatory-development experiment using TRAIN identities only.

Two Model X-Ray Siamese detectors are trained separately: one on canonical
X-LSB (X=23), the other on project spread-spectrum at per-checkpoint matched
relative-L2 distortion. Both use the same deterministic 16-bit message.
Each detector is calibrated on disjoint TRAIN identities, then evaluated on
exactly the same held-out TRAIN identities under X-LSB, matched-L2 spread,
and two fixed-alpha spread conditions. Existing VAL/TEST weight vectors are
never indexed. This is an internal TRAIN-only experiment, not a blind external
holdout.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
UPSTREAM = ROOT / "external" / "ModelXRay"
for path in (SCRIPTS, UPSTREAM):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_e1_final_v2 as e1
import e2_synthetic_spread as spread
import e2_intensity_train_audit as audit

EXPECTED = {
    "e1": "a75aa3d844bb695a6d6155fe808394025b04c480d74d1e1b856eec5ca6f9c037",
    "spread": "70d9e0c02fd26dffc7d69f3fbbdb70cd3219844200c625891797eb13ee544edd",
    "weights": "5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad",
    "splits": "3f4236bf2b3e7a91e11dd67037c5dc3262382fd8c77ce333b49f30d6e4b93a6f",
    "upstream": "a880e332f556fc71faf8d3753931005d5d019339",
}
BITS = 16
X = 23
N_REPETITIONS = (2864 * X) // BITS
IMSIZE = 100
MODE = "ub"
TRAIN_FAMILIES = ("XLSB", "SPREAD_MATCHED")
EVAL_FAMILIES = ("XLSB", "SPREAD_MATCHED", "SPREAD_A024", "SPREAD_A016")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def image_rep(weights: np.ndarray) -> np.ndarray:
    from model_xray.data.attack_pipeline import img_pp_xlsb_attack
    out = np.asarray(
        img_pp_xlsb_attack(
            np.asarray(weights, dtype=np.float32).copy(),
            imsize=IMSIZE, x=0, payload_filepath=None,
        ),
        dtype=np.float32,
    )
    if out.shape != (len(weights), IMSIZE, IMSIZE) or not np.isfinite(out).all():
        raise RuntimeError(f"Invalid GF representation: {out.shape}")
    return out


def make_pairs(weights: np.ndarray, ids: np.ndarray, *, family: str, repeat: int):
    """Return [covers; stegos], labels, IDs and per-checkpoint provenance."""
    from model_xray.procedures.embedding_procs import x_lsb_extract
    from model_xray.configs.models import XLSBExtractConfig

    ids = np.asarray(ids, dtype=np.int64)
    base = np.asarray(weights[ids], dtype=np.float32).copy()
    if base.shape != (len(ids), 2864) or not np.isfinite(base).all():
        raise RuntimeError(f"Bad source weights for {family}: {base.shape}")
    covers = image_rep(base)
    modified: list[np.ndarray] = []
    rows: list[dict] = []

    for row_index, original in zip(ids, base):
        rid = int(row_index)
        bits = spread.synthetic_message(
            n_bits=BITS, master_seed=42, repeat=repeat, row_index=rid
        )
        message = np.packbits(bits, bitorder="big").tobytes()
        xlsb = audit.capture_canonical_lsb(original, message)
        xlsb_stats = audit.metrics(original, xlsb)
        alpha_matched = float(xlsb_stats["relative_l2"])

        extracted = x_lsb_extract(
            xlsb, XLSBExtractConfig(x=X, fill=True, msb=False)
        )
        xlsb_ok = extracted == message * N_REPETITIONS
        if len(extracted) != 8234 or not xlsb_ok:
            raise RuntimeError(f"X-LSB payload recovery failed for TRAIN row {rid}")

        if family == "XLSB":
            encoded = xlsb
            ber = 0.0
            alpha_used = alpha_matched
        else:
            if family == "SPREAD_MATCHED":
                alpha_used = alpha_matched
            elif family == "SPREAD_A024":
                alpha_used = 0.24
            elif family == "SPREAD_A016":
                alpha_used = 0.16
            else:
                raise ValueError(f"Unknown family: {family}")
            encoded = spread.embed_inert_bits(
                original, bits, alpha=alpha_used,
                master_seed=42, repeat=repeat, row_index=rid,
            )
            decoded = spread.decode_inert_bits(
                encoded, n_bits=BITS, master_seed=42,
                repeat=repeat, row_index=rid,
            )
            ber = float(np.mean(bits != decoded))

        stats = audit.metrics(original, encoded)
        if family == "SPREAD_MATCHED" and abs(stats["relative_l2"] - alpha_matched) > 1e-5:
            raise RuntimeError(f"Matched-L2 tolerance failed for row {rid}")
        modified.append(encoded)
        rows.append({
            "row_index": rid,
            "family": family,
            "repeat": int(repeat),
            "message_bits": BITS,
            "message_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
            "xlsb_slots": 2864 * X,
            "xlsb_repetitions": N_REPETITIONS,
            "xlsb_relative_l2": alpha_matched,
            "actual_relative_l2": float(stats["relative_l2"]),
            "absolute_l2_gap_vs_xlsb": abs(float(stats["relative_l2"]) - alpha_matched),
            "spread_alpha": alpha_used if family != "XLSB" else None,
            "spread_ber": ber if family != "XLSB" else None,
            "spread_exact_recovery": int(ber == 0.0) if family != "XLSB" else None,
            "xlsb_exact_recovery": int(xlsb_ok),
            "changed_fraction": float(stats["changed_fraction"]),
            "max_abs_delta": float(stats["max_abs_delta"]),
        })

    stegos = image_rep(np.stack(modified, axis=0))
    if not np.array_equal(covers, image_rep(base)):
        raise RuntimeError("Non-deterministic benign cover representation")
    images = np.concatenate((covers, stegos), axis=0)
    labels = np.concatenate((np.zeros(len(ids), dtype=np.int64), np.ones(len(ids), dtype=np.int64)))
    source_rows = np.concatenate((ids, ids))
    return images, labels, source_rows, rows


def paired_concordance(scores: np.ndarray, n_ids: int) -> float:
    benign = scores[:n_ids]
    stego = scores[n_ids:]
    d = stego - benign
    return float(np.mean((d > 0).astype(float) + 0.5 * (d == 0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, default=Path.home() / "mlsec-local/datasets/ghrp_zoos/d1_uniform_real/weights.npy")
    ap.add_argument("--split-dir", type=Path, default=ROOT / "manifests/e1_uniform_v1")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()
    if not 1 <= args.repeats <= 10:
        ap.error("--repeats must be between 1 and 10")

    weights_path = args.weights.expanduser().resolve(strict=True)
    split_dir = args.split_dir.expanduser().resolve(strict=True)
    out = args.out_dir.expanduser().resolve()
    if out.exists():
        raise RuntimeError(f"Output already exists; choose a fresh path: {out}")

    for rel, expected in (("scripts/run_e1_final_v2.py", EXPECTED["e1"]),
                          ("scripts/e2_synthetic_spread.py", EXPECTED["spread"])):
        actual = sha256(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"Source SHA mismatch: {rel}: {actual}")
    if sha256(weights_path) != EXPECTED["weights"]:
        raise RuntimeError("Weights SHA mismatch")
    if sha256(split_dir / "splits.csv") != EXPECTED["splits"]:
        raise RuntimeError("Split SHA mismatch")
    upstream = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if upstream != EXPECTED["upstream"]:
        raise RuntimeError(f"Unexpected ModelXRay commit: {upstream}")
    if os.environ.get("MODELXRAY_PAYLOAD_FILE"):
        raise RuntimeError("Unset MODELXRAY_PAYLOAD_FILE; only inert 16-bit payloads are allowed")

    protocol = json.loads((split_dir / "protocol.json").read_text())
    splits = e1.split_ids(split_dir / "splits.csv", protocol, weights_path)
    w = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if w.shape != (1000, 2864) or w.dtype != np.float32:
        raise RuntimeError(f"Unexpected weights array: {w.shape}/{w.dtype}")

    # Strictly partition the 600 TRAIN identities; no VAL/TEST vectors are indexed.
    train_pool = splits["train"]["row_index"].to_numpy(dtype=np.int64)
    train_identity_manifest = splits["train"].set_index("row_index")
    if len(train_pool) != 600:
        raise RuntimeError(f"Expected 600 TRAIN identities, got {len(train_pool)}")
    rng = np.random.Generator(np.random.PCG64(args.seed))
    perm = rng.permutation(train_pool)
    support_pool = np.sort(perm[:200])
    calibration_ids = np.sort(perm[200:300])
    evaluation_ids = np.sort(perm[300:])
    if len(evaluation_ids) != 300 or len(calibration_ids) != 100:
        raise RuntimeError("Internal TRAIN partition cardinality failure")

    out.mkdir(parents=True, exist_ok=False)
    config = {
        "scope": "internal TRAIN-only E2 matched-L2 detector experiment; not external confirmation",
        "seed": args.seed, "repeats": args.repeats,
        "weights_sha256": sha256(weights_path),
        "splits_sha256": sha256(split_dir / "splits.csv"),
        "e1_sha256": sha256(ROOT / "scripts/run_e1_final_v2.py"),
        "spread_sha256": sha256(ROOT / "scripts/e2_synthetic_spread.py"),
        "audit_sha256": sha256(ROOT / "scripts/e2_intensity_train_audit.py"),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "upstream_commit": upstream,
        "training_support_pool": support_pool.tolist(),
        "calibration_train_ids": calibration_ids.tolist(),
        "evaluation_train_ids": evaluation_ids.tolist(),
        "n_support_identities_per_fit": 3,
        "n_calibration_identities": 100,
        "n_evaluation_identities": 300,
        "train_families": list(TRAIN_FAMILIES),
        "evaluation_families": list(EVAL_FAMILIES),
        "message_bits": BITS, "xlsb_x": X,
        "xlsb_slots_per_model": 2864 * X,
        "xlsb_repetitions_of_16bit_message": N_REPETITIONS,
        "primary_comparison": "SPREAD_MATCHED minus XLSB AUROC at per-checkpoint matched relative L2",
        "preexisting_validation_or_test_vectors_indexed": False,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    # Import the training backend only after all no-TEST preflight checks pass.
    import tensorflow as tf
    from model_xray.fsl.train import train_fsl

    fit_metrics: list[dict] = []
    score_rows: list[dict] = []
    coding_rows: list[dict] = []
    for rep in range(args.repeats):
        support_ids = np.sort(np.random.Generator(np.random.PCG64(args.seed + rep)).choice(
            support_pool, size=3, replace=False
        ))
        if set(support_ids) & (set(calibration_ids) | set(evaluation_ids)):
            raise RuntimeError("Identity leakage in internal TRAIN partition")

        # Shared evaluation representations are created once and used by both detectors.
        eval_sets = {}
        reference_covers = None
        for family in EVAL_FAMILIES:
            xev, yev, rev, meta = make_pairs(w, evaluation_ids, family=family, repeat=rep)
            if reference_covers is None:
                reference_covers = xev[:len(evaluation_ids)].copy()
            elif not np.array_equal(reference_covers, xev[:len(evaluation_ids)]):
                raise RuntimeError("Benign covers differ across evaluation attack families")
            eval_sets[family] = (xev, yev, rev)
            coding_rows.extend(meta)

        for train_family in TRAIN_FAMILIES:
            fit_seed = args.seed + rep * 1000 + (0 if train_family == "XLSB" else 500)
            random.seed(fit_seed)
            np.random.seed(fit_seed)
            tf.keras.utils.set_random_seed(fit_seed)
            xtr, ytr, _, train_meta = make_pairs(w, support_ids, family=train_family, repeat=rep)
            xcal, ycal, cal_rows, cal_meta = make_pairs(w, calibration_ids, family=train_family, repeat=rep)
            coding_rows.extend(train_meta)
            coding_rows.extend(cal_meta)
            model = None
            started = time.monotonic()
            try:
                model = train_fsl(
                    xtr, ytr, model_arch="osl_siamese_cnn", imsize=IMSIZE, mode=MODE
                )
                cal_outputs = e1.margins_and_reference_preds(model, xcal)
                thresholds = {
                    method: e1.validation_threshold(ycal, pair[0])
                    for method, pair in cal_outputs.items()
                }
                del cal_outputs, xtr, ytr, xcal, ycal, cal_rows

                benign_reference: dict[str, np.ndarray] = {}
                benign_fpr_reference: dict[str, float] = {}
                for eval_family in EVAL_FAMILIES:
                    xev, yev, rev = eval_sets[eval_family]
                    outputs = e1.margins_and_reference_preds(model, xev)
                    for method, (scores, _) in outputs.items():
                        threshold = float(thresholds[method])
                        n_eval = len(evaluation_ids)
                        benign_scores_for_control = np.asarray(scores[:n_eval], dtype=float)
                        benign_fpr = float(np.mean(benign_scores_for_control > threshold))
                        if method not in benign_reference:
                            benign_reference[method] = benign_scores_for_control.copy()
                            benign_fpr_reference[method] = benign_fpr
                            benign_gap = 0.0
                        else:
                            benign_gap = float(np.max(np.abs(
                                benign_reference[method] - benign_scores_for_control
                            )))
                            if benign_gap > 1e-6 or abs(benign_fpr - benign_fpr_reference[method]) > 1e-12:
                                raise RuntimeError(
                                    f"Prospective E3 negative control failed: benign scores/FPR differ "
                                    f"for {train_family}/{method}/{eval_family}: {benign_gap}"
                                )
                        metrics = e1.calc_metrics(yev, scores, threshold)
                        fit_metrics.append({
                            "repeat": rep, "fit_seed": fit_seed,
                            "detector_train_family": train_family,
                            "evaluation_family": eval_family,
                            "method": method,
                            "threshold_source": train_family + "_calibration_train_ids",
                            "validation_threshold": threshold,
                            "paired_concordance": paired_concordance(scores, len(evaluation_ids)),
                            "benign_score_max_abs_diff_vs_first_condition": benign_gap,
                            "benign_fpr_control": benign_fpr,
                            "metadata_only_majority_accuracy": 0.5,
                            **metrics,
                        })
                        n = len(evaluation_ids)
                        benign_scores = np.asarray(scores[:n], dtype=float)
                        stego_scores = np.asarray(scores[n:], dtype=float)
                        for j, rid in enumerate(evaluation_ids):
                            identity = train_identity_manifest.loc[int(rid)]
                            score_rows.append({
                                "repeat": rep, "fit_seed": fit_seed,
                                "detector_train_family": train_family,
                                "evaluation_family": eval_family,
                                "method": method, "row_index": int(rid),
                                "model_id": str(identity["model_id"]),
                                "checkpoint_sha256": str(identity["checkpoint_sha256"]),
                                "score_benign": float(benign_scores[j]),
                                "score_modified": float(stego_scores[j]),
                                "paired_score_delta": float(stego_scores[j] - benign_scores[j]),
                                "prediction_benign": int(benign_scores[j] > threshold),
                                "prediction_modified": int(stego_scores[j] > threshold),
                                "threshold": threshold,
                            })
                    del outputs
            finally:
                del model
                tf.keras.backend.clear_session()
                gc.collect()
            print(
                f"repeat={rep:02d} detector={train_family} done "
                f"elapsed={time.monotonic()-started:.1f}s", flush=True
            )
        del eval_sets

        # Incremental checkpoints: a completed repeat is durable before moving on.
        pd.DataFrame(fit_metrics).to_csv(out / "metrics_per_fit.csv", index=False)
        pd.DataFrame(score_rows).to_csv(out / "paired_scores_per_identity.csv", index=False)
        pd.DataFrame(coding_rows).to_csv(out / "coding_and_distortion_audit.csv", index=False)

    metrics_df = pd.DataFrame(fit_metrics)
    summary = metrics_df.groupby(
        ["detector_train_family", "evaluation_family", "method"], as_index=False
    ).agg(
        n_fits=("auroc", "size"), auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", "std"), auprc_mean=("auprc", "mean"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        paired_concordance_mean=("paired_concordance", "mean"),
        fpr_mean=("fpr", "mean"), fnr_mean=("recall", lambda x: float(1.0 - x.mean())),
    )
    summary.to_csv(out / "summary.csv", index=False)

    primary = metrics_df[metrics_df["evaluation_family"].isin(["XLSB", "SPREAD_MATCHED"])]
    primary = primary.pivot_table(
        index=["repeat", "detector_train_family", "method"],
        columns="evaluation_family", values="auroc", aggfunc="first"
    ).reset_index()
    primary["delta_auroc_spread_matched_minus_xlsb"] = primary["SPREAD_MATCHED"] - primary["XLSB"]
    primary.to_csv(out / "primary_paired_auroc_deltas.csv", index=False)

    # Two-level paired bootstrap: resample checkpoint identities (keeping each
    # benign/stego pair together) and fit repeats. The same sampled IDs are used
    # for X-LSB and matched-L2 spread within every bootstrap replicate.
    score_df = pd.DataFrame(score_rows)
    boot_rng = np.random.Generator(np.random.PCG64(args.seed + 991))
    boot_records: list[dict] = []
    n_boot = 1000
    eval_ids_list = evaluation_ids.astype(int).tolist()
    for detector_family in TRAIN_FAMILIES:
        for method in ("centroid", "nn"):
            fit_data = {}
            for rep in range(args.repeats):
                xlsb_g = score_df[(score_df["repeat"] == rep) &
                                  (score_df["detector_train_family"] == detector_family) &
                                  (score_df["evaluation_family"] == "XLSB") &
                                  (score_df["method"] == method)].set_index("row_index").loc[eval_ids_list]
                spread_g = score_df[(score_df["repeat"] == rep) &
                                    (score_df["detector_train_family"] == detector_family) &
                                    (score_df["evaluation_family"] == "SPREAD_MATCHED") &
                                    (score_df["method"] == method)].set_index("row_index").loc[eval_ids_list]
                fit_data[rep] = (
                    xlsb_g.score_benign.to_numpy(dtype=float),
                    xlsb_g.score_modified.to_numpy(dtype=float),
                    spread_g.score_benign.to_numpy(dtype=float),
                    spread_g.score_modified.to_numpy(dtype=float),
                )
            point = float(np.mean([
                roc_auc_score(
                    np.r_[np.zeros(len(eval_ids_list)), np.ones(len(eval_ids_list))],
                    np.r_[fit_data[r][2], fit_data[r][3]],
                ) - roc_auc_score(
                    np.r_[np.zeros(len(eval_ids_list)), np.ones(len(eval_ids_list))],
                    np.r_[fit_data[r][0], fit_data[r][1]],
                ) for r in fit_data
            ]))
            boot_deltas = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                sampled_ids = boot_rng.integers(0, len(eval_ids_list), size=len(eval_ids_list))
                sampled_reps = boot_rng.choice(list(fit_data), size=len(fit_data), replace=True)
                deltas = []
                for r in sampled_reps:
                    xb, xs, sb, ss = fit_data[int(r)]
                    yb = np.r_[np.zeros(len(sampled_ids)), np.ones(len(sampled_ids))]
                    auc_x = roc_auc_score(yb, np.r_[xb[sampled_ids], xs[sampled_ids]])
                    auc_s = roc_auc_score(yb, np.r_[sb[sampled_ids], ss[sampled_ids]])
                    deltas.append(auc_s - auc_x)
                boot_deltas[b] = float(np.mean(deltas))
            boot_records.append({
                "detector_train_family": detector_family, "method": method,
                "comparison": "SPREAD_MATCHED_minus_XLSB",
                "mean_delta_auroc": point,
                "bootstrap_ci95_low": float(np.quantile(boot_deltas, 0.025)),
                "bootstrap_ci95_high": float(np.quantile(boot_deltas, 0.975)),
                "bootstrap_replicates": n_boot,
                "cluster_unit": "source checkpoint identity; paired benign/stego rows",
                "fit_resampling": "repeat-level bootstrap",
            })
    pd.DataFrame(boot_records).to_csv(out / "primary_paired_auroc_bootstrap_ci.csv", index=False)

    sums = []
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{sha256(p)}  {p.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    print("\nSUMMARY\n", summary.to_string(index=False), flush=True)
    print("\nPRIMARY PAIRED DELTAS\n", primary.to_string(index=False), flush=True)
    print("TRAIN-only outputs:", out, flush=True)
    print("No old VALIDATION/TEST weight vectors were indexed.", flush=True)


if __name__ == "__main__":
    main()
