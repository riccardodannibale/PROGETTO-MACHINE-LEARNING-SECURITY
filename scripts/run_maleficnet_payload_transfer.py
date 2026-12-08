#!/usr/bin/env python3
"""Compare payload-policy-trained Model X-Ray detectors on MaleficNet host pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
UPSTREAM = ROOT / "external" / "ModelXRay"
for entry in (str(SCRIPTS), str(UPSTREAM)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import run_e1_payload_correlation as pc
from run_modelxray_on_maleficnet_pair import (
    continuous_distance_margins,
    load_float32_state_dict,
    maleficnet_gf_image,
)

EXPECTED_UPSTREAM = "a880e332f556fc71faf8d3753931005d5d019339"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_local_path(value: str, manifest_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_dir / path
    return path.resolve(strict=True)


def load_pair_manifest(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path, dtype=str).fillna("")
    required = {
        "pair_id", "host_id", "architecture",
        "benign_checkpoint", "maleficnet_checkpoint",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Pair manifest missing columns: {sorted(missing)}")
    if len(frame) < 1:
        raise ValueError("Pair manifest is empty")
    for col in ("pair_id", "host_id", "architecture",
                "benign_checkpoint", "maleficnet_checkpoint"):
        if (frame[col].str.strip() == "").any():
            raise ValueError(f"Pair manifest has blank {col}")
    if frame["pair_id"].duplicated().any():
        raise ValueError("pair_id must be unique")
    if frame["benign_checkpoint"].eq(frame["maleficnet_checkpoint"]).any():
        raise ValueError("Benign and MaleficNet paths must differ")
    # Multiple attacks on one host are permitted as repeated payload variants,
    # but every host must refer to exactly one benign source and one architecture.
    if (frame.groupby("host_id")["benign_checkpoint"].nunique() > 1).any():
        raise ValueError("Each host_id must refer to one benign checkpoint")
    if (frame.groupby("host_id")["architecture"].nunique() > 1).any():
        raise ValueError("Each host_id must refer to one architecture")
    manifest_dir = path.parent
    frame["benign_path"] = [
        str(resolve_local_path(v, manifest_dir)) for v in frame["benign_checkpoint"]
    ]
    frame["maleficnet_path"] = [
        str(resolve_local_path(v, manifest_dir)) for v in frame["maleficnet_checkpoint"]
    ]
    return frame, {
        "path": str(path),
        "sha256": sha256_file(path),
        "n_pairs": int(len(frame)),
        "n_unique_hosts": int(frame["host_id"].nunique()),
        "architectures": sorted(frame["architecture"].unique().tolist()),
    }


def load_target_pairs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    vector_cache: dict[str, tuple[np.ndarray, str, str]] = {}
    image_cache: dict[str, np.ndarray] = {}
    rows = []
    benign_images = []
    maleficnet_images = []

    for row in frame.itertuples(index=False):
        for kind, path in (("benign", row.benign_path), ("maleficnet", row.maleficnet_path)):
            if path not in vector_cache:
                vector, layout_hash = load_float32_state_dict(Path(path))
                vector_cache[path] = (vector, layout_hash, sha256_file(Path(path)))
            if path not in image_cache:
                image_cache[path] = maleficnet_gf_image(vector_cache[path][0], fsl_size=100)

        benign_vector, benign_layout, benign_hash = vector_cache[row.benign_path]
        mal_vector, mal_layout, mal_hash = vector_cache[row.maleficnet_path]
        if benign_layout != mal_layout:
            raise ValueError(
                f"Pair {row.pair_id} has different ordered float32 tensor layouts"
            )
        if benign_vector.shape != mal_vector.shape:
            raise ValueError(f"Pair {row.pair_id} has different flattened vector shapes")

        benign_images.append(image_cache[row.benign_path])
        maleficnet_images.append(image_cache[row.maleficnet_path])
        rows.append({
            "pair_id": row.pair_id,
            "host_id": row.host_id,
            "architecture": row.architecture,
            "benign_checkpoint_sha256": benign_hash,
            "maleficnet_checkpoint_sha256": mal_hash,
            "ordered_float32_layout_sha256": benign_layout,
            "n_float32_parameters": int(benign_vector.size),
        })

    benign_arr = np.stack(benign_images).astype(np.float32, copy=False)
    mal_arr = np.stack(maleficnet_images).astype(np.float32, copy=False)
    if benign_arr.shape != mal_arr.shape or benign_arr.ndim != 3:
        raise ValueError("Malformed target image arrays")
    if not np.isfinite(benign_arr).all() or not np.isfinite(mal_arr).all():
        raise ValueError("Non-finite target representations")
    return benign_arr, mal_arr, pd.DataFrame(rows)


def aggregate_host_scores(pair_scores: pd.DataFrame) -> pd.DataFrame:
    """One benign/stego score per independent host; attacks are averaged within host."""
    return (
        pair_scores.groupby(
            ["x_anchor", "repeat", "train_mode", "fit_seed", "method", "host_id", "architecture"],
            as_index=False,
        )
        .agg(
            benign_score=("benign_score", "mean"),
            maleficnet_score=("maleficnet_score", "mean"),
            n_attack_variants=("pair_id", "nunique"),
        )
    )


def host_level_metrics(host_scores: pd.DataFrame, threshold: float,
                       min_hosts: int) -> dict:
    n_hosts = int(host_scores["host_id"].nunique())
    result = {
        "n_unique_hosts": n_hosts,
        "target_auroc": None,
        "target_accuracy": None,
        "target_tpr": None,
        "target_fpr": None,
        "population_metrics_enabled": bool(n_hosts >= min_hosts),
    }
    if n_hosts < min_hosts:
        return result

    benign = host_scores["benign_score"].to_numpy(dtype=float)
    maleficnet = host_scores["maleficnet_score"].to_numpy(dtype=float)
    y = np.concatenate([np.zeros(n_hosts, dtype=np.int8), np.ones(n_hosts, dtype=np.int8)])
    scores = np.concatenate([benign, maleficnet])
    predicted = scores > threshold
    result.update({
        "target_auroc": float(roc_auc_score(y, scores)),
        "target_accuracy": float(np.mean(predicted == y)),
        "target_tpr": float(np.mean(predicted[n_hosts:])),
        "target_fpr": float(np.mean(predicted[:n_hosts])),
    })
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=pc.DEFAULT_WEIGHTS)
    parser.add_argument("--split-dir", type=Path, default=pc.DEFAULT_SPLITS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--x-anchors", nargs="+", type=int, default=[8, 23])
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--support-design", choices=["e1_paired", "paper_distinct"], default="e1_paired")
    parser.add_argument("--train-modes", nargs="+",
                        default=["batch_A", "aligned_A", "independent_permuted", "independent_random"])
    parser.add_argument("--minimum-hosts-for-population-metrics", type=int, default=20)
    parser.add_argument("--imsize", type=int, default=100)
    parser.add_argument("--mode", choices=["ub", "es", "st"], default="ub")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.n_repeats < 1:
        parser.error("--n-repeats must be positive")
    if not args.x_anchors or any(x not in (8, 16, 23) for x in args.x_anchors):
        parser.error("X anchors must be selected from 8, 16, 23")
    if len(args.x_anchors) != len(set(args.x_anchors)):
        parser.error("Duplicate X anchors")
    if not args.train_modes or any(mode not in pc.TRAIN_MODES for mode in args.train_modes):
        parser.error(f"train-modes must be selected from {pc.TRAIN_MODES}")
    if args.minimum_hosts_for_population_metrics < 20:
        parser.error("Require at least 20 independent hosts before enabling population metrics")
    if __import__("os").environ.get("MODELXRAY_PAYLOAD_FILE"):
        parser.error("Unset MODELXRAY_PAYLOAD_FILE: only inert synthetic X-LSB payloads are used")
    return args


def main() -> None:
    args = parse_args()
    manifest_path = args.pair_manifest.expanduser().resolve(strict=True)
    weights_path = args.weights.expanduser().resolve(strict=True)
    split_dir = args.split_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out_dir}")

    pair_frame, manifest_meta = load_pair_manifest(manifest_path)
    benign_images, mal_images, checkpoint_audit = load_target_pairs(pair_frame)
    n_pairs = len(pair_frame)
    n_hosts = pair_frame["host_id"].nunique()
    if (checkpoint_audit.groupby("benign_checkpoint_sha256")["host_id"].nunique() > 1).any():
        raise ValueError(
            "The same benign checkpoint hash is assigned to multiple host_id values; "
            "this would inflate the independent-host count."
        )
    if (checkpoint_audit.groupby("maleficnet_checkpoint_sha256")["host_id"].nunique() > 1).any():
        raise ValueError(
            "The same MaleficNet checkpoint hash is assigned to multiple host_id values; "
            "this would inflate the independent-host count."
        )
    if checkpoint_audit.duplicated(["host_id", "maleficnet_checkpoint_sha256"]).any():
        raise ValueError("Duplicate MaleficNet checkpoint variants are listed for the same host")
    if (checkpoint_audit["benign_checkpoint_sha256"] ==
        checkpoint_audit["maleficnet_checkpoint_sha256"]).any():
        raise ValueError("A benign and MaleficNet pair contains identical checkpoint files")

    protocol = json.loads((split_dir / "protocol.json").read_text())
    splits = pc.split_ids(split_dir / "splits.csv", protocol, weights_path)
    source_weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if source_weights.shape != (1000, 2864) or source_weights.dtype != np.float32:
        raise ValueError("Unexpected E1 source weights matrix")
    train_ids = splits["train"]["row_index"].to_numpy(dtype=int)
    val_ids = splits["val"]["row_index"].to_numpy(dtype=int)
    if len(train_ids) != 600 or len(val_ids) != 200:
        raise ValueError("Unexpected frozen E1 TRAIN/VALIDATION split sizes")

    upstream_commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if upstream_commit != EXPECTED_UPSTREAM:
        raise RuntimeError(f"Unexpected Model X-Ray upstream commit: {upstream_commit}")

    payload_a, payload_b = pc.make_base_payloads(args.seed)
    partition = np.random.default_rng(args.seed + 55109).permutation(train_ids)
    support_candidates = partition[:100]
    support_repeats = {
        repeat: np.random.default_rng(args.seed + repeat).choice(
            support_candidates, size=(3 if args.support_design == "e1_paired" else 6),
            replace=False,
        )
        for repeat in range(args.n_repeats)
    }

    config = {
        "experiment_id": "maleficnet_payload_transfer_v1",
        "scope": "post-freeze MaleficNet OOD follow-up; E1 TEST, E2 TEST, E4 TEST and E5 TEST are not indexed",
        "pair_manifest": manifest_meta,
        "pair_checkpoint_audit": checkpoint_audit.to_dict(orient="records"),
        "n_unique_hosts": int(n_hosts),
        "minimum_hosts_for_population_metrics": args.minimum_hosts_for_population_metrics,
        "population_metrics_enabled": bool(n_hosts >= args.minimum_hosts_for_population_metrics),
        "source_weights_sha256": protocol["weights_sha256"],
        "source_splits_sha256": protocol["splits_sha256"],
        "upstream_commit": upstream_commit,
        "x_anchors": args.x_anchors,
        "n_repeats": args.n_repeats,
        "train_modes": args.train_modes,
        "support_design": args.support_design,
        "support_identities_by_repeat": {
            str(k): [int(v) for v in values] for k, values in support_repeats.items()
        },
        "source_population": "E1 STL10 small CNNs (2,864 parameters)",
        "target_representation": "Model X-Ray upstream GF50 then PIL bicubic resize to 100x100",
        "threshold": "E1 frozen VALIDATION, per-fit Youden threshold using same X-LSB policy as detector training",
        "target_auc_policy": (
            "compute only when unique host_id count reaches minimum threshold; "
            "multiple MaleficNet variants on one host are averaged within host"
        ),
        "seed": args.seed,
        "mode": args.mode,
        "project_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    out_dir.mkdir(parents=True)
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    checkpoint_audit.to_csv(out_dir / "checkpoint_audit.csv", index=False)

    from model_xray.fsl.train import train_fsl
    import tensorflow as tf

    pair_ids = pair_frame["pair_id"].to_numpy(dtype=str)
    host_ids = pair_frame["host_id"].to_numpy(dtype=str)
    archs = pair_frame["architecture"].to_numpy(dtype=str)
    target_images = np.concatenate([benign_images, mal_images], axis=0)
    fit_rows = []
    pair_rows = []
    host_rows = []

    for x in args.x_anchors:
        for repeat in range(args.n_repeats):
            support_sample = support_repeats[repeat]
            if args.support_design == "e1_paired":
                benign_support_ids = support_sample
                stego_support_ids = support_sample
            else:
                benign_support_ids = support_sample[:3]
                stego_support_ids = support_sample[3:]
            fit_seed = args.seed + repeat * 1000 + x
            order_base = args.seed + repeat * 100000 + x * 1000

            for train_mode in args.train_modes:
                random.seed(fit_seed)
                np.random.seed(fit_seed)
                tf.keras.utils.set_random_seed(fit_seed)

                if args.support_design == "e1_paired":
                    Xtr, ytr, _ = pc.make_pairs(
                        source_weights, benign_support_ids,
                        x=x, imsize=args.imsize, mode=train_mode,
                        payload_a=payload_a, payload_b=payload_b,
                        master_seed=args.seed, repeat=repeat,
                        order_seed=order_base + pc.ROLE_CODES["support"],
                    )
                else:
                    Xtr, ytr, _ = pc.make_support_data(
                        source_weights, benign_support_ids, stego_support_ids,
                        x=x, imsize=args.imsize, mode=train_mode,
                        payload_a=payload_a, payload_b=payload_b,
                        master_seed=args.seed, repeat=repeat,
                        order_seed=order_base + pc.ROLE_CODES["support"],
                    )
                Xval, yval, _ = pc.make_pairs(
                    source_weights, val_ids, x=x, imsize=args.imsize,
                    mode=train_mode, payload_a=payload_a, payload_b=payload_b,
                    master_seed=args.seed, repeat=repeat,
                    order_seed=order_base + pc.ROLE_CODES["calibration"],
                )

                model = None
                started = time.monotonic()
                try:
                    model = train_fsl(
                        Xtr, ytr, model_arch="osl_siamese_cnn",
                        imsize=args.imsize, mode=args.mode,
                    )
                    calibration = pc.margins_and_reference_preds(model, Xval)
                    thresholds = {
                        method: pc.validation_threshold(yval, values[0])
                        for method, values in calibration.items()
                    }
                    target_margins = continuous_distance_margins(model, target_images)

                    for method, scores in target_margins.items():
                        threshold = float(thresholds[method])
                        benign_scores = np.asarray(scores[:n_pairs], dtype=float)
                        mal_scores = np.asarray(scores[n_pairs:], dtype=float)
                        delta = mal_scores - benign_scores
                        for j in range(n_pairs):
                            pair_rows.append({
                                "x_anchor": int(x), "repeat": int(repeat),
                                "train_mode": train_mode, "fit_seed": int(fit_seed),
                                "method": method, "pair_id": pair_ids[j],
                                "host_id": host_ids[j], "architecture": archs[j],
                                "benign_score": float(benign_scores[j]),
                                "maleficnet_score": float(mal_scores[j]),
                                "score_delta_maleficnet_minus_benign": float(delta[j]),
                                "benign_predicted_stego": int(benign_scores[j] > threshold),
                                "maleficnet_predicted_stego": int(mal_scores[j] > threshold),
                                "threshold": threshold,
                            })

                        per_pair = pd.DataFrame([
                            row for row in pair_rows
                            if row["x_anchor"] == int(x) and row["repeat"] == int(repeat)
                            and row["train_mode"] == train_mode and row["method"] == method
                        ])
                        per_host = aggregate_host_scores(per_pair)
                        host_rows.extend(per_host.to_dict(orient="records"))

                        val_auroc = float(roc_auc_score(yval, calibration[method][0]))
                        metrics = host_level_metrics(
                            per_host, threshold,
                            args.minimum_hosts_for_population_metrics,
                        )
                        fit_rows.append({
                            "x_anchor": int(x), "repeat": int(repeat),
                            "train_mode": train_mode, "fit_seed": int(fit_seed),
                            "method": method, "validation_auroc": val_auroc,
                            "threshold": threshold,
                            "n_pairs": int(n_pairs), "n_unique_hosts": int(n_hosts),
                            **metrics,
                            "n_correctly_separated_hosts": int(
                                ((per_host["benign_score"] <= threshold) &
                                 (per_host["maleficnet_score"] > threshold)).sum()
                            ),
                            "mean_host_score_delta": float(
                                (per_host["maleficnet_score"] - per_host["benign_score"]).mean()
                            ),
                            "elapsed_sec": round(time.monotonic() - started, 2),
                        })
                finally:
                    if model is not None:
                        del model
                    tf.keras.backend.clear_session()
                    import gc
                    gc.collect()

                print(
                    f"X={x} repeat={repeat + 1}/{args.n_repeats} train={train_mode} complete "
                    f"({time.monotonic() - started:.1f}s)",
                    flush=True,
                )

                pd.DataFrame(fit_rows).to_csv(out_dir / "fit_metrics.csv", index=False)
                pd.DataFrame(pair_rows).to_csv(out_dir / "scores_per_pair.csv", index=False)
                pd.DataFrame(host_rows).to_csv(out_dir / "scores_per_host.csv", index=False)
                del Xtr, ytr, Xval, yval

    summary = {
        "n_pairs": int(n_pairs),
        "n_unique_hosts": int(n_hosts),
        "minimum_hosts_for_population_metrics": int(args.minimum_hosts_for_population_metrics),
        "population_metrics_enabled": bool(n_hosts >= args.minimum_hosts_for_population_metrics),
        "interpretation": (
            "Population-level per-fit AUROC/TPR/FPR is enabled only above the configured "
            "unique-host threshold. Multiple attacked variants of one host are averaged "
            "within host. Below the threshold, retain pair-level score deltas as case-study "
            "evidence only; do not describe them as population detection rates."
        ),
        "n_fit_metric_rows": len(fit_rows),
        "n_pair_score_rows": len(pair_rows),
        "n_host_score_rows": len(host_rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    readme = f"""# MaleficNet payload-policy transfer diagnostic

This run compares Model X-Ray detectors trained with different synthetic X-LSB
payload policies on the same MaleficNet-original benign/attacked checkpoint
pairs. The detector source is the project E1 STL10 small-CNN collection; the
target checkpoints may have different architectures. This therefore measures
payload-policy sensitivity under a combined source/target domain shift. It is
not a bit-for-bit reproduction of Model X-Ray Experiment 2.5, whose source
training set is the Famous Small CNN collection.

- Independent host IDs: {n_hosts}
- Paired checkpoint rows: {n_pairs}
- Population metrics gate: {args.minimum_hosts_for_population_metrics} independent hosts
- Population metrics enabled: {bool(n_hosts >= args.minimum_hosts_for_population_metrics)}

A host is counted only once, regardless of how many MaleficNet payload variants
are listed for it. Multiple attacked variants are averaged within host. The
runner rejects reuse of the same benign or attacked checkpoint hash under
different host IDs.

Below the host-count gate, target AUROC/TPR/FPR are deliberately omitted;
inspect paired continuous score deltas as case-study evidence only. Reaching
the gate does not by itself establish adequate statistical power: the final
analysis must report all fit-level results and uncertainty intervals over
independent hosts and detector fits. Never treat repeated detector fits or
multiple payload variants on one host as independent hosts.

The source detector uses E1 STL10 weights and E1 frozen VALIDATION for
threshold calibration. No E1 TEST, E2 TEST, E4 TEST or E5 TEST weights are
indexed. Thresholds are fit-specific and are never tuned on the MaleficNet
targets.

The payloads used for X-LSB training are synthetic and inert. The original
MaleficNet target checkpoints must be supplied locally and their tensor layout
is verified before scoring.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
