#!/usr/bin/env python3
"""Diagnostic Model X-Ray scoring on one locally generated MaleficNet pair.

This is a post-freeze, single-pair diagnostic. It does not open E1/E2 TEST,
does not modify official metrics, and must not report AUROC/TPR/FPR as
population estimates: repeated fits score the same one benign and one
MaleficNet DenseNet121 checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external" / "ModelXRay"
SCRIPTS = ROOT / "scripts"
for entry in (str(SCRIPTS), str(UPSTREAM)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import run_e1_final_v2 as e1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def load_float32_state_dict(path: Path) -> tuple[np.ndarray, str]:
    """Load a tensor state_dict and use the exact upstream float32 flattener."""
    import torch
    from model_xray.data.ghrp_zoos import extract_weights_pytorch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot safely load {path}. Export a plain tensor state_dict with "
            "torch.save(model.state_dict(), path) and retry."
        ) from exc

    def is_tensor_state(candidate) -> bool:
        return (
            isinstance(candidate, Mapping)
            and bool(candidate)
            and all(torch.is_tensor(value) for value in candidate.values())
        )

    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Unsupported checkpoint object in {path}: {type(payload)!r}. "
            "Export a plain tensor state_dict."
        )

    state = payload
    if not is_tensor_state(state):
        for key in ("state_dict", "model_state_dict", "model"):
            candidate = payload.get(key)
            if is_tensor_state(candidate):
                state = candidate
                break
    if not is_tensor_state(state):
        raise TypeError(
            f"{path} does not contain a plain tensor state_dict. "
            "Export only model.state_dict()."
        )

    layout = [
        (str(name), tuple(int(dim) for dim in value.shape))
        for name, value in state.items()
        if value.dtype == torch.float32
    ]
    layout_sha256 = hashlib.sha256(
        json.dumps(layout, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    weights = np.asarray(extract_weights_pytorch(state), dtype=np.float32).reshape(-1)
    if weights.size == 0 or not np.isfinite(weights).all():
        raise ValueError(f"No finite float32 weights extracted from {path}")
    return weights, layout_sha256


def maleficnet_gf_image(weights: np.ndarray, *, fsl_size: int = 100) -> np.ndarray:
    """Match upstream Exp. 2.5 preprocessing: GF at 50, then PIL bicubic to 100."""
    from PIL import Image
    from model_xray.data.attack_pipeline import image_rep_ws

    gf50 = image_rep_ws(
        np.asarray(weights, dtype=np.float32).reshape(1, -1),
        imsize=50,
        image_rep="gf",
    )
    if gf50.shape != (1, 50, 50):
        raise ValueError(f"Unexpected MaleficNet GF image shape: {gf50.shape}")
    frame = gf50[0]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    resampling = getattr(Image, "Resampling", Image).BICUBIC
    resized = Image.fromarray(frame).resize((fsl_size, fsl_size), resampling)
    return np.asarray(resized, dtype=np.float32)


def continuous_distance_margins(model, images: np.ndarray) -> dict[str, np.ndarray]:
    """Return continuous centroid and 1-NN Euclidean distance margins.

    A discrete sklearn KNeighborsClassifier can break equal/nearly-equal
    neighbor-distance ties according to its own ordering rules. That class
    prediction is not a continuous score and need not equal margin > 0
    for a tied query. This diagnostic uses the distance margins directly for
    AUROC and validation-only threshold calibration instead of rejecting a
    fit because of that discrete tie-breaking difference.
    """
    from sklearn.metrics.pairwise import euclidean_distances

    embeds = np.asarray(model.get_embeddings(images))
    train_embeds = np.asarray(model.train_data["x_train_embeddings"])
    train_y = np.asarray(model.train_data["y"]).astype(int).reshape(-1)

    if embeds.ndim != 2 or train_embeds.ndim != 2:
        raise ValueError("Expected 2-D query and support embeddings")
    if len(train_embeds) != len(train_y):
        raise ValueError("Support embedding/label count mismatch")
    if set(np.unique(train_y)) != {0, 1}:
        raise ValueError("Expected binary support labels {0, 1}")
    if not np.isfinite(embeds).all() or not np.isfinite(train_embeds).all():
        raise ValueError("Non-finite FSL embeddings")

    centers = np.stack([
        train_embeds[train_y == cls].mean(axis=0) for cls in (0, 1)
    ])
    centroid_distances = euclidean_distances(embeds, centers)
    support_distances = euclidean_distances(embeds, train_embeds)
    nearest_benign = np.min(support_distances[:, train_y == 0], axis=1)
    nearest_stego = np.min(support_distances[:, train_y == 1], axis=1)

    margins = {
        "centroid": centroid_distances[:, 0] - centroid_distances[:, 1],
        "nn": nearest_benign - nearest_stego,
    }
    for method, values in margins.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {method} distance margins")
        margins[method] = np.asarray(values, dtype=float)
    return margins


def summarize_records(records: list[dict]) -> dict:
    """Summarize fit consistency for one pair; deliberately no AUROC or rates."""
    summary: dict[str, dict] = {}
    frame = pd.DataFrame(records)
    for (anchor, method), group in frame.groupby(["x_anchor", "method"]):
        summary[f"X{anchor}_{method}"] = {
            "n_detector_fits": int(len(group)),
            "benign_checkpoint_flagged_count": int(group["benign_predicted_stego"].sum()),
            "maleficnet_checkpoint_flagged_count": int(group["maleficnet_predicted_stego"].sum()),
            "both_pair_decisions_correct_count": int(
                ((group["benign_predicted_stego"] == 0) &
                 (group["maleficnet_predicted_stego"] == 1)).sum()
            ),
            "positive_score_delta_count": int((group["score_delta_maleficnet_minus_benign"] > 0).sum()),
            "mean_score_delta": float(group["score_delta_maleficnet_minus_benign"].mean()),
            "median_score_delta": float(group["score_delta_maleficnet_minus_benign"].median()),
            "mean_validation_auroc": float(group["validation_auroc"].mean()),
        }
    return {
        "interpretation": (
            "Single benign/MaleficNet checkpoint pair. Counts describe consistency "
            "across detector fits only; they are not population TPR/FPR estimates. "
            "No AUROC is defined or reported for this two-checkpoint diagnostic."
        ),
        "by_anchor_and_method": summary,
    }


def requested_fit_jobs(
    x_anchors: list[int],
    n_repeats: int,
    only_fit: list[int] | tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Return all requested fits or one zero-based anchor/repeat pair."""
    if only_fit is None:
        return [
            (int(anchor), int(repeat))
            for anchor in x_anchors
            for repeat in range(n_repeats)
        ]
    anchor, repeat = (int(value) for value in only_fit)
    if anchor not in x_anchors:
        raise ValueError(f"--only-fit X={anchor} is not in --x-anchors")
    if not 0 <= repeat < n_repeats:
        raise ValueError(f"--only-fit REPEAT={repeat} is outside [0, {n_repeats - 1}]")
    return [(anchor, repeat)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benign-checkpoint", type=Path, required=True)
    parser.add_argument("--maleficnet-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path,
        default=Path.home() / "mlsec-local/datasets/ghrp_zoos/d1_uniform_real/weights.npy",
    )
    parser.add_argument("--split-dir", type=Path, default=ROOT / "manifests/e1_uniform_v1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--x-anchors", type=int, nargs="+", default=[23],
        help="X-LSB training anchors. X=23 is the project's positive ID reference; "
             "low-X anchors are optional exploratory comparisons.",
    )
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["ub", "es", "st"], default="ub")
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume an incomplete run from its existing run_config.json and completed fit rows.",
    )
    parser.add_argument(
        "--only-fit", nargs=2, type=int, metavar=("X", "REPEAT"),
        help="Run exactly one anchor/repeat pair (repeat is zero-based); combine with --resume for process-isolated runs.",
    )
    args = parser.parse_args()
    if args.n_repeats < 1:
        parser.error("--n-repeats must be positive")
    if not args.x_anchors or any(x < 1 or x > 23 for x in args.x_anchors):
        parser.error("--x-anchors must contain values in [1,23]")
    if len(args.x_anchors) != len(set(args.x_anchors)):
        parser.error("--x-anchors cannot contain duplicates")
    if args.only_fit is not None:
        only_x, only_repeat = args.only_fit
        if only_x not in args.x_anchors:
            parser.error("--only-fit X must be one of --x-anchors")
        if not 0 <= only_repeat < args.n_repeats:
            parser.error("--only-fit REPEAT is zero-based and must be in [0, n-repeats-1]")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if __import__("os").environ.get("MODELXRAY_PAYLOAD_FILE"):
        parser.error("Unset MODELXRAY_PAYLOAD_FILE; only inert synthetic E1 payloads are used")
    return args


def main():
    args = parse_args()
    benign_path = args.benign_checkpoint.expanduser().resolve(strict=True)
    mal_path = args.maleficnet_checkpoint.expanduser().resolve(strict=True)
    weights_path = args.weights.expanduser().resolve(strict=True)
    split_dir = args.split_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists() and not args.resume:
        raise FileExistsError(
            f"Output directory already exists; choose a fresh path or use --resume: {out_dir}"
        )
    if args.resume and not out_dir.is_dir():
        raise FileNotFoundError(f"--resume requires an existing output directory: {out_dir}")
    if benign_path == mal_path:
        raise ValueError("Benign and MaleficNet checkpoints must be different files")

    # Exact upstream float32 state_dict flattening used by Model X-Ray's D4 ingestion.
    benign_weights, benign_layout_sha256 = load_float32_state_dict(benign_path)
    maleficnet_weights, maleficnet_layout_sha256 = load_float32_state_dict(mal_path)
    if benign_layout_sha256 != maleficnet_layout_sha256:
        raise ValueError(
            "Benign and MaleficNet checkpoints do not have the same ordered float32 "
            "tensor layout; refuse to compare misaligned flattened parameters."
        )
    if benign_weights.shape != maleficnet_weights.shape:
        raise ValueError(
            "Benign and MaleficNet DenseNet121 vectors differ in shape: "
            f"{benign_weights.shape} vs {maleficnet_weights.shape}"
        )

    # Reuse the frozen E1 source split for support and validation, without
    # indexing any TEST weight vectors.
    protocol = json.loads((split_dir / "protocol.json").read_text(encoding="utf-8"))
    splits = e1.split_ids(split_dir / "splits.csv", protocol, weights_path)
    source_weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if source_weights.dtype != np.float32:
        raise ValueError(f"Expected float32 E1 weights, found {source_weights.dtype}")

    train_ids = splits["train"]["row_index"].to_numpy(dtype=int)
    val_ids = splits["val"]["row_index"].to_numpy(dtype=int)
    if len(train_ids) != 600 or len(val_ids) != 200:
        raise ValueError("Unexpected frozen E1 TRAIN/VAL split sizes")
    support_ids_by_repeat = {
        str(repeat): np.random.default_rng(args.seed + repeat)
        .choice(train_ids, size=3, replace=False).astype(int).tolist()
        for repeat in range(args.n_repeats)
    }

    # Use the same MaleficNet GF representation and 50 -> 100 bicubic resize
    # as the upstream Model X-Ray Exp. 2.5 ingestion/evaluation path.
    target_images = np.stack([
        maleficnet_gf_image(benign_weights),
        maleficnet_gf_image(maleficnet_weights),
    ])
    if target_images.shape != (2, 100, 100):
        raise ValueError(f"Unexpected target image array: {target_images.shape}")

    upstream_commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if upstream_commit != "a880e332f556fc71faf8d3753931005d5d019339":
        raise RuntimeError(f"Unexpected Model X-Ray commit: {upstream_commit}")

    config = {
        "scope": "post-freeze single-pair MaleficNet detector diagnostic; not an independent holdout",
        "benign_checkpoint": str(benign_path),
        "maleficnet_checkpoint": str(mal_path),
        "benign_checkpoint_sha256": sha256_file(benign_path),
        "maleficnet_checkpoint_sha256": sha256_file(mal_path),
        "benign_float32_vector_sha256": sha256_array(benign_weights),
        "maleficnet_float32_vector_sha256": sha256_array(maleficnet_weights),
        "ordered_float32_tensor_layout_sha256": benign_layout_sha256,
        "source_weights_sha256": sha256_file(weights_path),
        "source_splits_sha256": sha256_file(split_dir / "splits.csv"),
        "upstream_model_xray_commit": upstream_commit,
        "x_anchors": list(args.x_anchors),
        "n_repeats": args.n_repeats,
        "support_identities_per_fit": 3,
        "support_ids_by_repeat": support_ids_by_repeat,
        "calibration_identities": 200,
        "evaluation_target": "one benign and one MaleficNet DenseNet121 checkpoint",
        "target_representation": "upstream GF at 50x50 followed by PIL BICUBIC resize to 100x100",
        "threshold_source": "E1 frozen validation identities only; Youden J per fit and scoring method",
        "test_vectors_indexed": False,
        "population_auc_reported": False,
        "seed": args.seed,
        "mode": args.mode,
        "payload_scheme": "sha256-keyed-uint8-pcg64-per-model-v1 (inert synthetic E1 payloads)",
        "score_definition": {
            "centroid": "Euclidean distance to benign centroid minus distance to stego centroid",
            "nn": "minimum Euclidean distance to benign support minus minimum distance to stego support",
            "decision": "strict score > per-fit threshold calibrated on E1 VALIDATION by Youden J",
            "tie_handling": "continuous margins are used directly; sklearn discrete 1-NN tie-breaking is not required to match margin > 0",
        },
        "project_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    config_path = out_dir / "run_config.json"
    score_path = out_dir / "per_fit_pair_scores.csv"
    completed_fit_keys: set[tuple[int, int]] = set()
    records: list[dict] = []

    if args.resume:
        if not config_path.is_file():
            raise FileNotFoundError(f"--resume requires {config_path}")
        if (out_dir / "DIAGNOSTIC_COMPLETE.json").exists():
            raise RuntimeError(f"Diagnostic is already complete; inspect {out_dir}")
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        # The score calculation is unchanged (the same Euclidean margins); the
        # new runner only stops comparing the continuous score sign to sklearn's
        # discrete tie-broken class. All other frozen inputs/configuration must
        # still match exactly before reusing completed fit rows.
        resume_metadata = {
            "project_commit",
            "resumed_from_project_commit",
            "resumed_from_run_config_sha256",
            "resume_note",
        }
        for key, value in previous_config.items():
            if key in resume_metadata:
                continue
            if config.get(key) != value:
                raise ValueError(
                    f"Cannot resume: run_config field {key!r} differs "
                    f"({value!r} != {config.get(key)!r})"
                )
        config["resumed_from_project_commit"] = previous_config.get(
            "resumed_from_project_commit", previous_config.get("project_commit")
        )
        config["resumed_from_run_config_sha256"] = previous_config.get(
            "resumed_from_run_config_sha256", sha256_file(config_path)
        )
        config["resume_note"] = (
            "Reuses completed fit rows from the pre-tie-check runner. "
            "Centroid/1-NN distance-margin calculations are unchanged; "
            "only the unnecessary comparison to discrete upstream 1-NN tie-breaking was removed."
        )
        if score_path.is_file():
            previous_scores = pd.read_csv(score_path)
            required_columns = {
                "x_anchor", "repeat", "fit_seed", "method", "validation_auroc",
                "validation_threshold", "benign_score", "maleficnet_score",
                "score_delta_maleficnet_minus_benign", "benign_predicted_stego",
                "maleficnet_predicted_stego", "elapsed_sec",
            }
            missing_columns = required_columns - set(previous_scores.columns)
            if missing_columns:
                raise ValueError(
                    f"Cannot resume: partial score CSV lacks columns {sorted(missing_columns)}"
                )
            if previous_scores.duplicated(["x_anchor", "repeat", "method"]).any():
                raise ValueError("Cannot resume: duplicate fit/method rows in partial score CSV")
            allowed_keys = {
                (int(anchor), int(repeat))
                for anchor in args.x_anchors for repeat in range(args.n_repeats)
            }
            for (anchor, repeat), group in previous_scores.groupby(["x_anchor", "repeat"]):
                key = (int(anchor), int(repeat))
                methods = group["method"].astype(str).tolist()
                if key not in allowed_keys or len(methods) != 2 or set(methods) != {"centroid", "nn"}:
                    raise ValueError(
                        f"Cannot resume: incomplete or unexpected saved fit {key}: {methods}"
                    )
                completed_fit_keys.add(key)
            records = previous_scores.to_dict(orient="records")
        (out_dir / "run_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"Resuming {len(completed_fit_keys)} completed fits "
            f"({len(records)} score rows) from {out_dir}",
            flush=True,
        )
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    import tensorflow as tf
    from model_xray.fsl.train import train_fsl

    fit_jobs = requested_fit_jobs(args.x_anchors, args.n_repeats, args.only_fit)
    for anchor, repeat in fit_jobs:
        if (int(anchor), int(repeat)) in completed_fit_keys:
            print(f"Resume: skip saved X={anchor} repeat={repeat + 1}/{args.n_repeats}", flush=True)
            continue
        support_ids = np.asarray(support_ids_by_repeat[str(repeat)], dtype=int)
        fit_seed = args.seed + repeat * 1000 + anchor
        random.seed(fit_seed)
        np.random.seed(fit_seed)
        tf.keras.utils.set_random_seed(fit_seed)

        x_train, y_train, _, _ = e1.make_pair_images(
            source_weights, support_ids, x=anchor, imsize=100,
            master_seed=args.seed, repeat=repeat,
        )
        x_val, y_val, _, _ = e1.make_pair_images(
            source_weights, val_ids, x=anchor, imsize=100,
            master_seed=args.seed, repeat=repeat,
        )

        model = None
        started = time.monotonic()
        try:
            model = train_fsl(
                x_train, y_train, model_arch="osl_siamese_cnn",
                imsize=100, mode=args.mode,
            )
            val_outputs = continuous_distance_margins(model, x_val)
            thresholds = {
                method: e1.validation_threshold(y_val, scores)
                for method, scores in val_outputs.items()
            }
            target_outputs = continuous_distance_margins(model, target_images)
            for method, target_scores in target_outputs.items():
                val_auc = float(__import__("sklearn.metrics", fromlist=["roc_auc_score"])
                                .roc_auc_score(y_val, val_outputs[method]))
                threshold = float(thresholds[method])
                benign_score = float(target_scores[0])
                mal_score = float(target_scores[1])
                records.append({
                    "x_anchor": int(anchor),
                    "repeat": int(repeat),
                    "fit_seed": int(fit_seed),
                    "method": method,
                    "validation_auroc": val_auc,
                    "validation_threshold": threshold,
                    "benign_score": benign_score,
                    "maleficnet_score": mal_score,
                    "score_delta_maleficnet_minus_benign": mal_score - benign_score,
                    "benign_predicted_stego": int(benign_score > threshold),
                    "maleficnet_predicted_stego": int(mal_score > threshold),
                    "elapsed_sec": round(time.monotonic() - started, 2),
                })
        finally:
            del model
            tf.keras.backend.clear_session()
            gc.collect()

        pd.DataFrame(records).to_csv(score_path, index=False)
        completed_fit_keys.add((int(anchor), int(repeat)))
        print(
            f"X={anchor} repeat={repeat + 1}/{args.n_repeats} complete "
            f"({time.monotonic() - started:.1f}s)",
            flush=True,
        )
        del x_train, y_train, x_val, y_val

    summary = summarize_records(records)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    requested_fit_keys = {
        (int(anchor), int(repeat))
        for anchor in args.x_anchors
        for repeat in range(args.n_repeats)
    }
    completed_fit_keys = {
        (int(anchor), int(repeat))
        for anchor, repeat in (
            pd.DataFrame(records)[["x_anchor", "repeat"]]
            .drop_duplicates().itertuples(index=False, name=None)
        )
    }
    is_complete = requested_fit_keys.issubset(completed_fit_keys)
    progress = {
        "complete": bool(is_complete),
        "n_completed_fits": len(completed_fit_keys),
        "n_requested_fits": len(requested_fit_keys),
        "n_fit_score_rows": len(records),
        "remaining_fits": [
            {"x_anchor": anchor, "repeat_zero_based": repeat}
            for anchor, repeat in sorted(requested_fit_keys - completed_fit_keys)
        ],
    }
    (out_dir / "FIT_PROGRESS.json").write_text(
        json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if is_complete:
        completion = {
            "complete": True,
            "n_fit_score_rows": len(records),
            "n_requested_fits": len(requested_fit_keys),
            "summary_sha256": sha256_file(out_dir / "summary.json"),
            "per_fit_scores_sha256": sha256_file(out_dir / "per_fit_pair_scores.csv"),
        }
        (out_dir / "DIAGNOSTIC_COMPLETE.json").write_text(
            json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        print(
            f"Partial matrix saved: {len(completed_fit_keys)}/{len(requested_fit_keys)} fits. "
            "DIAGNOSTIC_COMPLETE.json will be written only after all requested fits exist.",
            flush=True,
        )
    readme = """# Model X-Ray on the project's MaleficNet DenseNet121 pair

This is a post-freeze diagnostic on one benign and one MaleficNet DenseNet121
checkpoint generated by the project team. It reuses the E1 TRAIN support
population and frozen E1 VALIDATION identities for score-threshold calibration.
No E1/E2 TEST vectors are indexed.

The target pair is transformed using the upstream Model X-Ray MaleficNet
path: Grayscale-Fourpart at 50x50, followed by PIL bicubic resizing to 100x100.
The detector is trained on the project's STL10 checkpoint vectors with inert,
per-checkpoint synthetic X-LSB payloads.

**Interpretation constraint:** there is one benign checkpoint and one
MaleficNet checkpoint. Repeated detector fits measure sensitivity to support
selection/training initialization for this fixed pair; they are not independent
MaleficNet samples. Do not report AUROC, TPR or FPR as population estimates.
The CSV reports per-fit Euclidean distance margins, validation AUROC and
decisions under validation-only thresholds. For 1-NN, the score is the minimum
distance to benign support minus the minimum distance to stego support; exact
distance ties yield a zero margin. We do not require this continuous score's
sign to match the discrete sklearn 1-NN prediction, whose tie-breaking can
differ on equal or nearly equal distances.
A positive MaleficNet-minus-benign score difference means the target MaleficNet
checkpoint is closer to the detector's stego class.

This does not reproduce the paper's complete Experiment 2.5 and does not
replace the official E1/E2 metrics.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print("Completed single-pair diagnostic. No population AUROC was computed.")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
