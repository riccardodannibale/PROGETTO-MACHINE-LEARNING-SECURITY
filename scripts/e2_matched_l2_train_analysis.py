#!/usr/bin/env python3
"""Exploratory TRAIN-only paired perturbation geometry at matched relative L2.

No detector training, no validation/test reads, no model accuracy claims.
For each of the 20 frozen TRAIN identities, match spread alpha to that
identity's canonical X-LSB X=23 relative L2.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "external/ModelXRay"

EXPECTED = {
    "e1": "a75aa3d844bb695a6d6155fe808394025b04c480d74d1e1b856eec5ca6f9c037",
    "spread": "70d9e0c02fd26dffc7d69f3fbbdb70cd3219844200c625891797eb13ee544edd",
    "audit": "e3bb2fb669ff3aae36f2a3412fae5e9e3a8d69f4217f9833ec37735c0500e51b",
    "upstream": "a880e332f556fc71faf8d3753931005d5d019339",
    "weights": "5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad",
    "splits": "3f4236bf2b3e7a91e11dd67037c5dc3262382fd8c77ce333b49f30d6e4b93a6f",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, default=ROOT / "manifests/e1_uniform_v1")
    p.add_argument("--audit-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    weights_path = args.weights.expanduser().resolve(strict=True)
    split_dir = args.split_dir.expanduser().resolve(strict=True)
    audit_dir = args.audit_dir.expanduser().resolve(strict=True)
    out_dir = args.out_dir.expanduser().resolve()

    if out_dir.exists():
        raise RuntimeError(f"STOP: output already exists: {out_dir}")
    if __import__("os").environ.get("MODELXRAY_PAYLOAD_FILE"):
        raise RuntimeError("STOP: external payload override is set")

    # Fail closed on all frozen source and dataset hashes.
    checks = [
        (ROOT / "scripts/run_e1_final_v2.py", EXPECTED["e1"]),
        (ROOT / "scripts/e2_synthetic_spread.py", EXPECTED["spread"]),
        (ROOT / "scripts/e2_intensity_train_audit.py", EXPECTED["audit"]),
        (weights_path, EXPECTED["weights"]),
        (split_dir / "splits.csv", EXPECTED["splits"]),
    ]
    for path, expected in checks:
        actual = sha(path)
        if actual != expected:
            raise RuntimeError(f"STOP: hash mismatch for {path}: {actual}")

    import subprocess
    rev = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != EXPECTED["upstream"]:
        raise RuntimeError(f"STOP: upstream ModelXRay commit mismatch: {rev}")

    audit_cfg_path = audit_dir / "audit_config.json"
    audit_csv_path = audit_dir / "intensity_per_model.csv"
    cfg = json.loads(audit_cfg_path.read_text(encoding="utf-8"))

    expected_cfg = {
        "scope": "E2 G2 exploratory TRAIN ONLY; no ML detector, no validation/test vectors",
        "seed": 42,
        "repeat": 0,
        "n_models": 20,
        "lsb_x": 23,
        "spread_alphas": [0.16, 0.24],
        "spread_bits": 16,
        "e1_runner_sha256": EXPECTED["e1"],
        "spread_sha256": EXPECTED["spread"],
        "upstream_commit": EXPECTED["upstream"],
        "weights_sha256": EXPECTED["weights"],
        "splits_sha256": EXPECTED["splits"],
        "script_sha256": EXPECTED["audit"],
    }
    for key, expected in expected_cfg.items():
        if cfg.get(key) != expected:
            raise RuntimeError(
                f"STOP: parent audit config mismatch for {key}: {cfg.get(key)!r}"
            )

    ids = [int(x) for x in cfg["identity_row_indices"]]
    if len(ids) != 20 or len(set(ids)) != 20 or ids != sorted(ids):
        raise RuntimeError("STOP: invalid parent identity list")

    # Verify the frozen split manifest and reproduce the deterministic TRAIN sample.
    protocol = json.loads((split_dir / "protocol.json").read_text(encoding="utf-8"))
    if (
        protocol.get("weights_sha256") != EXPECTED["weights"]
        or protocol.get("splits_sha256") != EXPECTED["splits"]
        or protocol.get("n_models") != 1000
        or protocol.get("n_parameters_per_model") != 2864
        or protocol.get("partition_sizes") != {"train": 600, "val": 200, "test": 200}
    ):
        raise RuntimeError("STOP: frozen E1 protocol metadata mismatch")

    split_rows = read_csv(split_dir / "splits.csv")
    split_map = {int(r["row_index"]): r["split"] for r in split_rows}
    if len(split_rows) != 1000 or len(split_map) != 1000:
        raise RuntimeError("STOP: malformed or duplicate E1 split rows")
    if {
        name: sum(value == name for value in split_map.values())
        for name in ("train", "val", "test")
    } != {"train": 600, "val": 200, "test": 200}:
        raise RuntimeError("STOP: unexpected E1 split partition sizes")

    train_ids = sorted(rid for rid, part in split_map.items() if part == "train")
    expected_ids = sorted(
        int(x) for x in np.random.Generator(np.random.PCG64(42)).choice(
            train_ids, size=20, replace=False
        )
    )
    if ids != expected_ids or any(split_map.get(rid) != "train" for rid in ids):
        raise RuntimeError("STOP: parent identities are not the frozen deterministic TRAIN sample")

    # Require exactly 20 X-LSB rows and 40 spread rows, with no extras or duplicates.
    source_rows = read_csv(audit_csv_path)
    expected_records = (
        {(rid, "X_LSB_23", None) for rid in ids}
        | {(rid, "SPREAD_v0", alpha) for rid in ids for alpha in (0.16, 0.24)}
    )
    seen_records = set()

    for row in source_rows:
        rid = int(row["row_index"])
        if rid not in ids or row["source_split"] != "train":
            raise RuntimeError("STOP: unexpected identity or split in parent audit CSV")

        attack = row["attack"]
        if attack == "X_LSB_23":
            if row["alpha"] != "" or int(row["message_bits"]) != 2864 * 23:
                raise RuntimeError("STOP: malformed X-LSB parent audit row")
            key = (rid, attack, None)
        elif attack == "SPREAD_v0":
            alpha = float(row["alpha"])
            if alpha not in (0.16, 0.24) or int(row["message_bits"]) != 16:
                raise RuntimeError("STOP: malformed spread parent audit row")
            key = (rid, attack, alpha)
        else:
            raise RuntimeError(f"STOP: unexpected parent attack: {attack}")

        if key in seen_records:
            raise RuntimeError(f"STOP: duplicate parent audit row: {key}")
        seen_records.add(key)

    if seen_records != expected_records or len(source_rows) != 60:
        raise RuntimeError("STOP: parent audit CSV is incomplete or contains unexpected rows")

    lsb_rows = {
        int(r["row_index"]): r for r in source_rows
        if r["attack"] == "X_LSB_23"
    }

    # Import the exact frozen implementations only after hash checks.
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(UPSTREAM))
    import run_e1_final_v2 as e1
    import e2_synthetic_spread as spread
    import e2_intensity_train_audit as audit

    w = np.load(weights_path, mmap_mode="r", allow_pickle=False)
    if w.shape != (1000, 2864) or w.dtype != np.float32:
        raise RuntimeError(f"STOP: unexpected weights shape/dtype: {w.shape}/{w.dtype}")

    records = []
    for rid in ids:
        original = np.array(w[rid], dtype=np.float32, copy=True)
        if not np.isfinite(original).all():
            raise RuntimeError(f"STOP: non-finite source row {rid}")

        # Reconstruct the canonical X-LSB perturbation for this TRAIN identity.
        payload = e1.deterministic_payload(
            master_seed=42, repeat=0, x=23, row_index=rid
        )
        lsb = audit.capture_canonical_lsb(original, payload)
        lsb_stats = audit.metrics(original, lsb)

        recorded_l2 = float(lsb_rows[rid]["relative_l2"])
        if not math.isclose(
            lsb_stats["relative_l2"], recorded_l2, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise RuntimeError(f"STOP: X-LSB audit mismatch for row {rid}")

        # Match spread alpha to the measured X-LSB relative L2 of this same row.
        matched_alpha = lsb_stats["relative_l2"]
        bits = spread.synthetic_message(
            n_bits=16, master_seed=42, repeat=0, row_index=rid
        )
        encoded = spread.embed_inert_bits(
            original, bits, alpha=matched_alpha,
            master_seed=42, repeat=0, row_index=rid
        )
        decoded = spread.decode_inert_bits(
            encoded, n_bits=16, master_seed=42, repeat=0, row_index=rid
        )
        spread_stats = audit.metrics(original, encoded)

        d_lsb = lsb.astype(np.float64) - original.astype(np.float64)
        d_spread = encoded.astype(np.float64) - original.astype(np.float64)
        denom = float(np.linalg.norm(d_lsb) * np.linalg.norm(d_spread))
        cosine = float(np.dot(d_lsb, d_spread) / denom) if denom else float("nan")
        errors = int(np.count_nonzero(bits != decoded))
        gap = spread_stats["relative_l2"] - lsb_stats["relative_l2"]

        records.append({
            "source_split": "train",
            "row_index": rid,
            "matched_alpha": matched_alpha,
            "xlsb_relative_l2": lsb_stats["relative_l2"],
            "spread_relative_l2": spread_stats["relative_l2"],
            "absolute_relative_l2_gap": abs(gap),
            "signed_relative_l2_gap": gap,
            "delta_cosine_similarity": cosine,
            "xlsb_changed_fraction": lsb_stats["changed_fraction"],
            "spread_changed_fraction": spread_stats["changed_fraction"],
            "xlsb_max_abs_delta": lsb_stats["max_abs_delta"],
            "spread_max_abs_delta": spread_stats["max_abs_delta"],
            "spread_changed_weights": spread_stats["changed_weights"],
            "spread_bit_errors": errors,
            "spread_ber": errors / 16,
            "spread_exact_recovery": int(errors == 0),
        })

    if len(records) != 20 or not all(
        r["absolute_relative_l2_gap"] < 1e-5 for r in records
    ):
        raise RuntimeError("STOP: matched-L2 tolerance failed")

    summary = {
        "scope": "Exploratory paired perturbation geometry; TRAIN identities only",
        "n_train_identities": len(records),
        "matching_rule": "per identity, spread alpha = canonical X-LSB X=23 relative L2",
        "mean_xlsb_relative_l2": float(np.mean([r["xlsb_relative_l2"] for r in records])),
        "mean_spread_relative_l2": float(np.mean([r["spread_relative_l2"] for r in records])),
        "mean_absolute_relative_l2_gap": float(np.mean([r["absolute_relative_l2_gap"] for r in records])),
        "max_absolute_relative_l2_gap": float(max(r["absolute_relative_l2_gap"] for r in records)),
        "mean_delta_cosine_similarity": float(np.mean([r["delta_cosine_similarity"] for r in records])),
        "mean_xlsb_changed_fraction": float(np.mean([r["xlsb_changed_fraction"] for r in records])),
        "mean_spread_changed_fraction": float(np.mean([r["spread_changed_fraction"] for r in records])),
        "spread_exact_recovery_rate": float(np.mean([r["spread_exact_recovery"] for r in records])),
        "spread_mean_ber": float(np.mean([r["spread_ber"] for r in records])),
        "payload_capacity_matched": False,
        "detector_evaluated": False,
        "validation_or_test_read": False,
        "interpretation_limit": "Does not measure detector transfer, stealth, utility, or generalization.",
    }

    out_dir.mkdir(parents=True)
    write_csv(out_dir / "matched_l2_per_model.csv", records)
    (out_dir / "matched_l2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        **summary,
        "identity_row_indices": ids,
        "seed": 42,
        "repeat": 0,
        "spread_bits": 16,
        "e1_runner_sha256": EXPECTED["e1"],
        "spread_sha256": EXPECTED["spread"],
        "intensity_audit_sha256": EXPECTED["audit"],
        "parent_audit_config_sha256": sha(audit_cfg_path),
        "parent_intensity_csv_sha256": sha(audit_csv_path),
        "upstream_commit": EXPECTED["upstream"],
        "weights_sha256": EXPECTED["weights"],
        "splits_sha256": EXPECTED["splits"],
        "analysis_script_sha256": sha(Path(__file__).resolve()),
    }
    (out_dir / "matched_l2_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print("MATCHED-L2 TRAIN-ONLY ANALYSIS OK")
    print("Identities:", len(records))
    print(f"Mean X-LSB rel_L2:       {summary['mean_xlsb_relative_l2']:.8f}")
    print(f"Mean spread rel_L2:      {summary['mean_spread_relative_l2']:.8f}")
    print(f"Mean absolute L2 gap:    {summary['mean_absolute_relative_l2_gap']:.10f}")
    print(f"Max absolute L2 gap:     {summary['max_absolute_relative_l2_gap']:.10f}")
    print(f"Mean delta cosine:       {summary['mean_delta_cosine_similarity']:.6f}")
    print(f"Spread exact recovery:   {summary['spread_exact_recovery_rate']:.3f}")
    print("No detector, validation or test data accessed.")
    print("Saved:", out_dir)


if __name__ == "__main__":
    main()
