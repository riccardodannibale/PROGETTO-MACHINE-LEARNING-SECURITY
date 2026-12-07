#!/usr/bin/env python3
"""TRAIN-only audit: same 16-bit message in X-LSB and spread-spectrum."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = Path.home() / "mlsec-local/datasets/ghrp_zoos/d1_uniform_real/weights.npy"
SPLITS = ROOT / "manifests/e1_uniform_v1"
PARENT = ROOT / "results/e2_matched_l2_train"
OUT = ROOT / "results/e2_matched_payload_train_v1"

EXPECTED = {
    "e1": "a75aa3d844bb695a6d6155fe808394025b04c480d74d1e1b856eec5ca6f9c037",
    "spread": "70d9e0c02fd26dffc7d69f3fbbdb70cd3219844200c625891797eb13ee544edd",
    "intensity": "e3bb2fb669ff3aae36f2a3412fae5e9e3a8d69f4217f9833ec37735c0500e51b",
    "matched": "a135a570a1c395faf2a480c211f80325bec1f8839421d423edbf850bf25c8dbc",
    "weights": "5a03ff6349010405fd05c7c27aee746143259fdf0a000acb4c9e05cbc8dd60ad",
    "splits": "3f4236bf2b3e7a91e11dd67037c5dc3262382fd8c77ce333b49f30d6e4b93a6f",
    "upstream": "a880e332f556fc71faf8d3753931005d5d019339",
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    if OUT.exists():
        raise RuntimeError(f"STOP: output already exists: {OUT}")

    checks = [
        (ROOT / "scripts/run_e1_final_v2.py", EXPECTED["e1"]),
        (ROOT / "scripts/e2_synthetic_spread.py", EXPECTED["spread"]),
        (ROOT / "scripts/e2_intensity_train_audit.py", EXPECTED["intensity"]),
        (ROOT / "scripts/e2_matched_l2_train_analysis.py", EXPECTED["matched"]),
        (WEIGHTS, EXPECTED["weights"]),
        (SPLITS / "splits.csv", EXPECTED["splits"]),
    ]
    for path, expected in checks:
        if sha(path) != expected:
            raise RuntimeError(f"STOP: SHA mismatch: {path}")

    rev = subprocess.check_output(
        ["git", "-C", str(ROOT / "external/ModelXRay"), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if rev != EXPECTED["upstream"]:
        raise RuntimeError("STOP: upstream ModelXRay revision mismatch")

    parent = json.loads((PARENT / "matched_l2_config.json").read_text())
    ids = [int(x) for x in parent["identity_row_indices"]]
    if len(ids) != 20 or ids != sorted(set(ids)):
        raise RuntimeError("STOP: invalid parent TRAIN identity list")
    if parent.get("spread_bits") != 16 or parent.get("validation_or_test_read") is not False:
        raise RuntimeError("STOP: unexpected parent audit configuration")

    protocol = json.loads((SPLITS / "protocol.json").read_text())
    if (protocol.get("weights_sha256") != EXPECTED["weights"]
        or protocol.get("splits_sha256") != EXPECTED["splits"]
        or protocol.get("n_models") != 1000
        or protocol.get("n_parameters_per_model") != 2864):
        raise RuntimeError("STOP: frozen E1 split metadata mismatch")

    with (SPLITS / "splits.csv").open(newline="") as f:
        split_rows = list(csv.DictReader(f))
    split_map = {int(r["row_index"]): r["split"] for r in split_rows}
    train_ids = sorted(k for k, v in split_map.items() if v == "train")
    expected_ids = sorted(
        int(x) for x in np.random.Generator(np.random.PCG64(42)).choice(
            train_ids, size=20, replace=False
        )
    )
    if ids != expected_ids or any(split_map.get(i) != "train" for i in ids):
        raise RuntimeError("STOP: identities are not the parent deterministic TRAIN sample")

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "external/ModelXRay"))
    import e2_synthetic_spread as spread
    import e2_intensity_train_audit as audit
    from model_xray.procedures.embedding_procs import x_lsb_extract
    from model_xray.configs.models import XLSBExtractConfig

    weights = np.load(WEIGHTS, mmap_mode="r", allow_pickle=False)
    if weights.shape != (1000, 2864) or weights.dtype != np.float32:
        raise RuntimeError("STOP: unexpected weight matrix shape/dtype")

    n_bits = 16
    x = 23
    slots = 2864 * x
    if slots % 8 or slots % n_bits:
        raise RuntimeError("STOP: payload capacity is not byte/message aligned")
    n_bytes = slots // 8
    repetitions = slots // n_bits

    records = []
    for rid in ids:
        original = np.array(weights[rid], dtype=np.float32, copy=True)
        if not np.isfinite(original).all():
            raise RuntimeError(f"STOP: non-finite source weights: {rid}")

        bits = spread.synthetic_message(
            n_bits=n_bits, master_seed=42, repeat=0, row_index=rid
        )
        message = np.packbits(bits, bitorder="big").tobytes()
        if len(message) != 2:
            raise RuntimeError("STOP: expected a two-byte message")

        # Canonical upstream X-LSB embedding, using the same 16-bit message.
        xlsb = audit.capture_canonical_lsb(original, message)
        extracted = x_lsb_extract(
            xlsb, XLSBExtractConfig(x=x, fill=True, msb=False)
        )
        expected_stream = message * repetitions
        if len(extracted) != n_bytes or extracted != expected_stream:
            raise RuntimeError(f"STOP: X-LSB repeated-message recovery failed: row {rid}")

        # Spread-spectrum uses exactly the same 16 message bits.
        xlsb_stats = audit.metrics(original, xlsb)
        alpha = xlsb_stats["relative_l2"]
        spread_encoded = spread.embed_inert_bits(
            original, bits, alpha=alpha,
            master_seed=42, repeat=0, row_index=rid
        )
        decoded = spread.decode_inert_bits(
            spread_encoded, n_bits=n_bits,
            master_seed=42, repeat=0, row_index=rid
        )
        if not np.array_equal(bits, decoded):
            raise RuntimeError(f"STOP: spread recovery failed: row {rid}")

        spread_stats = audit.metrics(original, spread_encoded)
        d1 = xlsb.astype(np.float64) - original.astype(np.float64)
        d2 = spread_encoded.astype(np.float64) - original.astype(np.float64)
        cosine = float(np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2)))
        gap = abs(spread_stats["relative_l2"] - xlsb_stats["relative_l2"])

        records.append({
            "row_index": rid,
            "message_bits": n_bits,
            "message_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
            "xlsb_slots": slots,
            "xlsb_repetitions": repetitions,
            "xlsb_extracted_bytes": len(extracted),
            "xlsb_exact_recovery": True,
            "spread_exact_recovery": True,
            "xlsb_relative_l2": xlsb_stats["relative_l2"],
            "spread_alpha": alpha,
            "spread_relative_l2": spread_stats["relative_l2"],
            "absolute_relative_l2_gap": gap,
            "delta_cosine_similarity": cosine,
            "xlsb_changed_fraction": xlsb_stats["changed_fraction"],
            "spread_changed_fraction": spread_stats["changed_fraction"],
        })

    if len(records) != 20 or max(r["absolute_relative_l2_gap"] for r in records) >= 1e-5:
        raise RuntimeError("STOP: incomplete audit or matched-L2 tolerance failed")

    OUT.mkdir(parents=True)
    csv_path = OUT / "matched_payload_per_model.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "scope": "exploratory TRAIN-only coding/recovery audit",
        "n_train_identities": 20,
        "message_bits_per_identity": 16,
        "xlsb_x": 23,
        "xlsb_payload_slots": slots,
        "xlsb_repetitions_of_16bit_message": repetitions,
        "xlsb_exact_recovery_rate": 1.0,
        "spread_exact_recovery_rate": 1.0,
        "mean_xlsb_relative_l2": float(np.mean([r["xlsb_relative_l2"] for r in records])),
        "mean_spread_relative_l2": float(np.mean([r["spread_relative_l2"] for r in records])),
        "max_absolute_relative_l2_gap": float(max(r["absolute_relative_l2_gap"] for r in records)),
        "mean_delta_cosine_similarity": float(np.mean([r["delta_cosine_similarity"] for r in records])),
        "same_nominal_message_length": True,
        "redundancy_and_geometry_matched": False,
        "detector_evaluated": False,
        "validation_or_test_read": False,
    }
    (OUT / "matched_payload_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    config = {
        "seed": 42,
        "repeat": 0,
        "identity_row_indices": ids,
        "message_scheme": "same deterministic 16-bit spread message, packed big-endian for X-LSB",
        "xlsb_repetition_rule": "upstream MalBytes tiles the 2-byte message to fill all X-LSB slots",
        "input_sha256": {str(p): sha(p) for p, _ in checks},
        "script_sha256": sha(Path(__file__)),
        "upstream_commit": rev,
        "training_performed": False,
        "validation_or_test_read": False,
        "detector_evaluated": False,
    }
    (OUT / "audit_config.json").write_text(json.dumps(config, indent=2) + "\n")

    outputs = [csv_path, OUT / "matched_payload_summary.json", OUT / "audit_config.json"]
    (OUT / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in outputs)
    )

    print("TRAIN identities:", len(records))
    print("X-LSB 16-bit repetitions:", repetitions)
    print("X-LSB exact recovery: 20/20")
    print("Spread exact recovery: 20/20")
    print("Maximum matched-L2 gap:", summary["max_absolute_relative_l2_gap"])
    print("Validation/test read: NO")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
