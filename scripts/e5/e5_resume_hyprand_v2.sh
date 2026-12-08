#!/usr/bin/env bash
# Resume E5 hyperparameter-random cohort after the strict extractor rejected
# checkpoints containing NaN/Inf. Invalid checkpoints are quarantined in CSV.
set -Eeuo pipefail

PROJECT_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || true)"
[[ -n "$PROJECT_ROOT" ]] || { echo "ERROR: run inside the project Git repository" >&2; exit 2; }
PYTHON="${MODELXRAY_PYTHON:-$HOME/mlsec-local/venvs/e4-qim/bin/python}"
[[ -x "$PYTHON" ]] || { echo "ERROR: Python not found: $PYTHON" >&2; exit 2; }
DATA_ROOT="$HOME/mlsec-local/datasets/e5_cifar10_small_hyprand_v2"
RAW_DIR="$DATA_ROOT/raw"
ZIP="$DATA_ROOT/cifar_small_hyp_rand.zip"
SOURCE_ROOT="$RAW_DIR/tune_zoo_cifar10_small_hyperparameter_10_random_seeds"
OUT_DIR="$DATA_ROOT/weights"
EXPECTED_MD5="1b8478b7884e7956cb19d34c4500ed35"
E1_DIR="$HOME/mlsec-local/datasets/ghrp_zoos/d1_uniform_real"
E4_DIR="$HOME/mlsec-local/derived/e4_qim/dataset_v1"
OLD_E5_DIR="$HOME/mlsec-local/datasets/e5_cifar10_small_seed/weights"

for p in "$ZIP" "$SOURCE_ROOT" "$E1_DIR/checkpoint_manifest.csv" \
  "$E1_DIR/extraction_summary.json" "$E1_DIR/weights.npy" \
  "$E4_DIR/e4_source_manifest.csv" "$E4_DIR/weights.npy" \
  "$OLD_E5_DIR/checkpoint_manifest.csv" "$OLD_E5_DIR/extraction_summary.json" \
  "$OLD_E5_DIR/weights.npy"; do
  [[ -e "$p" ]] || { echo "ERROR: missing required path: $p" >&2; exit 3; }
done
printf '%s  %s\n' "$EXPECTED_MD5" "$ZIP" | md5sum --check
[[ "$(find "$SOURCE_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'NN_tune_trainable_*' | wc -l | tr -d ' ')" == "1280" ]] || {
  echo "ERROR: expected 1,280 model directories in $SOURCE_ROOT" >&2; exit 4;
}
mkdir -p "$OUT_DIR"
for f in weights.npy checkpoint_manifest.csv extraction_summary.json rejected_checkpoints.csv; do
  [[ ! -e "$OUT_DIR/$f" ]] || { echo "ERROR: output already exists: $OUT_DIR/$f; inspect manually" >&2; exit 5; }
done

"$PYTHON" - "$SOURCE_ROOT" "$OUT_DIR" <<'PY'
from __future__ import annotations
import csv, hashlib, json, os, re, sys, tempfile
from collections import Counter
from pathlib import Path
from collections.abc import Mapping
import numpy as np
import torch

root, out = map(Path, sys.argv[1:])
check_re = re.compile(r"checkpoint_(\d+)$")

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def selected_checkpoint(model_dir: Path):
    found = []
    for child in model_dir.iterdir():
        if child.is_dir():
            m = check_re.fullmatch(child.name)
            ckpt = child / "checkpoints"
            if m and ckpt.is_file():
                found.append((int(m.group(1)), ckpt))
    if not found:
        raise RuntimeError(f"No final checkpoint found in {model_dir}")
    return max(found, key=lambda x: x[0])

def atomic_write(path: Path, writer):
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        writer(Path(tmp))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

models = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("NN_tune_trainable_"))
if len(models) != 1280:
    raise SystemExit(f"Expected 1280 models, found {len(models)}")
print(f"Scanning final checkpoints for {len(models)} models; non-finite rows will be quarantined.", flush=True)

valid_vectors, valid_rows, rejected_rows = [], [], []
reference_signature = None
seen_checkpoint_hashes = set()
duplicate_hashes = 0
for i, model_dir in enumerate(models, 1):
    number, ckpt = selected_checkpoint(model_dir)
    digest = sha256(ckpt)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state:
        raise TypeError(f"Checkpoint is not a non-empty state_dict: {ckpt}")
    signature, arrays = [], []
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"Invalid state_dict entry in {ckpt}: {name!r}")
        if value.dtype != torch.float32:
            raise TypeError(f"Non-float32 parameter in {ckpt}: {name} has {value.dtype}")
        signature.append((name, tuple(value.shape)))
        arrays.append(value.detach().cpu().contiguous().numpy().ravel())
    signature = tuple(signature)
    if reference_signature is None:
        reference_signature = signature
    elif signature != reference_signature:
        raise ValueError(f"Parameter signature mismatch (architecture/order) in {ckpt}")
    vector = np.concatenate(arrays).astype(np.float32, copy=False)
    if vector.shape != (2864,):
        raise ValueError(f"Expected 2864 parameters, found {vector.shape} in {ckpt}")
    finite = np.isfinite(vector)
    if not finite.all():
        rejected_rows.append({
            "model_id": model_dir.name,
            "checkpoint_number": number,
            "checkpoint_relpath": str(ckpt.relative_to(root)),
            "checkpoint_sha256": digest,
            "reason": "non_finite_weights",
            "nan_values": int(np.isnan(vector).sum()),
            "positive_inf_values": int(np.isposinf(vector).sum()),
            "negative_inf_values": int(np.isneginf(vector).sum()),
        })
    else:
        duplicate_hashes += digest in seen_checkpoint_hashes
        seen_checkpoint_hashes.add(digest)
        valid_vectors.append(vector.copy())
        valid_rows.append({
            "row_index": len(valid_rows),
            "model_id": model_dir.name,
            "checkpoint_number": number,
            "checkpoint_relpath": str(ckpt.relative_to(root)),
            "checkpoint_sha256": digest,
        })
    if i % 100 == 0 or i == len(models):
        print(f"Audited {i}/{len(models)}; valid={len(valid_rows)} rejected={len(rejected_rows)}", flush=True)

if len(valid_vectors) < 1000:
    raise RuntimeError(f"Only {len(valid_vectors)} valid models remain; minimum required is 1000")
if not valid_vectors:
    raise RuntimeError("No valid models extracted")
weights = np.stack(valid_vectors).astype(np.float32, copy=False)
if not np.isfinite(weights).all():
    raise AssertionError("Non-finite values remain in extracted matrix")

# Write final artifacts atomically. Rejected checkpoint rows remain auditable.
def write_npy(path):
    with path.open("wb") as f:
        np.save(f, weights, allow_pickle=False)
def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
atomic_write(out / "weights.npy", write_npy)
atomic_write(out / "checkpoint_manifest.csv", lambda p: write_csv(
    p, valid_rows, ["row_index", "model_id", "checkpoint_number", "checkpoint_relpath", "checkpoint_sha256"]))
atomic_write(out / "rejected_checkpoints.csv", lambda p: write_csv(
    p, rejected_rows, ["model_id", "checkpoint_number", "checkpoint_relpath", "checkpoint_sha256", "reason", "nan_values", "positive_inf_values", "negative_inf_values"]))

with (out / "weights.npy").open("rb") as f:
    weights_hash = hashlib.sha256(f.read()).hexdigest()
with (out / "checkpoint_manifest.csv").open("rb") as f:
    manifest_hash = hashlib.sha256(f.read()).hexdigest()
summary = {
    "dataset_type": "cifar10_small_hyperparameter_random_model_weights",
    "source_root": str(root),
    "checkpoint_policy": "one_last_numeric_checkpoint_per_model_directory",
    "requested_model_count": len(models),
    "n_models": int(weights.shape[0]),
    "n_rejected_nonfinite_models": len(rejected_rows),
    "rejected_reason_counts": dict(Counter(x["reason"] for x in rejected_rows)),
    "n_checkpoint_sha256_duplicates": int(duplicate_hashes),
    "n_parameters_per_model": int(weights.shape[1]),
    "dtype": str(weights.dtype),
    "parameter_signature": [{"name": n, "shape": list(s)} for n, s in reference_signature],
    "weights_sha256": weights_hash,
    "checkpoint_manifest_sha256": manifest_hash,
    "rejected_manifest_sha256": sha256(out / "rejected_checkpoints.csv"),
    "finite_weights_only": True,
}
atomic_write(out / "extraction_summary.json", lambda p: p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"))
print(json.dumps(summary, indent=2), flush=True)
PY

"$PYTHON" - "$DATA_ROOT" "$E1_DIR" "$E4_DIR" "$OLD_E5_DIR" <<'PY'
import hashlib, json, pathlib, sys
import numpy as np
import pandas as pd
new_root, e1_dir, e4_dir, old_dir = map(pathlib.Path, sys.argv[1:])
new_dir = new_root / "weights"
def sha256(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()
new_summary=json.loads((new_dir/"extraction_summary.json").read_text())
old_summary=json.loads((old_dir/"extraction_summary.json").read_text())
e1_summary=json.loads((e1_dir/"extraction_summary.json").read_text())
new=pd.read_csv(new_dir/"checkpoint_manifest.csv",dtype=str)
old=pd.read_csv(old_dir/"checkpoint_manifest.csv",dtype=str)
e1=pd.read_csv(e1_dir/"checkpoint_manifest.csv",dtype=str)
e4=pd.read_csv(e4_dir/"e4_source_manifest.csv",dtype=str)
w=np.load(new_dir/"weights.npy",mmap_mode="r",allow_pickle=False)
checks={
 "weights_float32":str(w.dtype)=="float32",
 "weights_2d":w.ndim==2,
 "parameter_dimension_2864":w.ndim==2 and int(w.shape[1])==2864,
 "all_extracted_weights_finite":bool(np.isfinite(w).all()),
 "at_least_1000_valid_models":int(w.shape[0])>=1000,
 "parameter_signature_matches_old_e5_seed_zoo":new_summary["parameter_signature"]==old_summary["parameter_signature"],
 "parameter_signature_matches_e1":new_summary["parameter_signature"]==e1_summary["parameter_signature"],
 "manifest_count_matches_matrix":len(new)==int(w.shape[0]),
 "row_index_contiguous":new["row_index"].astype(int).tolist()==list(range(len(new))),
 "unique_model_ids":not new["model_id"].duplicated().any(),
 "new_checkpoint_hashes_unique":not new["checkpoint_sha256"].duplicated().any(),
}
nh=set(new["checkpoint_sha256"].astype(str)); oh=set(old["checkpoint_sha256"].astype(str)); h1=set(e1["checkpoint_sha256"].astype(str)); h4=set(e4["checkpoint_sha256"].astype(str))
checks["no_checkpoint_overlap_old_e5_seed"]=len(nh&oh)==0
checks["no_checkpoint_overlap_e1"]=len(nh&h1)==0
checks["no_checkpoint_overlap_e4"]=len(nh&h4)==0
result={
 "dataset_id":"modelzoo_cifar10_cnn_small_hyperparameter_random_zenodo_6620869",
 "cohort_role":"independent_source_cohort_candidate_for_E5_confirmation",
 "archive":"cifar_small_hyp_rand.zip",
 "archive_md5_expected":"1b8478b7884e7956cb19d34c4500ed35",
 "archive_sha256":sha256(new_root/"cifar_small_hyp_rand.zip"),
 "weights_sha256":sha256(new_dir/"weights.npy"),
 "manifest_sha256":sha256(new_dir/"checkpoint_manifest.csv"),
 "rejected_manifest_sha256":sha256(new_dir/"rejected_checkpoints.csv"),
 "requested_models":int(new_summary["requested_model_count"]),
 "valid_models":int(w.shape[0]),
 "rejected_nonfinite_models":int(new_summary["n_rejected_nonfinite_models"]),
 "n_parameters":int(w.shape[1]),
 "dtype":str(w.dtype),
 "overlap_with_old_e5_seed":len(nh&oh),
 "overlap_with_e1":len(nh&h1),
 "overlap_with_e4":len(nh&h4),
 "checks":checks,
 "status":"PASS" if all(checks.values()) else "STOP_AND_REVIEW",
 "next_step":"Freeze new source-identity splits and protocol only if status is PASS. No detector training or TEST evaluation has been performed on this cohort.",
}
(new_root/"source_inventory.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2),flush=True)
if not all(checks.values()): raise SystemExit("Cohort integrity audit failed; do not create splits/train detectors.")
PY

echo
echo "Audit saved: $DATA_ROOT/source_inventory.json"
echo "Rejected rows (if any): $OUT_DIR/rejected_checkpoints.csv"
echo "No split has been created and no detector has been trained."
