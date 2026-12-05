#!/usr/bin/env bash
# E5 bootstrap: download and audit an independent CIFAR10 Small-CNN model zoo.
# This script does NOT edit Git files, train detectors, or access any TEST split.
set -Eeuo pipefail

PROJECT_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "$PROJECT_ROOT" ]]; then
  echo "ERROR: run this script from inside the project Git repository." >&2
  exit 2
fi

PYTHON="${MODELXRAY_PYTHON:-$HOME/mlsec-local/venvs/modelxray/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: Python environment not found: $PYTHON" >&2
  echo "Set MODELXRAY_PYTHON or run the project setup first." >&2
  exit 2
fi

DATA_ROOT="${MODELXRAY_GHRP_DIR:-$HOME/mlsec-local/datasets/ghrp_zoos}"
E4_DATA_DIR="${E4_DATA_DIR:-$HOME/mlsec-local/derived/e4_qim/dataset_v1}"
E5_ROOT="$HOME/mlsec-local/datasets/e5_cifar10_small_seed"
RAW_DIR="$E5_ROOT/raw"
ZIP="$E5_ROOT/cifar_small_seed.zip"
EXTRACT_DIR="$E5_ROOT/weights"

EXPECTED_MD5="6ee3e8b200f33b11a7b4e8147d5f1b7f"
ZIP_URL="https://zenodo.org/records/6620869/files/cifar_small_seed.zip?download=1"

mkdir -p "$RAW_DIR" "$E5_ROOT"
echo "Project: $PROJECT_ROOT"
echo "Data directory: $E5_ROOT"
echo "Python: $PYTHON"
echo
df -h "$E5_ROOT"

if [[ ! -f "$ZIP" ]] || ! printf '%s  %s\n' "$EXPECTED_MD5" "$ZIP" | md5sum --check --status; then
  PART="$ZIP.part"
  echo "Downloading official CIFAR10 CNN-small seed zoo from Zenodo..."
  curl --fail --location --retry 5 --retry-delay 5 --connect-timeout 30 \
    --continue-at - --output "$PART" "$ZIP_URL"
  echo "Checking Zenodo-published MD5..."
  printf '%s  %s\n' "$EXPECTED_MD5" "$PART" | md5sum --check
  mv -- "$PART" "$ZIP"
else
  echo "Existing ZIP has the expected MD5; download skipped."
fi

sha256sum "$ZIP" | tee "$E5_ROOT/archive_sha256.txt"
unzip -tq "$ZIP"

# Reject absolute paths, traversal entries and symbolic links before extraction.
python3 - "$ZIP" <<'PY'
import pathlib, stat, sys, zipfile
archive = sys.argv[1]
with zipfile.ZipFile(archive) as zf:
    for item in zf.infolist():
        name = item.filename.replace('\\', '/')
        path = pathlib.PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or not path.parts:
            raise SystemExit(f"Unsafe ZIP path: {name!r}")
        mode = item.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise SystemExit(f"ZIP symlink rejected: {name!r}")
print("ZIP path/symlink audit: OK")
PY

if [[ ! -f "$RAW_DIR/.extracted.ok" ]]; then
  echo "Extracting raw zoo..."
  unzip -q "$ZIP" -d "$RAW_DIR"
  touch "$RAW_DIR/.extracted.ok"
else
  echo "Raw archive extraction marker found; extraction skipped."
fi

mapfile -t SOURCE_ROOTS < <(
  find "$RAW_DIR" -type d -name 'NN_tune_trainable_*' -printf '%h\n' | sort -u
)
if (( ${#SOURCE_ROOTS[@]} != 1 )); then
  echo "ERROR: expected exactly one parent directory containing NN_tune_trainable_* models; found ${#SOURCE_ROOTS[@]}" >&2
  printf 'Candidate roots:\n%s\n' "${SOURCE_ROOTS[*]:-<none>}" >&2
  echo "Inspect archive paths with: unzip -Z -1 '$ZIP' | head -40" >&2
  exit 3
fi
SOURCE_ROOT="${SOURCE_ROOTS[0]}"
MODEL_COUNT="$(find "$SOURCE_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'NN_tune_trainable_*' | wc -l | tr -d ' ')"
if [[ "$MODEL_COUNT" -lt 1 ]]; then
  echo "ERROR: no model directories found under $SOURCE_ROOT." >&2
  exit 3
fi

echo "Source root: $SOURCE_ROOT"
echo "Model directories: $MODEL_COUNT"
echo "Potential dataset.pt files:"
find "$RAW_DIR" -name dataset.pt -type f -printf '%p (%s bytes)\n' | head -20 || true

if [[ -e "$EXTRACT_DIR/weights.npy" || -e "$EXTRACT_DIR/checkpoint_manifest.csv" || -e "$EXTRACT_DIR/extraction_summary.json" ]]; then
  echo "ERROR: extraction output already exists: $EXTRACT_DIR" >&2
  echo "This script will not overwrite it. Inspect the existing artifacts manually." >&2
  exit 4
fi

"$PYTHON" "$PROJECT_ROOT/scripts/extract_d1_real_weights.py" \
  --input-root "$SOURCE_ROOT" \
  --output-dir "$EXTRACT_DIR"

E1_DIR="$DATA_ROOT/d1_uniform_real"
E1_MANIFEST="$E1_DIR/checkpoint_manifest.csv"
E1_SUMMARY="$E1_DIR/extraction_summary.json"
E4_MANIFEST="$E4_DATA_DIR/e4_source_manifest.csv"
E4_WEIGHTS="$E4_DATA_DIR/weights.npy"

for required in "$E1_MANIFEST" "$E1_SUMMARY" "$E4_MANIFEST" "$E4_WEIGHTS"; do
  if [[ ! -s "$required" ]]; then
    echo "ERROR: required comparison artifact missing: $required" >&2
    echo "Set MODELXRAY_GHRP_DIR or E4_DATA_DIR if your local paths differ." >&2
    exit 5
  fi
done

"$PYTHON" - "$E1_DIR" "$E4_DATA_DIR" "$EXTRACT_DIR" "$E5_ROOT" <<'PY'
import hashlib, json, pathlib, sys
import numpy as np
import pandas as pd

e1_dir, e4_dir, e5_dir, out_dir = map(pathlib.Path, sys.argv[1:])

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

e1_summary = json.loads((e1_dir / 'extraction_summary.json').read_text())
e5_summary = json.loads((e5_dir / 'extraction_summary.json').read_text())
e1 = pd.read_csv(e1_dir / 'checkpoint_manifest.csv', dtype=str)
e4 = pd.read_csv(e4_dir / 'e4_source_manifest.csv', dtype=str)
e5 = pd.read_csv(e5_dir / 'checkpoint_manifest.csv', dtype=str)
e5_weights = np.load(e5_dir / 'weights.npy', mmap_mode='r', allow_pickle=False)
e4_weights = np.load(e4_dir / 'weights.npy', mmap_mode='r', allow_pickle=False)

checks = {
    'e5_dtype_float32': str(e5_weights.dtype) == 'float32',
    'e5_n_parameters_matches_e1': int(e5_weights.shape[1]) == int(e1_summary['n_parameters_per_model']),
    'e5_parameter_signature_matches_e1': e5_summary['parameter_signature'] == e1_summary['parameter_signature'],
    'e5_checkpoint_hashes_unique': not e5['checkpoint_sha256'].duplicated().any(),
    'e5_matches_e4_weight_dimension': int(e5_weights.shape[1]) == int(e4_weights.shape[1]),
}

e1_hashes = set(e1['checkpoint_sha256'].astype(str))
e4_hashes = set(e4['checkpoint_sha256'].astype(str))
e5_hashes = set(e5['checkpoint_sha256'].astype(str))
overlap_e1 = sorted(e5_hashes & e1_hashes)
overlap_e4 = sorted(e5_hashes & e4_hashes)
checks['no_checkpoint_hash_overlap_with_e1'] = len(overlap_e1) == 0
checks['no_checkpoint_hash_overlap_with_e4'] = len(overlap_e4) == 0

result = {
    'dataset_id': 'modelzoo_cifar10_cnn_small_seed_zenodo_6620869',
    'source_root': e5_summary['source_root'],
    'archive_md5_expected': '6ee3e8b200f33b11a7b4e8147d5f1b7f',
    'archive_sha256': (out_dir / 'archive_sha256.txt').read_text().split()[0],
    'weights_sha256': sha256(e5_dir / 'weights.npy'),
    'manifest_sha256': sha256(e5_dir / 'checkpoint_manifest.csv'),
    'n_models': int(e5_weights.shape[0]),
    'n_parameters': int(e5_weights.shape[1]),
    'dtype': str(e5_weights.dtype),
    'duplicate_hashes_in_e5': int(e5['checkpoint_sha256'].duplicated().sum()),
    'overlap_with_e1_by_checkpoint_sha256': len(overlap_e1),
    'overlap_with_e4_by_checkpoint_sha256': len(overlap_e4),
    'model_id_overlaps_are_reported_but_not_used_as_global_identity': {
        'with_e1': len(set(e5['model_id']) & set(e1['model_id'])),
        'with_e4': len(set(e5['model_id']) & set(e4['model_id'])),
    },
    'checks': checks,
    'status': 'PASS' if all(checks.values()) else 'STOP_AND_REVIEW',
}
(out_dir / 'e5_source_inventory.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
print(json.dumps(result, indent=2))
if not all(checks.values()):
    raise SystemExit('E5 source audit failed. Do not create splits or train detectors.')
PY

echo
echo "E5 source inventory saved: $E5_ROOT/e5_source_inventory.json"
echo "This script did not create TRAIN/VALIDATION/TEST splits, train detectors, or read any E4 TEST vectors."
echo "Review the inventory before freezing E5's protocol."
