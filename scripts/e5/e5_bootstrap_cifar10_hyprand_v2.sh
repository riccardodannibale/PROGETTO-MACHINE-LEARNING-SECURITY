#!/usr/bin/env bash
# Independent E5 candidate cohort: CIFAR-10 CNN-small hyperparameter-random Model Zoo.
# Downloads, audits, extracts final checkpoints, and checks identity/signature overlap.
# Does NOT create splits, train detectors, or read any validation/test model weights.
set -Eeuo pipefail

PROJECT_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "$PROJECT_ROOT" ]]; then
  echo "ERROR: run this script from inside the project Git repository." >&2
  exit 2
fi

PYTHON="${MODELXRAY_PYTHON:-$HOME/mlsec-local/venvs/e4-qim/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: Python environment not found: $PYTHON" >&2
  exit 2
fi

DATA_ROOT="$HOME/mlsec-local/datasets/e5_cifar10_small_hyprand_v2"
RAW_DIR="$DATA_ROOT/raw"
ZIP="$DATA_ROOT/cifar_small_hyp_rand.zip"
EXTRACT_DIR="$DATA_ROOT/weights"
EXPECTED_MD5="1b8478b7884e7956cb19d34c4500ed35"
ZIP_URL="https://zenodo.org/records/6620869/files/cifar_small_hyp_rand.zip?download=1"

E1_DIR="$HOME/mlsec-local/datasets/ghrp_zoos/d1_uniform_real"
E4_DIR="$HOME/mlsec-local/derived/e4_qim/dataset_v1"
OLD_E5_DIR="$HOME/mlsec-local/datasets/e5_cifar10_small_seed/weights"

for required in \
  "$PROJECT_ROOT/scripts/extract_d1_real_weights.py" \
  "$E1_DIR/checkpoint_manifest.csv" \
  "$E1_DIR/extraction_summary.json" \
  "$E4_DIR/e4_source_manifest.csv" \
  "$E4_DIR/weights.npy" \
  "$OLD_E5_DIR/checkpoint_manifest.csv" \
  "$OLD_E5_DIR/extraction_summary.json"; do
  [[ -s "$required" ]] || { echo "ERROR: required artifact missing: $required" >&2; exit 3; }
done

mkdir -p "$RAW_DIR" "$DATA_ROOT"
echo "Project: $PROJECT_ROOT"
echo "New candidate cohort: $DATA_ROOT"
echo "Python: $PYTHON"
df -h "$DATA_ROOT"

if [[ ! -f "$ZIP" ]] || ! printf '%s  %s\n' "$EXPECTED_MD5" "$ZIP" | md5sum --check --status; then
  PART="$ZIP.part"
  echo "Downloading official CIFAR-10 CNN-small hyperparameter-random zoo..."
  curl --fail --location --retry 5 --retry-delay 5 --connect-timeout 30 \
    --continue-at - --output "$PART" "$ZIP_URL"
  printf '%s  %s\n' "$EXPECTED_MD5" "$PART" | md5sum --check
  mv -- "$PART" "$ZIP"
else
  echo "Existing archive has the expected MD5; download skipped."
fi

sha256sum "$ZIP" | tee "$DATA_ROOT/archive_sha256.txt"
unzip -tq "$ZIP"

# Reject absolute paths, traversal entries and symbolic links before extraction.
"$PYTHON" - "$ZIP" <<'PY'
import pathlib, stat, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    for item in zf.infolist():
        name = item.filename.replace('\\', '/')
        path = pathlib.PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or not path.parts:
            raise SystemExit(f'Unsafe ZIP path: {name!r}')
        mode = item.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise SystemExit(f'ZIP symlink rejected: {name!r}')
print('ZIP path/symlink audit: PASS')
PY

if [[ ! -f "$RAW_DIR/.extracted.ok" ]]; then
  if find "$RAW_DIR" -mindepth 1 -maxdepth 1 ! -name '.extracted.ok' -print -quit | grep -q .; then
    echo "ERROR: raw directory is non-empty but has no extraction marker: $RAW_DIR" >&2
    exit 4
  fi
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
  exit 5
fi
SOURCE_ROOT="${SOURCE_ROOTS[0]}"
MODEL_COUNT="$(find "$SOURCE_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'NN_tune_trainable_*' | wc -l | tr -d ' ')"
if (( MODEL_COUNT < 100 )); then
  echo "ERROR: implausibly small model population: $MODEL_COUNT" >&2
  exit 5
fi

echo "Source root: $SOURCE_ROOT"
echo "Model directories: $MODEL_COUNT"

if [[ -e "$EXTRACT_DIR/weights.npy" || -e "$EXTRACT_DIR/checkpoint_manifest.csv" || -e "$EXTRACT_DIR/extraction_summary.json" ]]; then
  echo "ERROR: extraction output already exists: $EXTRACT_DIR" >&2
  echo "Inspect existing artifacts; this script will not overwrite them." >&2
  exit 6
fi
mkdir -p "$EXTRACT_DIR"
"$PYTHON" "$PROJECT_ROOT/scripts/extract_d1_real_weights.py" \
  --input-root "$SOURCE_ROOT" \
  --output-dir "$EXTRACT_DIR"

"$PYTHON" - "$DATA_ROOT" "$E1_DIR" "$E4_DIR" "$OLD_E5_DIR" <<'PY'
import hashlib, json, pathlib, sys
import numpy as np
import pandas as pd

new_root, e1_dir, e4_dir, old_e5_dir = map(pathlib.Path, sys.argv[1:])
new_dir = new_root / 'weights'

def sha256(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

new_summary = json.loads((new_dir / 'extraction_summary.json').read_text())
old_e5_summary = json.loads((old_e5_dir / 'extraction_summary.json').read_text())
e1_summary = json.loads((e1_dir / 'extraction_summary.json').read_text())
new = pd.read_csv(new_dir / 'checkpoint_manifest.csv', dtype=str)
old_e5 = pd.read_csv(old_e5_dir / 'checkpoint_manifest.csv', dtype=str)
e1 = pd.read_csv(e1_dir / 'checkpoint_manifest.csv', dtype=str)
e4 = pd.read_csv(e4_dir / 'e4_source_manifest.csv', dtype=str)
weights = np.load(new_dir / 'weights.npy', mmap_mode='r', allow_pickle=False)

checks = {
    'weights_float32': str(weights.dtype) == 'float32',
    'weights_2d': weights.ndim == 2,
    'parameter_dimension_2864': weights.ndim == 2 and int(weights.shape[1]) == 2864,
    'parameter_signature_matches_old_e5_seed_zoo': new_summary['parameter_signature'] == old_e5_summary['parameter_signature'],
    'n_models_matches_manifest': len(new) == int(weights.shape[0]),
    'row_index_contiguous': new['row_index'].astype(int).tolist() == list(range(len(new))),
    'new_checkpoint_hashes_unique': not new['checkpoint_sha256'].duplicated().any(),
}
new_hashes = set(new['checkpoint_sha256'].astype(str))
old_e5_hashes = set(old_e5['checkpoint_sha256'].astype(str))
e1_hashes = set(e1['checkpoint_sha256'].astype(str))
e4_hashes = set(e4['checkpoint_sha256'].astype(str))
checks['no_checkpoint_overlap_old_e5_seed'] = len(new_hashes & old_e5_hashes) == 0
checks['no_checkpoint_overlap_e1'] = len(new_hashes & e1_hashes) == 0
checks['no_checkpoint_overlap_e4'] = len(new_hashes & e4_hashes) == 0

result = {
    'dataset_id': 'modelzoo_cifar10_cnn_small_hyperparameter_random_zenodo_6620869',
    'cohort_role': 'independent_source_cohort_candidate_for_E5_confirmation',
    'archive': 'cifar_small_hyp_rand.zip',
    'archive_md5_expected': '1b8478b7884e7956cb19d34c4500ed35',
    'archive_sha256': (new_root / 'archive_sha256.txt').read_text().split()[0],
    'weights_sha256': sha256(new_dir / 'weights.npy'),
    'manifest_sha256': sha256(new_dir / 'checkpoint_manifest.csv'),
    'n_models': int(weights.shape[0]),
    'n_parameters': int(weights.shape[1]),
    'dtype': str(weights.dtype),
    'overlap_with_old_e5_seed': len(new_hashes & old_e5_hashes),
    'overlap_with_e1': len(new_hashes & e1_hashes),
    'overlap_with_e4': len(new_hashes & e4_hashes),
    'checks': checks,
    'status': 'PASS' if all(checks.values()) else 'STOP_AND_REVIEW',
    'next_step': 'Freeze a new source-identity split and a new E5 protocol only if status is PASS. Do not index VALIDATION/TEST weights before freeze.',
}
(new_root / 'source_inventory.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
print(json.dumps(result, indent=2))
if not all(checks.values()):
    raise SystemExit('Independent E5 candidate source audit failed. Do not create splits or train detectors.')
PY

echo
echo "Candidate cohort audit saved: $DATA_ROOT/source_inventory.json"
echo "No TRAIN/VALIDATION/TEST split was created; no detector was trained; no validation/test weight row was indexed."
