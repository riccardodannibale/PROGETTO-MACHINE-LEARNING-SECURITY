#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$HOME/consegna/PROGETTO-MACHINE-LEARNING-SECURITY"
PYTHON="$HOME/mlsec-local/venvs/e4-qim/bin/python"
RUNNER="$PROJECT_ROOT/scripts/e5/run_e5_hyprand_v2.py"
OUT="$HOME/mlsec-local/runs/e5/cifar10_hyprand_v2_detectors_v1"
LOGS="$HOME/mlsec-local/runs/e5/hyprand_v2_resume_logs"

cd "$PROJECT_ROOT"
for path in "$PYTHON" "$RUNNER" \
  "$PROJECT_ROOT/manifests/e5/cifar10_hyprand_v2/e5_detector_protocol_v1.json" \
  "$PROJECT_ROOT/manifests/e5/cifar10_hyprand_v2/e5_support_selection_v1.csv" \
  "$PROJECT_ROOT/manifests/e5/cifar10_hyprand_v2/splits.csv" \
  "$HOME/mlsec-local/datasets/e5_cifar10_small_hyprand_v2/weights/weights.npy"; do
  [[ -e "$path" ]] || { echo "MISSING: $path" >&2; exit 2; }
done

fit_complete() {
  local dir="$1" file
  local files=(
    embedding_backbone.keras
    embedding_backbone.weights.h5
    normalization_params.npz
    normalization_params.json
    support_artifacts.npz
    support_manifest.csv
    validation_thresholds.json
    training_history.json
    fit_config.json
  )
  [[ -d "$dir" ]] || return 1
  for file in "${files[@]}"; do [[ -s "$dir/$file" ]] || return 1; done
  return 0
}

# Verify the 21 previously completed fits before attempting a resume.
for detector in A B C; do
  for repeat in 0 1 2 3 4 5 6; do
    fit_dir="$OUT/detector_$detector/fit_$(printf '%02d' "$repeat")"
    fit_complete "$fit_dir" || {
      echo "Previously completed fit is missing/incomplete: $fit_dir" >&2
      echo "Stop: inspect this fit directory before resuming." >&2
      exit 3
    }
  done
done

mkdir -p "$LOGS"
echo "Existing fits verified: 21/30. Resuming repeats 7, 8, 9."
echo "One Python process per fit, so TensorFlow releases its CPU allocator on exit."
echo "TEST remains sealed: stage=train only."

for repeat in 7 8 9; do
  for detector in A B C; do
    fit_dir="$OUT/detector_$detector/fit_$(printf '%02d' "$repeat")"
    if fit_complete "$fit_dir"; then
      echo "Already complete: detector $detector repeat $repeat; skipping."
      continue
    fi
    if [[ -e "$fit_dir" ]]; then
      echo "Partial fit directory exists; refusing to overwrite: $fit_dir" >&2
      exit 4
    fi
    log="$LOGS/${detector}_fit_$(printf '%02d' "$repeat").log"
    echo
    echo "=== TRAIN detector $detector, repeat $repeat ==="
    "$PYTHON" "$RUNNER" --stage train --only-repeat "$repeat" --detectors "$detector" 2>&1 | tee "$log"
    fit_complete "$fit_dir" || {
      echo "Fit did not produce all expected artifacts: $fit_dir" >&2
      exit 5
    }
  done
done

# Final integrity check across all 30 fits.
for detector in A B C; do
  for repeat in 0 1 2 3 4 5 6 7 8 9; do
    fit_dir="$OUT/detector_$detector/fit_$(printf '%02d' "$repeat")"
    fit_complete "$fit_dir" || { echo "INCOMPLETE: $fit_dir" >&2; exit 6; }
  done
done

echo
echo "E5 V2 TRAIN COMPLETE: 30/30 fits."
echo "Validation summary: $OUT/validation_summary.csv"
echo "Payload recovery summary: $OUT/validation_payload_recovery_summary.csv"
echo "Logs: $LOGS"
echo "TEST has not been opened. Do not run --stage test until validation artifacts are reviewed."
