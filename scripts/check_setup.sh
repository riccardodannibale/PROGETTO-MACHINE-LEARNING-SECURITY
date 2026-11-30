#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$HOME/mlsec-local/venvs/modelxray/bin/python"
EXPECTED_PYTHON="3.11.17"
EXPECTED_MODELXRAY_COMMIT="a880e332f556fc71faf8d3753931005d5d019339"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

echo "=============================================="
echo "Beyond the X-Ray — submission checks"
echo "=============================================="

[[ -x "$PYTHON" ]] || fail "Python environment not found at $PYTHON. Run scripts/setup_linux.sh first."
cd "$PROJECT_ROOT"

ACTUAL_PYTHON="$("$PYTHON" -c 'import platform; print(platform.python_version())')"
[[ "$ACTUAL_PYTHON" == "$EXPECTED_PYTHON" ]] || fail "Expected Python $EXPECTED_PYTHON, found $ACTUAL_PYTHON."
echo "Python: $ACTUAL_PYTHON"

echo "Checking pinned Model X-Ray submodule..."
git submodule update --init --recursive
ACTUAL_MODELXRAY_COMMIT="$(git -C "$PROJECT_ROOT/external/ModelXRay" rev-parse HEAD)"
[[ "$ACTUAL_MODELXRAY_COMMIT" == "$EXPECTED_MODELXRAY_COMMIT" ]] || fail "Model X-Ray submodule commit mismatch: $ACTUAL_MODELXRAY_COMMIT"
if git -C "$PROJECT_ROOT" submodule status --recursive | grep -Eq '^[-+U]'; then
  fail "A submodule is uninitialized, modified or conflicted. Inspect git submodule status --recursive."
fi
echo "Model X-Ray: $ACTUAL_MODELXRAY_COMMIT"

echo "Checking Python packages..."
"$PYTHON" - <<'PY'
import numpy
import pandas
import sklearn
import tensorflow as tf
import torch
import model_xray

print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("scikit-learn:", sklearn.__version__)
print("TensorFlow:", tf.__version__)
print("PyTorch:", torch.__version__)
print("Model X-Ray: import OK")
PY
"$PYTHON" -m pip check

echo "Checking published E2/E3 results..."
"$PYTHON" "$PROJECT_ROOT/scripts/verify_published_results.py"

echo "Running project test suite..."
"$PYTHON" -m pytest "$PROJECT_ROOT/tests/" -q

echo "=============================================="
echo "All submission checks completed successfully."
echo "=============================================="
