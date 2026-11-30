#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ge 1 ]]; then
  OUT="$1"
else
  OUT="$(dirname "$ROOT")/Beyond_the_X-Ray_final_report.pdf"
fi

for cmd in pandoc xelatex inkscape python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing dependency: $cmd. Install it and try again." >&2
    exit 1
  fi
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
MARKDOWN="$TMP_DIR/final_report.md"
cp "$ROOT/report/final_report.md" "$MARKDOWN"

# Convert report SVG diagrams to PDF so XeLaTeX does not depend on rsvg-convert.
while IFS= read -r -d '' svg_file; do
  relative_path="${svg_file#"$ROOT/report/"}"
  converted_path="$TMP_DIR/${relative_path%.svg}.pdf"
  mkdir -p "$(dirname "$converted_path")"
  inkscape "$svg_file" --export-type=pdf --export-filename="$converted_path" >/dev/null
  python3 - "$MARKDOWN" "$relative_path" "$converted_path" <<'PY'
from pathlib import Path
import sys
document = Path(sys.argv[1])
text = document.read_text(encoding="utf-8")
text = text.replace(sys.argv[2], sys.argv[3])
document.write_text(text, encoding="utf-8")
PY
done < <(find "$ROOT/report" -type f -name "*.svg" -print0)

mkdir -p "$(dirname "$OUT")"
pandoc "$MARKDOWN" \
  --from=markdown+pipe_tables+fenced_code_blocks+tex_math_dollars+tex_math_single_backslash \
  --pdf-engine=xelatex \
  --resource-path="$ROOT:$ROOT/report:$ROOT/results:$TMP_DIR" \
  --toc --toc-depth=2 \
  -V papersize=a4 \
  -V geometry:margin=20mm \
  -V fontsize=10pt \
  -V colorlinks=true \
  -V mainfont="DejaVu Serif" \
  -V sansfont="DejaVu Sans" \
  -V monofont="DejaVu Sans Mono" \
  -o "$OUT"

test -s "$OUT"
printf "PDF report created: %s\n" "$OUT"
