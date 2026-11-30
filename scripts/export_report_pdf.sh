#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ge 1 ]]; then
  OUT="$1"
else
  OUT="$(dirname "$ROOT")/Beyond_the_X-Ray_final_report.pdf"
fi

if ! command -v pandoc >/dev/null 2>&1; then
  echo "Missing dependency: pandoc. Install pandoc and try again." >&2
  exit 1
fi
if ! command -v xelatex >/dev/null 2>&1; then
  echo "Missing dependency: xelatex. Install texlive-xetex and try again." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
pandoc "$ROOT/report/final_report.md" \
  --from=gfm+tex_math_dollars+tex_math_single_backslash \
  --pdf-engine=xelatex \
  --resource-path="$ROOT:$ROOT/report:$ROOT/results" \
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
