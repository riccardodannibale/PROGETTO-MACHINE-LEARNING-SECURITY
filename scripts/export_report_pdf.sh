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

# Add PDF-only, invisible break opportunities to long inline-code tokens.
# This keeps hashes and filenames intact in the Markdown source/GitHub view,
# while allowing XeLaTeX to wrap them instead of overflowing the page.
python3 - "$MARKDOWN" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")

def make_breakable(match: re.Match[str]) -> str:
    token = match.group(1)
    if re.fullmatch(r"[0-9A-Fa-f]{40,64}", token):
        chunks = [token[i:i + 8] for i in range(0, len(token), 8)]
        return "\x60" + "\u200b".join(chunks) + "\x60"
    if len(token) > 24:
        for separator in ("/", "_", "-", "."):
            token = token.replace(separator, separator + "\u200b")
        return "\x60" + token + "\x60"
    return match.group(0)

text = re.sub(r"\x60([^\x60\n]+)\x60", make_breakable, text)
path.write_text(text, encoding="utf-8")
PY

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
