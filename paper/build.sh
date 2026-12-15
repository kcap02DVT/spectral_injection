#!/usr/bin/env bash
# Build the paper from the committed results. Run from bash (latexmk from PowerShell cannot find perl here).
#   bash paper/build.sh            # numbers, tables, figures, PDF
#   NOFIG=1 bash paper/build.sh    # skip the figure script
#   FINAL=1 bash paper/build.sh    # also fail while any GPU slot remains in the text
# Fails if a macro has no backing result, or if the PDF has undefined references, citations or overfull boxes.
set -e
export TZ=UTC0 SOURCE_DATE_EPOCH=0 FORCE_SOURCE_DATE=1
cd "$(dirname "$0")"
PY=${PY:-python}
"$PY" scripts/make_numbers.py
"$PY" scripts/make_tables.py
[ -n "$NOFIG" ] || "$PY" scripts/make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 || {
  echo "latexmk failed; last errors:"; grep -A4 "^!" main.log | head -30; exit 1; }
if grep -E "undefined|Undefined control sequence" main.log | grep -v "rerunfilecheck" | grep -q .; then
  echo "undefined references, citations or macros:"; grep -E "undefined|Undefined control" main.log | head -20; exit 1
fi
if grep -q "Overfull" main.log; then
  echo "overfull boxes:"; grep -A1 "Overfull" main.log | head -20; exit 1
fi
n=$(grep -o "\\\\gpu" sections/*.tex | wc -l)
if [ -n "$FINAL" ] && [ "$n" -gt 0 ]; then echo "$n GPU slots remain"; exit 1; fi
echo "main.pdf ok: $("$PY" -c "import pymupdf; print(len(pymupdf.open('main.pdf')))") pages, $n GPU slots"
