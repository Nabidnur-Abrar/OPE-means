#!/usr/bin/env bash
# Render paper/figs/NAME.tex standalone to paper/figs/out/NAME.pdf and NAME.png.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p figs/out
for f in "$@"; do
  nice -n 10 pdflatex -interaction=nonstopmode -halt-on-error -output-directory figs/out -jobname="$f" \
    "\def\figfile{figs/$f.tex}\input{figs/standalone.tex}" > figs/out/$f.log 2>&1 || { grep -A5 "^!" figs/out/$f.log | head -20; exit 1; }
  rm -f figs/out/$f.aux
  nice -n 10 pdftoppm -r 220 -png -singlefile figs/out/$f.pdf figs/out/$f
  echo "rendered $f"
done
