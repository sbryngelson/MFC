#!/bin/bash
# Rebuild every figure (data, PDFs, PeleC-only variants, PNG previews)
set -e
cd "$(dirname "$0")"
PY=/lustre/orion/cfd154/scratch/sbryngelson/viz-venv/bin/python
# make_data.py's sources (mfc-simple-v2, amr-report/progress) are gone; without them it would blank the tracked tables
if [ -f /lustre/orion/cfd154/scratch/sbryngelson/amr-report/progress/data.json ]; then $PY -I make_data.py > /dev/null; fi
$PY -I lattice_data.py
FIGS="scaling_slide lockstep tts fixes amr_only coverage interface_error rhs_models convergence lattice_scaling lattice_phases lattice_strong sedov_cost"
for f in $FIGS; do latexmk -pdf -silent -interaction=nonstopmode $f.tex > /dev/null; done
for f in scaling_slide tts fixes amr_only lattice_scaling sedov_cost; do
  latexmk -pdf -silent -interaction=nonstopmode -jobname=${f}_pelec -usepretex='\def\noamrex{}' $f.tex > /dev/null
  FIGS="$FIGS ${f}_pelec"
done
mkdir -p png
for f in $FIGS; do pdftoppm -png -r 200 -singlefile $f.pdf png/$f; done
echo "built: $FIGS"
