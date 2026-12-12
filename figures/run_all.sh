#!/bin/bash
# Draw every figure of the paper into $FIG_OUT (a new folder), then check the files (figures/README.md).
# Figures 3, 4, 7 and S2 also need the run folders named in figures/README.md; without them their scripts stop
# with a message saying which variable to set, and the other figures are still drawn.
set -u
: "${FIG_OUT:?set FIG_OUT to a new folder, e.g. FIG_OUT=runs/figures_$(date +%Y%m%d_%H%M%S)}"
FIG_OUT=$(realpath -m "$FIG_OUT")
mkdir -p "$(dirname "$FIG_OUT")" && mkdir "$FIG_OUT" || exit 1
export FIG_OUT
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
for f in fig1 fig2 fig3 fig4 fig5 fig6 fig7 fig8 fig9 figS1 figS2 figS3 figS4; do
  PYTHONDONTWRITEBYTECODE=1 "$PY" -B "$f.py" > "$FIG_OUT/render_$f.log" 2>&1
  echo "$f exit $? $(tail -n 1 "$FIG_OUT/render_$f.log")"
done
"$PY" -I -B check_outputs.py > "$FIG_OUT/check_outputs.tsv" 2> "$FIG_OUT/check_outputs.err"
echo "check_outputs exit $? (results in $FIG_OUT/check_outputs.tsv)"
