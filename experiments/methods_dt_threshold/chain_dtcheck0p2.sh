#!/bin/bash
# 2026-10-04 (user request): the high-field dt test at 0.2000 nA for all 18 scan dt values, then both scans' final
# figures redrawn with its results (new files), once chain.sh (the sustained scan) has finished.
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$(dirname "$HERE")")"
mkdir -p "$REPO/runs/methods_dt_threshold" && cd "$REPO/runs/methods_dt_threshold" || exit 1
PY="${PYTHON:-python3}"
RES="$REPO/runs/results_dt_iinject"
export PYTHONDONTWRITEBYTECODE=1
STAMP=$(date +%Y%m%d_%H%M%S)
DTC=$PWD/dtcheck_0p2000nA_$STAMP
log() { echo "$(date '+%F %T') $*" >> chain_dtcheck0p2.log; }
log "start (pid $$); dt checks at 0.2000 nA -> $DTC"
$PY -u "$HERE/dtcheck_at_current.py" 0.2 --out "$DTC" > "dtcheck_0p2000nA_$STAMP.log" 2>&1
log "dt checks exit $?"
until [ -f chain_done.txt ]; do sleep 60; done
log "sustained scan finished; redrawing both figures"
$PY -u "$HERE/replot_dtcheck.py" "$DTC" 0p2000nA "$(ls -d "$RES"/results_dt_iinject_indefinite_2* | tail -1)" "$(ls -d "$RES"/results_dt_iinject_2* | tail -1)" > "replot_0p2000nA_$STAMP.log" 2>&1
log "replot exit $?"
echo "finished $(date)" > chain_dtcheck0p2_done.txt
