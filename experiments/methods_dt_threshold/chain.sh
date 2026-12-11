#!/bin/bash
# 2026-10-04 (user request): the field-on dt check at every scan dt (in the background), the indefinite-firing
# dt x i_inject scan (its final figure waits for the dt checks), then the sustained-firing scan.
# Run detached from anywhere; logs and results go in repo/runs/methods_dt_threshold/ (the scans write theirs
# to repo/runs/results_dt_iinject/). Python: $PYTHON (default python3).
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$(dirname "$HERE")")"
mkdir -p "$REPO/runs/methods_dt_threshold" && cd "$REPO/runs/methods_dt_threshold" || exit 1
PY="${PYTHON:-python3}"
TI="$REPO/neuron"
# (the original run passed --reuse with the 2026-10-03 dt checks at 0.005, 0.01 and 0.02 ms, which
# dtcheck_all.py reuses only if still valid; here every dt is computed)
export PYTHONDONTWRITEBYTECODE=1
STAMP=$(date +%Y%m%d_%H%M%S)
DTC=$PWD/dtcheck_$STAMP
log() { echo "$(date '+%F %T') $*" >> chain.log; }

log "start (pid $$); dt checks -> $DTC"
$PY -u "$HERE/dtcheck_all.py" --out "$DTC" > "dtcheck_all_$STAMP.log" 2>&1 &
DTC_PID=$!
log "dt checks pid $DTC_PID"
$PY -u "$TI/dt_iinject_indefinite.py" --dtcheck "$DTC" > "indefinite_$STAMP.log" 2>&1
log "indefinite scan exit $?"
wait $DTC_PID
log "dt checks exit $?"
$PY -u "$TI/dt_iinject_scan.py" --dtcheck "$DTC" > "sustained_$STAMP.log" 2>&1
log "sustained scan exit $?"
log "chain finished"
echo "chain finished $(date)" > chain_done.txt
