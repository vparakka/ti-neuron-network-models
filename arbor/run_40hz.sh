#!/bin/bash
# Plan W 40-Hz firing test (2026-11-21): runs one list of ti_arbor_40hz.py tasks in parallel.
# Usage: run_40hz.sh OUTDIR NPROC TASKFILE   (OUTDIR is created if missing; each task line = the mode's
#        arguments without OUTDIR, e.g. "fi arbor 3.0 3" or "burn none 2.12"; every process gets its own numba
#        cache folder; logs in OUTDIR/logs)
set -u
OUT="$1"; NP="$2"; TASKS="$3"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT";; esac   # absolute: the commands below run in arbor/
case "$TASKS" in /*) ;; *) TASKS="$PWD/$TASKS";; esac
W="$(cd "$(dirname "$0")" && pwd)"   # repo/arbor
PYC="${PYTHON:-python3}"   # Python with numba (environment/README.md)
NCB="$(mktemp -d)"   # numba cache folders
mkdir -p "$OUT/logs"
echo "start $(date) tasks $TASKS"
cp "$TASKS" "$OUT/tasks_$(date +%H%M%S).txt"
cd "$W"
while read -r line; do
  [ -z "$line" ] && continue
  n=$(echo "$line" | tr ' /' '__')
  echo "NC=\$(mktemp -d $NCB/nb40_XXXX) && NUMBA_CACHE_DIR=\$NC PYTHONDONTWRITEBYTECODE=1 $PYC -I -B $W/ti_arbor_40hz.py $line $OUT > $OUT/logs/$n.log 2>&1 && echo done $line \$(date +%T) || echo FAILED $line"
done < "$TASKS" > "$OUT/commands_$(date +%H%M%S).txt"
xargs -P "$NP" -I{} sh -c "{}" < "$(ls -t $OUT/commands_*.txt | head -1)"
echo "end $(date)"
