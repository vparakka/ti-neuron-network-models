#!/bin/bash
# Plan W S1 intact-cell yardstick (2026-11-21): 2 cells x {axon, stub, none} x {par, perp}, 6 at a time.
# Usage: run_yardstick.sh OUTDIR   (OUTDIR must not exist)
set -u
OUT="$1"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT";; esac   # absolute: the commands below run in arbor/
W="$(cd "$(dirname "$0")" && pwd)"   # repo/arbor
PY="${NRN_PYTHON:-python3}"   # Python with NEURON (environment/README.md)
mkdir "$OUT" || exit 1
echo "start $(date)"
for c in L5_TTPC2_cADpyr232_1 L23_PC_cADpyr229_1; do for v in axon stub none; do for a in par perp; do
  echo "$PY -I -B $W/yardstick.py $c $v $a $OUT > $OUT/${c}_${v}_${a}.log 2>&1 || echo FAILED $c $v $a"
done; done; done > "$OUT/commands.txt"
xargs -P 6 -I{} sh -c "{}" < "$OUT/commands.txt"
echo "end $(date)"
