#!/bin/bash
# Plan W S1 NEURON references (2026-11-21): job files (make_ref_jobs.py) and ref runs
# (vc2010_axon_export.py ref), one process per (model, gate, dt).
# Usage: run_refs.sh OUTDIR NPROC [--run=MS] MODEL [MODEL ...]   (OUTDIR must not exist)
set -u
OUT="$1"; NP="$2"; shift 2
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT";; esac   # absolute: the commands below run in arbor/
W="$(cd "$(dirname "$0")" && pwd)"   # repo/arbor
PY="${NRN_PYTHON:-python3}"   # Python with NEURON (environment/README.md)
SPECS="${SPECS:-$W/data/specs}"   # node-level specs (setup_arbor.sh)
RHEO="${RHEO:-$(dirname "$W")/results/arbor/rheobase}"   # rheobase.py outputs (rheo_<MODEL>.json)
mkdir "$OUT" || exit 1
mkdir "$OUT/jobs" "$OUT/refs" "$OUT/logs"
echo "start $(date)"
"${PYTHON:-python3}" -I -B $W/make_ref_jobs.py $SPECS $RHEO $OUT/jobs "$@" || exit 1
for m in "$@"; do case "$m" in --*) continue;; esac; n=$(echo $m | tr ':' '_'); for g in V2 V1; do for dt in 0.001 0.005; do
  echo "cd $W && $PY -I -B vc2010_axon_export.py ref $m $OUT/jobs/jobs_${n}_${g}_${dt}.json $OUT/refs/ref_${n}_${g}_${dt}.npz > $OUT/logs/ref_${n}_${g}_${dt}.log 2>&1 && echo done $m $g $dt \$(date +%T) || echo FAILED $m $g $dt"
done; done; done > "$OUT/commands.txt"
xargs -P "$NP" -I{} sh -c "{}" < "$OUT/commands.txt"
echo "end $(date)"
