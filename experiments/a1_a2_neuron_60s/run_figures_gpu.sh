#!/bin/bash
# Starts figures_gpu.py detached, with $PYTHON (default python3; the GPU environment, environment/README.md),
# a fresh numba cache and no .pyc files. The log goes to a new file run_<stamp>.log in repo/runs/a1_a2_neuron_60s/.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TI="$(dirname "$(dirname "$HERE")")/neuron"   # repo/neuron
mkdir -p "$(dirname "$(dirname "$HERE")")/runs/a1_a2_neuron_60s"
LOG="$(dirname "$(dirname "$HERE")")/runs/a1_a2_neuron_60s/run_$(date +%Y%m%d_%H%M%S).log"
test ! -e "$LOG"
CACHE="$(mktemp -d)"
cd "$TI"
NUMBA_CACHE_DIR="$CACHE" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore nohup "${PYTHON:-python3}" -u \
  "$HERE/figures_gpu.py" > "$LOG" 2>&1 < /dev/null &
echo "started PID $! ; log $LOG ; numba cache $CACHE"
