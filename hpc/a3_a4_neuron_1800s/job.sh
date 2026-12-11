#!/bin/bash
# Slurm job script: runs one ti1800.py command on one GPU. submit.sh submits it and sets the account, partition, GPU,
# memory, time and log file on the sbatch command line (from config.sh).
#SBATCH -J ti1800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -eo pipefail
PKG="${SLURM_SUBMIT_DIR:?submit this with ./submit.sh}"
source "$PKG/config.sh"
if [ -n "$PY_MODULE" ]; then module load "$PY_MODULE"; fi
TAG="${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
SCR="$(mktemp -d "${TMPDIR:-/tmp}/ti1800_${TAG}_XXXXXX")"
trap 'rm -rf "$SCR"' EXIT
export NUMBA_CACHE_DIR="$SCR/numba" MPLCONFIGDIR="$SCR/mpl" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
echo "ti1800 job $TAG on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
ARGS=("$@")
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then ARGS+=(--index "$SLURM_ARRAY_TASK_ID"); fi
srun --ntasks=1 "$VENV/bin/python" -u "$PKG/ti1800.py" "${ARGS[@]}"
echo "job $TAG done, $(date)"
