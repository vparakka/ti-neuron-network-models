#!/bin/bash
# Slurm job script: runs one ti_arbor1800.py command on one GPU. submit.sh submits it and sets the account, partition,
# GPU, memory, time and log file on the sbatch command line (from config.sh). A task that stops for its time limit
# (exit code 3, checkpoint saved) is submitted again from here when AUTO_RESUBMIT=1; a task that completes submits
# finish. (Layout of the 2026-11-04 pair package's job.sh, with one task instead of an array.)
#SBATCH -J tiarb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -eo pipefail
T0=$(date +%s)                     # this script's start (the job's start if Slurm does not give it)
PKG="${SLURM_SUBMIT_DIR:?submit this with ./submit.sh}"
source "$PKG/config.sh"
if [ -n "$PY_MODULE" ]; then module load "$PY_MODULE"; fi
unset SLURM_ARRAY_TASK_ID          # no array jobs in this package
TAG="${SLURM_JOB_ID}"
SCR="$(mktemp -d "${TMPDIR:-/tmp}/tiarb_${TAG}_XXXXXX")"
trap 'rm -rf "$SCR"' EXIT
export NUMBA_CACHE_DIR="$SCR/numba" MPLCONFIGDIR="$SCR/mpl" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
echo "ti_arbor1800 job $TAG on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
ARGS=("$@")
if [ "$1" = task ]; then
  LIMIT=$(timeout 60 squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -n 1 || true)   # this job's own limit
  [[ "$LIMIT" =~ ^([0-9]+-)?[0-9]+(:[0-9]+){0,2}$ ]] || LIMIT="$TIME_TASK"        # e.g. N/A, UNLIMITED or empty
  START="${SLURM_JOB_START_TIME:-}"                                               # s since 1970, if Slurm sets it
  [[ "$START" =~ ^[0-9]+$ ]] || START="$T0"
  ARGS+=(--time-limit "$LIMIT" --job-start "$START")
fi
OPTS=(-A "$ACCOUNT" -p "$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS" --mem="$MEM")
if [ -n "$EMAIL" ]; then OPTS+=(--mail-user="$EMAIL" --mail-type=FAIL); fi
RC=0
srun --ntasks=1 "$VENV/bin/python" -u "$PKG/ti_arbor1800.py" "${ARGS[@]}" || RC=$?
if [ "$1" = task ]; then
  RUN="$2"
  if [ "$RC" -eq 3 ]; then
    echo "$SLURM_JOB_ID $(date)" >> "$RUN/logs/jobs_task.txt"
    N=$(wc -l < "$RUN/logs/jobs_task.txt")
    if [ "$AUTO_RESUBMIT" = 1 ] && [ "$N" -lt "$MAX_JOBS" ]; then
      cd "$PKG"
      J=$(sbatch --parsable "${OPTS[@]}" -J tiarb_task --time="$TIME_TASK" -o "$RUN/logs/task_%j.out" \
          job.sh task "$RUN")
      echo "task stopped for the time limit (checkpoint saved); job ${J%%;*} continues it"
      exit 0
    fi
    echo "task stopped for the time limit (checkpoint saved; $N stops so far); continue it with ./submit.sh missing $RUN"
    exit 3
  fi
  if [ "$RC" -eq 4 ]; then
    echo "the task is run by another job; this job stops"
    exit 0
  fi
  if [ "$RC" -eq 0 ]; then
    cd "$PKG"
    J=$(sbatch --parsable "${OPTS[@]}" -J tiarb_finish --time="$TIME_FINISH" -o "$RUN/logs/finish_%j.out" \
        job.sh finish "$RUN")
    echo "the task is complete: finish job ${J%%;*}"
  fi
fi
echo "job $TAG done (exit $RC), $(date)"
exit "$RC"
