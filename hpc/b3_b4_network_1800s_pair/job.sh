#!/bin/bash
# Slurm job script: runs one tinet.py command on one GPU. submit.sh submits it and sets the account, partition,
# GPU, memory, time and log file on the sbatch command line (from config.sh). Added 2026-10-26: a task that stops
# for its time limit (exit code 3, checkpoint saved) is submitted again from here when AUTO_RESUBMIT=1, and the task
# that writes the last missing output submits finish. 2026-10-27: after each task, `tinet.py next` says what to
# submit: the zoom tasks (planned once every coarse task has its output) or finish.
#SBATCH -J tinet
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -eo pipefail
T0=$(date +%s)                     # this script's start (the job's start if Slurm does not give it)
PKG="${SLURM_SUBMIT_DIR:?submit this with ./submit.sh}"
source "$PKG/config.sh"
if [ -n "$PY_MODULE" ]; then module load "$PY_MODULE"; fi
# Only tasks are array jobs. finish, submitted below from inside a task, inherits the task's SLURM_ARRAY_TASK_ID, which
# gave it --index and stopped it (Quartz, 2026-10-27); so every other command drops the variable.
if [ "$1" != task ]; then unset SLURM_ARRAY_TASK_ID; fi
TAG="${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
SCR="$(mktemp -d "${TMPDIR:-/tmp}/tinet_${TAG}_XXXXXX")"
trap 'rm -rf "$SCR"' EXIT
export NUMBA_CACHE_DIR="$SCR/numba" MPLCONFIGDIR="$SCR/mpl" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
echo "tinet job $TAG on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
ARGS=("$@")
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then ARGS+=(--index "$SLURM_ARRAY_TASK_ID"); fi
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
srun --ntasks=1 "$VENV/bin/python" -u "$PKG/tinet.py" "${ARGS[@]}" || RC=$?
if [ "$1" = task ]; then
  RUN="$2"
  I="$SLURM_ARRAY_TASK_ID"
  if [ "$RC" -eq 3 ]; then
    echo "$SLURM_JOB_ID $(date)" >> "$RUN/logs/jobs_task_$I.txt"
    N=$(wc -l < "$RUN/logs/jobs_task_$I.txt")
    if [ "$AUTO_RESUBMIT" = 1 ] && [ "$N" -lt "$MAX_JOBS_PER_TASK" ]; then
      cd "$PKG"
      J=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array="$I" \
          -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
      echo "task $I stopped for the time limit (checkpoint saved); job ${J%%;*} continues it"
      exit 0
    fi
    echo "task $I stopped for the time limit (checkpoint saved; $N stops so far); continue it with ./submit.sh missing $RUN"
    exit 3
  fi
  if [ "$RC" -eq 4 ]; then
    echo "task $I is run by another job; this job stops"
    exit 0
  fi
  if [ "$RC" -eq 0 ]; then
    N=$("$VENV/bin/python" "$PKG/tinet.py" next "$RUN" || echo error)   # 'zoom I,J,...', 'finish' or nothing
    cd "$PKG"
    case "$N" in
      zoom\ *)
        J=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array="${N#zoom }" \
            -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
        echo "every coarse task is complete: zoom tasks ${N#zoom } submitted (job ${J%%;*})";;
      finish)
        J=$(sbatch --parsable "${OPTS[@]}" -J tinet_finish --time="$TIME_FINISH" -o "$RUN/logs/finish_%j.out" \
            job.sh finish "$RUN")
        echo "every task is complete: finish job ${J%%;*}";;
      error)
        echo "tinet.py next failed; ./submit.sh missing $RUN plans the zoom or submits finish";;
    esac
  fi
fi
echo "job $TAG done (exit $RC), $(date)"
exit "$RC"
