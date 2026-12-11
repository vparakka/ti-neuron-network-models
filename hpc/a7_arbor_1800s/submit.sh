#!/bin/bash
# Submits ti_arbor1800.py's Slurm jobs with the settings in config.sh (see README.md). Run it from a login node:
#   ./submit.sh check            one short GPU job: GPU vs CPU self-test, save/restore test, time estimate
#   ./submit.sh run              a new run folder RUN_BASE/run_<stamp>/ and its task job (all 53 simulations on one
#                                GPU); a task stopped by its time limit continues from its checkpoint in a new job;
#                                finish follows (job.sh)
#   ./submit.sh missing RUN_DIR  continues RUN_DIR's task from its checkpoint, or submits finish if the task is
#                                complete and finish has not run
#   ./submit.sh status RUN_DIR   progress
set -eo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
cd "$PKG"
# Some copy tools drop the scripts' execute bit or make the copy read-only (seen on IU's Quartz, 2026-10-23 and
# 2026-10-26); run as `bash submit.sh ...`, this restores the owner's write access and the scripts' execute bit.
chmod -R u+rwX "$PKG" 2>/dev/null || true
chmod u+x "$PKG"/*.sh 2>/dev/null || true
source ./config.sh
[ -n "$ACCOUNT" ] || { echo "Set ACCOUNT (your Slurm Account Name) in config.sh"; exit 1; }
[ -n "$PARTITION" ] || { echo "Set PARTITION in config.sh (Quartz: h100-single, v100; Big Red 200: gpu)"; exit 1; }
# The environment's Python may need its module on the login node too (job.sh loads it in the jobs).
if [ -n "$PY_MODULE" ] && type module >/dev/null 2>&1; then module load "$PY_MODULE" || true; fi
OPTS=(-A "$ACCOUNT" -p "$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS" --mem="$MEM")
if [ -n "$EMAIL" ]; then OPTS+=(--mail-user="$EMAIL" --mail-type=END,FAIL); fi
PY="$VENV/bin/python"
export PYTHONDONTWRITEBYTECODE=1
# Each job ID comes from a plain assignment J=$(sbatch --parsable ...), so a failed sbatch stops this script (set -e);
# --parsable prints "jobid[;cluster]".

case "$1" in
  check)
    mkdir -p "$PKG/check_logs"
    J=$(sbatch --parsable "${OPTS[@]}" -J tiarb_check --time="$TIME_CHECK" -o "$PKG/check_logs/check_%j.out" \
        job.sh check --time-task "$TIME_TASK")
    J=${J%%;*}
    echo "check job $J; log $PKG/check_logs/check_$J.out"
    ;;
  run)
    RUN="$RUN_BASE/run_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_BASE"
    mkdir "$RUN"
    mkdir "$RUN/logs"
    "$PY" ti_arbor1800.py setup "$RUN" --ti "$TI_S"
    J=$(sbatch --parsable "${OPTS[@]}" -J tiarb_task --time="$TIME_TASK" -o "$RUN/logs/task_%j.out" \
        job.sh task "$RUN")
    J=${J%%;*}
    echo "run folder: $RUN ($TI_S s of TI)"
    echo "jobs: task $J; finish follows (job.sh)"
    echo "progress: $PY ti_arbor1800.py status $RUN   (or ./submit.sh status $RUN)"
    ;;
  missing)
    RUN="$(cd "${2:?usage: ./submit.sh missing RUN_DIR}" && pwd)"
    M=$("$PY" ti_arbor1800.py missing "$RUN")
    case "$M" in
      task)
        J=$(sbatch --parsable "${OPTS[@]}" -J tiarb_task --time="$TIME_TASK" -o "$RUN/logs/task_%j.out" \
            job.sh task "$RUN")
        echo "task submitted again: job ${J%%;*} (continues from its checkpoint; stops at once if another job runs it)";;
      finish)
        J=$(sbatch --parsable "${OPTS[@]}" -J tiarb_finish --time="$TIME_FINISH" -o "$RUN/logs/finish_%j.out" \
            job.sh finish "$RUN")
        echo "the task is complete: finish job ${J%%;*}";;
      *)
        echo "nothing to submit: the task and finish are complete";;
    esac
    ;;
  status)
    "$PY" ti_arbor1800.py status "${2:?usage: ./submit.sh status RUN_DIR}"
    ;;
  *)
    sed -n 2,10p "$0"
    exit 1
    ;;
esac
