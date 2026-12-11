#!/bin/bash
# Submits ti1800.py's Slurm jobs with the settings in config.sh (see README.md). Run it from a login node:
#   ./submit.sh check            one short GPU job: self-test against the CPU code, then timing estimates
#   ./submit.sh run              the whole run in a new folder RUN_BASE/run_<stamp>/: prep, then the array of tasks
#                                (grids and noisy-grid chunks), then finish; each starts only if the one before succeeded
#   ./submit.sh missing RUN_DIR  resubmits RUN_DIR's tasks that have no complete output, then finish
set -eo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
cd "$PKG"
# Some copy tools drop the scripts' execute bit or make the copy read-only (seen on IU's Quartz, 2026-10-23 and
# 2026-10-26); run as `bash submit.sh ...`, this restores the owner's write access and the scripts' execute bit.
chmod -R u+rwX "$PKG" 2>/dev/null || true
chmod u+x "$PKG"/*.sh 2>/dev/null || true
source ./config.sh
[ -n "$ACCOUNT" ] || { echo "Set ACCOUNT (your Slurm Account Name) in config.sh"; exit 1; }
[ -n "$PARTITION" ] || { echo "Set PARTITION in config.sh (Big Red 200: gpu; Quartz: v100, h100-single, h100-multi)"; exit 1; }
OPTS=(-A "$ACCOUNT" -p "$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS" --mem="$MEM")
if [ -n "$EMAIL" ]; then OPTS+=(--mail-user="$EMAIL" --mail-type=END,FAIL); fi
PY="$VENV/bin/python"
jid() { echo "${1%%;*}"; }

case "$1" in
  check)
    mkdir -p "$PKG/check_logs"
    J=$(jid "$(sbatch --parsable "${OPTS[@]}" -J ti1800_check --time="$TIME_CHECK" -o "$PKG/check_logs/check_%j.out" \
        job.sh check --chunk "$NOISY_CHUNK")")
    echo "check job $J; log $PKG/check_logs/check_$J.out"
    ;;
  run)
    RUN="$RUN_BASE/run_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_BASE"
    mkdir "$RUN"
    mkdir "$RUN/logs"
    NT=$("$PY" ti1800.py ntasks --chunk "$NOISY_CHUNK")
    J1=$(jid "$(sbatch --parsable "${OPTS[@]}" -J ti1800_prep --time="$TIME_PREP" -o "$RUN/logs/prep_%j.out" \
         job.sh prep "$RUN" --chunk "$NOISY_CHUNK")")
    J2=$(jid "$(sbatch --parsable "${OPTS[@]}" -J ti1800_task --time="$TIME_TASK" --array=0-$((NT - 1)) \
         --dependency=afterok:"$J1" -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")")
    J3=$(jid "$(sbatch --parsable "${OPTS[@]}" -J ti1800_finish --time="$TIME_FINISH" --dependency=afterok:"$J2" \
         -o "$RUN/logs/finish_%j.out" job.sh finish "$RUN")")
    echo "run folder: $RUN"
    echo "jobs: prep $J1 -> tasks $J2 (array 0-$((NT - 1))) -> finish $J3"
    echo "progress: $PY ti1800.py status $RUN"
    ;;
  missing)
    RUN="$(cd "${2:?usage: ./submit.sh missing RUN_DIR}" && pwd)"
    M=$("$PY" ti1800.py missing "$RUN")
    DEP=()
    if [ -n "$M" ]; then
      J2=$(jid "$(sbatch --parsable "${OPTS[@]}" -J ti1800_task --time="$TIME_TASK" --array="$M" \
           -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")")
      DEP=(--dependency=afterok:"$J2")
      echo "tasks $M resubmitted: job $J2"
    fi
    J3=$(jid "$(sbatch --parsable "${OPTS[@]}" -J ti1800_finish --time="$TIME_FINISH" "${DEP[@]}" \
         -o "$RUN/logs/finish_%j.out" job.sh finish "$RUN")")
    echo "finish: job $J3"
    ;;
  *)
    sed -n 2,7p "$0"
    exit 1
    ;;
esac
