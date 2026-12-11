#!/bin/bash
# Submits tinet.py's Slurm jobs with the settings in config.sh (see README.md). Run it from a login node:
#   ./submit.sh check            one short GPU job: self-test against NEURON, of the noise generator and of the
#                                STDP, then time estimates (when DT_MS, I_INJECT_NA and I_FS_NA are set)
#   ./submit.sh run              the whole run in a new folder RUN_BASE/run_<stamp>/: prep, then (if it succeeded)
#                                the array of coarse tasks; a task continues from its checkpoint in new jobs; when the
#                                coarse tasks are done the zoom tasks follow, then finish (job.sh, tinet.py next)
#   ./submit.sh missing RUN_DIR  submits RUN_DIR's tasks without a complete output again (each continues from its
#                                checkpoint); if every task is complete, the zoom (if not planned yet) or finish
#   ./submit.sh extend RUN_DIR TI_S   a new run folder RUN_BASE/run_<stamp>/ that continues every task of the finished
#                                run RUN_DIR from its final state to TI_S s of TI (no prep), then finish
#   ./submit.sh reps [OLD_RUN]   (2026-11-01) a new run folder RUN_BASE/run_<stamp>/: step 9 with REPS_N more
#                                repetitions at REPS_FIELDS (seeds from REPS_SEED0) and step 8 at STEP8_FIELDS from a
#                                perturbed burn-in, all from the burn-in of OLD_RUN (default in config.sh); then finish
#   ./submit.sh pair [OLD_RUN]   (2026-11-04) two new run folders RUN_BASE/run_<stamp>_stdp_on/ and _stdp_off/, each
#                                from the burn-in of OLD_RUN with PAIR_TI_S s of TI: step 8 at PAIR_FIELDS, the chaos
#                                reference (step 8 at PAIR_PERT_FIELDS from the perturbed burn-in) and step 9 with
#                                PAIR_N repetitions at PAIR_FIELDS (seeds from PAIR_SEED0, the same in both); then finish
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
# The environment's Python may need its module on the login node too (job.sh loads it in the jobs).
if [ -n "$PY_MODULE" ] && type module >/dev/null 2>&1; then module load "$PY_MODULE" || true; fi
OPTS=(-A "$ACCOUNT" -p "$PARTITION" --gpus-per-node="$GPUS" --cpus-per-task="$CPUS" --mem="$MEM")
if [ -n "$EMAIL" ]; then OPTS+=(--mail-user="$EMAIL" --mail-type=END,FAIL); fi
PY="$VENV/bin/python"
CH=(--chunk-grid "$GRID_CHUNK" --chunk-noisy "$NOISY_CHUNK")
TB=(--ti "$TI_S" --beats "$BEATS_HZ")
DI=()
if [ -n "$DT_MS" ] && [ -n "$I_INJECT_NA" ] && [ -n "$I_FS_NA" ]; then
  DI=(--dt "$DT_MS" --i-inject "$I_INJECT_NA" --i-fs "$I_FS_NA")
fi
# Each job ID comes from a plain assignment J=$(sbatch --parsable ...), so a failed sbatch stops this script (set -e);
# --parsable prints "jobid[;cluster]".

case "$1" in
  check)
    mkdir -p "$PKG/check_logs"
    J=$(sbatch --parsable "${OPTS[@]}" -J tinet_check --time="$TIME_CHECK" -o "$PKG/check_logs/check_%j.out" \
        job.sh check "${CH[@]}" "${DI[@]}" "${TB[@]}" --time-task "$TIME_TASK")
    J=${J%%;*}
    echo "check job $J; log $PKG/check_logs/check_$J.out"
    ;;
  run)
    [ -n "$DT_MS" ] || { echo "Set DT_MS (time step, ms) in config.sh"; exit 1; }
    [ -n "$I_INJECT_NA" ] || { echo "Set I_INJECT_NA (current per RS cell, nA) in config.sh"; exit 1; }
    [ -n "$I_FS_NA" ] || { echo "Set I_FS_NA (current per FS cell, nA) in config.sh"; exit 1; }
    RUN="$RUN_BASE/run_$(date +%Y%m%d_%H%M%S)"
    NT=$("$PY" tinet.py ntasks "${CH[@]}" --beats "$BEATS_HZ")
    mkdir -p "$RUN_BASE"
    mkdir "$RUN"
    mkdir "$RUN/logs"
    J1=$(sbatch --parsable "${OPTS[@]}" -J tinet_prep --time="$TIME_PREP" -o "$RUN/logs/prep_%j.out" \
         job.sh prep "$RUN" "${DI[@]}" "${CH[@]}" "${TB[@]}")
    J1=${J1%%;*}
    J2=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array=0-$((NT - 1)) \
         --dependency=afterok:"$J1" -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
    J2=${J2%%;*}
    echo "run folder: $RUN ($TI_S s of TI, beats $BEATS_HZ Hz, $NT coarse tasks)"
    echo "jobs: prep $J1 -> coarse tasks $J2 (array 0-$((NT - 1))); the zoom tasks and finish follow (job.sh)"
    echo "progress: $PY tinet.py status $RUN"
    ;;
  missing)
    RUN="$(cd "${2:?usage: ./submit.sh missing RUN_DIR}" && pwd)"
    M=$("$PY" tinet.py missing "$RUN")
    if [ -n "$M" ]; then
      rmdir "$RUN/finish_submitted" 2>/dev/null || true     # so that the last of these tasks submits finish
      J2=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array="$M" \
           -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
      J2=${J2%%;*}
      echo "tasks $M submitted again: job $J2 (each continues from its checkpoint; a job whose task another job"
      echo "is running stops at once; the zoom tasks or finish follow when they are done)"
    else
      N=$("$PY" tinet.py next "$RUN" --manual)                      # plans the zoom if it is not planned yet
      case "$N" in
        zoom\ *)
          J2=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array="${N#zoom }" \
               -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
          J2=${J2%%;*}
          echo "every coarse task is complete: zoom tasks ${N#zoom } submitted (job $J2)";;
        finish)
          J3=$(sbatch --parsable "${OPTS[@]}" -J tinet_finish --time="$TIME_FINISH" \
               -o "$RUN/logs/finish_%j.out" job.sh finish "$RUN")
          J3=${J3%%;*}
          echo "every task is complete: finish job $J3";;
        *)
          echo "nothing to submit (prep has not finished; ./submit.sh run starts a new run)";;
      esac
    fi
    ;;
  extend)
    OLD="$(cd "${2:?usage: ./submit.sh extend RUN_DIR TI_S}" && pwd)"
    TI_NEW="${3:?usage: ./submit.sh extend RUN_DIR TI_S}"
    RUN="$RUN_BASE/run_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_BASE"
    "$PY" tinet.py extend "$OLD" "$RUN" --ti "$TI_NEW"             # checks OLD, makes RUN (with logs/)
    NT=$("$PY" tinet.py ntasks --run "$RUN")
    J2=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array=0-$((NT - 1)) \
         -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
    J2=${J2%%;*}
    echo "run folder: $RUN ($OLD continued to $TI_NEW s of TI, $NT tasks)"
    echo "jobs: tasks $J2 (array 0-$((NT - 1))); finish follows (job.sh); the zoom of $OLD is kept"
    echo "progress: $PY tinet.py status $RUN"
    ;;
  reps)
    OLD="$(cd "${2:-$OLD_RUN}" && pwd)"
    RUN="$RUN_BASE/run_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_BASE"
    "$PY" tinet.py reps "$OLD" "$RUN" --fields "$REPS_FIELDS" --n-reps "$REPS_N" --seed0 "$REPS_SEED0" \
          --chunk-noisy "$NOISY_CHUNK" --step8-fields "$STEP8_FIELDS"  # checks OLD, makes RUN (with logs/)
    NT=$("$PY" tinet.py ntasks --run "$RUN")
    J2=$(sbatch --parsable "${OPTS[@]}" -J tinet_task --time="$TIME_TASK" --array=0-$((NT - 1)) \
         -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
    J2=${J2%%;*}
    echo "run folder: $RUN (step 9: $REPS_N repetitions at $REPS_FIELDS V/m; step 8 at ${STEP8_FIELDS:-no} V/m from the"
    echo "  perturbed burn-in; from the burn-in of $OLD; $NT tasks)"
    echo "jobs: tasks $J2 (array 0-$((NT - 1))); finish follows (job.sh)"
    echo "progress: $PY tinet.py status $RUN"
    ;;
  pair)
    OLD="$(cd "${2:-$OLD_RUN}" && pwd)"
    STAMP="$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN_BASE"
    for S in on off; do
      RUN="$RUN_BASE/run_${STAMP}_stdp_$S"
      "$PY" tinet.py pair "$OLD" "$RUN" --stdp "$S" --fields "$PAIR_FIELDS" --pert-fields "$PAIR_PERT_FIELDS" \
            --n-reps "$PAIR_N" --seed0 "$PAIR_SEED0" --chunk-noisy "$NOISY_CHUNK" --ti "$PAIR_TI_S"   # makes RUN
      NT=$("$PY" tinet.py ntasks --run "$RUN")
      J2=$(sbatch --parsable "${OPTS[@]}" -J "tinet_pair_$S" --time="$TIME_TASK" --array=0-$((NT - 1)) \
           -o "$RUN/logs/task_%A_%a.out" job.sh task "$RUN")
      J2=${J2%%;*}
      echo "run folder: $RUN (STDP $S, $PAIR_TI_S s of TI; step 8 at $PAIR_FIELDS V/m, chaos reference at"
      echo "  $PAIR_PERT_FIELDS V/m, step 9: $PAIR_N repetitions at $PAIR_FIELDS V/m; from the burn-in of $OLD; $NT tasks)"
      echo "jobs: tasks $J2 (array 0-$((NT - 1))); finish follows (job.sh)"
      echo "progress: $PY tinet.py status $RUN"
    done
    ;;
  *)
    sed -n 2,18p "$0"
    exit 1
    ;;
esac
