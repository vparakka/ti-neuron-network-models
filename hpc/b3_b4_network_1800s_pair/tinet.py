"""
tinet.py: the VC2010 network (TI_activity_network/vierling_claassen_2010_2026_10_13, noise-free network at 36 degC)
at its 40 Hz indefinite-firing current, with a resting current into the FS cells and STDP on the RS->RS synapses, TI
at the 20 Hz beat over a log sweep of field strengths and an automatic zoom where the firing rate takes off, as Slurm
GPU jobs on IU's Quartz or Big Red 200 (written 2026-10-27; see README.md).

2026-11-04 (iu_hpc_vc2010net_1800s_pair_2026_11_04, a copy of ../iu_hpc_vc2010net_stdp_reps_2026_11_01; PI request
passed on by the user: test whether the network shows the single-neuron result, 1800 s of TI at 0.5 and 1.0 V/m with
the cells at their 40 Hz baseline currents, with and without STDP; user's design choice: "Steps 8+9 + chaos ref"):
the command `pair` (./submit.sh pair) makes two run folders from the burn-in of OLD_RUN (as `reps`), one with STDP
on the RS->RS synapses and one with STDP off (the weights stay at the spec weights; run_ti(stdp=False)), each with
  - step 8 (currents, no noise, from the unperturbed burn-in) at PAIR_FIELDS (0, 0.5, 1.0 V/m): grid_parallel_baseline_000;
  - the chaos reference: step 8 at PAIR_PERT_FIELDS (0 V/m) from the burn-in with V of every node + N(0,
    STEP8_SIGMA_MV) mV from RandomState(STEP8_SEED) (as the 2026-11-01 step-8 rerun): grid_parallel_baseline_pert_000;
  - step 9 (currents + noise 0.05 nA / 3 ms) at PAIR_FIELDS, PAIR_N (100) repetitions each, settle seeds from
    PAIR_SEED0 (300001; the same seeds in both folders, so STDP on and off are paired by seed): noisy_000-002;
and PAIR_TI_S (1800) s of TI. Settings, currents (1.168 nA RS, 0.261 nA FS), dt (0.001 ms), beat (20 Hz) and noise
are OLD_RUN's. finish merges step 9 (no figures); the step-8 chunk files hold every spike time.

2026-11-01 (iu_hpc_vc2010net_stdp_reps_2026_11_01, a copy of ../iu_hpc_vc2010net_stdp_2026_10_27): the command `reps`
(./submit.sh reps [OLD_RUN]) makes a run of more step-9 repetitions at a few fields (user: 1,500 more at 0, 0.5 and
1.0 V/m; REPS_FIELDS, REPS_N), with new settle seeds from REPS_SEED0 on, from the burn-in of the finished run OLD_RUN
(run_20261028_154109: its burnin.npz must have the sha1 BURNIN_SHA1), with OLD_RUN's settings otherwise, so that its
repetitions can be pooled with OLD_RUN's 100. Such a run has only step-9 tasks, no zoom (zoom.json says so) and no
figures (finish merges the chunks only). Each step-9 chunk file also keeps the spike times of the 6 FS cells
(fs_spike_t_s, s from the TI onset, as the rates use them; fs_spike_ptr over (simulation, FS cell); fs_cells).
Everything else is unchanged.

2026-11-01, second change (user: the FS PLV at 0.0833 V/m, option 2 of the message to the PI): a reps run also reruns
step 8 (currents, no noise, STDP from the TI onset, one simulation per field) at STEP8_FIELDS (0.0833 and 0.1 V/m) from
the burn-in with V of every node + N(0, STEP8_SIGMA_MV) mV from RandomState(STEP8_SEED) (perturbed_start): the task
grid_parallel_baseline_000, task 0. Its chunk file also keeps the perturbation (perturb_dV_mV, perturb_sigma_mV,
perturb_seed); finish does not merge it (the analysis reads the chunk).

It is ../iu_hpc_vc2010net_sweep_2026_10_27/tinet.py with the second set of changes of 2026-10-27 (PI feedback passed
on by the user: a depolarizing current into the FS cells only, so that they fire about 10 Hz and have dynamic range
for TI, the LTS cells left as they are; STDP on the RS->RS synapses, with their mean strength plotted against time;
and the user's choices):
  - currents: prep takes the FS current, one for all FS cells (--i-fs; I_FS_NA in config.sh), with the RS current;
    the burn-in has both from t = 0, and the run stops unless the mean RS rate over the last 5 s is at least 40 Hz
    and the mean FS rate is above 0 and at most 5.7 Hz (FS_MAX_HZ: the LTS state). One FS current for all FS cells
    puts the network in one of two states: the LTS state (LTS cells about 46 Hz, FS cells nearly silent: FS mean
    <= 5.7 Hz at dt 0.005 ms) and, above a switch near 0.29 nA, the FS state (three FS cells at 92-120 Hz, the LTS
    cells silent); FS about 10 Hz is in neither. The user's choice (2026-10-27): one FS current, the LTS state with
    FS > 0, at the highest current before the switch. Steps 8 and 9 have both currents; step 6 none (the field alone);
  - STDP: the rule of TI_activity_network/simulator_v2_2026-10-04.py (pair-based, traces with tau 20 ms) on the 228
    RS->RS NetCons, with A+ 2%, A- 2.4% and w_max 2x of each NetCon's initial (spec) weight, w >= 0; plastic during
    the TI of every step (not in the burn-in or the settles), from the spec weights. The GPU code is
    model/vc2010_gpu_burnin_stdp.py and model/vc2010_gpu_noise_stdp.py (written by
    tools/make_stdp_modules.py), with a pre trace per NetCon, as each NetCon has its own delay;
  - outputs: every task also saves, per simulation, the mean RS->RS weight at 0, 1, 2, ... s of TI (RECORD_S), the
    final weight of each RS->RS NetCon and analysis_v2_2026-10-04.compute_weight_changes' measures (mean dw, its sd,
    the mean relative dw, the fractions potentiated and depressed: dw beyond DW_REL of the initial weight); finish
    merges them per step (coarse and zoom fields together), and figure 12 (model/plotting_net_stdp.py)
    plots the mean weight against time;
  - checkpoints and final states hold the weights, the traces and the weight series (model/net_resume.py),
    so a resumed or extended run continues the plasticity;
  - check: the NEURON self-test has a sixth case with the FS current (refs/selftest_nrn_dt0.005_2026_10_27.npz, made
    by tools/make_nrn_refs.py), and a new test compares the GPU's STDP with a CPU replay of the rule from the GPU
    run's own spikes.
The docstring of the sweep package's tinet.py follows.

It is ../iu_hpc_vc2010net_60s_20Hz_2026_10_26/tinet.py with the changes of 2026-10-27 (PI feedback passed on by the
user, and the user's choices):
  - steps 6, 8 and 9 run the fields 0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500 and 1000 V/m (COARSE_FIELDS;
    0 V/m is the reference of the rate changes); step 7 (perpendicular field) is not run;
  - zoom: when every coarse task has its output, `next` (job.sh runs it after each task) plans the zoom of each step
    from its coarse outputs. A population takes off at the first field whose population rate (the mean of its cells'
    rates; step 9: averaged over the repetitions) differs from its rate at 0 V/m by more than 1 Hz; the interval from
    the coarse field below to that field gets 5 fields, log-spaced (linear above 0 V/m), to 3 significant digits; the
    intervals of RS, FS and LTS count once each. The zoom tasks are added to the run (zoom.json, run_settings.json)
    and job.sh submits them; when every task is done, finish;
  - the fields of every step and stage are in run_settings.json (fields, zoom_fields). Step 9's seeds are numbered
    over this run's fields (run_grid_noisy's seed counter numbers its own fields): the coarse simulation (beat i,
    field j, repetition r) has s = 1 + (i * n_fields + j) * n_reps + r, the zoom simulation
    s = 100001 + (i * n_zoom_fields + j) * n_reps + r;
  - finish merges each step's coarse and zoom fields into one ascending field list (is_zoom marks the zoom fields);
    figures: model/plotting_net.py (no perpendicular figures, symmetric-log field axes);
  - defaults: 180 s of TI (TI_S), the coarse fields of a grid in one task (GRID_CHUNK 100), one field (its 100
    repetitions) per noisy task.
The docstring of the 60-s package's tinet.py follows (its step 7, field lists, seeds and finish are replaced as above).

It is ../iu_hpc_vc2010net_1800s_2026_10_21/ti1800net.py with the changes of 2026-10-26 (feedback passed on by the
user: 60 s of simulated time at each field strength, the 20 Hz beat only, each GPU one field strength; all state
variables saved at the end of the run, so that it can be continued if more time is needed, without running the first
60 s again):
  - the TI duration (--ti; TI_S in config.sh, 60 s) and the beats (--beats; BEATS_HZ in config.sh, 20 Hz) are set at
    prep and recorded in run_settings.json. A beat must be in run_grid's and in run_grid_noisy's beats. The grids keep
    all their fields and step 9 its 100 repetitions; each simulation keeps the seed it has in the full grid (all 12
    beats), so it is that grid's simulation;
  - chunks: 1 simulation per grid task (steps 6-8: one field per task) and 100 per noisy task (step 9: one field,
    with its 100 repetitions, per task) by default;
  - final states: when a task's run ends, it is saved once more (checkpoint of phase 'done': all state variables of
    every simulation, the event queues, the spikes still to be delivered, the noise generators, and the spikes of the
    whole TI) and kept in RUN_DIR/final_state/ (keep_final);
  - extend OLD_RUN NEW_RUN --ti T: a new run folder whose tasks continue those of OLD_RUN from their final states to
    T s of TI (model/net_extend_nostdp.py); its outputs are those of a run of T s from the start;
  - figures: model/plotting_net_nostdp.py (curves against the field where a run has one beat).
ti1800net.py's docstring follows; 1800 s there is the TI duration here.

It is TI_pyramidal/iu_hpc_2p12nA_1800s_2026_10_10/ti1800.py for the network (the user's choices of 2026-10-21):
  - dt and the current (a clamp at soma(0.5) of each of the 36 RS cells) are not set here: prep takes them
    (--dt, --i-inject; DT_MS and I_INJECT_NA in config.sh) and every later job reads them from run_settings.json;
  - the work is split into Slurm jobs:
      prep     steps 1 (network spec), 3 (burn-in, the 40 Hz scan's network protocol of
               rate40_vc2010: finitialize, the current from t = 0, 0.5 s + 20 s; the run stops if
               the mean RS rate over the last 5 s is below 40 Hz; the burned-in network state is saved and used
               by steps 8 and 9) and 5 (field-on dt check: protocol A of net_dtcheck at the 16 NET points
               against the stored 0.03125 us reference; reported only, the run continues either way)
      task i   steps 6-9 with run_grid_gpu's conditions and order (for f2, for E) and run_grid_noisy's
               seeds, each grid in chunks (each simulation is independent, so the chunks give the same
               simulations as one batch):
                 grid_parallel_k, grid_perpendicular_k   steps 6, 7: no current, 0.1 s settle from rest, field
                                                          along +y (the RS apical axis) / +x
                 grid_parallel_baseline_k                 step 8: the current, from the burned-in state, +y
                 noisy_k                                  step 9: the current and OU noise (0.05 nA, 3 ms) at
                                                          soma(0.5) of all 48 cells, from the burned-in state:
                                                          0.5 s noisy settle, then the TI, +y; cell c of
                                                          simulation s draws from RandomState([s, c]) in the
                                                          settle and RandomState([s + 1000000, c]) in the TI
      finish   the chunks merged per grid (grid_parallel.npz, grid_perpendicular.npz, grid_parallel_baseline.npz,
               grid_parallel_noisy.npz), then network versions of figures 1-11 (step 10)
  - outputs: steps 6-8 all spike times of all 48 cells (s from the TI onset), with each cell's rate and PLV;
    step 9 each cell's rate, spike count and spike-time sum (as ti1800.py's noisy chunks);
  - tasks resume (added 2026-10-26 at the user's request): a task saves a checkpoint every 30 min and 15 min before
    its job's time limit (--time-limit, --job-start: job.sh passes the job's limit and start), then stops with exit
    code 3; job.sh submits it again and the new job continues from the checkpoint (model/net_resume_nostdp.py),
    with the spikes of an uninterrupted run. A job that finds its task locked by a job that may still be running
    stops with exit code 4. When a task writes the last missing output, job.sh submits finish.
Steps 2 (validation) and 4 (Na-removed control) are skipped, as in ti1800.py. model/ holds the model files; their
sha1 sums are checked against MANIFEST.tsv at every start.

Usage (job.sh runs these; ntasks, status, missing, next and extend need no GPU):
  tinet.py check [--dt DT --i-inject I --i-fs F] [--ti T] [--beats B] [--chunk-grid N] [--chunk-noisy N]
                 [--bench-seconds S] [--time-task T]
                 self-test against NEURON, the noise generator, the STDP replay, then (with --dt, --i-inject, --i-fs)
                 time estimates of the coarse tasks and of the largest zoom (with --time-task, the jobs per task)
  tinet.py ntasks [--beats B] [--chunk-grid N] [--chunk-noisy N] | ntasks --run RUN_DIR   number of (coarse) tasks
  tinet.py prep RUN_DIR --dt DT --i-inject I --i-fs F [--ti T] [--beats B] [--chunk-grid N] [--chunk-noisy N]
                                                            steps 1, 3, 5
  tinet.py task RUN_DIR --index I [--time-limit T]          one grid chunk or one noisy-grid chunk
  tinet.py next RUN_DIR [--manual]                          after a task: 'zoom I,J,...' (zoom tasks to submit),
                                                            'finish' (to submit) or nothing
  tinet.py finish RUN_DIR                                   merge, figures
  tinet.py status RUN_DIR | missing RUN_DIR                 progress | tasks to run (again)
  tinet.py extend OLD_RUN NEW_RUN --ti T                    a run folder that continues OLD_RUN to T s of TI
--ti (prep) is the TI duration (TI_S in config.sh; default 180 s) and --beats the beats (BEATS_HZ; default 20).
--n-reps (prep, ntasks) changes the noisy grid's repetitions; --ckpt-every and --stop-after (task) change the
checkpoint interval and stop a task after S s. They are for short test runs only (defaults: 100, 1800 s, none).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import zipfile

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'model')
sys.path.insert(0, MODEL)

TI_DURATION_S = 180.0    # s of TI per simulation (2026-10-27, PI feedback; the 60-s package: 60 s)
BEATS_RUN = '20'         # beats run (Hz, comma-separated; 2026-10-26: the 20 Hz beat only)
N_REPS = 100             # step 9 as ti1800.py: 100 reps, noise 0.05 nA, tau 3.0 ms
NOISE_AMP, NOISE_TAU = 0.05, 3.0
GRID_CHUNK = 100         # simulations per grid task (steps 6, 8): a grid's coarse fields in one task (2026-10-27)
NOISY_CHUNK = 100        # simulations per noisy-grid task (step 9): one field, its N_REPS repetitions, per task
SETTLE_GRID = 0.1        # s, run_grid's field-free settle from rest (step 6)
SETTLE_NOISY = 0.5       # s, run_grid_noisy's noisy settle
BURN_SETTLE, BURN_RUN, BURN_LATE = 0.5, 20.0, 5.0   # s, rate40_common SETTLE, RUN, LATE
NET_RS_MIN = 40.0        # Hz, mean RS rate over the last BURN_LATE s (rate40_vc2010.NET_RS_MIN)
FS_MAX_HZ = 5.7          # Hz, the mean FS rate over the last BURN_LATE s must be above 0 and at most this: the LTS
                         # state (2026-10-27, user)
RECORD_S = 1.0           # s of TI between the recorded mean RS->RS weights (2026-10-27, user)
DW_REL = 2e-6            # potentiated / depressed: dw beyond DW_REL of the initial weight (2026-10-27; the original's
                         # 1e-6 nS of its 0.5 nS, analysis_v2_2026-10-04.compute_weight_changes)
STDP_TEST = dict(E=[0.0, 300.0, 800.0], settle_s=0.1, ti_s=0.3, record_s=0.05)   # check's STDP replay (2026-10-27)
EE_KEYS = ('ee_mean', 'ee_final', 'ee_mean_dw', 'ee_std_dw', 'ee_mean_rel_dw', 'ee_frac_pot', 'ee_frac_dep')
PROGRESS_S = 300         # s between progress lines (run_grid_gpu.PROGRESS_S)
CKPT_S = 1800            # s between a task's checkpoints (added 2026-10-26)
MARGIN_S = 900           # s before the job's time limit at which a task saves its checkpoint and stops
MIN_RUN_S = 60           # a time limit must leave a task at least this many s of work in each job
EXIT_RESUME, EXIT_BUSY = 3, 4   # exit codes: stopped for the time limit (checkpoint saved); task run by another job
GRIDS = ['grid_parallel', 'grid_parallel_baseline']   # steps 6, 8 (their .npz names); step 7 not run (2026-10-27)
ORIENT = {'grid_parallel': 'parallel', 'grid_parallel_baseline': 'parallel'}
STEP = {'grid_parallel': 6, 'grid_parallel_baseline': 8, 'noisy': 9}
NOISY_FILE = 'grid_parallel_noisy.npz'
# run_grid_gpu's carrier and beats (run_grid, run_grid_noisy; checked locally against its source, see
# README.md); its field lists are replaced by the log sweep of 2026-10-27
F1 = 1000.0
BEATS = np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)
NOISY_BEATS = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160], dtype=float)
COARSE_FIELDS = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]  # V/m, steps 6, 8, 9
ZOOM_DHZ = 1.0           # Hz: takeoff = the first field whose population rate differs from the 0 V/m rate by more
ZOOM_N = 5               # zoom fields per interval (from the coarse field below the takeoff to the takeoff field)
ZOOM_SEED0 = 100001      # step 9: first settle seed of the zoom simulations (the coarse ones start at 1)
REPS_FIELDS = '0,0.5,1'  # V/m: the fields of a reps run (user, 2026-11-01)
REPS_N = 1500            # repetitions per field of a reps run (user, 2026-11-01)
REPS_SEED0 = 200001      # first settle seed of a reps run (OLD_RUN's: 1-1400 coarse, 100001-100500 zoom)
REPS_OLD = dict(i_inject_nA=1.168, i_fs_nA=0.261, dt_ms=0.001, ti_duration_s=180.0, beats_hz=[20.0], n_reps=100)
BURNIN_SHA1 = 'e14400f7884f601e69b59ace04bf0bb4f442e6ce'   # run_20261028_154109/burnin.npz (2026-11-01)
STEP8_FIELDS = '0.0833,0.1'   # V/m: the step-8 rerun of a reps run, from a perturbed burn-in (user, 2026-11-01)
STEP8_SIGMA_MV = 0.1          # SD of the perturbation of V at every node (mV)
STEP8_SEED = 20261101         # RandomState seed of the perturbation
PAIR_FIELDS = '0,0.5,1'       # V/m: steps 8 and 9 of a pair run (2026-11-04, PI via the user: 0.5 and 1.0 V/m; 0 = control)
PAIR_PERT_FIELDS = '0'        # V/m: the chaos reference of a pair run, step 8 from the perturbed burn-in (user, 2026-11-04)
PAIR_N = 100                  # step-9 repetitions per field of a pair run (as ti1800.py's step 9)
PAIR_SEED0 = 300001           # first settle seed of a pair run (used before: 1-1400, 100001-100500, 200001-204500)
PAIR_TI_S = 1800.0            # s of TI of a pair run (as ti1800.py)
SELFTEST = os.path.join(MODEL, 'refs', 'selftest_nrn_dt0.005_2026_10_27.npz')   # 2026-10-27: + an FS case
SELFTEST_MS = 100.0      # ms after the TI onset up to which GPU and NEURON spike trains must be identical
POPS = ('RS', 'FS', 'LTS')


def log(msg=''):
    print(msg, flush=True)


def stamp():
    return time.strftime('%Y%m%d_%H%M%S')


def verify_manifest():
    """sha1 of every model file against MANIFEST.tsv; stops on any difference. Returns the number of files."""
    bad, n = [], 0
    with open(os.path.join(HERE, 'MANIFEST.tsv')) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            name, sha1 = line.rstrip('\n').split('\t')[:2]
            n += 1
            p = os.path.join(MODEL, name)
            if not os.path.isfile(p) or hashlib.sha1(open(p, 'rb').read()).hexdigest() != sha1:
                bad.append(name)
    if bad or n == 0:
        raise SystemExit(f'tinet.py: model files differ from MANIFEST.tsv: {bad or "no entries"}')
    return n


def setup():
    """Checks the model files, loads the network spec. Returns (spec, net_run module)."""
    verify_manifest()
    import vc2010_gpu as g0
    import net_run as NR
    sp = g0.load_spec(os.path.join(MODEL, 'spec_NET.npz'))
    ct = NR.cell_types(sp)
    if sp['C'] != 48 or [int(np.sum(ct == p)) for p in range(3)] != [36, 6, 6] or \
            float(sp['raw']['celsius']) != 36.0:
        raise RuntimeError('spec_NET.npz is not the 48-cell VC2010 network at 36 degC')
    return sp, NR


def stdp_on(st):
    """2026-11-04: STDP on the RS->RS synapses during the TI (every run before the pair runs: on)."""
    return bool(st.get('stdp_on', True))


def stdp_word(st):
    return 'STDP on the RS->RS synapses' if stdp_on(st) else 'STDP OFF (fixed spec weights)'


def spec_cell_types():
    with np.load(os.path.join(MODEL, 'spec_NET.npz'), allow_pickle=False) as d:
        return np.array([int(x) for x in d['cell_type']])


def parse_beats(s):
    """'20' or '20,40' -> [20.0] or [20.0, 40.0] (ascending); each beat must be in BEATS and in NOISY_BEATS."""
    try:
        beats = sorted({float(x) for x in str(s).split(',') if x.strip()})
    except ValueError:
        raise SystemExit(f'tinet.py: cannot read the beats {s!r} (Hz, comma-separated)')
    bad = [b for b in beats if b not in BEATS or b not in NOISY_BEATS]
    if not beats or bad:
        raise SystemExit(f'tinet.py: beats {bad or s!r} are not in both run_grid\'s {BEATS.tolist()} and '
                         f'run_grid_noisy\'s {NOISY_BEATS.tolist()}')
    return beats


def coarse_fields():
    """{step: the coarse fields} for the grids of GRIDS and 'noisy' (2026-10-27)."""
    return {k: list(COARSE_FIELDS) for k in GRIDS + ['noisy']}


def step_fields(st, key, stage):
    """The fields (V/m) of step `key` (a grid of GRIDS or 'noisy') in stage 'coarse' or 'zoom', from run_settings.json
    (the zoom fields are there once `next` has planned them)."""
    if stage == 'pert':                          # 2026-11-04: a pair run's chaos reference
        return np.array((st.get('pert_fields') or {}).get(key, []), dtype=float)
    return np.array(st['fields'][key] if stage == 'coarse' else (st.get('zoom_fields') or {}).get(key, []),
                    dtype=float)


def grid_conditions(beats, E):
    """The beats of BEATS in `beats`, the fields E, and the per-simulation f2 and E of a grid over them, in run_grid's
    order (for f2, for E)."""
    bf = BEATS[np.isin(BEATS, beats)]
    E = np.asarray(E, dtype=float)
    return bf, E, np.repeat(F1 + bf, len(E)), np.tile(E, len(bf))


def noisy_conditions(n_reps, beats, E, seed0):
    """Step 9's simulations over the fields E, in run_grid_noisy's order (beat, field, rep): f2, E and settle seed of
    each; s = seed0 + (i_beat * n_fields + j_field) * n_reps + rep (2026-10-27: seed0 1 for the coarse fields,
    ZOOM_SEED0 for the zoom fields; run_grid_noisy's seed counter numbers its own fields). The TI's seeds are
    s + 1000000, so s stays below that."""
    bf = NOISY_BEATS[np.isin(NOISY_BEATS, beats)]
    E = np.asarray(E, dtype=float)
    n = len(bf) * len(E) * n_reps
    if n and seed0 + n > 1000000:
        raise ValueError(f'step 9 seeds {seed0}-{seed0 + n - 1} reach the TI seeds (s + 1000000)')
    return np.repeat(F1 + bf, len(E) * n_reps), np.tile(np.repeat(E, n_reps), len(bf)), list(range(seed0, seed0 + n))


def chunk_names(prefix, n_sims, chunk):
    return [f'{prefix}_{k:03d}' for k in range(math.ceil(n_sims / chunk))]


def task_names(chunk_grid, chunk_noisy, n_reps, beats, fields, stage='coarse'):
    """The array tasks of one stage over the fields {step: fields}: each grid of GRIDS in chunks of chunk_grid
    simulations, then step 9 in chunks of chunk_noisy; the zoom tasks have '_zoom' in their names (2026-10-27)."""
    sfx = {'coarse': '', 'zoom': '_zoom', 'pert': '_pert'}[stage]     # 'pert': a pair run's chaos reference (2026-11-04)
    names = []
    for g in GRIDS:
        names += chunk_names(g + sfx, len(grid_conditions(beats, fields.get(g, []))[2]), chunk_grid)
    n = len(noisy_conditions(n_reps, beats, fields.get('noisy', []), 1)[2])
    return names + chunk_names('noisy' + sfx, n, chunk_noisy)


def split(name):
    base, k = name.rsplit('_', 1)
    return base, int(k)


def parse_task(name):
    """(step: a grid of GRIDS or 'noisy', stage: 'coarse' or 'zoom', chunk index) of a task name (2026-10-27)."""
    base, k = split(name)
    if base.endswith('_pert'):                   # 2026-11-04: a pair run's chaos reference
        return base[:-5], 'pert', k
    return (base[:-5], 'zoom', k) if base.endswith('_zoom') else (base, 'coarse', k)


def stage_tasks(st, key, stage):
    """The tasks of step `key` in one stage, in chunk order."""
    return sorted((n for n in st['tasks'] if parse_task(n)[:2] == (key, stage)), key=lambda n: parse_task(n)[2])


def task_output(run, name):
    if name.startswith('noisy_'):
        return os.path.join(run, 'results', 'noisy_chunks', name + '.npz')
    return os.path.join(run, 'results', 'grid_chunks', name + '.npz')


def complete(path, ti):
    """True if path is a readable .npz of a run with ti s of TI."""
    try:
        with np.load(path, allow_pickle=False) as d:
            return abs(float(d['ti_duration_s']) - float(ti)) < 1e-9
    except Exception:
        return False


def load_settings(run):
    p = os.path.join(run, 'run_settings.json')
    if not os.path.isfile(p):
        raise SystemExit(f'tinet.py: no run_settings.json in {run} (prep has not run there)')
    with open(p) as f:
        return json.load(f)


def prep_done(run):
    return os.path.isfile(os.path.join(run, 'prep_done.json'))


def load_burn(run):
    """(state dict for net_run.load_state, summary dict) of the prep's burn-in."""
    with np.load(os.path.join(run, 'burnin.npz'), allow_pickle=False) as d:
        state = {k[6:]: d[k] for k in d.files if k.startswith('state_')}
        summ = {k[5:]: d[k] for k in d.files if k.startswith('burn_')}
    return state, summ


def perturbed_start(state, p, n):
    """2026-11-01: (the burn-in state with V of each of its n nodes + N(0, p['sigma_mV']) mV from
    RandomState(p['seed']), that dV) for a reps run's step 8."""
    import vc2010_gpu as g0
    if state['ST'].shape != (1, g0.NV, n):
        raise RuntimeError(f'burn-in ST {state["ST"].shape} is not (1, {g0.NV}, {n})')
    dv = np.random.RandomState(p['seed']).normal(0.0, p['sigma_mV'], n)
    out = dict(state, ST=state['ST'].copy())
    out['ST'][0, g0.V] += dv
    return out, dv


def burn_fields(summ):
    """Burn-in details for the merged .npz files, prefixed 'burnin_' (as run_grid's _burnin_fields)."""
    return {f'burnin_{k}': np.asarray(v) for k, v in summ.items()}


def pop_counts(n, ct):
    return [int(sum(x for x, q in zip(n, ct) if q == p)) for p in range(3)]


def stdp_settings(sp, NR):
    """2026-10-27: the STDP of this package, for run_settings.json."""
    par = NR.gb.STDP_DEFAULT
    tab = NR.gb.stdp_tables(sp, par)
    return dict(rule='TI_activity_network/simulator_v2_2026-10-04.py (as v1): pair-based, with traces that decay as '
                     'exp(-dt/tau); at the delivery of an RS->RS event: its pre trace += 1, w = max(w - a_minus * w0 * '
                     'post trace, 0); at a spike of the postsynaptic cell: its post trace += 1, then each incoming '
                     'w = min(w + a_plus * w0 * pre trace, w_max * w0); w0: the NetCon\'s spec weight; a pre trace per '
                     'NetCon (each has its own delay)',
                synapses='RS->RS NetCons (presynaptic cell and the cell of the target synapse both RS)',
                n_netcons=int(len(tab['ee'])), n_pairs=len(set(zip(tab['pre'].tolist(), tab['post'].tolist()))),
                a_plus=par['a_plus'], a_minus=par['a_minus'], w_max=par['w_max'], tau_ms=par['tau'],
                w0_range_uS=[float(tab['W0'].min()), float(tab['W0'].max())],
                when='during the TI of steps 6, 8 and 9, from the spec weights (not in the burn-in or the settles)',
                record_s=RECORD_S, dw_rel=DW_REL,
                kernels='model/vc2010_gpu_burnin_stdp.py, model/vc2010_gpu_noise_stdp.py')


def stdp_replay(sp, tab, spikes, t_on, n_ti, rec, dt, par):
    """2026-10-27: CPU replay of the GPU code's STDP (vc2010_gpu_burnin_stdp's docstring) for one
    simulation, from its spike times (ms, the settle's and the TI's), the NetCon delays and the kernel's time grid
    (t += dt/2 twice per step; an event te = spike + delay is delivered at the first step with te <= t + dt/2). In
    each step: the spikes of the step (post trace += 1, potentiation), the decay, the deliveries (pre trace += 1,
    depression). Returns the mean weight at 0, rec, 2 rec, ... steps and at the end, the final weights, and the
    numbers of RS->RS events and of RS spikes."""
    import vc2010_gpu as g0
    eps = g0.SPIKE_EPS
    ncd = np.asarray(sp['NCD'], float)
    ee, pre, post = tab['ee'], tab['pre'], tab['post']
    eap, eam, ewx = tab['EAP'][:len(ee)], tab['EAM'][:len(ee)], tab['EWX'][:len(ee)]
    edec = np.exp(-dt / par['tau'])
    tn, tns = float(t_on), np.empty(n_ti)
    for n in range(n_ti):
        h = tn + .5 * dt
        tn = h + .5 * dt
        tns[n] = tn
    tms = tns + .5 * dt
    tm0 = float(t_on) + .5 * dt
    post_at = [[] for _ in range(n_ti)]
    for c in np.unique(post):
        s = np.asarray(spikes[c])
        idx = np.searchsorted(tns + eps, s)
        ok = (idx < n_ti) & (s > float(t_on) + eps)          # a spike at the onset step belongs to the settle
        for i, si in zip(idx[ok], s[ok]):
            if tns[i] + eps != si:
                raise RuntimeError('a spike off the time grid')
            post_at[i].append(int(c))
    ev_at = [[] for _ in range(n_ti)]
    for e in range(len(ee)):
        te = np.asarray(spikes[pre[e]]) + ncd[ee[e]]
        te = te[(te > tm0) & (te <= tms[-1])]
        for i in np.searchsorted(tms, te, side='left'):
            ev_at[i].append(e)
    inc = {int(c): np.flatnonzero(post == c) for c in np.unique(post)}
    cells = np.array(sorted(inc))
    w, pr, po = tab['W0'].astype(float).copy(), np.zeros(len(ee)), np.zeros(sp['C'])
    ser = [w.mean()]
    for n in range(n_ti):
        for c in post_at[n]:
            po[c] += 1.0
            for e in inc[c]:
                w[e] = min(w[e] + eap[e] * pr[e], ewx[e])
        po[cells] *= edec
        pr *= edec
        for e in ev_at[n]:
            pr[e] += 1.0
            w[e] = max(w[e] - eam[e] * po[post[e]], 0.0)
        if (n + 1) % rec == 0 or n + 1 == n_ti:
            ser.append(w.mean())
    return np.array(ser), w, sum(len(x) for x in ev_at), sum(len(x) for x in post_at)


def first_divergence(st, sc, gpu_spikes, C):
    """gpu_burnin_validate.first_divergence: the first time (ms) at which the spike trains of NEURON
    (times st, cells sc) and of the GPU (gpu_spikes[cell]) part (> 1e-6 ms); inf if they never do."""
    sc = sc.astype(int)
    first, n_n, n_g = np.inf, [], []
    for c in range(C):
        a = np.sort(st[sc == c])
        g = np.asarray(gpu_spikes[c])
        n_n.append(len(a))
        n_g.append(len(g))
        m = min(len(a), len(g))
        bad = np.flatnonzero(np.abs(a[:m] - g[:m]) > 1e-6)
        if bad.size:
            first = min(first, float(min(a[bad[0]], g[bad[0]])))
        elif len(a) != len(g):
            first = min(first, float((a if len(a) > len(g) else g)[m]))
    return first, n_n, n_g


def ou_noise(n_steps, dt, sigma, tau, seed=None):
    """TI_pyramidal simulator._generate_ou_noise (code copied), for the check."""
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
    white = rng.randn(n_steps)
    c = np.sqrt(2.0 * dt / tau) * sigma
    decay = 1.0 - dt / tau
    noise = np.empty(n_steps)
    noise[0] = c * white[0]
    for k in range(1, n_steps):
        noise[k] = decay * noise[k - 1] + c * white[k]
    return noise


# ---------------------------------------------------------------------------------------------------------------
def cmd_check(a):
    """Self-test of the GPU code against NEURON (stored references), the noise generator against numpy, the GPU's STDP
    against a CPU replay (2026-10-27), then (with --dt, --i-inject and --i-fs) a timing run that estimates each task's
    time at --ti s of TI."""
    sp, NR = setup()
    import numba
    import vc2010_gpu_noise_stdp as gn
    info = NR.device_info()
    log(f'Host {socket.gethostname()}, Python {platform.python_version()}, numpy {np.__version__}, '
        f'numba {numba.__version__}, numba-cuda {info["numba_cuda"]}')
    log(f'GPU {info["gpu_name"]} (compute capability {info["gpu_cc"]})')
    try:
        from numba import cuda
        log(f'CUDA driver {cuda.cudadrv.driver.driver.get_version()}, CUDA runtime {cuda.runtime.get_version()}')
    except Exception as e:
        log(f'CUDA versions not available: {e}')
    ct = NR.cell_types(sp)
    log(f'Network: {sp["C"]} cells (RS/FS/LTS {pop_counts(np.ones(sp["C"]), ct)}), {sp["N"]} nodes, '
        f'{sp["K"]} NetCons, shortest delay {sp["min_delay"]} ms, {float(sp["raw"]["celsius"]):g} degC')

    ref = np.load(SELFTEST, allow_pickle=False)
    dt_ref, run_s = float(ref['dt']), float(ref['run_s'])
    log(f"\n1. Self-test: GPU fp64 (net_run with vc2010_gpu_burnin_stdp / "
        f"vc2010_gpu_noise_stdp, STDP off) vs NEURON (refs/{os.path.basename(SELFTEST)}), dt = {dt_ref} ms, "
        f"settle then {run_s:g} s of TI")
    ok = True
    for k, (beat, E, ii, seed, settle, ifs) in enumerate(ref['cases']):
        noisy = seed >= 0
        r = NR.run_ti(sp, dt_ref, 1, run_s, E=[E], f2=[F1 + beat], axis='parallel', i_rs=ii, settle_s=settle,
                      noise=(float(ref['noise_amp']), float(ref['noise_tau'])) if noisy else None,
                      seeds=[int(seed)] if noisy else None, keep_settle=True, i_fs=ifs)
        first, n_n, n_g = first_divergence(ref[f'spk_t_{k}'], ref[f'spk_c_{k}'], r['spikes'][0], sp['C'])
        t_on = float(ref[f't_on_{k}'])
        good = first > t_on + SELFTEST_MS and abs(float(r['t_on'][0]) - t_on) < 1e-6
        ok = ok and good
        log(f'  beat {beat:5.0f} Hz  E {E:6.1f} V/m  I {ii:.6f} nA  I_FS {ifs:.4f} nA  seed '
            f'{int(seed) if noisy else None}, settle {settle:g} s: spikes RS/FS/LTS NEURON {pop_counts(n_n, ct)}, GPU '
            f'{pop_counts(n_g, ct)}; identical until {first:.3f} ms (TI onset {t_on:.3f} ms)  '
            f'{"ok" if good else "FAIL"}')
    log(f'  Self-test {"passed" if ok else "FAILED"} (limit: identical spike trains, within 1e-6 ms, up to '
        f'{SELFTEST_MS:g} ms after the TI onset; the network is chaotic, so later rounding differences can grow, '
        f'as in gate G2 of gpu_burnin_validate)')
    if not ok:
        sys.exit(1)

    log("\n2. Noise: the GPU generator vs numpy's RandomState.randn; the GPU's OU noise vs _generate_ou_noise")
    C, n = sp['C'], 2000
    seeds = [[s, c] for s in (7, 1000007) for c in range(C)]
    g = gn.gpu_randn(seeds, n)
    w = np.array([np.random.RandomState(sd).randn(n) for sd in seeds])
    dw = float(np.max(np.abs(g - w)))
    bt = NR.make_batch(sp, 2, dt_ref, noise=(NOISE_AMP, NOISE_TAU))
    bt.set_noise_seeds([7, 8])
    NR.advance(bt, n, NR.Spikes(bt))
    ou_g = bt.OU.copy_to_host().reshape(2, C)
    ou_r = np.array([[ou_noise(n, dt_ref, NOISE_AMP, NOISE_TAU, [s, c])[-1] for c in range(C)] for s in (7, 8)])
    dou = float(np.max(np.abs(ou_g - ou_r)))
    good = dw <= 1e-12 and dou <= 1e-12
    log(f'  {len(seeds)} generators x {n} Gaussians: largest |GPU - numpy| {dw:.3g}; OU noise after {n} steps '
        f'(2 x {C} cells): largest |GPU - numpy| {dou:.3g} nA  {"ok" if good else "FAIL"} (limit 1e-12)')
    if not good:
        sys.exit(1)

    log(f"\n3. STDP: the GPU's RS->RS weights against a CPU replay of the rule from the GPU run's own spikes "
        f"({float(ref['i_ref']):g} nA per RS cell, {float(ref['i_fs_ref']):g} nA per FS cell, dt = {dt_ref} ms, "
        f"{STDP_TEST['settle_s']:g} s settle, {STDP_TEST['ti_s']:g} s of TI at 20 Hz)")
    E3 = STDP_TEST['E']
    r = NR.run_ti(sp, dt_ref, len(E3), STDP_TEST['ti_s'], E=E3, f2=np.full(len(E3), F1 + 20.0), axis='parallel',
                  i_rs=float(ref['i_ref']), i_fs=float(ref['i_fs_ref']), settle_s=STDP_TEST['settle_s'],
                  keep_settle=True, stdp=True, record_s=STDP_TEST['record_s'])
    tab = NR.gb.stdp_tables(sp, NR.gb.STDP_DEFAULT)
    n_ti, rec = NR.steps(STDP_TEST['ti_s'], dt_ref), NR.steps(STDP_TEST['record_s'], dt_ref)
    lim = 1e-12 * float(tab['W0'].mean())
    good = True
    for b, E in enumerate(E3):
        ser, w, n_ev, n_post = stdp_replay(sp, tab, r['spikes'][b], r['t_on'][b], n_ti, rec, dt_ref,
                                           NR.gb.STDP_DEFAULT)
        d_ser = float(np.max(np.abs(ser - r['ee_mean'][b]))) if len(ser) == len(r['ee_t']) else float('inf')
        d_w = float(np.max(np.abs(w - r['ee_final'][b])))
        g = d_ser <= lim and d_w <= lim and n_ev > 0 and n_post > 0
        good = good and g
        log(f'  E {E:6.1f} V/m: {n_ev} RS->RS events and {n_post} RS spikes in the TI; mean weight '
            f'{100 * (w.mean() / tab["W0"].mean() - 1):+.3f}%; largest |GPU - CPU| {max(d_ser, d_w):.3g} uS  '
            f'{"ok" if g else "FAIL"}')
    log(f'  STDP test {"passed" if good else "FAILED"} (limit {lim:.3g} uS, 1e-12 of the mean initial weight; '
        f'{len(tab["W0"])} RS->RS NetCons)')
    if not good:
        sys.exit(1)

    if a.dt is None or a.i_inject is None or a.i_fs is None:
        log('\n4. Timing: skipped (set DT_MS, I_INJECT_NA and I_FS_NA in config.sh, or pass --dt, --i-inject and '
            '--i-fs)')
        return
    dt, ii, ifs, T, beats = float(a.dt), float(a.i_inject), float(a.i_fs), a.bench_seconds, parse_beats(a.beats)
    log(f'\n4. Timing at dt = {dt} ms, {ii} nA per RS cell and {ifs} nA per FS cell, STDP on: {T:g} s of TI per '
        f'simulation; estimates scale this linearly to {a.ti:g} s; beats {", ".join(f"{b:g}" for b in beats)} Hz')
    log(f'  per batch: spike buffer {NR.spike_cap(sp, dt)} spikes per cell, event queue {NR.qcap_bound(sp, dt)} '
        f'events per cell, {NR.kmax(sp, dt)} steps per launch at most')
    f2n, En, sdn = noisy_conditions(N_REPS, beats, COARSE_FIELDS, 1)
    n_grid = {g: len(grid_conditions(beats, COARSE_FIELDS)[2]) for g in GRIDS}
    n_zoom = len(POPS) * ZOOM_N * len(beats)           # the largest zoom of a step: an interval for each population

    def timed(B, kind, label):
        if kind == 'noisy':
            kw = dict(E=En[:B], f2=f2n[:B], noise=(NOISE_AMP, NOISE_TAU), seeds=sdn[:B])
        else:
            kw = dict(E=np.full(B, 100.0), f2=np.full(B, F1 + 20.0))
        t0 = time.time()
        NR.run_ti(sp, dt, B, 0.001, axis='parallel', i_rs=ii, i_fs=ifs, stdp=True, record_s=RECORD_S, **kw)
        tc = time.time() - t0                                                  # (the 0.001 s run compiles)
        t0 = time.time()
        r = NR.run_ti(sp, dt, B, T, axis='parallel', i_rs=ii, i_fs=ifs, stdp=True, record_s=RECORD_S, **kw)
        el = time.time() - t0
        log(f'  {label}: {B} simulations x {T:g} s in {el:.1f} s (compile and 1 ms run first: {tc:.1f} s); '
            f'GPU memory {r["device_bytes"] / 1e9:.2f} GB')
        return el

    t_1 = timed(1, 'grid', 'burn-in size of prep (1 sim)')
    t_16 = timed(16, 'grid', 'dt-check size of prep (16 sims)')
    ngs = min(a.chunk_grid, n_grid['grid_parallel_baseline'])
    t_g = timed(ngs, 'grid', f'grid chunk (steps 6, 8, {ngs} sims)')
    nzs = min(a.chunk_grid, n_zoom)
    t_z = timed(nzs, 'grid', f'largest zoom chunk of step 6 or 8 ({nzs} sims)')
    nn = min(a.chunk_noisy, len(sdn))
    t_n = timed(nn, 'noisy', f'noisy-grid chunk (step 9, {nn} sims)')
    ti = a.ti
    ng = {g: math.ceil(n_grid[g] / a.chunk_grid) for g in GRIDS}
    nnoisy = math.ceil(len(sdn) / a.chunk_noisy)
    nzg, nzn = math.ceil(n_zoom / a.chunk_grid), math.ceil(n_zoom * N_REPS / a.chunk_noisy)
    est = [('prep (burn-in 20.5 s + dt check)', t_1 * (BURN_SETTLE + BURN_RUN) / T + t_16 * 1.1 / T),
           (f'each grid_parallel chunk ({ng["grid_parallel"]} chunks)', t_g * (ti + SETTLE_GRID) / T),
           (f'each grid_parallel_baseline chunk ({ng["grid_parallel_baseline"]} chunks)', t_g * ti / T),
           (f'each noisy chunk ({nnoisy} chunks of up to {nn})', t_n * (ti + SETTLE_NOISY) / T),
           (f'each zoom chunk of step 6 or 8 (largest zoom: {nzg} chunks each)', t_z * (ti + SETTLE_GRID) / T)]
    log(f'  {sum(ng.values()) + nnoisy} coarse tasks: {", ".join(f"{g} {ng[g]}" for g in GRIDS)}, noisy {nnoisy} '
        f'({sum(n_grid.values()) + len(sdn)} simulations); the zoom adds at most {2 * nzg + nzn} tasks '
        f'({len(POPS) * len(beats)} intervals of {ZOOM_N} fields per step)')
    log(f'  Estimated time per task at {ti:g} s of TI (linear extrapolation; plus a few minutes of start-up):')
    for k, v in est:
        log(f'    {k}: about {v / 3600:.1f} h')
    gpu_c = (est[0][1] + ng['grid_parallel'] * est[1][1] + ng['grid_parallel_baseline'] * est[2][1]
             + nnoisy * est[3][1]) / 3600
    gpu_z = (2 * nzg * est[4][1] + nzn * est[3][1]) / 3600
    log(f'  GPU hours: about {gpu_c:.0f} for prep and the coarse tasks, at most about {gpu_z:.0f} more for the zoom '
        f'(estimates; the last chunk of each grid is smaller, and the zoom is smaller when populations take off in '
        f'the same interval or not at all)')
    longest = max(v for _, v in est[1:])
    log(f'  Longest task: about {longest / 3600:.1f} h. TIME_TASK must be within the partition limit (sinfo -p '
        f'PARTITION -o "%P %l"); a longer task saves a checkpoint {MARGIN_S // 60} min before its job\'s limit and '
        f'continues in a new job. TIME_PREP must cover the prep estimate.')
    try:
        lim = slurm_seconds(a.time_task) if a.time_task else None
    except ValueError:
        lim = None
        log(f'  TIME_TASK {a.time_task!r} cannot be read: no estimate of the jobs per task')
    if lim is not None and lim - MARGIN_S >= MIN_RUN_S:
        log(f'  With TIME_TASK = {a.time_task}, a job works on its task for up to {(lim - MARGIN_S) / 3600:.2f} h: '
            f'about {math.ceil(longest / (lim - MARGIN_S))} jobs for the longest task (MAX_JOBS_PER_TASK in config.sh '
            f'must be above that). Smaller chunks give more, shorter tasks with the same results.')


def cmd_ntasks(a):
    if a.run:
        print(len(load_settings(os.path.abspath(a.run))['tasks']))
    else:
        print(len(task_names(a.chunk_grid, a.chunk_noisy, a.n_reps, parse_beats(a.beats), coarse_fields())))


def dt_check(sp, NR, dt, res):
    """Protocol A of net_dtcheck at the 16 NET points of points_A_proposed.json against the stored reference
    (dtcheck_A_20261016_174218/reference.npz, dt 0.03125 us); saved to results/dtcheck_field_on.npz."""
    import net_dtcheck as dc
    with open(os.path.join(MODEL, 'points_A_proposed.json')) as f:
        points = [tuple(p) for p in json.load(f)['NET']]
    with np.load(os.path.join(MODEL, 'reference.npz'), allow_pickle=False) as r:
        ref, dt_ref, fracs = r['counts_NET'], float(r['dt_ref']), r['fracs']
    if dt_ref != dc.DT_REF or list(fracs) != [0.0] + list(dc.SHIFTS) or ref.shape != (len(points), len(fracs), 3):
        raise RuntimeError('reference.npz does not match net_dtcheck')
    at, wall = dc.run_points(sp, points, dt)
    ev = dc.evaluate(ref, at)
    log(dc.table('NET', points, ev, [0, 1, 2]))
    okp = ev['ok'].all(axis=1)
    out = os.path.join(res, 'dtcheck_field_on.npz')
    with open(out, 'xb') as fh:
        np.savez(fh, model='NET', dt=dt, dt_ref=dc.DT_REF, tol_method=dc.TOL_METHOD, rel_floor=dc.REL_FLOOR,
                 shifts=np.array(dc.SHIFTS), f1=dc.F1, run=dc.RUN, discard=dc.DISCARD, settle_a=dc.SETTLE_A,
                 a_orientation=np.array([p[0] for p in points]), a_beat=np.array([p[1] for p in points]),
                 a_E=np.array([p[2] for p in points]), populations=np.array(dc.POPS), a_n_ref=ev['n_ref'],
                 a_n_ref_shift=ev['n_ref_shift'], a_n_dt=ev['n_dt'], a_tol=ev['tol'], a_diff=ev['diff'],
                 a_ok=ev['ok'], passed=ev['passed'], gpu_wall_s=wall, reported_only=True)
    return dict(passed=bool(ev['passed']), n_ok=int(okp.sum()), n_points=len(points), file=out)


def cmd_prep(a):
    run = os.path.abspath(a.run_dir)
    if not os.path.isdir(run):
        raise SystemExit(f'tinet.py: {run} does not exist')
    beats = parse_beats(a.beats)
    if not a.ti > 0:
        raise SystemExit(f'tinet.py: the TI duration {a.ti} s must be positive')
    res = os.path.join(run, 'results')
    os.makedirs(res)                             # exist_ok=False: a run folder is used once
    sp, NR = setup()
    import numba
    dt, ii, ifs = float(a.dt), float(a.i_inject), float(a.i_fs)
    if not dt > 0 or NR.kmax(sp, dt) < 1:
        raise SystemExit(f'tinet.py: dt {dt} ms must be positive and below the shortest delay')
    fields = coarse_fields()
    names = task_names(a.chunk_grid, a.chunk_noisy, a.n_reps, beats, fields)
    if noisy_conditions(a.n_reps, beats, COARSE_FIELDS, 1)[2][-1] >= ZOOM_SEED0:
        raise SystemExit(f'tinet.py: the coarse step-9 seeds reach the zoom seeds ({ZOOM_SEED0})')
    settings = dict(dt_ms=dt, i_inject_nA=ii, i_inject_where='IClamp at soma(0.5) of each of the 36 RS cells',
                    i_fs_nA=ifs, i_fs_where='IClamp at soma(0.5) of each of the 6 FS cells (burn-in, steps 8 and 9; '
                                            '2026-10-27)',
                    ti_duration_s=float(a.ti), beats_hz=beats, n_reps=a.n_reps, noise_amp=NOISE_AMP,
                    noise_tau=NOISE_TAU, noise_where='soma(0.5) of all 48 cells (step 9)',
                    noise_seeds='cell c of simulation s: RandomState([s, c]) (settle), RandomState([s + 1000000, c]) '
                                '(TI); s = seed0 + (i_beat * n_fields + j_field) * n_reps + rep over the fields of the '
                                'stage, seed0 1 (coarse) or 100001 (zoom) (2026-10-27)',
                    noise_seed0=dict(coarse=1, zoom=ZOOM_SEED0), fields=fields, zoom_fields=None,
                    zoom_rule=f'per step, beat and population: the first field whose population rate (step 9: '
                              f'averaged over the repetitions) differs from the rate at 0 V/m by more than '
                              f'{ZOOM_DHZ:g} Hz takes off; {ZOOM_N} fields between the coarse field below it and it, '
                              f'log-spaced (linear above 0 V/m), 3 significant digits; an interval counts once',
                    chunk_grid=a.chunk_grid, chunk_noisy=a.chunk_noisy, tasks=names,
                    spike_cap=NR.spike_cap(sp, dt), qcap=NR.qcap_bound(sp, dt), kmax=NR.kmax(sp, dt),
                    steps_run=[1, 3, 5, 6, 8, 9, 10], steps_skipped=[2, 4, 7], precision='fp64',
                    burn_in=dict(settle_s=BURN_SETTLE, run_s=BURN_RUN, late_s=BURN_LATE, rs_min_hz=NET_RS_MIN,
                                 fs_above_hz=0.0, fs_max_hz=FS_MAX_HZ,
                                 fs_rule='0 < mean FS rate <= fs_max_hz: the LTS state (user, 2026-10-27)'),
                    stdp=stdp_settings(sp, NR),
                    dt_check='protocol A, 16 NET points vs the 0.03125 us reference of dtcheck_A_20261016_174218; '
                             'reported only (user, 2026-10-21)',
                    celsius=float(sp['raw']['celsius']), n_cells=int(sp['C']),
                    final_states='each task\'s run saved at its end in final_state/ (all state variables and its '
                                 'spikes; ./submit.sh extend continues it)',
                    source='iu_hpc_vc2010net_sweep_2026_10_27/tinet.py (log field sweep and zoom, steps 6, 8, 9) '
                           'with the FS current and STDP on the RS->RS synapses (2026-10-27)',
                    model_files=verify_manifest(), created=time.strftime('%Y-%m-%d %H:%M:%S'),
                    host=socket.gethostname(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                    python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                    **NR.device_info())
    with open(os.path.join(run, 'run_settings.json'), 'x') as f:
        json.dump(settings, f, indent=1)

    log('=' * 60)
    log(f'VC2010 network, {ii} nA per RS cell, {ifs} nA per FS cell, STDP on the RS->RS synapses, {a.ti:g} s of TI '
        f'per simulation, beats {", ".join(f"{b:g}" for b in beats)} Hz: prep (steps 1, 3, 5)')
    log(f'  dt = {dt} ms, GPU precision fp64, spike buffer {settings["spike_cap"]} and event queue '
        f'{settings["qcap"]} per cell, GPU {settings["gpu_name"]}')
    log(f'  run folder {run}; {len(names)} coarse tasks follow (the zoom tasks are added when they are done)')
    log('=' * 60)
    ct = NR.cell_types(sp)
    log('\n[1/10] Network spec...')
    log(f'  {sp["C"]} cells (RS/FS/LTS {pop_counts(np.ones(sp["C"]), ct)}), {sp["N"]} nodes, {sp["K"]} NetCons, '
        f'{float(sp["raw"]["celsius"]):g} degC')
    log('\n[2/10] Validation: skipped (as ti1800.py)')
    log(f'\n[3/10] Burn-in at {ii} nA per RS cell and {ifs} nA per FS cell, dt = {dt} ms ({BURN_SETTLE:g} s + '
        f'{BURN_RUN:g} s, rate40 protocol; no STDP)...')
    t0 = time.time()
    state, summ, spk = NR.burn_in(sp, dt, ii, BURN_SETTLE, BURN_RUN, BURN_LATE, progress=PROGRESS_S, log=log,
                                  i_fs=ifs)
    log(f'  mean RS rate over the last {BURN_LATE:g} s: {summ["rs_rate"]:.3f} Hz (RS cells {summ["rs_rate_min"]:.1f}-'
        f'{summ["rs_rate_max"]:.1f}, FS {summ["fs_rate"]:.1f}, LTS {summ["lts_rate"]:.1f} Hz); {time.time() - t0:.1f}s')
    ptr = np.concatenate([[0], np.cumsum([len(s) for s in spk])]).astype(np.int64)
    tmp = os.path.join(run, 'burnin.tmp.npz')
    np.savez(tmp, **{'state_' + k: v for k, v in state.items()},
             **{'burn_' + k: np.asarray(v) for k, v in summ.items()}, burn_dt_ms=dt, burn_i_inject_nA=ii,
             burn_i_fs_nA=ifs,
             burn_settle_s=BURN_SETTLE, burn_run_s=BURN_RUN, burn_late_s=BURN_LATE,
             spike_t_ms=np.concatenate(spk) if ptr[-1] else np.zeros(0), spike_ptr=ptr)
    os.replace(tmp, os.path.join(run, 'burnin.npz'))
    if summ['rs_rate'] < NET_RS_MIN:
        raise RuntimeError(f'the mean RS rate over the last {BURN_LATE:g} s is {summ["rs_rate"]:.3f} Hz, below '
                           f'{NET_RS_MIN:g} Hz: {ii} nA is not a 40 Hz current at dt = {dt} ms (burnin.npz kept)')
    if not 0.0 < summ['fs_rate'] <= FS_MAX_HZ:
        raise RuntimeError(f'the mean FS rate over the last {BURN_LATE:g} s is {summ["fs_rate"]:.3f} Hz, not above 0 '
                           f'and at most {FS_MAX_HZ:g} Hz (the LTS state): {ifs} nA per FS cell does not give the FS '
                           f'resting rate at dt = {dt} ms with {ii} nA per RS cell (burnin.npz kept)')
    log('\n[4/10] Na-removed control: skipped (as ti1800.py)')
    log(f'\n[5/10] Field-on dt check at dt = {dt} ms (protocol A, NET points; reported only)...')
    t0 = time.time()
    chk = dt_check(sp, NR, dt, res)
    log(f'  dt check {"passed" if chk["passed"] else "FAILED"}: {chk["n_ok"]} of {chk["n_points"]} points; '
        f'{"" if chk["passed"] else "reported only, the run continues (user, 2026-10-21); "}{time.time() - t0:.1f}s; '
        f'{chk["file"]}')
    with open(os.path.join(run, 'prep_done.json'), 'x') as f:
        json.dump(dict(t_burn_s=BURN_SETTLE + BURN_RUN, rs_rate_late_hz=summ['rs_rate'],
                       rs_rate_min_hz=summ['rs_rate_min'], rs_rate_max_hz=summ['rs_rate_max'],
                       fs_rate_late_hz=summ['fs_rate'], lts_rate_late_hz=summ['lts_rate'],
                       dt_check_passed=chk['passed'], dt_check_points_ok=chk['n_ok'],
                       finished=time.strftime('%Y-%m-%d %H:%M:%S')), f, indent=1)
    log(f'\nprep done; tasks: {", ".join(f"{i} {n}" for i, n in enumerate(names))}')


def slurm_seconds(s):
    """Slurm time limit (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS) in s, as rate2iu.py; None if unlimited."""
    if s.strip().upper() in ('', 'UNLIMITED', 'INFINITE', 'NOT_SET'):
        return None
    d, rest = s.split('-', 1) if '-' in s else (None, s)
    p = [int(x) for x in rest.split(':')]
    if d is not None:
        h, m, sec = (p + [0, 0])[:3]
        return int(d) * 86400 + h * 3600 + m * 60 + sec
    if len(p) == 1:
        return p[0] * 60
    if len(p) == 2:
        return p[0] * 60 + p[1]
    return p[0] * 3600 + p[1] * 60 + p[2]


def ckpt_file(run, name):
    return os.path.join(run, 'ckpt', name + '.npz')


def ckpt_meta(path):
    """The record of a task's checkpoint (phase, fraction done, jobs, time saved), or None."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z['meta']))
    except Exception:
        return None


def remove_ckpt(run, name):
    """Deletes a task's checkpoint, its spike segments, their temporary files and the remains of its locks (a file or
    folder that another job removed first is skipped)."""
    ck = ckpt_file(run, name)
    for p in glob.glob(ck[:-4] + '.*npz') + [ck]:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    for p in glob.glob(ck[:-4] + '.lock.dead_*') + glob.glob(ck[:-4] + '.lock.new_*'):
        shutil.rmtree(p, ignore_errors=True)


def final_file(run, name):
    """The task's final state (added 2026-10-26): its last checkpoint, of phase 'done'."""
    return os.path.join(run, 'final_state', name + '.npz')


def seg_file(path, k):
    """Spike segment k of the checkpoint at path (net_resume.seg_path)."""
    return '%s.seg%04d.npz' % (path[:-4], k)


def final_ok(run, name):
    """True if the task's final state is complete: the checkpoint of phase 'done' and the spike segments of its TI."""
    fin = final_file(run, name)
    m = ckpt_meta(fin)
    return m is not None and m['phase'] == 'done' and \
        all(os.path.isfile(seg_file(fin, k)) for k in range(m['seg0'], m['n_seg']))


def keep_final(run, name):
    """Moves the task's checkpoint of phase 'done' (saved when its run ended) and the spike segments of its TI from
    ckpt/ to final_state/: the segments first, the checkpoint last, so that a final state is there only when it is
    complete; a move that another job made first is skipped. Then deletes what is left of the task in ckpt/
    (remove_ckpt). Returns final_ok."""
    ck, fin = ckpt_file(run, name), final_file(run, name)
    if not os.path.exists(fin):
        m = ckpt_meta(ck)
        if m is None or m['phase'] != 'done':
            log(f'  {name}: no final state (ckpt/ has no checkpoint of the finished run)')
            return False
        os.makedirs(os.path.dirname(fin), exist_ok=True)
        for k in range(m['seg0'], m['n_seg']):
            try:
                os.replace(seg_file(ck, k), seg_file(fin, k))
            except FileNotFoundError:
                pass
        try:
            os.replace(ck, fin)
        except FileNotFoundError:
            pass
    remove_ckpt(run, name)
    ok = final_ok(run, name)
    log(f'  {name}: final state {"kept in " + fin if ok else "INCOMPLETE (this task cannot be extended)"}')
    return ok


def recoverable(run, name):
    """True if the task's final state is not complete but ckpt/ holds its checkpoint of phase 'done' (a job stopped
    between writing the output and keep_final): its task, run again, completes the final state."""
    m = ckpt_meta(ckpt_file(run, name))
    return not final_ok(run, name) and m is not None and m['phase'] == 'done'


def _copy(src, dst):
    """src to dst under a temporary name, then renamed."""
    tmp = dst[:-4] + '.tmp.npz'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def copy_final(old, run, name):
    """The final state of task `name` of run `old` into this run's ckpt/ (the segments first, the checkpoint last), as
    the start of its extension."""
    src, ck = final_file(old, name), ckpt_file(run, name)
    if not final_ok(old, name):
        raise SystemExit(f'tinet.py: {old} has no complete final state of {name}')
    m = ckpt_meta(src)
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    for k in range(m['seg0'], m['n_seg']):
        _copy(seg_file(src, k), seg_file(ck, k))
    _copy(src, ck)
    log(f'  {name}: final state of the {m["par"]["ti_s"]:g} s run copied from {src}')


def slurm_job_alive(job):
    """Whether Slurm lists the job as running (or starting, stopping, finishing). A job that squeue no longer knows
    ('Invalid job id') is not running; if squeue gives no answer (not found, time-out, another error), the job counts
    as running, so that no job takes over a task that may still be running (review of 2026-10-26)."""
    try:
        r = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%T'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return True
    if r.returncode:
        return 'invalid job id' not in (r.stdout + r.stderr).lower()
    return any(x in ('RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'STOPPED', 'SIGNALING', 'STAGE_OUT',
                     'RESIZING') for x in r.stdout.split())


def lock_alive(owner):
    """Whether the job that holds a lock may still run: a Slurm job (slurm_job_alive), or for a lock taken outside
    Slurm ('local-<host>-<pid>', test runs) a process on this host; a process on another host counts as running."""
    if not owner.startswith('local-'):
        return slurm_job_alive(owner)
    host, pid = owner[6:].rsplit('-', 1)
    if host != socket.gethostname():
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (OSError, ValueError):
        return True
    return True


def take_lock(run, name):
    """The task's lock (review of 2026-10-26): a folder ckpt/<task>.lock with the owner's job ID in the file owner. It
    is made under a temporary name and renamed into place; rename is atomic and fails onto a folder that is not empty,
    so of jobs that start together only one gets the lock. If the lock's job may still be running (Slurm lists it, or
    squeue gives no answer), this job stops with exit code 4. A lock whose job no longer runs is renamed to
    <task>.lock.dead_<job>_<inode of its owner file>, a name that only that lock can take, and then taken."""
    d = os.path.join(run, 'ckpt', name + '.lock')
    os.makedirs(os.path.dirname(d), exist_ok=True)
    me = os.environ.get('SLURM_JOB_ID') or 'local-%s-%d' % (socket.gethostname(), os.getpid())
    tmp = '%s.new_%s' % (d, me)
    for _ in range(5):
        os.makedirs(tmp, exist_ok=True)
        with open(os.path.join(tmp, 'owner'), 'w') as f:
            f.write(me)
        try:
            os.rename(tmp, d)
            return d
        except OSError:
            pass
        try:
            with open(os.path.join(d, 'owner')) as f:
                other, ino = f.read().strip(), os.fstat(f.fileno()).st_ino
        except OSError:
            continue                                  # the lock was moved away meanwhile: try again
        if other == me:                               # this job, requeued by Slurm under its own ID
            shutil.rmtree(tmp, ignore_errors=True)
            return d
        if lock_alive(other):
            shutil.rmtree(tmp, ignore_errors=True)
            log(f'tinet.py: {name} is locked by job {other}, which may still be running; this job stops')
            sys.exit(EXIT_BUSY)
        try:
            os.rename(d, '%s.dead_%s_%d' % (d, other, ino))
            log(f'  {name}: the lock of job {other}, which no longer runs, was set aside')
        except OSError:
            pass                                      # another job set it aside first
    shutil.rmtree(tmp, ignore_errors=True)
    log(f'tinet.py: could not take the lock of {name}; this job stops')
    sys.exit(EXIT_BUSY)


def release_lock(d):
    shutil.rmtree(d, ignore_errors=True)


def run_ti_task(run, name, a, deadline, sp, **kw):
    """net_run.run_ti for one task, resumable (model/net_resume.py, with the STDP weights, traces and
    weight series; kw: run_ti's arguments): continues
    from the task's checkpoint if there is one, saves one every --ckpt-every s, and stops at deadline (or after
    --stop-after s) with a checkpoint. A checkpoint with a shorter TI is the final state of the run this one extends:
    the run continues from it (model/net_extend.py). When the run ends, it is saved once more (the final
    state, phase 'done'; cmd_task keeps it). Returns run_ti's dict with elapsed_s and jobs over all of the task's
    jobs, or None after a stop."""
    import net_extend as RX
    ck = ckpt_file(run, name)
    t0 = time.time()
    r = RX.TIRun(sp, **kw)
    info = dict(elapsed_s=0.0, jobs=[])
    if os.path.exists(ck):
        m = ckpt_meta(ck)
        if m is not None and m['par']['ti_s'] != r.par['ti_s']:
            info = r.extend_from(ck)
            log(f'  continues the {m["par"]["ti_s"]:g} s run from its final state ({len(info["jobs"])} job(s) so '
                f'far): {100 * r.fraction():.1f}% of the steps of {r.par["ti_s"]:g} s done')
        else:
            info = r.restore(ck)
            log(f'  resumed from {ck}: {100 * r.fraction():.1f}% of the steps done in {len(info["jobs"])} job(s)')
    info['jobs'].append(os.environ.get('SLURM_JOB_ID', 'local'))

    def save():
        r.save(ck, dict(info, elapsed_s=info['elapsed_s'] + time.time() - t0))
        log(f'  checkpoint {stamp()}: {100 * r.fraction():.1f}% of the steps done')

    if not r.go(deadline, save, a.ckpt_every, stop_after=a.stop_after, progress_s=PROGRESS_S, log=log, label=name):
        return None
    save()                                       # the final state (phase 'done'), kept by cmd_task
    res = r.result()
    res.update(elapsed_s=info['elapsed_s'] + time.time() - t0, jobs=len(info['jobs']))
    return res


def _rel_s(res):
    """Spike times of run_ti's result in s from each simulation's TI onset."""
    return [[(s - t) / 1000.0 for s in cells] for cells, t in zip(res['spikes'], res['t_on'])]


def stdp_outputs(res):
    """2026-10-27: the RS->RS weights of a task's run: the mean weight of each simulation at 0, RECORD_S, 2 RECORD_S,
    ... s of TI (ee_t, ee_mean; uS), the final weight of each NetCon (ee_final; ee_spec: the initial weights) and
    analysis_v2_2026-10-04.compute_weight_changes' measures per simulation (potentiated, depressed: dw beyond DW_REL
    of the initial weight)."""
    w0, wf = np.asarray(res['ee_spec'], float), np.asarray(res['ee_final'], float)
    dw = wf - w0
    return dict(ee_t=np.asarray(res['ee_t'], float), ee_mean=np.asarray(res['ee_mean'], float), ee_final=wf,
                ee_spec=w0, ee_mean_dw=dw.mean(axis=1), ee_std_dw=dw.std(axis=1),
                ee_mean_rel_dw=(dw / w0).mean(axis=1), ee_frac_pot=(dw > DW_REL * w0).mean(axis=1),
                ee_frac_dep=(dw < -DW_REL * w0).mean(axis=1))


def log_stdp(so, ti):
    rel = 100 * (so['ee_mean'][:, -1] / so['ee_spec'].mean() - 1)
    log(f'  RS->RS weights after {ti:g} s of TI: mean weight {rel.min():+.2f}% to {rel.max():+.2f}% of the initial '
        f'mean over the simulations; on average {100 * so["ee_frac_pot"].mean():.1f}% of the NetCons potentiated, '
        f'{100 * so["ee_frac_dep"].mean():.1f}% depressed')


def grid_chunk(run, st, name, sp, NR, burn, a, deadline):
    """Simulations k*chunk to (k+1)*chunk - 1 of grid g, as run_grid / run_grid_with_current. Returns False if the
    job stopped for its time limit (checkpoint saved), True when the chunk file is written."""
    from analysis_duration import compute_firing_rate, compute_plv
    g, stage, k = parse_task(name)
    beats, E_fields, f2s, Es = grid_conditions(st['beats_hz'], step_fields(st, g, stage))
    total, chunk, ti = len(f2s), st['chunk_grid'], st['ti_duration_s']
    lo, hi = k * chunk, min(total, (k + 1) * chunk)
    base = g == 'grid_parallel_baseline'
    cur = f' + baseline currents {st["i_inject_nA"]:.6f} nA (RS), {st["i_fs_nA"]:.4f} nA (FS)' if base else ''
    log(f'Grid search (GPU): {ORIENT[g]}{cur}, {stdp_word(st)}, {stage} simulations {lo}-{hi - 1} of '
        f'{total}, {ti:g} s each')
    ro = st.get('reps_of') or {}
    # 2026-11-01: a reps run's step 8 starts from the perturbed burn-in; 2026-11-04: in a pair run only the 'pert'
    # stage does (its 'coarse' step 8 starts from the burn-in itself)
    p8 = (ro.get('pert') if stage == 'pert' else ro.get('step8')) if base else None
    start, extra = (burn[0] if base else None), {}
    if p8:                                       # 2026-11-01: a reps run's step 8, from a perturbed burn-in
        start, dv = perturbed_start(burn[0], p8, sp['N'])
        extra = dict(perturb_dV_mV=dv, perturb_sigma_mV=p8['sigma_mV'], perturb_seed=p8['seed'])
        log(f'  start: the burn-in with V of every node + N(0, {p8["sigma_mV"]:g} mV), RandomState({p8["seed"]}) '
            f'(dV {dv.min():+.4f} to {dv.max():+.4f} mV; reps run, 2026-11-01)')
    res = run_ti_task(run, name, a, deadline, sp, dt=st['dt_ms'], B=hi - lo, ti_s=ti, E=Es[lo:hi], f2=f2s[lo:hi],
                      axis=ORIENT[g], i_rs=st['i_inject_nA'] if base else 0.0, start=start,
                      settle_s=0.0 if base else SETTLE_GRID, i_fs=st['i_fs_nA'] if base else 0.0, stdp=stdp_on(st),
                      record_s=st['stdp']['record_s'])
    if res is None:
        return False
    elapsed = res['elapsed_s']
    log(f'  Completed in {elapsed:.1f}s ({elapsed / (hi - lo) * 1000:.1f} ms/sim, {res["n_drain"]} spike drains, '
        f'{res["jobs"]} job(s))')
    sp_s = _rel_s(res)
    B, C = hi - lo, sp['C']
    rate, plv, phase, pval = np.zeros((B, C)), np.zeros((B, C)), np.zeros((B, C)), np.ones((B, C))
    for b in range(B):
        beat = f2s[lo + b] - F1
        for c in range(C):
            rate[b, c] = compute_firing_rate(sp_s[b][c], duration=ti)
            if beat > 0:
                plv[b, c], phase[b, c], pval[b, c] = compute_plv(sp_s[b][c], beat)
    n_spk = np.array([[len(s) for s in row] for row in sp_s], np.int64)
    flat = [s for row in sp_s for s in row]
    so = stdp_outputs(res)
    log_stdp(so, ti)
    out = task_output(run, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + '.tmp.npz'
    np.savez(tmp, lo=lo, hi=hi, grid=g, stage=stage, spike_t=np.concatenate(flat) if n_spk.sum() else np.zeros(0),
             spike_ptr=np.concatenate([[0], np.cumsum(n_spk.ravel())]).astype(np.int64), n_spikes=n_spk, rate=rate,
             plv=plv, phase=phase, pval=pval, t_on_ms=np.asarray(res['t_on']), ti_duration_s=ti, chunk_grid=chunk,
             gpu_seconds=elapsed, n_drain=res['n_drain'], device_bytes=res['device_bytes'], **so, **NR.device_info(),
             **extra)
    os.replace(tmp, out)
    log(f'  Saved: {out}')
    return True


def noisy_chunk(run, st, name, sp, NR, burn, a, deadline):
    """Simulations k*chunk to (k+1)*chunk - 1 of run_grid_noisy, with its protocol applied to that slice. Returns
    False if the job stopped for its time limit (checkpoint saved), True when the chunk file is written."""
    from analysis_duration import compute_firing_rate
    _, stage, k = parse_task(name)
    n_reps, chunk, ii, ti = st['n_reps'], st['chunk_noisy'], st['i_inject_nA'], st['ti_duration_s']
    f2s, Es, seeds = noisy_conditions(n_reps, st['beats_hz'], step_fields(st, 'noisy', stage),
                                      st['noise_seed0'][stage])
    total = len(seeds)
    lo, hi = k * chunk, min(total, (k + 1) * chunk)
    log(f'Noisy grid search (GPU): parallel + {ii:.6f} nA (RS), {st["i_fs_nA"]:.4f} nA (FS) + noise '
        f'{st["noise_amp"]} nA on all cells, {stdp_word(st)}, {stage} simulations {lo}-{hi - 1} of {total} '
        f'({n_reps} reps/condition), {ti:g} s each')
    res = run_ti_task(run, name, a, deadline, sp, dt=st['dt_ms'], B=hi - lo, ti_s=ti, E=Es[lo:hi], f2=f2s[lo:hi],
                      axis='parallel', i_rs=ii, start=burn[0], settle_s=SETTLE_NOISY,
                      noise=(st['noise_amp'], st['noise_tau']), seeds=seeds[lo:hi], i_fs=st['i_fs_nA'],
                      stdp=stdp_on(st),
                      record_s=st['stdp']['record_s'])
    if res is None:
        return False
    elapsed = res['elapsed_s']
    log(f'  Completed in {elapsed:.1f}s ({elapsed / (hi - lo) * 1000:.1f} ms/sim, {res["n_drain"]} spike drains, '
        f'{res["jobs"]} job(s))')
    sp_s = _rel_s(res)
    so = stdp_outputs(res)
    log_stdp(so, ti)
    fs = np.flatnonzero(spec_cell_types() == 1)                  # 2026-11-01: the FS cells' spike times
    fs_t = [np.asarray(row[c], dtype=float) for row in sp_s for c in fs]
    out = task_output(run, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + '.tmp.npz'
    np.savez(tmp, lo=lo, hi=hi, stage=stage, seeds=np.asarray(seeds[lo:hi], dtype=np.int64),
             fs_cells=fs, fs_spike_t_s=np.concatenate(fs_t),
             fs_spike_ptr=np.concatenate([[0], np.cumsum([len(x) for x in fs_t])]).astype(np.int64),
             rates=np.array([[compute_firing_rate(s, duration=ti) for s in row] for row in sp_s]),
             n_spikes=np.array([[len(s) for s in row] for row in sp_s], np.int64),
             spike_time_sum=np.array([[float(np.sum(s)) for s in row] for row in sp_s]), ti_duration_s=ti,
             n_reps=n_reps, noisy_chunk=chunk, gpu_seconds=elapsed, n_drain=res['n_drain'],
             device_bytes=res['device_bytes'], **so, **NR.device_info())
    os.replace(tmp, out)
    log(f'  Saved: {out}')
    return True


def cmd_task(a):
    t_job = min(float(a.job_start), time.time()) if a.job_start else time.time()   # the job's start (job.sh)
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    if not prep_done(run):
        raise SystemExit(f'tinet.py: prep has not finished in {run}')
    names = st['tasks']
    if not 0 <= a.index < len(names):
        raise SystemExit(f'tinet.py: task index {a.index} is not in 0-{len(names) - 1}')
    name, ti = names[a.index], st['ti_duration_s']
    out = task_output(run, name)
    log(f'Task {a.index} of {run}: {name} ({ti:g} s of TI, dt {st["dt_ms"]} ms)')
    if complete(out, ti):
        log(f'  already complete: {out}')
        if final_ok(run, name):
            remove_ckpt(run, name)        # left if a job stopped between keeping the final state and deleting these
        else:                             # a job stopped between writing the output and keeping the final state
            lock = take_lock(run, name)
            keep_final(run, name)
            release_lock(lock)
        return
    deadline = float('inf')
    try:
        lim = slurm_seconds(a.time_limit) if a.time_limit else None
    except ValueError:
        raise SystemExit(f'tinet.py: cannot read the time limit {a.time_limit!r}')
    if lim is not None:
        if lim - MARGIN_S < MIN_RUN_S:
            raise SystemExit(f'tinet.py: the time limit {a.time_limit} leaves less than {MIN_RUN_S} s of work '
                             f'before the {MARGIN_S} s kept for the checkpoint; raise TIME_TASK in config.sh')
        deadline = t_job + lim - MARGIN_S
    lock = take_lock(run, name)
    log(f'  checkpoints every {a.ckpt_every:g} s; job start '
        f'{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_job))}; stop for the time limit at '
        f'{"-" if lim is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(deadline))}')
    if os.path.exists(out):
        os.replace(out, f'{out}.incomplete_{stamp()}')
    ext = st.get('extends')
    if ext and not os.path.exists(ckpt_file(run, name)):
        copy_final(ext['run'], run, name)          # this run continues ext['run'] from its final state
    sp, NR = setup()
    if (NR.spike_cap(sp, st['dt_ms']), NR.qcap_bound(sp, st['dt_ms'])) != (st['spike_cap'], st['qcap']):
        raise RuntimeError('spike buffer or event queue sizes differ from run_settings.json')
    burn = load_burn(run)
    t0 = time.time()
    g = parse_task(name)[0]
    log(f'\n[{STEP[g]}/10] {name} (GPU)...')
    if g == 'noisy':
        done = noisy_chunk(run, st, name, sp, NR, burn, a, deadline)
    else:
        done = grid_chunk(run, st, name, sp, NR, burn, a, deadline)
    if not done:
        release_lock(lock)
        log(f'  {name}: stopped after {time.time() - t0:.1f}s, checkpoint saved; exit {EXIT_RESUME} (the task '
            f'continues in its next job)')
        sys.exit(EXIT_RESUME)
    if not complete(out, ti):
        release_lock(lock)
        raise RuntimeError(f'{out} was not written')
    keep_final(run, name)
    release_lock(lock)
    log(f'  {name}: {time.time() - t0:.1f}s')


def _npz_stream(path, small, big):
    """np.savez's format (an uncompressed zip of .npy members, zip64) written member by member, so that a large
    array is written in parts. small: {name: array}; big: {name: (dtype, length, iterable of 1-D arrays)}."""
    tmp = path[:-4] + '.tmp.npz'
    with zipfile.ZipFile(tmp, mode='x', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k, v in small.items():
            with zf.open(k + '.npy', mode='w', force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(v), allow_pickle=False)
        for k, (dtype, n, parts) in big.items():
            dtype = np.dtype(dtype)
            with zf.open(k + '.npy', mode='w', force_zip64=True) as f:
                np.lib.format.write_array_header_1_0(f, {'descr': np.lib.format.dtype_to_descr(dtype),
                                                         'fortran_order': False, 'shape': (int(n),)})
                done = 0
                for p in parts:
                    p = np.ascontiguousarray(p, dtype=dtype)
                    f.write(p.tobytes())
                    done += p.size
                if done != n:
                    raise RuntimeError(f'{k}: wrote {done} values, expected {n}')
    os.replace(tmp, path)


def read_grid_stage(run, st, g, stage):
    """Grid g's chunks of one stage, in order: per-simulation arrays, spike trains [simulation][cell] and chunk details
    (2026-10-27; held in memory: a grid of this package has a few dozen simulations)."""
    beats, E, f2s, Es = grid_conditions(st['beats_hz'], step_fields(st, g, stage))
    total, chunk = len(f2s), st['chunk_grid']
    keys = ('rate', 'plv', 'phase', 'pval', 'n_spikes', 't_on_ms') + EE_KEYS
    small, trains, secs, gpus, drains = {k: [] for k in keys}, [], [], [], []
    ee_t, ee_spec = [], []
    for name in stage_tasks(st, g, stage):
        k = parse_task(name)[2]
        with np.load(task_output(run, name), allow_pickle=False) as d:
            if (int(d['lo']), int(d['hi'])) != (k * chunk, min(total, (k + 1) * chunk)) or str(d['grid']) != g or \
                    str(d['stage']) != stage:
                raise RuntimeError(f'{name}: simulations {int(d["lo"])}-{int(d["hi"])} do not match chunk {k}')
            for key in keys:
                small[key].append(d[key])
            n, ptr, t = d['n_spikes'], d['spike_ptr'], d['spike_t']
            trains += [[t[ptr[b * n.shape[1] + c]:ptr[b * n.shape[1] + c + 1]] for c in range(n.shape[1])]
                       for b in range(n.shape[0])]
            secs.append(float(d['gpu_seconds']))
            gpus.append(str(d['gpu_name']))
            drains.append(int(d['n_drain']))
            ee_t.append(d['ee_t'])
            ee_spec.append(d['ee_spec'])
    if len(trains) != total:
        raise RuntimeError(f'{len(trains)} simulations of {g} ({stage}), expected {total}')
    return dict(beats=beats, E=E, small={k: np.concatenate(v) for k, v in small.items() if v}, trains=trains,
                secs=secs, gpus=gpus, drains=drains, ee_t=ee_t, ee_spec=ee_spec)


def ee_merged(parts, arr, shape, st):
    """2026-10-27: the STDP arrays of a merged file: the recording times and initial weights (the same in every chunk),
    the mean-weight series shape + (point,), the final weights shape + (NetCon,), the measures shaped shape."""
    t = [x for p in parts for x in p['ee_t']]
    w0 = [x for p in parts for x in p['ee_spec']]
    if any(not np.array_equal(x, t[0]) for x in t) or any(not np.array_equal(x, w0[0]) for x in w0):
        raise RuntimeError('the chunks have different weight-recording times or initial weights')
    out = dict(ee_t=t[0], ee_spec=w0[0], ee_mean=arr['ee_mean'].reshape(shape + (-1,)),
               ee_final=arr['ee_final'].reshape(shape + (-1,)), stdp=json.dumps(st['stdp']), dw_rel=DW_REL)
    out.update({k: arr[k].reshape(shape) for k in EE_KEYS[2:]})
    return out


def field_order(parts):
    """The coarse and zoom fields of parts in one ascending list: (fields, is_zoom, [(stage, field index there)])."""
    src = [(s, j) for s, p in enumerate(parts) for j in range(len(p['E']))]
    E = np.array([parts[s]['E'][j] for s, j in src], dtype=float)
    if len(np.unique(E)) != len(E):
        raise RuntimeError(f'a field occurs twice: {sorted(E.tolist())}')
    order = np.argsort(E, kind='stable')
    return E[order], np.array([src[i][0] == 1 for i in order], dtype=bool), [src[i] for i in order]


def zoom_record(run):
    """zoom.json as text ('' before the zoom is planned), for the merged files."""
    p = os.path.join(run, 'zoom.json')
    return open(p).read() if os.path.isfile(p) else ''


def merge_grid(run, st, g, burn, outfile):
    """Grid g's coarse and zoom chunks -> one .npz over the ascending fields (2026-10-27; is_zoom marks the zoom
    fields): per-cell results shaped (beat, field, cell); spike times of simulation (i, j), cell c:
    spike_t[spike_ptr[s]:spike_ptr[s + 1]] with s = (i * n_field + j) * C + c."""
    parts = [read_grid_stage(run, st, g, s) for s in ('coarse', 'zoom')]
    E_fields, is_zoom, src = field_order(parts)
    beats, C = parts[0]['beats'], parts[0]['small']['rate'].shape[1]
    nb, nf = len(beats), len(E_fields)
    sims = [(s, i * len(parts[s]['E']) + j) for i in range(nb) for s, j in src]    # (stage, simulation), in order
    arr = {key: np.stack([parts[s]['small'][key][m] for s, m in sims])
           for key in ('rate', 'plv', 'phase', 'pval', 'n_spikes', 't_on_ms') + EE_KEYS}
    flat = [parts[s]['trains'][m][c] for s, m in sims for c in range(C)]
    n_spk = arr['n_spikes']
    ptr = np.concatenate([[0], np.cumsum(n_spk.ravel())]).astype(np.int64)
    base = g == 'grid_parallel_baseline'
    secs = parts[0]['secs'] + parts[1]['secs']
    meta = dict(beat_freqs=beats, E_fields=E_fields, is_zoom=is_zoom, zoom_json=zoom_record(run), f1=F1,
                orientation=ORIENT[g], precision='fp64', ti_duration_s=st['ti_duration_s'], dt_ms=st['dt_ms'],
                i_inject=st['i_inject_nA'] if base else 0.0, i_fs=st['i_fs_nA'] if base else 0.0, burned_in=base,
                cell_type=spec_cell_types(), **ee_merged(parts, arr, (nb, nf), st),
                rate=arr['rate'].reshape(nb, nf, C), plv=arr['plv'].reshape(nb, nf, C),
                phase=arr['phase'].reshape(nb, nf, C), pval=arr['pval'].reshape(nb, nf, C),
                n_spikes=n_spk.reshape(nb, nf, C), t_on_ms=arr['t_on_ms'].reshape(nb, nf), spike_ptr=ptr,
                spike_order='s = (i_beat * n_field + j_field) * n_cells + cell; times in s from the TI onset',
                gpu_seconds=float(np.sum(secs)), grid_chunk=st['chunk_grid'], chunk_gpu_seconds=np.array(secs),
                chunk_gpu_names=np.array(parts[0]['gpus'] + parts[1]['gpus']),
                chunk_spike_drains=np.array(parts[0]['drains'] + parts[1]['drains']))
    if base:
        meta.update(burn_fields(burn[1]))
    _npz_stream(outfile, meta, {'spike_t': (np.float64, int(ptr[-1]), iter(flat))})
    log(f'Merged {len(secs)} chunks of {g} ({int((~is_zoom).sum())} coarse and {int(is_zoom.sum())} zoom fields) '
        f'into {outfile} ({int(ptr[-1])} spikes)')


def read_noisy_stage(run, st, stage):
    """Step 9's chunks of one stage, in order (2026-10-27)."""
    n_reps, chunk = st['n_reps'], st['chunk_noisy']
    E = step_fields(st, 'noisy', stage)
    f2s, Es, seeds = noisy_conditions(n_reps, st['beats_hz'], E, st['noise_seed0'][stage])
    total = len(seeds)
    out = {k: [] for k in ('rates', 'n_spikes', 'spike_time_sum', 'seeds') + EE_KEYS}
    secs, gpus, ee_t, ee_spec = [], [], [], []
    for name in stage_tasks(st, 'noisy', stage):
        k = parse_task(name)[2]
        with np.load(task_output(run, name), allow_pickle=False) as d:
            lo, hi = int(d['lo']), int(d['hi'])
            if (lo, hi) != (k * chunk, min(total, (k + 1) * chunk)) or int(d['n_reps']) != n_reps or \
                    str(d['stage']) != stage or d['seeds'].tolist() != seeds[lo:hi]:
                raise RuntimeError(f'{name}: simulations {lo}-{hi} do not match chunk {k}')
            for key in out:
                out[key].append(d[key])
            secs.append(float(d['gpu_seconds']))
            gpus.append(str(d['gpu_name']))
            ee_t.append(d['ee_t'])
            ee_spec.append(d['ee_spec'])
    n = sum(len(x) for x in out['rates'])
    if n != total:
        raise RuntimeError(f'{n} noisy-grid simulations ({stage}), expected {total}')
    return dict(E=E, secs=secs, gpus=gpus, ee_t=ee_t, ee_spec=ee_spec,
                **{k: np.concatenate(v) for k, v in out.items() if v})


def merge_noisy(run, st, burn, outfile):
    """Step 9's coarse and zoom chunks -> rates (beat, field, rep, cell) over the ascending fields (2026-10-27;
    is_zoom marks the zoom fields), with the chunk details."""
    n_reps = st['n_reps']
    nbeats = NOISY_BEATS[np.isin(NOISY_BEATS, st['beats_hz'])]
    parts = [read_noisy_stage(run, st, s) for s in ('coarse', 'zoom')]
    E_fields, is_zoom, src = field_order(parts)
    nb, nf = len(nbeats), len(E_fields)
    idx = [(s, (i * len(parts[s]['E']) + j) * n_reps + r) for i in range(nb) for s, j in src for r in range(n_reps)]

    def pick(key):
        return np.stack([parts[s][key][m] for s, m in idx])

    C = parts[0]['rates'].shape[1]
    shape = (nb, nf, n_reps, C)
    secs = parts[0]['secs'] + parts[1]['secs']
    tmp = outfile[:-4] + '.tmp.npz'
    np.savez(tmp, ti_duration_s=st['ti_duration_s'], beat_freqs=nbeats, E_fields=E_fields, is_zoom=is_zoom,
             zoom_json=zoom_record(run), rates=pick('rates').reshape(shape), n_spikes=pick('n_spikes').reshape(shape),
             spike_time_sum=pick('spike_time_sum').reshape(shape), f1=F1, orientation='parallel', precision='fp64',
             i_inject=st['i_inject_nA'], i_fs=st['i_fs_nA'], noise_amp=st['noise_amp'], noise_tau=st['noise_tau'],
             **ee_merged(parts, {k: pick(k) for k in EE_KEYS}, shape[:3], st),
             noise_seeds=st['noise_seeds'], seeds=pick('seeds').reshape(shape[:3]), n_reps=n_reps, burned_in=True,
             dt_ms=st['dt_ms'], cell_type=spec_cell_types(), gpu_seconds=float(np.sum(secs)), **burn_fields(burn[1]),
             noisy_chunk=st['chunk_noisy'], chunk_gpu_seconds=np.array(secs),
             chunk_gpu_names=np.array(parts[0]['gpus'] + parts[1]['gpus']))
    os.replace(tmp, outfile)
    log(f'Merged {len(secs)} noisy-grid chunks ({int((~is_zoom).sum())} coarse and {int(is_zoom.sum())} zoom fields) '
        f'into {outfile}')


def cmd_finish(a):
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    ti, names = st['ti_duration_s'], st['tasks']
    missing = [i for i, n in enumerate(names) if not complete(task_output(run, n), ti)]
    if not prep_done(run) or missing:
        raise SystemExit(f'tinet.py: {run} is not ready: prep done {prep_done(run)}, tasks without output '
                         f'{missing} (./submit.sh missing {run})')
    if not os.path.isfile(os.path.join(run, 'zoom.json')):
        raise SystemExit(f'tinet.py: the zoom of {run} is not planned yet (./submit.sh missing {run} plans it)')
    no_final = [n for n in names if not final_ok(run, n)]
    log(f'Final states: {len(names) - len(no_final)} of {len(names)} tasks in {os.path.join(run, "final_state")}'
        f'{"; without one (cannot be extended): " + ", ".join(no_final) if no_final else ""}')
    if st.get('reps_of'):                        # 2026-11-01: a reps run: step 9 only, no figures
        verify_manifest()
        noisy_file = os.path.join(run, 'results', NOISY_FILE)
        if complete(noisy_file, ti):
            log(f'Merged noisy grid already there: {noisy_file}')
        else:
            merge_noisy(run, st, load_burn(run), noisy_file)
        log(f'reps run complete (no figures): {noisy_file}; FS spike times in '
            f'{os.path.dirname(task_output(run, "noisy_000"))}')
        if st['reps_of'].get('step8'):
            log(f'  step 8 from the perturbed burn-in (not merged): {task_output(run, "grid_parallel_baseline_000")}')
        if st.get('pair'):                       # 2026-11-04
            log(f'  pair run ({stdp_word(st)}): step 8 (not merged) {task_output(run, "grid_parallel_baseline_000")}; '
                f'chaos reference {task_output(run, "grid_parallel_baseline_pert_000")}')
        return
    sp, NR = setup()
    import plotting_net_stdp as PN
    burn = load_burn(run)
    res = os.path.join(run, 'results')
    files = {}
    for g in GRIDS:
        files[g] = os.path.join(res, g + '.npz')
        if complete(files[g], ti):
            log(f'Merged {g} already there: {files[g]}')
        else:
            merge_grid(run, st, g, burn, files[g])
    noisy_file = os.path.join(res, NOISY_FILE)
    if complete(noisy_file, ti):
        log(f'Merged noisy grid already there: {noisy_file}')
    else:
        merge_noisy(run, st, burn, noisy_file)
    figdir = os.path.join(run, f'figures_{stamp()}')
    os.makedirs(figdir)
    log('\n[10/10] Generating figures...')
    PN.generate_all_figures(sp, NR, st['dt_ms'], files['grid_parallel'], files['grid_parallel_baseline'], noisy_file,
                            st['i_inject_nA'], st['i_fs_nA'], burn[0], figdir)
    log('\n' + '=' * 60)
    log('Pipeline complete!')
    log(f'  Results: {res}/')
    log(f'  Figures: {figdir}/')
    log('=' * 60)


def cmd_status(a):
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    ti = st['ti_duration_s']
    log(f'{run}: {st["i_inject_nA"]} nA per RS cell, {st["i_fs_nA"]} nA per FS cell, {stdp_word(st)}, '
        f'{ti:g} s of TI, beats '
        f'{", ".join(f"{b:g}" for b in st["beats_hz"])} Hz, dt {st["dt_ms"]} ms, {len(st["tasks"])} tasks '
        f'(GPU at prep: {st.get("gpu_name")})')
    if st.get('extends'):
        log(f'  continues {st["extends"]["run"]} ({st["extends"]["ti_duration_s"]:g} s of TI) from its final states')
    if st.get('reps_of'):
        r = st['reps_of']
        log(f'  reps run: step 9 at {r["fields"]} V/m, {r["n_reps"]} repetitions each, seeds {r["seeds"][0]}-'
            f'{r["seeds"][1]}, from the burn-in of {r["run"]}')
        if r.get('pert'):                        # 2026-11-04: a pair run
            log(f'  pair run: step 8 at {st["fields"]["grid_parallel_baseline"]} V/m from that burn-in; chaos '
                f'reference at {r["pert"]["fields"]} V/m with V + N(0, {r["pert"]["sigma_mV"]:g} mV), '
                f'RandomState({r["pert"]["seed"]})')
        if r.get('step8'):
            log(f'  and step 8 at {r["step8"]["fields"]} V/m from that burn-in with V + N(0, '
                f'{r["step8"]["sigma_mV"]:g} mV), RandomState({r["step8"]["seed"]})')
    log(f'  prep:{"done" if prep_done(run) else "not done"}')
    zf = os.path.join(run, 'zoom.json')
    if os.path.isfile(zf):
        with open(zf) as f:
            z = json.load(f)
        log(f'  zoom planned {z["planned"]}: ' + '; '.join(f'step {v["step"]} {v["zoom_fields"] or "none"} V/m'
                                                          for v in z['steps'].values()))
    else:
        log('  zoom: not planned yet (when every coarse task has its output)')
    for i, n in enumerate(st['tasks']):
        done = complete(task_output(run, n), ti)
        m = None if done else ckpt_meta(ckpt_file(run, n))
        if done:
            s = 'done, final state kept' if final_ok(run, n) else 'done, NO final state'
        elif m is None:
            s = '-'
        elif m['par']['ti_s'] != ti:
            s = f'final state of the {m["par"]["ti_s"]:g} s run copied; continuation not started'
        else:
            s = f'checkpoint of {m["saved"]}: {100 * m["fraction"]:.1f}% done, {len(m["info"]["jobs"])} job(s)'
        log(f'  task {i:3d}  {n:28s} {s}')
    for g in GRIDS + [NOISY_FILE[:-4]]:
        log(f'  merged {g}: {"done" if complete(os.path.join(run, "results", g + ".npz"), ti) else "-"}')
    figs = sorted(d for d in os.listdir(run) if d.startswith('figures_'))
    log(f'  figures: {", ".join(figs) if figs else "-"}')


def cmd_missing(a):
    """The tasks to run (again): without a complete output, or whose final state a job left in ckpt/ (recoverable)."""
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    if not prep_done(run):
        raise SystemExit(f'tinet.py: prep has not finished in {run}; start a new run (./submit.sh run)')
    print(','.join(str(i) for i, n in enumerate(st['tasks'])
                   if not complete(task_output(run, n), st['ti_duration_s']) or recoverable(run, n)))


def coarse_pop_rates(run, st, key):
    """The coarse fields of step `key` and its population rates there, shaped (beat, field, population): the mean of
    the cells' rates as the tasks stored them (compute_firing_rate); step 9: averaged over the repetitions."""
    E = step_fields(st, key, 'coarse')
    rows = []
    for name in stage_tasks(st, key, 'coarse'):
        with np.load(task_output(run, name), allow_pickle=False) as d:
            rows.append(d['rates'] if key == 'noisy' else d['rate'])
    r = np.concatenate(rows)
    ct = spec_cell_types()
    pops = np.stack([r[:, ct == p].mean(axis=1) for p in range(len(POPS))], axis=1)
    nb = len(st['beats_hz'])
    if key == 'noisy':
        return E, pops.reshape(nb, len(E), st['n_reps'], len(POPS)).mean(axis=2)
    return E, pops.reshape(nb, len(E), len(POPS))


def zoom_fields(E, rates, beats, dhz=ZOOM_DHZ, n=ZOOM_N):
    """The zoom of one step (2026-10-27). rates: population rates (beat, field, population) at the ascending fields E,
    E[0] = 0 V/m. For each beat and population the first field E[k] (k >= 1) whose rate differs from the rate at
    0 V/m by more than dhz Hz takes off; its interval (E[k-1], E[k]) gets n fields, log-spaced (linear if
    E[k-1] = 0), to 3 significant digits; an interval reached by several populations or beats counts once.
    Returns (zoom fields, ascending; takeoffs; intervals)."""
    E = np.asarray(E, dtype=float)
    if E[0] != 0 or np.any(np.diff(E) <= 0):
        raise ValueError(f'the fields must ascend from 0 V/m: {E.tolist()}')
    takeoffs, intervals = [], []
    for b in range(rates.shape[0]):
        for p in range(rates.shape[2]):
            d = rates[b, :, p] - rates[b, 0, p]
            k = next((k for k in range(1, len(E)) if abs(d[k]) > dhz), None)
            takeoffs.append(dict(beat_hz=float(beats[b]), population=POPS[p], rate_0_hz=float(rates[b, 0, p]),
                                 field=None if k is None else float(E[k]),
                                 change_hz=None if k is None else float(d[k])))
            if k is not None and (float(E[k - 1]), float(E[k])) not in intervals:
                intervals.append((float(E[k - 1]), float(E[k])))
    fields = []
    for lo, hi in sorted(intervals):
        q = np.arange(1, n + 1) / (n + 1)
        x = [float(f'{v:.3g}') for v in (lo + (hi - lo) * q if lo == 0 else lo * (hi / lo) ** q)]
        if len(set(x)) != n or min(x) <= lo or max(x) >= hi:
            raise RuntimeError(f'the zoom fields {x} of ({lo:g}, {hi:g}) V/m are not {n} distinct fields inside it')
        fields += x
    return sorted(fields), takeoffs, [list(v) for v in sorted(intervals)]


def _write_json(path, obj):
    """obj to path under a temporary name, then renamed."""
    tmp = path[:-5] + '.tmp.json'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def apply_zoom(run, st, z):
    """The zoom fields and tasks of zoom.json z added to run_settings.json, if they are not there yet. Returns the
    indices of the tasks added."""
    if st.get('zoom_fields') is not None:
        return []
    fields = {k: v['zoom_fields'] for k, v in z['steps'].items()}
    names = task_names(st['chunk_grid'], st['chunk_noisy'], st['n_reps'], st['beats_hz'], fields, 'zoom')
    _write_json(os.path.join(run, 'run_settings.json'), dict(st, zoom_fields=fields, tasks=st['tasks'] + names))
    return list(range(len(st['tasks']), len(st['tasks']) + len(names)))


def plan_zoom(run, st):
    """The zoom of every step from its coarse outputs (zoom_fields). zoom.json is written first, then the zoom tasks
    are added to run_settings.json (apply_zoom; a call that stops between the two is completed by the next call).
    Returns the indices of the new tasks."""
    z = dict(rule=st['zoom_rule'], dhz=ZOOM_DHZ, n_per_interval=ZOOM_N, planned=time.strftime('%Y-%m-%d %H:%M:%S'),
             steps={})
    for key in GRIDS + ['noisy']:
        E, rates = coarse_pop_rates(run, st, key)
        f, takeoffs, intervals = zoom_fields(E, rates, st['beats_hz'])
        z['steps'][key] = dict(step=STEP[key], coarse_fields=E.tolist(), population_rates_hz=rates.tolist(),
                               takeoffs=takeoffs, intervals=intervals, zoom_fields=f)
        print(f'zoom of step {STEP[key]}: takeoffs ' + ', '.join(
            f'{x["population"]} {"-" if x["field"] is None else "%g V/m" % x["field"]}' for x in takeoffs) +
            f'; intervals {intervals or "none"}; fields {f or "none"}', file=sys.stderr)
    _write_json(os.path.join(run, 'zoom.json'), z)
    return apply_zoom(run, st, z)


def next_lock(run):
    """RUN/next.lock (mkdir; the owner's job in it). Waits while a job that may still be running holds it; a lock whose
    job no longer runs is removed (lock_alive)."""
    d = os.path.join(run, 'next.lock')
    me = os.environ.get('SLURM_JOB_ID') or 'local-%s-%d' % (socket.gethostname(), os.getpid())
    for _ in range(900):
        try:
            os.mkdir(d)
        except FileExistsError:
            try:
                with open(os.path.join(d, 'owner')) as f:
                    other = f.read().strip()
            except OSError:
                other = ''
            if other and other != me and not lock_alive(other):
                shutil.rmtree(d, ignore_errors=True)
            else:
                time.sleep(1)
            continue
        with open(os.path.join(d, 'owner'), 'w') as f:
            f.write(me)
        return d
    raise SystemExit(f'tinet.py: {d} has been held for 15 min; remove it if no job of this run is running')


def cmd_next(a):
    """What job.sh does after a task (2026-10-27), on stdout: 'zoom I,J,...' (the zoom tasks just added, to submit),
    'finish' (every task has its output: once, or again with --manual) or nothing (tasks still to run, or finish
    submitted before). The zoom is planned once, when every coarse task has its output (plan_zoom); a step in which
    no population takes off gets no zoom tasks."""
    run = os.path.abspath(a.run_dir)
    lock = next_lock(run)
    try:
        st = load_settings(run)
        ti = st['ti_duration_s']
        if not prep_done(run) or any(not complete(task_output(run, n), ti) or recoverable(run, n)
                                     for n in st['tasks']):
            return
        zf = os.path.join(run, 'zoom.json')
        if os.path.isfile(zf):
            with open(zf) as f:
                new = apply_zoom(run, st, json.load(f))
        else:
            new = plan_zoom(run, st)
        if new:
            print('zoom ' + ','.join(str(i) for i in new))
            return
        fin = os.path.join(run, 'finish_submitted')
        if a.manual or not os.path.isdir(fin):
            os.makedirs(fin, exist_ok=True)
            print('finish')
    finally:
        shutil.rmtree(lock, ignore_errors=True)


def cmd_extend(a):
    """A new run folder (run_dir) whose tasks continue those of old_run from their final states to --ti s of TI:
    old_run's settings with the new TI duration, its burn-in, prep record and dt check copied; each task copies its
    final state when it starts (cmd_task). Nothing is written to old_run."""
    old, run = os.path.abspath(a.old_run), os.path.abspath(a.run_dir)
    st = load_settings(old)
    ti_old, names, dt = st['ti_duration_s'], st['tasks'], st['dt_ms']
    if not prep_done(old):
        raise SystemExit(f'tinet.py: prep has not finished in {old}')
    no_out = [n for n in names if not complete(task_output(old, n), ti_old)]
    no_final = [n for n in names if not final_ok(old, n)]
    if no_out or no_final:
        raise SystemExit(f'tinet.py: {old} cannot be extended yet: tasks without output {no_out}, without a complete '
                         f'final state {no_final} (./submit.sh missing {old})')
    if not int(round(a.ti / (dt * 1e-3))) > int(round(ti_old / (dt * 1e-3))):     # net_run_nostdp.steps
        raise SystemExit(f'tinet.py: {a.ti:g} s is not longer than the {ti_old:g} s of {old}')
    os.makedirs(run)                             # exist_ok=False: a run folder is used once
    os.makedirs(os.path.join(run, 'logs'))
    os.makedirs(os.path.join(run, 'results'))
    for f in ('burnin.npz', 'prep_done.json', os.path.join('results', 'dtcheck_field_on.npz'), 'zoom.json'):
        if f != 'zoom.json' or os.path.isfile(os.path.join(old, f)):      # the zoom, once planned, is kept (2026-10-27)
            shutil.copyfile(os.path.join(old, f), os.path.join(run, f))
    new = dict(st, ti_duration_s=float(a.ti),
               extends=dict(run=old, ti_duration_s=ti_old, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                            host=socket.gethostname(), previous=st.get('extends')))
    with open(os.path.join(run, 'run_settings.json'), 'x') as f:
        json.dump(new, f, indent=1)
    log(f'{run}: continues {old} ({ti_old:g} s of TI) to {a.ti:g} s; {len(names)} tasks, each starting from its '
        f'final state in {os.path.join(old, "final_state")}')


def cmd_reps(a):
    """2026-11-01: a new run folder (run_dir) of step 9 only, at the fields --fields with --n-reps repetitions each and
    the settle seeds s = seed0 + j_field * n_reps + rep (noisy_conditions; the TI's s + 1000000), from the burn-in of
    the finished run old_run (REPS_OLD's settings; its burnin.npz, with the sha1 BURNIN_SHA1, and prep record copied)
    and with old_run's settings otherwise; the seeds must differ from old_run's. No zoom: zoom.json records that.
    Second change of 2026-11-01: also step 8 at --step8-fields ('': none) from that burn-in perturbed with
    --step8-sigma and --step8-seed (perturbed_start), task 0. Nothing is written to old_run."""
    old, run = os.path.abspath(a.old_run), os.path.abspath(a.run_dir)
    st = load_settings(old)
    if not prep_done(old):
        raise SystemExit(f'tinet.py: prep has not finished in {old}')
    if st.get('reps_of') or st.get('extends'):
        raise SystemExit(f'tinet.py: {old} is a reps or extend run; give the original run')
    bad = {k: st.get(k) for k, v in REPS_OLD.items() if st.get(k) != v}
    if bad:
        raise SystemExit(f'tinet.py: {old} does not have the settings {REPS_OLD}: {bad}')
    burn = os.path.join(old, 'burnin.npz')
    sha = hashlib.sha1(open(burn, 'rb').read()).hexdigest()
    if sha != BURNIN_SHA1:
        raise SystemExit(f'tinet.py: {burn} has the sha1 {sha}, not {BURNIN_SHA1} (run_20261028_154109)')
    E = [float(x) for x in a.fields.split(',')]
    if not E or min(E) < 0 or E != sorted(set(E)):
        raise SystemExit(f'tinet.py: --fields {a.fields!r} must be distinct, ascending and not negative (V/m)')
    if a.n_reps < 1 or a.seed0 < 1:
        raise SystemExit('tinet.py: --n-reps and --seed0 must be at least 1')
    try:
        E8 = [float(x) for x in a.step8_fields.split(',') if x.strip()]
    except ValueError:
        raise SystemExit(f'tinet.py: cannot read --step8-fields {a.step8_fields!r} (V/m, comma-separated)')
    if min(E8, default=0.0) < 0 or E8 != sorted(set(E8)) or not a.step8_sigma >= 0 or a.step8_seed < 0:
        raise SystemExit(f'tinet.py: --step8-fields {a.step8_fields!r} must be distinct, ascending and not negative '
                         f'(V/m), --step8-sigma {a.step8_sigma} and --step8-seed {a.step8_seed} not negative')
    ti = st['ti_duration_s'] if a.ti is None else float(a.ti)
    if not ti > 0:
        raise SystemExit(f'tinet.py: the TI duration {ti} s must be positive')
    beats = st['beats_hz']
    try:
        seeds = noisy_conditions(a.n_reps, beats, E, a.seed0)[2]
    except ValueError as e:
        raise SystemExit(f'tinet.py: {e}')
    zf = (st.get('zoom_fields') or {}).get('noisy', [])
    old_seeds = noisy_conditions(st['n_reps'], beats, st['fields']['noisy'], st['noise_seed0']['coarse'])[2] + \
        noisy_conditions(st['n_reps'], beats, zf, st['noise_seed0']['zoom'])[2]
    if set(old_seeds) & set(seeds):
        raise SystemExit(f'tinet.py: the seeds {seeds[0]}-{seeds[-1]} overlap those of {old}')
    names = task_names(st['chunk_grid'], a.chunk_noisy, a.n_reps, beats, dict(noisy=E, grid_parallel_baseline=E8))
    step8 = None if not E8 else dict(
        fields=E8, sigma_mV=a.step8_sigma, seed=a.step8_seed,
        start='the burn-in with V of every node + N(0, sigma_mV) mV from RandomState(seed); then step 8: currents, no '
              'noise, STDP from the TI onset (user, 2026-11-01: FS PLV, option 2)')
    os.makedirs(run)                             # exist_ok=False: a run folder is used once
    os.makedirs(os.path.join(run, 'logs'))
    os.makedirs(os.path.join(run, 'results'))
    for f in ('burnin.npz', 'prep_done.json'):
        shutil.copyfile(os.path.join(old, f), os.path.join(run, f))
    if hashlib.sha1(open(os.path.join(run, 'burnin.npz'), 'rb').read()).hexdigest() != BURNIN_SHA1:
        raise RuntimeError('the copied burnin.npz differs from the original')
    _write_json(os.path.join(run, 'zoom.json'),
                dict(rule='none: a reps run (steps 8 and 9 at fixed fields, no zoom; 2026-11-01)',
                     planned=time.strftime('%Y-%m-%d %H:%M:%S'), steps={}))
    steps = [8, 9] if E8 else [9]
    new = dict(st, fields={**{g: [] for g in GRIDS}, 'grid_parallel_baseline': E8, 'noisy': E}, zoom_fields={},
               n_reps=a.n_reps, noise_seed0=dict(coarse=a.seed0, zoom=0), chunk_noisy=a.chunk_noisy, tasks=names,
               ti_duration_s=ti, steps_run=steps, steps_skipped=[k for k in range(1, 11) if k not in steps],
               noise_seeds='cell c of simulation s: RandomState([s, c]) (settle), RandomState([s + 1000000, c]) '
                           f'(TI); s = {a.seed0} + j_field * {a.n_reps} + rep (reps run, 2026-11-01)',
               model_files=verify_manifest(),
               reps_of=dict(run=old, burnin_sha1=sha, fields=E, n_reps=a.n_reps, seed0=a.seed0,
                            seeds=[seeds[0], seeds[-1]], old_n_reps=st['n_reps'], old_fields=st['fields']['noisy'],
                            old_zoom_fields=zf, old_noise_seed0=st['noise_seed0'], old_noise_seeds=st['noise_seeds'],
                            ti_test_override=a.ti is not None, package=os.path.basename(HERE),
                            created=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname(), step8=step8))
    with open(os.path.join(run, 'run_settings.json'), 'x') as f:
        json.dump(new, f, indent=1)
    s8 = (f'; step 8 at {E8} V/m from the burn-in with V + N(0, {a.step8_sigma:g} mV), RandomState({a.step8_seed}) '
          f'(task 0)') if E8 else ''
    log(f'{run}: step 9 at {E} V/m, {a.n_reps} repetitions each ({len(seeds)} simulations, seeds {seeds[0]}-'
        f'{seeds[-1]}), {ti:g} s of TI{" (test override)" if a.ti is not None else ""}, from the burn-in of {old}{s8}; '
        f'{len(names)} tasks')


def _floats(s, what):
    try:
        E = [float(x) for x in s.split(',') if x.strip()]
    except ValueError:
        raise SystemExit(f'tinet.py: cannot read {what} {s!r} (V/m, comma-separated)')
    if not E or min(E) < 0 or E != sorted(set(E)):
        raise SystemExit(f'tinet.py: {what} {s!r} must be distinct, ascending and not negative (V/m)')
    return E


def cmd_pair(a):
    """2026-11-04: a new run folder (run_dir) from the burn-in of the finished run old_run (as cmd_reps: REPS_OLD's
    settings, burnin.npz with the sha1 BURNIN_SHA1, copied with prep_done.json) with --ti s of TI and STDP --stdp
    (on/off), and the tasks: step 8 at --fields from the burn-in (grid_parallel_baseline_000), step 8 at
    --pert-fields from the burn-in with V + N(0, --sigma) mV from RandomState(--pert-seed) (the chaos reference,
    grid_parallel_baseline_pert_000) and step 9 at --fields with --n-reps repetitions each, settle seeds
    s = seed0 + j_field * n_reps + rep (noisy_conditions; the TI's s + 1000000), which must differ from old_run's.
    No zoom; finish merges step 9 only. Nothing is written to old_run."""
    old, run = os.path.abspath(a.old_run), os.path.abspath(a.run_dir)
    st = load_settings(old)
    if not prep_done(old):
        raise SystemExit(f'tinet.py: prep has not finished in {old}')
    if st.get('reps_of') or st.get('extends'):
        raise SystemExit(f'tinet.py: {old} is a reps, pair or extend run; give the original run')
    bad = {k: st.get(k) for k, v in REPS_OLD.items() if st.get(k) != v}
    if bad:
        raise SystemExit(f'tinet.py: {old} does not have the settings {REPS_OLD}: {bad}')
    burn = os.path.join(old, 'burnin.npz')
    sha = hashlib.sha1(open(burn, 'rb').read()).hexdigest()
    if sha != BURNIN_SHA1:
        raise SystemExit(f'tinet.py: {burn} has the sha1 {sha}, not {BURNIN_SHA1} (run_20261028_154109)')
    E, EP = _floats(a.fields, '--fields'), _floats(a.pert_fields, '--pert-fields')
    if a.n_reps < 1 or a.seed0 < 1 or not a.sigma > 0 or a.pert_seed < 0 or not a.ti > 0:
        raise SystemExit('tinet.py: --n-reps and --seed0 must be at least 1, --sigma and --ti positive, --pert-seed '
                         'not negative')
    if a.stdp not in ('on', 'off'):
        raise SystemExit(f'tinet.py: --stdp {a.stdp!r} must be on or off')
    beats = st['beats_hz']
    try:
        seeds = noisy_conditions(a.n_reps, beats, E, a.seed0)[2]
    except ValueError as e:
        raise SystemExit(f'tinet.py: {e}')
    zf = (st.get('zoom_fields') or {}).get('noisy', [])
    old_seeds = noisy_conditions(st['n_reps'], beats, st['fields']['noisy'], st['noise_seed0']['coarse'])[2] + \
        noisy_conditions(st['n_reps'], beats, zf, st['noise_seed0']['zoom'])[2]
    used = set(old_seeds) | set(range(REPS_SEED0, REPS_SEED0 + 4500))       # + the 2026-11-01 reps run's seeds
    if used & set(seeds):
        raise SystemExit(f'tinet.py: the seeds {seeds[0]}-{seeds[-1]} overlap those of {old} or of the reps run')
    fields = dict(grid_parallel_baseline=E, noisy=E)
    names = [n for n in task_names(st['chunk_grid'], a.chunk_noisy, a.n_reps, beats, fields) if n != 'noisy']
    pnames = task_names(st['chunk_grid'], a.chunk_noisy, a.n_reps, beats, dict(grid_parallel_baseline=EP), 'pert')
    names = names[:1] + pnames + names[1:]          # step 8, the chaos reference, then step 9
    if names[:2] != ['grid_parallel_baseline_000', 'grid_parallel_baseline_pert_000'] or \
            any(not n.startswith('noisy_') for n in names[2:]):
        raise RuntimeError(f'unexpected task list {names}')
    pert = dict(fields=EP, sigma_mV=a.sigma, seed=a.pert_seed,
                start='the burn-in with V of every node + N(0, sigma_mV) mV from RandomState(seed); then step 8: '
                      'currents, no noise (the chaos reference of a pair run; user, 2026-11-04)')
    os.makedirs(run)                             # exist_ok=False: a run folder is used once
    os.makedirs(os.path.join(run, 'logs'))
    os.makedirs(os.path.join(run, 'results'))
    for f in ('burnin.npz', 'prep_done.json'):
        shutil.copyfile(os.path.join(old, f), os.path.join(run, f))
    if hashlib.sha1(open(os.path.join(run, 'burnin.npz'), 'rb').read()).hexdigest() != BURNIN_SHA1:
        raise RuntimeError('the copied burnin.npz differs from the original')
    _write_json(os.path.join(run, 'zoom.json'),
                dict(rule='none: a pair run (steps 8 and 9 at fixed fields, no zoom; 2026-11-04)',
                     planned=time.strftime('%Y-%m-%d %H:%M:%S'), steps={}))
    new = dict(st, fields={**{g: [] for g in GRIDS}, 'grid_parallel_baseline': E, 'noisy': E}, zoom_fields={},
               pert_fields=dict(grid_parallel_baseline=EP), stdp_on=a.stdp == 'on',
               n_reps=a.n_reps, noise_seed0=dict(coarse=a.seed0, zoom=0), chunk_noisy=a.chunk_noisy, tasks=names,
               ti_duration_s=float(a.ti), steps_run=[8, 9], steps_skipped=[k for k in range(1, 11) if k not in (8, 9)],
               noise_seeds='cell c of simulation s: RandomState([s, c]) (settle), RandomState([s + 1000000, c]) '
                           f'(TI); s = {a.seed0} + j_field * {a.n_reps} + rep (pair run, 2026-11-04)',
               model_files=verify_manifest(),
               pair=dict(stdp=a.stdp, fields=E, pert_fields=EP, n_reps=a.n_reps, seed0=a.seed0,
                         ti_duration_s=float(a.ti), request='PI via the user, 2026-11-04: 1800 s, 0.5 and 1.0 V/m, '
                         '40 Hz baseline currents, with and without STDP; design "Steps 8+9 + chaos ref"'),
               reps_of=dict(run=old, burnin_sha1=sha, fields=E, n_reps=a.n_reps, seed0=a.seed0,
                            seeds=[seeds[0], seeds[-1]], old_n_reps=st['n_reps'], old_fields=st['fields']['noisy'],
                            old_zoom_fields=zf, old_noise_seed0=st['noise_seed0'], old_noise_seeds=st['noise_seeds'],
                            old_ti_duration_s=st['ti_duration_s'], package=os.path.basename(HERE),
                            created=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname(), step8=None,
                            pert=pert))
    with open(os.path.join(run, 'run_settings.json'), 'x') as f:
        json.dump(new, f, indent=1)
    log(f'{run}: pair run, STDP {a.stdp}, {a.ti:g} s of TI; step 8 at {E} V/m (task 0); chaos reference at {EP} V/m '
        f'from the burn-in with V + N(0, {a.sigma:g} mV), RandomState({a.pert_seed}) (task 1); step 9 at {E} V/m, '
        f'{a.n_reps} repetitions each ({len(seeds)} simulations, seeds {seeds[0]}-{seeds[-1]}); from the burn-in of '
        f'{old}; {len(names)} tasks')


def main():
    p = argparse.ArgumentParser(description='VC2010 network at its 40 Hz current, with the FS resting current and '
                                'STDP on the RS->RS synapses, TI at 20 Hz over a log sweep of fields with an automatic '
                                'zoom, as Slurm GPU jobs (see the docstring and README.md)')
    sub = p.add_subparsers(dest='cmd', required=True)

    def chunks(c):
        c.add_argument('--chunk-grid', type=int, default=GRID_CHUNK)
        c.add_argument('--chunk-noisy', type=int, default=NOISY_CHUNK)

    c = sub.add_parser('check')
    chunks(c)
    c.add_argument('--dt', type=float, default=None, help='ms (timing only)')
    c.add_argument('--i-inject', type=float, default=None, help='nA per RS cell (timing only)')
    c.add_argument('--i-fs', type=float, default=None, help='nA per FS cell (timing only)')
    c.add_argument('--ti', type=float, default=TI_DURATION_S, help='s of TI of the estimates')
    c.add_argument('--beats', default=BEATS_RUN, help='beats of the estimates (Hz, comma-separated)')
    c.add_argument('--bench-seconds', type=float, default=2.0)
    c.add_argument('--time-task', default=None, help="config.sh's TIME_TASK (jobs per task)")
    c = sub.add_parser('ntasks')
    chunks(c)
    c.add_argument('--n-reps', type=int, default=N_REPS)
    c.add_argument('--beats', default=BEATS_RUN, help='Hz, comma-separated')
    c.add_argument('--run', default=None, help="a run folder: the number of its tasks")
    c = sub.add_parser('prep')
    c.add_argument('run_dir')
    chunks(c)
    c.add_argument('--dt', type=float, required=True, help='time step (ms)')
    c.add_argument('--i-inject', type=float, required=True, help='clamp current at soma(0.5) of each RS cell (nA)')
    c.add_argument('--i-fs', type=float, required=True, help='clamp current at soma(0.5) of each FS cell (nA)')
    c.add_argument('--ti', type=float, default=TI_DURATION_S, help='s of TI per simulation (TI_S in config.sh)')
    c.add_argument('--beats', default=BEATS_RUN, help='beats (Hz, comma-separated; BEATS_HZ in config.sh)')
    c.add_argument('--n-reps', type=int, default=N_REPS, help='noisy-grid repetitions (test runs only)')
    c = sub.add_parser('task')
    c.add_argument('run_dir')
    c.add_argument('--index', type=int, required=True)
    c.add_argument('--time-limit', default=None, help="the job's Slurm time limit (job.sh passes it)")
    c.add_argument('--job-start', default=None, help="the job's start, s since 1970 (job.sh passes it)")
    c.add_argument('--ckpt-every', type=float, default=CKPT_S, help='s between checkpoints (test runs only)')
    c.add_argument('--stop-after', type=float, default=None, help='stop with a checkpoint after S s (test runs only)')
    for name in ('finish', 'status', 'missing'):
        sub.add_parser(name).add_argument('run_dir')
    c = sub.add_parser('next')
    c.add_argument('run_dir')
    c.add_argument('--manual', action='store_true', help='submit.sh missing: finish again if it was submitted before')
    c = sub.add_parser('extend')
    c.add_argument('old_run')
    c.add_argument('run_dir', help='the new run folder (must not exist)')
    c.add_argument('--ti', type=float, required=True, help='s of TI per simulation of the new run')
    c = sub.add_parser('reps')
    c.add_argument('old_run')
    c.add_argument('run_dir', help='the new run folder (must not exist)')
    c.add_argument('--fields', default=REPS_FIELDS, help='V/m, comma-separated, ascending')
    c.add_argument('--n-reps', type=int, default=REPS_N, help='repetitions per field')
    c.add_argument('--seed0', type=int, default=REPS_SEED0, help='first settle seed')
    c.add_argument('--chunk-noisy', type=int, default=NOISY_CHUNK)
    c.add_argument('--step8-fields', default=STEP8_FIELDS, help="V/m of the step-8 rerun, ascending ('': none)")
    c.add_argument('--step8-sigma', type=float, default=STEP8_SIGMA_MV, help='SD of the perturbation of V (mV)')
    c.add_argument('--step8-seed', type=int, default=STEP8_SEED, help='RandomState seed of the perturbation')
    c.add_argument('--ti', type=float, default=None, help="s of TI (test runs only; default: old_run's)")
    c = sub.add_parser('pair')                  # 2026-11-04
    c.add_argument('old_run')
    c.add_argument('run_dir', help='the new run folder (must not exist)')
    c.add_argument('--stdp', required=True, help='on or off')
    c.add_argument('--fields', default=PAIR_FIELDS, help='V/m of steps 8 and 9, comma-separated, ascending')
    c.add_argument('--pert-fields', default=PAIR_PERT_FIELDS, help='V/m of the chaos reference (step 8, perturbed)')
    c.add_argument('--n-reps', type=int, default=PAIR_N, help='step-9 repetitions per field')
    c.add_argument('--seed0', type=int, default=PAIR_SEED0, help='first settle seed')
    c.add_argument('--chunk-noisy', type=int, default=NOISY_CHUNK)
    c.add_argument('--sigma', type=float, default=STEP8_SIGMA_MV, help='SD of the perturbation of V (mV)')
    c.add_argument('--pert-seed', type=int, default=STEP8_SEED, help='RandomState seed of the perturbation')
    c.add_argument('--ti', type=float, default=PAIR_TI_S, help='s of TI per simulation')
    a = p.parse_args()
    if min(getattr(a, 'chunk_grid', 1), getattr(a, 'chunk_noisy', 1)) < 1:
        p.error('--chunk-grid and --chunk-noisy must be at least 1')
    dict(check=cmd_check, ntasks=cmd_ntasks, prep=cmd_prep, task=cmd_task, finish=cmd_finish, status=cmd_status,
         missing=cmd_missing, next=cmd_next, extend=cmd_extend, reps=cmd_reps, pair=cmd_pair)[a.cmd](a)


if __name__ == '__main__':
    main()
