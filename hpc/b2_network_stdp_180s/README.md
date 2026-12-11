# VC2010 network: FS resting current and STDP on the RS→RS synapses, TI at 20 Hz over a log field sweep with zoom, 180 s (IU's Quartz or Big Red 200)

> **In this repository.** This folder holds the package's own files; its `model/` folder and `MANIFEST.tsv` are
> assembled from the repository by `python3 hpc/make_package.py b2_network_stdp_180s NEW_FOLDER`. Run `network/setup_network.sh` first (it makes `spec_NET.npz`). Copy
> NEW_FOLDER to the cluster and fill in the account and e-mail settings of `config.sh`. The rest of this README
> is the authors' text for the paper's runs; folder names outside the package refer to their working copy
> (docs/PROVENANCE.md). The generators `tools/make_*.py` that it names are in `network/tools/`.

Standalone package, made 2026-10-27 from `../iu_hpc_vc2010net_sweep_2026_10_27` (which is unchanged). It adds the
PI's feedback of 2026-10-27 on the resting rates and plasticity, with your choices:
- **an FS resting current**: one depolarizing current at soma(0.5) of each of the 6 FS cells (cells 36–41), with the
  RS current, in the burn-in and in steps 8 and 9 (step 6 has no current). The LTS cells get no current and their
  synapses are unchanged;
- **STDP on the 228 RS→RS NetCons** during the TI of steps 6, 8 and 9, with the rule of the original
  TI_activity_network code; the mean RS→RS weight is recorded every 1 s of TI and plotted in a new figure 12.

Everything else is the sweep package's: the Vierling-Claassen et al. 2010 network (36 °C), dt 0.001 ms (1 µs), the
14 log-spaced fields (0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500 and 1000 V/m) with the automatic zoom,
180 s of TI, the 20 Hz beat, no perpendicular field, step 9's noise and 100 repetitions, the checkpoints, the final
states, `extend` and the job flow. Nothing outside this folder is needed on IU.

## The currents

**One FS current, the LTS state.** With one current for all FS cells, the network settles in one of two states
(noise-free burn-in, rates over its last 5 s):
- the **LTS state**: the LTS cells fire at about 46 Hz and the FS cells are nearly silent (FS mean at most 5.7 Hz);
- the **FS state**: three FS cells (37, 38 and 41) fire at 92–120 Hz and the LTS cells are silent.

FS at about 10 Hz is in neither state. Your choices: one FS current for all FS cells and the network in the LTS
state with the FS mean above 0 Hz (2026-10-27); then, after the calibration at dt 0.001 ms, the current pair that
maximizes the firing rates of all three cell types (2026-10-28). Prep stops unless
the burn-in gives, over its last 5 s, a mean RS rate of at least 40 Hz and a mean FS rate above 0 and at most 5.7 Hz.
The LTS rate is not constrained.

**The currents in `config.sh`: 1.168 nA per RS cell and 0.261 nA per FS cell, at dt 0.001 ms** (report Section 11.1,
Table 75; calibration runs in `../fs_calib_20261027_143443/`, 112 current pairs at dt 0.001 ms):
- At dt 0.001 ms the two states alternate along both currents, at steps of 0.001 nA of the FS current and of about
  1e-4 nA of the RS current. Of the 112 pairs, 68 began in the FS state; 34 of these switched to the LTS state after
  1-17 s of the 20-s run and 34 ended in the FS state. None went from the LTS state to the FS state.
- Searching for the lowest RS current and the highest FS current before the switch did not converge (each search
  moved the other's boundary). 30 pairs pass the prep check, and none has the highest rate in all three
  populations. At 1.168 + 0.261 nA each population is within 5.2% of its highest among them, and the burn-in is in
  the LTS state in every 1-s bin.
- The package's own burn-in at this pair (`../iu_hpc_vc2010net_stdp_verify_20261028_121525/`) gave RS 40.617 Hz
  (cells 31.4-57.8 Hz), FS 1.767 Hz (cell 41 at 10.4 Hz, cell 36 at 0.2 Hz, the others silent) and LTS 44.933 Hz,
  the same rates in every cell as the calibration run. Prep's RS check therefore has a margin of 0.6 Hz.

## STDP

The rule of `TI_activity_network/simulator_v2_2026-10-04.py` (the same as v1): pair-based, with traces that decay
with τ = 20 ms. Each NetCon's amplitudes and bound are fractions of its initial (spec) weight w0 (1.6268–1.6348 nS):
A₊ = 2%, A₋ = 2.4%, w_max = 2 w0, and w ≥ 0. In each time step, inside each cell's GPU block:
1. at a spike of an RS cell: its post trace += 1, then each of its incoming RS→RS weights
   w ← min(w + A₊ w0 · pre trace, w_max);
2. all traces decay: × exp(−dt/τ);
3. at the delivery of an RS→RS event: the conductance is added with the current w, then that NetCon's pre trace += 1,
   then w ← max(w − A₋ w0 · post trace, 0).

The 228 RS→RS NetCons connect 73 cell pairs, each with its own delay, so each NetCon has its own pre trace, which grows
when its event arrives; with one delay for all, this is the original's per-neuron trace (tested). Each simulation
has its own weights. The weights are plastic during the TI only: the burn-in and the settles keep them at the spec
weights and the traces at 0, so every simulation starts its TI from the spec weights. Checkpoints and final states
hold the weights, the traces and the weight series, so `extend` continues them.

## What it runs

| Step | What | Coarse simulations | Coarse tasks (GPU jobs) |
|---|---|---|---|
| 1, 3, 5 | network spec; burn-in at both currents (0.5 s + 20 s; the run stops unless, over the last 5 s, RS ≥ 40 Hz and 0 < FS ≤ 5.7 Hz); field-on dt check (reported only) | 1 + 16 | prep job |
| 6 | no current, field along +y (parallel), 0.1 s settle from rest; the 14 fields; STDP | 14 | 1 |
| 8 | both currents, field along +y, from the burned-in state; the 14 fields; STDP | 14 | 1 |
| 9 | both currents plus OU noise (0.05 nA, 3 ms) on all 48 cells, field along +y, from the burned-in state, 0.5 s noisy settle; the 14 fields × 100 repetitions; STDP | 1,400 | 14 (one field, its 100 repetitions, each) |
| zoom | 5 more fields per takeoff interval in each step (below) | 0–15 per step (× 100 in step 9) | 1 per step-6/8 zoom, 1 per step-9 zoom field |
| 10 | merge, figures | | finish job |

All at the 20 Hz beat (1000 Hz and 1020 Hz carriers).

**Zoom (as in the sweep package).** When every coarse task has its output, the job of the task that wrote the last
one runs `tinet.py next`, which plans the zoom of each step from its coarse outputs:
- a population (RS, FS, LTS) **takes off** at the first field whose population rate (the mean of its cells' rates,
  spikes after the first 0.1 s of TI; step 9: averaged over the 100 repetitions) differs from its rate at 0 V/m by
  **more than 1 Hz**;
- between the coarse field below that field and that field, **5 fields** are added, log-spaced (linear above 0 V/m),
  to 3 significant digits; an interval that several populations reach counts once, so a step gets 0, 5, 10 or 15
  zoom fields;
- the plan goes to `RUN_DIR/zoom.json`, the zoom tasks are added to `run_settings.json`, and `job.sh` submits them.
  When they are done, finish.

**Seeds (step 9), as in the sweep package.** Simulation (beat i, field j, repetition r) settles with seed
s = 1 + (i·14 + j)·100 + r at the coarse fields and s = 100001 + (i·n_zoom + j)·100 + r at the zoom fields; its TI uses
s + 1000000.

## Time and cost (estimates)

Measured on the lab RTX 2080 Ti, which another user's job shared (`../iu_hpc_vc2010net_stdp_timing_20261028_122659/`):
0.2 s of TI at dt 0.001 ms and 1 V/m took this package (both currents, STDP on) 0.98 and 1.00 times as long as the
sweep package (the RS current alone) for 14 simulations, and 1.03 and 1.01 times as long for 100 simulations with the
step-9 noise (two runs each, in alternating order). So the sweep package's estimates apply within a few per cent
(from the 60-s run on Quartz's H100, scaled linearly to 180 s; estimates):
- a noisy task about 8.2 h, so the 14 coarse noisy tasks about 115 GPU hours, and each zoom interval of step 9 about
  41 more (at most 3 intervals);
- a step-6 or step-8 task (14 simulations) about 1 h;
- with `TIME_TASK="06:00:00"` a noisy task runs in 2 jobs;
- wall time: about 9 h for the coarse stage and about 9 h for the zoom stage, plus queue waits, prep and finish.

`./submit.sh check` measures the times on the GPU you get and prints the per-task times, the GPU hours (coarse, and
the largest possible zoom) and the jobs per task.

## How to run it

1. **Copy this folder** to Quartz or Big Red 200.
   - Some copy tools drop the scripts' execute permission or make the copy read-only; then `./setup_env.sh` or
     `./submit.sh` stops with `Permission denied`. Run them with bash instead (`bash setup_env.sh`,
     `bash submit.sh check`): `submit.sh` then makes the scripts executable and the folder writable again, so
     `./submit.sh` works afterwards.
2. **Check `config.sh`.** It holds your Quartz settings (as in the sweep package), the calibrated currents
   `I_INJECT_NA` and `I_FS_NA`, `TI_S="180"`; `RUN_BASE` is `/N/slate/$USER/tinet_stdp_runs`.
3. **Check and time it:** `./submit.sh check`. The log in `check_logs/` must report "Self-test passed" (six NEURON
   cases, one with the FS current), the noise test "ok" and "STDP test passed", and gives the estimates.
4. **Run:** `./submit.sh run`. It makes `RUN_BASE/run_<stamp>/` and submits prep, then the 16 coarse tasks (after
   prep succeeds). The zoom tasks and finish follow by themselves.
5. **Follow it:** `squeue -u $USER`; `VENV/bin/python tinet.py status RUN_DIR` (each task, and the zoom plan once it
   is made); logs in `RUN_DIR/logs/`.
6. **If a task fails or Slurm kills its job:** `./submit.sh missing RUN_DIR` submits the tasks without output again
   (each continues from its last checkpoint). If every task has its output, it plans and submits the zoom (if not
   done yet) or submits finish.
7. **More simulated time:** `./submit.sh extend RUN_DIR 360` (for example) after the run has finished. Every task,
   the zoom tasks included, continues from its final state (weights, traces and weight series included); the zoom
   fields stay those of `RUN_DIR`.

## Outputs (in `RUN_DIR`)

As in the sweep package (`run_settings.json`, `prep_done.json`, `burnin.npz`, `zoom.json`, `results/`,
`final_state/`, `figures_<stamp>/`, `logs/`, `finish_submitted/`), with:
- `run_settings.json`: also `i_fs_nA`, the STDP rule and parameters, and the burn-in's FS rule;
- every task output and the merged `results/grid_parallel.npz`, `grid_parallel_baseline.npz` and
  `grid_parallel_noisy.npz`: also, per simulation,
  - `ee_t` (s) and `ee_mean` (µS): the mean RS→RS weight at 0, 1, 2, …, 180 s of TI;
  - `ee_final`: the final weight of each RS→RS NetCon (`ee_spec`: the initial weights);
  - the measures of the original code's `compute_weight_changes`: `ee_mean_dw`, `ee_std_dw`, `ee_mean_rel_dw`, and
    `ee_frac_pot`, `ee_frac_dep` (the fractions of NetCons with Δw above 2·10⁻⁶ w0, or below −2·10⁻⁶ w0);
- the figures: figures 1–4, 6, 7 and 9–11 as in the sweep package (figure 9's labels give both currents), and
  **figure 12**: the mean RS→RS weight (nS) against the time of TI, one panel per step (steps 6 and 8: one line per
  field; step 9: the mean ± SEM over the 100 repetitions per field), coloured by the field on a symmetric-log scale,
  0 V/m dashed black, the initial mean dotted.

## Files

| File | Purpose |
|---|---|
| `tinet.py` | driver: `check`, `ntasks`, `prep`, `task`, `next`, `finish`, `status`, `missing`, `extend`; with the FS current, the STDP outputs and the STDP test in `check` |
| `job.sh` | runs one command; after a task, submits what `tinet.py next` says (the zoom tasks or finish) |
| `submit.sh` | `check`, `run` (needs `I_INJECT_NA` and `I_FS_NA`), `missing`, `extend` |
| `config.sh` | your IU settings; `I_INJECT_NA`, `I_FS_NA`, `TI_S="180"`, `GRID_CHUNK=100`, `NOISY_CHUNK=100`, `RUN_BASE` |
| `model/vc2010_gpu_burnin_stdp.py`, `model/vc2010_gpu_noise_stdp.py` | new: the burn-in and noise kernels with STDP, made by `tools/make_stdp_modules.py` from the validated kernels (an explicit list of edits) |
| `model/net_run.py`, `net_resume.py`, `net_extend.py` | new: runs, checkpoints and `extend` with the FS current and STDP |
| `model/plotting_net_stdp.py` | new: figure 9 with both currents, figure 12 |
| `model/refs/selftest_nrn_dt0.005_2026_10_27.npz` | new: the NEURON self-test references, with a sixth case with the FS current (made by `tools/make_nrn_refs.py` in the NEURON environment) |
| `tools/make_stdp_modules.py` | new: writes the two STDP kernels |
| `tools/make_nrn_refs.py` | the sweep package's, with the sixth case |
| `model/` (other files), `tools/make_noise_module.py`, `setup_env.sh`, `requirements.txt` | unchanged copies of the sweep package's files |
| `MANIFEST.tsv` | sha1 of every file in `model/` (21), checked at every start |

## Tests

Local tests on the lab's RTX 2080 Ti, 2026-10-27, folder `../iu_hpc_vc2010net_stdp_test_20261027_145243/`. Test
values: dt 0.005 ms, 1.156366 nA per RS cell (the 40 Hz current at that dt), 20 Hz beat. All passed.
- **STDP unit test (`stdp_unit_test.py`, `unit/`, rerun in `unit2/` after the FS-current edits).**
  - T0: the 228 plastic NetCons are the RS→RS NetCons by the kernel's own delivery structure (73 cell pairs, 34
    postsynaptic cells). The first version (folder `../iu_hpc_vc2010net_stdp_test_20261027_144218/`) took the
    postsynaptic cells from the synapse list before its sort; fixed.
  - T1: with STDP off, the new kernels give spike trains and final states bitwise equal to the old kernels (burn-in
    kernel: 3 fields; noise kernel: 3 seeds); STDP on with A₊ = A₋ = 0 equals STDP off.
  - T2: STDP on, 0.15 nA FS current, 0.3 s of TI at 0, 300 and 800 V/m: a CPU replay of the rule from the GPU run's
    own spikes and the NetCon delays gives the GPU's weight series and final weights to within 4.4·10⁻¹⁹ µS
    (2,718–2,892 RS→RS events per simulation).
  - T2b: with equal delays, the per-NetCon rule gives the original code's per-neuron weights exactly.
  - T3: a run stopped and resumed, and a run of 0.15 s extended to 0.3 s, equal an uninterrupted run (spikes, weight
    series, final weights).
- **Resume inside the TI (`stdp_resume_midti_test.py`).** A run stopped 41% into its TI and resumed equals the
  uninterrupted run (spikes, weight series, final weights).
- **FS current (`stdp_fs_cells_test.py`).** The current reaches exactly the six FS cells (the clamp array read back);
  six equal per-cell currents give the spikes of the single current; a run with FS currents stopped in the TI and
  resumed equals the uninterrupted run.
- **NEURON references (`make_nrn_refs_2026_10_27.log`) and `check` (`check_selftest_stdp.log`).** All six self-test
  cases gave identical NEURON and GPU spike trains, the sixth (1.156366 nA RS, 0.30 nA FS, 2 V/m) with 1378, 119 and
  145 RS, FS and LTS spikes; the noise test was ok; the STDP test (0.3 nA FS, 0.3 s of TI at 0, 300 and 800 V/m)
  matched its replay to within 4.4·10⁻¹⁹ µS (limit 1.6·10⁻¹⁵ µS).
- **Job flow (`stdp_flow_test.py`, `flow/`).** 1.168 nA (RS) and 0.25 nA (FS), whose burn-in gave RS 40.73, FS 1.17
  and LTS 45.63 Hz; 2 repetitions; 0.2 s of TI (extend: 0.4 s); weights recorded every 0.05 s (`RECORD_S` set to
  0.05 in the test's copy of `tinet.py`).
  - S1: `submit.sh run` ran prep, the 16 coarse tasks, the zoom (step 6: 500–1000 V/m; step 8: 0.2–0.5 and
    200–500 V/m; step 9: 0–0.1 V/m; equal to a recomputation in the test; 7 tasks) and finish (40 figure files,
    figure 12 included). The merged files' rates, spike trains and weight arrays equal the task outputs; all 24 jobs
    ended with exit 0.
  - S2 (two `next` at once), S3 (`missing` on the finished run) and S5 (one-field tasks, weights included) as in the
    sweep package; S6: the noise Gaussians equal numpy's (largest difference 7.1·10⁻¹⁴).
  - S4: `extend` to 0.4 s continued all 23 tasks and their weight series, kept the zoom and drew the 40 figure files.
  - S7: `check` with the FS current passed the self-test and the STDP test.
  - S8: prep with no FS current (FS mean 0 Hz) stopped with the LTS-state message and kept `burnin.npz`.

## Caveats

- **Not run on IU yet.** The times above are estimates; this package's check measures them again.
- **FS is not at 10 Hz.** One FS current gives either the LTS state (FS mean at most 5.7 Hz) or the FS state (three FS
  cells at 92–120 Hz, the LTS cells silent); this package uses the LTS state (your choice). The LTS cells stay at
  about 45 Hz.
- **The state can switch.** The chosen pair stayed in the LTS state throughout its noise-free burn-in, but at dt
  0.001 ms the states alternate at small current steps, so a field, STDP or the step-9 noise could move the network
  to the FS state during the TI (not seen in the burn-ins, which only went from the FS state to the LTS state). Prep
  passes on IU only if IU's GPU reproduces the burn-in; the 40 Hz burn-in of the 60-s package gave the same rates on
  IU's H100 as on the lab GPU.
- **Every simulation starts its TI from the spec weights**: the weights do not change in the burn-in or the settles.
- **Steps 6 and 8 have one simulation per field**, so their zoom and their weight curves follow single simulations.
