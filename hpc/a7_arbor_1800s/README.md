# 1800-s TI run of the TI_pyramidal cell with the L5 axon arbor — IU HPC GPU package (2026-11-23)

> **In this repository.** This folder holds the package's own files; its `model/` folder and `MANIFEST.tsv` are
> assembled from the repository by `python3 hpc/make_package.py a7_arbor_1800s NEW_FOLDER`. Run `arbor/setup_arbor.sh` first (it makes `spec_TIAX_corrected.npz`); the burn-in state and the
> no-axon reference come from `results/`. Copy
> NEW_FOLDER to the cluster and fill in the account and e-mail settings of `config.sh`. The rest of this README
> is the authors' text for the paper's runs; folder names outside the package refer to their working copy
> (docs/PROVENANCE.md).

## Why

The PI asked (via the user, 2026-11-23) to "re-run the long run on the model with the new axon, at 0 and 20 Hz beat
frequency, and at those lower field strengths up to 5 V/m", to see whether the axon changes the tiny spike-count
differences of the no-axon 1800-s run (`TI_pyramidal/ti1800_runs/run_20261010_221724`, step 8: 72,183 spikes at 0 V/m;
Δf 0 Hz: −1 from 0.4 V/m, −3 at 1 V/m, −133 at 5 V/m; Δf 20 Hz: −1 from 0.9 V/m, −22 at 5 V/m).
User's choices (2026-11-23): the original field grid up to 5 V/m, and an IU HPC GPU package as for the no-axon run.

## What it runs

- **Cell:** `ti_arbor.build_cell_arbor(spec_TIAX_corrected.npz, 'full')`. These are the 15 TI_pyramidal
  compartments plus the Plan W arbor: Wang et al. 2022's L5_TTPC2_cADpyr232_1 axon, myelinated as in Aberra et al.
  2018 with the corrected myelin geometry, attached at the AIS distal end. In all, 3176 nodes.
- **Current and starting state:** 2.09 nA at the soma, the arbor cell's 40-Hz current (2026-11-22, strict rule:
  the smallest 0.01-nA multiple that settles at ≥ 40 Hz). The runs start from that current's burn-in,
  `model/state_arbor_2.090000.npz` (settled at 50 s, 40.1152 Hz, 3-spike cycle).
- **Field and solver settings:** TI with f1 = 1000 Hz and f2 = f1 + beat. Parallel field (x = apical axis). t = 0 at
  the start of TI. dt 0.005 ms, float64. No noise.
- **Conditions:** the 27 field values ≤ 5 V/m of the no-axon step-8 grid (0, 0.1 … 2.0 in steps of 0.1, 2.5 … 5.0 in
  steps of 0.5). 0 V/m is run once, since the beat does not matter without a field. The 26 nonzero fields run at
  each beat (0 and 20 Hz): **53 simulations**, 1800 s each, all on one GPU (one block per simulation).
- **Recorded:** all somatic spike times (detector as in the no-axon run: −10 mV, 2 ms refractory, time = start of the
  step), plus spike counts at the AIS end, the first node, the main-axon cut end and the 103 terminals (0 mV upward
  crossings, as the 2026-11-21 arbor runs). The final states are kept too.

## Solver

`gpu_arbor.py` is new code: a numba-CUDA version of `ti_arbor.simulate_arbor`, step for step.
- **Channel kinetics:** gates, currents and the Ca update use `simulator_gpu`'s device functions, which
  are the CPU model's own functions compiled for the GPU.
- **Voltage solve:** the matrix sums run in the CPU loop's order. The elimination gives each node its children's
  contributions in decreasing index order, as the CPU's `j = N-1 … 0` loop does. Unbranched chains are processed in
  parallel, level by level (14 levels, 210 chains).
- **Node order:** gates and currents take the nodes in mode order (16-gate, 9-gate, then passive nodes), so the
  32 threads of a warp do the same work. Each node's arithmetic does not depend on the order.
- **Agreement with the CPU:** to rounding, not bit for bit, because the GPU's exp/sin/log differ in the last bit.
- **Unchanged model files:** `model/` holds unchanged copies of the model files, checked against `MANIFEST.tsv` at
  every start.

## How to run on IU (Quartz)

1. Copy this folder to IU, for example next to the earlier packages.
2. Check `config.sh`. It is preset to your pair-package values: account YOUR_ACCOUNT, h100-single, `h100:1`, Python module
   `python/gpu/3.12.5`, venv `$HOME/venvs/ti300_2026_10_09` (same `requirements.txt`, so no new environment is
   needed), and `RUN_BASE=/N/slate/$USER/ti_arbor1800_runs`.
3. Run `./submit.sh check`. If it says Permission denied, run `bash submit.sh check`; that also restores the scripts'
   modes. The log is `check_logs/check_<job>.out` and should end with `CHECK ALL PASS`. It also prints the measured
   ms/step for the 53 simulations and the estimated GPU hours for 1800 s.
4. Run `./submit.sh run`. This makes `RUN_BASE/run_<stamp>/` and submits one task job:
   - The task writes a checkpoint every 30 min and stops 15 min before its time limit (`TIME_TASK`, 2 days).
   - A stopped task submits its next job itself (`AUTO_RESUBMIT=1`), which continues from the checkpoint.
   - When the task completes, it submits `finish`.
5. Progress: `./submit.sh status RUN_DIR`. If a job is lost, `./submit.sh missing RUN_DIR` continues the task from
   its checkpoint, or submits finish.
6. Results in `RUN_DIR/results/`:
   - `arbor1800.npz`: spike times, counts, monitor counts, final states and settings;
   - `summary.txt` / `summary.tsv`: ΔN = N(E) − N(0 V/m) per beat and field, with the no-axon run's ΔN at the same
     fields, ΔN at 60, 300, 600, 900, 1200, 1500 and 1800 s, and the axonal monitor counts;
   - `delta_n.png`.

   Copy the run folder back for the analysis.

## Time

Not measured on IU yet. The check job measures it on the H100. On the lab's RTX 2080 Ti, shared with two other GPU
processes, the 53-simulation batch took 3.99 ms per step, which would be about 400 h for 1800 s (3.6e8 steps). That
figure is not representative: the 2080 Ti runs float64 at 1/32 of its float32 rate (H100: 1/2), and the GPU was
shared. The task fits any duration:
it checkpoints and continues in new jobs (up to `MAX_JOBS` = 10 two-day jobs).

## Files

| file | what |
|---|---|
| `ti_arbor1800.py` | driver: check, setup, task, finish, status, missing |
| `gpu_arbor.py` | GPU solver (new) |
| `config.sh`, `submit.sh`, `job.sh`, `setup_env.sh`, `requirements.txt` | Slurm side, as in the earlier IU packages |
| `model/` | unchanged copies (`MANIFEST.tsv`: sha1 and source of each), the burn-in, the TIAX spec and `reference_noaxon_1800s.json` (made by `tools/make_reference.py` from the no-axon run's step-8 file) |
| `tools/` | local tests: `quicktest.py`, `validate_10s.py`, `flowtest_2026_11_23.sh` |

## Local tests (lab server, 2026-11-23)

All local tests ran on the lab's RTX 2080 Ti while it was shared with other processes. CPU references come from
`ti_arbor` (numba CPU).

- **`tools/quicktest.py`** (0.1 s = 20,000 steps from the burn-in, at 0 V/m, Δf 0 / 5 V/m and
  Δf 20 / 5 V/m):
  - GPU vs CPU: the same spike times (max |Δt| 0) and the same 106 monitor counts. Final states differ by at most
    3.8e-12 mV.
  - save/restore: bit-identical.
  - `FAST=True` vs the full expressions: equal to 2.3e-12 mV but not bit for bit, so `FAST=False` is used.
- **`tools/flowtest_2026_11_23.sh`** (a copy of the package with stub sbatch/srun/squeue, TI 0.1 s,
  output `../arbor_pkg_flowtest_20261123_161550/`):
  - permission repair on a read-only copy without execute bits: PASS;
  - check job: ALL PASS;
  - run with `TIME_TASK` 00:16:00: two time-limit stops, each resubmitted itself, resumed at steps 7,261 and 14,524,
    completed, and submitted finish;
  - the stopped-and-resumed results equal an uninterrupted run bit for bit;
  - the lock test stopped a second job (exit 4);
  - finish wrote `summary.txt`, `summary.tsv` and `delta_n.png`.
- **Node order in phase A** (mode 0, then mode 1, then mode 2, so that each warp's nodes share a mode): the
  53-simulation batch went from 7.48 to 3.99 ms/step under similar sharing. `tools/regress.py`: the
  53 × 0.1 s results are bit-identical to the flow-test run made before the change.
- **10-s validation** (`tools/validate_10s.py`, output `../arbor_gpu_validate_20261123_161034/`):
  10 s of TI (2,000,000 steps) from the burn-in, GPU vs CPU, 7 conditions: **ALL PASS**.
  - Conditions: Δf 20 Hz at 0, 0.5, 1, 2 and 5 V/m against the 2026-11-21 CPU runs
    (`../ti40hz_20261121_154840/field_arbor_2.090000_<E>.json`), and Δf 0 Hz at 2 and 5 V/m against new CPU runs in
    the output folder.
  - Every condition: 401 somatic spikes on both, the same spike times (max |Δt| 0 s), and equal counts at all
    106 monitors (401 each at the AIS end, the first node and the cut end).
  - Final states, stored only by the two Δf 0 Hz CPU runs: largest difference over all state variables 6.99e-12 at
    2 V/m and 1.4e-8 at 5 V/m.
  - GPU time: 5,135 s for the 7 simulations (2.57 ms/step on the shared 2080 Ti).
