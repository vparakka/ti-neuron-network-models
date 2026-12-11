# VC2010 network: 40 Hz current, 60 s of TI at the 20 Hz beat, one field strength per GPU (IU's Quartz or Big Red 200)

> **In this repository.** This folder holds the package's own files; its `model/` folder and `MANIFEST.tsv` are
> assembled from the repository by `python3 hpc/make_package.py b1_network_60s NEW_FOLDER`. Run `network/setup_network.sh` first (it makes `spec_NET.npz`). Copy
> NEW_FOLDER to the cluster and fill in the account and e-mail settings of `config.sh`. The rest of this README
> is the authors' text for the paper's runs; folder names outside the package refer to their working copy
> (docs/PROVENANCE.md). The generators `tools/make_*.py` that it names are in `network/tools/`.

Standalone package, made 2026-10-26 from `../iu_hpc_vc2010net_1800s_2026_10_21` (which is unchanged). It follows the
feedback of 2026-10-26 on the 1800 s package:
- run **60 s of simulated time** at each field strength, for the **20 Hz beat only**;
- **each GPU runs one field strength**, so the field strengths run in parallel;
- **save all state variables at the end of the run**, so that the run can be continued if more simulated time is
  needed, without running the first 60 s again.

Everything else is the 1800 s package's: the Vierling-Claassen et al. 2010 network (noise-free network of the 40 Hz
scan, 36 °C), dt 0.001 ms (1 µs), 1.15515 nA per RS cell (the network's 40 Hz current at that dt), the burn-in, the
dt check, steps 6–9 with all their field strengths and step 9's 100 repetitions, checkpoints and job flow. Nothing
outside this folder is needed on IU.

## What it runs

| Step | What | Simulations | Tasks (GPU jobs) |
|---|---|---|---|
| 1, 3, 5 | network spec; burn-in at the current (0.5 s + 20 s; the run stops if the mean RS rate over the last 5 s is below 40 Hz); field-on dt check (reported only) | 1 + 16 | prep job |
| 6 | no current, field along +y (parallel), 0.1 s settle from rest; 30 fields (10–800 V/m) | 30 | 30 (one field each) |
| 7 | the same, field along +x (perpendicular) | 30 | 30 |
| 8 | the current, field along +y, from the burned-in state; 66 fields (0–800 V/m) | 66 | 66 |
| 9 | the current plus OU noise (0.05 nA, 3 ms) on all 48 cells, field along +y, from the burned-in state, 0.5 s noisy settle; 21 fields (0–2 V/m) × 100 repetitions | 2,100 | 21 (one field, its 100 repetitions, each) |
| 10 | merge, figures 1–11 | | finish job |

All at the 20 Hz beat (1000 Hz and 1020 Hz carriers), 60 s of TI per simulation: 2,226 simulations in 147 tasks.
Each step-9 simulation keeps the noise seed it has in the 1800 s package's full grid (all 12 beats), so it is that
grid's simulation (only shorter): seeds 4201–6300 at 20 Hz.

**Changes from the 1800 s package:**
1. `TI_S="60"` and `BEATS_HZ="20"` in `config.sh`; prep records them in `run_settings.json`. A beat must be one of
   `run_grid`'s and `run_grid_noisy`'s beats (0, 10, 20, 30, 40, 50, 60, 80, 100, 120 Hz).
2. One field strength per task: `GRID_CHUNK=1` (steps 6–8: one simulation per task) and `NOISY_CHUNK=100` (step 9: one
   field's 100 repetitions per task). Larger chunks give the same results with fewer, longer tasks.
3. **Final states.** When a task's run ends, it is saved once more and kept in `RUN_DIR/final_state/`:
   - `<task>.npz`: every device array of the batch except the static model arrays, i.e. all state variables of every
     simulation (voltages, channel and synapse states, NetCon states), the event queues (spikes on their way), the
     spikes still to be delivered, the noise generators (MT19937 states, cached Gaussian, OU values), the clock and
     the field settings; plus the run's parameters (`model/net_resume_nostdp.py`, the checkpoint format);
   - `<task>.seg0000.npz`, …: the spike times of the whole TI of every simulation and cell.
4. **`./submit.sh extend RUN_DIR TI_S`** makes a new run folder whose tasks continue those of `RUN_DIR` from their
   final states to `TI_S` s of TI (`model/net_extend_nostdp.py`; no prep, no rerun of the first part). Its outputs
   and figures are those of a run of `TI_S` s from the start (tested bit for bit, see Tests). It writes nothing into
   `RUN_DIR`. An extended run keeps its own final states, so it can be extended again.
5. Figures (`model/plotting_net_nostdp.py`): with one beat, the beat-by-field maps (figures 4, 5, 7, 10) are drawn
   as curves against the field, each beat is drawn once in figures 7 and 11, and figure 11 has no ANOVA across beats.
   With all 12 beats the figures are those of the 1800 s package.
6. The driver is `tinet.py`; jobs are named `tinet_*`; `RUN_BASE` is `/N/slate/$USER/tinet_runs`.
7. `config.sh` holds your IU settings from the 1800 s package (account YOUR_ACCOUNT, `h100-single`, `h100:1`,
   `python/gpu/3.12.5`, the same environment) and `TIME_TASK="06:00:00"`. `submit.sh` loads `PY_MODULE` on the login
   node too, if the `module` command is there.

## Time and cost (estimates)

From the check job on Quartz's H100 (job 12463150, 2026-10-26: 1 simulation × 2 s in 36.7 s; 64 noisy simulations
× 2 s in 212.9 s), scaled linearly:
- a grid task (1 simulation, 60 s): about 0.3 h; a noisy task (100 simulations, 60.5 s): about 2.8 h (assuming the
  time per simulation at 100 is that at 64);
- about 97 GPU-hours in all (126 × 0.3 h + 21 × 2.8 h), plus about 0.1 h of prep;
- with 40 GPUs at once (`h100-single`'s limit per user), about 4 h from the first task to the last, plus queue
  waits, prep and finish. The 21 noisy tasks set the length.
- Steps 6–8 with one simulation per GPU use about 39 of the 97 GPU-hours. With `GRID_CHUNK=66` they would use about
  2.4 GPU-hours (3 tasks of 30, 30 and 66 fields; estimate) with the same results, at the cost of about 1.2 h for the
  longest of them.
- Extending to a longer TI costs the added time at the same rate: 60 s more is about the same again.

`./submit.sh check` measures these on the GPU you get and prints the per-task times, the GPU hours and the jobs per
task for `TI_S`, `BEATS_HZ` and the chunk sizes in `config.sh`.

## How to run it

1. **Copy this folder** to Quartz or Big Red 200 (for example next to the 1800 s package).
   - Some copy tools drop the scripts' execute permission or make the copy read-only; then `./setup_env.sh` or
     `./submit.sh` stops with `Permission denied`. Run them with bash instead (`bash setup_env.sh`,
     `bash submit.sh check`): `submit.sh` then makes the scripts executable and the folder writable again, so
     `./submit.sh` works afterwards.
2. **Check `config.sh`.** It already holds your Quartz settings; change `PARTITION` and `GPUS` for Big Red 200
   (`gpu`, `"1"`). The environment `VENV` is the one you already have (`setup_env.sh` is only needed for a new one).
3. **Check and time it:** `./submit.sh check`. The log in `check_logs/` must report "Self-test passed" and the noise
   test "ok", and gives the estimates.
4. **Run:** `./submit.sh run`. It makes `RUN_BASE/run_<stamp>/` and submits prep, then the array of 147 tasks (after
   prep succeeds). The task that writes the last missing output submits finish.
5. **Follow it:** `squeue -u $USER`; `VENV/bin/python tinet.py status RUN_DIR` (each task: done with its final state,
   or its checkpoint); logs in `RUN_DIR/logs/`.
6. **If a task fails or Slurm kills its job:** `./submit.sh missing RUN_DIR` (as in the 1800 s package; each task
   continues from its last checkpoint; it also reruns a task whose final state a killed job left unfinished).
7. **More simulated time:** `./submit.sh extend RUN_DIR 120` (for example) after the run has finished. It checks
   that every task has its output and final state, makes `RUN_BASE/run_<stamp>/` and submits the array; each task
   copies its final state from `RUN_DIR`, continues to 120 s and keeps its new final state; finish follows. The new
   run takes dt, current, beats and chunk sizes from `RUN_DIR`'s `run_settings.json`, not from `config.sh`.

## Outputs (in `RUN_DIR`)

As in the 1800 s package (`run_settings.json`, `prep_done.json`, `burnin.npz`, `results/`, `figures_<stamp>/`,
`logs/`, `finish_submitted/`), with:
- `run_settings.json`: also `beats_hz`, `final_states` and, in an extended run, `extends` (the run it continues,
  its TI, and the earlier links);
- `results/grid_*.npz`: shaped (1 beat, field, cell); `results/grid_parallel_noisy.npz`: (1 beat, 21 fields,
  100 repetitions, 48 cells), with the seeds (`seeds`);
- `final_state/`: one final state per task (see above). `ckpt/` holds only the checkpoints of unfinished tasks and is
  empty at the end.

## Files

| File | Purpose |
|---|---|
| `tinet.py` | driver: `check`, `ntasks`, `prep`, `task`, `finish`, `status`, `missing`, `extend` |
| `config.sh`, `submit.sh`, `job.sh`, `setup_env.sh`, `requirements.txt` | as in the 1800 s package (`submit.sh` with `extend`) |
| `model/net_extend_nostdp.py` | new: continuation of a final state to a longer TI |
| `model/plotting_net_nostdp.py` | new: the figures for runs with some of the beats |
| `model/` (other files), `tools/` | unchanged copies of the 1800 s package's files |
| `MANIFEST.tsv` | sha1 of every file in `model/`, checked at every start |

## Tests

Local tests on the lab's RTX 2080 Ti, 2026-10-26, folder `../iu_hpc_vc2010net_60s_test_20261026_185550/` (`ext/`,
`flow/`; scripts `ext_test.py`, `flow60_test.py`, `fig_final.py`). Test values: dt 0.005 ms and 1.156366 nA (the
network's 40 Hz current at that dt, as in the 1800 s package's tests), beat 20 Hz, 2 repetitions, 0.2–0.9 s of TI.
- **Continuation (`ext_test.py`, part 1).** Runs of 0.3 s continued to 0.6 s and then to 0.9 s with `extend` gave
  task outputs identical in every array (wall time and drain counts excepted) to runs of 0.6 s and 0.9 s from the
  start: all 4 tasks of each (one per grid; up to 103,695 spikes per task), then identical merged files and the same
  50 figure files. During the continuations one task stopped once and its next job was killed (SIGKILL); another
  stopped 59 times. The continuations did not change the older runs' final states; at the end every run's `ckpt/`
  was empty and every final state complete. Step 9's seeds at 20 Hz were 85–126 (2 repetitions), those of the full
  grid.
- **One field per task (part 2).** At the default chunks the run has 147 tasks; tasks `grid_parallel_000`, `_001`,
  `grid_parallel_baseline_000` and `noisy_000` (one field each) were identical to the same simulations run in one
  batch. (The first two runs of this part stopped early: an error of the test script, then a `MANIFEST.tsv` mismatch
  because the plotting module was edited during the run. The third run, E6c, used the final files.)
- **Stops around the final state (part 3).** A task whose job was killed after its final save (output deleted)
  ran again and gave the same output; a task whose job was killed before its final state was kept was listed by
  `missing`, and its rerun kept the final state.
- **Job flow (`flow60_test.py`, fake `sbatch`, `srun`, `squeue`).** `submit.sh run` with `TI_S` 0.2 s and chunks
  of 30 grid and 2 noisy simulations (26 tasks; prep with 2 repetitions): prep, every task through `job.sh`, finish
  submitted by the last task (50 figure files); `status` listed all 26 tasks as done with their final states, and
  `ckpt/` was empty. `submit.sh extend RUN 0.4`: the new run's 26 tasks, finish and the same checks, all passed.
  `extend` refused a shorter TI and a run with a missing output (exit 1) without making a folder. `check` at the
  package's defaults: self-test passed, 147 tasks, the estimate lines printed.
- **Figures of the final files (`fig_final.py`).** `finish` on a copy of the 0.9 s run with the final plotting module
  drew the same 50 figure files.

## Caveats

- **Not run on IU yet.** The estimates above come from the 1800 s package's H100 check; this package's own check
  measures them again.
- **Disk (estimate).** In the tests a final state held about 0.21 MB per simulation (0.34 MB with noise) plus about
  8 bytes per spike, and a simulation with the current had about 1,750 spikes per simulated second (48 cells). At
  60 s that is about 1.1 MB per step-8 task, 0.2 MB per step-6/7 task and 120 MB per noisy task: about 2.6 GB of
  final states in all, plus about 0.1 GB of outputs. A continuation makes a new run folder whose final states hold
  all spikes from the start: each further 60 s adds about 1.9 GB; the older run folders stay until you delete them.
- **Statistics.** The step-9 statistics (100 repetitions per field) are those of the 1800 s package; with 60 s per
  simulation each repetition's rate is less precise than with 1800 s. The network's cells are coupled, so the 36 RS
  cells do not count as 36 independent samples.
