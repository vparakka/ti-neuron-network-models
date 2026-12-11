# TI pyramidal cell: 2.12 nA run with 1800 s of TI, as GPU jobs on IU's Quartz or Big Red 200

> **In this repository.** This folder holds the package's own files; its `model/` folder and `MANIFEST.tsv` are
> assembled from the repository by `python3 hpc/make_package.py a3_a4_neuron_1800s NEW_FOLDER`. Copy
> NEW_FOLDER to the cluster and fill in the account and e-mail settings of `config.sh`. The rest of this README
> is the authors' text for the paper's runs; folder names outside the package refer to their working copy
> (docs/PROVENANCE.md).

Standalone package, made 2026-10-10 from the 300 s package of 2026-10-09 (`iu_hpc_2p12nA_300s_2026_10_09`). It
runs the 2.12 nA run of the TI pyramidal-cell model (`TI_pyramidal/iinject_2p12_2026_10_08/run_steps5up.py`,
which ran 60 s of TI per simulation) with **1800 s of TI per simulation**, on NVIDIA GPUs through Slurm. Nothing
outside this folder is needed.

## What it runs

Same model, protocols, seeds and outputs as the 2.12 nA run:

| Step | What | Where it runs here |
|---|---|---|
| 1 | build the cell | prep job |
| 2 | validation against Hay et al. 2011 | skipped (as in the 2.12 nA run) |
| 3 | burn-in at 2.12 nA (CPU); the burned-in state is saved and used by every later job | prep job |
| 4 | Na-removed control | skipped (as in the 2.12 nA run) |
| 5 | field-on dt check (1 s of TI, unchanged); the run stops if it fails | prep job |
| 6, 7 | grids without current, parallel and perpendicular (360 simulations each) | array tasks 0, 1 |
| 8 | grid with 2.12 nA, parallel (792 simulations) | array task 2 |
| 9 | noisy grid, 100 repetitions (25,200 simulations), split into chunks of `NOISY_CHUNK` | array tasks 3 and up |
| 10 | figures 1–11 | finish job (after merging step 9's chunks) |

- Time step: dt = 0.005 ms (`main.DT`). GPU arithmetic: `fp64` (`main_gpu.PRECISION`).
- Changes from the 2.12 nA run, both set at run time; the model files are not edited:
  - `TI_DURATION = 1800 s`, set in `run_grid` before the GPU grid code imports it.
  - `SPIKE_BUFFER = 1800 s / 2 ms + 1 = 900001`, so the buffer can't fill. That's the same rule as
    `resume_step8.py`; the 60 s run crashed in step 8 when the buffer filled.
- Changes from the 300 s package, besides the duration: the driver is `ti1800.py` (was `ti300.py`), `RUN_BASE` is
  `$HOME/ti1800_runs`, and `NOISY_CHUNK` is 4096 (was 8192). At 1800 s each simulation's spike buffer is 900001
  doubles, so a chunk of 8192 would need 59 GB of GPU memory, more than an A100's 40 GB; 4096 needs 29.5 GB. Step 9
  then has 7 tasks (6 × 4096 + 624). The model files are the same.
- Step 9's chunks use `run_grid_noisy`'s conditions, order and seeds. Each simulation has its own noise seeds, so
  the chunks give the same simulations as the whole grid. The finish job merges them into
  `grid_parallel_noisy.npz` with `run_grid_noisy`'s fields, plus three fields describing the chunks.
- `model/` holds copies of the 19 model files. All are unchanged except `plotting.py`, updated on
  2026-10-10 so that Fig 11's middle panel uses a symlog y-axis (the same edit as in
  `TI_pyramidal/plotting.py`). `MANIFEST.tsv` lists their sha1 sums, and every job checks them before
  it starts.

## Files

| File | Purpose |
|---|---|
| `ti1800.py` | driver: `check`, `ntasks`, `prep`, `task`, `finish`, `status`, `missing` (see its docstring) |
| `config.sh` | your settings: account, partition, GPU, memory, time limits, paths |
| `setup_env.sh` | makes the Python environment (run once, on a login node) |
| `submit.sh` | submits the jobs: `check`, `run`, `missing RUN_DIR` |
| `job.sh` | the Slurm job script that `submit.sh` submits |
| `requirements.txt` | the exact package versions of the GPU environment the model was developed in (Python 3.12) |
| `model/`, `MANIFEST.tsv` | model code and checksums |

## How to run it

These steps follow IU's KB article *Run GPU-accelerated jobs on Quartz or Big Red 200 at IU* (KB0022436) and
*Use Slurm to submit and manage jobs on IU's research computing systems* (KB0023298).

1. **Access.** Your allocation comes through RT Projects. Its Slurm Account Name is on the RT Projects "Home" page,
   under "Submitting Slurm Jobs with your Project's Account".
2. **Copy this folder** to Quartz or Big Red 200, for example into your home directory or Slate.
   - Some copy tools drop the scripts' execute permission or make the copy read-only; then `./setup_env.sh` or `./submit.sh` stops with `Permission denied`. Run them with bash instead (`bash setup_env.sh`, `bash submit.sh check`): `submit.sh` then makes the scripts executable and the folder writable again, so `./submit.sh` works afterwards (added 2026-10-26).
3. **Edit `config.sh`.**
   - Set `ACCOUNT` and `PARTITION`.
   - GPU partitions from KB0022436:
     - Big Red 200: `gpu` (A100 40 GB)
     - Quartz: `v100` (V100 32 GB), `h100-single` (H100 80 GB; each job gets a quarter of a node) and
       `h100-multi` (H100).
     - Quartz renamed `gpu` to `v100` and `hopper` to `h100-multi` on August 9, 2026; the old names are rejected.
   - For `h100-single`, the KB example uses `--gpus-per-node h100:1`, so set `GPUS="h100:1"`.
   - Set `PY_MODULE` to a Python 3.11 or newer module (`module spider python` lists them).
4. **Make the environment** on a login node: `./setup_env.sh`. Skip this if you made it for the 300 s package:
   `VENV` in `config.sh` points to that environment (same `requirements.txt`), and `setup_env.sh` stops if `VENV`
   exists.
   - It installs `requirements.txt` into `VENV`, including CUDA 12.9 from pip, so no CUDA module is needed.
   - Login-node processes are limited to 20 minutes of CPU time; pip normally stays well under that.
5. **Check and time it:** `./submit.sh check` (one GPU job, under an hour).
   - The log in `check_logs/` shows the GPU and CUDA versions.
   - It shows a **self-test**: GPU `fp64` against the CPU code on 5 short runs, which must report "Self-test
     passed".
   - It shows **time estimates** for each task at 1800 s, extrapolated from a 2 s run.
6. **Set the time limits** in `config.sh` from those estimates.
   - `TIME_TASK` has to cover the longest task, with some margin, and stay within the partition's limit
     (`sinfo -p PARTITION -o "%P %l"`; KB0022436's sample output shows `2-00:00:00` for Big Red 200's `gpu`).
   - If one noisy chunk wouldn't fit, lower `NOISY_CHUNK`, for example to 2048. That gives more, shorter tasks with
     the same results.
7. **Submit the run:** `./submit.sh run`.
   - It makes `RUN_BASE/run_<stamp>/` and submits three jobs: prep → array of tasks → finish.
   - Each job starts only if the previous one succeeded. The array tasks can run at the same time on different
     GPUs.
8. **Follow it:**
   - `squeue -u $USER`.
   - `VENV/bin/python ti1800.py status RUN_DIR` lists each task as done or not.
   - Job logs are in `RUN_DIR/logs/`.
9. **If a task fails** (for example, it hits the time limit), its dependent jobs never start. Cancel them
   (`scancel`), fix the cause, then run `./submit.sh missing RUN_DIR`. That resubmits only the tasks without a
   complete output, then finish. Tasks that finished are never rerun.

## Outputs (in `RUN_DIR`)

- `run_settings.json`: settings, versions, the GPU used and the task list. `prep_done.json`: burn-in summary.
  `burnin.pkl`: the burned-in state.
- `results/`:
  - `dtcheck_field_on.npz`
  - `grid_parallel.npz`, `grid_perpendicular.npz`, `grid_parallel_baseline.npz`, `grid_parallel_noisy.npz`
  - `noisy_chunks/` with one file per chunk (rates, spike counts, spike-time sums)
- `figures_<stamp>/`: figures 1–11, PNG and PDF.
- `logs/`: one log per job.

## Caveats

- **This 1800 s version has not been run yet.** Its code is the 300 s package's, with the changes listed under
  "What it runs".
  - The 300 s package ran on Big Red 200 (A100 40 GB) on 2026-10-10. All 7 array tasks finished. Over their first
    60 s, its spike trains matched the 60 s run on the lab's GPU within 1 µs in all 1512 simulations of steps 6–8.
  - Before that, on 2026-10-10, the 300 s package was tested on the lab's RTX 2080 Ti with the whole chain
    (check → prep → 9 tasks → finish), shortened to 0.3 s of TI, 2 repetitions and chunks of 100:
    - Self-test: identical spike times on the GPU and CPU in all 5 cases.
    - Burn-in: 40.0 s, 40.2 Hz, 3-spike cycle, as in the 2026-10-08 run. dt check: passed, 28 of 28.
    - Noisy grid: the merged chunks gave rates identical to `run_grid_noisy` on all 504 simulations at once, and
      spike counts and spike-time sums identical to a single batch of all simulations.
    - Figures: all 11 made.
- **CUDA versions.** The environment uses CUDA 12.9 from pip. If the check job fails with a CUDA error about the
  PTX or toolchain version, the node's driver is probably older. Compare the CUDA version that `nvidia-smi` reports
  at the top of the job log with 12.9.
- **Speed.** Measured for the 300 s package on Big Red 200 (A100 40 GB): prep 3.5 min; grid tasks 1338, 1338 and
  1348 s; noisy chunks of 8192 simulations 6840–6844 s, and the last chunk (624) 1583 s; finish 51 s. Scaled ×6
  to 1800 s (estimates, not measurements): about 2.2 h per grid task, 5.7–6.7 h per noisy chunk of
  4096 (between half the 8192 time and a straight line through the 624 and 8192 times), 2.6 h for the last
  chunk of 624, and 44–49 GPU hours in all. With all tasks running at once, the run would take about
  6–7 h. The check job gives estimates for the GPU you get.
- **Monthly maintenance.** IU's research supercomputers have a maintenance window on the second Sunday of each
  month, 7am–7pm.
