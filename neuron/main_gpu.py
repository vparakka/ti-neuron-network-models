"""
GPU version of main.py (2026-10-07, user request "Rewrite the code set to use GPUs ... create new
versions"; main.py and the other original files are unchanged).

Same steps, DT and I_INJECT as main (imported from it), with every batch of independent simulations on
the GPU (simulator_gpu):
   1  build the cell                                   2  validation against Hay et al. 2011 Table 1 (CPU)
   3  burn-in at I_INJECT (CPU)                        4  Na-removed control, 1 s of TI (GPU, 'fp64')
   5  field-on dt check, 1 s of TI (GPU, 'fp64')       5b precision check of 'mixed' against 'fp64' (GPU; only
                                                          if PRECISION == 'mixed'; stops if it fails)
   6-9 grids: parallel, perpendicular, + current, noisy (GPU, PRECISION)
  10  figures (plotting, with analysis_duration)
Steps 2-3 stay on the CPU: they are single sequential runs (validation searches, one 40 s burn-in), which a GPU runs
more slowly than a CPU core. Steps 4-5 use the original control and dt-check code with their pools replaced by GPU
batches (checks_gpu). PRECISION: 'mixed' (float32 rate functions, float64 states; about 5 times
faster on this GPU) or 'fp64' (the CPU arithmetic); see simulator_gpu.
Outputs go to new time-stamped folders repo/runs/results_gpu_<stamp>/ and repo/runs/figures_gpu_<stamp>/,
created with exist_ok=False. Run with the GPU environment (environment/README.md) and a fresh numba cache:
  NUMBA_CACHE_DIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1 python -u main_gpu.py
"""
import sys
import os
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import main as M  # noqa: E402  (sets simulator.DT = M.DT)
import simulator  # noqa: E402

from cell import build_cell  # noqa: E402
from validate import run_all as validate_all  # noqa: E402
from checks_gpu import na_removed_control, check_dt_field_on, precision_check  # noqa: E402
from plotting import generate_all_figures  # noqa: E402
from burnin import burn_in  # noqa: E402

N_STEPS = 10
PRECISION = 'fp64'    # GPU precision of the grids: 'mixed' or 'fp64' (user's choice 2026-10-07: 'fp64')


def main():
    if M.DT is None or M.I_INJECT is None:
        raise SystemExit("main_gpu.py: DT and I_INJECT must be set in main.py.")
    basedir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')   # repo/runs/
    stamp = time.strftime('%Y%m%d_%H%M%S')
    resultsdir = os.path.join(basedir, f'results_gpu_{stamp}')
    figdir = os.path.join(basedir, f'figures_gpu_{stamp}')
    os.makedirs(resultsdir)  # exist_ok=False: never reuse a folder
    os.makedirs(figdir)
    dt, i_inject = simulator.DT, M.I_INJECT

    print("=" * 60)
    print("TI Pyramidal Cell Model — Full Pipeline (2026-10-02 package, GPU grids 2026-10-07)")
    print(f"  dt = {dt} ms, i_inject = {i_inject} nA, GPU precision of the grids: {PRECISION}")
    print("=" * 60)

    print(f"\n[1/{N_STEPS}] Building cell...")
    cell = build_cell()
    print(f"  {cell['n_comp']} compartments, {cell['gbar'].shape[1]} channel types")

    print(f"\n[2/{N_STEPS}] Validation against Hay et al. 2011 Table 1...")
    val = validate_all(dt, cell=cell)
    json.dump(M._jsonable(val), open(os.path.join(resultsdir, 'validation_hay2011_table1.json'), 'w'), indent=1)
    if not val['passed']:
        raise RuntimeError("Validation against Hay et al. 2011 Table 1 failed: " + ', '.join(val['fails']))

    print(f"\n[3/{N_STEPS}] Burn-in at {i_inject} nA, dt = {dt} ms...")
    t0 = time.time()
    burn = burn_in(cell, i_inject, dt)
    print(f"  Settled into indefinite firing after {burn['t_burn']:.1f} s "
          f"({burn['rate_late']:.1f} Hz, cycle of {burn['cycle_p']} spike(s)); {time.time()-t0:.1f}s")

    print(f"\n[4/{N_STEPS}] Na-removed control (detector must give zero counts)...")
    ctl = na_removed_control(i_inject, dt, outdir=resultsdir)
    if not ctl['passed']:
        raise RuntimeError(f"Na-removed control failed: {ctl['n_nonzero']} of {ctl['n_conditions']} conditions "
                           f"gave counts; see {ctl['file']}")

    print(f"\n[5/{N_STEPS}] Field-on dt check at dt = {dt} ms...")
    chk = check_dt_field_on(dt, i_inject=i_inject, start_state=burn['state'], n_workers=10, outdir=resultsdir)
    if not chk['passed']:
        raise RuntimeError(f"Field-on dt check failed at dt = {dt} ms; see the table above and {chk['file']}")

    if PRECISION == 'mixed':
        print(f"\n[5b/{N_STEPS}] Precision check of the GPU's 'mixed' precision against 'fp64'...")
        pc = precision_check(dt, i_inject, burn['state'], outdir=resultsdir)
        if not pc['passed']:
            raise RuntimeError(f"Precision check failed; see the table above and {pc['file']}. "
                               "Set PRECISION = 'fp64' to run the grids in float64.")

    import run_grid_gpu as RG

    print(f"\n[6/{N_STEPS}] Grid search — parallel orientation (GPU)...")
    t0 = time.time()
    par_file = RG.run_grid(orientation='parallel', outdir=resultsdir, precision=PRECISION)
    print(f"  Parallel grid: {time.time()-t0:.1f}s")

    print(f"\n[7/{N_STEPS}] Grid search — perpendicular orientation (GPU)...")
    t0 = time.time()
    perp_file = RG.run_grid(orientation='perpendicular', outdir=resultsdir, precision=PRECISION)
    print(f"  Perpendicular grid: {time.time()-t0:.1f}s")

    print(f"\n[8/{N_STEPS}] Grid search — parallel + baseline current (from the burned-in state, GPU)...")
    t0 = time.time()
    baseline_file = RG.run_grid_with_current(i_inject=i_inject, orientation='parallel', outdir=resultsdir,
                                             start_state=burn['state'], burn_info=burn, precision=PRECISION)
    print(f"  Baseline current grid: {time.time()-t0:.1f}s")

    print(f"\n[9/{N_STEPS}] Noisy grid search (ultra-low field, 100 reps; from the burned-in state, GPU)...")
    t0 = time.time()
    noisy_file = RG.run_grid_noisy(i_inject=i_inject, noise_amp=0.05, noise_tau=3.0, n_reps=100,
                                   orientation='parallel', outdir=resultsdir,
                                   start_state=burn['state'], burn_info=burn, precision=PRECISION)
    print(f"  Noisy grid: {time.time()-t0:.1f}s")

    print(f"\n[10/{N_STEPS}] Generating figures...")
    generate_all_figures(cell, par_file, perp_file, baseline_file, noisy_file,
                         i_inject=i_inject, start_state=burn['state'], figdir=figdir)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"  Results: {resultsdir}/")
    print(f"  Figures: {figdir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
