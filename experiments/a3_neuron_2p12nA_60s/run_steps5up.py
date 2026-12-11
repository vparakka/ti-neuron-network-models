"""
Steps 5-10 of main_gpu.py at i_inject = 2.12 nA (user request 2026-10-08: "run steps 5 and up in this
code with i_inject = 2.12 nA (so, 40.1 Hz firing at baseline). Save it to a different directory as well, don't
overwrite files.").
Same code as main_gpu.main() (its PRECISION = 'fp64', main's DT = 0.005 ms), with two changes:
  - I_INJECT = 2.12 nA instead of main.I_INJECT (0.2 nA);
  - steps 2 (validation) and 4 (Na-removed control) are skipped. Steps 1 (build the cell) and 3 (burn-in at 2.12 nA)
    are run because steps 5, 8, 9 and 10 need the cell and the burned-in state.
Steps 6 and 7 do not take i_inject (run_grid has no injected current), so they repeat the 2026-10-07 grids.
Outputs go to new folders results_<stamp>/ and figures_<stamp>/ in repo/runs/a3_neuron_2p12nA_60s/ (exist_ok=False).
Run with run_steps5up.sh.
"""
import os
import sys
import time
import json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs', 'a3_neuron_2p12nA_60s')   # outputs: repo/runs/a3_neuron_2p12nA_60s/
TI = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'neuron')   # repo/neuron
sys.path.insert(0, TI)

import main_gpu as MG  # noqa: E402
from main_gpu import (M, simulator, build_cell, check_dt_field_on, precision_check,  # noqa: E402
                                 generate_all_figures, burn_in, N_STEPS, PRECISION)

I_INJECT = 2.12  # nA (user, 2026-10-08)


def main():
    stamp = time.strftime('%Y%m%d_%H%M%S')
    resultsdir = os.path.join(RUNS_DIR, f'results_{stamp}')
    figdir = os.path.join(RUNS_DIR, f'figures_{stamp}')
    os.makedirs(resultsdir)
    os.makedirs(figdir)
    dt, i_inject = simulator.DT, I_INJECT
    json.dump({'dt_ms': dt, 'i_inject_nA': i_inject, 'precision': PRECISION, 'steps_run': [1, 3, 5, 6, 7, 8, 9, 10],
               'steps_skipped': [2, 4], 'main_gpu': MG.__file__},
              open(os.path.join(resultsdir, 'run_settings.json'), 'w'), indent=1)

    print("=" * 60)
    print("TI Pyramidal Cell Model — steps 5-10 of main_gpu at i_inject = 2.12 nA")
    print(f"  dt = {dt} ms, i_inject = {i_inject} nA, GPU precision of the grids: {PRECISION}")
    print("=" * 60)

    print(f"\n[1/{N_STEPS}] Building cell...")
    cell = build_cell()
    print(f"  {cell['n_comp']} compartments, {cell['gbar'].shape[1]} channel types")

    print(f"\n[2/{N_STEPS}] Validation: skipped (steps 5 and up requested)")

    print(f"\n[3/{N_STEPS}] Burn-in at {i_inject} nA, dt = {dt} ms (needed by steps 5, 8, 9, 10)...")
    t0 = time.time()
    burn = burn_in(cell, i_inject, dt)
    print(f"  Settled into indefinite firing after {burn['t_burn']:.1f} s "
          f"({burn['rate_late']:.1f} Hz, cycle of {burn['cycle_p']} spike(s)); {time.time()-t0:.1f}s")

    print(f"\n[4/{N_STEPS}] Na-removed control: skipped (steps 5 and up requested)")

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
