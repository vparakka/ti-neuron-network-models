"""
Entry point of the 2026-10-02 model package: the full TI pyramidal cell pipeline.

2026-10-02 package (user requests of 2026-10-02, "Option A, retune toward Hay" and "Dendritic channels, moved to
Hay's Figure 4 values"): Hay et al. 2011 soma (Figure 4 model), AIS (axon-initiation model, Table S2), dendrites
(Figure 4 model), leak and Ca2+ dynamics, tuned inside Hay's Table 2 limits (conductances.TUNED);
geometry fix (morphology); somatic spike detector with a refractory period (simulator).
Steps:
   1  build the cell
   2  validation against Hay et al. 2011 Table 1 at DT (validate): stops if it fails
   3  burn-in at I_INJECT (burnin): stops if the cell does not settle into indefinite firing
   4  Na-removed control at DT and I_INJECT (control): stops if any condition gives a count
   5  field-on dt check (dtcheck): stops if it fails
   6  grid, parallel        7  grid, perpendicular        8  grid, parallel + baseline current
   9  noisy grid (ultra-low field, 100 reps)               10 figures (plotting)
DT and I_INJECT must be set below first: they are to be chosen from dt x i_inject scans made with this package
(the 2026-09-24 scans do not apply to it). Outputs go to new time-stamped folders repo/runs/results_<stamp>/ and
repo/runs/figures_<stamp>/, created with exist_ok=False, so nothing is overwritten. Run with a fresh numba
cache, e.g.  NUMBA_CACHE_DIR=$(mktemp -d) PYTHONDONTWRITEBYTECODE=1 python3 -u main.py
"""
import sys
import os
import time
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DT = 0.005       # ms; set by the user on 2026-10-04
I_INJECT = 0.2000  # nA; set by the user on 2026-10-04

# DT must be set in simulator before run_grid/plotting/dtcheck import it (they import it at call time)
import simulator  # noqa: E402
if DT is not None:
    simulator.DT = DT

from cell import build_cell  # noqa: E402
from validate import run_all as validate_all  # noqa: E402
from control import na_removed_control  # noqa: E402
from run_grid import run_grid, run_grid_with_current, run_grid_noisy  # noqa: E402
from plotting import generate_all_figures  # noqa: E402
from burnin import burn_in  # noqa: E402
from dtcheck import check_dt_field_on  # noqa: E402

N_STEPS = 10


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def main():
    if DT is None or I_INJECT is None:
        raise SystemExit("main.py: set DT (ms) and I_INJECT (nA) at the top of the file first; they are "
                         "to be chosen from dt x i_inject scans made with the 2026-10-02 package.")
    basedir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')   # repo/runs/
    stamp = time.strftime('%Y%m%d_%H%M%S')
    resultsdir = os.path.join(basedir, f'results_{stamp}')
    figdir = os.path.join(basedir, f'figures_{stamp}')
    os.makedirs(resultsdir)  # exist_ok=False: never reuse a folder
    os.makedirs(figdir)
    dt, i_inject = simulator.DT, I_INJECT

    print("=" * 60)
    print("TI Pyramidal Cell Model — Full Pipeline (2026-10-02 package)")
    print(f"  dt = {dt} ms, i_inject = {i_inject} nA")
    print("=" * 60)

    print(f"\n[1/{N_STEPS}] Building cell...")
    cell = build_cell()
    print(f"  {cell['n_comp']} compartments, {cell['gbar'].shape[1]} channel types")

    print(f"\n[2/{N_STEPS}] Validation against Hay et al. 2011 Table 1...")
    val = validate_all(dt, cell=cell)
    json.dump(_jsonable(val), open(os.path.join(resultsdir, 'validation_hay2011_table1.json'), 'w'), indent=1)
    if not val['passed']:
        raise RuntimeError("Validation against Hay et al. 2011 Table 1 failed: " + ', '.join(val['fails']))

    print(f"\n[3/{N_STEPS}] Burn-in at {i_inject} nA, dt = {dt} ms...")
    t0 = time.time()
    burn = burn_in(cell, i_inject, dt)
    print(f"  Settled into indefinite firing after {burn['t_burn']:.1f} s "
          f"({burn['rate_late']:.1f} Hz, cycle of {burn['cycle_p']} spike(s)); {time.time()-t0:.1f}s")

    print(f"\n[4/{N_STEPS}] Na-removed control (detector must give zero counts)...")
    ctl = na_removed_control(i_inject, dt, n_workers=10, outdir=resultsdir)
    if not ctl['passed']:
        raise RuntimeError(f"Na-removed control failed: {ctl['n_nonzero']} of {ctl['n_conditions']} conditions "
                           f"gave counts; see {ctl['file']}")

    print(f"\n[5/{N_STEPS}] Field-on dt check at dt = {dt} ms...")
    chk = check_dt_field_on(dt, i_inject=i_inject, start_state=burn['state'], n_workers=10, outdir=resultsdir)
    if not chk['passed']:
        raise RuntimeError(f"Field-on dt check failed at dt = {dt} ms; see the table above and {chk['file']}")

    print(f"\n[6/{N_STEPS}] Grid search — parallel orientation...")
    t0 = time.time()
    par_file = run_grid(orientation='parallel', n_workers=10, outdir=resultsdir)
    print(f"  Parallel grid: {time.time()-t0:.1f}s")

    print(f"\n[7/{N_STEPS}] Grid search — perpendicular orientation...")
    t0 = time.time()
    perp_file = run_grid(orientation='perpendicular', n_workers=10, outdir=resultsdir)
    print(f"  Perpendicular grid: {time.time()-t0:.1f}s")

    print(f"\n[8/{N_STEPS}] Grid search — parallel + baseline current (from the burned-in state)...")
    t0 = time.time()
    baseline_file = run_grid_with_current(i_inject=i_inject, orientation='parallel', n_workers=10,
                                          outdir=resultsdir, start_state=burn['state'], burn_info=burn)
    print(f"  Baseline current grid: {time.time()-t0:.1f}s")

    print(f"\n[9/{N_STEPS}] Noisy grid search (ultra-low field, 100 reps; from the burned-in state)...")
    t0 = time.time()
    noisy_file = run_grid_noisy(i_inject=i_inject, noise_amp=0.05, noise_tau=3.0, n_reps=100,
                                orientation='parallel', n_workers=10, outdir=resultsdir,
                                start_state=burn['state'], burn_info=burn)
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
