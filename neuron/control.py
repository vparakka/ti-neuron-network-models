"""
Na-removed control for the 2026-10-02 model package (user request 2026-10-02: "fix the detector: a soma
threshold, a refractory period, and a Na-removed control that must give zero counts").

With both Na conductances removed (NaTa_t and Nap_Et2 set to 0 in every compartment) no action potential is
possible, so every spike the package's detector reports (simulator: upward crossing of V_THRESH at
DETECT_COMP, REFRACTORY ms apart) is an artefact. This module runs the conditions of every TI grid of the pipeline
with Na removed and passes only if no condition gives a count:
  'grid_parallel', 'grid_perpendicular'  run_grid.run_grid: 12 beats x 30 fields, no current;
                                         0.1 s field-free settle from init_state, then 1 s of TI
  'baseline'   run_grid_with_current: 12 beats x 66 fields at i_inject; 0.5 s settle with the current from
               init_state (the pipeline starts from the burned-in state, but without Na the cell does not fire,
               so there is nothing to burn in), then 1 s of TI
  'noisy'      run_grid_noisy: 12 beats x 21 fields at i_inject with the OU noise, the first N_NOISY_REPS
               repetitions of each condition (same seeds as run_grid_noisy); 0.5 s noisy settle, 1 s of TI
The grids below are copies of the definitions in run_grid.py (check_grids() compares them).
Counts cover the whole TI period (no 0.1 s discard, stricter than the analysis). The largest somatic voltage
during each TI run is saved as the margin to V_THRESH.
"""
import os
import time
import multiprocessing as mp
import numpy as np

from cell import build_cell, init_state
from simulator import run_simulation, V_THRESH, DETECT_COMP, REFRACTORY

F1 = 1000.0
BEATS = np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)
E_GRID = np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))
E_BASELINE = np.unique(np.concatenate([np.arange(0.0, 2.05, 0.1), np.arange(2.5, 10.5, 0.5), E_GRID]))
BEATS_NOISY = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160], dtype=float)
E_NOISY = np.arange(0.0, 2.05, 0.1)
N_REPS_PIPELINE = 100      # run_grid_noisy's n_reps in main (for the seeds)
N_NOISY_REPS = 2
NOISE_AMP, NOISE_TAU = 0.05, 3.0


def _remove_na(cell):
    cell['gbar'][:, 0] = 0.0   # NaTa_t
    cell['gbar'][:, 1] = 0.0   # Nap_Et2
    return cell


def _task(args):
    kind, orientation, beat, E, i_inj, dt, seed = args
    cell = _remove_na(build_cell())
    noise = dict(noise_amp=NOISE_AMP, noise_tau=NOISE_TAU) if kind == 'noisy' else dict(noise_amp=0.0)
    settle = run_simulation(cell, f1=F1, f2=F1 + beat, E_field=0.0, orientation=orientation,
                            duration=0.1 if kind.startswith('grid') else 0.5, dt=dt, rec_every=0,
                            state=init_state(cell), i_inject=i_inj, inject_comp=0,
                            noise_seed=seed, **noise)
    r = run_simulation(cell, f1=F1, f2=F1 + beat, E_field=E, orientation=orientation, duration=1.0, dt=dt,
                       rec_every=1, state=settle['final_state'], i_inject=i_inj, inject_comp=0,
                       noise_seed=None if seed is None else seed + 1000000, **noise)
    return len(r['spike_times']), float(r['soma_v'].max())


def conditions(i_inject):
    out = []
    for orientation in ('parallel', 'perpendicular'):
        out += [(f'grid_{orientation}', orientation, b, E, 0.0, None) for b in BEATS for E in E_GRID]
    out += [('baseline', 'parallel', b, E, float(i_inject), None) for b in BEATS for E in E_BASELINE]
    for i, b in enumerate(BEATS_NOISY):
        for j, E in enumerate(E_NOISY):
            for rep in range(N_NOISY_REPS):
                seed = 1 + (i * len(E_NOISY) + j) * N_REPS_PIPELINE + rep   # as run_grid_noisy's seed_counter
                out.append(('noisy', 'parallel', b, E, float(i_inject), seed))
    return out


def na_removed_control(i_inject, dt, n_workers=10, outdir=None):
    """Run the control (see the module docstring). Returns dict(passed, n_conditions, n_nonzero, file, ...)."""
    t0 = time.time()
    ok, missing = check_grids()
    if not ok:
        raise RuntimeError(f"control grids no longer match run_grid.py: {missing}")
    conds = conditions(i_inject)
    print(f"  Na-removed control: {len(conds)} conditions at dt = {dt} ms, i_inject = {i_inject} nA; detector "
          f"{V_THRESH:g} mV at comp {DETECT_COMP}, {REFRACTORY:g} ms refractory")
    with mp.Pool(n_workers) as pool:
        res = pool.map(_task, [(c[0], c[1], c[2], c[3], c[4], dt, c[5]) for c in conds], chunksize=4)
    counts = np.array([r[0] for r in res])
    vmax = np.array([r[1] for r in res])
    kinds = np.array([c[0] for c in conds])
    nonzero = np.flatnonzero(counts > 0)
    passed = nonzero.size == 0
    for k in np.unique(kinds):
        m = kinds == k
        print(f"    {k:18s} {m.sum():4d} conditions: counts > 0 in {(counts[m] > 0).sum()}, largest somatic V "
              f"{vmax[m].max():6.1f} mV (threshold {V_THRESH:g})")
    for n in nonzero[:10]:
        c = conds[n]
        print(f"    COUNTED: {c[0]} {c[1]} beat {c[2]:g} Hz, E {c[3]:g} V/m, I {c[4]:g} nA: {counts[n]} counts, "
              f"Vmax {vmax[n]:.1f} mV")
    print(f"  Na-removed control {'passed' if passed else 'FAILED'}: {nonzero.size} of {len(conds)} conditions "
          f"gave counts ({time.time() - t0:.0f} s)")
    out = dict(passed=passed, n_conditions=len(conds), n_nonzero=int(nonzero.size), dt=dt, i_inject=i_inject,
               v_thresh=V_THRESH, detect_comp=DETECT_COMP, refractory_ms=REFRACTORY,
               kind=kinds, orientation=np.array([c[1] for c in conds]), beat=np.array([c[2] for c in conds]),
               E=np.array([c[3] for c in conds]), current=np.array([c[4] for c in conds]),
               seed=np.array([-1 if c[5] is None else c[5] for c in conds]), counts=counts, vmax=vmax,
               elapsed_s=time.time() - t0)
    out['file'] = None
    if outdir is not None:
        path = os.path.join(outdir, 'na_removed_control.npz')
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, **{k: v for k, v in out.items() if k != 'file'})
        out['file'] = path
        print(f"  Saved: {path}")
    return out


def check_grids():
    """Compare these grid definitions with run_grid's source text (they must be the same)."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_grid.py'),
               encoding='utf-8').read()
    needles = ["np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)",
               "np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))",
               "np.arange(0.0, 2.05, 0.1)", "np.arange(2.5, 10.5, 0.5)",
               "np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160],",
               "seed_counter = 1", "noise_seed=seed + 1000000", "duration=0.1,", "duration=0.5,"]
    missing = [n for n in needles if n not in src]
    return len(missing) == 0, missing
