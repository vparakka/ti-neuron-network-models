"""
GPU version of run_grid (2026-10-07, user request "Rewrite the code set to use GPUs ... create new
versions"). Same three grids, protocols (settles, TI_DURATION, field, current, noise seeds) and .npz contents as
run_grid, but every simulation of a grid runs at once on the GPU through
simulator_gpu.run_batch instead of a CPU process pool. run_grid.py is unchanged: this module
imports its TI_DURATION, _model_info and _burnin_fields, and check_grids() confirms that the grid definitions
below still match its source. Each .npz also records the precision ('fp64' or 'mixed'), the GPU (gpu_name, gpu_cc, numba_cuda, engine) and the GPU
time (gpu_seconds).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_grid import TI_DURATION, _model_info, _burnin_fields  # noqa: E402

PROGRESS_S = 300  # s between progress lines of the long runs


def check_grids():
    """Compare the grid definitions below with run_grid's source text (they must be the same)."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_grid.py'),
               encoding='utf-8').read()
    needles = ["np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)",
               "np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))",
               "np.arange(0.0, 2.05, 0.1)", "np.arange(2.5, 10.5, 0.5)",
               "np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160],",
               "seed_counter = 1", "noise_seed=seed + 1000000", "duration=0.1,", "duration=0.5,", "f1 = 1000.0"]
    missing = [n for n in needles if n not in src]
    if missing:
        raise RuntimeError(f"run_grid_gpu: grid definitions no longer match run_grid.py: "
                           f"{missing}")


def _save(outfile, **kw):
    import simulator_gpu as G
    np.savez(outfile, ti_duration_s=TI_DURATION, **kw, **_model_info(), **G.device_info())


def _spike_grid(spikes, n_beat, n_field):
    spike_data = np.empty((n_beat, n_field), dtype=object)
    idx = 0
    for i in range(n_beat):
        for j in range(n_field):
            spike_data[i, j] = spikes[idx]
            idx += 1
    return spike_data


def run_grid(orientation='parallel', outdir='results_gpu', precision=None):
    """GPU version of run_grid.run_grid: no current, 0.1 s field-free settle from init_state, then
    TI_DURATION of TI."""
    import simulator_gpu as G
    from cell import build_cell, init_state
    check_grids()
    precision = G.PRECISION if precision is None else precision
    f1 = 1000.0
    beat_freqs = np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)
    f2_values = f1 + beat_freqs
    E_fields = np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))
    n_beat, n_field = len(beat_freqs), len(E_fields)
    total = n_beat * n_field
    print(f"Grid search (GPU): {orientation}")
    print(f"  Beat freqs: {beat_freqs[0]:.0f}-{beat_freqs[-1]:.0f} Hz ({n_beat} values)")
    print(f"  E-fields: {E_fields[0]:.2f}-{E_fields[-1]:.2f} V/m ({n_field} values)")
    print(f"  Total: {total} simulations of {TI_DURATION:g} s, all at once on the GPU")
    cell = build_cell()
    f2s = np.repeat(f2_values, n_field)     # task order of run_grid: for f2, for E
    Es = np.tile(E_fields, n_beat)
    t0 = time.time()
    settle = G.run_batch(cell, np.repeat(init_state(cell)[None], total, axis=0), f1=f1, f2=f2s, E_field=0.0,
                         orientation=orientation, precision=precision, duration=0.1)
    res = G.run_batch(cell, settle['final_state'], f1=f1, f2=f2s, E_field=Es, orientation=orientation, precision=precision,
                      duration=TI_DURATION, progress_s=PROGRESS_S, label=f'grid {orientation}')
    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s ({elapsed/total*1000:.1f} ms/sim)")
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'grid_{orientation}.npz')
    _save(outfile, beat_freqs=beat_freqs, E_fields=E_fields, spike_times=_spike_grid(res['spike_times'], n_beat,
          n_field), f1=f1, orientation=orientation, precision=precision, gpu_seconds=elapsed)
    print(f"  Saved: {outfile}")
    return outfile


def run_grid_with_current(i_inject=1.740, orientation='parallel', outdir='results_gpu',
                          start_state=None, burn_info=None, precision=None):
    """GPU version of run_grid.run_grid_with_current: from the burned-in state if given (else a 0.5 s
    settle with the current from init_state), then TI_DURATION of TI with the current."""
    import simulator_gpu as G
    from cell import build_cell, init_state
    check_grids()
    precision = G.PRECISION if precision is None else precision
    f1 = 1000.0
    beat_freqs = np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)
    f2_values = f1 + beat_freqs
    ultra_low = np.arange(0.0, 2.05, 0.1)
    low_fields = np.arange(2.5, 10.5, 0.5)
    high_fields = np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))
    E_fields = np.unique(np.concatenate([ultra_low, low_fields, high_fields]))
    n_beat, n_field = len(beat_freqs), len(E_fields)
    total = n_beat * n_field
    print(f"Grid search (GPU): {orientation} + baseline current {i_inject:.3f} nA")
    print(f"  Beat freqs: {beat_freqs[0]:.0f}-{beat_freqs[-1]:.0f} Hz ({n_beat} values)")
    print(f"  E-fields: {E_fields[0]:.2f}-{E_fields[-1]:.2f} V/m ({n_field} values)")
    print(f"  Total: {total} simulations of {TI_DURATION:g} s, all at once on the GPU")
    cell = build_cell()
    f2s = np.repeat(f2_values, n_field)
    Es = np.tile(E_fields, n_beat)
    t0 = time.time()
    if start_state is not None:
        states = np.repeat(np.asarray(start_state)[None], total, axis=0)
    else:
        states = G.run_batch(cell, np.repeat(init_state(cell)[None], total, axis=0), f1=f1, f2=f2s, E_field=0.0,
                             orientation=orientation, precision=precision, duration=0.5, i_inject=i_inject)['final_state']
    res = G.run_batch(cell, states, f1=f1, f2=f2s, E_field=Es, orientation=orientation, precision=precision, duration=TI_DURATION,
                      i_inject=i_inject, progress_s=PROGRESS_S, label='grid with current')
    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s ({elapsed/total*1000:.1f} ms/sim)")
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'grid_{orientation}_baseline.npz')
    np_bi = _burnin_fields(burn_info)
    _save(outfile, beat_freqs=beat_freqs, E_fields=E_fields, spike_times=_spike_grid(res['spike_times'], n_beat,
          n_field), f1=f1, orientation=orientation, precision=precision, i_inject=i_inject, burned_in=start_state is not None,
          gpu_seconds=elapsed, **np_bi)
    print(f"  Saved: {outfile}")
    return outfile


def run_grid_noisy(i_inject=1.740, noise_amp=0.05, noise_tau=3.0, n_reps=100, orientation='parallel',
                   outdir='results_gpu', start_state=None, burn_info=None, precision=None):
    """GPU version of run_grid.run_grid_noisy: same seeds (settle seed s, run seed s + 1000000), 0.5 s
    noisy settle from the burned-in state (or init_state), then TI_DURATION of TI; rates from
    analysis.compute_firing_rate with the TI duration, as run_grid."""
    import simulator_gpu as G
    from cell import build_cell, init_state
    from analysis import compute_firing_rate
    check_grids()
    precision = G.PRECISION if precision is None else precision
    f1 = 1000.0
    beat_freqs = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160],
                          dtype=float)
    f2_values = f1 + beat_freqs
    E_fields = np.arange(0.0, 2.05, 0.1)
    n_beat, n_field = len(beat_freqs), len(E_fields)
    total = n_beat * n_field * n_reps
    print(f"Noisy grid search (GPU): {orientation} + {i_inject:.3f} nA + noise {noise_amp} nA")
    print(f"  Beat freqs: {n_beat} values, E-fields: {n_field} values")
    print(f"  {n_reps} reps/condition, {total} total simulations of {TI_DURATION:g} s, GPU batches of "
          f"{G.MAX_BATCH}")
    f2s, Es, seeds = [], [], []
    seed_counter = 1
    for i, f2 in enumerate(f2_values):
        for j, E in enumerate(E_fields):
            for rep in range(n_reps):
                f2s.append(f2)
                Es.append(E)
                seeds.append(seed_counter)
                seed_counter += 1
    f2s, Es = np.array(f2s), np.array(Es)
    cell = build_cell()
    st0 = np.asarray(start_state) if start_state is not None else init_state(cell)
    t0 = time.time()
    settle = G.run_batch(cell, np.repeat(st0[None], total, axis=0), f1=f1, f2=f2s, E_field=0.0,
                         orientation=orientation, precision=precision, duration=0.5, i_inject=i_inject, noise_amp=noise_amp,
                         noise_tau=noise_tau, noise_seeds=seeds)
    res = G.run_batch(cell, settle['final_state'], f1=f1, f2=f2s, E_field=Es, orientation=orientation, precision=precision,
                      duration=TI_DURATION, i_inject=i_inject, noise_amp=noise_amp, noise_tau=noise_tau,
                      noise_seeds=[s + 1000000 for s in seeds], progress_s=PROGRESS_S, label='noisy grid')
    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s ({elapsed/total*1000:.1f} ms/sim)")
    rates = np.empty((n_beat, n_field, n_reps))
    idx = 0
    for i in range(n_beat):
        for j in range(n_field):
            for rep in range(n_reps):
                rates[i, j, rep] = compute_firing_rate(res['spike_times'][idx], duration=TI_DURATION)
                idx += 1
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'grid_{orientation}_noisy.npz')
    _save(outfile, beat_freqs=beat_freqs, E_fields=E_fields, rates=rates, f1=f1, orientation=orientation, precision=precision,
          i_inject=i_inject, noise_amp=noise_amp, noise_tau=noise_tau, n_reps=n_reps,
          burned_in=start_state is not None, gpu_seconds=elapsed, **_burnin_fields(burn_info))
    print(f"  Saved: {outfile}")
    return outfile
