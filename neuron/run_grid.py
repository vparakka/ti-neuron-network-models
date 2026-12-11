# 2026-10-02 model package: copy of run_grid_2026_09_24.py using the 2026-10-02 modules; every .npz also
# records the spike detector and the tuning factors. Original unchanged.
"""
Parallel grid search over beat frequencies and E-field strengths.
Uses multiprocessing.Pool for parallelization.
"""
import numpy as np
import multiprocessing as mp
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

# 2026-10-07: seconds of TI per grid run (60 s; 1 s before 2026-10-07); used by the three workers
# and saved in every .npz as ti_duration_s
TI_DURATION = 60.0


def _model_info():
    """dt and temperature settings of this run, saved in every .npz (2026-10-02)."""
    import inspect
    import channels as ch
    from simulator import DT, DETECT_COMP, V_THRESH, REFRACTORY
    from conductances import TUNED
    nernst = inspect.signature(ch.nernst_ca.py_func).parameters
    return dict(dt=DT, qt=ch.qt,
                celsius_qt=21.0 + 10.0 * np.log(ch.qt) / np.log(2.3),
                nernst_T_K=nernst['T'].default,
                nernst_ca_o_mM=nernst['ca_o'].default,
                detect_comp=DETECT_COMP, v_thresh_mV=V_THRESH, refractory_ms=REFRACTORY,
                model_package='2026_10_02', tuned=repr(TUNED))


def _burnin_fields(burn_info):
    """Burn-in details for the .npz (2026-10-02): every entry of the dict returned by
    burnin.burn_in, including the burned-in state, prefixed 'burnin_'."""
    if burn_info is None:
        return {}
    return {f'burnin_{k}': np.asarray(v) for k, v in burn_info.items()}


def _run_single(args):
    """Worker function for a single (f2, E_field, orientation) simulation."""
    from cell import build_cell, init_state
    from simulator import run_simulation, DT

    f1, f2, E_field, orientation = args
    cell = build_cell()
    state = init_state(cell)

    # Settle 100ms with no field
    settle = run_simulation(cell, f1=f1, f2=f2, E_field=0.0,
                            orientation=orientation, duration=0.1,
                            dt=DT, rec_every=0, state=state)

    # Run 1s with field
    result = run_simulation(cell, f1=f1, f2=f2, E_field=E_field,
                            orientation=orientation, duration=TI_DURATION,
                            dt=DT, rec_every=0,
                            state=settle['final_state'])

    return result['spike_times']


def run_grid(orientation='parallel', n_workers=10, outdir='results_grid_cpu'):
    """Run full grid search for one orientation.

    Args:
        orientation: 'parallel' or 'perpendicular'
        n_workers: number of parallel workers
        outdir: output directory
    """
    f1 = 1000.0
    beat_freqs = np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)
    f2_values = f1 + beat_freqs
    # Log-spaced E-fields from 10 to 800 V/m to capture threshold region
    E_fields = np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))

    n_beat = len(beat_freqs)
    n_field = len(E_fields)
    total = n_beat * n_field

    print(f"Grid search: {orientation}")
    print(f"  Beat freqs: {beat_freqs[0]:.0f}-{beat_freqs[-1]:.0f} Hz ({n_beat} values)")
    print(f"  E-fields: {E_fields[0]:.2f}-{E_fields[-1]:.2f} V/m ({n_field} values)")
    print(f"  Total: {total} simulations, {n_workers} workers")

    # Build task list
    tasks = []
    for i, f2 in enumerate(f2_values):
        for j, E in enumerate(E_fields):
            tasks.append((f1, f2, E, orientation))

    t0 = time.time()

    with mp.Pool(n_workers) as pool:
        results = pool.map(_run_single, tasks)

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s ({elapsed/total*1000:.1f} ms/sim)")

    # Reshape results
    spike_data = np.empty((n_beat, n_field), dtype=object)
    idx = 0
    for i in range(n_beat):
        for j in range(n_field):
            spike_data[i, j] = results[idx]
            idx += 1

    # Save
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'grid_{orientation}.npz')
    np.savez(outfile,
             beat_freqs=beat_freqs,
             E_fields=E_fields,
             spike_times=spike_data,
             f1=f1,
             orientation=orientation,
             ti_duration_s=TI_DURATION,  # 2026-10-07: seconds of TI per run
             **_model_info())  # 2026-10-02: dt and temperature
    print(f"  Saved: {outfile}")

    return outfile


def _run_single_with_current(args):
    """Worker for simulation with baseline depolarizing current + TI field."""
    from cell import build_cell, init_state
    from simulator import run_simulation, DT

    f1, f2, E_field, orientation, i_inject = args[:5]
    start_state = args[5] if len(args) > 5 else None
    cell = build_cell()

    if start_state is not None:
        # 2026-10-01: start from a burned-in state (settled into indefinite firing at i_inject)
        state = start_state.copy()
    else:
        state = init_state(cell)

        # Settle 500ms with baseline current (no field) to reach steady-state firing
        settle = run_simulation(cell, f1=f1, f2=f2, E_field=0.0,
                                orientation=orientation, duration=0.5,
                                dt=DT, rec_every=0, state=state,
                                i_inject=i_inject, inject_comp=0)
        state = settle['final_state']

    # Run 1s with field + baseline current
    result = run_simulation(cell, f1=f1, f2=f2, E_field=E_field,
                            orientation=orientation, duration=TI_DURATION,
                            dt=DT, rec_every=0,
                            state=state,
                            i_inject=i_inject, inject_comp=0)

    return result['spike_times']


def run_grid_with_current(i_inject=1.740, orientation='parallel',
                          n_workers=10, outdir='results_grid_cpu', start_state=None,
                          burn_info=None):
    """Run grid search with baseline depolarizing current + TI field.

    Args:
        i_inject: baseline somatic current (nA) producing ~5 Hz firing
        orientation: field orientation
        n_workers: number of parallel workers
        outdir: output directory
        start_state: optional burned-in state (from burnin.burn_in);
            if given, every task starts from it instead of a 0.5 s settle
        burn_info: optional dict returned by burn_in; its entries are saved in the
            .npz with a 'burnin_' prefix (2026-10-02)
    """
    f1 = 1000.0
    beat_freqs = np.array([0, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150], dtype=float)
    f2_values = f1 + beat_freqs
    # Ultra-low (0-2 V/m in 0.1 steps) + low (2-10 in 0.5 steps) + log high
    ultra_low = np.arange(0.0, 2.05, 0.1)
    low_fields = np.arange(2.5, 10.5, 0.5)
    high_fields = np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1))
    E_fields = np.unique(np.concatenate([ultra_low, low_fields, high_fields]))

    n_beat = len(beat_freqs)
    n_field = len(E_fields)
    total = n_beat * n_field

    print(f"Grid search: {orientation} + baseline current {i_inject:.3f} nA")
    print(f"  Beat freqs: {beat_freqs[0]:.0f}-{beat_freqs[-1]:.0f} Hz ({n_beat} values)")
    print(f"  E-fields: {E_fields[0]:.2f}-{E_fields[-1]:.2f} V/m ({n_field} values)")
    print(f"  Total: {total} simulations, {n_workers} workers")

    tasks = []
    for i, f2 in enumerate(f2_values):
        for j, E in enumerate(E_fields):
            tasks.append((f1, f2, E, orientation, i_inject)
                         + ((start_state,) if start_state is not None else ()))

    t0 = time.time()

    with mp.Pool(n_workers) as pool:
        results = pool.map(_run_single_with_current, tasks)

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s ({elapsed/total*1000:.1f} ms/sim)")

    spike_data = np.empty((n_beat, n_field), dtype=object)
    idx = 0
    for i in range(n_beat):
        for j in range(n_field):
            spike_data[i, j] = results[idx]
            idx += 1

    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'grid_{orientation}_baseline.npz')
    np.savez(outfile,
             beat_freqs=beat_freqs,
             E_fields=E_fields,
             spike_times=spike_data,
             f1=f1,
             orientation=orientation,
             i_inject=i_inject,
             burned_in=start_state is not None,
             ti_duration_s=TI_DURATION,  # 2026-10-07: seconds of TI per run
             **_model_info(), **_burnin_fields(burn_info))  # 2026-10-02
    print(f"  Saved: {outfile}")

    return outfile


def _run_single_noisy(args):
    """Worker for a single noisy repetition."""
    from cell import build_cell, init_state
    from simulator import run_simulation, DT

    f1, f2, E_field, orientation, i_inject, noise_amp, noise_tau, seed = args[:8]
    start_state = args[8] if len(args) > 8 else None
    cell = build_cell()
    # 2026-10-01: optionally start from a burned-in state; the noisy settle below still runs
    state = start_state.copy() if start_state is not None else init_state(cell)

    # Settle 500ms with baseline current + noise
    settle = run_simulation(cell, f1=f1, f2=f2, E_field=0.0,
                            orientation=orientation, duration=0.5,
                            dt=DT, rec_every=0, state=state,
                            i_inject=i_inject, inject_comp=0,
                            noise_amp=noise_amp, noise_tau=noise_tau,
                            noise_seed=seed)

    # Run 1s with field + current + noise (different seed for independent noise)
    result = run_simulation(cell, f1=f1, f2=f2, E_field=E_field,
                            orientation=orientation, duration=TI_DURATION,
                            dt=DT, rec_every=0,
                            state=settle['final_state'],
                            i_inject=i_inject, inject_comp=0,
                            noise_amp=noise_amp, noise_tau=noise_tau,
                            noise_seed=seed + 1000000)

    from analysis import compute_firing_rate
    return compute_firing_rate(result['spike_times'], duration=TI_DURATION)


def run_grid_noisy(i_inject=1.740, noise_amp=0.05, noise_tau=3.0,
                   n_reps=100, orientation='parallel',
                   n_workers=10, outdir='results_grid_cpu', start_state=None,
                   burn_info=None):
    """Run repeated-trial grid for statistical analysis of ultra-low fields.

    Args:
        i_inject: baseline somatic current (nA)
        noise_amp: OU noise amplitude (nA)
        noise_tau: noise correlation time (ms)
        n_reps: number of repetitions per condition
        orientation: field orientation
        n_workers: number of parallel workers
        outdir: output directory
        start_state: optional burned-in state (from burnin.burn_in);
            if given, every repetition starts from it before its 0.5 s noisy settle
        burn_info: optional dict returned by burn_in; its entries are saved in the
            .npz with a 'burnin_' prefix (2026-10-02)
    """
    f1 = 1000.0
    beat_freqs = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160],
                          dtype=float)
    f2_values = f1 + beat_freqs
    E_fields = np.arange(0.0, 2.05, 0.1)

    n_beat = len(beat_freqs)
    n_field = len(E_fields)
    total = n_beat * n_field * n_reps

    print(f"Noisy grid search: {orientation} + {i_inject:.3f} nA + noise {noise_amp} nA")
    print(f"  Beat freqs: {n_beat} values, E-fields: {n_field} values")
    print(f"  {n_reps} reps/condition, {total} total simulations, {n_workers} workers")

    # Build task list with unique seeds
    tasks = []
    seed_counter = 1
    for i, f2 in enumerate(f2_values):
        for j, E in enumerate(E_fields):
            for rep in range(n_reps):
                tasks.append((f1, f2, E, orientation, i_inject,
                              noise_amp, noise_tau, seed_counter)
                             + ((start_state,) if start_state is not None else ()))
                seed_counter += 1

    t0 = time.time()

    with mp.Pool(n_workers) as pool:
        results = pool.map(_run_single_noisy, tasks)

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s ({elapsed/total*1000:.1f} ms/sim)")

    # Reshape: (n_beat, n_field, n_reps)
    rates = np.empty((n_beat, n_field, n_reps))
    idx = 0
    for i in range(n_beat):
        for j in range(n_field):
            for rep in range(n_reps):
                rates[i, j, rep] = results[idx]
                idx += 1

    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f'grid_{orientation}_noisy.npz')
    np.savez(outfile,
             beat_freqs=beat_freqs, E_fields=E_fields,
             rates=rates, f1=f1, orientation=orientation,
             i_inject=i_inject, noise_amp=noise_amp,
             noise_tau=noise_tau, n_reps=n_reps,
             burned_in=start_state is not None,
             ti_duration_s=TI_DURATION,  # 2026-10-07: seconds of TI per run
             **_model_info(), **_burnin_fields(burn_info))  # 2026-10-02
    print(f"  Saved: {outfile}")
    return outfile


if __name__ == '__main__':
    basedir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')   # repo/runs/
    outdir = os.path.join(basedir, 'results_grid_cpu')

    orient = sys.argv[1] if len(sys.argv) > 1 else 'parallel'
    run_grid(orientation=orient, outdir=outdir)
