"""
Field-on dt check for main.py (2026-10-02 copy of dtcheck_2026_09_24.py for the 2026-10-02
package; the counts come from that package's somatic detector, simulator.simulate).

validate and the dt x i_inject scans run without a TI field, so they
pass at any dt, but TI firing rates depend on dt (measured 2026-10-01 with the 2026-09-24 model: parallel
field, 20 Hz beat, no current, 508.4 V/m gave 260 / 240 / 200 Hz at dt 0.005 /
0.01 / 0.02 ms). This check runs the pipeline's own TI protocols at a set of
field points, at dt and at a fine reference dt, and compares the spike counts
the rate maps are made from.

Protocols (the same calls as run_grid; counts are the spikes after
the 0.1 s discard of analysis.compute_firing_rate, in 1.0 s of TI):
  A  No current: 0.1 s field-free settle from rest, then 1.0 s of TI
     (run_grid; figures 3-8). Parallel field, beats 0, 20 and 150 Hz x 323.1,
     437.1, 508.4, 591.3 and 800 V/m; perpendicular field, 20 Hz beat, 800 V/m.
  B  Baseline current i_inject from the burned-in state, 1.0 s of TI
     (run_grid_with_current; figure 10). Parallel field, beats 0, 20 and
     150 Hz x 2.0, 10.0, 96.5 and 375.8 V/m, compared as the change from the
     E = 0 run at the same dt, as figure 10 does. Both dts start from the same
     burned-in state (burned in at dt). Runs only when i_inject and start_state
     are given.
  The noisy grid (figure 11) is not checked: its noise is drawn per time step,
  so a run at another dt is a different noise realisation.
Reference dt: 0.25 us (0.00025 ms), the reference of the 2026-09-24
dt-convergence study (note at DT in simulator_2026_09_24.py); dt / 2 if dt is
not larger than that.

Tolerance, set automatically for each point from the reference runs: the
largest change in the reference spike count when the TI onset is shifted by
1/4, 1/2 and 3/4 of the envelope period (of the carrier period for a 0 Hz
beat), and at least 1 spike (the count resolution of the 0.9 s window), and at least REL_FLOOR
(10%; user's choice of 2026-10-03, about Hay's Table 1 firing-rate SD: 0.88/9 Hz and 2.22/22.5 Hz) of the
reference count (protocol B: of the reference count change from E = 0). So dt
passes at a point if it changes the count by no more than an arbitrary choice of
onset phase does. The shift starts the field later in its cycle (simulate's
t_start), and spikes are counted from the onset, as in the pipeline. The check
passes when every point passes. Everything is saved to dtcheck_field_on.npz.
"""
import os
import time
import multiprocessing as mp
import numpy as np

import channels
from cell import build_cell, init_state
from simulator import run_simulation, simulate, DETECT_COMP, V_THRESH, REFRACTORY

F1 = 1000.0                # Hz, first carrier (as run_grid)
SETTLE_A = 0.1             # s, protocol A field-free settle (as run_grid)
RUN = 1.0                  # s of TI (as run_grid and run_grid_with_current)
DISCARD = 0.1              # s, as analysis.compute_firing_rate
DT_REF = 0.00025           # ms
REL_FLOOR = 0.10           # relative floor of the tolerance (user's choice, 2026-10-03)
SHIFTS = (0.25, 0.5, 0.75)  # onset shifts, fractions of the envelope (carrier) period
POINTS_A = ([('parallel', b, E) for b in (0.0, 20.0, 150.0)
             for E in (323.1, 437.1, 508.4, 591.3, 800.0)]
            + [('perpendicular', 20.0, 800.0)])
POINTS_B = [(b, E) for b in (0.0, 20.0, 150.0) for E in (2.0, 10.0, 96.5, 375.8)]
TOL_METHOD = ("automatic, per point: the largest change in the reference-dt spike count when "
              "the TI onset is shifted by 1/4, 1/2 and 3/4 of the envelope period (carrier "
              "period for a 0 Hz beat), and at least 1 spike, and at least " + f"{REL_FLOOR:.0%}" + " of the "
              "reference count (relative floor); protocol B compares the count "
              "change from E = 0 at the same dt")


def _shifts(beat):
    """Onset shifts (s) for one beat frequency (Hz)."""
    period = 1.0 / beat if beat > 0 else 1.0 / F1
    return [f * period for f in SHIFTS]


def _count(cell, state, orientation, beat, E, dt, shift, i_inject):
    """Spikes after DISCARD in RUN s of TI from a copy of `state`, with the field
    switched on `shift` s later in its cycle (0: the pipeline's own protocol)."""
    positions = cell['x_pos'] if orientation == 'parallel' else cell['y_pos']
    n_steps = int(round(RUN / (dt * 1e-3)))  # as in simulator.run_simulation
    spikes, _, _ = simulate(state.copy(), cell['n_comp'], cell['area'], cell['axial_g'],
                            cell['parent'], cell['cm'], cell['gbar'],
                            cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
                            cell['ca_gamma'], cell['ca_tau'],
                            positions, F1, F1 + beat, E,
                            dt, n_steps, shift,
                            i_inject, 0, DETECT_COMP, V_THRESH, REFRACTORY, 0, None)
    return int(np.sum(spikes - shift > DISCARD))


def _task(args):
    """One run. Protocol A settles from rest first, as run_grid's worker does;
    protocol B starts from the burned-in state, as run_grid_with_current's does."""
    kind, orientation, beat, E, dt, shift, i_inject, start_state = args
    cell = build_cell()
    if kind == 'A':
        settle = run_simulation(cell, f1=F1, f2=F1 + beat, E_field=0.0,
                                orientation=orientation, duration=SETTLE_A,
                                dt=dt, rec_every=0, state=init_state(cell))
        start_state = settle['final_state']
    return _count(cell, start_state, orientation, beat, E, dt, shift, i_inject)


def check_dt_field_on(dt, i_inject=None, start_state=None, dt_ref=None,
                      n_workers=10, outdir=None):
    """Run the check (see the module docstring) and print its table.

    dt: time step to check (ms). i_inject (nA) and start_state (from
    burnin.burn_in at dt): needed for protocol B. outdir: folder
    for dtcheck_field_on.npz (an existing file is never overwritten).
    Returns a dict with 'passed', 'file' and the counts.
    """
    t0 = time.time()
    if dt_ref is None:
        dt_ref = DT_REF if dt > DT_REF else dt / 2.0
    do_b = i_inject is not None and start_state is not None
    i_b = float(i_inject) if do_b else 0.0

    jobs, keys = [], []
    for p, (orientation, beat, E) in enumerate(POINTS_A):
        for j, s in enumerate([0.0] + _shifts(beat)):
            keys.append(('A', p, j))
            jobs.append(('A', orientation, beat, E, dt_ref, s, 0.0, None))
        keys.append(('A', p, 'dt'))
        jobs.append(('A', orientation, beat, E, dt, 0.0, 0.0, None))
    if do_b:
        for p, (beat, E) in enumerate(POINTS_B):
            for j, s in enumerate([0.0] + _shifts(beat)):
                keys.append(('B', p, j))
                jobs.append(('B', 'parallel', beat, E, dt_ref, s, i_b, start_state))
            keys.append(('B', p, 'dt'))
            jobs.append(('B', 'parallel', beat, E, dt, 0.0, i_b, start_state))
        keys.append(('B0', 0, 0))
        jobs.append(('B', 'parallel', 0.0, 0.0, dt_ref, 0.0, i_b, start_state))
        keys.append(('B0', 0, 'dt'))
        jobs.append(('B', 'parallel', 0.0, 0.0, dt, 0.0, i_b, start_state))

    print(f"  {len(jobs)} runs at dt = {dt} ms and reference dt = {dt_ref} ms, {n_workers} workers")
    order = sorted(range(len(jobs)), key=lambda k: jobs[k][4])  # reference runs (longest) first
    with mp.Pool(n_workers) as pool:
        counts = pool.map(_task, [jobs[k] for k in order], chunksize=1)
    c = {keys[k]: n for k, n in zip(order, counts)}

    n_s = len(SHIFTS)

    def table(prot, n_pts):
        ref = np.array([c[(prot, p, 0)] for p in range(n_pts)], dtype=int)
        shifted = np.array([[c[(prot, p, j)] for j in range(1, n_s + 1)] for p in range(n_pts)],
                           dtype=int).reshape(n_pts, n_s)
        at_dt = np.array([c[(prot, p, 'dt')] for p in range(n_pts)], dtype=int)
        tol = np.maximum(1, np.abs(shifted - ref[:, None]).max(axis=1, initial=0))
        return ref, shifted, at_dt, tol

    a_ref, a_shift, a_dt, a_tol = table('A', len(POINTS_A))
    a_diff = np.abs(a_dt - a_ref)
    a_tol = np.maximum(a_tol, REL_FLOOR * a_ref)   # relative floor (2026-10-03)
    a_ok = a_diff <= a_tol
    if do_b:
        b_ref, b_shift, b_dt, b_tol = table('B', len(POINTS_B))
        b0_ref, b0_dt = c[('B0', 0, 0)], c[('B0', 0, 'dt')]
        b_diff = np.abs((b_dt - b0_dt) - (b_ref - b0_ref))
        b_tol = np.maximum(b_tol, REL_FLOOR * np.abs(b_ref - b0_ref))   # relative floor (2026-10-03)
        b_ok = b_diff <= b_tol
    else:
        b_ref = b_dt = b_tol = b_diff = np.zeros(0, dtype=int)
        b_shift = np.zeros((0, n_s), dtype=int)
        b_ok = np.zeros(0, dtype=bool)
        b0_ref = b0_dt = -1
    passed = bool(a_ok.all() and b_ok.all())
    elapsed = time.time() - t0

    print(f"  spikes after {DISCARD:g} s in {RUN:g} s of TI; tolerance {TOL_METHOD}")
    print("  prot  field  beat (Hz)  E (V/m)    ref     dt  |diff|  tol  ok")
    for p, (orientation, beat, E) in enumerate(POINTS_A):
        print(f"  A     {orientation[:4]:5s} {beat:9.0f} {E:8.1f} {a_ref[p]:6d} {a_dt[p]:6d}"
              f" {a_diff[p]:7d} {a_tol[p]:5.1f}  {'yes' if a_ok[p] else 'NO'}")
    if do_b:
        print(f"  B: change from E = 0 (E = 0 counts: reference {b0_ref}, dt {b0_dt}), "
              f"{i_b} nA from the burned-in state")
        for p, (beat, E) in enumerate(POINTS_B):
            print(f"  B     para  {beat:9.0f} {E:8.1f} {b_ref[p] - b0_ref:6d} {b_dt[p] - b0_dt:6d}"
                  f" {b_diff[p]:7d} {b_tol[p]:5.1f}  {'yes' if b_ok[p] else 'NO'}")
    n_pts = len(a_ok) + len(b_ok)
    n_bad = int((~a_ok).sum() + (~b_ok).sum())
    print(f"  Field-on dt check {'passed' if passed else 'FAILED'}: {n_pts - n_bad} of {n_pts} "
          f"points within tolerance ({elapsed:.0f} s)")

    qt = channels.qt
    res = dict(passed=passed, dt=dt, dt_ref=dt_ref, tol_method=TOL_METHOD, rel_floor=REL_FLOOR,
               shifts=np.array(SHIFTS), f1=F1, run=RUN, discard=DISCARD, settle_a=SETTLE_A,
               a_orientation=np.array([p[0] for p in POINTS_A]),
               a_beat=np.array([p[1] for p in POINTS_A]), a_E=np.array([p[2] for p in POINTS_A]),
               a_n_ref=a_ref, a_n_ref_shift=a_shift, a_n_dt=a_dt, a_tol=a_tol, a_diff=a_diff,
               a_ok=a_ok, b_run=do_b, i_inject=i_b if do_b else np.nan,
               b_beat=np.array([p[0] for p in POINTS_B]) if do_b else np.zeros(0),
               b_E=np.array([p[1] for p in POINTS_B]) if do_b else np.zeros(0),
               b_n_ref=b_ref, b_n_ref_shift=b_shift, b_n_dt=b_dt, b_n0_ref=b0_ref, b_n0_dt=b0_dt,
               b_tol=b_tol, b_diff=b_diff, b_ok=b_ok,
               qt=qt, celsius_qt=21.0 + 10.0 * np.log(qt) / np.log(2.3), elapsed_s=elapsed)
    res['file'] = None
    if outdir is not None:
        path = os.path.join(outdir, 'dtcheck_field_on.npz')
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, **{k: v for k, v in res.items() if k != 'file'})
        res['file'] = path
        print(f"  Saved: {path}")
    return res
