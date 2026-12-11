"""
GPU versions of the pipeline's checks (2026-10-07, user request "maximize usage of the GPU in the code set"):
  na_removed_control, check_dt_field_on: the original code of control and dtcheck, unchanged,
      with its process pool replaced, for the duration of the call, by one that runs the same jobs at once on the GPU
      (simulator_gpu, 'fp64'); same conditions, tables, tolerances, prints and .npz files.
  precision_check: the 'mixed' GPU precision against 'fp64', on the dt check's points and with the grids'
      protocols and TI duration; tolerance as the dt check's (see precision_check).
The original modules are unchanged (their module-level name `mp` is swapped only during a call).
"""
import contextlib
import os
import time
import types

import numpy as np

import control as CT
import dtcheck as DC
from cell import build_cell, init_state


class _Pool:
    def __init__(self, run):
        self.run = run

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, func, jobs, chunksize=None):
        return self.run(list(jobs))


@contextlib.contextmanager
def _gpu_pool(module, run):
    old = module.mp
    module.mp = types.SimpleNamespace(Pool=lambda *a, **k: _Pool(run))
    try:
        yield
    finally:
        module.mp = old


def _control_jobs(jobs):
    """control._task for every job (kind, orientation, beat, E, i_inj, dt, seed), on the GPU."""
    import simulator_gpu as G
    cell = CT._remove_na(build_cell())
    st0 = init_state(cell)
    out = [None] * len(jobs)
    groups = {}
    for k, j in enumerate(jobs):
        groups.setdefault((j[0], j[5]), []).append(k)
    for (kind, dt), ks in groups.items():
        J = [jobs[k] for k in ks]
        noisy = kind == 'noisy'
        seeds = [j[6] for j in J]
        kw = dict(f1=CT.F1, f2=CT.F1 + np.array([j[2] for j in J]), orientation=[j[1] for j in J], dt=dt,
                  i_inject=np.array([j[4] for j in J]), precision='fp64')
        if noisy:
            kw.update(noise_amp=CT.NOISE_AMP, noise_tau=CT.NOISE_TAU)
        s = G.run_batch(cell, np.repeat(st0[None], len(J), 0), E_field=0.0,
                        duration=0.1 if kind.startswith('grid') else 0.5, noise_seeds=seeds if noisy else None, **kw)
        r = G.run_batch(cell, s['final_state'], E_field=np.array([j[3] for j in J]), duration=1.0,
                        noise_seeds=[x + 1000000 for x in seeds] if noisy else None, **kw)
        for n, k in enumerate(ks):
            out[k] = (len(r['spike_times'][n]), float(r['vmax'][n]))
    return out


def _dt_jobs(jobs):
    """dtcheck._task for every job (kind, orientation, beat, E, dt, shift, i_inject, start_state)."""
    import simulator_gpu as G
    cell = build_cell()
    st0 = init_state(cell)
    out = [None] * len(jobs)
    for dt in sorted({j[4] for j in jobs}):
        ks = [k for k, j in enumerate(jobs) if j[4] == dt]
        J = [jobs[k] for k in ks]
        states = np.empty((len(J),) + st0.shape)
        a = [n for n, j in enumerate(J) if j[0] == 'A']
        if a:
            states[a] = G.run_batch(cell, np.repeat(st0[None], len(a), 0), f1=DC.F1,
                                    f2=DC.F1 + np.array([J[n][2] for n in a]), E_field=0.0,
                                    orientation=[J[n][1] for n in a], duration=DC.SETTLE_A, dt=dt,
                                    precision='fp64')['final_state']
        for n, j in enumerate(J):
            if j[0] != 'A':
                states[n] = j[7]
        r = G.run_batch(cell, states, f1=DC.F1, f2=DC.F1 + np.array([j[2] for j in J]),
                        E_field=np.array([j[3] for j in J]), orientation=[j[1] for j in J], duration=DC.RUN, dt=dt,
                        i_inject=np.array([j[6] for j in J]), t_start=np.array([j[5] for j in J]), precision='fp64')
        for n, k in enumerate(ks):
            out[k] = int(np.sum(r['spike_times'][n] - J[n][5] > DC.DISCARD))
    return out


def na_removed_control(i_inject, dt, n_workers=10, outdir=None):
    """control.na_removed_control, with its runs on the GPU."""
    with _gpu_pool(CT, _control_jobs):
        return CT.na_removed_control(i_inject, dt, n_workers=n_workers, outdir=outdir)


def check_dt_field_on(dt, i_inject=None, start_state=None, dt_ref=None, n_workers=10, outdir=None):
    """dtcheck.check_dt_field_on, with its runs on the GPU."""
    with _gpu_pool(DC, _dt_jobs):
        return DC.check_dt_field_on(dt, i_inject=i_inject, start_state=start_state, dt_ref=dt_ref,
                                    n_workers=n_workers, outdir=outdir)


def precision_check(dt, i_inject, start_state, run=None, outdir=None):
    """'mixed' against 'fp64' at dt, on the dt check's points, with run_grid's protocols (A: 0.1 s settle from
    init_state, no current; B: from the burned-in state with i_inject) and `run` s of TI (default: the grids'
    TI_DURATION). Counts are spikes after DISCARD s. Tolerance per point as the dt check's: the largest change in
    the fp64 count when the TI onset is shifted by 1/4, 1/2 and 3/4 of the envelope period, at least 1 spike, and at
    least REL_FLOOR of the fp64 count (B: of its change from E = 0). Passes if every point is within tolerance."""
    import simulator_gpu as G
    from run_grid import TI_DURATION
    run = TI_DURATION if run is None else run
    t0 = time.time()
    cell = build_cell()
    st0 = init_state(cell)
    jobs = []
    for (o, b, E) in DC.POINTS_A:
        jobs += [('A', o, b, E, s, 0.0) for s in [0.0] + DC._shifts(b)]
    for (b, E) in DC.POINTS_B:
        jobs += [('B', 'parallel', b, E, s, float(i_inject)) for s in [0.0] + DC._shifts(b)]
    jobs.append(('B', 'parallel', 0.0, 0.0, 0.0, float(i_inject)))
    print(f"  Precision check: 'mixed' vs 'fp64', {len(DC.POINTS_A)} + {len(DC.POINTS_B)} points, {run:g} s of TI, "
          f"dt = {dt} ms")

    def counts(prec, J):
        states = np.array([st0 if j[0] == 'A' else start_state for j in J], dtype=np.float64)
        a = [n for n, j in enumerate(J) if j[0] == 'A']
        states[a] = G.run_batch(cell, states[a], f1=DC.F1, f2=DC.F1 + np.array([J[n][2] for n in a]), E_field=0.0,
                                orientation=[J[n][1] for n in a], duration=0.1, dt=dt, precision=prec)['final_state']
        r = G.run_batch(cell, states, f1=DC.F1, f2=DC.F1 + np.array([j[2] for j in J]),
                        E_field=np.array([j[3] for j in J]), orientation=[j[1] for j in J], duration=run, dt=dt,
                        i_inject=np.array([j[5] for j in J]), t_start=np.array([j[4] for j in J]), precision=prec,
                        progress_s=600, label=f'precision check {prec}')
        return np.array([np.sum(sp - j[4] > DC.DISCARD) for sp, j in zip(r['spike_times'], J)])

    c64 = counts('fp64', jobs)
    i0 = [k for k, j in enumerate(jobs) if j[4] == 0.0]
    c32 = dict(zip(i0, counts('mixed', [jobs[k] for k in i0])))
    n_s = len(DC.SHIFTS)
    rows, k = [], 0
    for p in DC.POINTS_A + DC.POINTS_B:
        ref, sh, mix = c64[k], c64[k + 1:k + 1 + n_s], c32[k]
        rows.append([ref, mix, max(1, np.abs(sh - ref).max()), k])
        k += 1 + n_s
    ref0, mix0 = c64[k], c32[k]
    nA = len(DC.POINTS_A)
    ok = []
    print("  prot  beat (Hz)  E (V/m)   fp64  mixed  |diff|   tol  ok")
    for q, (ref, mix, tol, _) in enumerate(rows):
        if q < nA:
            diff, tol = abs(mix - ref), max(tol, DC.REL_FLOOR * ref)
            o, b, E = DC.POINTS_A[q]
        else:
            diff = abs((mix - mix0) - (ref - ref0))
            tol = max(tol, DC.REL_FLOOR * abs(ref - ref0))
            (b, E), o, ref, mix = DC.POINTS_B[q - nA], 'parallel', ref - ref0, mix - mix0
        ok.append(diff <= tol)
        print(f"  {'A' if q < nA else 'B'}  {o[:4]} {b:7.0f} {E:8.1f} {ref:6d} {mix:6d} {diff:7d} {tol:5.1f}  "
              f"{'yes' if ok[-1] else 'NO'}")
    passed = bool(all(ok))
    print(f"  Precision check {'passed' if passed else 'FAILED'}: {sum(ok)} of {len(ok)} points within tolerance "
          f"(B: changes from E = 0; E = 0 counts fp64 {ref0}, mixed {mix0}) ({time.time() - t0:.0f} s)")
    res = dict(passed=passed, dt=dt, run=run, i_inject=i_inject, counts_fp64=c64, jobs=np.array(jobs, dtype=object),
               mixed_at_zero_shift=np.array([c32[k] for k in i0]), ok=np.array(ok), elapsed_s=time.time() - t0)
    res['file'] = None
    if outdir is not None:
        path = os.path.join(outdir, 'precision_check.npz')
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, **{k: v for k, v in res.items() if k != 'file'})
        res['file'] = path
    return res
