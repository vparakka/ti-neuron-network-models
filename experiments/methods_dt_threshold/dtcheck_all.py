"""
Field-on dt check at every dt of the 2026-10-02 package's dt x i_inject scans, for the strip under the scan
plots (user request 2026-10-04: "In the final plot, also note which dt values pass the high electric field
tests as well (with the 10% floor)").

At each dt in dt_iinject_scan.DT_VALUES, as in the checks of 2026-10-03 (reported in
hay_retune_2026_10_02/PACKAGE_2026_10_02.md):
  1. burnin.burn_in(build_cell(), I_CHECK, dt). If the cell does not settle into indefinite
     firing at that dt, the check is not run there (status 'no burn-in').
  2. dtcheck.check_dt_field_on(dt, i_inject=I_CHECK, start_state=<burned-in state>,
     n_workers=12): status 'pass' or 'fail' (with its 10% relative floor).
I_CHECK = 0.3818 nA is the tuned package's I_ref (validate at dt 0.005 ms gave 0.38184 nA),
rounded as in the 2026-10-03 checks.

With --reuse <folder>, the 2026-10-03 results at dt 0.005, 0.01 and 0.02 ms are copied instead of being run
again (that run's layout: dtcheck_dt<dt>/dtcheck_field_on.npz, burnin_dt<dt>.log, dtcheck_dt<dt>.log). A
result is reused only if its .npz records the same current, floor and reference dt, and is newer than every
package file it depends on (PACKAGE_FILES).

The burn-ins run in parallel (one process per dt, smallest dt first), then the checks one dt at a time.
Writes the new folder given by --out: one subfolder per dt (dtcheck_field_on.npz and burnin.npz with the
burned-in state, or the copied files) and dtcheck_summary.json, rewritten after each dt ("complete": true at
the end). Never overwrites.

    python3 dtcheck_all.py --out <new folder> [--reuse <folder>]
"""
import os
import sys
import json
import time
import shutil
import hashlib
import datetime
import multiprocessing as mp

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TI = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'neuron')   # repo/neuron
sys.path.insert(0, TI)

import dt_iinject_scan as base   # first: points NUMBA_CACHE_DIR at a temporary folder
import numpy as np
from cell import build_cell
from burnin import burn_in
import dtcheck as dc

I_CHECK = 0.3818          # nA
N_WORKERS = 12            # per check, as in the 2026-10-03 checks
REUSE_DT = (0.005, 0.01, 0.02)
PACKAGE_FILES = ['cell.py', 'channels.py', 'conductances.py',
                 'morphology.py', 'simulator.py', 'burnin.py',
                 'dtcheck.py', 'stimulation.py', 'analysis.py']


def description():
    """Two subtitle lines for the scan plots."""
    a_E = [E for _, _, E in dc.POINTS_A]
    b_E = [E for _, E in dc.POINTS_B]
    return [f"Green ring and dt label: the dt passes the high-field dt test (field-on dt check, dtcheck): "
            f"spike counts in 1 s of TI at {min(a_E):g}–{max(a_E):g} V/m (no current)",
            f"and {min(b_E):g}–{max(b_E):g} V/m ({I_CHECK:g} nA, after a burn-in at that dt) against a "
            f"{dc.DT_REF * 1e3:g} µs reference: all {len(dc.POINTS_A) + len(dc.POINTS_B)} points within "
            f"max(onset-shift spread, 1 spike, {dc.REL_FLOOR:.0%} of the count)."]


def write_summary(out, summary):
    path = os.path.join(out, base.DTCHECK_SUMMARY)
    tmp = os.path.join(out, '.' + base.DTCHECK_SUMMARY + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=1)
    os.replace(tmp, path)


def counts(npz):
    """(passed, points within tolerance, points) from a dtcheck_field_on.npz."""
    d = np.load(npz, allow_pickle=True)
    n_ok = int(d['a_ok'].sum() + d['b_ok'].sum())
    return bool(d['passed']), n_ok, int(len(d['a_ok']) + len(d['b_ok']))


def try_reuse(folder, dt, out_dt):
    """Copy the 2026-10-03 result at dt into out_dt, if it is valid for reuse; else None."""
    src = os.path.join(folder, f'dtcheck_dt{dt}')
    npz = os.path.join(src, 'dtcheck_field_on.npz')
    if not os.path.exists(npz):
        return None
    d = np.load(npz, allow_pickle=True)
    same = (np.isclose(float(d['i_inject']), I_CHECK) and np.isclose(float(d['rel_floor']), dc.REL_FLOOR)
            and np.isclose(float(d['dt']), dt) and np.isclose(float(d['dt_ref']), dc.DT_REF))
    newest = max(os.path.getmtime(os.path.join(TI, f)) for f in PACKAGE_FILES)
    if not same or os.path.getmtime(npz) <= newest:
        print(f"  dt = {dt:g} ms: {npz} not reused (different settings, or older than the package files)")
        return None
    os.makedirs(out_dt)
    shutil.copy2(npz, os.path.join(out_dt, 'dtcheck_field_on.npz'))
    for log in (f'burnin_dt{dt}.log', f'dtcheck_dt{dt}.log'):
        if os.path.exists(os.path.join(folder, log)):
            shutil.copy2(os.path.join(folder, log), os.path.join(out_dt, log))
    burn = open(os.path.join(folder, f'burnin_dt{dt}.log'), encoding='utf-8').read().strip() \
        if os.path.exists(os.path.join(folder, f'burnin_dt{dt}.log')) else ''
    passed, n_ok, n_pts = counts(os.path.join(out_dt, 'dtcheck_field_on.npz'))
    return dict(dt=dt, status='pass' if passed else 'fail', n_ok=n_ok, n_points=n_pts,
                source=f'reused from the 2026-10-03 checks ({src})', burn_in=burn)


def _burn(dt):
    """Burn-in at I_CHECK and dt: (dt, result or None, error text or None, seconds)."""
    t0 = time.time()
    try:
        b = burn_in(build_cell(), I_CHECK, dt)
    except RuntimeError as err:
        return dt, None, str(err), time.time() - t0
    keep = {k: b[k] for k in ('state', 't_burn', 'rate_late', 'cycle_p', 'dev_cycle', 'dev_late', 'n_spikes')}
    return dt, keep, None, time.time() - t0


def main():
    out = os.path.abspath(sys.argv[sys.argv.index('--out') + 1])
    reuse_dir = sys.argv[sys.argv.index('--reuse') + 1] if '--reuse' in sys.argv else None
    os.makedirs(out)   # a new folder
    t0 = time.time()
    dts = [float(d) for d in base.DT_VALUES]
    summary = dict(i_inject=I_CHECK, rel_floor=dc.REL_FLOOR, dt_ref=dc.DT_REF,
                   n_points=len(dc.POINTS_A) + len(dc.POINTS_B), description=description(), complete=False,
                   started=datetime.datetime.now().isoformat(timespec='seconds'), finished=None,
                   code_sha1={f: hashlib.sha1(open(os.path.join(TI, f), 'rb').read()).hexdigest()
                              for f in PACKAGE_FILES},
                   results=[])
    write_summary(out, summary)
    print(f"Field-on dt check at {len(dts)} dt values, {I_CHECK:g} nA; output {out}", flush=True)

    todo = []
    for dt in dts:
        r = try_reuse(reuse_dir, dt, os.path.join(out, f'dt{dt:g}')) \
            if reuse_dir and any(np.isclose(dt, REUSE_DT)) else None
        if r is None:
            todo.append(dt)
        else:
            summary['results'].append(r)
            write_summary(out, summary)
            print(f"  dt = {dt:g} ms: {r['status']} ({r['n_ok']}/{r['n_points']}), {r['source']}", flush=True)

    print(f"  Burn-ins at {len(todo)} dt values in parallel...", flush=True)
    burns = {}
    with mp.get_context('fork').Pool(min(N_WORKERS, len(todo))) as pool:
        for dt, b, err, secs in pool.imap_unordered(_burn, sorted(todo), chunksize=1):
            burns[dt] = (b, err)
            print(f"    dt = {dt:g} ms: " + (f"settled after {b['t_burn']:.1f} s, {b['rate_late']:.2f} Hz, "
                  f"cycle {b['cycle_p']}" if b is not None else f"no burn-in: {err}") + f" ({secs:.0f} s)",
                  flush=True)

    for dt in sorted(todo):
        b, err = burns[dt]
        out_dt = os.path.join(out, f'dt{dt:g}')
        os.makedirs(out_dt)
        t1 = time.time()
        if b is None:
            r = dict(dt=dt, status='no burn-in', n_ok=0, n_points=0, source='run 2026-10-04', burn_in=err)
        else:
            np.savez(os.path.join(out_dt, 'burnin.npz'), dt=dt, i_inject=I_CHECK,
                     **{k: v for k, v in b.items()})
            burn = (f"settled after {b['t_burn']:.1f} s, {b['rate_late']:.2f} Hz, cycle {b['cycle_p']}, "
                    f"dev_cycle {b['dev_cycle']:.3g}, dev_late {b['dev_late']:.3g}")
            print(f"  dt = {dt:g} ms: field-on dt check...", flush=True)
            try:
                res = dc.check_dt_field_on(dt, i_inject=I_CHECK, start_state=b['state'], n_workers=N_WORKERS,
                                           outdir=out_dt)
                passed, n_ok, n_pts = counts(res['file'])
                r = dict(dt=dt, status='pass' if passed else 'fail', n_ok=n_ok, n_points=n_pts,
                         source='run 2026-10-04', burn_in=burn)
            except Exception as e:   # recorded, and the other dt values still run
                r = dict(dt=dt, status='error', n_ok=0, n_points=0, source='run 2026-10-04', burn_in=burn,
                         error=f'{type(e).__name__}: {e}')
        r['elapsed_s'] = round(time.time() - t1, 1)
        summary['results'].append(r)
        write_summary(out, summary)
        print(f"  dt = {dt:g} ms: {r['status']}" + (f" ({r['n_ok']}/{r['n_points']})" if r['n_points'] else '')
              + f" ({r['elapsed_s']:.0f} s)", flush=True)

    summary['complete'] = True
    summary['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
    write_summary(out, summary)
    by = {}
    for r in sorted(summary['results'], key=lambda r: r['dt']):
        by.setdefault(r['status'], []).append(f"{r['dt']:g}")
    for st, d in by.items():
        print(f"  {st}: dt = {', '.join(d)} ms")
    print(f"Done in {(time.time() - t0) / 60:.1f} min: {os.path.join(out, base.DTCHECK_SUMMARY)}", flush=True)


if __name__ == '__main__':
    main()
