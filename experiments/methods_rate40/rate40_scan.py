"""
Lowest i_inject (nA) at which the TI_pyramidal cell (2026_10_02 package) fires at >= 40 Hz
with dt = 0.005 ms and no TI field (E_field = 0). Written 2026-10-07; model files are
imported, not changed.

Per current: burnin's protocol (settle 0.5 s, run 20 s, then 5 s more at a time up to
120 s while still firing but not repeating; spikes at the soma, -10 mV, 2 ms refractory).
The loop is burnin.burn_in's, except that it returns instead of raising.
    rate        whole-cycle rate over the last 5 s: k / (t[-1] - t[-1-k]), k = p x (whole cycles
                of p spikes in the last 5 s), p = the repeat cycle found by repeat_check
    rate_count  spikes in the last 5 s / 5 s (burn_in's rate_late)
    pass        state repeats (burn_in's test) and rate >= 40 Hz
Search: coarse grid, then the bracket (highest failing below the lowest passing grid value) is
cut into 12 parts per round, 11 currents in parallel, until it is <= I_TOL wide.
"""
import os
import sys
import json
import time
import datetime
import tempfile
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
os.environ['NUMBA_CACHE_DIR'] = os.environ.get('NUMBA_CACHE_DIR') or tempfile.mkdtemp(prefix='rate40_numba_')
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs', 'methods_rate40')   # outputs: repo/runs/methods_rate40/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'neuron'))   # repo/neuron

import numpy as np

DT = 0.005            # ms
RATE_MIN = 40.0       # Hz
I_TOL = 1e-4          # nA, final bracket width (as in dt_iinject_scan)
COARSE = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0]   # nA
N_WORK = 11


def run_one(i_inject):
    from cell import build_cell, init_state
    from simulator import run_simulation, DETECT_COMP, V_THRESH, REFRACTORY
    import burnin as bi
    t0 = time.time()
    cell = build_cell()
    state = init_state(cell)
    state = run_simulation(cell, f1=bi.F1, f2=bi.F1, E_field=0.0, orientation='parallel',
                           duration=bi.SETTLE, dt=DT, rec_every=0, state=state,
                           i_inject=i_inject, inject_comp=0)['final_state']
    n_ext_max = int(round((bi.RUN_MAX - bi.RUN) / bi.CHUNK))
    st_p, sec_p, bnd_p = [], [], []
    n_total, t_end, seg, n_ext = 0, 0.0, bi.RUN, 0
    while True:
        n_steps = int(round(seg / (DT * 1e-3)))
        st, sec, bnd, n = bi.simulate_sections(state, cell['n_comp'], cell['area'], cell['axial_g'],
                                               cell['parent'], cell['cm'], cell['gbar'],
                                               cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
                                               cell['ca_gamma'], cell['ca_tau'],
                                               cell['x_pos'], bi.F1, bi.F1, 0.0,
                                               DT, n_steps, t_end, i_inject, 0,
                                               DETECT_COMP, V_THRESH, REFRACTORY, bi.MAX_SPIKES)
        t_end += n_steps * DT * 1e-3
        st_p.append(st); sec_p.append(sec); bnd_p.append(bnd)
        n_total += n
        spikes = np.concatenate(st_p)
        rate_count = float(np.sum(spikes > t_end - bi.LATE)) / bi.LATE
        res = bi.repeat_check(spikes, np.concatenate(sec_p), np.concatenate(bnd_p), t_end, bi.LATE)
        status = None
        if n_total > len(spikes):
            status = 'buffer_full'
        elif rate_count >= bi.RATE_TARGET and res['repeats']:
            status = 'settled'
        elif rate_count < bi.RATE_TARGET:
            status = 'stopped'
        elif n_ext >= n_ext_max:
            status = 'unsettled'
        if status:
            break
        n_ext += 1
        seg = bi.CHUNK
    late = spikes[spikes > t_end - bi.LATE]
    p = max(int(res['cycle_p']), 1)
    k = p * ((len(late) - 1) // p) if len(late) > 1 else 0
    rate = float(k / (late[-1] - late[-1 - k])) if k > 0 else 0.0
    return dict(i_inject=float(i_inject), status=status, settled=status == 'settled',
                rate=rate, rate_count=rate_count, cycle_p=int(res['cycle_p']),
                dev_cycle=float(res['dev_cycle']), dev_late=float(res['dev_late']),
                t_burn=t_end, n_spikes=int(n_total), late_spikes=late.tolist(),
                passed=bool(status == 'settled' and rate >= RATE_MIN), wall_s=time.time() - t0)


def log(msg, fh):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    fh.write(line + '\n'); fh.flush()


def main():
    out = os.path.join(RUNS_DIR, 'results_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out)
    results = {}
    fh = open(os.path.join(out, 'scan.log'), 'w')
    log(f"dt = {DT} ms, no field, criterion: settled and whole-cycle rate over last 5 s >= {RATE_MIN} Hz", fh)

    def run_batch(currents, ex):
        currents = [c for c in currents if c not in results]
        for r in ex.map(run_one, currents):
            results[r['i_inject']] = r
            log(f"{r['i_inject']:.6f} nA  {r['status']:9s} rate {r['rate']:7.3f} Hz (count {r['rate_count']:6.2f}) "
                f"p {r['cycle_p']} t_burn {r['t_burn']:.1f} s  pass {r['passed']}  wall {r['wall_s']:.0f} s", fh)
        with open(os.path.join(out, 'results.json'), 'w') as f:
            json.dump([results[c] for c in sorted(results)], f, indent=1)

    with ProcessPoolExecutor(N_WORK) as ex:
        run_batch(COARSE, ex)
        cs = sorted(results)
        passing = [c for c in cs if results[c]['passed']]
        if not passing:
            log("no coarse current passes; stopping", fh)
            return
        hi = passing[0]
        below = [c for c in cs if c < hi]
        lo = below[-1] if below else 0.2   # 0.2 nA: 2.20 Hz burn-in (2026-10-04)
        while hi - lo > I_TOL:
            pts = sorted({round(lo + (hi - lo) * j / 12, 6) for j in range(1, 12)} - {lo, hi})
            run_batch(pts, ex)
            for c in pts:
                if results[c]['passed']:
                    hi = c
                    break
                lo = c
            log(f"bracket ({lo:.6f}, {hi:.6f}] nA", fh)
        nonmono = [c for c in sorted(results) if c > hi and not results[c]['passed']]
        log(f"RESULT: lowest passing {hi:.6f} nA (rate {results[hi]['rate']:.3f} Hz), "
            f"highest failing below it {lo:.6f} nA"
            + (f" (rate {results[lo]['rate']:.3f} Hz)" if lo in results else ''), fh)
        if nonmono:
            log(f"NOTE: failing currents above the result: {nonmono}", fh)


if __name__ == '__main__':
    main()
