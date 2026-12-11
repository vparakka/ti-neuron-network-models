"""
Check that firing at the currents given on the command line (nA) goes on indefinitely at >= 40 Hz,
dt = 0.005 ms, no field. 2026-10-07; model files are imported, not changed.

For each current: burnin.burn_in (raises unless settled: rate >= 2 Hz and the full state
repeats spike to spike), then EXT s more from the burn-in's final state. Reported for the extension:
spike count rate in each 5 s window, overall rate, shortest and longest ISI, and repeat_check over
the extension's last 5 s.
"""
import os
import sys
import json
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
os.environ['NUMBA_CACHE_DIR'] = os.environ.get('NUMBA_CACHE_DIR') or tempfile.mkdtemp(prefix='rate40_numba_')
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs', 'methods_rate40')   # outputs: repo/runs/methods_rate40/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'neuron'))   # repo/neuron

import numpy as np

DT = 0.005   # ms
EXT = 60.0   # s after the burn-in
WIN = 5.0    # s


def run_one(i_inject):
    from cell import build_cell
    from simulator import DETECT_COMP, V_THRESH, REFRACTORY
    import burnin as bi
    t0 = time.time()
    cell = build_cell()
    b = bi.burn_in(cell, i_inject, DT)
    state, t_burn = b['state'], b['t_burn']
    n_steps = int(round(EXT / (DT * 1e-3)))
    st, sec, bnd, n = bi.simulate_sections(state, cell['n_comp'], cell['area'], cell['axial_g'],
                                           cell['parent'], cell['cm'], cell['gbar'],
                                           cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
                                           cell['ca_gamma'], cell['ca_tau'],
                                           cell['x_pos'], bi.F1, bi.F1, 0.0,
                                           DT, n_steps, t_burn, i_inject, 0,
                                           DETECT_COMP, V_THRESH, REFRACTORY, bi.MAX_SPIKES)
    t_end = t_burn + n_steps * DT * 1e-3
    edges = t_burn + np.arange(0, EXT + 1e-9, WIN)
    win_rates = (np.histogram(st, edges)[0] / WIN).tolist()
    isi = np.diff(st) * 1e3
    rc = bi.repeat_check(st, sec, bnd, t_end, bi.LATE)
    return dict(i_inject=float(i_inject), t_burn=t_burn, burn_rate_late=b['rate_late'],
                burn_cycle_p=int(b['cycle_p']), ext_s=EXT, n_ext=int(n), buffer_full=bool(n > len(st)),
                ext_rate=n / EXT, win_rates=win_rates, min_win_rate=min(win_rates),
                isi_min_ms=float(isi.min()), isi_max_ms=float(isi.max()),
                ext_repeats=rc['repeats'], ext_cycle_p=int(rc['cycle_p']),
                ext_dev_cycle=float(rc['dev_cycle']), ext_dev_late=float(rc['dev_late']),
                last_spike_s=float(st[-1]), t_end=t_end, wall_s=time.time() - t0)


if __name__ == '__main__':
    currents = [float(a) for a in sys.argv[1:]]
    with ProcessPoolExecutor(len(currents)) as ex:
        res = list(ex.map(run_one, currents))
    for r in res:
        print(f"{r['i_inject']:.6f} nA: burn-in {r['t_burn']:.1f} s (late rate {r['burn_rate_late']:.2f} Hz, "
              f"p {r['burn_cycle_p']}); +{r['ext_s']:.0f} s: rate {r['ext_rate']:.3f} Hz, 5 s windows "
              f"{r['min_win_rate']:.1f}-{max(r['win_rates']):.1f} Hz, ISI {r['isi_min_ms']:.3f}-{r['isi_max_ms']:.3f} ms, "
              f"last spike {r['last_spike_s']:.3f}/{r['t_end']:.1f} s, repeats {r['ext_repeats']} "
              f"(p {r['ext_cycle_p']}, dev {r['ext_dev_cycle']:.3g}/{r['ext_dev_late']:.3g}), "
              f"buffer_full {r['buffer_full']}, wall {r['wall_s']:.0f} s", flush=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, 'verify_' + time.strftime('%Y%m%d_%H%M%S') + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
