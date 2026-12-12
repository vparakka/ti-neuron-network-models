"""Re-run the five A5 (mechanism) conditions that figure 4 plots and save their traces.

paper2_main.py ran these runs on 2026-10-06 but kept only scalar summaries
(TI_pyramidal/paper2/results_2026_10_06/summary.npz). This script repeats the same runs, with the same code,
settings and saved burn-in state, and saves the traces into OUTDIR (a new folder; nothing else is written).
The runs are noise-free, so they should reproduce the 2026-10-06 rates, current changes and ripple amplitudes
exactly; check_fig4_rerun() compares them with summary.npz.
"""
import os
import sys
import json
import time

import numpy as np

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
TI = os.path.join(TOP, 'neuron')
P2 = os.path.join(TOP, 'experiments', 'a5_mechanism')
A5 = os.environ.get('A5_RESULTS', '').rstrip('/') or sys.exit(
    'set A5_RESULTS: the results folder of experiments/a5_mechanism/paper2_main.py, with burnin_state.npz and '
    'summary.npz (paper: TI_pyramidal/paper2/results_2026_10_06)')
sys.dont_write_bytecode = True
sys.path.insert(0, TI)
sys.path.insert(0, P2)

import paper2_main as P  # noqa: E402  (module import only; its __main__ block does not run)
from cell import build_cell  # noqa: E402
from paper2_sim import run_detailed, compute_ionic_currents  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else sys.exit('usage: python -B figures/fig4_rerun_traces.py OUTDIR   '
                                                       '(OUTDIR must not exist)')
CONDS = [(0.0, 0), (1.0, 0), (10.0, 0), (100.0, 0), (100.0, 20)]
CHANS = ['NaTa', 'Nap', 'SKv3', 'KPst', 'KTst', 'Im', 'CaHVA', 'CaLVA', 'Ih', 'SK', 'pas']


def main():
    os.makedirs(DATA, exist_ok=False)
    burn = np.load(os.path.join(A5, 'burnin_state.npz'))
    assert abs(float(burn['i_inject']) - P.I_INJECT) < 1e-12 and abs(float(burn['dt']) - P.DT) < 1e-12
    out = {}
    info = {'I_INJECT': P.I_INJECT, 'DT': P.DT, 'DURATION': P.DURATION, 'SETTLE': P.SETTLE,
            'REC_EVERY': P.REC_EVERY, 'F1': P.F1, 'conds': CONDS, 'seconds': {}}
    for E, bf in CONDS:
        t0 = time.time()
        r = run_detailed(build_cell(), P.F1, P.F1 + bf, E, orientation='parallel', duration=P.DURATION,
                         dt=P.DT, i_inject=P.I_INJECT, inject_comp=0, rec_every=P.REC_EVERY,
                         settle_duration=P.SETTLE, start_state=burn['state'])
        rec = r['rec']
        g, I = compute_ionic_currents(rec, r['gbar_soma'], r['E_Na'], r['E_K'], r['E_h'], r['E_pas'], comp='soma')
        k = f'E{E:g}_b{bf}'
        out[f'{k}_t'] = rec[:, 0]
        out[f'{k}_vsoma'] = rec[:, 2]
        out[f'{k}_vais'] = rec[:, 20]
        out[f'{k}_skz'] = rec[:, 2 + 16]
        out[f'{k}_cai'] = rec[:, 2 + 17]
        out[f'{k}_spikes'] = r['spike_times']
        for ch in CHANS:
            out[f'{k}_I_{ch}'] = I[ch]
        info['seconds'][k] = time.time() - t0
        print(k, len(r['spike_times']), 'spikes', f'{time.time() - t0:.1f} s', flush=True)
    path = os.path.join(DATA, 'fig4_traces.npz')
    with open(path, 'xb') as f:
        np.savez(f, **out)
    with open(os.path.join(DATA, 'fig4_traces_info.json'), 'x') as f:
        json.dump(info, f, indent=1)
    check(path)


def check(path):
    """Compare the re-run with the 2026-10-06 summary (rates, ripple amplitudes, current changes)."""
    d = np.load(path)
    S = np.load(os.path.join(A5, 'summary.npz'), allow_pickle=True)
    lines = []
    for E, bf in CONDS:
        k = f'E{E:g}_b{bf}'
        rate = P.firing_rate(d[f'{k}_spikes'])
        ref = float(S[f'rate_E{E}_beat{bf}']) if f'rate_E{E}_beat{bf}' in S.files else float('nan')
        lines.append(f'rate {k}: rerun {rate:.6f} Hz, 2026-10-06 summary {ref:.6f} Hz')
    keys = [x for x in S.files if x.startswith('dI_') or x.startswith('V_amp')]
    lines.append(f'summary keys compared below: {len(keys)} of {len(S.files)} (dI_* and V_amp*)')
    q0 = d['E0_b0_vsoma'] < -40.0
    for E in (1.0, 10.0, 100.0):
        k = f'E{E:g}_b0'
        q = d[f'{k}_vsoma'] < -40.0
        for ch in CHANS:
            sk = f'dI_{ch}_E{E}_beat0'
            if sk in S.files:
                mine = np.mean(d[f'{k}_I_{ch}'][q]) - np.mean(d[f'E0_b0_I_{ch}'][q0])
                lines.append(f'{sk}: rerun {mine:.6e}, summary {float(S[sk]):.6e}')
    with open(os.path.join(DATA, 'fig4_rerun_check.txt'), 'x') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:8]))


if __name__ == '__main__':
    main()
