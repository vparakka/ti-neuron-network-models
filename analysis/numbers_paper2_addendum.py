"""
Addendum to numbers_paper2.py (2026-10-06): values that the first script did not compute and that
paper2_2026_10_06.tex quotes.
- subthreshold Na+ and K+ current changes for every beat at 10 and 100 V/m (same rule as save_summary_data);
- NaTa_t m, g and I ranges in figure 4's window (first ISI > 40 ms, its midpoint +- 5 ms);
- [Ca2+]i and SK z maxima over the whole 1 s recording.
Same deterministic reruns from the saved burned-in state. Writes numbers_paper2_addendum.json.
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'experiments', 'a5_mechanism'),
                os.path.join(os.path.dirname(HERE), 'neuron')]

import paper2_main as P2  # noqa: E402
from paper2_sim import compute_ionic_currents  # noqa: E402

KCH = ['SKv3', 'KPst', 'KTst', 'Im', 'SK']


def main():
    out_json = os.path.join(P2.OUTDIR, 'numbers_paper2_addendum.json')   # repo/runs/paper2/
    if os.path.exists(out_json):
        raise FileExistsError(out_json)
    st = np.load(os.path.join(P2.RESDIR, 'burnin_state.npz'))['state']
    keys = [(0.0, 0), (1.0, 0)] + [(E, bf) for E in (10.0, 100.0) for bf in P2.BEAT_FREQS]
    with mp.Pool(10) as pool:
        raw = pool.map(P2._run_one, [(E, bf, st) for E, bf in keys])
    R = {(x[0], x[1]): dict(spk=x[2], rec=x[3], gb=x[4], E=x[6:10]) for x in raw}
    g0, I0 = compute_ionic_currents(R[(0.0, 0)]['rec'], R[(0.0, 0)]['gb'], *R[(0.0, 0)]['E'], comp='soma')
    q0 = R[(0.0, 0)]['rec'][:, 2] < -40.0
    A = {}
    for (E, bf), r in R.items():
        g, I = compute_ionic_currents(r['rec'], r['gb'], *r['E'], comp='soma')
        q = r['rec'][:, 2] < -40.0
        dI = {ch: float(np.mean(I[ch][q]) - np.mean(I0[ch][q0])) for ch in ['NaTa', 'Nap'] + KCH}
        d = dict(rate=P2.firing_rate(r['spk']), dI_Na=dI['NaTa'] + dI['Nap'], dI_K=sum(dI[c] for c in KCH),
                 ca_max_uM=float(r['rec'][:, 19].max() * 1e3), z_max=float(r['rec'][:, 18].max()))
        if bf == 0:
            t = r['rec'][:, 0]
            s = r['spk'] * 1e3
            t0, t1 = 200, 210
            for i in range(len(s) - 1):
                if s[i + 1] - s[i] > 40:
                    mid = (s[i] + s[i + 1]) / 2
                    t0, t1 = mid - 5, mid + 5
                    break
            m = (t >= t0) & (t <= t1)
            d['fig4_window_ms'] = [float(t0), float(t1)]
            d['fig4_NaTa_m'] = [float(r['rec'][m, 3].min()), float(r['rec'][m, 3].max())]
            d['fig4_g_NaTa'] = [float(g['NaTa'][m].min()), float(g['NaTa'][m].max())]
            d['fig4_I_NaTa'] = [float(I['NaTa'][m].min()), float(I['NaTa'][m].max())]
        A[f'E{E}_bf{bf}'] = d
        print(f'E={E:5.1f} bf={bf:2d}', {k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v)
                                         for k, v in d.items()})
    json.dump(A, open(out_json, 'x'), indent=1)


if __name__ == '__main__':
    main()
