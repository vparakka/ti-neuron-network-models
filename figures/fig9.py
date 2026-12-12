"""Figure 9: thirty-minute network test (step 9, 100 noisy repetitions per field, STDP on/off) and the single neuron.

Sources: TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_1800s_pair_analysis_20261113_175759/
step9_field_effects.csv (network) and single_vs_network.csv (single-neuron difference); the single-neuron 95% CI is
recomputed with the same Welch formula from TI_pyramidal/ti1800_runs/run_20261010_221724/results/
grid_parallel_noisy.npz (20 Hz beat), as in analyze_tinet_1800s_pair.py (top row of fig2_step9_weights).
The weight panels of the original (bottom row) are not in the caption and are not drawn.
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

A = os.path.join(J.RES, 'network', 'b3_b4_analysis')   # paper: tinet_1800s_pair_analysis_20261113_175759
SN = os.path.join(J.RES, 'neuron', 'ti1800', 'grid_parallel_noisy.npz')   # paper: ti1800_runs/run_20261010_221724
POPS = ('RS', 'FS', 'LTS')
COL = {0.5: '#eb6834', 1.0: '#1baf7a'}
T, BEAT = 1800.0, 20.0


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    d = x.mean() - y.mean()
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tc = stats.t.ppf(0.975, df)
    return d, d - tc * se, d + tc * se


def single_neuron():
    with np.load(SN, allow_pickle=False) as z:
        b = int(np.flatnonzero(z['beat_freqs'] == BEAT)[0])
        E, rates = z['E_fields'], z['rates']
    c = {f: np.rint(rates[b, int(np.flatnonzero(np.isclose(E, f))[0])] * T) for f in (0.0, 0.5, 1.0)}
    assert all(len(v) == 100 for v in c.values())
    out = {f: welch(c[f], c[0.0]) for f in (0.5, 1.0)}
    with open(os.path.join(A, 'single_vs_network.csv')) as fh:
        for r in csv.DictReader(fh):
            if r['step'] == 'step9':
                assert abs(float(r['single_neuron_dN']) - out[float(r['field'])][0]) < 1e-9
    # summary.txt (2 decimals): 0.5 V/m -0.39 [-1.31, +0.53]; 1 V/m -0.30 [-1.25, +0.65]
    for f, ref in ((0.5, (-0.39, -1.31, 0.53)), (1.0, (-0.30, -1.25, 0.65))):
        assert all(abs(a - b) <= 0.005 + 1e-12 for a, b in zip(out[f], ref)), (f, out[f])
    return out


def main():
    with open(os.path.join(A, 'step9_field_effects.csv')) as fh:
        eff = {(r['stdp'], r['measure'], float(r['field_V_per_m'])):
               tuple(float(r[c]) for c in ('diff', 'ci_lo', 'ci_hi')) for r in csv.DictReader(fh)}
    sn = single_neuron()
    fig = J.new(J.W2, 7.4)
    axs = fig.subplots(1, 2)
    for a, k, mk in ((axs[0], 'on', 'o'), (axs[1], 'off', 's')):
        y, yt, yl = 0, [], []
        rows = [(p, f, eff[(k, p, f)]) for p in POPS for f in (0.5, 1.0)]
        if k == 'off':
            rows += [('Single neuron', f, sn[f]) for f in (0.5, 1.0)]
        for p, f, (d, lo, hi) in rows:
            m = 'D' if p == 'Single neuron' else mk
            filled = (k == 'on') or p == 'Single neuron'
            a.errorbar([d], [y], xerr=[[d - lo], [hi - d]], fmt=m, color=COL[f], mfc=COL[f] if filled else 'white',
                       mec=COL[f], ms=4, lw=1.0, capsize=2, mew=0.9)
            yt.append(y)
            yl.append('%s, %g V m$^{-1}$' % (p, f))
            y += 1
        a.axvline(0, color='0.3', lw=0.7)
        a.set_yticks(yt)
        a.set_yticklabels(yl)
        a.set_ylim(y - 0.4, -0.6)
        a.grid(True, axis='x')
        a.set_xlabel('Change in spikes per cell in 30 min')
        a.set_title('STDP %s' % k + (' and single neuron' if k == 'off' else ''), loc='left')
    J.save(fig, 'Figure9')
    for key in sorted(eff):
        if key[1] in POPS:
            print(key, ['%.2f' % v for v in eff[key]])
    print('single neuron', {f: ['%.3f' % v for v in sn[f]] for f in sn})


if __name__ == '__main__':
    main()
