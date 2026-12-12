"""Figure 6: network without plasticity, 1 min of TI at 0-2 V/m.

Source: TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_runs/analysis_20261027_110704/
summary.json (step 9 means/CI/Holm p; step 8 rate_change) and step9_noisy.csv (cross-check), as in
analyze_tinet60.py figure B. The in-figure statistics text of the original is not drawn.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

A = os.path.join(J.RES, 'network', 'b1_analysis')   # paper: tinet_runs/analysis_20261027_110704
POPS = ('RS', 'FS', 'LTS')
NOISY, BASE, EDGE = '#eda100', '#1baf7a', '#52514e'
LAB_NOISY = 'Noisy: mean of 100 repetitions, 95% CI'
LAB_BASE = 'Noise-free: single run'


def load():
    S = json.load(open(os.path.join(A, 'summary.json')))
    with open(os.path.join(A, 'step9_noisy.csv')) as fh:
        rows = list(csv.DictReader(fh))
    E9 = np.array(S['step9']['E_fields'])
    for p in POPS:
        T = S['step9'][p]
        r = [x for x in rows if x['population'] == p]
        assert len(r) == len(E9)
        for j, x in enumerate(r):
            assert abs(float(x['E_V_per_m']) - E9[j]) < 1e-9
            for key, col in (('delta', 'change_from_0_hz'), ('delta_lo', 'change_ci95_lo'),
                             ('delta_hi', 'change_ci95_hi'), ('p_holm', 'p_holm')):
                assert abs(float(x[col]) - T[key][j]) <= 1e-12 * max(1.0, abs(T[key][j])), (p, j, key)
        assert min(T['p_holm']) >= 0.05, p  # caption: no field differed after Holm correction
    return S, E9


def main():
    S, E9 = load()
    B = S['steps678']['grid_parallel_baseline']
    Eb = np.array(B['E_fields'])
    low = Eb <= E9.max() + 1e-9
    fig = J.new(J.W2, 6.4)
    axs = fig.subplots(1, 3)
    for ax, p in zip(axs, POPS):
        T = S['step9'][p]
        d = np.array(T['delta'])
        err = np.vstack([d - np.array(T['delta_lo']), np.array(T['delta_hi']) - d])
        ax.grid(True)
        ax.axhline(0, color='0.55', lw=0.7)
        hb, = ax.plot(Eb[low], np.array(B[p]['rate_change'])[low], ls='none', marker='^', ms=3.5, mfc='white',
                      mec=BASE, mew=0.9, label=LAB_BASE)
        hn = ax.errorbar(E9, d, yerr=err, ls='none', color=NOISY, marker='D', ms=3, mec=EDGE, mew=0.4,
                         elinewidth=0.9, capsize=1.5, ecolor=NOISY, label=LAB_NOISY)
        if T['silent']:
            assert not np.any(np.array(B[p]['rate_change'])[low]) and not np.any(d)
            ax.set_ylim(-0.05, 0.05)
            ax.text(0.5, 0.75, 'FS cells did not fire', transform=ax.transAxes, ha='center', color=EDGE)
        ax.set_xlim(-0.08, 2.08)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_xticklabels(['0', '0.5', '1', '1.5', '2'])
        ax.set_title('%s (%d cells)' % (p, S['n_cells'][p]), loc='left')
        ax.set_xlabel('E (%s)' % J.VM)
    axs[0].set_ylabel('Change in mean firing rate (Hz)')
    fig.legend(handles=[hn, hb], loc='outside upper center', ncol=2)
    J.save(fig, 'Figure6')
    for p in POPS:
        T = S['step9'][p]
        print(p, 'delta range %.4g..%.4g, min Holm p %.3g, 0 V/m mean %.4f Hz' % (
            min(T['delta']), max(T['delta']), min(T['p_holm']), T['mean'][0]))


if __name__ == '__main__':
    main()
