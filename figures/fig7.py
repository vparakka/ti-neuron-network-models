"""Figure 7: network with STDP over 3 min.

Sources (TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_stdp_runs/):
analysis_20261030_133802/summary.json (step 9 rate change, weights9, steps68 dw_pct) and
run_20261028_154109/results/grid_parallel_noisy.npz (weight time courses), as in analyze_tinet_stdp.py
figures B and D. Figure D's middle panel (step-8 single runs over time) is not in the caption and is not drawn;
the in-figure statistics text of figure B is not drawn.
"""
import hashlib
import json
import os
import sys

import numpy as np
from matplotlib import ticker
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

plt = J.plt
A = os.path.join(J.RES, 'network', 'b2_analysis')   # paper: tinet_stdp_runs/analysis_20261030_133802
NPZ = os.path.join(J.run_dir('STDP_RUN', 'the B2 180-s run, hpc/b2_network_stdp_180s (paper: run_20261028_154109)'),
                   'results', 'grid_parallel_noisy.npz')   # must be the paper's file (sha1 checked in panel_b)
POPS = ('RS', 'FS', 'LTS')
NOISY, BASE, NOCUR, EDGE = '#eda100', '#1baf7a', '#2a78d6', '#52514e'
SHOW9 = (0.0, 100.0, 200.0, 316.0, 429.0, 500.0, 1000.0)
SHOW9_MK = ('o', 's', '^', 'v', 'D', 'P', 'X')   # a marker per field, so colour is not the only cue


def xsym(ax):
    ax.set_xscale('symlog', linthresh=0.01, linscale=0.75)
    ax.set_xlim(-0.002, 1400)
    ax.set_xticks([0, 0.01, 0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(['0', '0.01', '0.1', '1', '10', '100', '1000'])
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def noisy_points(ax, E, d, lo, hi, p, ms=3):
    sig = np.asarray(p) < 0.05
    ax.errorbar(E, d, yerr=np.vstack([d - lo, hi - d]), fmt='-', color=NOISY, lw=0.8, elinewidth=0.9, capsize=1.5)
    h1, = ax.plot(E[sig], d[sig], ls='none', marker='D', ms=ms, mfc=NOISY, mec=EDGE, mew=0.4)
    h2, = ax.plot(E[~sig], d[~sig], ls='none', marker='D', ms=ms, mfc='white', mec=NOISY, mew=0.9)
    return h1, h2


def row_a(sf, S, E9):
    axs = sf.subplots(1, 3)
    for ax, p in zip(axs, POPS):
        T = S['step9'][p]
        d, lo, hi = (np.array(T[k]) for k in ('delta', 'delta_lo', 'delta_hi'))
        ax.grid(True)
        xsym(ax)
        ax.axhline(0, color='0.55', lw=0.7)
        h1, h2 = noisy_points(ax, E9[1:], d[1:], lo[1:], hi[1:], T['p_holm'][1:])
        ax.set_yscale('symlog', linthresh=1.0, linscale=1.0)
        lo_, hi_ = min(np.min(lo), -0.2), np.max(hi)
        yt = [v for v in (-1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50) if lo_ * 1.3 <= v <= hi_ * 1.3]
        ax.set_yticks(yt)
        ax.set_yticklabels([J.num('%g', v) for v in yt])
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(lo_ * 1.3, hi_ * 1.3)
        ax.set_title('%s (%d cells)' % (p, S['n_cells'][p]), loc='left')
        ax.set_xlabel('E (%s)' % J.VM)
    axs[0].set_ylabel('Change in mean firing rate (Hz)')
    axs[0].legend([h1, h2], ['Holm p < 0.05', 'Holm p ≥ 0.05'], loc='upper left')
    return {p: (S['step9'][p]['onset_holm'], max(S['step9'][p]['delta'])) for p in POPS}


def panel_b(ax, S, E9):
    with open(NPZ, 'rb') as fh:
        assert hashlib.sha1(fh.read()).hexdigest() == S['inputs']['grid_parallel_noisy']
    with np.load(NPZ, allow_pickle=False) as z:
        Ef, tt, w0, em = z['E_fields'], z['ee_t'], z['ee_spec'], z['ee_mean']
    o9 = np.argsort(Ef, kind='stable')
    assert np.allclose(Ef[o9], E9)
    em9 = em[0][o9]
    w0m = float(w0.mean())
    n = em9.shape[1]
    assert n == 100
    cm = plt.get_cmap('viridis')
    out = {}
    ax.grid(True)
    ax.axhline(0, color='0.55', lw=0.7)
    for q, x in enumerate(SHOW9):
        j = int(np.argmin(np.abs(E9 - x)))
        assert abs(E9[j] - x) < 1e-9
        y = 100 * (em9[j] / w0m - 1)
        col = cm(q / (len(SHOW9) - 1) * 0.9)
        if j == 0:
            hw = stats.t.ppf(0.975, n - 1) * y.std(axis=0, ddof=1) / np.sqrt(n)
            ax.fill_between(tt, y.mean(axis=0) - hw, y.mean(axis=0) + hw, color=J.blend(col, 0.2), lw=0)
        step = max(1, len(tt) // 6)
        ax.plot(tt, y.mean(axis=0), color=col, lw=1.0, label='%g' % x, marker=SHOW9_MK[q],
                markevery=(int(round((q + 0.5) * step / len(SHOW9))), step), ms=3.2 if SHOW9_MK[q] != 'D' else 2.7,
                mec='white', mew=0.3)
        out[x] = float(y.mean(axis=0)[-1])
    ax.set_xlim(0, tt[-1])
    ax.set_xlabel('Time since TI onset (s)')
    ax.set_ylabel('Mean RS→RS weight change (%)')
    print('panel b: %d time points, marker step %d' % (len(tt), max(1, len(tt) // 6)))
    ax.legend(title='E (%s)' % J.VM, loc='lower right', bbox_to_anchor=(1.0, 0.1), ncol=2)
    return out, tt


def panel_c(ax, S, E9):
    W = S['weights9']
    n = 100
    d = np.array(W['mean'])
    ci = stats.t.ppf(0.975, n - 1) * np.array(W['sd']) / np.sqrt(n)
    ax.grid(True)
    xsym(ax)
    ax.axhline(0, color='0.55', lw=0.7)
    G = S['steps68']
    h3, = ax.plot(G['grid_parallel']['E_fields'], G['grid_parallel']['dw_pct'], ls='none', marker='o', ms=3,
                  mfc='white', mec=NOCUR, mew=0.9)
    h4, = ax.plot(G['grid_parallel_baseline']['E_fields'], G['grid_parallel_baseline']['dw_pct'], ls='none',
                  marker='^', ms=3.5, mfc='white', mec=BASE, mew=0.9)
    h1, h2 = noisy_points(ax, E9, d, d - ci, d + ci, W['p_holm'])
    ax.set_xlabel('E (%s)' % J.VM)
    ax.set_ylabel('Weight change after 3 min (%)')
    ax.legend([h1, h2, h3, h4], ['Noisy, 95% CI: Holm p < 0.05', 'Noisy: Holm p ≥ 0.05 (or 0 V m$^{-1}$)',
                                 'No injected current', 'Noise-free: single run'], loc='lower left')
    return d, ci


def main():
    S = json.load(open(os.path.join(A, 'summary.json')))
    E9 = np.array(S['step9']['E_fields'])
    fig = J.new(J.W2, 13.2)
    sa, sbc = fig.subfigures(2, 1, height_ratios=[6.0, 7.2])
    oa = row_a(sa, S, E9)
    J.letter(sa, 'a')
    sb, sc = sbc.subfigures(1, 2)
    ob, tt = panel_b(sb.subplots(), S, E9)
    J.letter(sb, 'b')
    d, ci = panel_c(sc.subplots(), S, E9)
    J.letter(sc, 'c')
    J.save(fig, 'Figure7')
    print('rate change: (Holm onset V/m, max change Hz):', oa)
    print('weight change at 180 s (time course end, %):', {k: round(v, 3) for k, v in ob.items()})
    print('weights9 mean at 0/100/1000 V/m: %.3f %.3f %.3f' % (d[0], d[list(E9).index(100.0)], d[-1]))
    c0 = np.array(S['weights9']['course_0'])
    print('course_0 last %.4f vs time course 0 V/m end %.4f; course_t len %d, tt len %d' % (
        c0[-1], ob[0.0], len(S['weights9']['course_t']), len(tt)))


if __name__ == '__main__':
    main()
