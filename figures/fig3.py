"""Figure 3: weak fields on firing neurons (plotting.py fig11_rate_change_curves and fig10's rate change).

(a) 0.2000 nA: TI_pyramidal/results_gpu_2026_10_07_20261007_191611/grid_parallel_noisy.npz (left) and
grid_parallel_baseline.npz (centre, right); (b) 2.12 nA: TI_pyramidal/iinject_2p12_2026_10_08/results_20261008_174907/.
Noisy: change = rate - mean rate at 0 V/m over all beats and repetitions; mean of the repetitions with its 95%
confidence interval (t, n - 1 df), as the caption states (the draft figure drew the standard error).
Noise-free: change = rate - mean over beats of the 0 V/m column; linear axis, as in the manuscript's figure.
ANOVA across all beats at fields > 0.05 V/m, as in fig11 (shown in the free slot of row (b)).
"""
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

TI = os.path.join(J.TOP, 'neuron')
sys.path.insert(1, TI)
from analysis_duration import analyze_grid  # noqa: E402

plt = J.plt
RUNS = {'a': J.run_dir('A1_RESULTS', 'the results folder of the 0.2 nA 60-s run, experiments/a1_a2_neuron_60s '
                       '(paper: results_gpu_2026_10_07_20261007_191611)'),
        'b': J.run_dir('A3_RESULTS', 'the results folder of the 2.12 nA 60-s run, experiments/a3_neuron_2p12nA_60s '
                       '(paper: iinject_2p12_2026_10_08/results_20261008_174907)')}
C10 = plt.cm.tab10(np.linspace(0, 1, 10))
BEAT_COL = {5: C10[0], 10: C10[1], 20: C10[2], 50: C10[3], 100: C10[4]}   # fig11's colours (same in both panels)
BEAT_MK = {5: 'v', 10: 'o', 20: '^', 50: 'D', 100: 'P'}   # a marker per beat, so colour is not the only cue
MS = 2.9


def noisy(ax, path):
    nd = np.load(path, allow_pickle=True)
    r, bf, E = nd['rates'], nd['beat_freqs'], nd['E_fields']
    n = r.shape[2]
    e0 = int(np.argmin(np.abs(E)))
    d = r - np.mean(r[:, e0, :])
    m = d.mean(axis=2)
    half = stats.t.ppf(0.975, n - 1) * d.std(axis=2, ddof=1) / np.sqrt(n)
    for bt in (0, 10, 20, 50, 100):
        i = int(np.argmin(np.abs(bf - bt)))
        if bf[i] == 0:
            ax.errorbar(E, m[i], yerr=half[i], fmt='--s', color='k', lw=0.9, ms=MS, elinewidth=0.6, zorder=3)
        else:
            ax.errorbar(E, m[i], yerr=half[i], fmt='-' + BEAT_MK[int(bf[i])], color=BEAT_COL[int(bf[i])], lw=0.9,
                        ms=MS, elinewidth=0.6)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_title('Noisy: mean of %d repetitions' % n, loc='left')
    ax.set_xlabel('E (%s)' % J.VM)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.grid(True)
    groups = [d[i, E > 0.05, :].ravel() for i in range(len(bf))]
    F, p = stats.f_oneway(*groups)
    nobs = sum(len(g) for g in groups)
    return dict(F=float(F), p=float(p), df=(len(groups) - 1, nobs - len(groups)), n=n, beats=bf.tolist())


def noise_free(ax, path):
    db = analyze_grid(path)
    E, bf = db['E_fields'], db['beat_freqs']
    e0 = int(np.argmin(np.abs(E)))
    rc = db['rate_map'] - np.mean(db['rate_map'][:, e0])
    low = E <= 10.5
    for bt in (5, 10, 20, 50, 100):
        i = int(np.argmin(np.abs(bf - bt)))
        ax.plot(E[low], rc[i, low], '-' + BEAT_MK[int(bf[i])], color=BEAT_COL[int(bf[i])], lw=0.9, ms=MS)
    i0 = int(np.argmin(np.abs(bf)))
    ax.plot(E[low], rc[i0, low], '--s', color='k', lw=0.9, ms=MS, zorder=3)
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_title('Noise-free', loc='left')
    ax.set_xlabel('E (%s)' % J.VM)
    ax.grid(True)
    return E, bf, rc


def bars(ax, E, bf, rc):
    j = int(np.argmin(np.abs(E - 500.0)))
    v = rc[:, j]
    w = np.min(np.diff(bf[bf > 0])) * 0.7
    ax.bar(bf, v, width=w, color=[J.blend('#e74c3c' if x < 0 else '#2980b9', 0.8) for x in v], edgecolor='k',
           linewidth=0.4)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title('Noise-free, E = %.0f %s' % (E[j], J.VM), loc='left')
    ax.set_xlabel('Beat frequency (Hz)')
    ax.set_ylabel('Δ firing rate (Hz)')
    ax.set_xticks([0, 50, 100, 150])
    ax.grid(True, axis='y')
    return float(E[j]), v


def main():
    fig = J.new(J.W2, 11.6)
    sa, sb = fig.subfigures(2, 1)
    out = {}
    axa = sa.subplots(1, 3)
    out['a_anova'] = noisy(axa[0], os.path.join(RUNS['a'], 'grid_parallel_noisy.npz'))
    Ea, bfa, rca = noise_free(axa[1], os.path.join(RUNS['a'], 'grid_parallel_baseline.npz'))
    out['a_bar_E'], out['a_bar'] = bars(axa[2], Ea, bfa, rca)
    axa[0].set_ylabel('Δ firing rate (Hz)')
    J.letter(sa, 'a')
    axb = sb.subplots(1, 3)
    out['b_anova'] = noisy(axb[0], os.path.join(RUNS['b'], 'grid_parallel_noisy.npz'))
    noise_free(axb[1], os.path.join(RUNS['b'], 'grid_parallel_baseline.npz'))
    axb[0].set_ylabel('Δ firing rate (Hz)')
    J.letter(sb, 'b')
    ax = axb[2]
    ax.axis('off')
    h = [plt.Line2D([], [], color='k', ls='--', marker='s', ms=MS, lw=0.9)]
    lb = ['Carrier alone']
    for bt in (5, 10, 20, 50, 100):
        h.append(plt.Line2D([], [], color=BEAT_COL[bt], marker=BEAT_MK[bt], ms=MS, lw=0.9))
        lb.append('%d Hz%s' % (bt, ' (noise-free only)' if bt == 5 else ''))
    ax.legend(h, lb, title='Beat', loc='upper left', bbox_to_anchor=(0.0, 1.02), alignment='left')

    def fmt(a):
        ps = 'p < 0.001' if a['p'] < 0.001 else 'p = %.2f' % a['p']
        return 'F(%d, %d) = %.2f, %s' % (a['df'][0], a['df'][1], a['F'], ps)
    ax.text(0.0, 0.18, 'ANOVA across beats\n(noisy runs, fields > 0)\n(a) %s\n(b) %s' % (fmt(out['a_anova']),
                                                                                       fmt(out['b_anova'])),
            transform=ax.transAxes, va='top', ha='left')
    J.save(fig, 'Figure3')
    print({k: (v if k != 'a_bar' else np.round(v, 3).tolist()) for k, v in out.items()})


if __name__ == '__main__':
    main()
