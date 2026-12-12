"""Figure S2: replication of Vierling-Claassen et al (2010), three files FigureS2a/b/c (15 cm wide each).

(a) figure 3 at 30 C  : results_20261013_153901/fs_rs_fs_XXHz.npz       (check: figures_20261013_164537/summary.json)
(b) figure 6 at 30 C  : results_20261013_153901/fs_rs_lts_fs_XXHz.npz   (check: figures_20261013_164537/summary.json)
(c) figure 6 at 36 C  : results_36C_20261015_223549/fs_rs_lts_fs_XXHz.npz (check: figures_36C_20261015_223549/summary.json)
All under TI_activity_network/vierling_claassen_2010_2026_10_13/. Computation: the functions of
vc2010_analysis.py (imported, read-only); layout of its condition_figure. Inner panel letters B-F are the
paper's; the original suptitle is not drawn.
"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

plt = J.plt
VC = os.path.join(J.TOP, 'network')
_rc = dict(plt.rcParams)
sys.path.insert(0, VC)
import vc2010_analysis as VA  # noqa: E402
plt.rcParams.update(_rc)          # keep the journal style

FREQS = VA.FREQS
INK = '#222222'
_R30 = J.run_dir('VC2010_30C_RESULTS', 'the folder of the network/batch.py runs at 30 C, VC2010_CELSIUS=30 '
                 '(paper: results_20261013_153901)')
_R36 = J.run_dir('VC2010_36C_RESULTS', 'the folder of the network/batch.py runs at 36 C (paper: results_36C_20261015_223549)')
_S30 = os.path.join(J.DATA, 'network', 'vc2010_30C_summary.json')   # paper: figures_20261013_164537/summary.json
_S36 = os.path.join(J.DATA, 'network', 'vc2010_36C_summary.json')   # paper: figures_36C_20261015_223549/summary.json
CASES = {'a': (3, _R30, _S30), 'b': (6, _R30, _S30), 'c': (6, _R36, _S36)}


def compute(num, res_dir):
    network, drive, _ = VA.FIGS[num]
    runs = {f: VA.load(os.path.join(res_dir, '%s_%s_%02dHz.npz' % (network, drive, f))) for f in FREQS}
    pop = 'FS' if drive == 'fs' else 'RS'
    sp = {f: VA.spike_prob(runs[f], pop) for f in FREQS}
    avg = {f: VA.block_average(runs[f]) for f in FREQS}
    fs = 1000.0 / runs[8]['dt']
    spec = {f: VA.morlet_power(avg[f] - avg[f].mean(), fs) for f in FREQS}
    pdrive = {f: float(spec[f][f - 1].mean()) for f in FREQS}
    ps = {f: VA.psth(runs[f], f) for f in FREQS}
    return runs, pop, sp, avg, spec, pdrive, ps


def title(ax, letter, text):
    ax.set_title(r'$\bf{%s}$  %s' % (letter, text), loc='left')


def draw(key):
    num, res, figs = CASES[key]
    runs, pop, sp, avg, spec, pdrive, ps = compute(num, res)
    S = json.load(open(figs))['fig%d' % num]
    for f in FREQS:
        assert abs(S['spike_prob_mean'][str(f)] - sp[f][1]) < 1e-12
        assert abs(S['power_at_drive_mV2'][str(f)] - pdrive[f]) <= 1e-9 * abs(pdrive[f])
    assert S['power_peak_Hz'] == max(pdrive, key=pdrive.get)
    fig = J.new(J.W2, 19.5)
    r1, r2, r3, r4 = fig.subfigures(4, 1, height_ratios=[4.2, 3.4, 6.3, 5.6])
    # B, E
    axB, axE = r1.subplots(1, 2)
    m = [sp[f][1] for f in FREQS]
    e = [sp[f][2] for f in FREQS]
    axB.errorbar(FREQS, m, yerr=e, color=VA.COL[pop], lw=1.0, marker='o', ms=3, capsize=1.5, elinewidth=0.7)
    axB.set(xlabel='Drive frequency (Hz)', ylabel='Spike probability per cycle', xticks=FREQS, ylim=(0, 1.05))
    title(axB, 'B', '%s spike probability (mean ± SEM, %d cells)' % (pop, len(sp[8][0])))
    axB.grid(True, axis='y')
    axE.plot(FREQS, [pdrive[f] for f in FREQS], color=INK, lw=1.0, marker='o', ms=3)
    axE.set(xlabel='Drive frequency (Hz)', ylabel='Power (mV$^2$)', xticks=FREQS, ylim=(0, None))
    title(axE, 'E', 'Power at the drive frequency')
    axE.grid(True, axis='y')
    # C
    axs = r2.subplots(1, 3, sharey=True)
    t = np.arange(len(avg[8])) * runs[8]['dt']
    lo = min(avg[f][t < 500].min() for f in (8, 32, 56))
    hi = max(avg[f][t < 500].max() for f in (8, 32, 56))
    for k, f in enumerate((8, 32, 56)):
        ax = axs[k]
        ax.plot(t[t < 500], avg[f][t < 500], color=INK, lw=0.5)
        stim = runs[f]['stim_t'] - VA.T0
        stim = stim[(stim >= 0) & (stim < 500)]
        ax.plot(stim, np.full(len(stim), hi + 0.06 * (hi - lo)), '|', color=VA.COL[pop], ms=3, mew=0.6)
        ax.set(xlim=(0, 500), ylim=(lo - 0.04 * (hi - lo), hi + 0.12 * (hi - lo)), xlabel='Time (ms)')
        title(ax, 'C' if k == 0 else '', '%d Hz %s drive' % (f, pop))
    axs[0].set_ylabel('Model LFP (mV)')
    # D
    axs = r3.subplots(2, 5, sharex=True, sharey=True)
    vmax = max(spec[f].max() for f in FREQS)
    for k, f in enumerate(FREQS):
        ax = axs.flat[k]
        im = ax.imshow(spec[f][:, ::40], origin='lower', aspect='auto', cmap=VA.SEQ, vmin=0, vmax=vmax,
                       extent=[0, 1000, VA.WAVELET_F[0] - 0.5, VA.WAVELET_F[-1] + 0.5], interpolation='nearest',
                       rasterized=False)
        title(ax, 'D' if k == 0 else '', '%d Hz' % f)
        ax.set_yticks([8, 24, 40, 56, 72, 88])
        ax.set_xticks([0, 500])
    for ax in axs[:, 0]:
        ax.set_ylabel('Frequency (Hz)')
    for ax in axs[1]:
        ax.set_xlabel('Time (ms)')
    cb = r3.colorbar(im, ax=axs, shrink=0.9, aspect=25, pad=0.02)
    cb.set_label('Power (mV$^2$)')
    # F
    axs = r4.subplots(2, 5, sharey=True)
    ymax = max(ps[f][1].max() for f in FREQS)
    for k, f in enumerate(FREQS):
        ax = axs.flat[k]
        edges, h, _ = ps[f]
        ax.bar(edges[:-1], h, width=np.diff(edges), align='edge', color=VA.COL['RS'], edgecolor='none', linewidth=0)
        ax.set(xlim=(0, edges[-1]), ylim=(0, ymax * 1.05))
        title(ax, 'F' if k == 0 else '', '%d Hz' % f)
    for ax in axs[:, 0]:
        ax.set_ylabel('RS spikes per\n2 ms per cycle')
    for ax in axs[1]:
        ax.set_xlabel('Time after pulse (ms)')
    J.save(fig, 'FigureS2' + key)
    print(key, 'fig%d' % num, res, '| power peak %d Hz | spike-prob peak %d Hz' % (
        max(pdrive, key=pdrive.get), max(FREQS, key=lambda f: sp[f][1])))


if __name__ == '__main__':
    for k in ('a', 'b', 'c'):
        draw(k)
