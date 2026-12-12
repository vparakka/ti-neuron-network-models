"""Figure 8: chaos in the noise-free network (30 min, steps 8 + 0.1 mV perturbation, STDP on/off).

Source: TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_1800s_pair_analysis_20261113_175759/
step8_per_cell.csv and step8_rms_cumulative_dN.csv, drawn as rows 1-2 of fig1_step8 in
analyze_tinet_1800s_pair.py (same jitter: default_rng(0), same draw order). Row 3 of the original
(RS rate in 10 s bins) is not in the caption and is not drawn.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

A = os.path.join(J.RES, 'network', 'b3_b4_analysis')   # paper: tinet_1800s_pair_analysis_20261113_175759
POPS = ('RS', 'FS', 'LTS')
CMP = ('0.5 V/m', '1 V/m', 'chaos ref')
COL = {'0.5 V/m': '#eb6834', '1 V/m': '#1baf7a', 'chaos ref': '#eda100'}
LAB = {'0.5 V/m': '0.5 V m$^{-1}$', '1 V/m': '1 V m$^{-1}$', 'chaos ref': '0.1 mV perturbation, no field'}
BAND = '#e4e3df'
MK = {'0.5 V/m': 'o', '1 V/m': 's', 'chaos ref': '^'}   # marker and dash per condition: not colour alone
LS = {'0.5 V/m': '-', '1 V/m': (0, (5, 1.5, 1, 1.5)), 'chaos ref': (0, (1, 1.2))}


def read(name):
    with open(os.path.join(A, name)) as fh:
        return list(csv.DictReader(fh))


def main():
    cells = read('step8_per_cell.csv')
    rms = read('step8_rms_cumulative_dN.csv')
    for r in cells:
        for x in CMP:
            assert int(r['dN_' + x]) == int(r['N_' + x]) - int(r['N_0 V/m'])
    n_type = {p: sum(1 for r in cells if r['stdp'] == 'on' and r['type'] == p) for p in POPS}
    assert n_type == {'RS': 36, 'FS': 6, 'LTS': 6}
    fig = J.new(J.W2, 13.0)
    sa, sb = fig.subfigures(2, 1, height_ratios=[6.6, 6.4])
    axa = sa.subplots(1, 2, sharey=True)
    axb = sb.subplots(1, 2, sharey=True)
    rng = np.random.default_rng(0)
    out = {}
    for col, k in enumerate(('on', 'off')):
        a = axa[col]
        a.axhspan(-1, 1, color=BAND, lw=0, zorder=0)
        for ip, p in enumerate(POPS):
            rr = sorted((r for r in cells if r['stdp'] == k and r['type'] == p), key=lambda r: int(r['cell']))
            for ix, x in enumerate(CMP):
                d = np.array([int(r['dN_' + x]) for r in rr])
                a.scatter(ip * 4 + ix + 1 + rng.uniform(-0.28, 0.28, len(d)), d, s=9, color=COL[x], edgecolor='white',
                          linewidth=0.3, zorder=3, marker=MK[x], label=LAB[x] if ip == 0 else None)
                out[(k, p, x)] = (float(np.abs(d).mean()), int(np.abs(d).max()))
        a.set_yscale('symlog', linthresh=1)
        a.set_xticks([2, 6, 10])
        a.set_xticklabels(['RS (36)', 'FS (6)', 'LTS (6)'])
        a.set_xlim(0.2, 11.8)
        a.grid(True, axis='y')
        a.set_title('STDP %s' % k, loc='left')
        b = axb[col]
        b.grid(True)
        b.axhline(1, color='0.3', lw=0.8, ls='--')
        for x in CMP:
            rr = [r for r in rms if r['stdp'] == k and r['run'] == x and r['pop'] == 'RS']
            t = np.array([float(r['t_s']) for r in rr])
            y = np.array([float(r['rms_dN']) for r in rr])
            assert np.all(np.diff(t) >= 0) and abs(t[-1] - 1800) < 1e-6 and np.sum(np.diff(t) == 0) <= 1
            b.plot(t, y, color=COL[x], lw=1.1, ls=LS[x], marker=MK[x], markevery=0.1, ms=3, mec='white', mew=0.3,
                   label=LAB[x])
            out[(k, 'rms_end', x)] = float(y[-1])
        b.set_xscale('log')
        b.set_yscale('symlog', linthresh=1)
        b.set_xlim(1e-3, 1800)
        b.set_xlabel('Time since TI onset (s)')
        b.set_title('STDP %s' % k, loc='left')
    axa[0].set_ylabel('ΔN per cell in 30 min\n(spikes, from the no-field run)')
    axb[0].set_ylabel('RMS over RS cells of\ncumulative ΔN (spikes)')
    h = [J.plt.Line2D([], [], color=COL[x], ls=LS[x], marker=MK[x], ms=3.5, mec='white', mew=0.3, lw=1.1)
         for x in CMP]
    sa.legend(h, [LAB[x] for x in CMP], loc='outside upper right', ncol=3, handlelength=2.6)
    J.letter(sa, 'a')
    J.letter(sb, 'b')
    J.save(fig, 'Figure8')
    for key in sorted(out):
        print(key, out[key])


if __name__ == '__main__':
    main()
