"""Figure 5: effect of a full axon arbor.

(a) the drawing of figure 1(b) (fig1.panel_b); (b, c) deck_arbor_update_20261201_160342/make_deck_arbor_figs_2026_12_01.py
from the same inputs: axons_planW_2026_11_20/ti40hz_20261121_154840/field_*.json (10 s at 40 Hz, 20 Hz beat) and
axons_planW_2026_11_20/ti_arbor1800_analysis_20261130_093634/results_by_field.tsv (30 min; spikes lost = -dNtime).
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from matplotlib.ticker import NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402
import fig1  # noqa: E402

plt = J.plt
AX = os.path.join(J.RES, 'arbor')
DIR_10S = os.path.join(AX, 'ti40hz')   # paper: ti40hz_20261121_154840
TSV_30 = os.path.join(AX, 'a7_analysis', 'results_by_field.tsv')   # paper: ti_arbor1800_analysis_20261130_093634
BLUE, LBLUE, ORANGE, GREY = '#2563EB', '#7FB2F5', '#C2410C', '#5E6B7D'


def panel_b(sf):
    rows = {}
    for f in sorted(glob.glob(os.path.join(DIR_10S, 'field_*.json'))):
        if os.path.basename(f) == 'field_list.json':
            continue
        d = json.load(open(f))
        key = (d['cell'], float(d['E']))
        assert key not in rows
        rows[key] = d
    for (c, e), d in rows.items():
        assert (d['T'], d['dt'], d['f1'], d['f2']) == (10.0, 0.005, 1000.0, 1020.0)
        assert d['i_inject'] == {'arbor': 2.09, 'none': 2.12}[c]
    Ea = sorted(e for (c, e) in rows if c == 'arbor')
    assert Ea == sorted(e for (c, e) in rows if c == 'none') and len(Ea) == 21 and Ea[0] == 0.0
    E = np.array(Ea[1:])

    def rate(c, e):
        return rows[(c, e)]['n_spikes'] / rows[(c, e)]['T']

    def mon(e, name):
        d = rows[('arbor', e)]
        return d['mon_counts'][d['mon_names'].index(name)] / d['T']
    rn, ra, rais = (np.array([rate('none', e) for e in E]), np.array([rate('arbor', e) for e in E]),
                    np.array([mon(e, 'ais_end') for e in E]))
    r0 = {c: rate(c, 0.0) for c in ('arbor', 'none')}
    ax = sf.subplots()
    ax.grid(True)
    ax.axhline(r0['arbor'], color=GREY, lw=0.8, ls=':')
    h3, = ax.plot(E, rn, color=ORANGE, lw=1.1, ls='--', marker='s', ms=3, mfc='white', mew=0.7,
                  label='No axon (2.12 nA): soma')
    h2, = ax.plot(E, rais, color=LBLUE, lw=1.1, ls=':', marker='^', ms=3, label='Arbor: end of AIS')
    h1, = ax.plot(E, ra, color=BLUE, lw=1.1, marker='o', ms=3, label='Arbor (2.09 nA): soma')
    ax.text(0.45, r0['arbor'] + 3, 'No field: %.1f Hz, both cells' % r0['arbor'], color=GREY, va='bottom')
    ax.set_xscale('log')
    ax.set_xlim(0.4, 1000)
    ax.set_ylim(0, 230)
    xt = [1, 10, 100, 1000]
    ax.set_xticks(xt)
    ax.set_xticklabels(['%g' % v for v in xt])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('E (%s)' % J.VM)
    ax.set_ylabel('Firing rate over 10 s (Hz)')
    ax.legend(handles=[h1, h2, h3], loc='upper left')
    return r0, dict(zip(E.tolist(), zip(ra.tolist(), rais.tolist(), rn.tolist())))


def panel_c(sf):
    with open(TSV_30) as fh:
        r30 = list(csv.DictReader(fh, delimiter='\t'))

    def series(beat):
        rs = sorted((r for r in r30 if float(r['beat_hz']) == beat and float(r['E_V_per_m']) > 0),
                    key=lambda r: float(r['E_V_per_m']))
        E = np.array([float(r['E_V_per_m']) for r in rs])
        a = -np.array([float(r['dNtime_arbor']) for r in rs])
        n = -np.array([float(r['dNtime_noaxon']) for r in rs])
        assert len(E) == 26 and (a > 0).all() and (n > 0).all()
        return E, a, n
    axs = sf.subplots(1, 2, sharey=True)
    out = {}
    for ax, beat, title in zip(axs, (20.0, 0.0), ('20 Hz beat', 'Carrier alone')):
        E, a, n = series(beat)
        out[beat] = (E, a, n)
        ax.grid(True)
        ax.axhline(1.0, color=GREY, lw=0.8, ls=':')
        ax.text(0.09, 1.25, '1 spike', color=GREY, va='bottom')
        hn, = ax.plot(E, n, color=ORANGE, lw=1.1, ls='--', marker='s', ms=2.5, mfc='white', mew=0.7,
                      label='No axon (2.12 nA)')
        ha, = ax.plot(E, a, color=BLUE, lw=1.1, marker='o', ms=2.5, label='Arbor (2.09 nA)')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(0.08, 6.5)
        ax.set_ylim(3e-3, 300)
        xt = [0.1, 0.2, 0.5, 1, 2, 5]
        ax.set_xticks(xt)
        ax.set_xticklabels(['%g' % v for v in xt])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc='left')
        ax.set_xlabel('E (%s)' % J.VM)
    yt = [0.01, 0.1, 1, 10, 100]
    axs[0].set_yticks(yt)
    axs[0].set_yticklabels(['%g' % v for v in yt])
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel('Fractional spikes lost in 30 min')
    axs[0].legend(handles=[ha, hn], loc='upper left')
    return out


def main():
    fig = J.new(J.W2, 15.0)
    top, sc = fig.subfigures(2, 1, height_ratios=[8.6, 6.4])
    sa, sb = top.subfigures(1, 2, width_ratios=[1.12, 0.88])
    fig1.panel_b(sa)
    J.letter(sa, 'a')
    r0, rb = panel_b(sb)
    J.letter(sb, 'b')
    c = panel_c(sc)
    J.letter(sc, 'c')
    J.save(fig, 'Figure5')
    print('10 s, 0 V/m:', r0)
    for E in (1.0, 5.0, 61.3, 800.0):
        k = min(rb, key=lambda x: abs(x - E))
        print('10 s E %g: arbor soma, AIS end, no axon =' % k, rb[k])
    for beat in (20.0, 0.0):
        E, a, n = c[beat]
        j = int(np.argmin(np.abs(E - 1.0)))
        print('30 min beat %g at %g V/m: lost arbor %.4g, no axon %.4g' % (beat, E[j], a[j], n[j]))


if __name__ == '__main__':
    main()
