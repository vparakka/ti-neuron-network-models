"""Figure S1: time-step checks.

(a) TI_pyramidal/results_dt_iinject_2026_10_02/results_dt_iinject_indefinite_20261004_144614/
    dt_iinject_indefinite_scan.npz with the field-on check dtcheck_0p2000nA_20261004_235000/dtcheck_summary.json,
    as replot_dtcheck.py / dt_iinject_indefinite.plot_lowest_current (knee: find_knee copied).
(b) TI_activity_network/vierling_claassen_2010_2026_10_13/figures_dtcheck_lenient_20261022_111556/
    dtcheck_lenient.json, as plot_dtcheck_lenient.py (knees recomputed and checked against the json).
    The per-panel knee text boxes of the original are not drawn (knees are marked by rings and dashed lines).
"""
import json
import os
import sys

import numpy as np
from matplotlib.ticker import NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

plt = J.plt
TP = os.path.join(J.RES, 'neuron', 'methods_dt_threshold')
SCAN = os.path.join(TP, 'results_dt_iinject_indefinite_20261004_144614', 'dt_iinject_indefinite_scan.npz')
DTC = os.path.join(TP, 'dtcheck_0p2000nA_20261004_235000', 'dtcheck_summary.json')
LEN = os.path.join(J.DATA, 'network', 'dtcheck_lenient.json')   # paper: figures_dtcheck_lenient_20261022_111556
SERIES, LIGHT, KNEE, PASS = '#2563EB', '#9DBCF5', '#5E6B7D', '#15803D'
MODELS = ('RS', 'FS', 'LTS', 'NET')
LABELS = dict(RS='RS cell', FS='FS cell', LTS='LTS cell', NET='Network')
COLORS = dict(RS='#2a78d6', FS='#eb6834', LTS='#1baf7a', NET='#eda100')
MARKERS = dict(RS='o', FS='s', LTS='^', NET='D')


def find_knee(dt_values, y):
    """Copy of dt_iinject_scan.find_knee."""
    idx = np.flatnonzero(np.isfinite(y))
    if idx.size < 3:
        return None
    x = np.log10(dt_values[idx])
    y = y[idx]
    if np.ptp(y) == 0:
        return None
    x = (x - x.min()) / np.ptp(x)
    y = (y - y.min()) / np.ptp(y)
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    dist = np.abs(dx * (y - y[0]) - dy * (x - x[0])) / np.hypot(dx, dy)
    j = int(np.argmax(dist))
    if dist[j] == 0:
        return None
    return int(idx[j])


def panel_a(ax):
    d = np.load(SCAN, allow_pickle=True)
    dts, ip, ib = d['dt_values'], d['i_lowest'], d['i_below']
    summ = json.load(open(DTC))
    assert summ['complete'] and summ['i_inject'] == 0.2 and summ['rel_floor'] == 0.1 and summ['n_points'] == 28
    st = ['missing'] * len(dts)
    for r in summ['results']:
        k = np.flatnonzero(np.isclose(dts, r['dt']))
        if k.size:
            st[k[0]] = r['status']
    passed = np.array([s == 'pass' for s in st])
    ok = np.isfinite(ip)
    br = ok & np.isfinite(ib)
    ax.grid(True)
    ax.errorbar(dts[br], ip[br], yerr=[ip[br] - ib[br], np.zeros(br.sum())], fmt='none', ecolor=LIGHT,
                elinewidth=1.2, capsize=2.5, capthick=0.8, zorder=2)
    ax.plot(dts[ok], ip[ok], '-o', color=SERIES, lw=1.0, ms=3, zorder=3)
    ax.plot(dts[passed & ok], ip[passed & ok], ls='none', marker='o', ms=7, mfc='none', mec=PASS, mew=1.0, zorder=5)
    k = find_knee(dts, ip)
    dk, ik = dts[k], ip[k]
    ax.axvline(dk, color=KNEE, lw=0.8, ls='--', zorder=1)
    ax.axhline(ik, color=KNEE, lw=0.8, ls='--', zorder=1)
    ax.plot(dk, ik, marker='D', ms=6, color=KNEE, mec='white', mew=0.6, ls='none', zorder=4)
    ax.annotate('Knee: %g ms, %.4f nA' % (dk, ik), xy=(dk, ik), xytext=(-8, 18), textcoords='offset points',
                ha='right', va='bottom', arrowprops=dict(arrowstyle='-', color=KNEE, lw=0.6))
    ax.set_xscale('log')
    ax.set_xlim(dts.min() / 1.25, dts.max() * 1.25)
    ax.set_xticks(dts)
    ax.set_xticklabels(['%g' % v for v in dts], rotation=45, ha='right', rotation_mode='anchor')
    ax.xaxis.set_minor_locator(NullLocator())
    for lab, p in zip(ax.get_xticklabels(), passed):
        if p:
            lab.set_color(PASS)
            lab.set_fontweight('bold')
    ax.set_ylim(0.15, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel('Time step (ms)')
    ax.set_ylabel('Lowest current for\nindefinite firing (nA)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=SERIES, lw=1.0, marker='o', ms=3, label='Lowest current that passed (≥ 2 Hz)'),
         Line2D([], [], color=LIGHT, lw=1.2, label='Down to the highest current that did not pass'),
         Line2D([], [], ls='none', marker='o', ms=7, mfc='none', mec=PASS, mew=1.0,
                label='Passed all 28 field-on points (label in green)')]
    ax.legend(handles=h, loc='upper left')
    return dict(knee=(float(dk), float(ik)), passed=[float(v) for v in dts[passed]],
                no_result=[float(v) for v, s in zip(dts, st) if s not in ('pass', 'fail')],
                thr=sorted(set(np.round(ip[:15], 8).tolist())))


def panel_b(sf):
    s = json.load(open(LEN))
    dts = np.array(s['dt_ms'])
    npts = s['points_per_model']
    assert s['dt_ref_ms'] == 3.125e-05 and npts == 16 and s['holding_current_nA'] == 0.0
    axs = sf.subplots(2, 2, sharex=True, sharey=True)
    knees = {}
    for ax, f in zip(axs.flat, s['floors']):
        P = s['passing'][str(f)]
        ax.grid(True)
        for j, m in enumerate(MODELS):
            y = np.array(P[m], float)
            off = (j - 1.5) * 0.08
            ax.plot(dts, y + off, color=COLORS[m], lw=0.9, marker=MARKERS[m], ms=2.5, mec='white', mew=0.3, zorder=3)
            env = np.minimum.accumulate(y)
            k = find_knee(dts, env)
            ref = s['knee_dt_ms'][str(f)][m]
            assert (k is None and ref is None) or (k is not None and abs(dts[k] - ref) < 1e-12), (f, m)
            knees[(f, m)] = None if k is None else float(dts[k])
            if k is not None:
                ax.axvline(dts[k], color=COLORS[m], lw=0.7, ls='--', zorder=1)
                ax.plot(dts[k], y[k] + off, marker=MARKERS[m], ms=6, mfc='none', mec=COLORS[m], mew=0.9, zorder=4)
        ax.set_title('Relative floor %d%%' % round(100 * f), loc='left')
        ax.set_xscale('log')
        ax.set_ylim(-0.5, npts + 0.8)
        ax.set_yticks(range(0, npts + 1, 4))
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
        ax.set_xticklabels(['0.0001', '0.001', '0.01', '0.1'])
    for ax in axs[1]:
        ax.set_xlabel('Time step (ms)')
    for ax in axs[:, 0]:
        ax.set_ylabel('Points passing (of %d)' % npts)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLORS[m], lw=0.9, marker=MARKERS[m], ms=2.5, label=LABELS[m]) for m in MODELS]
    h.append(Line2D([], [], color='0.35', lw=0.7, ls='--', marker='o', ms=6, mfc='none', mec='0.35', label='Knee'))
    sf.legend(handles=h, loc='outside lower center', ncol=5)
    return knees, s['passing']


def main():
    fig = J.new(J.W2, 16.5)
    sa, sb = fig.subfigures(2, 1, height_ratios=[5.5, 11.0])
    oa = panel_a(sa.subplots())
    J.letter(sa, 'a')
    kb, P = panel_b(sb)
    J.letter(sb, 'b')
    J.save(fig, 'FigureS1')
    print('(a)', oa)
    print('(b) knees', kb)
    print('(b) 10% floor RS', P['0.1']['RS'])
    print('(b) 10% floor FS', P['0.1']['FS'])


if __name__ == '__main__':
    main()
