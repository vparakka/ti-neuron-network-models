"""Figure S4: network states.

(a) TI_activity_network/vierling_claassen_2010_2026_10_13/fs_calib_20261027_143443/: plot_fs_calib.py
    run as for fig_fs_calibration_2026_10_28 (arguments from the session log of 2026-10-28):
    --fsscan stage6_fs_fine_irs1.160_dt0.001.json --fsscan-irs 1.16
    --rsscan stage7_rs_fs0.261_dt0.001/round_0.json stage7_rs_fs0.261_dt0.001/round_1.json
    --pkg-irs 1.168 --pkg-ifs 0.261
    --switch stage4a_uniform_dt0.001.json stage5_rs_fs0.280_dt0.001/round_0.json stage5_rs_fs0.280_dt0.001/round_1.json
    Same selection and switch rule (functions copied).
(b) tinet_stdp_runs/analysis_20261030_133802/step8_5s_bins.csv (+ summary.json), as analyze_tinet_stdp.py
    figure C; the split is recomputed with the same rule and checked against the stored rs_level column.
Inner letters A-D are the ones the caption uses.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

plt = J.plt
FC = os.path.join(J.RES, 'network', 'fs_calib_20261027_143443')
ST = os.path.join(J.RES, 'network', 'b2_analysis')   # paper: tinet_stdp_runs/analysis_20261030_133802
COL = dict(RS='#2a78d6', FS='#eb6834', LTS='#1baf7a')
MARK = dict(RS='o', FS='s', LTS='^')
KEY = dict(RS='rs_rate', FS='fs_rate', LTS='lts_rate')
CELLS = dict(RS=slice(0, 36), FS=slice(36, 42), LTS=slice(42, 48))
FS_MAX_HZ, LTS_ON_HZ, SETTLE_S, RS_MIN = 5.7, 5.0, 0.5, 40.0
BAND = '#e6e6e6'
SUB = {False: '#2a78d6', True: '#eb6834'}
SUB_MAX_E = 200.0


def i_fs(r):
    if 'i_fs' in r:
        return float(r['i_fs'])
    v = np.asarray(r['i_fs_cells'], float)
    assert np.all(v == v[0])
    return float(v[0])


def runs(name):
    return json.load(open(os.path.join(FC, name)))['results']


def bins(r):
    c = np.asarray(r['counts_1s'], float)
    return c[CELLS['FS']].mean(0), c[CELLS['LTS']].mean(0)


def switched(r):
    fs, lts = bins(r)
    return lts[0] < LTS_ON_HZ and fs[0] > FS_MAX_HZ and lts[-1] >= LTS_ON_HZ


def rate_panel(ax, rs, x, xlabel, title, mark=None, mark_label=None):
    o = np.argsort(x)
    ax.axhspan(0, FS_MAX_HZ, color=BAND, lw=0, label='Prep window, 0 < FS ≤ 5.7 Hz')
    for k in ('RS', 'FS', 'LTS'):
        ax.plot(x[o], np.array([r[KEY[k]] for r in rs])[o], '-', marker=MARK[k], color=COL[k], lw=0.9, ms=2.5,
                label=k)
    if mark is not None:
        ax.axvline(mark, color='0.2', ls='--', lw=0.8, label=mark_label)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc='left')
    ax.grid(True)


def panel_a(sf):
    s1 = runs('stage1a_dt0.005.json') + runs('stage1a2_dt0.005.json')
    irs1 = sorted({r['i_rs'] for r in s1})
    assert len(irs1) == 1
    fsscan, rsscan = 'stage6_fs_fine_irs1.160_dt0.001.json', ['stage7_rs_fs0.261_dt0.001/round_0.json',
                                                               'stage7_rs_fs0.261_dt0.001/round_1.json']
    switch = ['stage4a_uniform_dt0.001.json', 'stage5_rs_fs0.280_dt0.001/round_0.json',
              'stage5_rs_fs0.280_dt0.001/round_1.json']
    fsr = [r for r in runs(fsscan) if abs(r['i_rs'] - 1.16) < 1e-9]
    rsr = sum((runs(f) for f in rsscan), [])
    assert fsr and rsr and all(abs(i_fs(r) - 0.261) < 1e-9 for r in rsr)
    sw = {}
    for path in [fsscan] + rsscan + switch:
        for r in runs(path):
            k = (round(r['i_rs'], 6), round(i_fs(r), 6))
            if k not in sw and switched(r):
                sw[k] = r
    ax = sf.subplots(2, 2)
    rate_panel(ax[0, 0], s1, np.array([i_fs(r) for r in s1]), 'FS current (nA per FS cell)',
               r'$\bf{A}$  5 µs, %s nA per RS cell' % repr(irs1[0]))
    rate_panel(ax[0, 1], fsr, np.array([i_fs(r) for r in fsr]), 'FS current (nA per FS cell)',
               r'$\bf{B}$  1 µs, 1.16 nA per RS cell', 0.261, 'Chosen current')
    rate_panel(ax[1, 0], rsr, np.array([r['i_rs'] for r in rsr]), 'RS current (nA per RS cell)',
               r'$\bf{C}$  1 µs, 0.261 nA per FS cell', 1.168, 'Chosen current')
    ax[1, 0].axhline(RS_MIN, color='0.2', ls=':', lw=0.8, label='RS 40 Hz')
    for c in (ax[0, 0], ax[0, 1], ax[1, 0]):
        c.set_ylabel('Mean rate, last 5 s (Hz)')
    t = SETTLE_S + np.arange(20) + 0.5
    d = ax[1, 1]
    for i, r in enumerate(sw.values()):
        for j, k in enumerate(('FS', 'LTS')):
            d.plot(t, bins(r)[j], '-', marker=MARK[k], color=COL[k], lw=0.5, ms=1.5,
                   label=k if i == 0 else None)
    d.set_xlabel('Time in the burn-in (s)')
    d.set_ylabel('Mean rate in 1 s bins (Hz)')
    d.set_title(r'$\bf{D}$  1 µs: %d burn-ins, FS state to LTS state' % len(sw), loc='left')
    d.set_xlim(0, SETTLE_S + 20)
    d.grid(True)
    h, lb = ax[1, 0].get_legend_handles_labels()
    sf.legend(h, lb, loc='outside upper center', ncol=6)
    return dict(n_switch=len(sw), n_fsscan=len(fsr), n_rsscan=len(rsr), irs1=irs1[0])


def panel_b(sf):
    with open(os.path.join(ST, 'step8_5s_bins.csv')) as fh:
        rows = list(csv.DictReader(fh))
    E8 = np.array(sorted({float(r['E_V_per_m']) for r in rows}))
    st = np.array(sorted({float(r['bin_start_s']) for r in rows}))
    en = np.array(sorted({float(r['bin_end_s']) for r in rows}))
    assert len(E8) == 19 and len(st) == 36 and st[0] == 0.1 and en[-1] == 180.0
    RS = np.zeros((len(E8), len(st)))
    FSM = np.zeros_like(RS)
    LEV = np.zeros(RS.shape, bool)
    for r in rows:
        q, b = int(np.flatnonzero(E8 == float(r['E_V_per_m']))[0]), int(np.flatnonzero(st == float(r['bin_start_s']))[0])
        RS[q, b], FSM[q, b], LEV[q, b] = float(r['rs_hz']), float(r['fs_cell_41_hz']), r['rs_level'] == 'high'
    insplit = E8 <= SUB_MAX_E + 1e-9
    pool = RS[insplit].ravel()
    he = np.arange(np.floor(pool.min() * 2) / 2, np.ceil(pool.max() * 2) / 2 + 0.25, 0.5)
    hc = np.histogram(pool, he)[0]
    ctr = 0.5 * (he[:-1] + he[1:])
    med = float(np.median(pool))
    lo_pk = int(np.argmax(np.where(ctr < med, hc, -1)))
    hi_pk = int(np.argmax(np.where(ctr > med, hc, -1)))
    imin = lo_pk + 1 + int(np.argmin(hc[lo_pk + 1:hi_pk]))
    thr = float(ctr[imin])
    assert hc[imin] < 0.1 * min(hc[lo_pk], hc[hi_pk])
    # rs_level is stored only for the fields 0-200 V/m (blank at 500 and 1000 V/m)
    assert np.array_equal((RS >= thr)[insplit], LEV[insplit]), 'recomputed split differs from the stored rs_level'
    H = json.load(open(os.path.join(ST, 'summary.json')))['step8_substates']['hist']
    assert thr == H['threshold_hz'] and pool.size == H['n_bins'] and int(LEV[insplit].sum()) == H['n_high']
    a0, a1, a2 = sf.subplots(1, 3, width_ratios=[1.35, 1, 1])
    im = a0.imshow(RS, aspect='auto', cmap='viridis', interpolation='nearest', extent=[st[0], en[-1], len(E8) - 0.5, -0.5])
    a0.set_yticks(range(0, len(E8), 2))
    a0.set_yticklabels(['%g' % x for x in E8[::2]])
    a0.set_xticks([0, 60, 120, 180])
    a0.set_xlabel('Time since TI onset (s)')
    a0.set_ylabel('E (%s)' % J.VM)
    a0.set_title('RS rate in 5 s bins', loc='left')
    cb = sf.colorbar(im, ax=a0, pad=0.02, aspect=25)
    cb.set_label('RS rate (Hz)')
    a1.grid(True)
    a1.bar(ctr, hc, width=0.45, color=['#9a9a9a' if x == thr else SUB[bool(x > thr)] for x in ctr], edgecolor='none')
    a1.axvline(thr, color='0.3', lw=0.8, ls='--')
    a1.set_xlabel('RS rate in a 5 s bin (Hz)')
    a1.set_ylabel('Bins (%d runs, 0–%g %s)' % (insplit.sum(), SUB_MAX_E, J.VM))
    a1.set_title('Split at %.2f Hz' % thr, loc='left')
    a2.grid(True)
    for v in (False, True):
        mm = (LEV == v) & insplit[:, None]
        a2.scatter(RS[mm], FSM[mm], s=4, color=SUB[v], lw=0.2, edgecolor='white',
                   label='RS %s %.2f Hz' % ('≥' if v else '<', thr))
    a2.set_xlabel('RS rate in a 5 s bin (Hz)')
    a2.set_ylabel('FS cell 41 rate in the bin (Hz)')
    a2.set_title('FS cell 41', loc='left')
    a2.legend(loc='upper right', handletextpad=0.1)
    return dict(thr=thr, n_bins=int(pool.size), n_runs=int(insplit.sum()), n_high=int(LEV[insplit].sum()))


def main():
    fig = J.new(J.W2, 17.0)
    sa, sb = fig.subfigures(2, 1, height_ratios=[10.6, 6.4])
    oa = panel_a(sa)
    J.letter(sa, 'a')
    ob = panel_b(sb)
    J.letter(sb, 'b')
    J.save(fig, 'FigureS4')
    print('(a)', oa)
    print('(b)', ob)


if __name__ == '__main__':
    main()
