#!/usr/bin/env python3
"""Figure of the FS-current calibration (report Figure 24; 2026-10-27/28). One current for all six FS cells.
A: dt 0.005 ms, 1.156366 nA per RS cell (stage1a_dt0.005.json, stage1a2_dt0.005.json): the mean RS, FS and LTS rates over
the last 5 s of the noise-free burn-in against the FS current.
B: dt 0.001 ms, the FS scan (--fsscan, its runs at --fsscan-irs): the same; the package's FS current dashed.
C: dt 0.001 ms, the RS search at the package's FS current (--rsscan, its rounds): the rates against the RS current; the
package's RS current dashed, 40 Hz dotted.
D: the burn-ins at dt 0.001 ms that began in the FS state and ended in the LTS state (the runs of --fsscan, --rsscan and
--switch; a current pair that is in several files once): the FS and the LTS mean rates in the 1-s bins of the 20-s run.
State of a 1-s bin: FS state if the LTS mean is < 5 Hz and the FS mean > 5.7 Hz; LTS state if the LTS mean is >= 5 Hz.
The shaded band is the window of the package's prep check, 0 < FS mean <= 5.7 Hz.
Colors: the dataviz palette (validate_palette.js, light: all checks pass; the LTS green is below 3:1 contrast, so each
population also has its own marker and the legend). Writes PREFIX.png and PREFIX.pdf (x mode).
Usage: MPLCONFIGDIR=<temp> python3 -B plot_fs_calib.py --fsscan F.json --fsscan-irs I --rsscan R0.json R1.json
       --pkg-irs I --pkg-ifs I [--switch F2 ...] --out PREFIX
The paper's figure: the command in docs/PROTOCOLS.md (Fig. S4), run in results/network/fs_calib_20261027_143443/.
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.join(os.path.dirname(HERE), 'results', 'network', 'fs_calib_20261027_143443')   # the calibration's
#   outputs (the original read the stage-1 files from its own folder, the calibration folder)
COL = dict(RS='#2a78d6', FS='#eb6834', LTS='#1baf7a')
MARK = dict(RS='o', FS='s', LTS='^')
KEY = dict(RS='rs_rate', FS='fs_rate', LTS='lts_rate')
CELLS = dict(RS=slice(0, 36), FS=slice(36, 42), LTS=slice(42, 48))
FS_MAX_HZ, LTS_ON_HZ, SETTLE_S, RS_MIN = 5.7, 5.0, 0.5, 40.0


def i_fs(r):
    """The FS current of a run (one current for all FS cells)."""
    if 'i_fs' in r:
        return float(r['i_fs'])
    v = np.asarray(r['i_fs_cells'], float)
    assert np.all(v == v[0]), 'one current for all FS cells expected'
    return float(v[0])


def runs(path):
    return json.load(open(path))['results']


def rate_panel(ax, rs, x, xlabel, title, mark=None, mark_label=None):
    o = np.argsort(x)
    ax.axhspan(0, FS_MAX_HZ, color='0.9', lw=0, label='prep window, 0 < FS ≤ 5.7 Hz')
    for k in ('RS', 'FS', 'LTS'):
        ax.plot(x[o], np.array([r[KEY[k]] for r in rs])[o], '-', marker=MARK[k], color=COL[k], lw=1.2, ms=5,
                label=k + ' mean')
    if mark is not None:
        ax.axvline(mark, color='0.2', ls='--', lw=1, label=mark_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Mean rate, last 5 s (Hz)')
    ax.set_title(title, loc='left', fontsize=10)
    ax.grid(alpha=0.3, lw=0.5)


def bins(r):
    c = np.asarray(r['counts_1s'], float)
    return c[CELLS['FS']].mean(0), c[CELLS['LTS']].mean(0)


def switched(r):
    fs, lts = bins(r)
    return lts[0] < LTS_ON_HZ and fs[0] > FS_MAX_HZ and lts[-1] >= LTS_ON_HZ


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fsscan', required=True)
    p.add_argument('--fsscan-irs', type=float, required=True)
    p.add_argument('--rsscan', nargs='+', required=True)
    p.add_argument('--pkg-irs', type=float, required=True)
    p.add_argument('--pkg-ifs', type=float, required=True)
    p.add_argument('--switch', nargs='*', default=[])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    s1 = runs(os.path.join(CAL, 'stage1a_dt0.005.json')) + runs(os.path.join(CAL, 'stage1a2_dt0.005.json'))
    irs1 = sorted({r['i_rs'] for r in s1})
    assert len(irs1) == 1
    fsr = [r for r in runs(a.fsscan) if abs(r['i_rs'] - a.fsscan_irs) < 1e-9]
    rsr = sum((runs(f) for f in a.rsscan), [])
    assert fsr and rsr and all(abs(i_fs(r) - a.pkg_ifs) < 1e-9 for r in rsr)
    sw = {}
    for path in [a.fsscan] + a.rsscan + a.switch:
        for r in runs(path):
            k = (round(r['i_rs'], 6), round(i_fs(r), 6))
            if k not in sw and switched(r):
                sw[k] = r
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.6))
    rate_panel(ax[0, 0], s1, np.array([i_fs(r) for r in s1]), 'FS current (nA per FS cell)',
               'A   dt 0.005 ms, %.6g nA per RS cell' % irs1[0])
    rate_panel(ax[0, 1], fsr, np.array([i_fs(r) for r in fsr]), 'FS current (nA per FS cell)',
               'B   dt 0.001 ms, %.6g nA per RS cell' % a.fsscan_irs, a.pkg_ifs, 'package FS current, %.3f nA' % a.pkg_ifs)
    rate_panel(ax[1, 0], rsr, np.array([r['i_rs'] for r in rsr]), 'RS current (nA per RS cell)',
               'C   dt 0.001 ms, %.3f nA per FS cell' % a.pkg_ifs, a.pkg_irs, 'package RS current, %.3f nA' % a.pkg_irs)
    ax[1, 0].axhline(RS_MIN, color='0.2', ls=':', lw=1, label='RS 40 Hz')
    for c in (ax[0, 0], ax[0, 1], ax[1, 0]):
        c.legend(fontsize=8, loc='center left')
    t = SETTLE_S + np.arange(20) + 0.5
    d = ax[1, 1]
    for i, r in enumerate(sw.values()):
        for j, k in enumerate(('FS', 'LTS')):
            d.plot(t, bins(r)[j], '-', marker=MARK[k], color=COL[k], lw=1, ms=3, alpha=0.75,
                   label=k + ' mean' if i == 0 else None)
    d.set_xlabel('Time in the burn-in (s; 1-s bins)')
    d.set_ylabel('Mean rate in the bin (Hz)')
    d.set_title('D   dt 0.001 ms: the %d burn-ins that switched from the FS state to the LTS state' % len(sw),
                loc='left', fontsize=10)
    d.set_xlim(0, SETTLE_S + 20)
    d.grid(alpha=0.3, lw=0.5)
    d.legend(fontsize=8, loc='center right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        with open(a.out + '.' + ext, 'xb') as fh:
            fig.savefig(fh, format=ext, dpi=200, bbox_inches='tight')
    print(json.dumps(dict(panel_d=sorted(sw), n_fsscan=len(fsr), n_rsscan=len(rsr))))


if __name__ == '__main__':
    main()
