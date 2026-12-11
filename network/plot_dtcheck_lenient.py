#!/usr/bin/env python3
"""Field-on dt check (protocol A, dtcheck_A_20261016_174218) re-scored with more lenient tolerances (added
2026-10-22; user's choice: one panel per relative floor, 10 % (the original), 20 %, 25 % and 50 %).
Tolerance per point and population as net_dtcheck.evaluate, with REL_FLOOR replaced by the panel's floor:
max(largest change of the reference count over the 1/4, 1/2, 3/4 onset shifts, 1 spike, floor x reference count).
Lines: isolated RS, FS and LTS cells, and the noise-free network (NET; a point passes when all three populations
pass). y: points passing, of 16. Knee per line: dt_iinject_scan.find_knee (copied in
plot_rate40_vc2010.py), the dt farthest from the straight line joining the end points (log-dt axis),
applied to the running minimum of the passing count from the smallest dt up (the worst count at any dt <= this
one); on the raw counts it picked single dips and peaks.
No holding current was used in this check: cells start at rest, so all spikes are field-evoked (0 Hz baseline).
No simulation is run; the stored per-dt arrays are re-scored.
Usage: python3 -B plot_dtcheck_lenient.py DTCHECK_DIR OUTDIR   (OUTDIR must not exist)
"""
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FLOORS = (0.10, 0.20, 0.25, 0.50)
MODELS = ('RS', 'FS', 'LTS', 'NET')
LABELS = dict(RS='RS cell', FS='FS cell', LTS='LTS cell', NET='Network (all 3 populations)')
COLORS = dict(RS='#2a78d6', FS='#eb6834', LTS='#1baf7a', NET='#eda100')    # categorical slots 1-4, fixed order
MARKERS = dict(RS='o', FS='s', LTS='^', NET='D')
SCREEN_PX = (1920, 1080)
DPI = 100
SURFACE = '#fcfcfb'
TEXT = '#0b0b0b'
TEXT_2 = '#52514e'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'


def find_knee(dt_values, y):
    """Copy of plot_rate40_vc2010.find_knee (dt_iinject_scan.find_knee)."""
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


def tolerance(d, floor):
    """net_dtcheck.evaluate's tolerance with REL_FLOOR = floor."""
    ref = d['a_n_ref']
    tol = np.maximum(1, np.abs(d['a_n_ref_shift'] - ref[:, None, :]).max(axis=1, initial=0)).astype(float)
    return np.maximum(tol, floor * ref)


def score(dtdir):
    summ = json.load(open(os.path.join(dtdir, 'dtcheck_summary.json')))
    dts = np.array([v for v in summ['dt_values'] if v != summ['dt_ref']])
    n = {f: {m: np.zeros(len(dts), int) for m in MODELS} for f in FLOORS}
    for i, dt in enumerate(dts):
        for m in MODELS:
            d = np.load(os.path.join(dtdir, 'dt%g' % dt, m + '.npz'))
            assert np.allclose(tolerance(d, float(d['rel_floor'])), d['a_tol'])      # reproduces the stored check
            assert (d['a_diff'] == np.abs(d['a_n_dt'] - d['a_n_ref'])).all()
            for f in FLOORS:
                n[f][m][i] = int((d['a_diff'] <= tolerance(d, f)).all(axis=1).sum())
            npts = d['a_ok'].shape[0]
    return summ, dts, n, npts


def plot(dts, n, npts, out_png):
    plt.rcParams.update({'font.size': 13, 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT_2,
                         'xtick.color': TEXT_2, 'ytick.color': TEXT_2, 'text.color': TEXT})
    fig, axes = plt.subplots(2, 2, figsize=(SCREEN_PX[0] / DPI, SCREEN_PX[1] / DPI), dpi=DPI, sharex=True,
                             sharey=True, facecolor=SURFACE)
    knees = {}
    for ax, f in zip(axes.flat, FLOORS):
        ax.set_facecolor(SURFACE)
        ax.grid(True, which='major', color=GRID, lw=0.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        knees[f] = {}
        for j, m in enumerate(MODELS):
            y = n[f][m].astype(float)
            ax.plot(dts, y + (j - 1.5) * 0.08, color=COLORS[m], lw=2, marker=MARKERS[m], ms=8, mec=SURFACE,
                    mew=1.5, zorder=3)
            env = np.minimum.accumulate(y)
            k = find_knee(dts, env)
            knees[f][m] = None if k is None else (float(dts[k]), int(env[k]))
            if k is not None:
                ax.axvline(dts[k], color=COLORS[m], lw=1.3, ls='--', zorder=1)
                ax.plot(dts[k], y[k] + (j - 1.5) * 0.08, marker=MARKERS[m], ms=17, mfc='none', mec=COLORS[m],
                        mew=2.5, zorder=4)
        txt = '\n'.join('%-4s knee: %s' % (m, 'none (%d of %d at every dt)' % (npts, npts) if knees[f][m] is None
                                           else 'dt = %g ms (>= %d of %d at every dt up to it)' % (
                                               knees[f][m][0], knees[f][m][1], npts)) for m in MODELS)
        ax.text(0.02, 0.04, txt, transform=ax.transAxes, fontsize=12, color=TEXT, va='bottom', family='monospace',
                bbox=dict(boxstyle='round,pad=0.4', fc=SURFACE, ec=AXIS))
        ax.set_title('Relative floor %d %%%s' % (round(100 * f), ' (original check)' if f == 0.10 else ''),
                     fontsize=15, loc='left', color=TEXT)
        ax.set_xscale('log')
        ax.set_ylim(-0.5, npts + 0.8)
        ax.set_yticks(range(0, npts + 1, 2))
    for ax in axes[1]:
        ax.set_xlabel('dt (ms)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Points passing (of %d)' % npts)
    handles = [Line2D([], [], color=COLORS[m], lw=2, marker=MARKERS[m], ms=8, mec=SURFACE, label=LABELS[m])
               for m in MODELS]
    handles.append(Line2D([], [], color=TEXT_2, lw=1.3, ls='--', marker='o', ms=14, mfc='none', mec=TEXT_2,
                          label='Knee (ring + dashed line, colour of its line): on the running minimum of the '
                                'count from small dt up,\nthe point farthest from the line joining its end points '
                                '(log-dt axis)'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=12)
    fig.suptitle('VC2010 field-on dt check (protocol A, 36 °C, reference dt 0.03125 µs) with lenient tolerances\n'
                 'No holding current (0 nA): cells start at rest, so baseline firing is 0 Hz and every spike is '
                 'field-evoked', fontsize=15, color=TEXT)
    fig.text(0.5, 0.905, 'Tolerance per point = max(change over 1/4, 1/2, 3/4 onset shifts at the reference dt, '
             '1 spike, floor × reference count).  Lines are offset by ±0.12 vertically so they do not hide '
             'each other.', ha='center', fontsize=11.5, color=TEXT_2)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.87, bottom=0.14, hspace=0.18, wspace=0.05)
    fig.savefig(out_png, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return knees


def main():
    dtdir, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=False)
    summ, dts, n, npts = score(dtdir)
    knees = plot(dts, n, npts, os.path.join(outdir, 'dtcheck_lenient_pass_vs_dt.png'))
    res = dict(source=os.path.abspath(dtdir), dt_ref_ms=summ['dt_ref'], dt_ms=dts.tolist(), floors=FLOORS,
               points_per_model=npts, holding_current_nA=0.0, baseline_rate_Hz=0.0,
               net_rule='a point passes when all three populations pass',
               passing={'%g' % f: {m: n[f][m].tolist() for m in MODELS} for f in FLOORS},
               knee_dt_ms={'%g' % f: {m: None if v is None else v[0] for m, v in knees[f].items()} for f in FLOORS},
               knee_min_passing={'%g' % f: {m: None if v is None else v[1] for m, v in knees[f].items()}
                                 for f in FLOORS},
               knee_method='find_knee (dt_iinject_scan: farthest from the end-point chord, log-dt axis) '
                           'on the running minimum of the passing count from the smallest dt up')
    with open(os.path.join(outdir, 'dtcheck_lenient.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print('dt (ms):', ' '.join('%g' % v for v in dts))
    for f in FLOORS:
        for m in MODELS:
            print('floor %.2f %-3s knee %-8s %s' % (f, m, knees[f][m], ' '.join('%2d' % v for v in n[f][m])))


if __name__ == '__main__':
    main()
