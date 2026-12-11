#!/usr/bin/env python3
"""Figures of the VC2010 40 Hz scan (rate40_vc2010.py), added 2026-10-18: lowest current that passes
against dt, as TI_pyramidal's lowest_iinject_indefinite_vs_dt_dtcheck figure (dt_iinject_indefinite.
plot_lowest_current, with dt_iinject_scan.find_knee and highlight_dtcheck; copied here with their
colours, labels changed for 40 Hz and for VC2010). One figure per kind of search found in the scan folders
(iso: TI's repeat test; iso_rate: isolated RS, rate only (rate40_rate); net: network, mean RS rate).
Green ring and green dt label: the dt passes the field-on dt check (dtcheck_summary.json status 'pass').
Usage: python3 -B plot_rate40_vc2010.py SCAN_DIR [SCAN_DIR ...] DTCHECK_DIR OUTDIR
       (OUTDIR is created; must not exist)
"""
import json
import os
import sys
import textwrap

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter

SCREEN_PX = (1920, 1080)
DPI = 100
SURFACE = '#fcfcfb'
TEXT = '#0b0b0b'
TEXT_2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SERIES = '#2a78d6'
SERIES_LIGHT = '#86b6ef'
KNEE = '#eb6834'
PASS_COLOR = '#2e9e5b'


def find_knee(dt_values, i_lowest):
    """Copy of dt_iinject_scan.find_knee: the measured point farthest from the straight line
    joining the first and last valid points, both axes (log10 dt, i) scaled to 0-1."""
    idx = np.flatnonzero(np.isfinite(i_lowest))
    if idx.size < 3:
        return None
    x = np.log10(dt_values[idx])
    y = i_lowest[idx]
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


def highlight_dtcheck(ax, dt_values, i_pass, status):
    """Copy of dt_iinject_scan.highlight_dtcheck."""
    passed = np.array([s == 'pass' for s in status])
    pts = passed & np.isfinite(i_pass)
    if pts.any():
        ax.plot(dt_values[pts], i_pass[pts], ls='none', marker='o', ms=28, mfc='none', mec=PASS_COLOR,
                mew=3.5, zorder=5)
    for label, p in zip(ax.get_xticklabels(), passed):
        if p:
            label.set_color(PASS_COLOR)
            label.set_fontweight('bold')
    return [Line2D([], [], ls='none', marker='o', ms=24, mfc='none', mec=PASS_COLOR, mew=3.5,
                   label='Passes the field-on dt check within tolerance (10% floor); dt label in green')]


def plot_lowest_current(dt_values, i_pass, i_fail, title, ylabel, pass_label, subtitle, knee=None,
                        out_png=None, out_pdf=None, status=None):
    """dt_iinject_indefinite.plot_lowest_current with the title, y label and legend text as
    arguments."""
    rc_ = {'font.size': 16, 'axes.titlesize': 16, 'axes.labelsize': 20,
           'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 16,
           'figure.titlesize': 24, 'text.color': TEXT, 'axes.labelcolor': TEXT,
           'xtick.color': AXIS, 'ytick.color': AXIS,
           'xtick.labelcolor': TEXT_2, 'ytick.labelcolor': TEXT_2}
    with plt.rc_context(rc_):
        fig = plt.figure(figsize=(SCREEN_PX[0] / DPI, SCREEN_PX[1] / DPI), dpi=DPI, layout='constrained')
        fig.patch.set_facecolor(SURFACE)
        ax = fig.add_subplot()
        ax.set_facecolor(SURFACE)
        ok = np.isfinite(i_pass)
        br = ok & np.isfinite(i_fail)
        if br.any():
            ax.errorbar(dt_values[br], i_pass[br], yerr=[i_pass[br] - i_fail[br], np.zeros(br.sum())],
                        fmt='none', ecolor=SERIES_LIGHT, elinewidth=3, capsize=8, capthick=2, zorder=2)
        ax.plot(dt_values[ok], i_pass[ok], '-o', color=SERIES, lw=2, ms=10, mec=SURFACE, mew=2, zorder=3)
        handles = [
            Line2D([], [], color=SERIES, lw=2, marker='o', ms=10, mec=SURFACE, mew=2, label=pass_label),
            Line2D([], [], color=SERIES_LIGHT, lw=3,
                   label='Bar down to the highest lower i_inject that did not pass (the true value lies on the bar)'),
        ]
        ax.set_xscale('log')
        ax.set_xlim(dt_values.min() / 1.25, dt_values.max() * 1.25)
        ax.set_xticks(dt_values)
        ax.set_xticklabels([f'{d:g}' for d in dt_values], rotation=45, ha='right', rotation_mode='anchor')
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        if knee is not None:
            dk, ik = dt_values[knee], i_pass[knee]
            ax.axvline(dk, color=KNEE, lw=1.5, ls='--', zorder=1)
            ax.axhline(ik, color=KNEE, lw=1.5, ls='--', zorder=1)
            ax.plot(dk, ik, marker='D', ms=22, color=KNEE, mec=SURFACE, mew=2, ls='none', zorder=4)
            ax.get_ylim()
            to_axes = ax.transAxes.inverted().transform
            kx, ky = to_axes(ax.transData.transform((dk, ik)))
            px, py = to_axes(ax.transData.transform(np.column_stack([dt_values[ok], i_pass[ok]]))).T
            best = None
            for fit in (True, False):          # 2026-10-18: first only quadrants where the note fits in the axes
                for sx in (-1, 1):
                    for sy in (1, -1):
                        rx, ry = (kx if sx < 0 else 1 - kx), (1 - ky if sy > 0 else ky)
                        if fit and (rx < 0.2 or ry < 0.3):
                            continue
                        n_pts = int(np.sum((np.sign(px - kx) == sx) & (np.sign(py - ky) == sy)))
                        room = rx * ry
                        if best is None or (n_pts, -room) < best[0]:
                            best = ((n_pts, -room), sx, sy)
                if best is not None:
                    break
            _, sx, sy = best
            ax.annotate(f'Knee\ndt = {dk:g} ms\ni_inject = {ik:.4f} nA', xy=(dk, ik), textcoords='offset points',
                        xytext=(50 * sx, 70 * sy), ha='left' if sx > 0 else 'right',
                        va='bottom' if sy > 0 else 'top', multialignment='left', fontsize=20, color=TEXT,
                        zorder=5, bbox=dict(boxstyle='round,pad=0.5', fc=SURFACE, ec=GRID),
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=1.5))
            handles.append(Line2D([], [], color=KNEE, lw=1.5, ls='--', marker='D', ms=16, mec=SURFACE, mew=2,
                                  label='Knee: point farthest from the line joining the end points (log-dt axis)'))
        if status is not None:
            handles += highlight_dtcheck(ax, dt_values, i_pass, status)
        ax.grid(True, which='major', color=GRID, lw=1, ls='-')
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(AXIS)
        ax.set_xlabel('Time step dt (ms)')
        ax.set_ylabel(ylabel)
        fig.suptitle(title, x=0.01, ha='left')
        ax.set_title(subtitle, loc='left', color=TEXT_2, pad=14)
        ax.legend(handles=handles, loc='best', frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=1.0)
        if out_png:
            fig.savefig(out_png, format='png', dpi=DPI, facecolor=SURFACE)
        if out_pdf:
            fig.savefig(out_pdf, format='pdf', facecolor=SURFACE)
        plt.close(fig)


def main(scan_dirs, dtcheck_dir, outdir):
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir)
    D = json.load(open(os.path.join(dtcheck_dir, 'dtcheck_summary.json')))
    dstat = {round(r['dt'], 12): r['status'] for r in D['results']}
    found = {}                                     # kind -> (scan dir, its summary)
    for d in scan_dirs:
        S_d = json.load(open(os.path.join(d, 'summary.json')))
        for k in sorted({s['kind'] for s in S_d['searches']}):
            if k in found:
                raise SystemExit('kind %s is in both %s and %s' % (k, found[k][0], d))
            found[k] = (d, S_d)
    summary = {}
    for kind in ('iso', 'iso_rate', 'net'):
        if kind not in found:
            continue
        scan_dir, S = found[kind]
        n_runs = sum(1 for line in open(os.path.join(scan_dir, 'runs.jsonl')) if json.loads(line)['kind'] == kind)
        ss = sorted([s for s in S['searches'] if s['kind'] == kind], key=lambda s: s['dt'])
        dts = np.array([s['dt'] for s in ss])
        ip = np.array([s['final']['lowest_passing'] if s['final'] and 'highest_failing_below' in s['final']
                       else np.nan for s in ss], float)
        il = np.array([s['final']['highest_failing_below'] if s['final'] and 'highest_failing_below' in s['final']
                       else np.nan for s in ss], float)
        status = [dstat.get(round(d, 12), 'missing') for d in dts]
        status = ['fail' if s == 'reference' else s for s in status]
        knee = find_knee(dts, ip)
        notes = ['%g: %s' % (s['dt'], s['final']['note']) for s in ss if s['final'] and 'note' in s['final']]
        unfinished = ['%g' % s['dt'] for s in ss if not s['final']]
        n_ring = sum(1 for s in status if s == 'pass')
        common = ('VC2010 port (ModelDB 141273), %g degC, no TI field; clamp at soma(0.5) on from t = 0; spikes at '
                  'soma(1) crossing 0 mV.  Coarse grid %s nA, then the bracket cut into 12 parts per round to %g nA.'
                  % (S['celsius']['NET' if kind == 'net' else 'RS'], ', '.join('%g' % c for c in S['coarse']),
                     S['i_tol']))
        if kind == 'iso_rate':
            title = 'Isolated RS cell: lowest current for firing at ≥ 40 spikes/s, by integration time step'
            ylabel = 'Lowest i_inject for ≥ 40 spikes/s (nA)'
            pass_label = 'Lowest i_inject tested that passed (whole-cycle rate over the last 5 s ≥ 40 spikes/s)'
            crit = ('Each (dt, i_inject): settle 0.5 s, run 20 s; pass if the whole-cycle rate over the last 5 s, '
                    '(spikes − 1) / (last − first spike), is ≥ 40 Hz.\nNo repeat test (user\'s choice, 2026-10-18): '
                    'TI_pyramidal\'s state-repeat test leaves most currents of this cell unsettled although they fire '
                    'steadily.')
        elif kind == 'iso':
            title = 'Isolated RS cell: lowest current for indefinite firing at ≥ 40 spikes/s, by integration time step'
            ylabel = 'Lowest i_inject for indefinite ≥ 40 spikes/s (nA)'
            pass_label = 'Lowest i_inject tested that passed (indefinite firing, ≥ 40 spikes/s)'
            crit = ('Each (dt, i_inject): settle 0.5 s, run 20 s, and while still firing but not yet repeating, 5 s more '
                    'at a time up to 120 s (TI_pyramidal rate40 / burnin).\nPass if the full model state '
                    'repeats from spike to spike (cycle ≤ 8 spikes; last 10 spikes and across the last 5 s; tolerance '
                    '4 × interpolation error) and the whole-cycle rate over the last 5 s is ≥ 40 Hz.')
        else:
            title = ('Network (36 RS cells, noise-free, no drive): lowest current for a mean RS rate ≥ 40 spikes/s, '
                     'by time step')
            ylabel = 'Lowest i_inject (every RS cell) for mean RS ≥ 40 spikes/s (nA)'
            pass_label = 'Lowest i_inject tested that passed (mean rate of the 36 RS cells ≥ 40 spikes/s)'
            crit = ('Each (dt, i_inject), the same current in all 36 RS cells: settle 0.5 s, run 20 s; pass if the mean RS '
                    'rate over the last 5 s is ≥ 40 Hz.\nNo repeat test: the network fires irregularly (user\'s '
                    'choice, 2026-10-17).')
        ring = ('Green ring and dt label: the dt passes the field-on dt check (%s, protocol A: 16 points in each of RS, '
                'FS, LTS and the network, against a %g µs reference; within max(onset-shift spread, 1 spike, 10%% of '
                'the count)).' % (os.path.basename(os.path.normpath(dtcheck_dir)), D['dt_ref'] * 1e3)
                + (' No dt passes, so no point is ringed.' if n_ring == 0 else ''))
        sub = '\n'.join(textwrap.fill(line, 150) for line in '\n'.join([crit, common, ring]
                        + (['No bracket at dt = ' + '; '.join(notes)] if notes else [])
                        + (['Not finished at dt = ' + ', '.join(unfinished) + ' ms'] if unfinished else [])
                        + ['Scan %s: %s, %d runs.' % (os.path.basename(os.path.normpath(scan_dir)),
                                                       'complete' if S['complete'] else 'NOT complete', n_runs)]
                                                      ).split('\n'))
        base = os.path.join(outdir, 'lowest_iinject_40Hz_vs_dt_%s' % kind)
        plot_lowest_current(dts, ip, il, title, ylabel, pass_label, sub, knee=knee, out_png=base + '.png',
                            out_pdf=base + '.pdf', status=status)
        summary[kind] = dict(dt=dts.tolist(), lowest_passing=ip.tolist(), highest_failing_below=il.tolist(),
                             knee=None if knee is None else dict(dt=float(dts[knee]), i=float(ip[knee])),
                             dtcheck_status=status, notes=notes, unfinished=unfinished)
        print(kind, 'knee', summary[kind]['knee'], '| rings', n_ring, '| notes', notes, flush=True)
    with open(os.path.join(outdir, 'figure_data.json'), 'x') as fh:
        json.dump(summary, fh, indent=1)


if __name__ == '__main__':
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(sys.argv[1:-2], sys.argv[-2], sys.argv[-1])
