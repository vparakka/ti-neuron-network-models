"""
Generated on 2026-10-04 from an earlier version of this scan (not included in this repository).
Changes from that version, marked "2026-10-04" in the code:
  - Model: cell and simulator, with the tuned conductances (TUNED in
    conductances.py). Spikes are counted by the package's somatic detector (soma, -10 mV,
    2 ms refractory) instead of -20 mV at the AIS.
  - Validation: validate.run_all (Hay et al. 2011 Table 1) at the package's DT, 0.005 ms.
  - Current grid 0.00-2.50 nA (51 values), as in the 2026-09-24 rerun: this model fires at much lower
    currents than the original (I_ref 0.38 nA).
  - Output: a new timestamped folder in repo/runs/results_dt_iinject/.
  - With --dtcheck <folder> (written by experiments/methods_dt_threshold/dtcheck_all.py), the plots
    highlight the dt values that pass the field-on dt check (dtcheck: spike counts in strong TI
    fields against a 0.25 us reference, within tolerance with the 10% relative floor): a green ring around
    the plotted point and a green, bold dt label. The final figure waits for that run to finish (up to
    DTCHECK_WAIT_H hours).
The original description follows.

dt × i_inject scan: lowest somatic current that gives sustained firing at
>= 2 spikes/s at each integration time step dt, with the knee of that curve
highlighted.

Protocol for one (dt, i_inject) pair, as in run_grid._run_single_with_current
but with dt varied and no TI field (E_field = 0, so vext = 0):
    settle 0.5 s with i_inject, then run 5.0 s with i_inject
    rate = compute_firing_rate(spike_times, duration=5.0)   (drops t <= 0.1 s)
    pass if rate >= 2.0 Hz AND the last spike is in the final 1.0 s of the run
Near threshold the cell can fire a ~25 Hz train that stops after a few
hundred ms; the last-spike condition keeps such a train from counting.

Stage 1 runs a dt × i_inject grid. Stage 2 bisects, for each dt, between the
last failing and the first passing grid current until the bracket is I_TOL
wide. The reported value is the lowest current actually tested that passed
(no interpolation).

The plot is redrawn to live_plot.png after every batch of finished runs and
opened in VS Code. At the end the knee is marked and the figure is also saved
as a PDF whose page matches a 1920×1080 screen. Everything is written to a new
timestamped folder; no existing file is written.
"""
import sys
import os
import atexit
import shutil
import tempfile

# Keep caches out of the project: no .pyc files in __pycache__, and numba's
# cache=True files go to a temporary folder removed at exit. This must run
# before channels/simulator/stimulation import numba.
sys.dont_write_bytecode = True
_NUMBA_CACHE_DIR = tempfile.mkdtemp(prefix='dt_iinject_numba_')
os.environ['NUMBA_CACHE_DIR'] = _NUMBA_CACHE_DIR
atexit.register(shutil.rmtree, _NUMBA_CACHE_DIR, ignore_errors=True)

import time
import json   # 2026-10-04
import heapq
import datetime
import subprocess
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 2026-10-04: the 2026-10-02 model package
from cell import build_cell, init_state
from simulator import (run_simulation, DT, SPIKE_BUFFER as SIM_SPIKE_BUFFER, DETECT_COMP,
                                  V_THRESH as DETECT_V, REFRACTORY)
from analysis import compute_firing_rate
from validate import run_all as validate_all


DT_VALUES = np.array([0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.0025, 0.003,
                      0.004, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04,
                      0.05, 0.075, 0.1])                 # ms
I_GRID = np.round(np.arange(0.00, 2.50 + 1e-9, 0.05), 4)  # nA (51 values; 2026-10-04: from 0.00)
I_TOL = 1e-4          # nA, final bracket width
RATE_TARGET = 2.0     # Hz
SETTLE = 0.5          # s, settle with i_inject before measuring
RUN = 5.0             # s, measured run
SUSTAIN = 1.0         # s, last spike must fall in the final SUSTAIN s of the run
F1 = 1000.0           # Hz; has no effect with E_field = 0
N_WORKERS = 10
SPIKE_BUFFER = SIM_SPIKE_BUFFER   # 2026-10-04: simulator.simulate raises when it is full
SCREEN_PX = (1920, 1080)
DPI = 100

# Colours: dataviz reference palette, light surface
SURFACE = '#fcfcfb'
TEXT = '#0b0b0b'
TEXT_2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SERIES = '#2a78d6'
SERIES_LIGHT = '#86b6ef'
KNEE = '#eb6834'

# 2026-10-04: model note for the plot subtitles, output folder, and the field-on dt check highlight
MODEL_TEXT = (f"Model: 2026-10-02 package (Hay 2011 retune, tuned); spikes counted at the soma "
              f"(comp {DETECT_COMP}, {DETECT_V:g} mV, {REFRACTORY:g} ms refractory).")
RESULTS_DIR = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs'), 'results_dt_iinject')   # repo/runs/results_dt_iinject/
DTCHECK_SUMMARY = 'dtcheck_summary.json'
DTCHECK_WAIT_H = 12.0   # h; the final figure waits at most this long for the dt-check run to finish
PASS_COLOR = '#2e9e5b'  # ring and dt label of the dt values that pass the field-on dt check
DTCHECK_WORDS = {       # status in dtcheck_summary.json: words for the printout
    'pass': 'passed', 'fail': 'failed',
    'no burn-in': 'not run (no indefinite firing at the check current, so no burn-in)',
    'error': 'not run (error, see the dt-check log)', 'missing': 'no result',
}

# Per-dt search status
GRID_RUNNING, BISECTING, DONE, ALL_PASS, NONE_PASS = range(5)


def _run_single(args):
    """Worker: (rate in Hz, last spike time in s, spike count) for one
    (dt, i_inject) pair with no field."""
    dt, i_inject, settle, run = args
    cell = build_cell()
    state = init_state(cell)

    # Settle with baseline current (no field)
    settle_res = run_simulation(cell, f1=F1, f2=F1, E_field=0.0,
                                orientation='parallel', duration=settle,
                                dt=dt, rec_every=0, state=state,
                                i_inject=i_inject, inject_comp=0)

    # Measured run with baseline current (no field)
    result = run_simulation(cell, f1=F1, f2=F1, E_field=0.0,
                            orientation='parallel', duration=run,
                            dt=dt, rec_every=0,
                            state=settle_res['final_state'],
                            i_inject=i_inject, inject_comp=0)

    st = result['spike_times']
    t_last = float(st[-1]) if len(st) else np.nan
    return compute_firing_rate(st, duration=run), t_last, len(st)


def passes(rate, t_last, rate_target=RATE_TARGET, run=RUN, sustain=SUSTAIN):
    """Rate at or above target, and still firing in the final `sustain` s."""
    return bool(rate >= rate_target and t_last > run - sustain)


def summarize(n_dt, records):
    """Per dt, from all runs so far: the lowest current that passed and the
    highest lower current that did not (NaN where there is none)."""
    i_pass = np.full(n_dt, np.nan)
    i_fail = np.full(n_dt, np.nan)
    for k in range(n_dt):
        runs = [(r[1], r[5]) for r in records if r[0] == k]
        passed = [i for i, ok in runs if ok]
        if passed:
            i_pass[k] = min(passed)
            failed = [i for i, ok in runs if not ok and i < i_pass[k]]
            if failed:
                i_fail[k] = max(failed)
    return i_pass, i_fail


def find_knee(dt_values, i_lowest):
    """Index of the knee of i_lowest vs log10(dt), or None.

    Both axes are scaled to 0-1 and the knee is the measured point farthest
    from the straight line joining the first and last valid points (the idea
    behind the Kneedle method). Only measured points are candidates.
    """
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


def protocol_text(i_grid=I_GRID, i_tol=I_TOL, settle=SETTLE, run=RUN,
                  rate_target=RATE_TARGET, sustain=SUSTAIN):
    """Two-line description of the protocol for the plot subtitle."""
    step = np.max(np.diff(i_grid)) if len(i_grid) > 1 else 0.0
    return (f"No TI field.  Each (dt, i_inject): settle {settle:g} s, then run {run:g} s.  "
            f"Pass if rate (spikes after 0.1 s ÷ {run - 0.1:g} s) ≥ {rate_target:g} Hz "
            f"and the last spike is after {run - sustain:g} s (sustained firing).\n"
            f"Grid {i_grid[0]:.2f}–{i_grid[-1]:.2f} nA in {step:g} nA steps, "
            f"then bisection to {i_tol:g} nA.\n" + MODEL_TEXT)   # 2026-10-04: model line


def unbracketed_text(dt_values, status):
    """Line naming the dt values the grid did not bracket, or ''."""
    parts = []
    for code, what in ((NONE_PASS, 'no grid current passed'),
                       (ALL_PASS, 'the lowest grid current already passed')):
        dts = [f'{d:g}' for d, s in zip(dt_values, status) if s == code]
        if dts:
            parts.append(f"{what} (not plotted): dt = {', '.join(dts)} ms")
    return '; '.join(parts)


def load_dtcheck(folder, dt_values, wait_h=0.0):
    """2026-10-04: per-dt status of the field-on dt check from <folder>/dtcheck_summary.json (written by
    experiments/methods_dt_threshold/dtcheck_all.py), or None if folder is None. With wait_h > 0,
    waits (checking every 60 s) until the summary says the run is complete, at most wait_h hours, then uses
    what is there. Returns dict(status=list per dt, text=subtitle lines, i_inject, complete)."""
    if folder is None:
        return None
    path = os.path.join(folder, DTCHECK_SUMMARY)
    t_end = time.time() + wait_h * 3600.0
    announced = False
    while True:
        summ = None
        if os.path.exists(path):
            with open(path, encoding='utf-8') as fh:
                summ = json.load(fh)
        if (summ is not None and summ.get('complete')) or time.time() >= t_end:
            break
        if not announced:
            print(f"  Waiting for the field-on dt check to finish ({path}), at most {wait_h:g} h...",
                  flush=True)
            announced = True
        time.sleep(60)
    status = ['missing'] * len(dt_values)
    if summ is None:
        return dict(status=status, text=f"Field-on dt check: no summary in {folder}", i_inject=np.nan,
                    complete=False)
    for r in summ['results']:
        k = np.flatnonzero(np.isclose(dt_values, r['dt']))
        if k.size:
            status[k[0]] = r['status'] if r['status'] in DTCHECK_WORDS else 'missing'
    lines = list(summ['description'])
    not_run = [f'{d:g}' for d, s in zip(dt_values, status) if s not in ('pass', 'fail')]
    if not_run:   # not highlighted, like a failed dt, so name them
        lines.append(f"High-field dt test not run or no result at dt = {', '.join(not_run)} ms"
                     + ('' if summ.get('complete') else ' (dt-check run not finished)') + '.')
    return dict(status=status, text='\n'.join(lines), i_inject=summ['i_inject'],
                complete=bool(summ.get('complete')))


def final_dtcheck(dtcheck_dir, dt_values, outdir):
    """2026-10-04: the field-on dt check per dt for the final figure. Waits for the dt-check run to finish
    (at most DTCHECK_WAIT_H), prints the dt values per status, and copies the summary into outdir."""
    dtcheck = load_dtcheck(dtcheck_dir, dt_values, wait_h=DTCHECK_WAIT_H)
    if dtcheck is None:
        return None
    for st, words in DTCHECK_WORDS.items():
        dts = [f'{d:g}' for d, s in zip(dt_values, dtcheck['status']) if s == st]
        if dts:
            print(f"  Field-on dt check {words}: dt = {', '.join(dts)} ms")
    src = os.path.join(dtcheck_dir, DTCHECK_SUMMARY)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(outdir, DTCHECK_SUMMARY))
        print(f"  Copied {src} into {outdir}/")
    return dtcheck


def highlight_dtcheck(ax, dt_values, i_pass, dtcheck):
    """2026-10-04: a green ring around each plotted point whose dt passes the field-on dt check, and a
    green, bold label for each such dt on the x axis (also where no point is plotted). Returns the legend
    handle."""
    passed = np.array([s == 'pass' for s in dtcheck['status']])
    pts = passed & np.isfinite(i_pass)
    if pts.any():
        ax.plot(dt_values[pts], i_pass[pts], ls='none', marker='o', ms=28, mfc='none', mec=PASS_COLOR,
                mew=3.5, zorder=5)
    for label, p in zip(ax.get_xticklabels(), passed):
        if p:
            label.set_color(PASS_COLOR)
            label.set_fontweight('bold')
    return [Line2D([], [], ls='none', marker='o', ms=24, mfc='none', mec=PASS_COLOR, mew=3.5,
                   label='Passes the high-field dt test within tolerance (10% floor); dt label in green')]


def plot_lowest_current(dt_values, i_pass, i_fail, subtitle, knee=None,
                        out_png=None, out_pdf=None, y_default=None,
                        rate_target=RATE_TARGET, dtcheck=None):
    """Lowest passing i_inject vs dt, with a bar down to the highest lower
    current that did not pass. The figure is SCREEN_PX pixels at DPI, so the
    PNG is exactly that size and the PDF page has the same 16:9 shape. The
    PNG is written to a temporary file first and then renamed over the old
    one."""
    rc = {'font.size': 16, 'axes.titlesize': 16, 'axes.labelsize': 20,
          'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 16,
          'figure.titlesize': 24, 'text.color': TEXT, 'axes.labelcolor': TEXT,
          'xtick.color': AXIS, 'ytick.color': AXIS,
          'xtick.labelcolor': TEXT_2, 'ytick.labelcolor': TEXT_2}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(SCREEN_PX[0] / DPI, SCREEN_PX[1] / DPI),
                         dpi=DPI, layout='constrained')
        fig.patch.set_facecolor(SURFACE)
        ax = fig.add_subplot()
        ax.set_facecolor(SURFACE)

        ok = np.isfinite(i_pass)
        br = ok & np.isfinite(i_fail)
        if br.any():
            ax.errorbar(dt_values[br], i_pass[br],
                        yerr=[i_pass[br] - i_fail[br], np.zeros(br.sum())],
                        fmt='none', ecolor=SERIES_LIGHT, elinewidth=3,
                        capsize=8, capthick=2, zorder=2)
        ax.plot(dt_values[ok], i_pass[ok], '-o', color=SERIES, lw=2, ms=10,
                mec=SURFACE, mew=2, zorder=3)

        handles = [
            Line2D([], [], color=SERIES, lw=2, marker='o', ms=10, mec=SURFACE,
                   mew=2, label=f'Lowest i_inject tested that passed '
                                f'(sustained firing, ≥ {rate_target:g} spikes/s)'),
            Line2D([], [], color=SERIES_LIGHT, lw=3,
                   label='Bar down to the highest lower i_inject that did not pass '
                         '(the true value lies on the bar)'),
        ]

        ax.set_xscale('log')
        ax.set_xlim(dt_values.min() / 1.25, dt_values.max() * 1.25)
        ax.set_xticks(dt_values)
        ax.set_xticklabels([f'{d:g}' for d in dt_values], rotation=45,
                           ha='right', rotation_mode='anchor')
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        if not ok.any() and y_default is not None:
            ax.set_ylim(*y_default)

        if knee is not None:
            dk, ik = dt_values[knee], i_pass[knee]
            ax.axvline(dk, color=KNEE, lw=1.5, ls='--', zorder=1)
            ax.axhline(ik, color=KNEE, lw=1.5, ls='--', zorder=1)
            ax.plot(dk, ik, marker='D', ms=22, color=KNEE, mec=SURFACE, mew=2,
                    ls='none', zorder=4)
            # Put the note in the quadrant around the knee with the fewest
            # data points (ties: the quadrant with more room), so it covers no data
            ax.get_ylim()  # apply pending autoscale before using transData
            to_axes = ax.transAxes.inverted().transform
            kx, ky = to_axes(ax.transData.transform((dk, ik)))
            px, py = to_axes(ax.transData.transform(
                np.column_stack([dt_values[ok], i_pass[ok]]))).T
            best = None
            for sx in (-1, 1):
                for sy in (1, -1):
                    n_pts = int(np.sum((np.sign(px - kx) == sx) & (np.sign(py - ky) == sy)))
                    room = (kx if sx < 0 else 1 - kx) * (1 - ky if sy > 0 else ky)
                    if best is None or (n_pts, -room) < best[0]:
                        best = ((n_pts, -room), sx, sy)
            _, sx, sy = best
            ax.annotate(f'Knee\ndt = {dk:g} ms\ni_inject = {ik:.4f} nA',
                        xy=(dk, ik), textcoords='offset points',
                        xytext=(50 * sx, 70 * sy),
                        ha='left' if sx > 0 else 'right',
                        va='bottom' if sy > 0 else 'top', multialignment='left',
                        fontsize=20, color=TEXT, zorder=5,
                        bbox=dict(boxstyle='round,pad=0.5', fc=SURFACE, ec=GRID),
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=1.5))
            handles.append(Line2D([], [], color=KNEE, lw=1.5, ls='--', marker='D',
                                  ms=16, mec=SURFACE, mew=2,
                                  label='Knee: point farthest from the line joining the '
                                        'end points (log-dt axis)'))

        if dtcheck is not None:   # 2026-10-04: highlight the dt values that pass the dt check
            handles += highlight_dtcheck(ax, dt_values, i_pass, dtcheck)

        ax.grid(True, which='major', color=GRID, lw=1, ls='-')
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(AXIS)

        ax.set_xlabel('Time step dt (ms)')
        ax.set_ylabel(f'Lowest i_inject for sustained ≥ {rate_target:g} spikes/s (nA)')
        fig.suptitle(f'Lowest somatic current for sustained firing at ≥ {rate_target:g} '
                     f'spikes/s, by integration time step', x=0.01, ha='left')
        ax.set_title(subtitle, loc='left', color=TEXT_2, pad=14)
        ax.legend(handles=handles, loc='best', frameon=True, facecolor=SURFACE,
                  edgecolor=GRID, framealpha=1.0)

        if out_png:
            tmp = os.path.join(os.path.dirname(out_png),
                               '.' + os.path.basename(out_png) + '.tmp')
            fig.savefig(tmp, format='png', dpi=DPI, facecolor=SURFACE)
            os.replace(tmp, out_png)
        if out_pdf:
            fig.savefig(out_pdf, format='pdf', facecolor=SURFACE)
        plt.close(fig)


def open_in_vscode(path):
    """Open a file in the VS Code window this process runs under, if any."""
    code = shutil.which('code')
    if code is None or not os.environ.get('VSCODE_IPC_HOOK_CLI'):
        print(f"  VS Code command-line tool not available; open this file to watch: {path}")
        return False
    try:
        subprocess.run([code, '--reuse-window', path], check=True, timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError) as err:
        print(f"  Could not open in VS Code ({err}); open this file to watch: {path}")
        return False
    print(f"  Opened in VS Code: {path}")
    return True


def run_scan(dt_values=DT_VALUES, i_grid=I_GRID, outdir='.', live_png=None,
             i_tol=I_TOL, rate_target=RATE_TARGET, settle=SETTLE, run=RUN,
             sustain=SUSTAIN, n_workers=N_WORKERS, dtcheck_dir=None):
    """Grid over dt × i_inject, then per-dt bisection to i_tol.

    The parent process hands out runs to a forked worker pool, keeping
    2 × n_workers in flight. Bisection runs go ahead of remaining grid runs,
    and smaller (slower) dt go first. live_png is redrawn after every batch
    of finished runs.

    Returns dict with the lowest passing current per dt (NaN if the grid did
    not bracket it), the highest non-passing current below it, per-dt
    status, the grid results and every run as a record.
    """
    dt_values = np.asarray(dt_values, dtype=float)
    i_grid = np.asarray(i_grid, dtype=float)
    n_dt, n_i = len(dt_values), len(i_grid)
    tol = i_tol * (1 + 1e-9)    # absorbs rounding in grid differences and halving

    def n_steps(gap):
        return int(np.ceil(np.log2(gap / tol))) if gap > tol else 0

    max_gap = np.max(np.diff(i_grid)) if n_i > 1 else 0.0
    steps_max = n_steps(max_gap)

    grid_rates = np.full((n_dt, n_i), np.nan)
    grid_t_last = np.full((n_dt, n_i), np.nan)
    grid_pass = np.zeros((n_dt, n_i), dtype=bool)
    grid_left = np.full(n_dt, n_i)
    lo = np.full(n_dt, np.nan)
    hi = np.full(n_dt, np.nan)
    status = np.full(n_dt, GRID_RUNNING)
    bisect_total = np.full(n_dt, steps_max)
    # (dt index, i_inject, rate, last spike time, spike count, passed,
    #  stage: 0 = grid, 1 = bisection)
    records = []
    heap = []
    seq = [0]
    subtitle = protocol_text(i_grid, i_tol, settle, run, rate_target, sustain)
    t0 = time.time()

    def push(stage, k, j, i):
        heapq.heappush(heap, (1 - stage, dt_values[k], i, seq[0], (k, j, i, stage)))
        seq[0] += 1

    def start_bisection(k):
        passed = grid_pass[k]
        dt = dt_values[k]
        if not passed.any():
            status[k], bisect_total[k] = NONE_PASS, 0
            print(f"  WARNING dt = {dt:g} ms: no grid current up to {i_grid[-1]:g} nA "
                  f"passed; recorded as NaN", flush=True)
            return
        if passed[0]:
            status[k], bisect_total[k] = ALL_PASS, 0
            print(f"  WARNING dt = {dt:g} ms: the lowest grid current {i_grid[0]:g} nA "
                  f"already passed; recorded as NaN", flush=True)
            return
        j = int(np.argmax(passed))
        if not passed[j:].all():
            bad = ', '.join(f'{i:g}' for i in i_grid[j:][~passed[j:]])
            print(f"  NOTE dt = {dt:g} ms: grid currents above {i_grid[j]:g} nA that did "
                  f"not pass: {bad} nA (not monotonic in i_inject)", flush=True)
        lo[k], hi[k] = i_grid[j - 1], i_grid[j]
        gap = hi[k] - lo[k]
        bisect_total[k] = n_steps(gap)
        if gap > tol:
            status[k] = BISECTING
            push(1, k, -1, 0.5 * (lo[k] + hi[k]))
        else:
            finish(k)

    def finish(k):
        status[k] = DONE
        print(f"  dt = {dt_values[k]:g} ms done: lowest passing {hi[k]:.4f} nA, "
              f"highest non-passing below it {lo[k]:.4f} nA", flush=True)

    def status_text():
        n_grid = n_dt * n_i
        n_grid_done = n_grid - int(grid_left.sum())
        n_bis_done = sum(1 for r in records if r[6] == 1)
        n_bis_total = int(bisect_total.sum())
        upto = '≤' if (status == GRID_RUNNING).any() else ''
        n_finished = int(np.sum(status >= DONE))
        return (f"Grid runs {n_grid_done}/{n_grid} · refinement runs {n_bis_done}/{upto}{n_bis_total}"
                f" · {n_finished}/{n_dt} dt finished · elapsed {(time.time() - t0) / 60:.1f} min")

    def redraw():
        if live_png:
            i_pass, i_fail = summarize(n_dt, records)
            # Unbracketed dt are shown only as a note, as in the final plot
            i_pass[status >= ALL_PASS] = np.nan
            text = subtitle + '\n' + status_text()
            missing = unbracketed_text(dt_values, status)
            if missing:
                text += '\n' + missing
            plot_lowest_current(dt_values, i_pass, i_fail, text, out_png=live_png,
                                y_default=(i_grid[0], i_grid[-1]),
                                rate_target=rate_target,
                                dtcheck=load_dtcheck(dtcheck_dir, dt_values))   # 2026-10-04

    def save(name):
        path = os.path.join(outdir, name)
        rec = np.array(records, dtype=float).reshape(-1, 7)
        np.savez(path, dt_values=dt_values, i_grid=i_grid, grid_rates=grid_rates,
                 grid_t_last=grid_t_last, grid_pass=grid_pass,
                 i_lowest=np.where(status == DONE, hi, np.nan),
                 i_below=np.where(status == DONE, lo, np.nan), status=status,
                 rec_dt_index=rec[:, 0].astype(int), rec_i=rec[:, 1],
                 rec_rate=rec[:, 2], rec_t_last=rec[:, 3],
                 rec_n_spikes=rec[:, 4].astype(int), rec_pass=rec[:, 5].astype(bool),
                 rec_stage=rec[:, 6].astype(int),
                 i_tol=i_tol, rate_target=rate_target, settle=settle, run=run,
                 sustain=sustain, E_field=0.0, inject_comp=0,
                 model='2026-10-02 package (tuned)', detect_comp=DETECT_COMP,   # 2026-10-04
                 v_thresh=DETECT_V, refractory_ms=REFRACTORY,
                 elapsed_s=time.time() - t0)
        return path

    for k in range(n_dt):
        for j, i in enumerate(i_grid):
            push(0, k, j, float(i))

    print(f"  dt: {n_dt} values ({dt_values.min():g}–{dt_values.max():g} ms), "
          f"i_inject grid: {n_i} values ({i_grid[0]:g}–{i_grid[-1]:g} nA)")
    print(f"  Grid: {n_dt * n_i} runs, then up to {steps_max} bisection runs per dt; "
          f"{n_workers} workers", flush=True)

    grid_saved = False
    next_report = 0.05
    try:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=mp.get_context('fork')) as pool:
            inflight = {}

            def top_up():
                while heap and len(inflight) < 2 * n_workers:
                    task = heapq.heappop(heap)[-1]
                    k, _, i, _ = task
                    fut = pool.submit(_run_single, (float(dt_values[k]), float(i),
                                                    settle, run))
                    inflight[fut] = task

            top_up()
            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in done:
                    k, j, i, stage = inflight.pop(fut)
                    rate, t_last, n_spikes = fut.result()
                    ok = passes(rate, t_last, rate_target, run, sustain)
                    records.append((k, i, rate, t_last, n_spikes, ok, stage))
                    if n_spikes >= SPIKE_BUFFER:
                        print(f"  WARNING dt = {dt_values[k]:g} ms, i = {i:g} nA: spike "
                              f"buffer full ({n_spikes}); rate and last spike are "
                              f"truncated", flush=True)
                    if stage == 0:
                        grid_rates[k, j], grid_t_last[k, j], grid_pass[k, j] = rate, t_last, ok
                        grid_left[k] -= 1
                        if grid_left[k] == 0:
                            start_bisection(k)
                    else:
                        if ok:
                            hi[k] = i
                        else:
                            lo[k] = i
                        if hi[k] - lo[k] > tol:
                            push(1, k, -1, 0.5 * (lo[k] + hi[k]))
                        else:
                            finish(k)
                top_up()

                frac = 1.0 - grid_left.sum() / (n_dt * n_i)
                if frac >= next_report:
                    print(f"  {status_text()}", flush=True)
                    while next_report <= frac:
                        next_report += 0.05
                if not grid_saved and grid_left.sum() == 0:
                    print(f"  Saved grid checkpoint: {save('dt_iinject_grid.npz')}", flush=True)
                    grid_saved = True
                redraw()
    except BaseException:
        if records:
            print(f"  Scan stopped early; saved runs so far: {save('dt_iinject_partial.npz')}")
        raise

    elapsed = time.time() - t0
    print(f"  {status_text()}")
    return dict(dt_values=dt_values, i_grid=i_grid, grid_rates=grid_rates,
                grid_t_last=grid_t_last, grid_pass=grid_pass,
                i_lowest=np.where(status == DONE, hi, np.nan),
                i_below=np.where(status == DONE, lo, np.nan), status=status,
                records=records, elapsed=elapsed, save=save)


def main():
    basedir = os.path.dirname(os.path.abspath(__file__))
    # 2026-10-04: --dtcheck <folder>: field-on dt check results for the strip under the plots
    dtcheck_dir = None
    if '--dtcheck' in sys.argv:
        dtcheck_dir = os.path.abspath(sys.argv[sys.argv.index('--dtcheck') + 1])

    print("=" * 60)
    print("dt × i_inject scan — lowest current for sustained ≥ 2 spikes/s (2026-10-02 package)")
    print("=" * 60)

    # 1. Build cell
    print("\n[1/6] Building cell...")
    cell = build_cell()
    print(f"  {cell['n_comp']} compartments, {cell['gbar'].shape[1]} channel types")

    # 2. Validate
    print("\n[2/6] Validation...")
    val = validate_all(DT)   # 2026-10-04: the package's validation, at its DT
    if not val['passed']:
        raise RuntimeError("Validation failed — see printed checks above for details.")

    # 3. New output folder, compile, live plot
    print("\n[3/6] Output folder and live plot...")
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(RESULTS_DIR, exist_ok=True)   # repo/runs/results_dt_iinject/
    outdir = os.path.join(RESULTS_DIR, f'results_dt_iinject_{stamp}')
    os.makedirs(outdir, exist_ok=False)
    print(f"  Output: {outdir}/")
    # Compile in the parent so forked workers inherit the compiled code
    run_simulation(cell, E_field=0.0, duration=0.001, dt=float(DT_VALUES[0]),
                   rec_every=0, i_inject=0.0, inject_comp=0)
    live_png = os.path.join(outdir, 'live_plot.png')
    n_dt = len(DT_VALUES)
    plot_lowest_current(DT_VALUES, np.full(n_dt, np.nan), np.full(n_dt, np.nan),
                        protocol_text() + '\nWaiting for the first runs to finish...',
                        out_png=live_png, y_default=(I_GRID[0], I_GRID[-1]),
                        dtcheck=load_dtcheck(dtcheck_dir, DT_VALUES))   # 2026-10-04
    open_in_vscode(live_png)

    # 4. Scan
    print("\n[4/6] Scan: dt × i_inject grid, then bisection per dt...")
    res = run_scan(DT_VALUES, I_GRID, outdir=outdir, live_png=live_png,
                   dtcheck_dir=dtcheck_dir)   # 2026-10-04
    print(f"  Scan: {res['elapsed']:.1f}s")

    # 5. Knee and results table
    print("\n[5/6] Knee and results table...")
    dt_values, i_lowest, i_below = res['dt_values'], res['i_lowest'], res['i_below']
    knee = find_knee(dt_values, i_lowest)
    print(f"  {'dt (ms)':>9}  {'lowest passing (nA)':>20}  {'highest non-passing (nA)':>25}")
    for k, dt in enumerate(dt_values):
        mark = '  <- knee' if k == knee else ''
        print(f"  {dt:>9g}  {i_lowest[k]:>20.4f}  {i_below[k]:>25.4f}{mark}")
    if knee is None:
        print("  No knee found (fewer than 3 bracketed dt values, or a flat curve).")
    else:
        print(f"  Knee: dt = {dt_values[knee]:g} ms, i_inject = {i_lowest[knee]:.4f} nA")
    print(f"  Saved: {res['save']('dt_iinject_scan.npz')}")

    # 6. Final figure
    print("\n[6/6] Final figure...")
    dtcheck = final_dtcheck(dtcheck_dir, dt_values, outdir)   # 2026-10-04
    n_ok = int(np.isfinite(i_lowest).sum())
    subtitle = (protocol_text() + f"\nFinished: {len(res['records'])} runs in "
                f"{res['elapsed'] / 60:.1f} min · {n_ok}/{n_dt} dt bracketed to {I_TOL:g} nA")
    missing = unbracketed_text(dt_values, res['status'])
    if missing:
        subtitle += '\n' + missing
    if dtcheck is not None:   # 2026-10-04
        subtitle += '\n' + dtcheck['text']
    pdf = os.path.join(outdir, 'lowest_iinject_vs_dt.pdf')
    plot_lowest_current(dt_values, i_lowest, i_below, subtitle, knee=knee,
                        out_png=live_png, out_pdf=pdf, dtcheck=dtcheck)
    print(f"  Figure: {pdf}")
    print(f"  Live plot (final): {live_png}")

    print("\n" + "=" * 60)
    print("Scan complete!")
    print(f"  Results: {outdir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
