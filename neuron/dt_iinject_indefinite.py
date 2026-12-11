"""
Generated on 2026-10-04 from an earlier version of this scan (not included in this repository).
Changes from that version, marked "2026-10-04" in the code:
  - Model: cell and simulator, with the tuned conductances. Validation is
    validate.run_all at the package's DT, 0.005 ms.
  - The measured-run loop and the repeat test are burnin.simulate_sections and
    burnin.repeat_check, so a run passes here exactly when the package's burn-in would call the
    cell settled into indefinite firing. Spikes are counted by the package's somatic detector (soma,
    -10 mV, 2 ms refractory), and each spike's state is interpolated to that crossing (V at the soma in
    the error bound instead of V_AIS). The run settings and tolerances are burnin's, which have
    the same values as the original module's (checked when this file was generated). The step count is
    int(round(...)), as in simulator.run_simulation and the burn-in.
  - Shared helpers come from dt_iinject_scan: the grid is 0.00-2.50 nA (51 values), output
    goes to a new timestamped folder in repo/runs/results_dt_iinject/, and --dtcheck <folder> highlights
    the dt values that pass the field-on dt check (green ring and green dt label).
  - There is no earlier scan with this model, so the "earlier" column of the results table is empty.
The original description follows. Where it says V_AIS, -20 mV or simulator.simulate, read the soma
detector (-10 mV, 2 ms refractory) and simulator.simulate.

dt × i_inject scan for indefinite firing: the lowest somatic current at
which the cell keeps firing at >= 2 spikes/s indefinitely, at each
integration time step dt, with the knee of that curve highlighted.

Builds on dt_iinject_scan.py, which is imported and not changed. That scan
counted a run as passing if its last spike came after 4 s of a 5 s run; at
every threshold it found, the train still stopped just after 4 s.

Protocol for one (dt, i_inject) pair (no TI field, E_field = 0):
    settle 0.5 s with i_inject (simulator.run_simulation), then run 20 s with
    simulate_sections: simulator.simulate's loop plus a record of the full
    model state at each spike. While the cell is still firing but its state
    does not yet repeat, run 5 s more at a time, up to 120 s in all.
    Pass if, at the end of the run so far,
      1. the rate over the last 5 s is >= 2 Hz, and
      2. the model state repeats from spike to spike. For cycle lengths
         p = 1..8 spikes, the best p must match over the last 10 spikes
         (each spike against the one p spikes earlier) and across the last
         5 s (last spike against the earliest spike at the same cycle
         position). With constant input and no noise, a repeating state
         means the cycle repeats forever.
    Outcomes: passed; stopped (rate over the last 5 s < 2 Hz at a check);
    unsettled (still firing but not repeating at 120 s, counted as not
    passing and flagged).
The slowest gate is Nap_Et2 h (tau up to 2.19 s near -66 mV). In test runs
its drift fell about e^-9 from 20 s to 40 s, and firing well above
threshold passed the repeat test by 40-60 s, not at 20 s.

Tolerance for the repeat test, set automatically (not tuned by hand):
    Each spike's state is linearly interpolated to the moment V_AIS crosses
    -20 mV. Its error bound per variable is
        |2nd difference|/8 + |1st difference| × (V_AIS 2nd difference/8) / |V_AIS 1st difference|
    (the variable's own interpolation error, plus the error from the
    interpolated crossing time), using the three steps around the crossing.
    Two spikes count as the same state when, for every variable,
        |x_n - x_m| <= 4 × (bound_n + bound_m) + 1e-12 + 1e-9 × |x_n|
    A cycle that lasts forever but is still converging slowly at 20 s fails
    this test, so near onset the threshold can sit slightly above the true
    value.

Stage 1 runs a dt × i_inject grid. Stage 2 bisects, for each dt, between the
last failing and the first passing grid current until the bracket is I_TOL
wide. The reported value is the lowest current actually tested that passed.
The plot is redrawn to live_plot.png after every batch of finished runs and
opened in VS Code; at the end the knee is marked and the figure is also saved
as a PDF whose page matches a 1920×1080 screen. Everything is written to a new
timestamped folder; no existing file is written.
"""
import sys
import os

# Set before importing dt_iinject_scan, so no .pyc is written for it either.
# Importing it then points NUMBA_CACHE_DIR at a temporary folder before numba
# is imported.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dt_iinject_scan as base   # 2026-10-04

import time
import heapq
import datetime
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
import numba as nb
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter

# 2026-10-04: the 2026-10-02 model package; the measured-run loop and repeat test are the burn-in's
from cell import build_cell, init_state
from simulator import run_simulation, DT, DETECT_COMP, V_THRESH as DETECT_V, REFRACTORY
from analysis import compute_firing_rate
from validate import run_all as validate_all
import burnin as bi


DT_VALUES = base.DT_VALUES   # ms, 18 values
I_GRID = base.I_GRID         # nA, 1.00-2.50 in 0.05 steps
I_TOL = base.I_TOL           # nA, final bracket width
# 2026-10-04: the burn-in's settings (burnin), the same values as in the original module;
# bi.repeat_check uses the burn-in's N_LAST, P_MAX and TOL_* directly
RATE_TARGET = bi.RATE_TARGET  # Hz (2.0)
SETTLE = bi.SETTLE            # s, settle with i_inject before measuring (0.5)
RUN = bi.RUN                  # s, first part of the measured run (20)
RUN_MAX = bi.RUN_MAX          # s, longest measured run (120)
CHUNK = bi.CHUNK              # s, extension step while firing but not yet repeating (5)
LATE = bi.LATE                # s, final window for the rate and the drift check (5)
N_LAST = bi.N_LAST            # spikes checked cycle to cycle (10)
P_MAX = bi.P_MAX              # longest cycle (spikes) allowed (8)
TOL_FACTOR = bi.TOL_FACTOR    # safety factor on the interpolation error bound (4)
TOL_ABS = bi.TOL_ABS          # 1e-12
TOL_REL = bi.TOL_REL          # 1e-9
MAX_SPIKES = bi.MAX_SPIKES    # spike buffer of the measured-run loop (4000)
N_WORKERS = base.N_WORKERS
EARLIER_NPZ = None   # 2026-10-04: no earlier scan with this model
TOL_METHOD = ("automatic: same state if |x_n - x_m| <= 4 x (bound_n + bound_m) + 1e-12 + 1e-9 |x_n| "
              "for every variable, where bound = |2nd diff|/8 + |1st diff| x (V_det 2nd diff/8) / "
              "|V_det 1st diff| over the three steps around the detector crossing (soma, -10 mV; V_AIS and -20 mV in the original)")
# State layout per compartment, from cell.init_state
STATE_NAMES = ['V', 'NaTa_m', 'NaTa_h', 'Nap_m', 'Nap_h', 'SKv3_m', 'KPst_m', 'KPst_h',
               'KTst_m', 'KTst_h', 'Im_m', 'CaHVA_m', 'CaHVA_h', 'CaLVA_m', 'CaLVA_h',
               'Ih_m', 'SK_z', 'Ca_i']

GRID_RUNNING, BISECTING, DONE, ALL_PASS, NONE_PASS = (
    base.GRID_RUNNING, base.BISECTING, base.DONE, base.ALL_PASS, base.NONE_PASS)

# Per-run outcome
PASSED, STOPPED, UNSETTLED, BUFFER_FULL = range(4)
OUTCOME_NAMES = ['passed', 'stopped', 'unsettled', 'buffer full']


# 2026-10-04: simulate_sections is burnin.simulate_sections (simulator.simulate's
# loop with the somatic detector, plus the state at each spike); see _simulate_run.


def _simulate_run(cell, state, dt, i_inject, duration, t_start=0.0,
                  max_spikes=MAX_SPIKES):
    """Measured run with baseline current (no field), from t_start (s); state
    is advanced in place. Returns simulate_sections' outputs and the number
    of steps run. Chained calls follow the same trajectory as one long run:
    with no field, nothing in step() depends on t. At the first step of a
    later call the interpolation bound is computed from one step instead of
    two, which only makes it larger.
    2026-10-04: burnin.simulate_sections with the package's somatic detector, and the step
    count int(round(...)), as in simulator.run_simulation and burnin.burn_in. As in
    the burn-in, each call starts the detector's refractory period afresh."""
    n_steps = int(round(duration / (dt * 1e-3)))
    out = bi.simulate_sections(state, cell['n_comp'], cell['area'], cell['axial_g'],
                               cell['parent'], cell['cm'], cell['gbar'],
                               cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
                               cell['ca_gamma'], cell['ca_tau'],
                               cell['x_pos'], base.F1, base.F1, 0.0,
                               dt, n_steps, t_start, i_inject, 0,
                               DETECT_COMP, DETECT_V, REFRACTORY, max_spikes)
    return out + (n_steps,)


# 2026-10-04: repeat_check is burnin.repeat_check (the same test, with the burn-in's N_LAST,
# P_MAX and TOL_* values); see measure().


def measure(spike_times, sections, bounds, n_total, run, late=LATE,
            rate_target=RATE_TARGET):
    """Rates, last spike, repeat test and pass flag for one measured run."""
    rate_late = float(np.sum(spike_times > run - late)) / late
    res = dict(rate_late=rate_late,
               rate_full=compute_firing_rate(spike_times, duration=run),
               t_last=float(spike_times[-1]) if len(spike_times) else np.nan,
               n_spikes=int(n_total), buffer_full=bool(n_total > len(spike_times)))
    res.update(bi.repeat_check(spike_times, sections, bounds, run, late))   # 2026-10-04
    res['passed'] = bool(rate_late >= rate_target and res['repeats']
                         and not res['buffer_full'])
    return res


def _run_single(args):
    """Worker: measure() for one (dt, i_inject) pair with no field.

    Runs `run` s, then `chunk` s more at a time while the cell is still
    firing but its state does not yet repeat, up to `run_max` s. Adds the
    run length used and the outcome to measure()'s result.
    """
    dt, i_inject, settle, run, late, run_max, chunk, rate_target = args
    cell = build_cell()
    state = init_state(cell)

    # Settle with baseline current (no field), as in dt_iinject_scan
    settle_res = run_simulation(cell, f1=base.F1, f2=base.F1, E_field=0.0,
                                orientation='parallel', duration=settle,
                                dt=dt, rec_every=0, state=state,
                                i_inject=i_inject, inject_comp=0)
    state = settle_res['final_state']

    n_ext_max = int(round((run_max - run) / chunk))
    st_parts, sec_parts, bnd_parts = [], [], []
    n_total, t_end, seg, n_ext = 0, 0.0, run, 0
    while True:
        st, sec, bnd, n, n_steps = _simulate_run(cell, state, dt, i_inject, seg,
                                                 t_start=t_end)
        t_end += n_steps * dt * 1e-3
        st_parts.append(st)
        sec_parts.append(sec)
        bnd_parts.append(bnd)
        n_total += n
        m = measure(np.concatenate(st_parts), np.concatenate(sec_parts),
                    np.concatenate(bnd_parts), n_total, t_end, late, rate_target)
        if m['passed']:
            outcome = PASSED
        elif m['buffer_full']:
            outcome = BUFFER_FULL
        elif m['rate_late'] < rate_target:
            outcome = STOPPED
        elif n_ext >= n_ext_max:
            outcome = UNSETTLED
        else:
            n_ext += 1
            seg = chunk
            continue
        break
    m['run_used'] = t_end
    m['outcome'] = outcome
    return m


def protocol_text(i_grid=I_GRID, i_tol=I_TOL, settle=SETTLE, run=RUN,
                  late=LATE, rate_target=RATE_TARGET, run_max=RUN_MAX, chunk=CHUNK):
    """Three-line description of the protocol for the plot subtitle."""
    step_nA = np.max(np.diff(i_grid)) if len(i_grid) > 1 else 0.0
    return (f"No TI field.  Each (dt, i_inject): settle {settle:g} s, run {run:g} s, and while "
            f"still firing but not yet repeating, {chunk:g} s more at a time up to {run_max:g} s.\n"
            f"Pass if the rate over the last {late:g} s is ≥ {rate_target:g} Hz and the model state "
            f"repeats from spike to spike (cycle ≤ {P_MAX} spikes; last {N_LAST} spikes and across "
            f"the last {late:g} s).\n"
            f"Repeat tolerance set automatically from each run's interpolation error, "
            f"×{TOL_FACTOR:g}.  Grid {i_grid[0]:.2f}–{i_grid[-1]:.2f} nA in {step_nA:g} nA steps, "
            f"then bisection to {i_tol:g} nA.\n" + base.MODEL_TEXT)   # 2026-10-04: model line


def plot_lowest_current(dt_values, i_pass, i_fail, subtitle, knee=None,
                        out_png=None, out_pdf=None, y_default=None,
                        rate_target=RATE_TARGET, dtcheck=None):
    """As dt_iinject_scan.plot_lowest_current, with labels for indefinite
    firing. The figure is SCREEN_PX pixels at DPI; the PNG is written to a
    temporary file first and then renamed over the old one."""
    rc = {'font.size': 16, 'axes.titlesize': 16, 'axes.labelsize': 20,
          'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 16,
          'figure.titlesize': 24, 'text.color': base.TEXT, 'axes.labelcolor': base.TEXT,
          'xtick.color': base.AXIS, 'ytick.color': base.AXIS,
          'xtick.labelcolor': base.TEXT_2, 'ytick.labelcolor': base.TEXT_2}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(base.SCREEN_PX[0] / base.DPI, base.SCREEN_PX[1] / base.DPI),
                         dpi=base.DPI, layout='constrained')
        fig.patch.set_facecolor(base.SURFACE)
        ax = fig.add_subplot()
        ax.set_facecolor(base.SURFACE)

        ok = np.isfinite(i_pass)
        br = ok & np.isfinite(i_fail)
        if br.any():
            ax.errorbar(dt_values[br], i_pass[br],
                        yerr=[i_pass[br] - i_fail[br], np.zeros(br.sum())],
                        fmt='none', ecolor=base.SERIES_LIGHT, elinewidth=3,
                        capsize=8, capthick=2, zorder=2)
        ax.plot(dt_values[ok], i_pass[ok], '-o', color=base.SERIES, lw=2, ms=10,
                mec=base.SURFACE, mew=2, zorder=3)

        handles = [
            Line2D([], [], color=base.SERIES, lw=2, marker='o', ms=10, mec=base.SURFACE,
                   mew=2, label=f'Lowest i_inject tested that passed '
                                f'(indefinite firing, ≥ {rate_target:g} spikes/s)'),
            Line2D([], [], color=base.SERIES_LIGHT, lw=3,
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
            ax.axvline(dk, color=base.KNEE, lw=1.5, ls='--', zorder=1)
            ax.axhline(ik, color=base.KNEE, lw=1.5, ls='--', zorder=1)
            ax.plot(dk, ik, marker='D', ms=22, color=base.KNEE, mec=base.SURFACE, mew=2,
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
                        fontsize=20, color=base.TEXT, zorder=5,
                        bbox=dict(boxstyle='round,pad=0.5', fc=base.SURFACE, ec=base.GRID),
                        arrowprops=dict(arrowstyle='-', color=base.MUTED, lw=1.5))
            handles.append(Line2D([], [], color=base.KNEE, lw=1.5, ls='--', marker='D',
                                  ms=16, mec=base.SURFACE, mew=2,
                                  label='Knee: point farthest from the line joining the '
                                        'end points (log-dt axis)'))

        if dtcheck is not None:   # 2026-10-04: highlight the dt values that pass the dt check
            handles += base.highlight_dtcheck(ax, dt_values, i_pass, dtcheck)

        ax.grid(True, which='major', color=base.GRID, lw=1, ls='-')
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(base.AXIS)

        ax.set_xlabel('Time step dt (ms)')
        ax.set_ylabel(f'Lowest i_inject for indefinite ≥ {rate_target:g} spikes/s (nA)')
        fig.suptitle(f'Lowest somatic current for indefinite firing at ≥ {rate_target:g} '
                     f'spikes/s, by integration time step', x=0.01, ha='left')
        ax.set_title(subtitle, loc='left', color=base.TEXT_2, pad=14)
        ax.legend(handles=handles, loc='best', frameon=True, facecolor=base.SURFACE,
                  edgecolor=base.GRID, framealpha=1.0)

        if out_png:
            tmp = os.path.join(os.path.dirname(out_png),
                               '.' + os.path.basename(out_png) + '.tmp')
            fig.savefig(tmp, format='png', dpi=base.DPI, facecolor=base.SURFACE)
            os.replace(tmp, out_png)
        if out_pdf:
            fig.savefig(out_pdf, format='pdf', facecolor=base.SURFACE)
        plt.close(fig)


def run_scan(dt_values=DT_VALUES, i_grid=I_GRID, outdir='.', live_png=None,
             i_tol=I_TOL, rate_target=RATE_TARGET, settle=SETTLE, run=RUN,
             late=LATE, run_max=RUN_MAX, chunk=CHUNK, n_workers=N_WORKERS, dtcheck_dir=None):
    """Grid over dt × i_inject, then per-dt bisection to i_tol.

    Same scheduling as dt_iinject_scan.run_scan: a forked worker pool with
    2 × n_workers runs in flight, bisection runs ahead of remaining grid runs,
    smaller (slower) dt first, and live_png redrawn after every batch of
    finished runs. The pass flag comes from the worker (measure()).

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

    grid_rate_late = np.full((n_dt, n_i), np.nan)
    grid_pass = np.zeros((n_dt, n_i), dtype=bool)
    grid_left = np.full(n_dt, n_i)
    lo = np.full(n_dt, np.nan)
    hi = np.full(n_dt, np.nan)
    status = np.full(n_dt, GRID_RUNNING)
    bisect_total = np.full(n_dt, steps_max)
    # Record layout keeps i at [1] and passed at [5] so base.summarize works
    rec_fields = ['dt_index', 'i', 'rate_late', 't_last', 'n_spikes', 'passed', 'stage',
                  'rate_full', 'cycle_p', 'dev_cycle', 'dev_late', 'worst_comp',
                  'worst_var', 'buffer_full', 'run_used', 'outcome']
    records = []
    heap = []
    seq = [0]
    subtitle = protocol_text(i_grid, i_tol, settle, run, late, rate_target, run_max, chunk)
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
        n_unsettled = sum(1 for r in records if r[rec_fields.index('outcome')] == UNSETTLED)
        return (f"Grid runs {n_grid_done}/{n_grid} · refinement runs {n_bis_done}/{upto}{n_bis_total}"
                f" · {n_finished}/{n_dt} dt finished · {n_unsettled} runs unsettled at {run_max:g} s"
                f" · elapsed {(time.time() - t0) / 60:.1f} min")

    def redraw():
        if live_png:
            i_pass, i_fail = base.summarize(n_dt, records)
            # Unbracketed dt are shown only as a note, as in the final plot
            i_pass[status >= ALL_PASS] = np.nan
            text = subtitle + '\n' + status_text()
            missing = base.unbracketed_text(dt_values, status)
            if missing:
                text += '\n' + missing
            plot_lowest_current(dt_values, i_pass, i_fail, text, out_png=live_png,
                                y_default=(i_grid[0], i_grid[-1]),
                                rate_target=rate_target,
                                dtcheck=base.load_dtcheck(dtcheck_dir, dt_values))   # 2026-10-04

    def save(name):
        path = os.path.join(outdir, name)
        rec = np.array(records, dtype=float).reshape(-1, len(rec_fields))
        cols = {f'rec_{f}': rec[:, c] for c, f in enumerate(rec_fields)}
        for f in ('dt_index', 'n_spikes', 'stage', 'cycle_p', 'worst_comp', 'worst_var',
                  'outcome'):
            cols[f'rec_{f}'] = cols[f'rec_{f}'].astype(int)
        for f in ('passed', 'buffer_full'):
            cols[f'rec_{f}'] = cols[f'rec_{f}'].astype(bool)
        np.savez(path, dt_values=dt_values, i_grid=i_grid,
                 grid_rate_late=grid_rate_late, grid_pass=grid_pass,
                 i_lowest=np.where(status == DONE, hi, np.nan),
                 i_below=np.where(status == DONE, lo, np.nan), status=status,
                 i_tol=i_tol, rate_target=rate_target, settle=settle, run=run, late=late,
                 n_last=N_LAST, p_max=P_MAX, tol_factor=TOL_FACTOR, tol_abs=TOL_ABS,
                 tol_rel=TOL_REL, tol_method=TOL_METHOD, state_names=np.array(STATE_NAMES),
                 run_max=run_max, chunk=chunk, outcome_names=np.array(OUTCOME_NAMES),
                 E_field=0.0, inject_comp=0, elapsed_s=time.time() - t0,
                 model='2026-10-02 package (tuned)', detect_comp=DETECT_COMP,   # 2026-10-04
                 v_thresh=DETECT_V, refractory_ms=REFRACTORY, **cols)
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
                                                    settle, run, late, run_max, chunk,
                                                    rate_target))
                    inflight[fut] = task

            top_up()
            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in done:
                    k, j, i, stage = inflight.pop(fut)
                    m = fut.result()
                    ok = m['passed']
                    records.append((k, i, m['rate_late'], m['t_last'], m['n_spikes'], ok,
                                    stage, m['rate_full'], m['cycle_p'], m['dev_cycle'],
                                    m['dev_late'], m['worst_comp'], m['worst_var'],
                                    m['buffer_full'], m['run_used'], m['outcome']))
                    if m['buffer_full']:
                        print(f"  WARNING dt = {dt_values[k]:g} ms, i = {i:g} nA: spike "
                              f"buffer full ({m['n_spikes']} spikes); counted as not passing",
                              flush=True)
                    if m['outcome'] == UNSETTLED:
                        wv = STATE_NAMES[m['worst_var']] if m['worst_var'] >= 0 else '-'
                        print(f"  NOTE dt = {dt_values[k]:g} ms, i = {i:.4f} nA: still firing "
                              f"({m['rate_late']:.1f} Hz) but not repeating at {m['run_used']:.1f} s "
                              f"(cycle {m['dev_cycle']:.3g}, across last {late:g} s "
                              f"{m['dev_late']:.3g} × tolerance; worst c{m['worst_comp']}:{wv}); "
                              f"counted as not passing", flush=True)
                    if stage == 0:
                        grid_rate_late[k, j], grid_pass[k, j] = m['rate_late'], ok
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
                    print(f"  Saved grid checkpoint: {save('dt_iinject_indefinite_grid.npz')}",
                          flush=True)
                    grid_saved = True
                redraw()
    except BaseException:
        if records:
            print(f"  Scan stopped early; saved runs so far: "
                  f"{save('dt_iinject_indefinite_partial.npz')}")
        raise

    elapsed = time.time() - t0
    print(f"  {status_text()}")
    return dict(dt_values=dt_values, i_grid=i_grid, grid_rate_late=grid_rate_late,
                grid_pass=grid_pass,
                i_lowest=np.where(status == DONE, hi, np.nan),
                i_below=np.where(status == DONE, lo, np.nan), status=status,
                records=records, rec_fields=rec_fields, elapsed=elapsed, save=save)


def earlier_thresholds(dt_values, path=EARLIER_NPZ):
    """Lowest passing current per dt from the first scan (sustained past
    4 s), or None if that file is missing. Read only."""
    if path is None or not os.path.exists(path):   # 2026-10-04: None = no earlier scan
        return None
    d = np.load(path)
    out = np.full(len(dt_values), np.nan)
    for k, dt in enumerate(dt_values):
        match = np.flatnonzero(np.isclose(d['dt_values'], dt))
        if match.size:
            out[k] = d['i_lowest'][match[0]]
    return out


def main():
    basedir = os.path.dirname(os.path.abspath(__file__))
    # 2026-10-04: --dtcheck <folder>: field-on dt check results for the strip under the plots
    dtcheck_dir = None
    if '--dtcheck' in sys.argv:
        dtcheck_dir = os.path.abspath(sys.argv[sys.argv.index('--dtcheck') + 1])

    print("=" * 60)
    print("dt × i_inject scan — lowest current for indefinite ≥ 2 spikes/s (2026-10-02 package)")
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
    os.makedirs(base.RESULTS_DIR, exist_ok=True)   # repo/runs/results_dt_iinject/
    outdir = os.path.join(base.RESULTS_DIR, f'results_dt_iinject_indefinite_{stamp}')
    os.makedirs(outdir, exist_ok=False)
    print(f"  Output: {outdir}/")
    # Compile in the parent so forked workers inherit the compiled code
    run_simulation(cell, E_field=0.0, duration=0.001, dt=float(DT_VALUES[0]),
                   rec_every=0, i_inject=0.0, inject_comp=0)
    _simulate_run(cell, init_state(cell), float(DT_VALUES[0]), 0.0, 0.001)
    live_png = os.path.join(outdir, 'live_plot.png')
    n_dt = len(DT_VALUES)
    plot_lowest_current(DT_VALUES, np.full(n_dt, np.nan), np.full(n_dt, np.nan),
                        protocol_text() + '\nWaiting for the first runs to finish...',
                        out_png=live_png, y_default=(I_GRID[0], I_GRID[-1]),
                        dtcheck=base.load_dtcheck(dtcheck_dir, DT_VALUES))   # 2026-10-04
    base.open_in_vscode(live_png)

    # 4. Scan
    print("\n[4/6] Scan: dt × i_inject grid, then bisection per dt...")
    res = run_scan(DT_VALUES, I_GRID, outdir=outdir, live_png=live_png,
                   dtcheck_dir=dtcheck_dir)   # 2026-10-04
    print(f"  Scan: {res['elapsed']:.1f}s")

    # 5. Knee and results table
    print("\n[5/6] Knee and results table...")
    print(f"  Repeat-test tolerance ({TOL_METHOD})")
    dt_values, i_lowest, i_below = res['dt_values'], res['i_lowest'], res['i_below']
    knee = base.find_knee(dt_values, i_lowest)
    earlier = earlier_thresholds(dt_values)
    records = res['records']
    i_used, i_out = res['rec_fields'].index('run_used'), res['rec_fields'].index('outcome')
    print(f"  {'dt (ms)':>9}  {'lowest passing (nA)':>20}  {'passed at (s)':>13}"
          f"  {'highest non-passing (nA)':>25}  {'earlier, past 4 s (nA)':>23}")
    for k, dt in enumerate(dt_values):
        mark = '  <- knee' if k == knee else ''
        prev = earlier[k] if earlier is not None else np.nan
        used = [r[i_used] for r in records if r[0] == k and r[5] and r[1] == i_lowest[k]]
        print(f"  {dt:>9g}  {i_lowest[k]:>20.4f}  {(used[0] if used else np.nan):>13.1f}"
              f"  {i_below[k]:>25.4f}  {prev:>23.4f}{mark}")
    if knee is None:
        print("  No knee found (fewer than 3 bracketed dt values, or a flat curve).")
    else:
        print(f"  Knee: dt = {dt_values[knee]:g} ms, i_inject = {i_lowest[knee]:.4f} nA")
    unsettled = [r for r in records if r[i_out] == UNSETTLED]
    print(f"  Runs still firing but not repeating at {RUN_MAX:g} s (counted as not passing): "
          f"{len(unsettled)}")
    for r in unsettled:
        print(f"    dt = {dt_values[r[0]]:g} ms, i = {r[1]:.4f} nA")
    print(f"  Saved: {res['save']('dt_iinject_indefinite_scan.npz')}")

    # 6. Final figure
    print("\n[6/6] Final figure...")
    dtcheck = base.final_dtcheck(dtcheck_dir, dt_values, outdir)   # 2026-10-04
    n_ok = int(np.isfinite(i_lowest).sum())
    subtitle = (protocol_text() + f"\nFinished: {len(records)} runs in "
                f"{res['elapsed'] / 60:.1f} min · {n_ok}/{n_dt} dt bracketed to {I_TOL:g} nA · "
                f"{len(unsettled)} runs unsettled at {RUN_MAX:g} s (counted as not passing)")
    missing = base.unbracketed_text(dt_values, res['status'])
    if missing:
        subtitle += '\n' + missing
    if dtcheck is not None:   # 2026-10-04
        subtitle += '\n' + dtcheck['text']
    pdf = os.path.join(outdir, 'lowest_iinject_indefinite_vs_dt.pdf')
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
