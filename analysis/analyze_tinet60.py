#!/usr/bin/env python3
"""Analysis of the IU run of the 60-s, 20-Hz network package (iu_hpc_vc2010net_60s_20Hz_2026_10_26): steps 6-9 of a
run folder made by `tinet.py` (run_20261026_214010: Quartz H100, dt 0.001 ms, 1.15515 nA, 60 s of TI at the 20 Hz
beat). Reads the run folder (never writes it) and writes a new folder OUT_BASE/analysis_YYYYMMDD_HHMMSS/ (OUT_BASE:
the folder that holds the run, unless given) with summary.md, summary.json, tables (CSV) and figures (PNG and PDF); a
copy of this script goes with them.
  checks     the merged files against their spike arrays: pointers, spike counts, time range, and the rate, PLV and
             Rayleigh p of every cell recomputed from its spike times with analysis_duration's functions (the
             package's own copy: spikes after 0.1 s / 59.9 s; vector strength to the beat, discard 0.1 s); the noisy
             grid's seeds; whether the package's figure folders of the IU finish jobs hold the same PNG files;
  steps 6-8  population means of the per-cell rate, the PLV of each population's pooled spikes with its Rayleigh p
             (fewer than 3 spikes: no value), the cells with Rayleigh p < 0.05, thresholds (first field with a
             population mean rate above 1 Hz, as the package's figure 6), the rate change from 0 V/m with the current
             on with its spread over 0.1-2 V/m, and the rate in 10-s bins at 0 and 800 V/m;
  step 9     per repetition the population mean rate; per field its mean, SD and 95% CI, the change from 0 V/m with
             Welch's t test (Holm over the 20 nonzero fields of each population), a linear regression of the rate on
             the field over all simulations, and the smallest change that the repetitions detect with 80% power at
             alpha 0.05 (two-sided, normal approximation).
Usage: MPLCONFIGDIR=<temp> python3 -B analyze_tinet60.py RUN_DIR [OUT_BASE]
"""
import csv
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'network'), os.path.join(os.path.dirname(HERE), 'neuron')]   # the B1 package's model/ files
from analysis_duration import compute_firing_rate, compute_plv  # noqa: E402

POPS = ('RS', 'FS', 'LTS')                      # cell_type 0, 1, 2 (the package's POPS)
GRIDS = ('grid_parallel', 'grid_perpendicular', 'grid_parallel_baseline')
LABEL = {'grid_parallel': 'parallel (+y), no current (step 6)',
         'grid_perpendicular': 'perpendicular (+x), no current (step 7)',
         'grid_parallel_baseline': 'parallel, 40 Hz current (step 8)',
         'noisy': 'parallel, current + noise, mean of 100 reps (step 9)'}
# dataviz reference palette, light mode: categorical slots 1-4 in fixed order, one per condition (validated: all
# checks pass; aqua and yellow are below 3:1 on the surface, so every series also has its own marker and the
# numbers are in the tables)
COLOR = {'grid_parallel': '#2a78d6', 'grid_perpendicular': '#eb6834', 'grid_parallel_baseline': '#1baf7a',
         'noisy': '#eda100'}
MARKER = {'grid_parallel': 'o', 'grid_perpendicular': 's', 'grid_parallel_baseline': '^', 'noisy': 'D'}
INK, INK2, MUTED, GRIDC, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
DISCARD = 0.1
Z_ALPHA, Z_POWER = stats.norm.ppf(0.975), stats.norm.ppf(0.8)
SHOW_E = (2.0, 10.0, 52.7, 96.5, 151.8, 205.3, 323.1, 437.1, 591.3, 800.0)   # step-8 fields listed in summary.md


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def trains(d):
    """Spike trains [beat][field][cell] (s from the TI onset) from the flat array and its pointers."""
    nb, nf, nc = d['rate'].shape
    ptr, t = d['spike_ptr'], d['spike_t']
    return [[[t[ptr[(b * nf + j) * nc + c]:ptr[(b * nf + j) * nc + c + 1]] for c in range(nc)] for j in range(nf)]
            for b in range(nb)]


def check_grid(d, sp, ti):
    nb, nf, nc = d['rate'].shape
    ptr, t = d['spike_ptr'], d['spike_t']
    counts = np.diff(ptr).reshape(nb, nf, nc)
    rate2, plv2, pval2 = (np.zeros((nb, nf, nc)) for _ in range(3))
    unsorted = 0
    for b in range(nb):
        for j in range(nf):
            for c in range(nc):
                s = sp[b][j][c]
                unsorted += int(np.any(np.diff(s) < 0))
                rate2[b, j, c] = compute_firing_rate(s, duration=ti)
                plv2[b, j, c], _, pval2[b, j, c] = compute_plv(s, float(d['beat_freqs'][b]))
    return dict(n_spikes=int(len(t)), pointers_ok=bool(len(ptr) == nb * nf * nc + 1 and ptr[0] == 0 and
                                                       ptr[-1] == len(t) and np.all(np.diff(ptr) >= 0)),
                n_spikes_equal_counts=bool(np.array_equal(counts, d['n_spikes'])),
                t_min_s=float(t.min()) if len(t) else None, t_max_s=float(t.max()) if len(t) else None,
                unsorted_trains=unsorted, rate_maxdiff_hz=float(np.max(np.abs(rate2 - d['rate']))),
                plv_maxdiff=float(np.max(np.abs(plv2 - d['plv']))), pval_maxdiff=float(np.max(np.abs(pval2 - d['pval']))))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def onset(E, ok):
    """Smallest field above 2 V/m from which `ok` holds at every higher field (None if there is none)."""
    for k in range(len(E)):
        if E[k] > 2.0 + 1e-9 and np.all(ok[k:]):
            return float(E[k])
    return None


def iu_figures(run):
    """The figure folders of the IU finish jobs: PNG count, and how many PNGs equal those of the latest full folder."""
    dirs = sorted(x for x in os.listdir(run) if x.startswith('figures_'))
    png = {d: {f: sha1(os.path.join(run, d, f)) for f in os.listdir(os.path.join(run, d)) if f.endswith('.png')}
           for d in dirs}
    full = [d for d in dirs if len(png[d]) == max(len(v) for v in png.values())]
    ref = full[-1] if full else None
    return dict(folders={d: dict(png=len(png[d]), files=len(os.listdir(os.path.join(run, d))),
                                 png_equal_to_latest_full=sum(png[d].get(f) == h for f, h in png[ref].items())
                                 if ref else 0) for d in dirs}, latest_full=ref)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, '%s.%s' % (name, ext)), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def g3(x):
    return '%.3g' % x


def brief(S):
    """The main results as bullets. The sentences fit the pattern of run_20261026_214010; the asserts stop the script
    if the numbers do not."""
    G, N, B = S['steps678'], S['step9'], S['steps678']['grid_parallel_baseline']

    def silent_to(g):
        """Highest field up to which no cell of any population fires at all (the first 0.1 s of TI included)."""
        E = np.array(G[g]['E_fields'])
        z = np.all([np.array(G[g][p]['n_pooled_all']) == 0 for p in POPS], axis=0)
        k = len(z) if z.all() else int(np.argmin(z))
        return float(E[k - 1]) if k else None

    th = {(g, p): G[g][p]['threshold_1hz'] for g in GRIDS[:2] for p in POPS}
    assert th[('grid_parallel', 'RS')] is None and th[('grid_perpendicular', 'RS')] == 800.0
    assert th[('grid_parallel', 'LTS')] == th[('grid_perpendicular', 'LTS')] is not None
    assert th[('grid_parallel', 'FS')] is None and th[('grid_perpendicular', 'FS')] is None
    assert B['FS']['n_spikes_all'] == 0 and N['FS']['silent'] and N['FS']['n_spikes_all'] == 0
    assert all(N[p]['n_fields_p_holm_below_0p05'] == 0 and N[p]['slope_p'] > 0.05 for p in ('RS', 'LTS'))
    r8 = {p: (B[p]['rate'][0], B[p]['rate_change'][-1], max(abs(x) for x in B[p]['spread_0p1_2'])) for p in ('RS', 'LTS')}
    return [
        '- Without the current (steps 6 and 7), no cell fires at all up to %g V/m parallel and %g V/m perpendicular '
        '(the first 0.1 s of TI included). LTS cells exceed 1 Hz from %g V/m in both orientations (%s Hz parallel and '
        '%s Hz perpendicular at 800 V/m); RS cells exceed 1 Hz only perpendicular at 800 V/m (%s Hz; parallel %s Hz); '
        'FS cells fire %d spikes in all of steps 6 and 7, %d of them in the first 0.1 s of TI, which the rates leave '
        'out.' % (
            silent_to('grid_parallel'), silent_to('grid_perpendicular'), th[('grid_parallel', 'LTS')],
            g3(G['grid_parallel']['LTS']['rate'][-1]), g3(G['grid_perpendicular']['LTS']['rate'][-1]),
            g3(G['grid_perpendicular']['RS']['rate'][-1]), g3(G['grid_parallel']['RS']['rate'][-1]),
            G['grid_parallel']['FS']['n_spikes_all'] + G['grid_perpendicular']['FS']['n_spikes_all'],
            G['grid_parallel']['FS']['n_first_0p1_all_fields'] + G['grid_perpendicular']['FS']['n_first_0p1_all_fields']),
        '- With the 40 Hz current (step 8, one simulation per field), single simulations at 0.1-2 V/m differ from '
        '0 V/m by up to %.3f Hz (RS) and %.3f Hz (LTS). The change stays above that range from %g V/m (RS) and %g V/m '
        '(LTS) and reaches %+.2f Hz (RS, %+.1f%% of %.2f Hz) and %+.2f Hz (LTS, %+.1f%% of %.2f Hz) at 800 V/m. Every '
        'RS cell is phase-locked to the beat (Rayleigh p < 0.05) from %g V/m and every LTS cell from %g V/m; the PLV '
        'of the pooled spikes at 800 V/m is %.2f (RS) and %.2f (LTS). FS cells fire no spike.' % (
            r8['RS'][2], r8['LTS'][2], B['RS']['onset_above_spread'], B['LTS']['onset_above_spread'], r8['RS'][1],
            100 * r8['RS'][1] / r8['RS'][0], r8['RS'][0], r8['LTS'][1], 100 * r8['LTS'][1] / r8['LTS'][0], r8['LTS'][0],
            B['RS']['onset_all_cells_locked'], B['LTS']['onset_all_cells_locked'], B['RS']['plv_pooled'][-1],
            B['LTS']['plv_pooled'][-1]),
        '- With current and noise (step 9, %d repetitions per field), fields of 0.1-2 V/m did not change the RS or LTS '
        'rate detectably: no field differs from 0 V/m after Holm\'s correction (uncorrected p < 0.05: %d of 20 fields '
        'for RS, %d for LTS), and neither slope differs from 0 (RS %+.2g Hz per V/m, 95%% CI %.2g to %.2g, p = %.2g; '
        'LTS %+.2g, %.2g to %.2g, p = %.2g). A change of %.3g Hz (RS, %.3f%% of %.2f Hz) or %.3g Hz (LTS, %.3f%% of '
        '%.2f Hz) between one field and 0 V/m would have been detected with 80%% power (alpha 0.05, uncorrected). FS '
        'cells fire no spike.' % (
            S['settings']['n_reps'], N['RS']['n_fields_p_raw_below_0p05'], N['LTS']['n_fields_p_raw_below_0p05'],
            N['RS']['slope_hz_per_vm'], N['RS']['slope_ci95'][0], N['RS']['slope_ci95'][1], N['RS']['slope_p'],
            N['LTS']['slope_hz_per_vm'], N['LTS']['slope_ci95'][0], N['LTS']['slope_ci95'][1], N['LTS']['slope_p'],
            N['RS']['mdd_80pct_hz'], 100 * N['RS']['mdd_80pct_hz'] / N['RS']['mean'][0], N['RS']['mean'][0],
            N['LTS']['mdd_80pct_hz'], 100 * N['LTS']['mdd_80pct_hz'] / N['LTS']['mean'][0], N['LTS']['mean'][0]),
        '- At 0 V/m the rates with noise (step 9, mean of %d repetitions) are %.2f Hz (RS) and %.2f Hz (LTS); without '
        'noise (step 8, one simulation) %.2f and %.2f Hz.' % (
            S['settings']['n_reps'], N['RS']['mean'][0], N['LTS']['mean'][0], r8['RS'][0], r8['LTS'][0])]


def summary_md(S, out):
    st, C, G, N = S['settings'], S['checks'], S['steps678'], S['step9']
    gh = S['gpu_hours']
    L = ['# Analysis of %s' % os.path.basename(S['run']), '',
         'Run folder: `%s` (copied from IU). dt %g ms; %g nA per RS cell (steps 8 and 9); %g s of TI per simulation at '
         'the %g Hz beat (f1 1000 Hz); step 9: %d repetitions per field, OU noise %g nA with tau %g ms at every cell. '
         'GPU hours on the H100 (from the merged files): %s; in all %.1f.' % (
             S['run'], st['dt_ms'], st['i_inject_nA'], st['ti_duration_s'], st['beats_hz'][0], st['n_reps'],
             st['noise_amp'], st['noise_tau'], ', '.join('%s %.2f' % (k, v) for k, v in gh.items()), sum(gh.values())),
         '',
         'Rate: spikes after the first 0.1 s of TI divided by 59.9 s. PLV: vector strength of the spike phases '
         'relative to the 20 Hz beat (same 0.1 s left out), with the Rayleigh p of `compute_plv`. Population rates '
         'are means over the population\'s cells (36 RS, 6 FS, 6 LTS); the population PLV is that of the pooled '
         'spikes of its cells (the package\'s figures average the per-cell PLV instead; both are in '
         '`steps6-8_population.csv`).', '', '## In brief', ''] + brief(S) + ['', '## Checks', '']
    for g in GRIDS:
        c = C[g]
        L.append('- `%s.npz`: %s spikes; pointers consistent: %s; per-train counts equal `n_spikes`: %s; spike times '
                 '%.6f-%.6f s; unsorted trains: %d; rate, PLV and Rayleigh p of every cell recomputed from the spike '
                 'times: largest differences %.3g Hz, %.3g, %.3g.' % (
                     g, '{:,}'.format(c['n_spikes']), c['pointers_ok'], c['n_spikes_equal_counts'], c['t_min_s'],
                     c['t_max_s'], c['unsorted_trains'], c['rate_maxdiff_hz'], c['plv_maxdiff'], c['pval_maxdiff']))
    c = C['grid_parallel_noisy']
    L.append('- `grid_parallel_noisy.npz`: %d repetitions per field, all %s seeds distinct: %s; cell types as in the '
             'other grids: %s; spikes per cell minus rate x 59.9 s (the spikes of the first 0.1 s): %g to %g.' % (
                 c['n_reps'], '{:,}'.format(c['n_sims']), c['seeds_unique'], c['cell_type_equal'],
                 c['spikes_minus_rate_x_59p9_min'], c['spikes_minus_rate_x_59p9_max']))
    b = S['burn_in']
    L.append('- Burn-in (prep on IU): mean rate over its last 5 s RS %.2f Hz (cells %.1f-%.1f Hz), FS %.2f Hz, LTS '
             '%.2f Hz.' % (b['burnin_rs_rate'], b['burnin_rs_rate_min'], b['burnin_rs_rate_max'], b['burnin_fs_rate'],
                           b['burnin_lts_rate']))
    Gb = G['grid_parallel_baseline']
    L.append('- Step 8, rate in 10-s bins (%s s): %s.' % (
        ', '.join('%g' % x for x in Gb['bins_s']), '; '.join(
            '%s at %s V/m %s Hz' % (p, e, '-'.join(g3(x) for x in (min(Gb['binned'][e][p]), max(Gb['binned'][e][p]))))
            for e in Gb['binned'] for p in ('RS', 'LTS'))))
    f = S['iu_figures']
    L.append('- Figure folders of the IU finish jobs: %s; latest complete folder `%s`.' % ('; '.join(
        '`%s` %d files, %d PNGs, %d of them equal to the latest complete folder\'s' % (
            d, v['files'], v['png'], v['png_equal_to_latest_full']) for d, v in f['folders'].items()), f['latest_full']))
    L += ['', '## Steps 6 and 7: no current, one simulation per field (10-800 V/m)', '',
          '| Population | Orientation | First field with rate > 1 Hz (V/m) | Rate at 687.8 / 800 V/m (Hz) | PLV of the '
          'pooled spikes at 800 V/m | Cells with Rayleigh p < 0.05 at 800 V/m | First field with any spike, the first '
          '0.1 s included (V/m) | Spikes in the first 0.1 s, all fields |', '|:--|:--|--:|--:|--:|--:|--:|--:|']
    for p in POPS:
        for g in GRIDS[:2]:
            d, E = G[g][p], np.array(G[g]['E_fields'])
            k, k6 = int(np.argmax(E)), int(np.argmin(np.abs(E - 687.8)))
            L.append('| %s | %s | %s | %s / %s | %s | %d of %d | %s | %d |' % (
                p, 'parallel' if g == 'grid_parallel' else 'perpendicular',
                'none' if d['threshold_1hz'] is None else '%g' % d['threshold_1hz'], g3(d['rate'][k6]),
                g3(d['rate'][k]), '—' if d['plv_pooled'][k] is None else '%.2f' % d['plv_pooled'][k],
                d['n_cells_rayleigh_p05'][k], S['n_cells'][p],
                'none' if d['first_field_any_spike'] is None else '%g' % d['first_field_any_spike'],
                d['n_first_0p1_all_fields']))
    L += ['', '## Step 8: 40 Hz current, parallel field, one simulation per field (0-800 V/m)', '']
    for p in ('RS', 'LTS'):
        d = Gb[p]
        a, c = d['onset_above_spread'], d['onset_all_cells_locked']
        L.append('- %s: %.2f Hz at 0 V/m. Change from 0 V/m over 0.1-2 V/m (one simulation each): %+.3f to %+.3f Hz. '
                 '%s; %s.' % (
                     p, d['rate'][0], d['spread_0p1_2'][0], d['spread_0p1_2'][1],
                     'No field above 2 V/m from which the change stays above that range' if a is None else
                     'From %g V/m on, the change stays above that range at every higher field' % a,
                     'at no field is every %s cell phase-locked from there on' % p if c is None else
                     'from %g V/m on, every %s cell is phase-locked to the beat (Rayleigh p < 0.05) at every higher '
                     'field' % (c, p)))
    L.append('- FS: no spike at any field (FS spikes in all of step 8: %d).' % Gb['FS']['n_spikes_all'])
    E = np.array(Gb['E_fields'])
    idx = [int(np.argmin(np.abs(E - e))) for e in SHOW_E]
    L += ['', '| E (V/m) | ' + ' | '.join('%g' % E[k] for k in idx) + ' |', '|:--|' + '--:|' * len(idx)]
    for p in ('RS', 'LTS'):
        d = Gb[p]
        L.append('| %s rate change (Hz) | ' % p + ' | '.join('%+.2f' % d['rate_change'][k] for k in idx) + ' |')
        L.append('| %s PLV (pooled) | ' % p + ' | '.join('%.2f' % d['plv_pooled'][k] for k in idx) + ' |')
    L += ['', '## Step 9: current and noise, parallel field, 0-2 V/m, %d repetitions per field' % st['n_reps'], '',
          '| Population | Rate at 0 V/m, mean (SD of reps) | Largest change from 0 V/m over 0.1-2 V/m | Fields with '
          'Welch p < 0.05, raw / Holm | Slope of rate on field, Hz per V/m (95% CI), p | Smallest change detectable '
          '(80% power, alpha 0.05) |', '|:--|--:|--:|--:|--:|--:|']
    for p in POPS:
        t = N[p]
        dl = np.array(t['delta'])
        k = int(np.argmax(np.abs(dl)))
        if t['silent']:
            L.append('| %s | no spike (0 Hz in every simulation) | — | — | — | — |' % p)
            continue
        L.append('| %s | %.3f Hz (%.3f) | %+.4f Hz at %g V/m (p = %.2g) | %d / %d of 20 | %+.2g (%.2g to %.2g), '
                 'p = %.2g | %.3g Hz |' % (p, t['mean'][0], t['sd_at_0'], dl[k], N['E_fields'][k], t['p_welch'][k],
                                           t['n_fields_p_raw_below_0p05'], t['n_fields_p_holm_below_0p05'],
                                           t['slope_hz_per_vm'], t['slope_ci95'][0], t['slope_ci95'][1], t['slope_p'],
                                           t['mdd_80pct_hz']))
    L.append('')
    L.append('FS cells fired no spike after the first 0.1 s in any of the %s step-9 simulations (FS spikes in the '
             'first 0.1 s: %d).' % ('{:,}'.format(C['grid_parallel_noisy']['n_sims']), N['FS']['n_spikes_all']))
    L += ['', '## Figures', '',
          '- `fig_A_rate_plv_vs_field`: population rate (top) and PLV of the pooled spikes (bottom) against the field '
          'for steps 6-8; no PLV is drawn where a population fired fewer than 3 spikes.',
          '- `fig_B_step9_rate_change`: step 9, change of the population rate from 0 V/m (mean of 100 repetitions with '
          'its 95% CI; * Holm p < 0.05) and, for comparison, the step-8 single simulations at the same fields.',
          '- The package\'s own figures 1-11 (network versions, per population) are in the run folder\'s `%s/`.' %
          S['iu_figures']['latest_full'], '']
    with open(os.path.join(out, 'summary.md'), 'x') as fh:
        fh.write('\n'.join(L))


def main(run, base=None):
    run = os.path.abspath(run)
    out = os.path.join(os.path.abspath(base or os.path.dirname(run)), 'analysis_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=False)
    shutil.copy2(os.path.abspath(__file__), out)
    st = json.load(open(os.path.join(run, 'run_settings.json')))
    ti = float(st['ti_duration_s'])
    res = os.path.join(run, 'results')
    S = dict(run=run, settings={k: st[k] for k in ('dt_ms', 'i_inject_nA', 'ti_duration_s', 'beats_hz', 'n_reps',
                                                   'noise_amp', 'noise_tau', 'chunk_grid', 'chunk_noisy')},
             inputs={}, checks={}, steps678={}, step9={})
    D, SP = {}, {}
    for g in GRIDS:
        f = os.path.join(res, g + '.npz')
        S['inputs'][g] = sha1(f)
        with np.load(f, allow_pickle=False) as z:
            D[g] = {k: z[k] for k in z.files}
        SP[g] = trains(D[g])
        S['checks'][g] = check_grid(D[g], SP[g], ti)
    ct = D['grid_parallel']['cell_type']
    sel = {p: ct == k for k, p in enumerate(POPS)}
    S['n_cells'] = {p: int(sel[p].sum()) for p in POPS}
    assert all(np.array_equal(D[g]['cell_type'], ct) for g in GRIDS)
    S['burn_in'] = {k: float(D['grid_parallel_baseline'][k]) for k in ('burnin_rs_rate', 'burnin_rs_rate_min',
                                                                         'burnin_rs_rate_max', 'burnin_fs_rate',
                                                                         'burnin_lts_rate')}
    gpu = {g: float(D[g]['gpu_seconds']) for g in GRIDS}
    gpu['burn-in'] = float(D['grid_parallel_baseline']['burnin_gpu_seconds'])

    # steps 6-8: population means, pooled PLV, thresholds, rate change, 10-s bins
    rows = []
    for g in GRIDS:
        d, E = D[g], D[g]['E_fields']
        beat = float(d['beat_freqs'][0])
        G = S['steps678'][g] = dict(E_fields=E.tolist())
        for p in POPS:
            cells = np.where(sel[p])[0]
            r = d['rate'][0][:, sel[p]].mean(axis=1)
            plv = d['plv'][0][:, sel[p]].mean(axis=1)
            pooled = [np.concatenate([SP[g][0][j][c] for c in cells]) for j in range(len(E))]
            npool = np.array([int((x > DISCARD).sum()) for x in pooled])
            nall = np.array([len(x) for x in pooled])
            pp = [compute_plv(x, beat) for x in pooled]
            sig = (d['pval'][0][:, sel[p]] < 0.05).sum(axis=1)
            above = np.where(r > 1.0)[0]
            G[p] = dict(rate=r.tolist(), plv_mean_of_cells=plv.tolist(), n_pooled_after_discard=npool.tolist(),
                        n_pooled_all=nall.tolist(), n_first_0p1_all_fields=int((nall - npool).sum()),
                        first_field_any_spike=float(E[np.argmax(nall > 0)]) if np.any(nall > 0) else None,
                        plv_pooled=[x[0] if n >= 3 else None for x, n in zip(pp, npool)],
                        phase_pooled=[x[1] if n >= 3 else None for x, n in zip(pp, npool)],
                        p_pooled=[x[2] if n >= 3 else None for x, n in zip(pp, npool)],
                        n_cells_rayleigh_p05=sig.tolist(), threshold_1hz=float(E[above[0]]) if len(above) else None,
                        n_spikes_all=int(sum(len(x) for x in pooled)))
            if g == 'grid_parallel_baseline':
                rc = r - r[int(np.argmin(np.abs(E)))]
                low = (E > 0) & (E <= 2.0 + 1e-9)
                G[p].update(rate_change=rc.tolist(), spread_0p1_2=[float(rc[low].min()), float(rc[low].max())],
                            onset_above_spread=onset(E, rc > rc[low].max()),
                            onset_all_cells_locked=onset(E, sig == len(cells)))
            for j in range(len(E)):
                rows.append([g, p, E[j], r[j], plv[j], G[p]['plv_pooled'][j], G[p]['p_pooled'][j], int(npool[j]),
                             int(sig[j])])
        if g == 'grid_parallel_baseline':
            edges = np.array([DISCARD, 10, 20, 30, 40, 50, ti])
            G['bins_s'], G['binned'] = edges.tolist(), {}
            for j in (int(np.argmin(np.abs(E))), int(np.argmax(E))):
                G['binned']['%g' % E[j]] = {p: (np.histogram(np.concatenate([SP[g][0][j][c] for c in
                                                                            np.where(sel[p])[0]]), edges)[0] /
                                                np.diff(edges) / sel[p].sum()).tolist() for p in POPS}
    with open(os.path.join(out, 'steps6-8_population.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['grid', 'population', 'E_V_per_m', 'rate_hz_mean_of_cells', 'plv_mean_of_cells',
                    'plv_pooled_spikes', 'rayleigh_p_pooled', 'pooled_spikes_after_0.1s', 'cells_rayleigh_p_below_0.05'])
        w.writerows(rows)

    # step 9: per repetition the population mean rate
    f = os.path.join(res, 'grid_parallel_noisy.npz')
    S['inputs']['grid_parallel_noisy'] = sha1(f)
    with np.load(f, allow_pickle=False) as z:
        N = {k: z[k] for k in z.files}
    E9, R9 = N['E_fields'], N['rates'][0]                               # (21,), (21, n_reps, 48)
    n = R9.shape[1]
    j0 = int(np.argmin(np.abs(E9)))
    assert j0 == 0 and E9[0] == 0.0
    S['checks']['grid_parallel_noisy'] = dict(
        seeds_unique=bool(len(np.unique(N['seeds'])) == N['seeds'].size), n_reps=int(n), n_sims=int(N['seeds'].size),
        cell_type_equal=bool(np.array_equal(N['cell_type'], ct)), E0=float(E9[j0]),
        spikes_minus_rate_x_59p9_min=float(np.min(N['n_spikes'][0] - R9 * (ti - DISCARD))),
        spikes_minus_rate_x_59p9_max=float(np.max(N['n_spikes'][0] - R9 * (ti - DISCARD))))
    gpu['grid_parallel_noisy'] = float(N['gpu_seconds'])
    S['gpu_hours'] = {k: v / 3600.0 for k, v in gpu.items()}
    rows9 = []
    for p in POPS:
        y = R9[:, :, sel[p]].mean(axis=2)                                # (21, n_reps)
        m, sd = y.mean(axis=1), y.std(axis=1, ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        delta, dlo, dhi, pv = np.zeros(len(E9)), np.zeros(len(E9)), np.zeros(len(E9)), np.ones(len(E9))
        for j in range(1, len(E9)):
            a, b = y[j], y[j0]
            va, vb = a.var(ddof=1) / n, b.var(ddof=1) / n
            delta[j] = a.mean() - b.mean()
            hw = 0.0
            if va + vb > 0:
                df = (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (n - 1))
                hw = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
                pv[j] = stats.ttest_ind(a, b, equal_var=False).pvalue
            dlo[j], dhi[j] = delta[j] - hw, delta[j] + hw
        padj = np.ones(len(E9))
        padj[1:] = holm(pv[1:])
        silent = bool(np.ptp(y) == 0)
        x = np.repeat(E9, n)
        lr = None if silent else stats.linregress(x, y.ravel())
        tcrit = stats.t.ppf(0.975, x.size - 2)
        S['step9'][p] = dict(
            mean=m.tolist(), sd=sd.tolist(), ci95_half=half.tolist(), delta=delta.tolist(), delta_lo=dlo.tolist(),
            delta_hi=dhi.tolist(), p_welch=pv.tolist(), p_holm=padj.tolist(), silent=silent,
            n_fields_p_holm_below_0p05=int((padj[1:] < 0.05).sum()), n_fields_p_raw_below_0p05=int((pv[1:] < 0.05).sum()),
            slope_hz_per_vm=float(lr.slope) if lr else 0.0,
            slope_ci95=[float(lr.slope - tcrit * lr.stderr), float(lr.slope + tcrit * lr.stderr)] if lr else [0.0, 0.0],
            slope_p=float(lr.pvalue) if lr else 1.0, sd_at_0=float(sd[j0]),
            mdd_80pct_hz=float((Z_ALPHA + Z_POWER) * sd[j0] * np.sqrt(2.0 / n)),
            n_spikes_all=int(N['n_spikes'][0][:, :, sel[p]].sum()))
        for j in range(len(E9)):
            rows9.append([p, E9[j], m[j], sd[j], m[j] - half[j], m[j] + half[j], delta[j], dlo[j], dhi[j], pv[j],
                          padj[j]])
    with open(os.path.join(out, 'step9_noisy.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['population', 'E_V_per_m', 'rate_hz_mean_of_reps', 'sd_of_reps', 'ci95_lo', 'ci95_hi',
                    'change_from_0_hz', 'change_ci95_lo', 'change_ci95_hi', 'p_welch', 'p_holm'])
        w.writerows(rows9)
    S['step9']['E_fields'] = E9.tolist()
    S['iu_figures'] = iu_figures(run)

    plt.rcParams.update({'font.size': 9, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'text.color': INK,
                         'axes.titlesize': 10, 'legend.fontsize': 8, 'legend.frameon': False})
    # Figure A: rate and PLV of the pooled spikes against the field, steps 6-8
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, facecolor=SURFACE)
    for k, p in enumerate(POPS):
        for g in GRIDS:
            E, G = np.array(S['steps678'][g]['E_fields']), S['steps678'][g][p]
            axes[0, k].plot(E, G['rate'], color=COLOR[g], marker=MARKER[g], ms=3.5, lw=1.6, label=LABEL[g])
            axes[1, k].plot(E, [np.nan if v is None else v for v in G['plv_pooled']], color=COLOR[g],
                            marker=MARKER[g], ms=3.5, lw=1.6)
        top = max(1.0, max(max(S['steps678'][g][p]['rate']) for g in GRIDS))
        axes[0, k].set_ylim(-0.03 * top, 1.12 * top)
        axes[1, k].set_ylim(-0.03, 1.05)
        for row in (0, 1):
            ax = axes[row, k]
            style(ax)
            ax.set_xscale('symlog', linthresh=1.0, linscale=0.4)
            ax.set_xlim(-0.05, 900)
            ax.set_xticks([0, 1, 10, 100, 800])
            ax.set_xticklabels(['0', '1', '10', '100', '800'])
        axes[0, k].set_title('%s (%d cells)' % (p, S['n_cells'][p]))
        axes[1, k].set_xlabel('Field amplitude E (V/m)')
        th = ['none' if S['steps678'][g][p]['threshold_1hz'] is None else '%g V/m' % S['steps678'][g][p]['threshold_1hz']
              for g in GRIDS[:2]]
        axes[0, k].text(0.02, 0.97, 'no current, first field > 1 Hz:\nparallel %s; perpendicular %s' % tuple(th),
                        transform=axes[0, k].transAxes, va='top', fontsize=7.5, color=INK2)
        if all(v is None for g in GRIDS for v in S['steps678'][g][p]['plv_pooled']):
            axes[1, k].text(0.5, 0.5, 'fewer than 3 spikes at every field:\nno PLV', transform=axes[1, k].transAxes,
                            ha='center', va='center', fontsize=8, color=INK2)
    axes[0, 0].set_ylabel('Mean firing rate (Hz)')
    axes[1, 0].set_ylabel('PLV of the pooled spikes\nto the 20 Hz beat')
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.935, '60 s of TI at the 20 Hz beat, one simulation per field (rate and PLV after the first 0.1 s; '
             'no PLV where a population fired < 3 spikes)', ha='center', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, 'fig_A_rate_plv_vs_field')

    # Figure B: step 9, rate change from 0 V/m with 95% CI; the step-8 single simulations at the same fields
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), facecolor=SURFACE)
    Eb = np.array(S['steps678']['grid_parallel_baseline']['E_fields'])
    low = Eb <= E9.max() + 1e-9
    for k, p in enumerate(POPS):
        ax, T = axes[k], S['step9'][p]
        style(ax)
        d = np.array(T['delta'])
        err = np.vstack([d - np.array(T['delta_lo']), np.array(T['delta_hi']) - d])
        ax.axhline(0, color=AXIS, lw=1.0)
        ax.plot(Eb[low], np.array(S['steps678']['grid_parallel_baseline'][p]['rate_change'])[low],
                color=COLOR['grid_parallel_baseline'], marker=MARKER['grid_parallel_baseline'], ms=4.5, lw=0,
                mfc='none', mew=1.2, label=LABEL['grid_parallel_baseline'] + ': change from 0 V/m')
        ax.errorbar(E9, d, yerr=err, color=COLOR['noisy'], marker=MARKER['noisy'], ms=4.5, lw=0, elinewidth=1.4,
                    capsize=2, mec=INK2, mew=0.5, label=LABEL['noisy'] + ': change from 0 V/m with 95% CI')
        span = max(np.max(np.abs(np.concatenate([np.array(T['delta_lo']), np.array(T['delta_hi'])]))), 1e-12)
        for j in range(len(E9)):
            if T['p_holm'][j] < 0.05:
                ax.text(E9[j], T['delta_hi'][j] + 0.05 * span, '*', ha='center', color=INK, fontsize=10)
        if T['silent']:
            ax.set_ylim(-0.05, 0.05)
            txt = 'no spike after the first 0.1 s in any of the %s\nsimulations (step 9) or at any field (step 8)' % (
                '{:,}'.format(S['checks']['grid_parallel_noisy']['n_sims']))
        else:
            txt = ('slope %+.2g Hz per V/m, p = %.2g\n(95%% CI %.2g to %.2g)\nfields with Holm p < 0.05 (*): %d of %d\n'
                   '0 V/m: %.2f Hz, SD of the repetitions %.3f Hz\nsmallest change detectable (80%% power): %.3g Hz' % (
                       T['slope_hz_per_vm'], T['slope_p'], T['slope_ci95'][0], T['slope_ci95'][1],
                       T['n_fields_p_holm_below_0p05'], len(E9) - 1, T['mean'][0], T['sd_at_0'], T['mdd_80pct_hz']))
        ax.text(0.0, -0.25, txt, transform=ax.transAxes, va='top', ha='left', fontsize=7.5, color=INK2)
        ax.set_title('%s (%d cells)' % (p, S['n_cells'][p]))
        ax.set_xlabel('Field amplitude E (V/m)')
    axes[0].set_ylabel('Change in mean firing rate (Hz)')
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lb[::-1], loc='upper center', ncol=1, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.31, wspace=0.3)
    save(fig, out, 'fig_B_step9_rate_change')

    S['figures'] = ['fig_A_rate_plv_vs_field', 'fig_B_step9_rate_change']
    with open(os.path.join(out, 'summary.json'), 'x') as f:
        json.dump(S, f, indent=1, default=float)
    summary_md(S, out)
    print(out)
    return out


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
