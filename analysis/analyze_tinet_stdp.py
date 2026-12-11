#!/usr/bin/env python3
"""Analysis of the IU run of the FS-current + STDP network package (iu_hpc_vc2010net_stdp_2026_10_27): steps 6, 8 and
9 of a run folder made by its `tinet.py` (run_20261028_154109: Quartz H100, dt 0.001 ms; 1.168 nA per RS cell and
0.261 nA per FS cell in the burn-in and steps 8 and 9; STDP on the 228 RS->RS NetCons during the TI; 180 s of TI at
the 20 Hz beat, parallel field, log sweep 0-1000 V/m and its zoom). Reads the run folder (never writes it) and writes
a new folder OUT_BASE/analysis_YYYYMMDD_HHMMSS/ (OUT_BASE: the folder that holds the run, unless given) with
summary.md, summary.json, tables (CSV) and figures (PNG and PDF); a copy of this script goes with them.
  checks      the merged files against their chunks and their own spike arrays (pointers, counts, time range; rate,
              PLV and Rayleigh p of every cell recomputed with the package's analysis_duration: spikes after 0.1 s
              / 179.9 s; vector strength to the beat); the noisy grid's seeds; the STDP outputs against each other
              (first and last recorded mean, the per-simulation measures, 0 <= w <= w_max w0); a CPU replay of the
              STDP rule from the GPU's own spikes for every simulation of steps 6 and 8 (tinet.stdp_replay's rule,
              event-driven, on the kernel's time grid; step 8 with the burn-in's spikes before the onset); the zoom
              fields recomputed from the coarse rates with zoom.json's rule; burn-in, dt check, job logs, figures;
  steps 6, 8  per field: population mean rate, PLV of the pooled spikes with its Rayleigh p (fewer than 3 spikes: no
              value), cells with Rayleigh p < 0.05, first field above 1 Hz, mean RS->RS weight; step 8 also the rates
              in 5-s bins (RS, LTS, FS and the FS cell with the highest burn-in rate) and a split of the bins of the
              fields up to 200 V/m into two RS-rate sub-states at the least-populated 0.5-Hz bin between the two
              highest bins on either side of the median of their histogram;
  step 9      per repetition the population mean rate and the change of the mean RS->RS weight; per field mean, SD,
              95% CI, change from 0 V/m with Welch's t test (Holm over the 18 nonzero fields) and Mann-Whitney U (a
              check that needs no normality), the slope over 0-2 V/m, the smallest change detectable with 80% power
              at alpha 0.05 (two-sided, normal approximation), the weight change over the last 60 s.
Usage: NUMBA_CACHE_DIR=<temp> MPLCONFIGDIR=<temp> python3 -B analyze_tinet_stdp.py RUN_DIR [OUT_BASE]
"""
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402
from scipy import stats  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), 'network')   # the B2 package's model/ files: network/ and neuron/
sys.path[:0] = [PKG, os.path.join(os.path.dirname(HERE), 'neuron')]
from analysis_duration import compute_firing_rate, compute_plv  # noqa: E402
import vc2010_gpu as g0  # noqa: E402
import vc2010_gpu_burnin_stdp as gb  # noqa: E402
from numba import njit  # noqa: E402

POPS = ('RS', 'FS', 'LTS')                      # cell_type 0, 1, 2 (the package's POPS)
GRIDS = ('grid_parallel', 'grid_parallel_baseline')
STEP = {'grid_parallel': 6, 'grid_parallel_baseline': 8, 'noisy': 9}
LABEL = {'grid_parallel': 'no current (step 6)', 'grid_parallel_baseline': 'currents, no noise (step 8)',
         'noisy': 'currents + noise, mean of 100 reps (step 9)'}
# dataviz reference palette as in analyze_tinet60.py (categorical slots in fixed order; every series also
# has its own marker and the numbers are in the tables)
COLOR = {'grid_parallel': '#2a78d6', 'grid_parallel_baseline': '#1baf7a', 'noisy': '#eda100'}
MARKER = {'grid_parallel': 'o', 'grid_parallel_baseline': '^', 'noisy': 'D'}
SUB = {False: '#2a78d6', True: '#eb6834'}       # step-8 RS-rate sub-states: low, high
INK, INK2, MUTED, GRIDC, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
DISCARD = 0.1
BIN_S = 5.0                                     # step-8 rate bins (s)
SUB_MAX_E = 200.0                               # step-8 fields of the sub-state histogram (at 500 and 1000 V/m the
                                                # field itself raises the LTS and FS rates)
SHOW9 = (0.0, 100.0, 200.0, 316.0, 429.0, 500.0, 1000.0)    # step-9 weight time courses drawn in figure D
REPLAY_TOL = 1e-9                               # replay vs GPU, in units of the mean initial weight
Z_ALPHA, Z_POWER = stats.norm.ppf(0.975), stats.norm.ppf(0.8)
PREV = os.path.join(os.environ.get('TINET60_ANALYSIS', '-'), 'summary.json')   # optional: the B1 analysis folder      # the 60-s run's analysis
PREV_DT = os.path.join(os.environ.get('TINET60_RUN', '-'), 'results', 'dtcheck_field_on.npz')   # optional: the B1 run


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def jdefault(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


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


EE = ('ee_mean', 'ee_final', 'ee_mean_dw', 'ee_std_dw', 'ee_mean_rel_dw', 'ee_frac_pot', 'ee_frac_dep')


def chunks_grid(res, g, d, sp, st):
    """The merged grid against its coarse and zoom chunks: fields, per-cell arrays, STDP outputs, spike trains."""
    E, z, nc = d['E_fields'], d['is_zoom'], d['rate'].shape[2]
    keys = ('rate', 'plv', 'phase', 'pval', 'n_spikes', 't_on_ms') + EE
    out, secs = {}, []
    for stage, name, idx, fields in (('coarse', g + '_000', np.flatnonzero(~z), st['fields'][g]),
                                     ('zoom', g + '_zoom_000', np.flatnonzero(z), st['zoom_fields'][g])):
        with np.load(os.path.join(res, 'grid_chunks', name + '.npz'), allow_pickle=False) as c:
            ptr, t = c['spike_ptr'], c['spike_t']
            out[stage] = dict(
                chunk=name, stage_ok=bool(str(c['stage']) == stage), n_fields=int(len(idx)),
                fields_equal=bool(np.array_equal(E[idx], np.asarray(fields, float))),
                arrays_equal=bool(all(np.array_equal(c[k], d[k][0][idx]) for k in keys)),
                ee_t_spec_equal=bool(np.array_equal(c['ee_t'], d['ee_t']) and np.array_equal(c['ee_spec'], d['ee_spec'])),
                trains_equal=bool(all(np.array_equal(t[ptr[i * nc + cc]:ptr[i * nc + cc + 1]], sp[0][j][cc])
                                      for i, j in enumerate(idx) for cc in range(nc))))
            secs.append(float(c['gpu_seconds']))
    out['gpu_seconds_equal'] = bool(np.array_equal(np.array(secs), d['chunk_gpu_seconds']) and
                                    abs(sum(secs) - float(d['gpu_seconds'])) < 1e-6)
    return out


def chunks_noisy(res, N):
    """The merged noisy grid against its chunks (matched by their seeds)."""
    files = sorted(glob.glob(os.path.join(res, 'noisy_chunks', '*.npz')))
    keys = ('rates', 'n_spikes', 'spike_time_sum') + EE
    nf = N['rates'].shape[1]
    hit, ok, secs = np.zeros(nf, int), True, 0.0
    for f in files:
        with np.load(f, allow_pickle=False) as c:
            js = [j for j in range(nf) if np.array_equal(N['seeds'][0, j], c['seeds'])]
            if len(js) != 1:
                ok = False
                continue
            j = js[0]
            hit[j] += 1
            ok = ok and bool(str(c['stage']) == ('zoom' if N['is_zoom'][j] else 'coarse')) and \
                all(np.array_equal(c[k], N[k][0, j]) for k in keys) and np.array_equal(c['ee_spec'], N['ee_spec'])
            secs += float(c['gpu_seconds'])
    return dict(n_chunks=len(files), each_field_once=bool(np.all(hit == 1)), arrays_equal=bool(ok),
                gpu_seconds_equal=bool(abs(secs - float(N['gpu_seconds'])) < 1e-6 and
                                       abs(float(N['chunk_gpu_seconds'].sum()) - secs) < 1e-6))


def stdp_consistency(d, ti, st):
    """The STDP outputs of a merged file against each other (absolute differences in uS)."""
    w0, wf, em = d['ee_spec'], d['ee_final'], d['ee_mean']
    dw = wf - w0
    rel = float(d['dw_rel'])
    wx = float(st['stdp']['w_max']) * w0
    return dict(
        ee_t_ok=bool(np.array_equal(d['ee_t'], np.arange(len(d['ee_t']), dtype=float) * float(st['stdp']['record_s']))
                     and float(d['ee_t'][-1]) == ti),
        first_minus_initial_mean=float(np.max(np.abs(em[..., 0] - w0.mean()))),
        last_minus_final_mean=float(np.max(np.abs(em[..., -1] - wf.mean(axis=-1)))),
        mean_dw=float(np.max(np.abs(d['ee_mean_dw'] - dw.mean(axis=-1)))),
        std_dw=float(np.max(np.abs(d['ee_std_dw'] - dw.std(axis=-1)))),
        mean_rel_dw=float(np.max(np.abs(d['ee_mean_rel_dw'] - (dw / w0).mean(axis=-1)))),
        frac_pot=float(np.max(np.abs(d['ee_frac_pot'] - (dw > rel * w0).mean(axis=-1)))),
        frac_dep=float(np.max(np.abs(d['ee_frac_dep'] - (dw < -rel * w0).mean(axis=-1)))),
        n_below_0=int((wf < 0).sum()), n_above_wmax=int((wf > wx * (1 + 1e-12)).sum()),
        spec_range_ok=bool(float(w0.min()) == st['stdp']['w0_range_uS'][0] and
                           float(w0.max()) == st['stdp']['w0_range_uS'][1] and len(w0) == st['stdp']['n_netcons']))


@njit(cache=False)
def grid_map(t_on, dt, n_ti, s, mode, eps):
    """Steps of the kernel's TI time grid (t += dt/2 twice per step from t_on, as tinet.stdp_replay) for the sorted
    times s. mode 0, spike times: the step whose end + eps lies within dt/4 (and that exact time, as the GPU records
    it); mode 1, event times: the first step whose end + dt/2 is at or after the event (the delivery rule). n_ti:
    after the TI."""
    half = 0.5 * dt
    out = np.full(len(s), n_ti, np.int64)
    ex = np.zeros(len(s))
    tn = t_on
    k = 0
    m = len(s)
    for n in range(n_ti):
        if k >= m:
            break
        h = tn + half
        tn = h + half
        thr = tn + eps + 0.25 * dt if mode == 0 else tn + half
        while k < m and s[k] <= thr:
            out[k] = n
            ex[k] = tn + eps
            k += 1
    return out, ex


@njit(cache=False)
def replay_core(step, kind, who, inc_ptr, inc_idx, post, eap, eam, ewx, w0, edec, n_ti, rec, n_cells):
    """tinet.stdp_replay in event-driven form: items sorted by step with the post spikes (kind 0: post trace += 1,
    potentiation of the cell's incoming NetCons with their pre traces before the step's decay) before the deliveries
    (kind 1: pre trace += 1, depression with the post trace after the decay); the traces decay by edec per step
    (here edec**k between items). Mean weight at 0, rec, 2 rec, ... steps and at the end; final weights."""
    E = len(w0)
    w = w0.copy()
    pr = np.zeros(E)
    mpr = np.full(E, -1, np.int64)              # step after whose decay pr[e] holds
    po = np.zeros(n_cells)
    mpo = np.full(n_cells, -1, np.int64)
    nrec = n_ti // rec + (1 if n_ti % rec else 0) + 1
    ser = np.empty(nrec)
    ser[0] = w.mean()
    k = 1
    for i in range(len(step)):
        n = step[i]
        while k < nrec - 1 and k * rec - 1 < n:
            ser[k] = w.mean()
            k += 1
        if kind[i] == 0:
            c = who[i]
            ps = po[c] * edec ** (n - 1 - mpo[c]) + 1.0
            for q in range(inc_ptr[c], inc_ptr[c + 1]):
                e = inc_idx[q]
                x = w[e] + eap[e] * (pr[e] * edec ** (n - 1 - mpr[e]))
                w[e] = x if x < ewx[e] else ewx[e]
            po[c] = ps * edec
            mpo[c] = n
        else:
            e = who[i]
            pr[e] = pr[e] * edec ** (n - mpr[e]) + 1.0
            mpr[e] = n
            c = post[e]
            x = w[e] - eam[e] * (po[c] * edec ** (n - mpo[c]))
            w[e] = x if x > 0.0 else 0.0
    while k < nrec:
        ser[k] = w.mean()
        k += 1
    return ser, w


def replay_grid(d, sp, tab, ncd, burn, dt, ti, rec_s, tau):
    """The STDP rule replayed from each simulation's spikes (TI spikes from the merged file, put back on the kernel's
    grid; for a burned-in grid the burn-in's spikes before the onset); per field the largest |replay - GPU| of the
    mean-weight series and of the final weights in units of the mean initial weight."""
    nb, nf, nc = d['rate'].shape
    n_ti, rec = int(round(ti * 1e3 / dt)), int(round(rec_s * 1e3 / dt))
    ne = len(tab['ee'])
    post = tab['post'].astype(np.int64)
    pre = tab['pre']
    inc_ptr = np.concatenate([[0], np.cumsum(np.bincount(post, minlength=nc))]).astype(np.int64)
    inc_idx = np.argsort(post, kind='stable').astype(np.int64)
    eap, eam, ewx = (np.ascontiguousarray(tab[k][:ne], dtype=np.float64) for k in ('EAP', 'EAM', 'EWX'))
    w0 = np.ascontiguousarray(tab['W0'], dtype=np.float64)
    edec = math.exp(-dt / tau)
    burned = bool(d['burned_in'])
    rows = []
    for j in range(nf):
        ton = float(d['t_on_ms'][0, j])
        if burned:
            assert ton == float(d['burnin_t_end_ms']), 'a settle between the burn-in and the TI: spikes not saved'
        tr = [sp[0][j][c] * 1e3 + ton for c in range(nc)]
        allc = np.concatenate([np.full(len(x), c, np.int64) for c, x in enumerate(tr)])
        o = np.argsort(np.concatenate(tr), kind='stable')
        alls = np.concatenate(tr)[o]
        stp, ex = grid_map(ton, dt, n_ti, alls, 0, g0.SPIKE_EPS)
        assert np.all(stp < n_ti)
        dev = float(np.max(np.abs(ex - alls))) if len(alls) else 0.0
        ex_c = [ex[allc[o] == c] for c in range(nc)]
        st_c = [stp[allc[o] == c] for c in range(nc)]
        steps, kinds, whos = [], [], []
        for c in np.unique(post):
            steps.append(st_c[c])
            kinds.append(np.zeros(len(st_c[c]), np.int8))
            whos.append(np.full(len(st_c[c]), c, np.int64))
        tes, es = [], []
        for e in range(ne):
            p = pre[e]
            s = np.concatenate([burn['t'][burn['ptr'][p]:burn['ptr'][p + 1]], ex_c[p]]) if burned else ex_c[p]
            te = s + ncd[e]
            te = te[te > ton + .5 * dt]
            tes.append(te)
            es.append(np.full(len(te), e, np.int64))
        te, ew = np.concatenate(tes), np.concatenate(es)
        o2 = np.argsort(te, kind='stable')
        dst, _ = grid_map(ton, dt, n_ti, te[o2], 1, 0.0)
        ok = dst < n_ti
        steps.append(dst[ok])
        kinds.append(np.ones(int(ok.sum()), np.int8))
        whos.append(ew[o2][ok])
        st_, ki, wh = np.concatenate(steps), np.concatenate(kinds), np.concatenate(whos)
        oo = np.lexsort((wh, ki, st_))
        ser, w = replay_core(st_[oo], ki[oo], wh[oo], inc_ptr, inc_idx, post, eap, eam, ewx, w0, edec, n_ti, rec, nc)
        m0 = float(w0.mean())
        rows.append(dict(E=float(d['E_fields'][j]), n_events=int(ok.sum()), n_rs_spikes=int((ki == 0).sum()),
                         spike_grid_dev_ms=dev,
                         series_dev_rel=float(np.max(np.abs(ser - d['ee_mean'][0, j])) / m0)
                         if len(ser) == d['ee_mean'].shape[-1] else float('inf'),
                         final_dev_rel=float(np.max(np.abs(w - d['ee_final'][0, j])) / m0)))
    return rows


def zoom_plan(E, rates, dhz, n_per):
    """zoom.json's rule: per population the first coarse field whose rate differs from that at 0 V/m by more than
    dhz; n_per fields between the coarse field below it and it, log-spaced (linear above 0 V/m), 3 significant
    digits; an interval counts once."""
    o = np.argsort(E)
    E, rates = np.asarray(E)[o], np.asarray(rates)[o]
    iv = []
    for k in range(rates.shape[1]):
        ch = np.abs(rates[:, k] - rates[0, k]) > dhz
        ch[0] = False
        if ch.any():
            j = int(np.argmax(ch))
            if (E[j - 1], E[j]) not in iv:
                iv.append((float(E[j - 1]), float(E[j])))
    zf = []
    for lo, hi in sorted(iv):
        x = [lo + (hi - lo) * q / (n_per + 1) for q in range(1, n_per + 1)] if lo == 0 else \
            [lo * (hi / lo) ** (q / (n_per + 1)) for q in range(1, n_per + 1)]
        zf += [float('%.3g' % v) for v in x]
    return sorted(iv), zf


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def onset(E, ok):
    """Smallest field above 0 V/m from which `ok` holds at every higher field (None if there is none)."""
    for k in range(len(E)):
        if E[k] > 0 and np.all(ok[k:]):
            return float(E[k])
    return None


def two_groups(a, b):
    """Welch's t test and Mann-Whitney U of a against b; the difference of the means with its Welch 95% CI."""
    n1, n2 = len(a), len(b)
    va, vb = a.var(ddof=1) / n1, b.var(ddof=1) / n2
    dlt = float(a.mean() - b.mean())
    if va + vb == 0:
        return dlt, dlt, dlt, 1.0, 1.0
    df = (va + vb) ** 2 / (va ** 2 / (n1 - 1) + vb ** 2 / (n2 - 1))
    hw = float(stats.t.ppf(0.975, df) * np.sqrt(va + vb))
    return (dlt, dlt - hw, dlt + hw, float(stats.ttest_ind(a, b, equal_var=False).pvalue),
            float(stats.mannwhitneyu(a, b, alternative='two-sided').pvalue))


def log_scan(run):
    """Job logs: segments that ended with exit 0 / exit 3 (stopped for the time limit, continued), tracebacks; the
    prep job's start and the finish job's end."""
    files = sorted(glob.glob(os.path.join(run, 'logs', '*.out')))
    txt = {os.path.basename(f): open(f, errors='replace').read() for f in files}
    done = sum(len(re.findall(r'done \(exit 0\)', t)) for t in txt.values())
    other = sorted(set(m for t in txt.values() for m in re.findall(r'done \(exit ([1-9][0-9]*)\)', t)))
    stops = sum(len(re.findall(r'checkpoint saved; exit 3', t)) for t in txt.values())
    tb = sum(t.count('Traceback') for t in txt.values())

    def when(pattern, names):
        for n in names:
            m = re.search(pattern, txt[n])
            if m:
                return datetime.strptime(re.sub(r' [A-Z]{3,4} ', ' ', m.group(1)), '%a %b %d %H:%M:%S %Y')
        return None
    t0 = when(r'^tinet job \d+ on \S+, (.+)', [n for n in txt if n.startswith('prep_')])
    t1 = None
    for n in [n for n in txt if n.startswith('finish_')]:
        for m in re.finditer(r'job \d+ done \(exit 0\), (.+)', txt[n]):
            t1 = datetime.strptime(re.sub(r' [A-Z]{3,4} ', ' ', m.group(1).strip()), '%a %b %d %H:%M:%S %Y')
    return dict(n_logs=len(files), segments_exit0=done, other_exit_codes=other, time_limit_stops=stops,
                tracebacks=tb, prep_start=str(t0) if t0 else None, finish_end=str(t1) if t1 else None,
                wall_h=(t1 - t0).total_seconds() / 3600.0 if t0 and t1 else None)


def iu_figures(run):
    dirs = sorted(x for x in os.listdir(run) if x.startswith('figures_'))
    return {d: dict(png=sum(f.endswith('.png') for f in os.listdir(os.path.join(run, d))),
                    pdf=sum(f.endswith('.pdf') for f in os.listdir(os.path.join(run, d)))) for d in dirs}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


def xsym(ax):
    ax.set_xscale('symlog', linthresh=0.01, linscale=0.35)
    ax.set_xlim(-0.002, 1400)
    ax.set_xticks([0, 0.01, 0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(['0', '0.01', '0.1', '1', '10', '100', '1000'])
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, '%s.%s' % (name, ext)), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def g3(x):
    return '%.3g' % x


def fp(p):
    return '%.2g' % p if p >= 1e-4 else '%.1e' % p


def fe(x):
    return '%g' % x


def sgn(x, f='%+.2f'):
    return f % x


def summary_md(S, out):
    st, C, P9, W9, s8 = S['settings'], S['checks'], S['step9'], S['weights9'], S['step8_substates']
    G6, G8 = S['steps68']['grid_parallel'], S['steps68']['grid_parallel_baseline']
    E6, E8, E9 = np.array(G6['E_fields']), np.array(G8['E_fields']), np.array(P9['E_fields'])
    gh = S['gpu_hours']
    L = ['# Analysis of %s' % os.path.basename(S['run']), '',
         'Run folder: `%s` (copied from IU); package `iu_hpc_vc2010net_stdp_2026_10_27`. dt %g ms; %g nA per RS cell and '
         '%g nA per FS cell (burn-in, steps 8 and 9); STDP on the %d RS->RS NetCons (%d cell pairs) during the TI of '
         'steps 6, 8 and 9, from the spec weights (mean %.4f nS; A+ %g%% and A- %g%% of each initial weight, w_max %g x, '
         'tau %g ms); %g s of TI per simulation at the %g Hz beat (f1 1000 Hz), parallel field; coarse fields %s V/m '
         'and the zoom fields (step 6: %s; step 8: %s; step 9: %s V/m); step 9: %d repetitions per field, OU noise %g nA '
         'with tau %g ms at every cell. On IU from the prep job\'s start (%s) to the finish job\'s end (%s): %.1f h. GPU '
         'hours on the H100 (from the merged files): step 6 %.2f, step 8 %.2f, step 9 %.1f, burn-in %.2f, dt check %.3f; '
         'in all %.1f.' % (
             S['run'], st['dt_ms'], st['i_inject_nA'], st['i_fs_nA'], st['stdp']['n_netcons'], st['stdp']['n_pairs'],
             S['w0_mean_nS'], 100 * st['stdp']['a_plus'], 100 * st['stdp']['a_minus'], st['stdp']['w_max'],
             st['stdp']['tau_ms'], st['ti_duration_s'], st['beats_hz'][0], ', '.join(fe(x) for x in st['fields']['noisy']),
             ', '.join(fe(x) for x in st['zoom_fields']['grid_parallel']),
             ', '.join(fe(x) for x in st['zoom_fields']['grid_parallel_baseline']),
             ', '.join(fe(x) for x in st['zoom_fields']['noisy']), st['n_reps'], st['noise_amp'], st['noise_tau'],
             C['logs']['prep_start'], C['logs']['finish_end'], C['logs']['wall_h'], gh['grid_parallel'],
             gh['grid_parallel_baseline'], gh['grid_parallel_noisy'], gh['burn-in'], gh['dt check'], sum(gh.values())),
         '',
         'Rate: spikes after the first 0.1 s of TI divided by %.1f s. PLV: vector strength of the spike phases relative '
         'to the 20 Hz beat (same 0.1 s left out), with the Rayleigh p of `compute_plv`. Population rates are means over '
         'the population\'s cells (36 RS, 6 FS, 6 LTS); the population PLV is that of the pooled spikes. Weight change: '
         'the mean weight of the 228 RS->RS NetCons after 180 s of TI relative to its initial value, in %%. Step 9 saved '
         'no spike times (rates and weights only), so it has no PLV and no time course of the rates.' % (
             st['ti_duration_s'] - DISCARD), '']

    # in brief
    b6 = S['step6']
    L += ['## In brief', '']
    L.append('- Checks: ' + ('all %d checks below passed' % C['n_checks'] if C['all_passed'] else
                             'NOT all checks passed (see Checks)') + ' (merged files equal their chunks; rates, PLV and p recomputed from the '
             'spike times; STDP outputs consistent; the GPU\'s weights of all %d simulations of steps 6 and 8 reproduced '
             'by a CPU replay of the rule from their own spikes to within %.1e of the mean initial weight; the zoom fields '
             'follow from the coarse rates). The prep\'s field-on dt check failed at %d of %d points (reported only, as '
             'decided 2026-10-21): %s%s.' % (
                 C['replay']['n_sims'], C['replay']['max_dev_rel'], C['dtcheck']['n_points'] - C['dtcheck']['n_ok'],
                 C['dtcheck']['n_points'], C['dtcheck']['failing'],
                 '; the same point fails, with the same counts, in the 60-s run' if C['dtcheck']['identical_to_60s_run']
                 else ''))
    bi = S['burn_in']
    L.append('- Burn-in (no STDP, last 5 s): RS %.2f Hz (cells %.1f-%.1f Hz), FS %.2f Hz, LTS %.2f Hz; the only FS cell '
             'above 1 Hz is cell %d (%.1f Hz; the next highest %.1f Hz).' % (
                 bi['burnin_rs_rate'], bi['burnin_rs_rate_min'], bi['burnin_rs_rate_max'], bi['burnin_fs_rate'],
                 bi['burnin_lts_rate'], bi['fs_marker'], bi['fs_marker_rate'], bi['fs_next_rate']))
    L.append('- Step 6 (no current): no cell fires up to %s V/m. First spikes at %s V/m (%d spikes, %d of them in the '
             'first 0.1 s). LTS exceed 1 Hz from %s V/m (%s Hz there, PLV %s), RS from %s V/m (%s Hz), FS from %s V/m '
             '(%s Hz). The RS->RS weights stay at their initial values where no RS cell fires (%s); they fall by %s%% to '
             '%s%% at %s V/m.' % (
                 fe(b6['last_silent_field']), fe(b6['first_spike_field']), b6['n_spikes_first_field'],
                 b6['n_first0p1_first_field'], fe(G6['LTS']['threshold_1hz']),
                 g3(G6['LTS']['rate'][int(np.argmin(np.abs(E6 - G6['LTS']['threshold_1hz'])))]),
                 g3(G6['LTS']['plv_pooled'][int(np.argmin(np.abs(E6 - G6['LTS']['threshold_1hz'])))]),
                 fe(G6['RS']['threshold_1hz']),
                 g3(G6['RS']['rate'][int(np.argmin(np.abs(E6 - G6['RS']['threshold_1hz'])))]),
                 fe(G6['FS']['threshold_1hz']),
                 g3(G6['FS']['rate'][int(np.argmin(np.abs(E6 - G6['FS']['threshold_1hz'])))]),
                 'exactly, at %d of %d fields' % (b6['n_unchanged'], len(E6)), '%.2f' % -b6['dw_min_pct'],
                 '%.2f' % -b6['dw_max_pct'],
                 ', '.join(fe(x) for x in b6['changed_fields'])))
    hb, gr, mx = s8['hist'], s8['groups'], s8['max_0_200']
    L.append('- Step 8 (currents, no noise, one simulation per field): the RS rate in 5-s bins is bimodal. Of the %d bins '
             'of the %d simulations at 0-%s V/m, %d are at or above %.2f Hz (mean RS %.2f Hz, LTS %.2f Hz, FS cell %d '
             '%.2f Hz) and %d below (RS %.2f, LTS %.2f, FS cell %d %.2f Hz); the least-populated 0.5-Hz bin between the '
             'two modes holds %d. %d simulations stay at the high level (at least 90%% of their bins; RS %.2f-%.2f Hz, '
             'LTS %.2f-%.2f Hz), %d at the low level (at most 10%%; RS %.2f-%.2f Hz, LTS %.2f-%.2f Hz), and %d switch '
             '(%s V/m). The level does not follow the field (RS %s), so the changes from 0 V/m at 0.0167-%s V/m (RS %s '
             'to %s Hz, LTS %s to %s Hz) do not grow with the field. This is what met the zoom rule\'s 1-Hz criterion '
             'at 0.1 V/m (RS %s Hz) and sent the step-8 zoom to 0-0.1 V/m. At 500 and 1000 V/m the field raises LTS to '
             '%.1f and %.1f Hz (0-%s V/m: at most %.1f Hz) and FS to %.2f and %.2f Hz (at most %.2f Hz), and the pooled '
             'RS spikes lock to the beat (PLV %.2f and %.2f; at 0-%s V/m at most %.2f).' % (
                 hb['n_bins'], hb['n_fields'], fe(SUB_MAX_E), hb['n_high'], hb['threshold_hz'], hb['high']['RS'],
                 hb['high']['LTS'], bi['fs_marker'], hb['high']['FS_marker'], hb['n_bins'] - hb['n_high'],
                 hb['low']['RS'], hb['low']['LTS'], bi['fs_marker'], hb['low']['FS_marker'], hb['min_count'],
                 gr['high']['n'], gr['high']['RS'][0], gr['high']['RS'][1], gr['high']['LTS'][0], gr['high']['LTS'][1],
                 gr['low']['n'], gr['low']['RS'][0], gr['low']['RS'][1], gr['low']['LTS'][0], gr['low']['LTS'][1],
                 gr['mixed']['n'], ' and '.join(fe(x) for x in gr['mixed']['fields']),
                 ', '.join('%s V/m %.2f Hz' % (fe(E8[j]), G8['RS']['rate'][j]) for j in range(len(E8))
                           if E8[j] <= 2.0 + 1e-9), fe(SUB_MAX_E),
                 sgn(s8['change_range']['RS'][0]), sgn(s8['change_range']['RS'][1]),
                 sgn(s8['change_range']['LTS'][0]), sgn(s8['change_range']['LTS'][1]), sgn(s8['change_at_0p1']['RS']),
                 G8['LTS']['rate'][int(np.argmin(np.abs(E8 - 500)))], G8['LTS']['rate'][int(np.argmin(np.abs(E8 - 1000)))],
                 fe(SUB_MAX_E), mx['LTS'], G8['FS']['rate'][int(np.argmin(np.abs(E8 - 500)))],
                 G8['FS']['rate'][int(np.argmin(np.abs(E8 - 1000)))], mx['FS'],
                 G8['RS']['plv_pooled'][int(np.argmin(np.abs(E8 - 500)))],
                 G8['RS']['plv_pooled'][int(np.argmin(np.abs(E8 - 1000)))], fe(SUB_MAX_E), mx['plv_RS']))
    assert s8['hist']['low']['RS'] < P9['RS']['rep_min_0'] and P9['RS']['rep_max_0'] < s8['hist']['high']['RS']
    parts = []
    for p in POPS:
        T = P9[p]
        on = T['onset_holm']
        parts.append('%s %.2f Hz at 0 V/m (SD of the reps %.3f), Holm p < 0.05 at every field from %s V/m%s, change > 1 '
                     'Hz from %s V/m' % (
                         p, T['mean'][0], T['sd_at_0'], fe(on) if on is not None else 'none',
                         (' (also at %s V/m)' % ', '.join(fe(x) for x in T['holm_below_onset'])) if T['holm_below_onset']
                         else '', fe(T['first_change_above_1hz']) if T['first_change_above_1hz'] is not None else 'none'))
    j500, j1000 = int(np.argmin(np.abs(E9 - 500))), int(np.argmin(np.abs(E9 - 1000)))
    raw = ['%s at %s V/m' % (p, ', '.join(fe(x) for x in P9[p]['raw_below_onset'])) for p in POPS
           if P9[p]['raw_below_onset']]
    L.append('- Step 9 (currents and noise, 100 repetitions per field): %s. At 200 V/m the change is RS %s, FS %s, LTS %s '
             'Hz; at 500 V/m %s, %s, %s Hz; at 1000 V/m %s, %s, %s Hz. Below the first Holm-significant field no field '
             'differs from 0 V/m after the correction (uncorrected p < 0.05: %s); over 0-2 V/m the slopes are RS %s Hz '
             'per V/m (p = %s) and LTS %s (p = %s). A change of %s Hz (RS), %s Hz (FS) or %s Hz (LTS) between one field '
             'and 0 V/m would have been detected with 80%% power. %s Every repetition\'s RS rate at 0 V/m (%.2f-%.2f Hz) '
             'lies between the mean RS rates of the two step-8 levels (%.2f and %.2f Hz).' % (
                 '; '.join(parts), sgn(P9['RS']['delta'][int(np.argmin(np.abs(E9 - 200)))]),
                 sgn(P9['FS']['delta'][int(np.argmin(np.abs(E9 - 200)))]),
                 sgn(P9['LTS']['delta'][int(np.argmin(np.abs(E9 - 200)))]), sgn(P9['RS']['delta'][j500]),
                 sgn(P9['FS']['delta'][j500]), sgn(P9['LTS']['delta'][j500]), sgn(P9['RS']['delta'][j1000]),
                 sgn(P9['FS']['delta'][j1000]), sgn(P9['LTS']['delta'][j1000]), '; '.join(raw) or 'none',
                 '%+.2g' % P9['RS']['slope_0_2'], fp(P9['RS']['slope_0_2_p']), '%+.2g' % P9['LTS']['slope_0_2'],
                 fp(P9['LTS']['slope_0_2_p']), g3(P9['RS']['mdd_80pct_hz']), g3(P9['FS']['mdd_80pct_hz']),
                 g3(P9['LTS']['mdd_80pct_hz']),
                 'Mann-Whitney U (Holm) marks the same fields as Welch\'s test.' if P9['mwu_same_fields'] else
                 'Mann-Whitney U (Holm) does NOT mark the same fields as Welch\'s test (see step9_noisy.csv).',
                 P9['RS']['rep_min_0'], P9['RS']['rep_max_0'], s8['hist']['low']['RS'], s8['hist']['high']['RS']))
    L.append('- STDP, step 9: at 0 V/m the mean RS->RS weight (mean of the reps) peaks at %+.1f%% at %g s and then '
             'declines; after 180 s it is %+.2f%% (SD of the reps %.2f%%; range %+.1f%% '
             'to %+.1f%%); %.0f%% of the NetCons ended potentiated, %.0f%% depressed, %.0f%% at w_max and %.0f%% at 0 '
             '(means over the reps; the same NetCons tend to potentiate: %d of %d in at least 90%% of the reps, '
             '%d in at most 10%%). The change differs from that at 0 V/m (Holm p < 0.05) at every field from %s V/m%s: '
             '%+.2f%% at %s, %+.2f%% at 500 and %+.2f%% at 1000 V/m. Over the last 60 s (120-180 s) the mean weight at 0 '
             'V/m changed by %+.2f%% (95%% CI %+.2f to %+.2f)%s.' % (
                 W9['peak_0'], W9['peak_t_0'], W9['mean'][0], W9['sd'][0], W9['min'][0], W9['max'][0],
                 100 * W9['frac_pot'][0], 100 * W9['frac_dep'][0],
                 100 * W9['frac_wmax'][0], 100 * W9['frac_zero'][0], W9['n_netcon_pot90'], st['stdp']['n_netcons'],
                 W9['n_netcon_pot10'], fe(W9['onset_holm']) if W9['onset_holm'] else 'none',
                 (' (also at %s V/m)' % ', '.join(fe(x) for x in W9['holm_below_onset'])) if W9['holm_below_onset'] else '',
                 W9['mean'][int(np.argmin(np.abs(E9 - W9['onset_holm'])))] if W9['onset_holm'] else float('nan'),
                 fe(W9['onset_holm']) if W9['onset_holm'] else '-', W9['mean'][j500], W9['mean'][j1000],
                 W9['drift_mean'][0], W9['drift_lo'][0], W9['drift_hi'][0],
                 ': not yet at a steady state' if W9['drift_hi'][0] < 0 or W9['drift_lo'][0] > 0 else ''))
    L.append('- STDP, step 8: the single simulations at 0-%s V/m end between %+.1f%% and %+.1f%% (high RS level in the '
             'last 30 s: %+.1f%% to %+.1f%%; low: %+.1f%% to %+.1f%%): the two RS levels do not separate by the mean '
             'weight; '
             '%+.1f%% at 500 and %+.1f%% at 1000 V/m.' % (
                 fe(SUB_MAX_E), s8['dw_range_all'][0], s8['dw_range_all'][1], s8['dw_range_high'][0],
                 s8['dw_range_high'][1], s8['dw_range_low'][0], s8['dw_range_low'][1],
                 G8['dw_pct'][int(np.argmin(np.abs(E8 - 500)))], G8['dw_pct'][int(np.argmin(np.abs(E8 - 1000)))]))
    pv = S.get('previous_60s_run')
    if pv:
        L.append('- For comparison, the 60-s run without STDP and FS current (1.15515 nA per RS cell; `%s`): step-8 '
                 'single simulations at 0.1-2 V/m within %+.3f to %+.3f Hz (RS) and %+.3f to %+.3f Hz (LTS) of 0 V/m; '
                 'step-9 SD of the repetitions at 0 V/m %.3f Hz (RS) and %.3f Hz (LTS). Here: step 8 at 0.1-2 V/m (%d '
                 'fields) %+.2f to '
                 '%+.2f Hz (RS) and %+.2f to %+.2f Hz (LTS); step-9 SD %.3f Hz (RS) and %.3f Hz (LTS).' % (
                     pv['path_rel'], pv['rs_spread'][0], pv['rs_spread'][1], pv['lts_spread'][0], pv['lts_spread'][1],
                     pv['rs_sd0'], pv['lts_sd0'], s8['n_fields_0p1_2'], s8['spread_0p1_2']['RS'][0], s8['spread_0p1_2']['RS'][1],
                     s8['spread_0p1_2']['LTS'][0], s8['spread_0p1_2']['LTS'][1], P9['RS']['sd_at_0'], P9['LTS']['sd_at_0']))
    L.append('')

    # checks
    L += ['## Checks', '']
    for g in GRIDS:
        c = C[g]
        L.append('- `%s.npz` (step %d): %s spikes; pointers consistent: %s; per-train counts equal `n_spikes`: %s; spike '
                 'times %s-%s s; unsorted trains: %d; rate, PLV and Rayleigh p of every cell recomputed from the spike '
                 'times: largest differences %.3g Hz, %.3g, %.3g. Against its chunks (coarse %s, zoom %s): fields, arrays, '
                 'STDP outputs and spike trains equal: %s; GPU seconds equal: %s.' % (
                     g, STEP[g], '{:,}'.format(c['n_spikes']), c['pointers_ok'], c['n_spikes_equal_counts'],
                     '%.6f' % c['t_min_s'], '%.6f' % c['t_max_s'], c['unsorted_trains'], c['rate_maxdiff_hz'],
                     c['plv_maxdiff'], c['pval_maxdiff'], c['chunks']['coarse']['chunk'], c['chunks']['zoom']['chunk'],
                     all(c['chunks'][s][k] for s in ('coarse', 'zoom') for k in ('stage_ok', 'fields_equal',
                                                                                 'arrays_equal', 'ee_t_spec_equal',
                                                                                 'trains_equal')),
                     c['chunks']['gpu_seconds_equal']))
    c = C['grid_parallel_noisy']
    L.append('- `grid_parallel_noisy.npz` (step 9): %d repetitions per field, %s simulations, all seeds distinct: %s, '
             'seeds as in run_settings (coarse from %d, zoom from %d): %s; cell types as in the grids: %s; spikes per cell '
             'minus rate x %.1f s (the spikes of the first 0.1 s): %d to %d. Against its %d chunks (matched by seed): each '
             'field once: %s; arrays equal: %s; GPU seconds equal: %s.' % (
                 c['n_reps'], '{:,}'.format(c['n_sims']), c['seeds_unique'], st['noise_seed0']['coarse'],
                 st['noise_seed0']['zoom'], c['seeds_formula'], c['cell_type_equal'], st['ti_duration_s'] - DISCARD,
                 round(c['first0p1_min']), round(c['first0p1_max']), c['chunks']['n_chunks'],
                 c['chunks']['each_field_once'], c['chunks']['arrays_equal'], c['chunks']['gpu_seconds_equal']))
    for g in GRIDS + ('grid_parallel_noisy',):
        s = C['stdp_' + g]
        L.append('- STDP outputs of `%s`: record times 0, 1, ..., 180 s: %s; first recorded mean minus the initial mean '
                 '%.2g uS, last recorded mean minus the mean of the final weights %.2g uS; `ee_mean_dw`, `ee_std_dw`, '
                 '`ee_mean_rel_dw`, `ee_frac_pot`, `ee_frac_dep` recomputed from `ee_final`: largest differences %.2g, '
                 '%.2g, %.2g, %.2g, %.2g; weights below 0: %d, above w_max: %d; initial weights as in run_settings: %s.' % (
                     g, s['ee_t_ok'], s['first_minus_initial_mean'], s['last_minus_final_mean'], s['mean_dw'],
                     s['std_dw'], s['mean_rel_dw'], s['frac_pot'], s['frac_dep'], s['n_below_0'], s['n_above_wmax'],
                     s['spec_range_ok']))
    r = C['replay']
    L.append('- STDP replay (this script; the rule of `tinet.stdp_replay`, which matched the GPU to 4.3e-19 uS in the '
             'package\'s tests, in event-driven form on the kernel\'s time grid; step 8 with the burn-in\'s %s spikes '
             'before the onset): %d simulations, %s RS->RS events and %s RS spikes; spike times within %.1e ms of the '
             'grid; largest |replay - GPU| of the recorded mean weights %.1e and of the final weights %.1e of the mean '
             'initial weight (limit %.0e): %s.' % (
                 '{:,}'.format(r['n_burn_spikes']), r['n_sims'], '{:,}'.format(r['n_events']),
                 '{:,}'.format(r['n_rs_spikes']), r['spike_grid_dev_ms'], r['max_series_dev_rel'],
                 r['max_final_dev_rel'], REPLAY_TOL, 'passed' if r['passed'] else 'FAILED'))
    z = C['zoom']
    L.append('- Zoom: the population rates in zoom.json equal those of the merged coarse fields (largest difference '
             '%.2g Hz); the rule applied to them gives the intervals and fields of zoom.json and run_settings for every '
             'step: %s.' % (z['rates_maxdiff_hz'], z['all_equal']))
    L.append('- Burn-in: prep_done.json, burnin.npz and the merged files agree: %s; RS >= %g Hz and 0 < FS <= %g Hz (the '
             'prep check): %s. LTS fired in every simulation of steps 8 and 9 (smallest population rate %.2f Hz), so none '
             'went into the FS state of the calibration (LTS silent).' % (
                 C['burn_in']['files_agree'], st['burn_in']['rs_min_hz'], st['burn_in']['fs_max_hz'],
                 C['burn_in']['prep_rule'], C['burn_in']['lts_min_steps89']))
    lg = C['logs']
    L.append('- Job logs (%d files): %d job segments ended with exit 0 (prep, %d tasks, finish) and %d stopped at the '
             'time limit with a checkpoint (exit 3) and continued in a new job; other exit codes: %s; tracebacks: %d. '
             'Final states of %d tasks in `final_state/`. Figure folders of the IU finish job: %s.' % (
                 lg['n_logs'], lg['segments_exit0'], len(st['tasks']), lg['time_limit_stops'],
                 ', '.join(lg['other_exit_codes']) or 'none', lg['tracebacks'], C['final_state_tasks'],
                 '; '.join('`%s` %d PNG, %d PDF' % (k, v['png'], v['pdf']) for k, v in C['iu_figures'].items())))
    L.append('')

    # step 6
    L += ['## Step 6: no current, one simulation per field', '',
          '| Population | First field with any spike (V/m) | First field with rate > 1 Hz (V/m) | Rate at %s V/m (Hz) | '
          'PLV of the pooled spikes at 1000 V/m | Cells with Rayleigh p < 0.05 at 1000 V/m | Spikes in the first 0.1 s, all '
          'fields |' % ' / '.join(fe(x) for x in E6[E6 > 500]), '|:--|--:|--:|--:|--:|--:|--:|']
    for p in POPS:
        T = G6[p]
        L.append('| %s | %s | %s | %s | %s | %d of %d | %d |' % (
            p, fe(T['first_field_any_spike']) if T['first_field_any_spike'] is not None else 'none',
            fe(T['threshold_1hz']) if T['threshold_1hz'] is not None else 'none',
            ' / '.join(g3(T['rate'][j]) for j in range(len(E6)) if E6[j] > 500),
            '%.2f' % T['plv_pooled'][-1] if T['plv_pooled'][-1] is not None else '—', T['n_cells_rayleigh_p05'][-1],
            S['n_cells'][p], T['n_first_0p1_all_fields']))
    L += ['', 'Mean RS->RS weight change after 180 s: %s.' % '; '.join(
        '%s V/m %+.3f%%' % (fe(E6[j]), G6['dw_pct'][j]) for j in range(len(E6)) if E6[j] > 500), '']

    # step 8
    L += ['## Step 8: currents, no noise, one simulation per field', '',
          'Bins: 5 s (the first from 0.1 s). High / low: RS rate of the bin at or above / below %.2f Hz (sub-state split, '
          'fields 0-%s V/m only). FS cell %d: the FS cell with the highest burn-in rate.' % (
              hb['threshold_hz'], fe(SUB_MAX_E), bi['fs_marker']), '',
          '| E (V/m) | RS (Hz) | FS (Hz) | FS cell %d (Hz) | LTS (Hz) | RS change from 0 V/m (Hz) | PLV RS / LTS | Bins '
          'at the high RS level (of %d) | Switches | RS first / last 30 s (Hz) | Weight change (%%) |' % (
              bi['fs_marker'], s8['n_bins']), '|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    for j in range(len(E8)):
        q = s8['per_field'][j]
        L.append('| %s%s | %.2f | %.2f | %.1f | %.2f | %+.2f | %s / %s | %s | %s | %.1f / %.1f | %+.2f |' % (
            fe(E8[j]), ' (zoom)' if G8['is_zoom'][j] else '', G8['RS']['rate'][j], G8['FS']['rate'][j],
            q['fs_marker_rate'], G8['LTS']['rate'][j], G8['RS']['rate_change'][j],
            '%.2f' % G8['RS']['plv_pooled'][j] if G8['RS']['plv_pooled'][j] is not None else '—',
            '%.2f' % G8['LTS']['plv_pooled'][j] if G8['LTS']['plv_pooled'][j] is not None else '—',
            q['n_high'] if q['in_split'] else '—', q['n_switch'] if q['in_split'] else '—', q['rs_first30'],
            q['rs_last30'], G8['dw_pct'][j]))
    L += ['', 'Simulations at the high RS level in the first 5-s bin: %d of %d; in the last: %d of %d. Cells with Rayleigh '
          'p < 0.05 at 1000 V/m: RS %d of 36, LTS %d of 6.' % (
              s8['n_high_first_bin'], hb['n_fields'], s8['n_high_last_bin'], hb['n_fields'],
              G8['RS']['n_cells_rayleigh_p05'][-1], G8['LTS']['n_cells_rayleigh_p05'][-1]), '']

    # step 9
    L += ['## Step 9: currents and noise, 100 repetitions per field', '',
          '| Population | Rate at 0 V/m, mean (SD of reps) | First field from which every field has Holm p < 0.05 | '
          'Fields with Welch p < 0.05, raw / Holm (of 18) | Slope over 0-2 V/m, Hz per V/m (95% CI), p | Smallest '
          'change detectable (80% power) |', '|:--|--:|--:|--:|--:|--:|']
    for p in POPS:
        T = P9[p]
        L.append('| %s | %.3f Hz (%.3f) | %s | %d / %d | %+.2g (%.2g to %.2g), p = %s | %s Hz |' % (
            p, T['mean'][0], T['sd_at_0'], fe(T['onset_holm']) + ' V/m' if T['onset_holm'] is not None else 'none',
            T['n_raw'], T['n_holm'], T['slope_0_2'], T['slope_0_2_ci'][0], T['slope_0_2_ci'][1], fp(T['slope_0_2_p']),
            g3(T['mdd_80pct_hz'])))
    L += ['', '| E (V/m) | RS change (95% CI), Holm p | FS change (95% CI), Holm p | LTS change (95% CI), Holm p |',
          '|--:|--:|--:|--:|']
    for j in range(1, len(E9)):
        L.append('| %s%s | %s |' % (fe(E9[j]), ' (zoom)' if P9['is_zoom'][j] else '', ' | '.join(
            '%+.3f (%+.3f to %+.3f), %s' % (P9[p]['delta'][j], P9[p]['delta_lo'][j], P9[p]['delta_hi'][j],
                                             fp(P9[p]['p_holm'][j])) for p in POPS)))
    L.append('')

    # STDP
    L += ['## STDP: mean RS->RS weight', '',
          'Step 9, per field (means over the 100 repetitions; potentiated / depressed: the final weight beyond %g of the '
          'initial one, as the package). Change over 120-180 s: the mean weight at 180 s minus that at 120 s, in %% of '
          'the initial mean.' % st['stdp']['dw_rel'], '',
          '| E (V/m) | Change at 180 s, mean (SD) | vs 0 V/m (95% CI), Holm p | Potentiated / depressed | At w_max / at 0 | '
          'Change over 120-180 s (95% CI) | r with the RS rate |', '|--:|--:|--:|--:|--:|--:|--:|']
    for j in range(len(E9)):
        L.append('| %s%s | %+.2f%% (%.2f) | %s | %.0f%% / %.0f%% | %.0f%% / %.0f%% | %+.2f%% (%+.2f to %+.2f) | %.2f |' % (
            fe(E9[j]), ' (zoom)' if P9['is_zoom'][j] else '', W9['mean'][j], W9['sd'][j],
            '—' if j == 0 else '%+.2f (%+.2f to %+.2f), %s' % (W9['delta'][j], W9['delta_lo'][j], W9['delta_hi'][j],
                                                              fp(W9['p_holm'][j])),
            100 * W9['frac_pot'][j], 100 * W9['frac_dep'][j], 100 * W9['frac_wmax'][j], 100 * W9['frac_zero'][j],
            W9['drift_mean'][j], W9['drift_lo'][j], W9['drift_hi'][j], W9['r_rs'][j]))
    L += ['', 'Mean weight change at 0 V/m (step 9, mean of the reps) at %s.' % ', '.join(
        '%g s %+.2f%%' % (t, v) for t, v in zip(W9['course_t'], W9['course_0'])),
          'NetCons potentiated in at least 90%% of the 100 repetitions at 0 V/m: %d of %d; in at most 10%%: %d.' % (
              W9['n_netcon_pot90'], st['stdp']['n_netcons'], W9['n_netcon_pot10']), '']

    L += ['## Figures', '',
          '- `fig_A_rate_plv_vs_field`: population rate (top; step 9 with its 95% CI) and PLV of the pooled spikes '
          '(bottom; steps 6 and 8) against the field.',
          '- `fig_B_step9_rate_change`: step 9, change of the population rate from 0 V/m (mean of 100 repetitions with '
          'its 95% CI; filled markers: Holm p < 0.05; y axis linear within +-1 Hz, logarithmic beyond).',
          '- `fig_C_step8_levels`: step 8, RS rate in 5-s bins at every field (left), the histogram of those bins for '
          '0-%s V/m with the split (middle), and the rate of FS cell %d against the RS rate in the same bins (right).' % (
              fe(SUB_MAX_E), bi['fs_marker']),
          '- `fig_D_stdp_weights`: mean RS->RS weight change against time (step 9, mean of the reps, with the 95% CI '
          'at 0 V/m; step 8, single simulations coloured by the RS level of their last 30 s) and after 180 s against '
          'the field (steps 6, 8, 9).',
          '- The package\'s own figures (1-12) are in the run folder\'s `%s/`.' % list(C['iu_figures'])[-1], '']
    L += ['## Notes', '',
          '- The two RS levels of step 8 are a description of the 5-s rates (the split at %.2f Hz is this script\'s); '
          'this run cannot tell whether they come from the FS current (set to the highest value before the network '
          'switches to the FS state, 2026-10-28), from STDP, or from both: the burn-in (no STDP, 20 s) ended at the '
          'low level.' % hb['threshold_hz'],
          '- Step 9 gives each repetition its own noise and starts STDP from the same weights. Every repetition\'s RS '
          'rate at 0 V/m lies between the two step-8 levels; step 9 saved no time course, so whether a repetition '
          'switches between the levels or sits between them cannot be checked here.',
          '- Welch\'s test treats the 100 repetitions of a field as independent samples (same burn-in state, '
          'different noise seeds); Mann-Whitney U is given as a check that needs no normality.',
          '- The zoom of step 8 (0.0167-0.0833 V/m) was spent on the level difference, not on a field effect.', '']
    with open(os.path.join(out, 'summary.md'), 'x') as f:
        f.write('\n'.join(L))


def main(run, base=None):
    run = os.path.abspath(run)
    out = os.path.join(os.path.abspath(base or os.path.dirname(run)), 'analysis_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=False)
    shutil.copy2(os.path.abspath(__file__), out)
    st = json.load(open(os.path.join(run, 'run_settings.json')))
    ti, dt = float(st['ti_duration_s']), float(st['dt_ms'])
    res = os.path.join(run, 'results')
    S = dict(run=run, settings={k: st[k] for k in ('dt_ms', 'i_inject_nA', 'i_fs_nA', 'ti_duration_s', 'beats_hz',
                                                   'n_reps', 'noise_amp', 'noise_tau', 'noise_seed0', 'fields',
                                                   'zoom_fields', 'stdp', 'burn_in', 'tasks')},
             inputs={}, checks={}, steps68={})
    D, SP = {}, {}
    for g in GRIDS:
        f = os.path.join(res, g + '.npz')
        S['inputs'][g] = sha1(f)
        with np.load(f, allow_pickle=False) as z:
            D[g] = {k: z[k] for k in z.files}
        SP[g] = trains(D[g])
        S['checks'][g] = check_grid(D[g], SP[g], ti)
        S['checks'][g]['chunks'] = chunks_grid(res, g, D[g], SP[g], st)
        S['checks']['stdp_' + g] = stdp_consistency(D[g], ti, st)
    f = os.path.join(res, 'grid_parallel_noisy.npz')
    S['inputs']['grid_parallel_noisy'] = sha1(f)
    with np.load(f, allow_pickle=False) as z:
        N = {k: z[k] for k in z.files}
    S['checks']['stdp_grid_parallel_noisy'] = stdp_consistency(N, ti, st)
    ct = D['grid_parallel']['cell_type']
    assert all(np.array_equal(D[g]['cell_type'], ct) for g in GRIDS)
    sel = {p: ct == k for k, p in enumerate(POPS)}
    S['n_cells'] = {p: int(sel[p].sum()) for p in POPS}
    w0 = D['grid_parallel']['ee_spec']
    assert all(np.array_equal(D[g]['ee_spec'], w0) for g in GRIDS) and np.array_equal(N['ee_spec'], w0)
    w0m = float(w0.mean())
    S['w0_mean_nS'] = 1e3 * w0m

    # burn-in
    B8 = D['grid_parallel_baseline']
    bz = np.load(os.path.join(run, 'burnin.npz'), allow_pickle=False)
    pj = json.load(open(os.path.join(run, 'prep_done.json')))
    keys = ('rs_rate', 'rs_rate_min', 'rs_rate_max', 'fs_rate', 'lts_rate')
    fs_cells = np.flatnonzero(sel['FS'])
    brc = B8['burnin_rate_cells']
    marker = int(fs_cells[np.argmax(brc[fs_cells])])
    S['burn_in'] = {('burnin_' + k): float(B8['burnin_' + k]) for k in keys}
    S['burn_in'].update(fs_marker=marker, fs_marker_rate=float(brc[marker]),
                        fs_next_rate=float(np.sort(brc[fs_cells])[-2]), rate_cells=brc.tolist())
    S['inputs']['burnin'] = sha1(os.path.join(run, 'burnin.npz'))
    S['checks']['burn_in'] = dict(
        files_agree=bool(all(float(bz['burn_' + k]) == float(B8['burnin_' + k]) == float(N['burnin_' + k]) for k in keys)
                         and pj['rs_rate_late_hz'] == float(bz['burn_rs_rate']) and
                         pj['fs_rate_late_hz'] == float(bz['burn_fs_rate']) and
                         pj['lts_rate_late_hz'] == float(bz['burn_lts_rate']) and
                         np.array_equal(bz['burn_rate_cells'], brc)),
        prep_rule=bool(float(bz['burn_rs_rate']) >= st['burn_in']['rs_min_hz'] and
                       0 < float(bz['burn_fs_rate']) <= st['burn_in']['fs_max_hz']),
        lts_min_steps89=float(min(B8['rate'][0][:, sel['LTS']].mean(axis=1).min(),
                                  N['rates'][0][:, :, sel['LTS']].mean(axis=2).min())))
    burn = dict(t=bz['spike_t_ms'], ptr=bz['spike_ptr'])

    # dt check
    dc = np.load(os.path.join(res, 'dtcheck_field_on.npz'), allow_pickle=False)
    bad = [(i, k) for i, k in zip(*np.where(~dc['a_ok']))]
    same = None
    if os.path.exists(PREV_DT):
        with np.load(PREV_DT, allow_pickle=False) as o:
            same = bool(all(np.array_equal(o[k], dc[k]) for k in ('a_orientation', 'a_beat', 'a_E', 'a_n_ref',
                                                                  'a_n_dt', 'a_tol', 'a_ok')))
    S['checks']['dtcheck'] = dict(
        n_points=int(len(dc['a_E'])), n_ok=int(np.all(dc['a_ok'], axis=1).sum()), passed=bool(dc['passed']),
        identical_to_60s_run=same, failing='; '.join(
            '%s field, %g Hz beat, %g V/m, %s: %d spikes at dt %g ms vs %d at %g ms (|diff| %d > tol %.1f)' % (
                {'y': 'parallel', 'x': 'perpendicular'}[str(dc['a_orientation'][i])], dc['a_beat'][i], dc['a_E'][i],
                dc['populations'][k], dc['a_n_dt'][i, k], float(dc['dt']), dc['a_n_ref'][i, k], float(dc['dt_ref']),
                dc['a_diff'][i, k], dc['a_tol'][i, k]) for i, k in bad))

    # noisy: seeds, chunks
    nrep = int(N['n_reps'])
    zz = N['is_zoom']
    exp = np.zeros_like(N['seeds'][0])
    for mask, s0 in ((~zz, st['noise_seed0']['coarse']), (zz, st['noise_seed0']['zoom'])):
        for q, j in enumerate(np.flatnonzero(mask)):
            exp[j] = s0 + q * nrep + np.arange(nrep)
    R9 = N['rates'][0]
    S['checks']['grid_parallel_noisy'] = dict(
        n_reps=nrep, n_sims=int(N['seeds'].size), seeds_unique=bool(len(np.unique(N['seeds'])) == N['seeds'].size),
        seeds_formula=bool(np.array_equal(exp, N['seeds'][0])), cell_type_equal=bool(np.array_equal(N['cell_type'], ct)),
        fields_equal=bool(np.array_equal(N['E_fields'][~zz], np.asarray(st['fields']['noisy'], float)) and
                          np.array_equal(N['E_fields'][zz], np.asarray(st['zoom_fields']['noisy'], float))),
        first0p1_min=float(np.min(N['n_spikes'][0] - R9 * (ti - DISCARD))),
        first0p1_max=float(np.max(N['n_spikes'][0] - R9 * (ti - DISCARD))), chunks=chunks_noisy(res, N))

    # STDP replay of steps 6 and 8
    sp = g0.load_spec(os.path.join(PKG, 'data', 'spec_NET.npz'))
    tab = gb.stdp_tables(sp, gb.STDP_DEFAULT)
    assert np.array_equal(tab['W0'], w0) and len(tab['ee']) == st['stdp']['n_netcons']
    assert all(abs(gb.STDP_DEFAULT[k] - st['stdp'][k2]) == 0 for k, k2 in (('a_plus', 'a_plus'), ('a_minus', 'a_minus'),
                                                                            ('w_max', 'w_max'), ('tau', 'tau_ms')))
    ncd = np.asarray(sp['NCD'], float)[tab['ee']]
    rep_rows = []
    for g in GRIDS:
        for r in replay_grid(D[g], SP[g], tab, ncd, burn, dt, ti, float(st['stdp']['record_s']), gb.STDP_DEFAULT['tau']):
            rep_rows.append(dict(grid=g, **r))
    S['checks']['replay'] = dict(
        n_sims=len(rep_rows), n_events=sum(r['n_events'] for r in rep_rows),
        n_rs_spikes=sum(r['n_rs_spikes'] for r in rep_rows), n_burn_spikes=int(len(burn['t'])),
        spike_grid_dev_ms=max(r['spike_grid_dev_ms'] for r in rep_rows),
        max_series_dev_rel=max(r['series_dev_rel'] for r in rep_rows),
        max_final_dev_rel=max(r['final_dev_rel'] for r in rep_rows))
    S['checks']['replay']['max_dev_rel'] = max(S['checks']['replay']['max_series_dev_rel'],
                                               S['checks']['replay']['max_final_dev_rel'])
    S['checks']['replay']['passed'] = bool(S['checks']['replay']['max_dev_rel'] <= REPLAY_TOL)
    with open(os.path.join(out, 'stdp_replay.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['grid', 'E_V_per_m', 'rs_rs_events', 'rs_spikes', 'spike_grid_dev_ms',
                    'max_dev_mean_series_rel_w0', 'max_dev_final_weights_rel_w0'])
        for r in rep_rows:
            w.writerow([r['grid'], r['E'], r['n_events'], r['n_rs_spikes'], r['spike_grid_dev_ms'], r['series_dev_rel'],
                        r['final_dev_rel']])

    # steps 6 and 8, in field order
    rows, beat = [], float(D['grid_parallel']['beat_freqs'][0])
    for g in GRIDS:
        d = D[g]
        o = np.argsort(d['E_fields'], kind='stable')
        E = d['E_fields'][o]
        G = S['steps68'][g] = dict(E_fields=E.tolist(), is_zoom=d['is_zoom'][o].tolist(),
                                   dw_pct=(100 * (d['ee_mean'][0][o, -1] / w0m - 1)).tolist())
        for p in POPS:
            cells = np.flatnonzero(sel[p])
            r = d['rate'][0][o][:, sel[p]].mean(axis=1)
            pooled = [np.concatenate([SP[g][0][j][c] for c in cells]) for j in o]
            npool = np.array([int((x > DISCARD).sum()) for x in pooled])
            nall = np.array([len(x) for x in pooled])
            pp = [compute_plv(x, beat) for x in pooled]
            sig = (d['pval'][0][o][:, sel[p]] < 0.05).sum(axis=1)
            above = np.flatnonzero(r > 1.0)
            G[p] = dict(rate=r.tolist(), n_pooled_after_discard=npool.tolist(), n_pooled_all=nall.tolist(),
                        n_first_0p1_all_fields=int((nall - npool).sum()),
                        first_field_any_spike=float(E[np.argmax(nall > 0)]) if np.any(nall > 0) else None,
                        plv_pooled=[x[0] if n >= 3 else None for x, n in zip(pp, npool)],
                        p_pooled=[x[2] if n >= 3 else None for x, n in zip(pp, npool)],
                        n_cells_rayleigh_p05=sig.tolist(), threshold_1hz=float(E[above[0]]) if len(above) else None)
            if g == 'grid_parallel_baseline':
                G[p]['rate_change'] = (r - r[0]).tolist()
            for q, j in enumerate(o):
                rows.append([g, STEP[g], p, E[q], bool(d['is_zoom'][j]), r[q], G[p]['plv_pooled'][q], G[p]['p_pooled'][q],
                             int(npool[q]), int(sig[q]), G['dw_pct'][q]])
    with open(os.path.join(out, 'steps6-8_population.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['grid', 'step', 'population', 'E_V_per_m', 'zoom', 'rate_hz_mean_of_cells', 'plv_pooled_spikes',
                    'rayleigh_p_pooled', 'pooled_spikes_after_0.1s', 'cells_rayleigh_p_below_0.05',
                    'rs_rs_mean_weight_change_pct_180s'])
        w.writerows(rows)

    # step 6 summary
    G6, d6 = S['steps68']['grid_parallel'], D['grid_parallel']
    o6 = np.argsort(d6['E_fields'], kind='stable')
    E6 = d6['E_fields'][o6]
    tot = d6['n_spikes'][0][o6].sum(axis=1)
    rs_tot = d6['n_spikes'][0][o6][:, sel['RS']].sum(axis=1)
    j1 = int(np.argmax(tot > 0))
    assert tot[j1] > 0 and np.all(tot[:j1] == 0)
    first0p1 = sum(int((SP['grid_parallel'][0][o6[j1]][c] <= DISCARD).sum()) for c in range(len(ct)))
    unchanged = np.array([np.array_equal(d6['ee_final'][0][j], w0) for j in o6])
    assert np.all(unchanged[rs_tot == 0])
    dw6 = np.array(G6['dw_pct'])
    assert np.all(dw6[~unchanged] < 0), 'the text says the weights fall'
    S['step6'] = dict(last_silent_field=float(E6[j1 - 1]), first_spike_field=float(E6[j1]), n_spikes_first_field=int(tot[j1]),
                      n_first0p1_first_field=first0p1, n_unchanged=int(unchanged.sum()),
                      unchanged_iff_no_rs_spike=bool(np.array_equal(unchanged, rs_tot == 0)),
                      changed_fields=E6[~unchanged].tolist(), dw_min_pct=float(dw6[~unchanged].max()),
                      dw_max_pct=float(dw6[~unchanged].min()))

    # step 8: 5-s bins and the two RS levels
    G8, d8 = S['steps68']['grid_parallel_baseline'], D['grid_parallel_baseline']
    o8 = np.argsort(d8['E_fields'], kind='stable')
    E8 = d8['E_fields'][o8]
    edges = np.concatenate([[DISCARD], np.arange(BIN_S, ti + 1e-9, BIN_S)])
    wid = np.diff(edges)
    nbin = len(wid)
    BR = {k: np.zeros((len(E8), nbin)) for k in ('RS', 'FS', 'LTS', 'FS_marker')}
    for q, j in enumerate(o8):
        for p in POPS:
            BR[p][q] = sum(np.histogram(SP['grid_parallel_baseline'][0][j][c], edges)[0]
                           for c in np.flatnonzero(sel[p])) / wid / sel[p].sum()
        BR['FS_marker'][q] = np.histogram(SP['grid_parallel_baseline'][0][j][marker], edges)[0] / wid
    insplit = E8 <= SUB_MAX_E + 1e-9
    pool = BR['RS'][insplit].ravel()
    he = np.arange(np.floor(pool.min() * 2) / 2, np.ceil(pool.max() * 2) / 2 + 0.25, 0.5)
    hc = np.histogram(pool, he)[0]
    ctr = 0.5 * (he[:-1] + he[1:])
    med = float(np.median(pool))
    lo_pk = int(np.argmax(np.where(ctr < med, hc, -1)))
    hi_pk = int(np.argmax(np.where(ctr > med, hc, -1)))
    imin = lo_pk + 1 + int(np.argmin(hc[lo_pk + 1:hi_pk]))
    thr = float(ctr[imin])
    assert hc[imin] < 0.1 * min(hc[lo_pk], hc[hi_pk]), 'the 5-s RS rates are not bimodal in the sense of the text'
    hi = BR['RS'] >= thr
    per = []
    for q in range(len(E8)):
        per.append(dict(E=float(E8[q]), in_split=bool(insplit[q]), n_high=int(hi[q].sum()),
                        n_switch=int((np.diff(hi[q].astype(int)) != 0).sum()),
                        rs_first30=float(BR['RS'][q][edges[:-1] < 30].mean()),
                        rs_last30=float(BR['RS'][q][edges[:-1] >= ti - 30].mean()),
                        high_last30=bool(BR['RS'][q][edges[:-1] >= ti - 30].mean() >= thr),
                        fs_marker_rate=float(d8['rate'][0][o8[q], marker])))
    m_hi, m_lo = hi & insplit[:, None], ~hi & insplit[:, None]
    dw8 = np.array(G8['dw_pct'])
    hl = np.array([x['high_last30'] for x in per])
    low02 = (E8 >= 0.1 - 1e-12) & (E8 <= 2.0 + 1e-9)
    nh = np.array([x['n_high'] for x in per])
    grp = np.where(nh >= 0.9 * nbin, 'high', np.where(nh <= 0.1 * nbin, 'low', 'mixed'))
    r8 = {p: np.array(G8[p]['rate']) for p in POPS}
    groups = {}
    for gname in ('high', 'low', 'mixed'):
        m = insplit & (grp == gname)
        groups[gname] = dict(n=int(m.sum()), fields=E8[m].tolist(),
                             **{p: [float(r8[p][m].min()), float(r8[p][m].max())] if m.any() else None for p in POPS})
    S['step8_substates'] = dict(
        groups=groups, max_0_200=dict(
            LTS=float(r8['LTS'][insplit].max()), FS=float(r8['FS'][insplit].max()),
            plv_RS=max(x for x, m in zip(G8['RS']['plv_pooled'], insplit) if m and x is not None),
            plv_LTS=max(x for x, m in zip(G8['LTS']['plv_pooled'], insplit) if m and x is not None)),
        bin_s=BIN_S, n_bins=nbin, edges_s=edges.tolist(), per_field=per,
        hist=dict(edges=he.tolist(), counts=hc.tolist(), threshold_hz=thr, min_count=int(hc[imin]), median_hz=med,
                  n_fields=int(insplit.sum()), n_bins=int(pool.size), n_high=int(m_hi.sum()),
                  n_switching=int(sum(1 for x in per if x['in_split'] and x['n_switch'] > 0)),
                  high={k: float(BR[k][m_hi].mean()) for k in BR}, low={k: float(BR[k][m_lo].mean()) for k in BR}),
        n_high_first_bin=int(hi[insplit, 0].sum()), n_high_last_bin=int(hi[insplit, -1].sum()),
        change_range={p: [float(np.min(np.array(G8[p]['rate_change'])[1:][insplit[1:]])),
                          float(np.max(np.array(G8[p]['rate_change'])[1:][insplit[1:]]))] for p in POPS},
        n_fields_0p1_2=int(low02.sum()), spread_0p1_2={p: [float(np.min(np.array(G8[p]['rate_change'])[low02])),
                          float(np.max(np.array(G8[p]['rate_change'])[low02]))] for p in POPS},
        change_at_0p1={p: float(G8[p]['rate_change'][int(np.argmin(np.abs(E8 - 0.1)))]) for p in POPS},
        dw_range_all=[float(dw8[insplit].min()), float(dw8[insplit].max())],
        dw_range_high=[float(dw8[insplit & hl].min()), float(dw8[insplit & hl].max())] if np.any(insplit & hl) else None,
        dw_range_low=[float(dw8[insplit & ~hl].min()), float(dw8[insplit & ~hl].max())] if np.any(insplit & ~hl) else None)
    with open(os.path.join(out, 'step8_5s_bins.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['E_V_per_m', 'bin_start_s', 'bin_end_s', 'rs_hz', 'fs_hz', 'fs_cell_%d_hz' % marker, 'lts_hz',
                    'rs_level'])
        for q in range(len(E8)):
            for b in range(nbin):
                w.writerow([E8[q], edges[b], edges[b + 1], BR['RS'][q, b], BR['FS'][q, b], BR['FS_marker'][q, b],
                            BR['LTS'][q, b], ('high' if hi[q, b] else 'low') if insplit[q] else ''])

    # zoom plan recomputed from the merged coarse rates
    zj = json.load(open(os.path.join(run, 'zoom.json')))
    zc, mx = {}, 0.0
    for g, key in (('grid_parallel', 'grid_parallel'), ('grid_parallel_baseline', 'grid_parallel_baseline'),
                   ('noisy', 'noisy')):
        if g == 'noisy':
            Ec, rc = N['E_fields'][~zz], np.stack([R9[~zz][:, :, sel[p]].mean(axis=2).mean(axis=1) for p in POPS], 1)
        else:
            m = ~D[g]['is_zoom']
            Ec, rc = D[g]['E_fields'][m], np.stack([D[g]['rate'][0][m][:, sel[p]].mean(axis=1) for p in POPS], 1)
        zs = zj['steps'][key]
        mx = max(mx, float(np.max(np.abs(np.asarray(zs['population_rates_hz'][0]) - rc))))
        iv, zf = zoom_plan(Ec, rc, zj['dhz'], zj['n_per_interval'])
        zc[g] = dict(fields_equal=bool(np.array_equal(Ec, np.asarray(zs['coarse_fields'], float))),
                     intervals_equal=bool([list(x) for x in iv] == zs['intervals']),
                     zoom_equal=bool(zf == zs['zoom_fields'] == st['zoom_fields'][key]))
    S['checks']['zoom'] = dict(per_step=zc, rates_maxdiff_hz=mx,
                               all_equal=bool(all(all(v.values()) for v in zc.values()) and mx < 1e-9))

    # step 9: per repetition the population mean rate and the weight change
    o9 = np.argsort(N['E_fields'], kind='stable')
    E9 = N['E_fields'][o9]
    assert E9[0] == 0.0 and not np.any(E9[1:] == 0)
    R9s = R9[o9]
    n = R9s.shape[1]
    low = E9 <= 2.0 + 1e-9
    P9 = S['step9'] = dict(E_fields=E9.tolist(), is_zoom=N['is_zoom'][o9].tolist())
    rows9 = []
    for p in POPS:
        y = R9s[:, :, sel[p]].mean(axis=2)
        m, sd = y.mean(axis=1), y.std(axis=1, ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        res9 = [two_groups(y[j], y[0]) if j else (0.0, 0.0, 0.0, 1.0, 1.0) for j in range(len(E9))]
        delta, dlo, dhi, pw, pm = (np.array([x[k] for x in res9]) for k in range(5))
        ph, pmh = np.ones(len(E9)), np.ones(len(E9))
        ph[1:], pmh[1:] = holm(pw[1:]), holm(pm[1:])
        on = onset(E9, ph < 0.05)
        lr = stats.linregress(np.repeat(E9[low], n), y[low].ravel())
        tcrit = stats.t.ppf(0.975, low.sum() * n - 2)
        P9[p] = dict(mean=m.tolist(), sd=sd.tolist(), ci95_half=half.tolist(), delta=delta.tolist(), delta_lo=dlo.tolist(),
                     delta_hi=dhi.tolist(), p_welch=pw.tolist(), p_holm=ph.tolist(), p_mwu=pm.tolist(),
                     p_mwu_holm=pmh.tolist(), n_raw=int((pw[1:] < 0.05).sum()), n_holm=int((ph[1:] < 0.05).sum()),
                     raw_below_onset=[float(E9[j]) for j in range(1, len(E9)) if pw[j] < 0.05 and (on is None or
                                                                                         E9[j] < on)],
                     onset_holm=on, holm_below_onset=[float(E9[j]) for j in range(1, len(E9))
                                                      if ph[j] < 0.05 and (on is None or E9[j] < on)],
                     first_change_above_1hz=float(E9[np.argmax(np.abs(delta) > 1.0)]) if np.any(np.abs(delta) > 1.0) else None,
                     slope_0_2=float(lr.slope), slope_0_2_ci=[float(lr.slope - tcrit * lr.stderr),
                                                              float(lr.slope + tcrit * lr.stderr)],
                     slope_0_2_p=float(lr.pvalue), sd_at_0=float(sd[0]),
                     mdd_80pct_hz=float((Z_ALPHA + Z_POWER) * sd[0] * np.sqrt(2.0 / n)),
                     rep_min_0=float(y[0].min()), rep_max_0=float(y[0].max()))
        for j in range(len(E9)):
            rows9.append([p, E9[j], P9['is_zoom'][j], m[j], sd[j], m[j] - half[j], m[j] + half[j], delta[j], dlo[j],
                          dhi[j], pw[j], ph[j], pm[j], pmh[j]])
    P9['mwu_same_fields'] = bool(all(np.array_equal(np.array(P9[p]['p_holm'][1:]) < 0.05,
                                                    np.array(P9[p]['p_mwu_holm'][1:]) < 0.05) for p in POPS))
    P9['fs_cells_rate_0'] = R9s[0][:, sel['FS']].mean(axis=0).tolist()
    with open(os.path.join(out, 'step9_noisy.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['population', 'E_V_per_m', 'zoom', 'rate_hz_mean_of_reps', 'sd_of_reps', 'ci95_lo', 'ci95_hi',
                    'change_from_0_hz', 'change_ci95_lo', 'change_ci95_hi', 'p_welch', 'p_holm', 'p_mannwhitney',
                    'p_mannwhitney_holm'])
        w.writerows(rows9)

    # step 9 weights
    em9 = N['ee_mean'][0][o9]                                           # (fields, reps, 181)
    wf9 = N['ee_final'][0][o9]                                          # (fields, reps, 228)
    dwp = 100 * (em9[:, :, -1] / w0m - 1)
    drift = 100 * (em9[:, :, -1] - em9[:, :, -61]) / w0m
    assert float(N['ee_t'][-61]) == ti - 60.0
    rs9 = R9s[:, :, sel['RS']].mean(axis=2)
    res_w = [two_groups(dwp[j], dwp[0]) if j else (0.0, 0.0, 0.0, 1.0, 1.0) for j in range(len(E9))]
    wd, wlo, whi, wpw, wpm = (np.array([x[k] for x in res_w]) for k in range(5))
    wph = np.ones(len(E9))
    wph[1:] = holm(wpw[1:])
    won = onset(E9, wph < 0.05)
    dsd = drift.std(axis=1, ddof=1)
    dh = stats.t.ppf(0.975, n - 1) * dsd / np.sqrt(n)
    rr = [stats.pearsonr(rs9[j], dwp[j]) for j in range(len(E9))]
    wx = float(st['stdp']['w_max']) * w0
    tsel = [10.0, 30.0, 60.0, 120.0, 180.0]
    ti_idx = [int(np.flatnonzero(N['ee_t'] == t)[0]) for t in tsel]
    potf = (wf9[0] > w0 * (1 + float(N['dw_rel']))).mean(axis=0)
    W9 = S['weights9'] = dict(
        mean=dwp.mean(axis=1).tolist(), sd=dwp.std(axis=1, ddof=1).tolist(), min=dwp.min(axis=1).tolist(),
        max=dwp.max(axis=1).tolist(), delta=wd.tolist(), delta_lo=wlo.tolist(), delta_hi=whi.tolist(),
        p_welch=wpw.tolist(), p_holm=wph.tolist(), p_mwu=wpm.tolist(), onset_holm=won,
        holm_below_onset=[float(E9[j]) for j in range(1, len(E9)) if wph[j] < 0.05 and (won is None or E9[j] < won)],
        frac_pot=N['ee_frac_pot'][0][o9].mean(axis=1).tolist(), frac_dep=N['ee_frac_dep'][0][o9].mean(axis=1).tolist(),
        frac_zero=(wf9 <= 0).mean(axis=2).mean(axis=1).tolist(),
        frac_wmax=(wf9 >= wx * (1 - 1e-12)).mean(axis=2).mean(axis=1).tolist(),
        drift_mean=drift.mean(axis=1).tolist(), drift_lo=(drift.mean(axis=1) - dh).tolist(),
        drift_hi=(drift.mean(axis=1) + dh).tolist(),
        drift_p=[float(stats.ttest_1samp(drift[j], 0.0).pvalue) for j in range(len(E9))],
        r_rs=[float(x[0]) for x in rr], r_rs_p=[float(x[1]) for x in rr], course_t=tsel,
        course_0=[float(100 * (em9[0, :, k].mean() / w0m - 1)) for k in ti_idx],
        n_netcon_pot90=int((potf >= 0.9).sum()), n_netcon_pot10=int((potf <= 0.1).sum()),
        peak_0=float((100 * (em9[0].mean(axis=0) / w0m - 1)).max()),
        peak_t_0=float(N['ee_t'][int(np.argmax(em9[0].mean(axis=0)))]))
    with open(os.path.join(out, 'step9_weights.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['E_V_per_m', 'zoom', 'weight_change_pct_mean', 'sd', 'min', 'max', 'change_vs_0_pct', 'ci95_lo',
                    'ci95_hi', 'p_welch', 'p_holm', 'p_mannwhitney', 'frac_potentiated', 'frac_depressed', 'frac_at_0',
                    'frac_at_wmax', 'change_120_180s_pct', 'ci95_lo', 'ci95_hi', 'p', 'r_with_rs_rate', 'p_r'])
        for j in range(len(E9)):
            w.writerow([E9[j], P9['is_zoom'][j]] + [W9[k][j] for k in (
                'mean', 'sd', 'min', 'max', 'delta', 'delta_lo', 'delta_hi', 'p_welch', 'p_holm', 'p_mwu', 'frac_pot',
                'frac_dep', 'frac_zero', 'frac_wmax', 'drift_mean', 'drift_lo', 'drift_hi', 'drift_p', 'r_rs', 'r_rs_p')])

    # GPU hours, logs, figures, final states, the 60-s run
    gpu = {g: float(D[g]['gpu_seconds']) for g in GRIDS}
    gpu['grid_parallel_noisy'] = float(N['gpu_seconds'])
    gpu['burn-in'] = float(B8['burnin_gpu_seconds'])
    gpu['dt check'] = float(dc['gpu_wall_s'])
    S['gpu_hours'] = {k: v / 3600.0 for k, v in gpu.items()}
    S['checks']['logs'] = log_scan(run)
    S['checks']['iu_figures'] = iu_figures(run)
    fsd = os.path.join(run, 'final_state')
    S['checks']['final_state_tasks'] = sum(os.path.exists(os.path.join(fsd, t + '.npz')) for t in st['tasks'])
    if os.path.exists(PREV):
        pv = json.load(open(PREV))
        S['previous_60s_run'] = dict(
            path_rel=os.path.relpath(PREV, HERE), sha1=sha1(PREV),
            rs_spread=pv['steps678']['grid_parallel_baseline']['RS']['spread_0p1_2'],
            lts_spread=pv['steps678']['grid_parallel_baseline']['LTS']['spread_0p1_2'],
            rs_sd0=pv['step9']['RS']['sd_at_0'], lts_sd0=pv['step9']['LTS']['sd_at_0'],
            rs_mdd=pv['step9']['RS']['mdd_80pct_hz'], lts_mdd=pv['step9']['LTS']['mdd_80pct_hz'])

    plt.rcParams.update({'font.size': 9, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'text.color': INK,
                         'axes.titlesize': 10, 'legend.fontsize': 8, 'legend.frameon': False})
    # Figure A: rate and PLV of the pooled spikes against the field
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, facecolor=SURFACE)
    for k, p in enumerate(POPS):
        for g in GRIDS:
            G = S['steps68'][g]
            E = np.array(G['E_fields'])
            axes[0, k].plot(E, G[p]['rate'], color=COLOR[g], marker=MARKER[g], ms=3.5, lw=1.4, label=LABEL[g])
            axes[1, k].plot(E, [np.nan if v is None else v for v in G[p]['plv_pooled']], color=COLOR[g],
                            marker=MARKER[g], ms=3.5, lw=1.4)
        axes[0, k].errorbar(E9, P9[p]['mean'], yerr=P9[p]['ci95_half'], color=COLOR['noisy'], marker=MARKER['noisy'],
                            ms=3.5, lw=1.4, capsize=2, label=LABEL['noisy'])
        axes[1, k].set_ylim(-0.03, 1.05)
        for row in (0, 1):
            style(axes[row, k])
            xsym(axes[row, k])
        axes[0, k].set_title('%s (%d cells)' % (p, S['n_cells'][p]))
        axes[1, k].set_xlabel('Field amplitude E (V/m)')
    axes[0, 0].set_ylabel('Mean firing rate (Hz)')
    axes[1, 0].set_ylabel('PLV of the pooled spikes\nto the 20 Hz beat')
    axes[1, 2].text(0.02, 0.97, 'step 9: no spike times saved, no PLV', transform=axes[1, 2].transAxes, va='top',
                    fontsize=7.5, color=INK2)
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.935, '180 s of TI at the 20 Hz beat, parallel field, STDP on RS->RS (rate and PLV after the first '
             '0.1 s; no PLV where a population fired < 3 spikes)', ha='center', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, 'fig_A_rate_plv_vs_field')

    # Figure B: step 9, rate change from 0 V/m with 95% CI
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), facecolor=SURFACE)
    for k, p in enumerate(POPS):
        ax, T = axes[k], P9[p]
        style(ax)
        xsym(ax)
        d = np.array(T['delta'])
        err = np.vstack([d - np.array(T['delta_lo']), np.array(T['delta_hi']) - d])
        ax.axhline(0, color=AXIS, lw=1.0)
        sig = np.array(T['p_holm'][1:]) < 0.05
        ax.errorbar(E9[1:], d[1:], yerr=err[:, 1:], fmt='-', color=COLOR['noisy'], lw=1.0, elinewidth=1.4, capsize=2)
        ax.plot(E9[1:][sig], d[1:][sig], ls='none', marker=MARKER['noisy'], ms=4.5, mfc=COLOR['noisy'], mec=INK2,
                mew=0.5, label='Holm p < 0.05 vs 0 V/m')
        ax.plot(E9[1:][~sig], d[1:][~sig], ls='none', marker=MARKER['noisy'], ms=4.5, mfc='white', mec=COLOR['noisy'],
                mew=1.2, label='Holm p >= 0.05')
        ax.set_yscale('symlog', linthresh=1.0, linscale=1.0)
        lo_, hi_ = min(np.min(T['delta_lo']), -0.2), np.max(T['delta_hi'])
        yt = [v for v in (-1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50) if lo_ * 1.3 <= v <= hi_ * 1.3]
        ax.set_yticks(yt)
        ax.set_yticklabels(['%g' % v for v in yt])
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(lo_ * 1.3, hi_ * 1.3)
        if k == 0:
            ax.legend(loc='upper left')
        ax.text(0.0, -0.22, '0 V/m: %.2f Hz, SD of the repetitions %.3f Hz\nHolm p < 0.05 at every field from %s\n'
                'smallest change detectable (80%% power): %.3g Hz' % (
                    T['mean'][0], T['sd_at_0'], ('%g V/m' % T['onset_holm']) if T['onset_holm'] is not None else 'none',
                    T['mdd_80pct_hz']), transform=ax.transAxes, va='top', ha='left', fontsize=7.5, color=INK2)
        ax.set_title('%s (%d cells)' % (p, S['n_cells'][p]))
        ax.set_xlabel('Field amplitude E (V/m)')
    axes[0].set_ylabel('Change in mean firing rate from 0 V/m (Hz)\n(symlog: linear within +-1 Hz)')
    fig.suptitle('Step 9: currents + noise, 100 repetitions per field, mean change with its 95% CI', fontsize=10,
                 color=INK)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.30, wspace=0.3)
    save(fig, out, 'fig_B_step9_rate_change')

    # Figure C: step 8, RS rate in 5-s bins and the two levels
    fig = plt.figure(figsize=(13, 4.9), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.45, 0.05, 0.2, 1, 1], wspace=0.3)
    ax0, cax, ax1, ax2 = (fig.add_subplot(gs[0, i]) for i in (0, 1, 3, 4))
    im = ax0.imshow(BR['RS'], aspect='auto', cmap='viridis', interpolation='nearest',
                    extent=[edges[0], edges[-1], len(E8) - 0.5, -0.5])
    ax0.set_yticks(range(len(E8)))
    ax0.set_yticklabels(['%g%s' % (x, ' z' if G8['is_zoom'][q] else '') for q, x in enumerate(E8)], fontsize=7)
    ax0.set_xlabel('Time in the TI (s)')
    ax0.set_ylabel('Field amplitude E (V/m; z: zoom field)')
    ax0.set_title('Step 8: RS rate in 5-s bins')
    ax0.tick_params(colors=INK2, labelsize=7.5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('RS rate (Hz)')
    cb.ax.tick_params(labelsize=7.5, colors=INK2)
    style(ax1)
    ax1.bar(ctr, hc, width=0.45, color=[MUTED if x == thr else SUB[bool(x > thr)] for x in ctr], edgecolor='none')
    ax1.axvline(thr, color=INK2, lw=1.0, ls='--')
    ax1.text(thr + 0.15, 0.97 * max(hc), 'split %.2f Hz' % thr, fontsize=7.5, color=INK2, va='top')
    ax1.set_xlabel('RS rate in a 5-s bin (Hz)')
    ax1.set_ylabel('Bins (fields 0-%g V/m)' % SUB_MAX_E)
    ax1.set_title('%d bins of %d simulations' % (pool.size, insplit.sum()))
    style(ax2)
    for v in (False, True):
        mm = (hi == v) & insplit[:, None]
        ax2.scatter(BR['RS'][mm], BR['FS_marker'][mm], s=9, color=SUB[v], alpha=0.7, lw=0,
                    label='RS %s %.2f Hz' % ('>=' if v else '<', thr))
    ax2.set_xlabel('RS rate in a 5-s bin (Hz)')
    ax2.set_ylabel('FS cell %d rate in the same bin (Hz)' % marker)
    ax2.set_title('FS cell %d against RS' % marker)
    ax2.legend(loc='upper right')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.13)
    save(fig, out, 'fig_C_step8_levels')

    # Figure D: STDP, mean RS->RS weight
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=SURFACE)
    tt = N['ee_t']
    ax = axes[0]
    style(ax)
    cm = plt.get_cmap('viridis')
    shown = [x for x in SHOW9 if np.any(np.isclose(E9, x))]
    for q, x in enumerate(shown):
        j = int(np.argmin(np.abs(E9 - x)))
        y = 100 * (em9[j] / w0m - 1)
        ax.plot(tt, y.mean(axis=0), color=cm(q / max(1, len(shown) - 1) * 0.9), lw=1.5, label='%g V/m' % x)
        if j == 0:
            hw = stats.t.ppf(0.975, n - 1) * y.std(axis=0, ddof=1) / np.sqrt(n)
            ax.fill_between(tt, y.mean(axis=0) - hw, y.mean(axis=0) + hw, color=cm(0.0), alpha=0.2, lw=0)
    ax.axhline(0, color=AXIS, lw=1.0)
    ax.set_xlabel('Time in the TI (s)')
    ax.set_ylabel('Mean RS->RS weight change (%)')
    ax.set_title('Step 9: mean of 100 repetitions')
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.38), ncol=2, fontsize=7)
    ax = axes[1]
    style(ax)
    for q in range(len(E8)):
        y = 100 * (d8['ee_mean'][0][o8[q]] / w0m - 1)
        if insplit[q]:
            ax.plot(tt, y, color=SUB[per[q]['high_last30']], lw=0.8, alpha=0.8)
        else:
            ax.plot(tt, y, color=INK2, lw=1.2, ls='--' if E8[q] < 1000 else ':', label='%g V/m' % E8[q])
    for v in (True, False):
        ax.plot([], [], color=SUB[v], lw=1.2, label='0-%g V/m, %s RS level in the last 30 s' % (
            SUB_MAX_E, 'high' if v else 'low'))
    ax.axhline(0, color=AXIS, lw=1.0)
    ax.set_xlabel('Time in the TI (s)')
    ax.set_title('Step 8: single simulations')
    ax.legend(loc='upper right', fontsize=7)
    ax = axes[2]
    style(ax)
    xsym(ax)
    ax.axhline(0, color=AXIS, lw=1.0)
    for g in GRIDS:
        ax.plot(S['steps68'][g]['E_fields'], S['steps68'][g]['dw_pct'], color=COLOR[g], marker=MARKER[g], ms=4, lw=0,
                label=LABEL[g])
    d = np.array(W9['mean'])
    ci = stats.t.ppf(0.975, n - 1) * np.array(W9['sd']) / np.sqrt(n)
    sig = np.array(W9['p_holm']) < 0.05
    ax.errorbar(E9, d, yerr=ci, fmt='-', color=COLOR['noisy'], lw=1.0, capsize=2)
    ax.plot(E9[sig], d[sig], ls='none', marker=MARKER['noisy'], ms=4, mfc=COLOR['noisy'], mec=INK2, mew=0.5,
            label='step 9, mean (95% CI): Holm p < 0.05 vs 0 V/m')
    ax.plot(E9[~sig], d[~sig], ls='none', marker=MARKER['noisy'], ms=4, mfc='white', mec=COLOR['noisy'], mew=1.2,
            label='step 9: Holm p >= 0.05 (or 0 V/m)')
    ax.set_xlabel('Field amplitude E (V/m)')
    ax.set_title('After 180 s of TI')
    ax.legend(loc='lower left', fontsize=7)
    fig.tight_layout()
    save(fig, out, 'fig_D_stdp_weights')

    C, tol = S['checks'], 1e-12 * w0m
    ck = [C[g][k] for g in GRIDS for k in ('pointers_ok', 'n_spikes_equal_counts')]
    ck += [C[g]['unsorted_trains'] == 0 and max(C[g]['rate_maxdiff_hz'], C[g]['plv_maxdiff'], C[g]['pval_maxdiff']) < 1e-9
           and C[g]['chunks']['gpu_seconds_equal'] and all(C[g]['chunks'][s][k] for s in ('coarse', 'zoom') for k in (
               'stage_ok', 'fields_equal', 'arrays_equal', 'ee_t_spec_equal', 'trains_equal')) for g in GRIDS]
    c9 = C['grid_parallel_noisy']
    ck += [c9['seeds_unique'], c9['seeds_formula'], c9['cell_type_equal'], c9['fields_equal'], c9['first0p1_min'] > -1e-6,
           c9['chunks']['n_chunks'] == len(E9), c9['chunks']['each_field_once'], c9['chunks']['arrays_equal'],
           c9['chunks']['gpu_seconds_equal']]
    for g in GRIDS + ('grid_parallel_noisy',):
        s = C['stdp_' + g]
        ck += [s['ee_t_ok'], s['spec_range_ok'], s['n_below_0'] == 0, s['n_above_wmax'] == 0,
               max(s[k] for k in ('first_minus_initial_mean', 'last_minus_final_mean', 'mean_dw', 'std_dw')) <= tol,
               max(s['mean_rel_dw'], s['frac_pot'], s['frac_dep']) <= 1e-12]
    ck += [C['replay']['passed'], C['zoom']['all_equal'], C['burn_in']['files_agree'], C['burn_in']['prep_rule'],
           not C['logs']['other_exit_codes'], C['logs']['tracebacks'] == 0, C['final_state_tasks'] == len(st['tasks'])]
    C['all_passed'] = bool(all(ck))
    C['n_checks'] = len(ck)
    S['figures'] = ['fig_A_rate_plv_vs_field', 'fig_B_step9_rate_change', 'fig_C_step8_levels', 'fig_D_stdp_weights']
    with open(os.path.join(out, 'summary.json'), 'x') as f:
        json.dump(S, f, indent=1, default=jdefault)
    summary_md(S, out)
    print(out)
    return out


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
