#!/usr/bin/env python3
"""Analysis of the IU 1800-s pair runs in tinet_1800s_pair_runs (2026-11-13).

PI question (2026-11-04, via the user): does the VC2010 network replicate the single-neuron result (~1-2 spikes/cell
difference over 1800 s) at 0.5 and 1 V/m (20 Hz beat, 40 Hz baseline currents), with and without STDP?

Inputs (read only):
  run_20261106_155313_stdp_on / _stdp_off: step 8 (noise-free, 0/0.5/1 V/m), chaos reference (0 V/m, burn-in V + N(0, 0.1 mV)),
      step 9 (100 noisy reps per field, seeds 300001-300300)
  run_20261104_165818: a `reps` run submitted by mistake (checked against tinet_stdp_reps_runs/run_20261101_214242)
  tinet_stdp_runs/run_20261028_154109: the 180-s run (same burn-in; its step 8 at 0/0.5/1 V/m = our first 180 s)
  TI_pyramidal/ti1800_runs/run_20261010_221724: the single-neuron 1800-s run (step 8 and step 9 at 20 Hz)
Output: a new folder tinet_1800s_pair_analysis_<stamp> next to tinet_1800s_pair_runs (summary.txt, CSV tables, 2 figures,
a copy of this script). Nothing else is written.
"""
import sys
sys.dont_write_bytecode = True
import os
import json
import glob
import hashlib
import shutil
import datetime
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D



def _env(name, what):
    value = os.environ.get(name, '').rstrip('/')
    if not value:
        sys.exit(f'set {name}: {what} (analysis/README.md)')
    return value


V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')   # output: repo/runs/
RUN = {'on': _env('PAIR_RUN_ON', 'the B3/B4 run with STDP on (paper: run_20261106_155313_stdp_on)'),
       'off': _env('PAIR_RUN_OFF', 'the B3/B4 run with STDP off (paper: run_20261106_155313_stdp_off)')}
PAIR = os.path.dirname(RUN['on'])
DUP = os.environ.get('PAIR_DUP_RUN', '')   # optional: paper run_20261104_165818, the `reps` run submitted by mistake
REPS = os.environ.get('REPS_RUN', '')      # optional, with PAIR_DUP_RUN: the B2 repetitions run (paper: run_20261101_214242)
OLD = _env('STDP_RUN', 'the B2 180-s run (paper: run_20261028_154109)')
SN = os.path.join(_env('TI1800_RUN', 'the A4 single-neuron 1800-s run (paper: run_20261010_221724)'), 'results')
T, BEAT = 1800.0, 20.0
FIELDS = [0.0, 0.5, 1.0]
POPS = ['RS', 'FS', 'LTS']
RUNS8 = ['0 V/m', '0.5 V/m', '1 V/m', 'chaos ref']
CMP = RUNS8[1:]
TSEL = [1.0, 10.0, 60.0, 180.0, 600.0, 1200.0, 1800.0]
THR = [(0.0, 'any'), (1e-6, '1 us'), (1e-4, '0.1 ms'), (1e-3, '1 ms')]
COL = dict(zip(RUNS8, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']))   # validated categorical slots 1-4 (light)
INK, INK2, SURF, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#e4e3df'
TIMING = {'gpu_seconds', 'chunk_gpu_seconds', 'burnin_gpu_seconds', 'device_bytes', 'n_drain', 'burnin_n_drain'}

stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
OUT = f'{V}/tinet_1800s_pair_analysis_{stamp}'
os.makedirs(OUT, exist_ok=False)
shutil.copy2(os.path.abspath(__file__), OUT)
LOG = open(f'{OUT}/summary.txt', 'w', encoding='utf-8')
CHECKS = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok), detail))
    say(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f' -- {detail}' if detail else ''))


def load(p):
    return np.load(p, allow_pickle=False)


def sha1(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def trains(z, b, C=48):
    p = z['spike_ptr']
    return [z['spike_t'][p[b * C + c]:p[b * C + c + 1]] for c in range(C)]


def first_div(a, b, thr):
    """Earliest time at which two spike trains differ (spikes matched by index) by more than thr seconds."""
    m = min(len(a), len(b))
    d = np.abs(a[:m] - b[:m]) > thr
    if d.any():
        i = int(np.argmax(d))
        return float(min(a[i], b[i]))
    if len(a) != len(b):
        return float(a[m] if len(a) > m else b[m])
    return np.inf


def plv(t):
    """PLV to the 20 Hz beat (phase 2 pi 20 t, t from the TI onset), spikes after 0.1 s; Rayleigh p (Zar), as on 2026-11-03."""
    t = t[t > 0.1]
    n = len(t)
    if n == 0:
        return 0, np.nan, np.nan
    R = np.abs(np.exp(2j * np.pi * BEAT * t).mean())
    Rn = n * R
    return n, R, float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rn ** 2)) - (1 + 2 * n)))


def welch(x, y):
    """x - y: difference of means, Welch 95% CI, Welch p, MDD at 80% power ((t.975 + t.80) x SE), SE."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    d = x.mean() - y.mean()
    if se == 0:
        return d, d, d, np.nan, 0.0, 0.0
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tc = stats.t.ppf(0.975, df)
    return d, d - tc * se, d + tc * se, float(2 * stats.t.sf(abs(d) / se, df)), (tc + stats.t.ppf(0.8, df)) * se, se


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    if np.isnan(ps).any():
        return out
    run = 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def jdiff(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            out += [f'{path}/{key} (one side only)'] if (key not in a or key not in b) else jdiff(a[key], b[key], f'{path}/{key}')
        return out
    return [] if a == b else [path]


def write_csv(name, header, rows):
    with open(f'{OUT}/{name}', 'w') as f:
        f.write(','.join(header) + '\n')
        for r in rows:
            f.write(','.join(f'{v:.10g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + '\n')


say(f'Analysis of {PAIR}\n  written {stamp} by {os.path.basename(__file__)} into {OUT}')
Z = {}
for k, r in RUN.items():
    Z[k] = dict(s8=load(f'{r}/results/grid_chunks/grid_parallel_baseline_000.npz'),
                pert=load(f'{r}/results/grid_chunks/grid_parallel_baseline_pert_000.npz'),
                nz=load(f'{r}/results/grid_parallel_noisy.npz'),
                ch=[load(f'{r}/results/noisy_chunks/noisy_{i:03d}.npz') for i in range(3)],
                st=json.load(open(f'{r}/run_settings.json')))
ct = Z['on']['nz']['cell_type'].astype(int)
C = len(ct)
MASK = {p: ct == i for i, p in enumerate(POPS)}
for k in RUN:
    g = sum(float(z['gpu_seconds']) for z in [Z[k]['s8'], Z[k]['pert']] + Z[k]['ch']) / 3600
    say(f'  STDP {k}: {RUN[k]} ({g:.1f} H100 GPU-h in the result files)')

# ------------------------------------------------------------------------------------------------------------ checks
say('\n== 1. Checks')
a, b = (json.loads(json.dumps(Z[k]['st'])) for k in RUN)
flags = (a.pop('stdp_on'), b.pop('stdp_on'), a['pair'].pop('stdp'), b['pair'].pop('stdp'))
check('run_settings of the two runs identical apart from the STDP switch', a == b and flags == (True, False, 'on', 'off'),
      f'other differences: {jdiff(a, b)}')
check('fields: step 8 = step 9 = 0, 0.5, 1 V/m; chaos reference at 0 V/m; 1800 s; dt 0.001 ms; 1.168 nA RS, 0.261 nA FS',
      all(Z[k]['st']['fields']['grid_parallel_baseline'] == FIELDS and Z[k]['st']['fields']['noisy'] == FIELDS
          and Z[k]['st']['pert_fields']['grid_parallel_baseline'] == [0.0] and Z[k]['st']['ti_duration_s'] == T
          and Z[k]['st']['dt_ms'] == 0.001 and Z[k]['st']['i_inject_nA'] == 1.168 and Z[k]['st']['i_fs_nA'] == 0.261
          and Z[k]['st']['beats_hz'] == [BEAT] for k in RUN))
h = {k: sha1(f'{r}/burnin.npz') for k, r in RUN.items()}
h_old = sha1(f'{OLD}/burnin.npz') if os.path.exists(f'{OLD}/burnin.npz') else 'missing'
check('burnin.npz identical in both runs and in the 180-s run (= the sha1 recorded in run_settings)',
      h['on'] == h['off'] == Z['on']['st']['reps_of']['burnin_sha1'] == h_old, h['on'])
check('48 cells: 36 RS, 6 FS, 6 LTS, same in both runs', [int(MASK[p].sum()) for p in POPS] == [36, 6, 6]
      and np.array_equal(ct, Z['off']['nz']['cell_type']))
for k in RUN:
    for lab, z, nb in (('step 8', Z[k]['s8'], 3), ('chaos ref', Z[k]['pert'], 1)):
        p, t = z['spike_ptr'], z['spike_t']
        ok = (len(p) == nb * C + 1 and p[0] == 0 and p[-1] == len(t) and np.all(np.diff(p) >= 0)
              and np.array_equal(np.diff(p).reshape(nb, C), z['n_spikes']) and int(z['lo']) == 0 and int(z['hi']) == nb)
        inc = all(np.all(np.diff(x) > 0) for bb in range(nb) for x in trains(z, bb))
        n01 = np.array([(x > 0.1).sum() for bb in range(nb) for x in trains(z, bb)]).reshape(nb, C)
        ok_rate = np.allclose(z['rate'], n01 / (T - 0.1), rtol=1e-12, atol=0)     # tinet's rate: spikes after 0.1 s / 1799.9 s
        ok_on = np.allclose(z['t_on_ms'], float(Z[k]['nz']['burnin_t_end_ms']), rtol=0, atol=1e-6)
        check(f'STDP {k} {lab}: spike pointers = counts, times increasing within (0, 1800] s, stored rate = n(t > 0.1 s)/1799.9 s, '
              f'onset = burn-in end',
              ok and inc and 0 < t.min() and t.max() <= T and ok_rate and ok_on and float(z['ti_duration_s']) == T,
              f'{len(t)} spikes, {t.min():.6g}-{t.max():.7g} s')
for k in RUN:
    nz, ch = Z[k]['nz'], Z[k]['ch']
    ok, lohi = True, []
    for j in range(3):
        c = ch[j]
        lohi.append((int(c['lo']), int(c['hi'])))
        for key in ('rates', 'n_spikes', 'spike_time_sum', 'ee_mean', 'ee_final', 'seeds'):
            ok &= np.array_equal(nz[key][0, j], c[key])
        p = c['fs_spike_ptr']
        ok &= (np.array_equal(c['fs_cells'], np.flatnonzero(MASK['FS'])) and len(p) == 601 and p[-1] == len(c['fs_spike_t_s'])
               and np.array_equal(np.diff(p).reshape(100, 6), c['n_spikes'][:, MASK['FS']])
               and c['fs_spike_t_s'].min() > 0 and c['fs_spike_t_s'].max() <= T)
    check(f'STDP {k} step 9: merged file = the 3 chunks (counts, rates, spike-time sums, weights, seeds); FS spike times = FS counts',
          ok, f'chunk lo/hi {lohi}')
    seeds_ok = np.array_equal(nz['seeds'][0], 300001 + 100 * np.arange(3)[:, None] + np.arange(100)[None, :])
    ok_fs = True
    for j in range(3):
        p, ft = ch[j]['fs_spike_ptr'], ch[j]['fs_spike_t_s']
        f01 = np.array([(ft[p[i]:p[i + 1]] > 0.1).sum() for i in range(len(p) - 1)]).reshape(100, 6)
        ok_fs &= np.allclose(ch[j]['rates'][:, MASK['FS']], f01 / (T - 0.1), rtol=1e-12, atol=0)
    check(f'STDP {k} step 9: seeds = 300001 + 100 x field index + rep (all different); 100 reps; E = 0, 0.5, 1; stored FS rate = '
          f'n(t > 0.1 s)/1799.9 s (spike times are kept for FS only)',
          seeds_ok and ok_fs and int(nz['n_reps']) == 100 and np.array_equal(nz['E_fields'], FIELDS) and not nz['is_zoom'].any()
          and float(nz['ti_duration_s']) == T,
          f'max |stored rate - n/1800 s| over all cells {np.abs(nz["rates"] - nz["n_spikes"] / T).max():.4g} Hz')
check('step-9 seeds identical with STDP on and off', np.array_equal(Z['on']['nz']['seeds'], Z['off']['nz']['seeds']))
for k in RUN:
    for lab, z in (('step 8', Z[k]['s8']), ('chaos ref', Z[k]['pert']), ('step 9', Z[k]['nz'])):
        spec, ef, em = z['ee_spec'], z['ee_final'], z['ee_mean']
        w0 = spec.mean()
        dw1, dw2 = 100 * (ef.mean(-1) / w0 - 1), 100 * (em[..., -1] / w0 - 1)
        base = (np.array_equal(z['ee_t'], np.arange(1801.0)) and np.allclose(em[..., 0], w0, rtol=1e-12, atol=0)
                and np.allclose(dw1, dw2, rtol=0, atol=1e-8) and np.array_equal(spec, Z['on']['s8']['ee_spec']))
        fixed = np.array_equal(ef, np.broadcast_to(spec, ef.shape))
        if k == 'off':
            okw, what = fixed and np.allclose(em, w0, rtol=1e-12, atol=0), 'weights stay at the spec weights'
        else:
            okw, what = (not fixed) and ef.min() >= 0 and np.all(ef <= 2.0 * spec * (1 + 1e-12)), 'weights change, within [0, 2 w0]'
        check(f'STDP {k} {lab}: {what}; mean weight sampled every 1 s from w0; final mean = last sample', base and okw,
              f'max |dW(final) - dW(trace)| {np.abs(dw1 - dw2).max():.2g} %')
pa, pb = Z['on']['pert'], Z['off']['pert']
dv = pa['perturb_dV_mV']
check('chaos ref: the same V perturbation with STDP on and off (seed 20261101, sigma 0.1 mV)',
      np.array_equal(dv, pb['perturb_dV_mV']) and float(pa['perturb_sigma_mV']) == 0.1 and int(pa['perturb_seed']) == 20261101,
      f'{dv.size} values, mean {dv.mean():+.4f} mV, SD {dv.std(ddof=1):.4f} mV')

# the first 180 s of step 8 (STDP on) against the 180-s run
so = json.load(open(f'{OLD}/run_settings.json'))
of = [float(x) for x in so['fields']['grid_parallel_baseline']]
oz = load(f'{OLD}/results/grid_chunks/grid_parallel_baseline_000.npz')
ok_all = (int(oz['lo']) == 0 and of == Z['on']['st']['reps_of']['old_fields'] and float(oz['ti_duration_s']) == 180.0
          and so.get('stdp_on', True) is not False)
det = []
for b, f in enumerate(FIELDS):
    ob = of.index(f)
    tn, to = trains(Z['on']['s8'], b), trains(oz, ob)
    same = all(np.array_equal(x[x <= 180.0], y) for x, y in zip(tn, to))
    wsame = np.array_equal(Z['on']['s8']['ee_mean'][b, :181], oz['ee_mean'][ob, :181])
    tdiv = '' if same else f' from {min(first_div(x[x <= 180.0], y, 0.0) for x, y in zip(tn, to)):.6g} s'
    det.append(f'{f:g} V/m: {sum(len(y) for y in to)} spikes {"identical" if same else "differ" + tdiv}, weight trace '
               f'{"identical" if wsame else "differs"}')
    ok_all &= same and wsame
check('STDP on step 8: first 180 s bit-identical to the 180-s run run_20261028_154109 (same burn-in and fields)', ok_all, '; '.join(det))

# the mistaken duplicate `reps` run
if DUP and REPS:   # optional check (PAIR_DUP_RUN, REPS_RUN); the paper's run had it
    sd, sr = (json.load(open(f'{x}/run_settings.json')) for x in (DUP, REPS))
    files = sorted(os.path.relpath(f, DUP) for f in glob.glob(f'{DUP}/results/**/*.npz', recursive=True))
    n_same, sci, meta, missing = 0, {}, set(), []
    for rel in files:
        if not os.path.exists(f'{REPS}/{rel}'):
            missing.append(rel)
            continue
        za, zb = load(f'{DUP}/{rel}'), load(f'{REPS}/{rel}')
        bad = []
        for key in sorted(set(za.files) | set(zb.files)):
            if key not in za.files or key not in zb.files:
                bad.append(key)
                continue
            x, y = za[key], zb[key]
            eq = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind in 'fc' else np.array_equal(x, y))
            if not eq:
                if key in TIMING or x.dtype.kind == 'U':
                    meta.add(key)
                else:
                    bad.append(key)
        if bad:
            sci[rel] = bad
        else:
            n_same += 1
    check(f'run_20261104_165818 (the `reps` run submitted by mistake): all {len(files)} result files have the same numbers as '
          f'run_20261101_214242', len(files) > 0 and not sci and not missing,
          f'{n_same} identical; differing number arrays {sci}; missing {missing}; differing timing/text keys {sorted(meta)}; '
          f'run_settings differ at {jdiff(sd, sr)}')
else:
    say('  duplicate-run check skipped (PAIR_DUP_RUN and REPS_RUN not set)')

# ---------------------------------------------------------------------------------------------- single-neuron reference
say('\n== 2. Single-neuron reference: TI_pyramidal ti1800 run_20261010_221724 (2.12 nA, dt 0.005 ms, 20 Hz beat, parallel)')
sn8 = np.load(f'{SN}/grid_parallel_baseline.npz', allow_pickle=True)    # our own file; spike_times is an object array
b8 = int(np.flatnonzero(sn8['beat_freqs'] == BEAT)[0])
SN8 = {}
for f in FIELDS:
    t = np.asarray(sn8['spike_times'][b8, int(np.flatnonzero(np.isclose(sn8['E_fields'], f))[0])], float)
    SN8[f] = (len(t), t)
sn9 = load(f'{SN}/grid_parallel_noisy.npz')
b9 = int(np.flatnonzero(sn9['beat_freqs'] == BEAT)[0])
SN9, dev = {}, 0.0
for f in FIELDS:
    r = sn9['rates'][b9, int(np.flatnonzero(np.isclose(sn9['E_fields'], f))[0])] * T
    dev = max(dev, float(np.abs(r - np.rint(r)).max()))
    SN9[f] = np.rint(r)
check('single neuron: step-8 spike times within (0, 1800] s; step-9 rate x 1800 s within 0.01 of an integer count (100 reps)',
      all(0 < SN8[f][1].min() and SN8[f][1].max() <= T for f in FIELDS) and dev < 0.01 and all(len(SN9[f]) == 100 for f in FIELDS),
      f'max deviation {dev:.4g}')
say(f'  step 8 (noise-free) spikes: ' + ', '.join(f'{f:g} V/m {SN8[f][0]}' for f in FIELDS)
    + f'; ΔN: 0.5 V/m {SN8[0.5][0] - SN8[0.0][0]:+d}, 1 V/m {SN8[1.0][0] - SN8[0.0][0]:+d}')
for f in FIELDS[1:]:
    tdv = {thr: first_div(SN8[0.0][1], SN8[f][1], thr) for thr, _ in THR}
    say(f'  step 8 first spike-time difference vs 0 V/m at {f:g} V/m: ' + ', '.join(f'>{lab} {tdv[thr]:.6g} s' for thr, lab in THR))
SNEFF = {j: welch(SN9[FIELDS[j]], SN9[0.0]) for j in (1, 2)}
say(f'  step 9 (100 noisy reps per field): 0 V/m mean {SN9[0.0].mean():.2f} spikes, SD over reps {SN9[0.0].std(ddof=1):.3f}')
for j in (1, 2):
    d, lo, hi, p, mdd, se = SNEFF[j]
    say(f'      {FIELDS[j]:g} V/m: Δ {d:+.3f} [{lo:+.3f}, {hi:+.3f}] spikes, Welch p {p:.3g}, MDD80 {mdd:.3f}')

# ---------------------------------------------------------------------------------------------------------------- step 8
say('\n== 3. Step 8: noise-free, 1800 s, from the same burn-in; chaos ref = 0 V/m with the burn-in V + N(0, 0.1 mV)')
TG = np.unique(np.r_[np.logspace(-3, np.log10(T), 400), TSEL])
ISEL = [int(np.flatnonzero(TG == t)[0]) for t in TSEL]
EDGES = np.arange(0.0, T + 1e-9, 10.0)
MID = EDGES[:-1] + 5.0
S8, rows_cell, rows_div, rows_rms, rows_bin = {}, [], [], [], []
for k in RUN:
    tr = {'0 V/m': trains(Z[k]['s8'], 0), '0.5 V/m': trains(Z[k]['s8'], 1), '1 V/m': trains(Z[k]['s8'], 2),
          'chaos ref': trains(Z[k]['pert'], 0)}
    N = {x: np.array([len(t) for t in tr[x]]) for x in RUNS8}
    cum = {x: np.array([np.searchsorted(t, TG, side='right') for t in tr[x]]) for x in RUNS8}
    bins = {(x, p): np.histogram(np.concatenate([tr[x][c] for c in np.flatnonzero(MASK[p])]), EDGES)[0] / (MASK[p].sum() * 10.0)
            for x in RUNS8 for p in POPS}
    S8[k] = dict(tr=tr, N=N, cum=cum, bins=bins)
    say(f'\nSTDP {k}: spikes per cell over 1800 s, and per-cell ΔN = N(run) - N(0 V/m run)')
    say(f'  {"pop":4s} {"run":10s} {"mean N":>9s} {"Hz":>8s} | {"mean ΔN":>8s} {"SD ΔN":>7s} {"mean|ΔN|":>8s} '
        f'{"med|ΔN|":>7s} {"max|ΔN|":>7s} {"sum ΔN":>7s} {"|ΔN|<=1":>7s}')
    for p in POPS:
        m = MASK[p]
        for x in RUNS8:
            line = f'  {p:4s} {x:10s} {N[x][m].mean():9.1f} {N[x][m].mean() / T:8.4f}'
            if x != '0 V/m':
                d = (N[x] - N['0 V/m'])[m]
                ad = np.abs(d)
                line += (f' | {d.mean():+8.2f} {d.std(ddof=1):7.2f} {ad.mean():8.2f} {np.median(ad):7.1f} {ad.max():7d} '
                         f'{d.sum():+7d} {int((ad <= 1).sum()):3d}/{m.sum()}')
            say(line)
    for c in range(C):
        rows_cell.append([k, c, POPS[ct[c]]] + [N[x][c] for x in RUNS8] + [N[x][c] - N['0 V/m'][c] for x in CMP])
    say('  first spike-time difference vs the 0 V/m run (spikes matched by index): earliest cell / median cell / cells by 1800 s')
    for x in CMP:
        parts = []
        for thr, lab in THR:
            tt = np.array([first_div(u, v, thr) for u, v in zip(tr['0 V/m'], tr[x])])
            parts.append(f'>{lab}: {tt.min():.4g} / {np.median(tt):.4g} s / {np.isfinite(tt).sum()}')
            rows_div.append([k, x, lab, tt.min(), np.median(tt), int(np.isfinite(tt).sum())])
        silent = [POPS[ct[c]] for c in range(C) if len(tr['0 V/m'][c]) == 0 and len(tr[x][c]) == 0]
        say(f'    {x:10s} ' + ' | '.join(parts) + f'  (silent in both runs: {len(silent)} cells {sorted(set(silent))})')
    say('  RMS over cells of the cumulative count difference vs 0 V/m at t = ' + ', '.join(f'{t:g}' for t in TSEL) + ' s')
    for x in CMP:
        D = cum[x] - cum['0 V/m']
        for p in POPS:
            r = np.sqrt((D[MASK[p]] ** 2).mean(0))
            say(f'    {x:10s} {p:4s} ' + ' '.join(f'{r[i]:8.2f}' for i in ISEL))
            rows_rms += [[k, x, p, TG[i], r[i]] for i in range(len(TG))]
    say('  rates (Hz): 0-300 s / 1500-1800 s / 10-s bins 5th-50th-95th percentile / linear-fit change over 1800 s / '
        'change implied by the mean spike time (12 r (tbar - 900 s) / 1800 s)')
    for x in RUNS8:
        for p in POPS:
            allt = np.concatenate([tr[x][c] for c in np.flatnonzero(MASK[p])])
            n_c = MASK[p].sum()
            r0, r1 = (allt < 300).sum() / (n_c * 300), (allt >= 1500).sum() / (n_c * 300)
            q = np.percentile(bins[(x, p)], [5, 50, 95])
            fit = np.polyfit(MID, bins[(x, p)], 1)[0] * T
            imp = 12 * (len(allt) / (n_c * T)) * (allt.mean() - T / 2) / T if len(allt) else np.nan
            say(f'    {x:10s} {p:4s} {r0:8.3f} / {r1:8.3f} / {q[0]:.2f}-{q[1]:.2f}-{q[2]:.2f} / {fit:+.3f} / {imp:+.3f}')
    for i in range(len(MID)):
        rows_bin.append([k, MID[i]] + [bins[(x, p)][i] for x in RUNS8 for p in POPS])
    say('  phase locking to the 20 Hz beat (pooled spikes of each population, t > 0.1 s): PLV (Rayleigh p)')
    for x in RUNS8:
        parts = []
        for p in POPS:
            nn_, R_, pv_ = plv(np.concatenate([tr[x][c] for c in np.flatnonzero(MASK[p])]))
            parts.append(f'{p} {R_:.4f} (p {pv_:.3g}, n {nn_})')
        say(f'    {x:10s} ' + ' | '.join(parts))
    if k == 'on':
        w0 = Z[k]['s8']['ee_spec'].mean()
        e8 = {'0 V/m': Z[k]['s8']['ee_mean'][0], '0.5 V/m': Z[k]['s8']['ee_mean'][1], '1 V/m': Z[k]['s8']['ee_mean'][2],
              'chaos ref': Z[k]['pert']['ee_mean'][0]}
        S8[k]['dw'] = {x: 100 * (e8[x] / w0 - 1) for x in RUNS8}
        say('  mean RS->RS weight change (%) at t = ' + ', '.join(f'{t:g}' for t in TSEL) + ' s')
        for x in RUNS8:
            say(f'    {x:10s} ' + ' '.join(f'{S8[k]["dw"][x][int(t)]:+7.2f}' for t in TSEL))
write_csv('step8_per_cell.csv', ['stdp', 'cell', 'type'] + [f'N_{x}' for x in RUNS8] + [f'dN_{x}' for x in CMP], rows_cell)
write_csv('step8_divergence.csv', ['stdp', 'run', 'threshold', 'first_cell_s', 'median_cell_s', 'cells_diverged'], rows_div)
write_csv('step8_rms_cumulative_dN.csv', ['stdp', 'run', 'pop', 't_s', 'rms_dN'], rows_rms)
write_csv('step8_rates_10s_bins.csv', ['stdp', 't_mid_s'] + [f'{x}_{p}_Hz' for x in RUNS8 for p in POPS], rows_bin)

# ---------------------------------------------------------------------------------------------------------------- step 9
say('\n== 4. Step 9: 100 noisy reps per field (seeds differ between fields; the same seeds with STDP on and off)')
say('  per rep: population mean of the per-cell spike counts over 1800 s; Welch t vs 0 V/m (95% CI), Mann-Whitney p, Holm over '
    'the 2 fields (as on 2026-10-30 and 2026-11-03), Holm(6) over the 6 population x field tests of the STDP setting; '
    'MDD80 = (t.975 + t.80) x SE')
S9, EFF, rows9 = {}, {}, []
for k in RUN:
    nz = Z[k]['nz']
    n = nz['n_spikes'][0].astype(float)                        # field x rep x cell
    per = {p: n[:, :, MASK[p]].mean(-1) for p in POPS}
    per['dW %'] = 100 * (nz['ee_mean'][0, :, :, -1] / nz['ee_spec'].mean() - 1)
    S9[k] = dict(n=n, per=per)
    say(f'\nSTDP {k}')
    allres = {m: [welch(per[m][j], per[m][0]) for j in (1, 2)] for m in POPS + ['dW %']}
    fam = holm([allres[m][i][3] for m in POPS for i in range(2)])
    H6 = {(m, i): fam[ip * 2 + i] for ip, m in enumerate(POPS) for i in range(2)}
    for m in POPS + ['dW %']:
        x0 = per[m][0]
        res = allres[m]
        hp = holm([r_[3] for r_ in res])
        mw = [stats.mannwhitneyu(per[m][j], x0, alternative='two-sided').pvalue if np.ptp(np.r_[per[m][j], x0]) > 0 else np.nan
              for j in (1, 2)]
        if m in POPS:
            say(f'  {m:5s} 0 V/m {x0.mean():.2f} spikes/cell ({x0.mean() / T:.4f} Hz); SD over reps of the population mean '
                f'{x0.std(ddof=1):.2f}; median per-cell SD over reps {np.median(n[0][:, MASK[m]].std(0, ddof=1)):.2f}')
        else:
            say(f'  {m:5s} 0 V/m {x0.mean():+.3f} % (SD over reps {x0.std(ddof=1):.3f})')
        for i, j in enumerate((1, 2)):
            d, lo, hi, p, mdd, se = res[i]
            EFF[(k, m, j)] = res[i]
            h6 = H6.get((m, i), np.nan)
            say(f'        {FIELDS[j]:g} V/m: Δ {d:+.3f} [{lo:+.3f}, {hi:+.3f}]' + ('' if m == 'dW %' else f' ({d / T:+.5f} Hz)')
                + f', Welch p {p:.3g}, MWU p {mw[i]:.3g}, Holm {hp[i]:.3g}' + ('' if m == 'dW %' else f', Holm(6) {h6:.3g}')
                + f', MDD80 {mdd:.3f}')
            rows9.append([k, m, FIELDS[j], x0.mean(), per[m][j].mean(), d, lo, hi, p, mw[i], hp[i], h6, mdd])
    say('  per-cell Welch tests vs 0 V/m (cells with p < 0.05; 5% expected by chance) and the range of per-cell Δ (spikes)')
    for p in POPS:
        idx = np.flatnonzero(MASK[p])
        parts = []
        for j in (1, 2):
            ps = np.array([stats.ttest_ind(n[j][:, c], n[0][:, c], equal_var=False).pvalue if np.ptp(np.r_[n[j][:, c], n[0][:, c]]) > 0
                           else np.nan for c in idx])
            dd = n[j][:, idx].mean(0) - n[0][:, idx].mean(0)
            parts.append(f'{FIELDS[j]:g} V/m: {int(np.nansum(ps < 0.05))}/{len(idx)}' + (f' ({int(np.isnan(ps).sum())} untestable)' if np.isnan(ps).any() else '')
                         + f', Δ {dd.min():+.1f} to {dd.max():+.1f}')
        say(f'    {p:4s} ' + ' | '.join(parts))
    say('  per rep: RS mean rate (Hz) 5th/25th/50th/75th/95th percentile; correlation over reps of the RS mean with the FS and LTS '
        'means' + (' and dW' if k == 'on' else '') + '; FS cells above 1 Hz per rep (mean)')
    for j in range(3):
        rs_, fs_, lt_ = per['RS'][j] / T, per['FS'][j] / T, per['LTS'][j] / T
        line = (f'    {FIELDS[j]:g} V/m: ' + '/'.join(f'{v:.3f}' for v in np.percentile(rs_, [5, 25, 50, 75, 95]))
                + f' | r(FS) {np.corrcoef(rs_, fs_)[0, 1]:+.2f}, r(LTS) {np.corrcoef(rs_, lt_)[0, 1]:+.2f}')
        if k == 'on':
            line += f', r(dW) {np.corrcoef(rs_, per["dW %"][j])[0, 1]:+.2f}'
        say(line + f' | FS cells > 1 Hz: {((n[j][:, MASK["FS"]] / T) > 1).sum(1).mean():.2f}')
write_csv('step9_field_effects.csv', ['stdp', 'measure', 'field_V_per_m', 'mean_0', 'mean_E', 'diff', 'ci_lo', 'ci_hi', 'welch_p',
                                      'mwu_p', 'holm_p', 'holm6_p', 'mdd80'], rows9)

say('\nSTDP on - off, paired by seed (spikes/cell over 1800 s), and the field effect with STDP minus without (Welch on the '
    'per-seed differences, Holm over the 2 fields)')
for p in POPS:
    dl, parts = [], []
    for j in range(3):
        d = S9['on']['per'][p][j] - S9['off']['per'][p][j]
        dl.append(d)
        se = d.std(ddof=1) / np.sqrt(len(d))
        tc = stats.t.ppf(0.975, len(d) - 1)
        parts.append(f'{FIELDS[j]:g} V/m {d.mean():+.2f} [{d.mean() - tc * se:+.2f}, {d.mean() + tc * se:+.2f}] '
                     f'p {stats.ttest_rel(S9["on"]["per"][p][j], S9["off"]["per"][p][j]).pvalue:.3g}')
    res = [welch(dl[j], dl[0]) for j in (1, 2)]
    hp = holm([r_[3] for r_ in res])
    say(f'  {p:4s} on - off: ' + ' | '.join(parts))
    say(f'       interaction: ' + ' | '.join(f'{FIELDS[j]:g} V/m {res[i][0]:+.2f} [{res[i][1]:+.2f}, {res[i][2]:+.2f}] '
                                             f'p {res[i][3]:.3g} Holm {hp[i]:.3g}' for i, j in enumerate((1, 2))))

say('\nRS rate stationarity in step 9: mean spike time - 900 s, and the implied rate change over the run 12 r (tbar - 900 s) / 1800 s '
    '(exact only for a linear trend); mean ± SD over reps')
for k in RUN:
    nz = Z[k]['nz']
    nn, ss = nz['n_spikes'][0][:, :, MASK['RS']], nz['spike_time_sum'][0][:, :, MASK['RS']]
    mt = ss.sum(-1) / nn.sum(-1) - T / 2
    imp = 12 * (nn.sum(-1) / (MASK['RS'].sum() * T)) * mt / T
    say(f'  STDP {k}: ' + ' | '.join(f'{FIELDS[j]:g} V/m {mt[j].mean():+.2f} ± {mt[j].std(ddof=1):.2f} s -> {imp[j].mean():+.3f} ± '
                                     f'{imp[j].std(ddof=1):.3f} Hz' for j in range(3)))

say('\nFS phase locking to the 20 Hz beat in step 9 (FS spikes of all 100 reps pooled, t > 0.1 s)')
for k in RUN:
    parts = []
    for j in range(3):
        nn_, R_, pv_ = plv(Z[k]['ch'][j]['fs_spike_t_s'])
        parts.append(f'{FIELDS[j]:g} V/m PLV {R_:.4f} (p {pv_:.3g}, n {nn_})')
    say(f'  STDP {k}: ' + ' | '.join(parts))

say('\nRS->RS weights in step 9, STDP on: mean weight change (%) vs w0 at t = ' + ', '.join(f'{t:g}' for t in TSEL)
    + ' s (mean ± SD over the 100 reps); slope over 1200-1800 s (mean, 95% CI over reps)')
nz = Z['on']['nz']
W9 = 100 * (nz['ee_mean'][0] / nz['ee_spec'].mean() - 1)        # field x rep x second
rows_w = []
for j in range(3):
    mw_ = W9[j].mean(0)
    sl = np.array([np.polyfit(np.arange(1200.0, 1801.0), W9[j][r_, 1200:], 1)[0] * 100 for r_ in range(W9.shape[1])])
    tc = stats.t.ppf(0.975, len(sl) - 1)
    say(f'  {FIELDS[j]:g} V/m: ' + ', '.join(f'{W9[j][:, int(t)].mean():+.2f} ± {W9[j][:, int(t)].std(ddof=1):.2f}' for t in TSEL)
        + f' | peak of the mean {mw_.max():+.2f} at {int(np.argmax(mw_))} s | slope {sl.mean():+.4f} '
          f'[{sl.mean() - tc * sl.std(ddof=1) / np.sqrt(len(sl)):+.4f}, {sl.mean() + tc * sl.std(ddof=1) / np.sqrt(len(sl)):+.4f}] %/100 s')
for i in range(W9.shape[2]):
    rows_w.append([i] + [W9[j][:, i].mean() for j in range(3)] + [W9[j][:, i].std(ddof=1) for j in range(3)]
                  + [S8['on']['dw'][x][i] for x in RUNS8])
write_csv('weights_vs_time_stdp_on.csv', ['t_s'] + [f'step9_{f:g}Vm_mean_pct' for f in FIELDS] + [f'step9_{f:g}Vm_sd_pct' for f in FIELDS]
          + [f'step8_{x}_pct' for x in RUNS8], rows_w)

# ------------------------------------------------------------------------------------------------------------- comparison
say('\n== 5. Single neuron vs network (spikes per cell over 1800 s; network = RS cells)')
rows_cmp = []
for j in (1, 2):
    f = FIELDS[j]
    sn_d8 = SN8[f][0] - SN8[0.0][0]
    line = f'  step 8, {f:g} V/m: single neuron ΔN {sn_d8:+d}'
    for k in RUN:
        d = (S8[k]['N'][CMP[j - 1]] - S8[k]['N']['0 V/m'])[MASK['RS']]
        dc = (S8[k]['N']['chaos ref'] - S8[k]['N']['0 V/m'])[MASK['RS']]
        line += (f' | STDP {k}: mean ΔN {d.mean():+.2f}, mean |ΔN| {np.abs(d).mean():.2f} (max {np.abs(d).max()}) vs chaos ref '
                 f'mean |ΔN| {np.abs(dc).mean():.2f}')
        rows_cmp.append(['step8', k, f, sn_d8, d.mean(), np.abs(d).mean(), np.abs(d).max(), np.abs(dc).mean()])
    say(line)
for j in (1, 2):
    f = FIELDS[j]
    d, lo, hi, p, mdd, se = SNEFF[j]
    line = f'  step 9, {f:g} V/m: single neuron Δ {d:+.2f} [{lo:+.2f}, {hi:+.2f}] (MDD80 {mdd:.2f})'
    for k in RUN:
        e = EFF[(k, 'RS', j)]
        line += f' | STDP {k}: Δ {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}] (MDD80 {e[4]:.2f})'
        rows_cmp.append(['step9', k, f, d, e[0], e[1], e[2], e[4]])
    say(line)
say(f'  step 9 SD over reps at 0 V/m: single neuron {SN9[0.0].std(ddof=1):.2f}; network RS per cell (median) '
    + ', '.join(f'STDP {k} {np.median(S9[k]["n"][0][:, MASK["RS"]].std(0, ddof=1)):.2f}' for k in RUN)
    + '; RS population mean ' + ', '.join(f'STDP {k} {S9[k]["per"]["RS"][0].std(ddof=1):.2f}' for k in RUN))
write_csv('single_vs_network.csv', ['step', 'stdp', 'field', 'single_neuron_dN', 'net_a', 'net_b', 'net_c', 'net_d'], rows_cmp)

# ---------------------------------------------------------------------------------------------------------------- figures
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#b9b8b2', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'text.color': INK, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'legend.frameon': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False})
rng = np.random.default_rng(0)
fig, ax = plt.subplots(3, 2, figsize=(12.5, 11.5), sharey='row', constrained_layout=True)
for col, k in enumerate(RUN):
    a = ax[0, col]
    N = S8[k]['N']
    a.axhspan(-1, 1, color='#e4e3df', zorder=0, label='single neuron, step 8: |ΔN| ≤ 1')
    for ip, p in enumerate(POPS):
        idx = np.flatnonzero(MASK[p])
        for ix, x in enumerate(CMP):
            d = (N[x] - N['0 V/m'])[idx]
            a.scatter(ip * 4 + ix + rng.uniform(-0.28, 0.28, len(d)), d, s=18, color=COL[x], edgecolor=SURF, linewidth=0.6,
                      zorder=3, label=x if ip == 0 else None)
    a.set_yscale('symlog', linthresh=1)
    a.set_xticks([1, 5, 9])
    a.set_xticklabels(['RS (36 cells)', 'FS (6)', 'LTS (6)'])
    a.grid(axis='x', visible=False)
    a.set_ylabel('ΔN per cell vs 0 V/m run (spikes / 1800 s)')
    a.set_title(f'Step 8 (noise-free), STDP {k}: per-cell spike-count difference')
    a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.07), ncol=4)
    a = ax[1, col]
    a.axhline(1, color=INK2, lw=0.9, ls='--', label='1 spike (single neuron, 1 V/m)')
    for x in CMP:
        D = S8[k]['cum'][x] - S8[k]['cum']['0 V/m']
        r = np.sqrt((D[MASK['RS']] ** 2).mean(0))
        a.plot(TG, r, color=COL[x], lw=1.6, label=x)
    a.set_xscale('log')
    a.set_yscale('symlog', linthresh=1)
    a.set_xlabel('time since TI onset (s)')
    a.set_ylabel('RMS over RS cells of cumulative ΔN')
    a.set_title(f'Step 8, STDP {k}: growth of the count difference')
    a.legend(fontsize=8, loc='upper left')
    a = ax[2, col]
    for x in RUNS8:
        a.plot(MID, S8[k]['bins'][(x, 'RS')], color=COL[x], lw=1.1, label=x)
    a.set_xlabel('time since TI onset (s)')
    a.set_ylabel('RS rate, 10-s bins (Hz)')
    a.set_title(f'Step 8, STDP {k}: RS population rate')
    a.legend(fontsize=8, ncol=2, loc='center right')
fig.savefig(f'{OUT}/fig1_step8.png', dpi=150)
plt.close(fig)

fig, ax = plt.subplots(2, 2, figsize=(14, 10.5), constrained_layout=True)
for a, k, mk in ((ax[0, 0], 'on', 'o'), (ax[0, 1], 'off', 's')):
    y, yt, yl = 0, [], []
    for p in POPS:
        for j in (1, 2):
            d, lo, hi = EFF[(k, p, j)][:3]
            c = COL[CMP[j - 1]]
            a.errorbar([d], [y], xerr=[[d - lo], [hi - d]], fmt=mk, color=c, mfc=c if k == 'on' else SURF, mec=c, ms=7, lw=1.8,
                       capsize=3)
            yt.append(y)
            yl.append(f'{p}, {FIELDS[j]:g} V/m')
            y += 1
    hand = [Line2D([], [], marker=mk, ls='', color=INK2, mfc=INK2 if k == 'on' else SURF, label=f'network, STDP {k}')]
    if k == 'off':
        for j in (1, 2):
            d, lo, hi = SNEFF[j][:3]
            c = COL[CMP[j - 1]]
            a.errorbar([d], [y], xerr=[[d - lo], [hi - d]], fmt='D', color=c, ms=7, lw=1.8, capsize=3)
            yt.append(y)
            yl.append(f'single neuron, {FIELDS[j]:g} V/m')
            y += 1
        hand.append(Line2D([], [], marker='D', ls='', color=INK2, label='single neuron (ti1800 run)'))
    a.axvline(0, color=INK2, lw=0.8)
    a.set_yticks(yt)
    a.set_yticklabels(yl)
    a.invert_yaxis()
    a.grid(axis='y', visible=False)
    a.set_xlabel('Δ mean spikes per cell over 1800 s vs 0 V/m (95% CI)')
    a.set_title(f'Step 9 (100 noisy reps per field), STDP {k}' + (' + single neuron' if k == 'off' else '') + ': field effect')
    a.legend(handles=hand + [Line2D([], [], lw=6, color=COL['0.5 V/m'], label='0.5 V/m'),
                             Line2D([], [], lw=6, color=COL['1 V/m'], label='1 V/m')], fontsize=8, loc='best')
t1 = np.arange(1, 1801)
a = ax[1, 0]
for j, x in enumerate(RUNS8[:3]):
    m_, s_ = W9[j][:, 1:].mean(0), W9[j][:, 1:].std(0, ddof=1)
    a.fill_between(t1, m_ - s_, m_ + s_, color=COL[x], alpha=0.14, lw=0)
    a.plot(t1, m_, color=COL[x], lw=1.6, label=f'{x} (mean ± SD, 100 reps)')
a.set_xscale('log')
a.set_xlabel('time since TI onset (s)')
a.set_ylabel('mean RS→RS weight change (%)')
a.set_title('Step 9, STDP on: weights')
a.legend(fontsize=8)
a = ax[1, 1]
for x in RUNS8:
    a.plot(t1, S8['on']['dw'][x][1:], color=COL[x], lw=1.4, label=x)
    a.annotate(x, (t1[-1], S8['on']['dw'][x][-1]), xytext=(4, 0), textcoords='offset points', fontsize=8, color=INK2, va='center')
a.set_xscale('log')
a.set_xlabel('time since TI onset (s)')
a.set_ylabel('mean RS→RS weight change (%)')
a.set_title('Step 8 (noise-free), STDP on: weights')
a.legend(fontsize=8)
fig.savefig(f'{OUT}/fig2_step9_weights.png', dpi=150)
plt.close(fig)

npass = sum(c[1] for c in CHECKS)
say(f'\n{npass} of {len(CHECKS)} checks passed' + ('' if npass == len(CHECKS) else '; FAILED: ' + '; '.join(c[0] for c in CHECKS if not c[1])))
say(f'files: {sorted(os.listdir(OUT))}')
LOG.close()
