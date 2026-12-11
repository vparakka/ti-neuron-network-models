"""
pool_reps.py (new 2026-11-02; user: incorporate the previous run's data): pools a finished reps run (tinet.py reps)
with the run it was made from (run_settings.json reps_of.run, OLD_RUN in config.sh) and compares its step-8 rerun with
the old run's step 8. Reads RUN/run_settings.json, RUN/burnin.npz, RUN/results/grid_parallel_noisy.npz (made by finish),
RUN/results/grid_chunks/grid_parallel_baseline_000.npz and OLD_RUN's run_settings.json, burnin.npz,
results/grid_parallel_noisy.npz and results/grid_chunks/grid_parallel_baseline{,_zoom}_000.npz. Writes only a new
folder, RUN/pooled_<stamp>/ (or --out); nothing else in RUN or OLD_RUN is written.

    $VENV/bin/python pool_reps.py RUN_DIR             (on IU, after finish; a few minutes on a login node)

Before pooling it stops unless both burn-ins have the sha1 the reps run recorded, both merged step-9 files have the same
settings (TI, beat, dt, currents, noise, STDP rule and spec weights, cell types, burn-in), every field of the reps run is
a coarse step-9 field of the old run and no seed occurs twice.

Step 9, at each field of the reps run (0, 0.5 and 1.0 V/m), for the old repetitions (100), the new ones (1,500) and the
two pooled (1,600): per repetition the population mean rate (RS, FS, LTS; the merged files' `rates`) and the change of
the mean RS->RS weight over the TI (dW, %: 100 * (ee_mean at the end / mean spec weight - 1)); per field mean, SD and
95% CI; change from 0 V/m within the same set, with its Welch 95% CI, Welch's t test and Mann-Whitney U, Holm over the
nonzero fields. These are the statistics of analyze_tinet_stdp.py (whose Holm ran over 18 fields, here over
2). Per field also new against old (Welch, Mann-Whitney U): the two sets differ only in their seeds.

Step 8 (if the reps run has it): per field, the rerun from the perturbed burn-in against the old run's step 8 at that
field: rate and PLV of the pooled spikes after 0.1 s (compute_plv; Rayleigh p) per population, FS Holm over the fields,
the first spike-time difference, the correlation of the RS spike counts in 5-s bins and dW.

Outputs: step9_pooled.csv, step9_new_vs_old.csv, step9_per_rep.npz (the per-repetition values), step8_vs_old.csv,
summary.json, summary.md and a copy of this script.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'model'))
from analysis_duration import compute_plv  # noqa: E402

POPS = ('RS', 'FS', 'LTS')                      # cell_type 0, 1, 2
METRICS = POPS + ('dW',)
C, BEAT_HZ, DISCARD, BIN_S = 48, 20.0, 0.1, 5.0
NOISY = 'grid_parallel_noisy.npz'
SAME = ('ti_duration_s', 'beat_freqs', 'f1', 'orientation', 'precision', 'i_inject', 'i_fs', 'noise_amp', 'noise_tau',
        'ee_t', 'ee_spec', 'stdp', 'dw_rel', 'burned_in', 'dt_ms', 'cell_type', 'burnin_t_end_ms', 'burnin_rate_cells',
        'burnin_n_spikes')


def sha1(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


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


def load_json(path):
    with open(path) as f:
        return json.load(f)


def step9(run, st, old, ct, out):
    r = st['reps_of']
    fn, fo = os.path.join(run, 'results', NOISY), os.path.join(old, 'results', NOISY)
    N, O = np.load(fn), np.load(fo)
    bad = [k for k in SAME if not np.array_equal(N[k], O[k])]
    if bad:
        raise SystemExit(f'pool_reps.py: {fn} and {fo} differ in {bad}')
    if not np.array_equal(N['cell_type'], ct):
        raise SystemExit('pool_reps.py: the cell types differ from model/spec_NET.npz')
    if float(N['ti_duration_s']) != st['ti_duration_s'] or N['beat_freqs'].tolist() != [BEAT_HZ]:
        raise SystemExit(f'pool_reps.py: {fn}: TI {N["ti_duration_s"]} s, beats {N["beat_freqs"]} Hz')
    E = N['E_fields']
    if E.tolist() != r['fields'] or E[0] != 0.0 or N['is_zoom'].any() or N['rates'].shape[2] != r['n_reps']:
        raise SystemExit(f'pool_reps.py: {fn}: fields {E.tolist()}, {N["rates"].shape[2]} repetitions; reps_of: '
                         f'{r["fields"]}, {r["n_reps"]}')
    jo = []
    for e in E:
        k = np.flatnonzero((O['E_fields'] == e) & ~O['is_zoom'])
        if len(k) != 1:
            raise SystemExit(f'pool_reps.py: {e} V/m is not one coarse step-9 field of {fo}')
        jo.append(int(k[0]))
    so, sn = O['seeds'][0][jo], N['seeds'][0]
    seeds = np.concatenate([so.ravel(), sn.ravel()])
    if len(np.unique(seeds)) != seeds.size:
        raise SystemExit('pool_reps.py: a seed occurs twice in the old and new repetitions')
    w0m = float(N['ee_spec'].mean())

    def per_rep(D, idx):
        R = D['rates'][0][idx]                                   # (fields, reps, cells)
        y = {p: R[:, :, ct == k].mean(axis=2) for k, p in enumerate(POPS)}
        y['dW'] = 100 * (D['ee_mean'][0][idx][:, :, -1] / w0m - 1)
        return y

    Y = dict(old=per_rep(O, jo), new=per_rep(N, slice(None)))
    Y['pooled'] = {m: np.concatenate([Y['old'][m], Y['new'][m]], axis=1) for m in METRICS}
    res, rows = {}, []
    for name, y_ in Y.items():
        res[name] = {}
        for m in METRICS:
            y = y_[m]
            n = y.shape[1]
            mean, sd = y.mean(axis=1), y.std(axis=1, ddof=1)
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            t = [two_groups(y[j], y[0]) if j else (0.0, 0.0, 0.0, 1.0, 1.0) for j in range(len(E))]
            d, lo, hi, pw, pm = (np.array([x[i] for x in t]) for i in range(5))
            ph, pmh = np.ones(len(E)), np.ones(len(E))
            ph[1:], pmh[1:] = holm(pw[1:]), holm(pm[1:])
            res[name][m] = dict(n=n, mean=mean.tolist(), sd=sd.tolist(), ci95_half=half.tolist(), delta=d.tolist(),
                                delta_lo=lo.tolist(), delta_hi=hi.tolist(), p_welch=pw.tolist(), p_holm=ph.tolist(),
                                p_mwu=pm.tolist(), p_mwu_holm=pmh.tolist())
            rows += [[name, m, E[j], n, mean[j], sd[j], mean[j] - half[j], mean[j] + half[j], d[j], lo[j], hi[j], pw[j],
                      ph[j], pm[j], pmh[j]] for j in range(len(E))]
    cons, crow = {}, []
    for m in METRICS:
        t = [two_groups(Y['new'][m][j], Y['old'][m][j]) for j in range(len(E))]
        cons[m] = dict(zip(('new_minus_old', 'lo', 'hi', 'p_welch', 'p_mwu'), ([x[i] for x in t] for i in range(5))))
        crow += [[m, E[j], Y['old'][m].shape[1], Y['new'][m].shape[1], Y['old'][m][j].mean(), Y['new'][m][j].mean()]
                 + list(t[j]) for j in range(len(E))]
    with open(os.path.join(out, 'step9_pooled.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'metric', 'E_V_per_m', 'n_reps', 'mean', 'sd', 'ci95_lo', 'ci95_hi', 'change_from_0',
                    'change_ci95_lo', 'change_ci95_hi', 'p_welch', 'p_holm', 'p_mannwhitney', 'p_mannwhitney_holm'])
        w.writerows(rows)
    with open(os.path.join(out, 'step9_new_vs_old.csv'), 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'E_V_per_m', 'n_old', 'n_new', 'mean_old', 'mean_new', 'new_minus_old', 'ci95_lo',
                    'ci95_hi', 'p_welch', 'p_mannwhitney'])
        w.writerows(crow)
    np.savez(os.path.join(out, 'step9_per_rep.npz'), E_fields=E, metrics=np.array(METRICS),
             y_old=np.stack([Y['old'][m] for m in METRICS]), y_new=np.stack([Y['new'][m] for m in METRICS]),
             seeds_old=so, seeds_new=sn, units=np.array('rates Hz (population mean of the cells); dW %'))
    return dict(E_fields=E.tolist(), old_fields_index=jo, n=dict(old=int(so.shape[1]), new=int(sn.shape[1])),
                seeds_old=[int(so.min()), int(so.max())], seeds_new=[int(sn.min()), int(sn.max())],
                inputs={fn: sha1(fn), fo: sha1(fo)}, stats=res, new_vs_old=cons)


def trains(d, b):
    p, t = d['spike_ptr'], d['spike_t']
    return [t[p[b * C + c]:p[b * C + c + 1]] for c in range(C)]


def first_diff(a, b, tol=1e-6):
    n = min(len(a), len(b))
    k = np.flatnonzero(np.abs(a[:n] - b[:n]) > tol)
    if len(k):
        return float(min(a[k[0]], b[k[0]]))
    return float((a if len(a) > len(b) else b)[n]) if len(a) != len(b) else None


def pop_stats(tr, rate, ct):
    out = {}
    for k, p in enumerate(POPS):
        pooled = np.concatenate([tr[c] for c in np.flatnonzero(ct == k)])
        plv, _, pv = compute_plv(pooled, BEAT_HZ)
        out[p] = dict(rate_hz=float(rate[ct == k].mean()), n_pooled=int((pooled > DISCARD).sum()), plv=float(plv),
                      rayleigh_p=float(pv))
    return out


def step8(run, st, old, ost, ct, out):
    p8 = st['reps_of'].get('step8')
    if not p8:
        return None
    E, ti = st['fields']['grid_parallel_baseline'], st['ti_duration_s']
    f = os.path.join(run, 'results', 'grid_chunks', 'grid_parallel_baseline_000.npz')
    d = np.load(f)
    if (E != p8['fields'] or float(d['perturb_sigma_mV']) != p8['sigma_mV'] or int(d['perturb_seed']) != p8['seed']
            or d['rate'].shape != (len(E), C) or not np.isclose(d['ee_t'][-1], ti)):
        raise SystemExit(f'pool_reps.py: {f} does not match the step-8 settings {p8} (TI {ti} s)')
    inputs = {f: sha1(f)}
    S = dict(fields=E, perturbation=p8, gpu_seconds=float(d['gpu_seconds']), gpu=str(d['gpu_name']), per_field=[])
    for b, e in enumerate(E):
        for key, stage in (('fields', ''), ('zoom_fields', '_zoom')):
            if e in ost[key]['grid_parallel_baseline']:
                fo = os.path.join(old, 'results', 'grid_chunks', f'grid_parallel_baseline{stage}_000.npz')
                o, j = np.load(fo), ost[key]['grid_parallel_baseline'].index(e)
                inputs[fo] = sha1(fo)
                break
        else:
            raise SystemExit(f'pool_reps.py: {e} V/m is not in the old step 8')
        if not np.array_equal(d['ee_spec'], o['ee_spec']):
            raise SystemExit(f'pool_reps.py: {f} and {fo} differ in ee_spec')
        tn, to = trains(d, b), trains(o, j)
        fd = [x for x in (first_diff(tn[c], to[c]) for c in range(C)) if x is not None]
        bins = np.arange(0, ti + 1e-9, BIN_S)
        rs = np.flatnonzero(ct == 0)
        hn, ho = (np.histogram(np.concatenate([x[c] for c in rs]), bins)[0] if len(bins) > 2 else np.zeros(1)
                  for x in (tn, to))
        fs = np.flatnonzero(ct == 1)
        S['per_field'].append(dict(
            E=e, old_chunk=fo, old_index=j, perturbed=pop_stats(tn, d['rate'][b], ct), old=pop_stats(to, o['rate'][j], ct),
            first_spike_difference_s=min(fd) if fd else None, cells_differing=len(fd),
            rs_5s_bin_counts_corr=float(np.corrcoef(hn, ho)[0, 1]) if hn.std() > 0 and ho.std() > 0 else None,
            dw_pct_perturbed=float(100 * (d['ee_mean'][b, -1] / d['ee_spec'].mean() - 1)),
            dw_pct_old=float(100 * (o['ee_mean'][j, -1] / o['ee_spec'].mean() - 1)),
            fs_spikes_per_cell_perturbed=[int((tn[c] > DISCARD).sum()) for c in fs],
            fs_spikes_per_cell_old=[int((to[c] > DISCARD).sum()) for c in fs]))
    for f_, h in zip(S['per_field'], holm([x['perturbed']['FS']['rayleigh_p'] for x in S['per_field']])):
        f_['perturbed']['FS']['holm_p_over_fields'] = float(h)
    with open(os.path.join(out, 'step8_vs_old.csv'), 'x', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['E_V_per_m', 'population', 'start', 'rate_hz', 'n_spikes_pooled', 'plv', 'rayleigh_p',
                    'holm_p_over_fields'])
        for x in S['per_field']:
            for p in POPS:
                for s in ('perturbed', 'old'):
                    v = x[s][p]
                    w.writerow([x['E'], p, s, v['rate_hz'], v['n_pooled'], v['plv'], v['rayleigh_p'],
                                v.get('holm_p_over_fields', '')])
    S['inputs'] = inputs
    return S


def summary_md(S, out):
    L = [f'# Reps run pooled with the old run ({S["made"]})', '', f'- reps run: `{S["run"]}`', f'- old run: `{S["old"]}`',
         f'- burn-in sha1 (both): {S["burnin_sha1"]}', '']
    P = S.get('step9')
    if P:
        L += [f'## Step 9: change from 0 V/m (old n {P["n"]["old"]}, new n {P["n"]["new"]}, pooled n '
              f'{P["n"]["old"] + P["n"]["new"]} per field; Holm over {len(P["E_fields"]) - 1} fields)', '',
              '| metric | E (V/m) | set | mean | change from 0 (95% CI) | p Welch | p Holm | p MWU Holm |',
              '|---|---|---|---|---|---|---|---|']
        for m in METRICS:
            u = ' %' if m == 'dW' else ' Hz'
            for j, e in enumerate(P['E_fields']):
                for s in ('old', 'new', 'pooled'):
                    r = P['stats'][s][m]
                    L.append(f'| {m} | {e:g} | {s} | {r["mean"][j]:.4f}{u} | ' + (
                        f'{r["delta"][j]:+.4f} ({r["delta_lo"][j]:+.4f}, {r["delta_hi"][j]:+.4f}) | '
                        f'{r["p_welch"][j]:.3g} | {r["p_holm"][j]:.3g} | {r["p_mwu_holm"][j]:.3g} |' if j else
                        '- | - | - | - |'))
        L += ['', 'New against old at the same field (they differ only in their seeds):', '',
              '| metric | E (V/m) | new - old (95% CI) | p Welch | p MWU |', '|---|---|---|---|---|']
        for m in METRICS:
            c = P['new_vs_old'][m]
            for j, e in enumerate(P['E_fields']):
                L.append(f'| {m} | {e:g} | {c["new_minus_old"][j]:+.4f} ({c["lo"][j]:+.4f}, {c["hi"][j]:+.4f}) | '
                         f'{c["p_welch"][j]:.3g} | {c["p_mwu"][j]:.3g} |')
        L.append('')
    Q = S.get('step8')
    if Q:
        L += [f'## Step 8 from the perturbed burn-in (V + N(0, {Q["perturbation"]["sigma_mV"]:g} mV), RandomState('
              f'{Q["perturbation"]["seed"]})) against the old step 8', '',
              '| E (V/m) | population | perturbed: rate, PLV (p, n) | old: rate, PLV (p, n) |', '|---|---|---|---|']
        for x in Q['per_field']:
            for p in POPS:
                a, q = x['perturbed'][p], x['old'][p]
                L.append(f'| {x["E"]:g} | {p} | {a["rate_hz"]:.4f} Hz, {a["plv"]:.4f} ({a["rayleigh_p"]:.3g}, '
                         f'{a["n_pooled"]}) | {q["rate_hz"]:.4f} Hz, {q["plv"]:.4f} ({q["rayleigh_p"]:.3g}, '
                         f'{q["n_pooled"]}) |')
        L.append('')
        for x in Q['per_field']:
            L.append(f'- {x["E"]:g} V/m: FS Holm p over the {len(Q["per_field"])} fields '
                     f'{x["perturbed"]["FS"]["holm_p_over_fields"]:.3g}; first spike-time difference from the old run '
                     f'at {x["first_spike_difference_s"]} s ({x["cells_differing"]} of {C} cells differ); RS 5-s counts '
                     f'r = {x["rs_5s_bin_counts_corr"]}; dW {x["dw_pct_perturbed"]:+.3f}% (old {x["dw_pct_old"]:+.3f}%); '
                     f'FS spikes per cell {x["fs_spikes_per_cell_perturbed"]} (old {x["fs_spikes_per_cell_old"]})')
    with open(os.path.join(out, 'summary.md'), 'x') as f:
        f.write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run_dir', help='a finished reps run (tinet.py reps, then finish)')
    ap.add_argument('--out', default=None, help='new output folder (default RUN_DIR/pooled_<stamp>)')
    ap.add_argument('--steps', default='8,9', help='steps to do (default 8,9)')
    a = ap.parse_args()
    run = os.path.abspath(a.run_dir)
    steps = {int(x) for x in a.steps.split(',')}
    if not steps or steps - {8, 9}:
        raise SystemExit(f'pool_reps.py: --steps {a.steps}: 8 and/or 9')
    st = load_json(os.path.join(run, 'run_settings.json'))
    r = st.get('reps_of')
    if not r:
        raise SystemExit(f'pool_reps.py: {run} is not a reps run')
    old = r['run']
    ost = load_json(os.path.join(old, 'run_settings.json'))
    for p in (os.path.join(run, 'burnin.npz'), os.path.join(old, 'burnin.npz')):
        if sha1(p) != r['burnin_sha1']:
            raise SystemExit(f'pool_reps.py: {p} does not have the sha1 {r["burnin_sha1"]}')
    need = ([os.path.join(run, 'results', NOISY), os.path.join(old, 'results', NOISY)] if 9 in steps else []) + (
        [os.path.join(run, 'results', 'grid_chunks', 'grid_parallel_baseline_000.npz')] if 8 in steps and
        r.get('step8') else [])
    missing = [p for p in need if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f'pool_reps.py: missing {missing} (is the run finished? tinet.py status {run})')
    ct = np.load(os.path.join(HERE, 'model', 'spec_NET.npz'))['cell_type'].astype(int)
    made = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    out = os.path.abspath(a.out or os.path.join(run, f'pooled_{datetime.now().strftime("%Y%m%d_%H%M%S")}'))
    os.makedirs(out, exist_ok=False)
    S = dict(made=made, script=os.path.abspath(__file__), script_sha1=sha1(__file__), run=run, old=old,
             burnin_sha1=r['burnin_sha1'], steps=sorted(steps))
    if 9 in steps:
        S['step9'] = step9(run, st, old, ct, out)
    if 8 in steps:
        S['step8'] = step8(run, st, old, ost, ct, out)
    with open(os.path.join(out, 'summary.json'), 'x') as f:
        json.dump(S, f, indent=1)
    summary_md(S, out)
    shutil.copy2(os.path.abspath(__file__), out)
    print(open(os.path.join(out, 'summary.md')).read())
    print(f'pool_reps.py: wrote {out}')


if __name__ == '__main__':
    main()
