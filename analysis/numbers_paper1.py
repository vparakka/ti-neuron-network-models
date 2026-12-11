"""
Numbers of the 60 s neuron runs (2026-10-08; the paper's values are in results/neuron/a1_a2_60s/), from a results
folder of experiments/a1_a2_neuron_60s (results_gpu_<stamp>/), with analysis_duration (TI duration read from each
grid file).

Reads the outputs of the paper-1 pipeline run (main via paper1_figures), analyses them with
analysis.py and the statistics of plotting.fig11, reruns the short protocols of figures 3 and 9 to count
their spikes, and simulates 5 s at 0 nA for the resting potential. Writes numbers_paper1.json into that results folder
(refuses to overwrite).
Figure 9's burned-in state: main does not save it. burnin.burn_in is deterministic, so the state saved by
paper2_main (same current, dt and function) is used, after checking that it reproduces the E = 0 spike
times of the baseline grid.
Run:  NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 python3 -u analysis/numbers_paper1.py <results dir>
"""
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(TOP, 'neuron')]   # TOP: repo root

import main as M  # noqa: E402  (sets simulator.DT)
from analysis_duration import analyze_grid, compute_firing_rate  # noqa: E402
from cell import build_cell, init_state  # noqa: E402
from simulator import run_simulation, DT  # noqa: E402
from scipy import stats  # noqa: E402


def r(x, n=3):
    return None if x is None else (float(np.round(x, n)) if np.isfinite(x) else str(x))


def main(resdir):
    out_json = os.path.join(resdir, 'numbers_paper1.json')   # next to the run's results
    if os.path.exists(out_json):
        raise FileExistsError(out_json)
    N = {}
    v = json.load(open(os.path.join(resdir, 'validation_hay2011_table1.json')))
    N['validation'] = dict(passed=v.get('passed'), dt=v['dt'], i_ref=v['i_ref'],
                           worst_gated_z=v.get('worst_gated_z'), fails=v.get('fails'),
                           levels=v['levels'], bac=v['bac'])
    print('validation', {k: N['validation'][k] for k in ('passed', 'dt', 'i_ref', 'worst_gated_z', 'fails')})
    for lev in v['levels']:
        print('  level', {k: (r(x) if isinstance(x, float) else x) for k, x in lev.items() if not isinstance(x, (list, dict))})
    for name in sorted(f for f in os.listdir(resdir) if f.endswith('.npz') and not f.startswith('grid_')):
        d = np.load(os.path.join(resdir, name), allow_pickle=True)
        N[name] = {k: d[k].tolist() for k in d.files if d[k].size < 64}
        print(name, N[name])
    cell = build_cell()
    rest = run_simulation(cell, E_field=0.0, duration=5.0, dt=DT, i_inject=0.0, rec_every=200,
                          state=init_state(cell))
    N['rest'] = dict(V_end=float(rest['soma_v'][-1]), V_drift_last_1s=float(rest['soma_v'][-1] - rest['soma_v'][-201]),
                     n_spikes=len(rest['spike_times']))
    print('rest at 0 nA after 5 s:', N['rest'])

    par = analyze_grid(os.path.join(resdir, 'grid_parallel.npz'))
    perp = analyze_grid(os.path.join(resdir, 'grid_perpendicular.npz'))
    bf, E = par['beat_freqs'], par['E_fields']
    N['E_fields'] = E.tolist()
    N['thr_par'] = dict(zip(map(float, bf), map(r, par['thresholds'])))
    N['thr_perp'] = dict(zip(map(float, bf), map(r, perp['thresholds'])))
    N['rate_par_800'] = dict(zip(map(float, bf), map(r, par['rate_map'][:, -1])))
    N['rate_perp_max'] = r(perp['rate_map'].max())
    N['rate_par_by_E_bf20'] = dict(zip(map(float, E), map(r, par['rate_map'][list(bf).index(20)])))
    N['rate_perp_by_E_bf20'] = dict(zip(map(float, E), map(r, perp['rate_map'][list(bf).index(20)])))
    j600 = int(np.argmin(np.abs(E - 600.0)))
    N['diff_par_perp_at'] = [float(E[j600]), dict(zip(map(float, bf), map(r, par['rate_map'][:, j600] - perp['rate_map'][:, j600])))]
    plv = {}
    for i, b in enumerate(bf):
        if b == 0:
            continue
        on = par['rate_map'][i] > 1.0
        plv[float(b)] = dict(min=r(par['plv_map'][i][on].min()) if on.any() else None,
                             max=r(par['plv_map'][i][on].max()) if on.any() else None,
                             at_800=r(par['plv_map'][i][-1]), p_at_800=r(par['pval_map'][i][-1], 6))
    N['plv_suprathreshold'] = plv
    print('E fields', np.round(E, 1).tolist())
    for k in ('thr_par', 'thr_perp', 'rate_par_800', 'rate_perp_max', 'diff_par_perp_at', 'plv_suprathreshold'):
        print(k, N[k])
    print('rate_par_by_E (20 Hz beat)', N['rate_par_by_E_bf20'])

    # figure 3 protocol (plotting.fig3_voltage_traces): 0.1 s settle from rest, 0.2 s at 20 Hz beat
    f3 = {}
    for Ef in (100.0, 300.0, 600.0):
        st = init_state(cell)
        run_simulation(cell, E_field=0.0, duration=0.1, dt=DT, rec_every=0, state=st)
        res = run_simulation(cell, f1=1000.0, f2=1020.0, E_field=Ef, orientation='parallel', duration=0.2, dt=DT,
                             rec_every=0, state=st)
        f3[Ef] = len(res['spike_times'])
    N['fig3_spikes_in_0.2s'] = f3
    print('fig3 spikes in 0.2 s:', f3)

    bl_file = os.path.join(resdir, 'grid_parallel_baseline.npz')
    bl = analyze_grid(bl_file)
    blraw = np.load(bl_file, allow_pickle=True)
    Eb, bfb = bl['E_fields'], bl['beat_freqs']
    e0 = int(np.argmin(np.abs(Eb)))
    base = float(np.mean(bl['rate_map'][:, e0]))
    dr = bl['rate_map'] - base
    N['baseline'] = dict(rate_E0_per_beat=dict(zip(map(float, bfb), map(r, bl['rate_map'][:, e0]))), mean=base,
                         burn={k: blraw[k].tolist() for k in blraw.files if k.startswith(('burn', 't_burn', 'rate_late', 'cycle'))})
    for lo, hi, key in ((0.05, 2.05, 'dr_0_2'), (2.05, 10.05, 'dr_2_10'), (10.05, 1e9, 'dr_above_10')):
        m = (Eb > lo) & (Eb <= hi)
        N['baseline'][key] = dict(min=r(dr[:, m].min()), max=r(dr[:, m].max()),
                                  per_beat_max=dict(zip(map(float, bfb), map(r, dr[:, m].max(axis=1)))),
                                  per_beat_min=dict(zip(map(float, bfb), map(r, dr[:, m].min(axis=1)))))
    j10 = int(np.argmin(np.abs(Eb - 10.0)))
    j500 = int(np.argmin(np.abs(Eb - 500.0)))
    N['baseline']['dr_at_10'] = [float(Eb[j10]), dict(zip(map(float, bfb), map(r, dr[:, j10])))]
    N['baseline']['dr_at_500'] = [float(Eb[j500]), dict(zip(map(float, bfb), map(r, dr[:, j500])))]
    first = {}
    for i, b in enumerate(bfb):
        k = np.where(np.abs(dr[i]) > 0.5)[0]
        first[float(b)] = float(Eb[k[0]]) if len(k) else None
    N['baseline']['first_E_with_change'] = first
    N['baseline']['dr_by_E_bf0'] = dict(zip(map(float, Eb), map(r, dr[0])))
    N['baseline']['dr_by_E_bf20'] = dict(zip(map(float, Eb), map(r, dr[list(bfb).index(20)])))
    print('baseline', json.dumps(N['baseline'], default=str))

    # figure 9 (plotting.fig9_baseline_voltage_traces): from the burned-in state, 0.5 s at 20 Hz beat
    bst = np.load(os.path.join(TOP, 'runs', 'paper2', 'results', 'burnin_state.npz'))['state']
    chk = run_simulation(cell, f1=1000.0, f2=1000.0, E_field=0.0, orientation='parallel', duration=1.0, dt=DT,
                         i_inject=M.I_INJECT, rec_every=0, state=bst.copy())
    g0 = blraw['spike_times'][0, e0]
    same = np.array_equal(chk['spike_times'], g0[g0 < 1.0])   # first 1 s of the 60 s grid run
    print('burn-in state reproduces the E = 0 baseline run:', same)
    f9 = {}
    for Ef in (0.0, 100.0, 400.0):
        res = run_simulation(cell, f1=1000.0, f2=1020.0, E_field=Ef, orientation='parallel', duration=0.5, dt=DT,
                             i_inject=M.I_INJECT, rec_every=0, state=bst.copy())
        f9[Ef] = len(res['spike_times'])
    N['fig9_spikes_in_0.5s'] = dict(same_state=bool(same), counts=f9)
    print('fig9 spikes in 0.5 s:', f9)

    nz = np.load(os.path.join(resdir, 'grid_parallel_noisy.npz'), allow_pickle=True)
    rates, nbf, nE = nz['rates'], nz['beat_freqs'], nz['E_fields']
    b0 = float(np.mean(rates[:, int(np.argmin(np.abs(nE))), :]))
    d = rates - b0
    groups = [d[i, nE > 0.05, :].ravel() for i in range(len(nbf))]
    F, p = stats.f_oneway(*groups)
    n_obs = sum(len(g) for g in groups)
    post = {}
    if p < 0.05:
        for i in range(1, len(groups)):
            post[float(nbf[i])] = r(min(stats.ttest_ind(groups[0], groups[i])[1] * (len(groups) - 1), 1.0), 6)
    sem = np.std(d, axis=2) / np.sqrt(rates.shape[2])
    N['noisy'] = dict(baseline_mean=b0, F=float(F), df=[len(groups) - 1, n_obs - len(groups)], p=float(p),
                      group_mean=dict(zip(map(float, nbf), [r(np.mean(g)) for g in groups])),
                      posthoc_bonf=post, sem_range=[r(sem.min()), r(sem.max())],
                      mean_dr_range=[r(np.mean(d, axis=2).min()), r(np.mean(d, axis=2).max())],
                      n_reps=int(rates.shape[2]), noise=[float(nz['noise_amp']), float(nz['noise_tau'])])
    print('noisy', json.dumps(N['noisy']))
    json.dump(N, open(out_json, 'x'), indent=1, default=str)


if __name__ == '__main__':
    main(sys.argv[1])
