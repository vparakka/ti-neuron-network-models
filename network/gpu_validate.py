#!/usr/bin/env python3
"""Validation of the GPU port (vc2010_gpu.py) against NEURON (added 2026-10-15).

Gates (all runs: finitialize(V_INIT), 100 ms without field, then 1000 ms of the protocol, 36 degC):
  V1  isolated RS, FS, LTS; no field; soma(0.5) current step of 0.110 / 0.177 / 0.078 nA from 100 to
      1100 ms (the currents of ti_dtcheck_2026_10_14.py); dt 0.025, 0.005, 0.001 ms.
      Pass: identical spike counts. Reported: largest spike-time and voltage differences (soma(0.5),
      soma(1), the most distal node along +y; every 0.025 ms) and of the final states.
  V2  isolated RS, FS, LTS; no current; field 400 and 800 V/m along +y with beats 0, 20 and 150 Hz,
      800 V/m at 20 Hz with the onset shifted by 1/4 envelope period, and 800 V/m at 20 Hz along +x;
      dt 0.005 and 0.001 ms. Pass: identical spike counts.
  V3  noise-free network (NET spec); field 400 and 800 V/m along +y, 20 Hz beat; dt 0.005 ms.
      Pass: identical spike counts in each population. Reported: spike-time differences, NetCon state.
The NEURON runs use vc2010_export.py in the NEURON venv (subprocesses, in parallel).

Final states are compared where the mechanism exists (gbar != 0; cad: inserted; the GPU skips the rest). NEURON's eca read
after the last step lags one step (its ion_cur updates E_Ca at the start of the next step), so eca is reported
but not compared exactly.
Usage (GPU venv): NUMBA_CACHE_DIR=<temp> python -B \
    gpu_validate.py OUTDIR [V1 V2 V3] [--reuse DIR]   (OUTDIR is created; must not exist)
--reuse DIR: take the specs and the NEURON runs from an earlier validation folder instead of rerunning them.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc2010_gpu as gpu

NRN_PY = os.environ.get('NRN_PYTHON', sys.executable)   # Python with NEURON (environment/README.md)
EXPORT = os.path.join(HERE, 'vc2010_export.py')
MODELS = ('RS', 'FS', 'LTS')
ICLAMP = {'RS': 0.110, 'FS': 0.177, 'LTS': 0.078}
SETTLE, RUN = 100.0, 1000.0
NRN_WORKERS = 4


def nrn(args, log):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with open(log, 'x') as fh:
        subprocess.run([NRN_PY, '-B', EXPORT, *args], check=True, stdout=fh, stderr=subprocess.STDOUT, env=env,
                       cwd=HERE)


def jobs_for(gate, model):
    f = dict(f1=1000.0, axis='y', shift_ms=0.0, iclamp=None)
    if gate == 'V1':
        return {0.025: [dict(f, E=0.0, beat=0.0, iclamp=[ICLAMP[model], SETTLE, RUN])],
                0.005: [dict(f, E=0.0, beat=0.0, iclamp=[ICLAMP[model], SETTLE, RUN])],
                0.001: [dict(f, E=0.0, beat=0.0, iclamp=[ICLAMP[model], SETTLE, RUN])]}
    if gate == 'V2':
        js = [dict(f, E=E, beat=b) for E in (400.0, 800.0) for b in (0.0, 20.0, 150.0)]
        js += [dict(f, E=800.0, beat=20.0, shift_ms=1000.0 / 20.0 / 4), dict(f, E=800.0, beat=20.0, axis='x')]
        return {0.005: js, 0.001: js}
    return {0.005: [dict(f, E=400.0, beat=20.0), dict(f, E=800.0, beat=20.0)]}


def rec_nodes(sp):
    i_far = int(np.argmax(np.where(sp['NI'][:, 1] == 0, sp['NP'][:, gpu.P_POSY], -np.inf)))
    return [int(sp['CI'][0, 3]), int(sp['CI'][0, 2]), i_far]


def compare(ref, k, res_k, sp, C, pops=None):
    """Spike counts per cell and spike-time differences, NEURON vs GPU, for job k."""
    st, sc = ref['spk_t_%d' % k], ref['spk_c_%d' % k]
    out = dict(n_nrn=[], n_gpu=[], max_dt_ms=0.0)
    for c in range(C):
        a = np.sort(st[sc == c])
        g = res_k[c]
        out['n_nrn'].append(int(len(a)))
        out['n_gpu'].append(int(len(g)))
        m = min(len(a), len(g))
        if m:
            out['max_dt_ms'] = max(out['max_dt_ms'], float(np.max(np.abs(a[:m] - g[:m]))))
    out['identical_counts'] = out['n_nrn'] == out['n_gpu']
    if pops is not None:
        out['pop_nrn'] = {p: int(sum(n for n, q in zip(out['n_nrn'], pops) if q == p)) for p in ('RS', 'FS', 'LTS')}
        out['pop_gpu'] = {p: int(sum(n for n, q in zip(out['n_gpu'], pops) if q == p)) for p in ('RS', 'FS', 'LTS')}
        out['identical_pop_counts'] = out['pop_nrn'] == out['pop_gpu']
    return out


def main(outdir, gates, reuse=None):
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=False)
    src = os.path.abspath(reuse) if reuse else outdir
    t0 = time.time()
    models = sorted({m for g in gates for m in (('NET',) if g == 'V3' else MODELS)})
    if not reuse:
        with ThreadPoolExecutor(NRN_WORKERS) as ex:
            list(ex.map(lambda m: nrn(['spec', m, os.path.join(outdir, 'spec_%s.npz' % m)],
                                      os.path.join(outdir, 'spec_%s.log' % m)), models))
    specs = {m: gpu.load_spec(os.path.join(src, 'spec_%s.npz' % m)) for m in models}
    tasks = []
    for g in gates:
        for m in (('NET',) if g == 'V3' else MODELS):
            sp = specs[m]
            for dt, js in jobs_for(g, m).items():
                tag = '%s_%s_dt%g' % (g, m, dt)
                ev = int(round(0.025 / dt))
                job = dict(dt=dt, n_settle=int(round(SETTLE / dt)), n_run=int(round(RUN / dt)), rec_every=ev,
                           rec_nodes=rec_nodes(sp) if g == 'V1' else [], jobs=js)
                if reuse:
                    if json.load(open(os.path.join(src, tag + '.json'))) != json.loads(json.dumps(job)):
                        raise RuntimeError('jobs of %s differ from %s' % (tag, src))
                else:
                    with open(os.path.join(outdir, tag + '.json'), 'x') as fh:
                        json.dump(job, fh, indent=1)
                tasks.append((g, m, dt, tag, job))
    if not reuse:
        print('%d NEURON reference sets, %d workers' % (len(tasks), NRN_WORKERS), flush=True)
        t1 = time.time()
        order = sorted(tasks, key=lambda x: -x[4]['n_run'] * len(x[4]['jobs']) * (30 if x[1] == 'NET' else 1))
        with ThreadPoolExecutor(NRN_WORKERS) as ex:
            list(ex.map(lambda x: nrn(['ref', x[1], os.path.join(outdir, x[3] + '.json'),
                                       os.path.join(outdir, 'nrn_' + x[3] + '.npz')],
                                      os.path.join(outdir, 'nrn_' + x[3] + '.log')), order))
        print('NEURON done in %.0f s' % (time.time() - t1), flush=True)
    report = dict(gates={}, runs={}, reused_from=reuse)
    for g, m, dt, tag, job in tasks:
        sp = specs[m]
        ref = dict(np.load(os.path.join(src, 'nrn_' + tag + '.npz')))
        rn = job['rec_nodes']
        res = gpu.protocol_a(sp, job['jobs'], dt, SETTLE, RUN, rec_nodes=rn, rec_every=job['rec_every'] if rn else 0)
        pops = list({0: 'RS', 1: 'FS', 2: 'LTS'}[int(x)] for x in sp['raw']['cell_type'])
        r = dict(gpu_wall_s=round(res['wall_s'], 1), jobs=[])
        for k, jb in enumerate(job['jobs']):
            c = compare(ref, k, res['spikes'][k], sp, sp['C'], pops if m == 'NET' else None)
            c['job'] = jb
            c['t_on_nrn'], c['t_on_gpu'] = float(ref['t_on_%d' % k]), float(res['t_on'][k])
            fin = res['batch'].state()[k]
            idx = ref['final_idx_%d' % k]
            cols = [str(x) for x in ref['final_cols']]
            dif = {}
            P = sp['NP'][idx]
            present = dict(ar_m=P[:, gpu.P_GAR] != 0, cat_m=P[:, gpu.P_GCAT] != 0, cat_h=P[:, gpu.P_GCAT] != 0,
                           cad_ca=sp['NI'][idx, gpu.I_CAD] != 0, na_m=P[:, gpu.P_GNA] != 0,
                           na_h=P[:, gpu.P_GNA] != 0, kv_n=P[:, gpu.P_GKV] != 0, km_n=P[:, gpu.P_GKM] != 0,
                           kca_n=P[:, gpu.P_GKCA] != 0, ca_m=P[:, gpu.P_GCA] != 0, ca_h=P[:, gpu.P_GCA] != 0)
            for j, name in enumerate(cols):
                msk = present.get(name, np.ones(len(idx), bool))
                a = ref['final_%d' % k][msk, j]
                b = fin[gpu.STATE_ROWS[name], idx[msk]]
                dif[name] = float(np.max(np.abs(a - b))) if msk.any() else 0.0
            c['final_max_abs_diff'] = dif
            if rn:
                rec = res['batch'].recordings()[k]            # [node, v|vext, sample]
                vn, xn = ref['v_%d' % k][:, 1:], ref['vext_%d' % k][:, 1:]
                n = min(vn.shape[1], rec.shape[2])
                c['trace_max_abs_dv_mV'] = [float(np.max(np.abs(vn[j, :n] - rec[j, 0, :n]))) for j in range(len(rn))]
                c['trace_max_abs_dvext_mV'] = [float(np.max(np.abs(xn[j, :n] - rec[j, 1, :n])))
                                               for j in range(len(rn))]
                c['trace_nodes'] = [str(sp['raw']['node_names'][j]) for j in rn]
            if m == 'NET' and 'ncw_%d' % k in ref:
                ns = res['batch'].netcon_state()[k]             # [F, D1, D2, tsyn][netcon]
                w = ref['ncw_%d' % k]
                fds = sp['SYNK'][sp['NCS']] == 1
                c['fds_state_max_abs_diff'] = [float(np.max(np.abs(w[fds, j] - ns[j, fds]))) if fds.any() else 0.0
                                               for j in range(4)]
            r['jobs'].append(c)
        report['runs'][tag] = r
        ok = all(c['identical_pop_counts'] if m == 'NET' else c['identical_counts'] for c in r['jobs'])
        report['gates'].setdefault(g, []).append(ok)
        print('%-22s counts identical: %s  max spike-time diff %.3g ms  gpu %.1f s' % (
            tag, ok, max(c['max_dt_ms'] for c in r['jobs']), r['gpu_wall_s']), flush=True)
    report['gates'] = {g: bool(all(v)) for g, v in report['gates'].items()}
    report['elapsed_s'] = round(time.time() - t0, 1)
    with open(os.path.join(outdir, 'report.json'), 'x') as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report['gates']))


if __name__ == '__main__':
    a = sys.argv[2:]
    reuse = None
    if '--reuse' in a:
        reuse = a[a.index('--reuse') + 1]
        a = a[:a.index('--reuse')] + a[a.index('--reuse') + 2:]
    main(sys.argv[1], a or ['V1', 'V2', 'V3'], reuse)
