#!/usr/bin/env python3
"""Validation of the GPU burn-in variant (vc2010_gpu_burnin.py) and of the 40 Hz scan's burn-in
(rate40_vc2010.IsoRun) against NEURON (vc2010_burnin_nrn.py), added 2026-10-18.

  G0  rate40_common.repeat_check gives TI_pyramidal's burnin.repeat_check's results, and
      the constants are TI_pyramidal's (selftest).
  G1  isolated RS, clamp 1.0 / 1.2 / 1.5 nA at soma(0.5) from t = 0, dt 0.025 / 0.005 / 0.001 ms, 2 s.
      Pass: identical spike counts and spike times within 1e-6 ms.
  G2  network, the clamp at soma(0.5) of all 36 RS cells, 1.0 / 1.5 nA, dt 0.025 / 0.005 ms, 1 s. The network
      fires irregularly, so rounding differences can grow: reported are the first time at which the two
      spike trains part (> 1e-6 ms) and the counts per population. Pass: identical for the first 100 ms.
  G3  isolated RS burn-in, 1.1 and 1.5 nA at dt 0.1 and 0.025, 1.1 nA at dt 0.005: IsoRun (GPU) vs the
      NEURON burn-in. Pass: same status, cycle p, spike count, burn-in length, pass flag, and whole-cycle
      rate within 1e-9 relative. Reported: dev_cycle, dev_late and the largest |difference| of the states at
      the last 64 spikes (sections), also in units of the interpolation bound.
Usage (GPU venv): NUMBA_CACHE_DIR=<temp> python -B \
    gpu_burnin_validate.py OUTDIR          (OUTDIR is created; must not exist)
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import vc2010_gpu_burnin as gb
import rate40_common as rc
import rate40_vc2010 as scan

NRN_PY = os.environ.get('NRN_PYTHON', sys.executable)   # Python with NEURON (environment/README.md)
NRN = os.path.join(HERE, 'vc2010_burnin_nrn.py')
TI_DIR = os.path.join(os.path.dirname(HERE), 'neuron')   # repo/neuron
G1 = dict(amps=[1.0, 1.2, 1.5], dts=[0.025, 0.005, 0.001], t_ms=2000.0)
G2 = dict(amps=[1.0, 1.5], dts=[0.025, 0.005], t_ms=1000.0)
G3 = [(0.1, 1.1), (0.1, 1.5), (0.025, 1.1), (0.025, 1.5), (0.005, 1.1)]


def nrn(args, log):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with open(log, 'x') as fh:
        subprocess.run([NRN_PY, '-B', NRN, *args], check=True, stdout=fh, stderr=subprocess.STDOUT, env=env,
                       cwd=HERE)


def first_divergence(ref, k, gpu_spikes, C):
    st, sc = ref['spk_t_%d' % k], ref['spk_c_%d' % k].astype(int)
    first, n_n, n_g = np.inf, [], []
    for c in range(C):
        a = np.sort(st[sc == c])
        g = np.asarray(gpu_spikes[c])
        n_n.append(len(a))
        n_g.append(len(g))
        m = min(len(a), len(g))
        bad = np.flatnonzero(np.abs(a[:m] - g[:m]) > 1e-6)
        if bad.size:
            first = min(first, float(min(a[bad[0]], g[bad[0]])))
        elif len(a) != len(g):
            first = min(first, float((a if len(a) > len(g) else g)[m]))
    return first, n_n, n_g


def drive(run, target_s=0.3):
    chunk = 100
    while not run.finished:
        while run.left > 0:
            k = min(chunk, run.left, run.bt.kmax)
            t1 = time.time()
            run.bt.launch(k)
            run.bt.stream.synchronize()
            el = time.time() - t1
            chunk = int(min(chunk * 2, 1 << 24)) if el < 0.5 * target_s else (max(chunk // 2, 1) if el > 2 * target_s
                                                                             else chunk)
            run.left -= k
        run.bt.check()
        run.phase_done()


def main(outdir):
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir)
    t0 = time.time()
    rep = dict(gates={})
    rep['G0'] = rc.selftest(TI_DIR)
    rep['gates']['G0'] = bool(rep['G0'])
    print('G0 selftest', rep['G0'], flush=True)
    jobs = []
    for dt in G1['dts']:
        jobs.append(['spikes', 'RS', str(dt), str(G1['t_ms']), ','.join(map(str, G1['amps'])),
                     os.path.join(outdir, 'nrn_G1_dt%g.npz' % dt)])
    for dt in G2['dts']:
        jobs.append(['spikes', 'NET', str(dt), str(G2['t_ms']), ','.join(map(str, G2['amps'])),
                     os.path.join(outdir, 'nrn_G2_dt%g.npz' % dt)])
    for dt, a in G3:
        jobs.append(['burnin', str(dt), str(a), os.path.join(outdir, 'nrn_G3_dt%g_%gnA.npz' % (dt, a))])
    jobs.sort(key=lambda j: 0 if j[0] == 'burnin' and j[1] == '0.005' else 1)
    with ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(nrn, j, j[-1][:-4] + '.log') for j in jobs]
        sp_rs = gb.load_spec(os.path.join(scan.SPEC_DIR, 'spec_RS.npz'))
        sp_net = gb.load_spec(os.path.join(scan.SPEC_DIR, 'spec_NET.npz'))
        # GPU runs while NEURON works
        g1 = {}
        for dt in G1['dts']:
            bt = gb.Batch(sp_rs, len(G1['amps']), dt, capture=True)
            bt.set_currents(np.array(G1['amps'])[:, None])
            gb.run_all([bt], int(round(G1['t_ms'] / dt)))
            g1[dt] = bt.spikes()
        g2 = {}
        ct = np.array([int(x) for x in sp_net['raw']['cell_type']])
        for dt in G2['dts']:
            bt = gb.Batch(sp_net, len(G2['amps']), dt, capture=False)
            ica = np.zeros((len(G2['amps']), sp_net['C']))
            ica[:, ct == 0] = np.array(G2['amps'])[:, None]
            bt.set_currents(ica)
            gb.run_all([bt], int(round(G2['t_ms'] / dt)))
            g2[dt] = bt.spikes()
        g3 = {}
        for dt in sorted({d for d, _ in G3}):
            amps = [a for d, a in G3 if d == dt]
            run = scan.IsoRun(sp_rs, dt, amps)
            drive(run)
            for a, r, kp in zip(amps, run.res, run.kept):
                g3[(dt, a)] = (r, kp)
        print('GPU runs done in %.0f s' % (time.time() - t0), flush=True)
        for f in futs:
            f.result()
    print('NEURON done in %.0f s' % (time.time() - t0), flush=True)
    ok1 = []
    rep['G1'] = {}
    for dt in G1['dts']:
        ref = np.load(os.path.join(outdir, 'nrn_G1_dt%g.npz' % dt))
        for k, a in enumerate(G1['amps']):
            st = np.sort(ref['spk_t_%d' % k])
            g = np.asarray(g1[dt][k][0])
            same = len(st) == len(g) and (len(g) == 0 or float(np.max(np.abs(st - g))) <= 1e-6)
            rep['G1']['dt%g_%gnA' % (dt, a)] = dict(n_nrn=len(st), n_gpu=len(g), identical=bool(same),
                                                    max_dt_ms=float(np.max(np.abs(st - g))) if len(st) == len(g)
                                                    and len(g) else None)
            ok1.append(same)
            print('G1 dt %g %g nA: n %d / %d identical %s' % (dt, a, len(st), len(g), same), flush=True)
    rep['gates']['G1'] = bool(all(ok1))
    ok2 = []
    rep['G2'] = {}
    for dt in G2['dts']:
        ref = np.load(os.path.join(outdir, 'nrn_G2_dt%g.npz' % dt))
        for k, a in enumerate(G2['amps']):
            first, n_n, n_g = first_divergence(ref, k, g2[dt][k], sp_net['C'])
            pop = lambda n: [int(sum(x for x, q in zip(n, ct) if q == p)) for p in range(3)]
            rep['G2']['dt%g_%gnA' % (dt, a)] = dict(first_divergence_ms=first, nrn_RS_FS_LTS=pop(n_n),
                                                    gpu_RS_FS_LTS=pop(n_g))
            ok2.append(first >= 100.0)
            print('G2 dt %g %g nA: first divergence %.3f ms; counts nrn %s gpu %s' % (dt, a, first, pop(n_n),
                                                                                      pop(n_g)), flush=True)
    rep['gates']['G2'] = bool(all(ok2))
    ok3 = []
    rep['G3'] = {}
    for dt, a in G3:
        d = np.load(os.path.join(outdir, 'nrn_G3_dt%g_%gnA.npz' % (dt, a)))
        fn = json.loads(str(d['final']))
        r, kp = g3[(dt, a)]
        same = (fn['status'] == r['status'] and fn['cycle_p'] == r['cycle_p'] and fn['n_spikes'] == r['n_spikes']
                and abs(fn['t_burn'] - r['t_burn']) < 1e-9 and fn['passed'] == r['passed']
                and abs(fn['rate'] - r['rate']) <= 1e-9 * max(1.0, abs(fn['rate'])))
        x = dict(nrn={k: fn[k] for k in ('status', 'cycle_p', 'n_spikes', 't_burn', 'rate', 'dev_cycle',
                                          'dev_late', 'passed')},
                 gpu={k: r[k] for k in ('status', 'cycle_p', 'n_spikes', 't_burn', 'rate', 'dev_cycle', 'dev_late',
                                        'passed')}, same=bool(same))
        if kp is not None and len(kp[1]) == len(d['sections_last']):
            ds = np.abs(kp[1] - d['sections_last'])
            x['sections_max_abs_diff'] = float(ds.max())
            x['sections_max_diff_over_bound'] = float(np.max(ds / (kp[2] + d['bounds_last'] + 1e-300)))
            x['spike_times_max_diff_s'] = float(np.max(np.abs(kp[0] - d['spikes'][-len(kp[0]):])))
        rep['G3']['dt%g_%gnA' % (dt, a)] = x
        ok3.append(same)
        print('G3 dt %g %g nA: same %s | nrn %s | gpu %s | sections %s' % (
            dt, a, same, x['nrn'], x['gpu'], {k: x[k] for k in x if k.startswith(('sections', 'spike'))}),
            flush=True)
    rep['gates']['G3'] = bool(all(ok3))
    rep['elapsed_s'] = round(time.time() - t0, 1)
    with open(os.path.join(outdir, 'report.json'), 'x') as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps(rep['gates']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
