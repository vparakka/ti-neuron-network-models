#!/usr/bin/env python3
"""FS resting current of the VC2010 network (2026-10-27; PI: a depolarizing current into the FS cells only, so that
they fire about 10 Hz; LTS left as they are; targets chosen by the user: FS 9-11 Hz with RS >= 40 Hz at the lowest RS
current, noise-free burn-in). One batch of burn-ins, one current pair (I_RS on every RS cell, I_FS on every FS cell,
clamps at soma(0.5)) per simulation, with net_run_nostdp.burn_in's protocol (rate40_vc2010.NetRun):
finitialize, the clamps from t = 0, 0.5 s + 20 s, no field, no noise; rates over the last 5 s. The model files are
those of ../iu_hpc_vc2010net_sweep_2026_10_27/model (read only; their SHA-1 sums are recorded). With I_FS = 0 and one
simulation this is net_run.burn_in exactly.
Writes OUTDIR/<label>.json (x mode): the pairs, per simulation the rate of every cell and the population rates (RS
mean, min, max; FS; LTS), the spike counts, the GPU time.
Usage: NUMBA_CACHE_DIR=<temp> python -B calib_fs.py OUTDIR LABEL --dt DT
       (--pairs 'IRS:IFS,IRS:IFS,...' | --irs A --ifs-from B --ifs-to C --ifs-step D | --grid-irs A,B,.. --grid-ifs C,D,..)
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = HERE   # repo/network (the sweep package's model/ files are identical to these)
sys.path.insert(0, MODEL)
import numpy as np  # noqa: E402

SETTLE_S, RUN_S, LATE_S = 0.5, 20.0, 5.0          # net_run.burn_in's protocol (rate40_common)


def pairs_from(a):
    if a.pairs:
        return [tuple(float(x) for x in p.split(':')) for p in a.pairs.split(',')]
    if a.grid_irs:
        return [(float(r), float(f)) for r in a.grid_irs.split(',') for f in a.grid_ifs.split(',')]
    n = int(round((a.ifs_to - a.ifs_from) / a.ifs_step)) + 1
    return [(a.irs, round(a.ifs_from + k * a.ifs_step, 10)) for k in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    p.add_argument('label')
    p.add_argument('--dt', type=float, required=True)
    p.add_argument('--pairs', default=None)
    p.add_argument('--irs', type=float, default=None)
    p.add_argument('--ifs-from', type=float, default=None)
    p.add_argument('--ifs-to', type=float, default=None)
    p.add_argument('--ifs-step', type=float, default=None)
    p.add_argument('--grid-irs', default=None)
    p.add_argument('--grid-ifs', default=None)
    a = p.parse_args()
    out = os.path.join(os.path.abspath(a.outdir), a.label + '.json')
    if os.path.exists(out):
        raise SystemExit(f'{out} exists')
    pairs = pairs_from(a)
    import vc2010_gpu as g0
    import net_run_nostdp as NR
    sp = g0.load_spec(os.path.join(MODEL, 'data', 'spec_NET.npz'))
    ct = NR.cell_types(sp)
    B, C = len(pairs), sp['C']
    t0 = time.time()
    bt = NR.make_batch(sp, B, a.dt)
    ica = np.zeros((B, C))
    for b, (irs, ifs) in enumerate(pairs):
        ica[b, ct == 0] = irs
        ica[b, ct == 1] = ifs
    bt.set_currents(ica)
    sk = NR.Spikes(bt)
    NR.advance(bt, NR.steps(SETTLE_S, a.dt), sk)
    n = NR.steps(RUN_S, a.dt)
    NR.advance(bt, n, sk, progress=(600, a.label, lambda m: print(m, flush=True), n, 0))
    t_end = bt.time()
    sk.flush(bt)
    spk = sk.get()
    res = []
    for b, (irs, ifs) in enumerate(pairs):
        te = float(t_end[b])
        rate = np.array([np.sum(s > te - LATE_S * 1e3) for s in spk[b]]) / LATE_S
        rs = rate[ct == 0]
        res.append(dict(i_rs=irs, i_fs=ifs, t_end_ms=te, rs_rate=float(rs.mean()), rs_min=float(rs.min()),
                        rs_max=float(rs.max()), fs_rate=float(rate[ct == 1].mean()),
                        fs_min=float(rate[ct == 1].min()), fs_max=float(rate[ct == 1].max()),
                        lts_rate=float(rate[ct == 2].mean()), rate_cells=rate.tolist(),
                        n_spikes=[int(len(s)) for s in spk[b]]))
    files = {f: hashlib.sha1(open(os.path.join(MODEL, f), 'rb').read()).hexdigest()
             for f in ('vc2010_gpu.py', 'vc2010_gpu_burnin.py', 'net_run_nostdp.py',
                       os.path.join('data', 'spec_NET.npz'))}
    rec = dict(label=a.label, dt_ms=a.dt, settle_s=SETTLE_S, run_s=RUN_S, late_s=LATE_S, n_sims=B, results=res,
               gpu_seconds=bt.wall, wall_s=time.time() - t0, n_drain=sk.n_drain, model_files=files,
               host=socket.gethostname(), created=time.strftime('%Y-%m-%d %H:%M:%S'), **NR.device_info())
    with open(out, 'x') as f:
        json.dump(rec, f, indent=1)
    for r in res:
        print('I_RS %.6f  I_FS %.4f  RS %.3f Hz (%.1f-%.1f)  FS %.3f Hz  LTS %.3f Hz' % (
            r['i_rs'], r['i_fs'], r['rs_rate'], r['rs_min'], r['rs_max'], r['fs_rate'], r['lts_rate']))
    print('done: %s (%.0f s)' % (out, time.time() - t0))


if __name__ == '__main__':
    main()
