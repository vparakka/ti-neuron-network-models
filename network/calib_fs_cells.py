#!/usr/bin/env python3
"""Per-cell FS currents for the VC2010 network's resting rates (2026-10-27). Targets (user, 2026-10-27, after the uniform
FS sweep of stage 1a: one current for all FS cells jumps between an LTS state and an FS state): at rest (noise-free
burn-in) FS about 10 Hz (mean 9-11 Hz) and LTS 2-5 Hz, with currents into the FS cells only (one per cell if one
current fails), the LTS rate lowered through FS->LTS inhibition alone; RS >= 40 Hz at the lowest RS current.
calib_fs.py with one current per FS cell: simulation b has I_RS on every RS cell and its own current on each
of the 6 FS cells (clamps at soma(0.5)); net_run_nostdp.burn_in's protocol (finitialize, the clamps from t = 0,
0.5 s + 20 s, no field, no noise); rates over the last 5 s; also each cell's spike count in 1-s bins of the 20 s, to
show switches between network states. The model files are those of ../iu_hpc_vc2010net_sweep_2026_10_27/model (read
only; their SHA-1 sums are recorded).
Simulations:
  --scan BASE V1,V2,...    each FS cell in turn at each value V, the other FS cells at BASE (6 x len(V) simulations)
  --vectors 'A,B,C,D,E,F;A,B,...'   explicit FS current vectors (cells 36-41)
  --irs I[,I2,...]         the RS current of every simulation; several (added after stage3b): each vector at each
                           RS current (vectors x currents simulations)
Writes OUTDIR/<label>.json (x mode). Usage: NUMBA_CACHE_DIR=<temp> python -B calib_fs_cells.py
OUTDIR LABEL --dt DT --irs I (--scan BASE V,.. | --vectors ...)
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


def vectors_from(a, n_fs):
    if a.vectors:
        v = [[float(x) for x in s.split(',')] for s in a.vectors.split(';')]
        if any(len(x) != n_fs for x in v):
            raise SystemExit(f'each vector needs {n_fs} currents')
        return v, [None] * len(v)
    base, vals = float(a.scan.split(' ')[0]), [float(x) for x in a.scan.split(' ')[1].split(',')]
    out, tag = [], []
    for c in range(n_fs):
        for v in vals:
            x = [base] * n_fs
            x[c] = v
            out.append(x)
            tag.append([c, v])
    return out, tag


def main():
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    p.add_argument('label')
    p.add_argument('--dt', type=float, required=True)
    p.add_argument('--irs', required=True, help='nA; several, comma-separated: crossed with the vectors')
    p.add_argument('--scan', default=None, help="'BASE V1,V2,...'")
    p.add_argument('--vectors', default=None)
    a = p.parse_args()
    if bool(a.scan) == bool(a.vectors):
        p.error('give --scan or --vectors')
    out = os.path.join(os.path.abspath(a.outdir), a.label + '.json')
    if os.path.exists(out):
        raise SystemExit(f'{out} exists')
    import vc2010_gpu as g0
    import net_run_nostdp as NR
    sp = g0.load_spec(os.path.join(MODEL, 'data', 'spec_NET.npz'))
    ct = NR.cell_types(sp)
    fs = np.flatnonzero(ct == 1)
    vecs, tags = vectors_from(a, len(fs))
    irs = [float(x) for x in a.irs.split(',')]
    vecs, tags, irs_b = [v for _ in irs for v in vecs], [t for _ in irs for t in tags], [r for r in irs for _ in vecs]
    B, C = len(vecs), sp['C']
    t0 = time.time()
    bt = NR.make_batch(sp, B, a.dt)
    ica = np.zeros((B, C))
    ica[:, ct == 0] = np.asarray(irs_b)[:, None]
    ica[:, fs] = np.array(vecs)
    bt.set_currents(ica)
    sk = NR.Spikes(bt)
    NR.advance(bt, NR.steps(SETTLE_S, a.dt), sk)
    n = NR.steps(RUN_S, a.dt)
    NR.advance(bt, n, sk, progress=(600, a.label, lambda m: print(m, flush=True), n, 0))
    t_end = bt.time()
    sk.flush(bt)
    spk = sk.get()
    res = []
    for b in range(B):
        te = float(t_end[b])
        rate = np.array([np.sum(s > te - LATE_S * 1e3) for s in spk[b]]) / LATE_S
        edges = SETTLE_S * 1e3 + np.arange(int(RUN_S) + 1) * 1e3
        bins = np.array([np.histogram(s, bins=edges)[0] for s in spk[b]])
        rs = rate[ct == 0]
        res.append(dict(i_rs=irs_b[b], i_fs_cells=vecs[b], scan=tags[b], t_end_ms=te, rs_rate=float(rs.mean()),
                        rs_min=float(rs.min()), rs_max=float(rs.max()), fs_rate=float(rate[ct == 1].mean()),
                        lts_rate=float(rate[ct == 2].mean()), rate_cells=rate.tolist(),
                        counts_1s=bins.tolist(), n_spikes=[int(len(s)) for s in spk[b]]))
    files = {f: hashlib.sha1(open(os.path.join(MODEL, f), 'rb').read()).hexdigest()
             for f in ('vc2010_gpu.py', 'vc2010_gpu_burnin.py', 'net_run_nostdp.py',
                       os.path.join('data', 'spec_NET.npz'))}
    rec = dict(label=a.label, dt_ms=a.dt, settle_s=SETTLE_S, run_s=RUN_S, late_s=LATE_S, n_sims=B, fs_cells=fs.tolist(),
               scan=a.scan, results=res, gpu_seconds=bt.wall, wall_s=time.time() - t0, n_drain=sk.n_drain,
               model_files=files, driver_sha1=hashlib.sha1(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
               host=socket.gethostname(), created=time.strftime('%Y-%m-%d %H:%M:%S'),
               **NR.device_info())
    with open(out, 'x') as f:
        json.dump(rec, f, indent=1)
    for r in res:
        rc = np.array(r['rate_cells'])
        print('I_RS %.4f  FS currents %s: RS %.2f  FS %s  LTS %s' % (
              r['i_rs'], ','.join('%.3f' % x for x in r['i_fs_cells']), r['rs_rate'],
              ' '.join('%5.1f' % x for x in rc[ct == 1]), ' '.join('%4.1f' % x for x in rc[ct == 2])))
    print('done: %s (%.0f s)' % (out, time.time() - t0))


if __name__ == '__main__':
    main()
