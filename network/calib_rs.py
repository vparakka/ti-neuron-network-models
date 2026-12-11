#!/usr/bin/env python3
"""The RS current of the VC2010 network with per-cell FS currents (2026-10-27): the lowest current at every RS cell for
which the mean RS rate over the last 5 s of the noise-free burn-in is >= 40 Hz (rate40_vc2010's network
criterion), searched as rate40_vc2010.Search (rate40_scan.main): the coarse grid, then the
bracket (the highest failing current below the lowest passing one) cut into 12 parts per round (11 currents at once)
until it is <= 1e-4 nA wide. Every simulation has the same FS current vector (cells 36-41; --fs), the LTS cells none.
Protocol as calib_fs_cells.py (net_run_nostdp.burn_in's: finitialize, the clamps from t = 0,
0.5 s + 20 s, no field, no noise, rates over the last 5 s, plus each cell's spike count in 1-s bins); the model files
of ../iu_hpc_vc2010net_sweep_2026_10_27/model (read only). Each round also records the FS and LTS rates, so the
FS mean can be read at the lowest passing current (the user's final rule, 2026-10-27: one FS current for all FS
cells, the LTS state with 0 < FS mean <= 5.7 Hz; the earlier target was 9-11 Hz).
Pass (2026-10-27, after stage 4a at dt 0.001 ms: the burn-in ends in the LTS state or the FS state, and the FS state
raises the RS mean to about 42 Hz): the package's prep check, RS mean >= 40 Hz and 0 < FS mean <= 5.7 Hz (FS_MAX_HZ),
so that the lowest passing current is one prep accepts; each run also records rs_ok (RS >= 40 Hz alone) and
lts_state (0 < FS <= 5.7 Hz).
Writes OUTDIR/<label>/runs.jsonl (one line per current), round_<k>.json and summary.json (the folder must not exist).
Usage: NUMBA_CACHE_DIR=<temp> python -B calib_rs.py OUTDIR LABEL --dt DT --fs A,B,C,D,E,F
       --coarse I1,I2,...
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
RS_MIN, I_TOL = 40.0, 1e-4                        # rate40_vc2010.NET_RS_MIN, rate40_common.I_TOL
FS_MAX_HZ = 5.7                                   # the package's prep check (tinet.FS_MAX_HZ): 0 < FS mean <= 5.7 Hz


def batch(sp, NR, dt, irs_list, fs_vec, label, log):
    """One burn-in batch: simulation b with irs_list[b] on every RS cell and fs_vec on the FS cells."""
    ct = NR.cell_types(sp)
    B, C = len(irs_list), sp['C']
    bt = NR.make_batch(sp, B, dt)
    ica = np.zeros((B, C))
    ica[:, ct == 0] = np.asarray(irs_list)[:, None]
    ica[:, ct == 1] = np.asarray(fs_vec)[None, :]
    bt.set_currents(ica)
    sk = NR.Spikes(bt)
    NR.advance(bt, NR.steps(SETTLE_S, dt), sk)
    n = NR.steps(RUN_S, dt)
    NR.advance(bt, n, sk, progress=(600, label, log, n, 0))
    t_end = bt.time()
    sk.flush(bt)
    spk = sk.get()
    out = []
    edges = SETTLE_S * 1e3 + np.arange(int(RUN_S) + 1) * 1e3
    for b in range(B):
        te = float(t_end[b])
        rate = np.array([np.sum(s > te - LATE_S * 1e3) for s in spk[b]]) / LATE_S
        rs, fs_mean = rate[ct == 0], float(rate[ct == 1].mean())
        rs_ok, lts_state = bool(rs.mean() >= RS_MIN), bool(0.0 < fs_mean <= FS_MAX_HZ)
        out.append(dict(i_rs=float(irs_list[b]), i_fs_cells=[float(x) for x in fs_vec], t_end_ms=te,
                        rs_rate=float(rs.mean()), rs_min=float(rs.min()), rs_max=float(rs.max()),
                        fs_rate=fs_mean, lts_rate=float(rate[ct == 2].mean()), rs_ok=rs_ok, lts_state=lts_state,
                        passed=rs_ok and lts_state, rate_cells=rate.tolist(),
                        counts_1s=np.array([np.histogram(s, bins=edges)[0] for s in spk[b]]).tolist()))
    return out, bt.wall


def main():
    p = argparse.ArgumentParser()
    p.add_argument('outdir')
    p.add_argument('label')
    p.add_argument('--dt', type=float, required=True)
    p.add_argument('--fs', required=True, help='6 FS currents (cells 36-41), nA')
    p.add_argument('--coarse', required=True, help='coarse RS currents, nA')
    a = p.parse_args()
    out = os.path.join(os.path.abspath(a.outdir), a.label)
    os.makedirs(out)                                  # exist_ok=False
    import vc2010_gpu as g0
    import net_run_nostdp as NR
    sp = g0.load_spec(os.path.join(MODEL, 'data', 'spec_NET.npz'))
    fs_vec = [float(x) for x in a.fs.split(',')]
    if len(fs_vec) != int(np.sum(NR.cell_types(sp) == 1)):
        raise SystemExit('--fs needs one current per FS cell')
    coarse = sorted(float(x) for x in a.coarse.split(','))

    def log(m):
        line = time.strftime('[%H:%M:%S] ') + m
        print(line, flush=True)

    results, rounds, lo, hi, pts, final = {}, [], None, None, coarse, None
    files = {f: hashlib.sha1(open(os.path.join(MODEL, f), 'rb').read()).hexdigest()
             for f in ('vc2010_gpu.py', 'vc2010_gpu_burnin.py', 'net_run_nostdp.py',
                       os.path.join('data', 'spec_NET.npz'))}
    t0 = time.time()
    k = 0
    while pts:
        res, wall = batch(sp, NR, a.dt, pts, fs_vec, '%s round %d' % (a.label, k), log)
        with open(os.path.join(out, 'round_%d.json' % k), 'x') as f:
            json.dump(dict(round=k, currents=pts, results=res, gpu_seconds=wall), f, indent=1)
        with open(os.path.join(out, 'runs.jsonl'), 'a') as f:
            for r in res:
                f.write(json.dumps({x: r[x] for x in r if x != 'counts_1s'}) + '\n')
        for r in res:
            results[r['i_rs']] = r
            log('round %d: I_RS %.6f  RS %.3f Hz (%.1f-%.1f)  FS %.3f Hz  LTS %.3f Hz  %s' % (
                k, r['i_rs'], r['rs_rate'], r['rs_min'], r['rs_max'], r['fs_rate'], r['lts_rate'],
                'pass' if r['passed'] else 'fail (%s)' % ', '.join(
                    x for x, ok in (('RS < 40', r['rs_ok']), ('not the LTS state', r['lts_state'])) if not ok)))
        rounds.append(dict(round=k, currents=pts, gpu_seconds=wall))
        cs = sorted(results)
        if k == 0:
            passing = [c for c in cs if results[c]['passed']]
            if not passing:
                final = dict(note='no coarse current passes')
                break
            hi = passing[0]
            below = [c for c in cs if c < hi]
            if not below:
                final = dict(note='the lowest coarse current passes', lowest_passing=hi)
                break
            lo = below[-1]
        else:
            for c in pts:
                if results[c]['passed']:
                    hi = c
                    break
                lo = c
        k += 1
        if hi - lo > I_TOL:
            pts = sorted({round(lo + (hi - lo) * j / 12, 6) for j in range(1, 12)} - {lo, hi})
        else:
            pts = []
            final = dict(lowest_passing=hi, highest_failing_below=lo, rs_rate=results[hi]['rs_rate'],
                         fs_rate=results[hi]['fs_rate'], lts_rate=results[hi]['lts_rate'],
                         fs_cells=results[hi]['rate_cells'][36:42], lts_cells=results[hi]['rate_cells'][42:48],
                         lowest_rs_ok=min(c for c in results if results[c]['rs_ok']),
                         failing_above_result=[c for c in sorted(results) if c > hi and not results[c]['passed']])
    summ = dict(label=a.label, dt_ms=a.dt, fs_cells_nA=fs_vec, coarse=coarse, rs_min_hz=RS_MIN, fs_max_hz=FS_MAX_HZ,
                pass_rule='RS mean >= 40 Hz and 0 < FS mean <= 5.7 Hz (the prep check)', i_tol=I_TOL,
                driver_sha1=hashlib.sha1(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                rounds=rounds, final=final, n_currents=len(results), wall_s=time.time() - t0, model_files=files,
                host=socket.gethostname(), created=time.strftime('%Y-%m-%d %H:%M:%S'), **NR.device_info())
    with open(os.path.join(out, 'summary.json'), 'x') as f:
        json.dump(summ, f, indent=1)
    log('final: %s' % json.dumps(final))


if __name__ == '__main__':
    main()
