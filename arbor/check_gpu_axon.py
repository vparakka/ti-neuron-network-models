#!/usr/bin/env python3
"""Plan W stage N2 (2026-11-30): gates of the axon kernel vc2010_gpu_axon (local GPU).

  regress  spec_NET (no axons): the new kernel vs vc2010_gpu_burnin_stdp (the validated kernel of the pair
           package), same protocol: currents 1.168 nA (RS) and 0.261 nA (FS), 20 ms without field, then 800 V/m at a
           20 Hz beat along +y with STDP on, dt 0.005 ms, launches of at most kmax steps. Every state row, synapse
           state, NetCon state, STDP weight and trace, spike count and spike time must be bit for bit equal.
  cells    the isolated cells with axons RSAX, FS1AX, LTSAX (specs s1_fs1_20261121_150429/specs, corrected myelin) vs
           the S1 NEURON references V1 (step current 1.5 x rheobase) and V2 (fields), dt 0.005 and 0.001 ms: soma(1)
           spike times (NEURON's soma NetCon) and the spike counts at the reference's monitor nodes (AIS end, first
           node, every terminal) must be identical; the final states are reported (max |difference|).
  timing   ms per step of the NETAX network (spec_NETAX.npz) for B = 1, 2, 4 simulations, currents on, no field.
Usage (GPU venv): NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 python check_gpu_axon.py MODE OUTDIR
[--netax spec_NETAX.npz]   (OUTDIR must not exist)
"""
import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAIR = os.path.join(os.path.dirname(HERE), 'network')
sys.path.insert(0, PAIR)
sys.path.insert(0, HERE)
from numba import cuda                                      # noqa: E402
import vc2010_gpu as g0                          # noqa: E402
import vc2010_gpu_burnin_stdp as gb              # noqa: E402
import vc2010_gpu_axon as ga                     # noqa: E402

SPECS = os.path.join(HERE, 'data', 'specs')
REFS = {'RSAX': os.path.join(HERE, 'data', 'refs'),
        'FS1AX': os.path.join(HERE, 'data', 'refs'),
        'LTSAX': os.path.join(HERE, 'data', 'refs')}
NETAX_DEFAULT = os.path.join(HERE, 'data', 'specs', 'spec_NETAX.npz')
# SK_E2's GLOBAL zTau, as NEURON has it with nrn_mod (stored in spec_NETAX; the S1 specs lack it)
ZTAU = (json.loads(str(np.load(NETAX_DEFAULT)['globals_json']))['zTau_SK_E2'] if os.path.exists(NETAX_DEFAULT)
        else 1.0)   # 1.0 ms: the value in the paper's spec_NETAX.npz (network with axons) and SK_E2.mod's default


def run_steps(bt, n):
    """n steps in launches of at most kmax (and at most 2000) steps."""
    left = n
    while left > 0:
        k = min(left, bt.kmax, 2000)
        bt.launch(k)
        left -= k
    cuda.synchronize()
    bt.check()


def rows(B, E, beat, axis, ton, icdel=0.0, icdur=gb.IC_DUR, f1=1000.0):
    r = np.zeros((B, g0.NSP))
    r[:, g0.S_AMP], r[:, g0.S_F1], r[:, g0.S_F2] = np.asarray(E) / 2.0, f1, f1 + np.asarray(beat)
    r[:, g0.S_AXIS], r[:, g0.S_TON] = axis, ton
    r[:, g0.S_ICDEL], r[:, g0.S_ICDUR] = icdel, icdur
    return r


def regress(out):
    sp_old = g0.load_spec(os.path.join(PAIR, 'spec_NET.npz'))
    sp_new = ga.load_spec(os.path.join(PAIR, 'spec_NET.npz'), monitors=None)
    dt, B = 0.005, 2
    ct = np.array([int(x) for x in sp_old['raw']['cell_type']])
    ica = np.zeros((B, sp_old['C']))
    ica[:, ct == 0], ica[:, ct == 1] = 1.168, 0.261
    old = gb.Batch(sp_old, B, dt, capture=False, maxspk=4096, qcap=512)
    new = ga.Batch(sp_new, B, dt, maxspk=4096, maxsoma=4096, qcap=512)
    for bt in (old, new):
        bt.set_currents(ica)
    n0, n1 = int(round(20.0 / dt)), int(round(100.0 / dt))
    t0 = time.time()
    run_steps(old, n0)
    run_steps(new, n0)
    ton = old.time()
    if not np.array_equal(ton, new.time()):
        raise RuntimeError('time differs after the settle')
    r = rows(B, [800.0, 200.0], [20.0, 0.0], 0.0, ton)
    old.SP = cuda.to_device(r)
    new.set_sim_params(r)
    old.set_stdp(True)
    new.set_stdp(True)
    run_steps(old, n1)
    run_steps(new, n1)
    el = time.time() - t0
    so, sn = old.ST.copy_to_host(), new.ST.copy_to_host()
    res = dict(steps=n0 + n1, dt=dt, wall_s=el)
    res['state_rows_equal'] = bool(np.array_equal(so, sn[:, :g0.NV, :]))
    res['state_max_abs_diff'] = float(np.nanmax(np.abs(so - sn[:, :g0.NV, :])))
    for k in ('SS', 'NS', 'EW', 'EPRE', 'EPOST', 'SPN', 'FLAG', 'QH', 'QN', 'T'):
        res[k + '_equal'] = bool(np.array_equal(getattr(old, k).copy_to_host(), getattr(new, k).copy_to_host()))
    spn = old.SPN.copy_to_host()
    res['spikes_equal'] = bool(np.array_equal(old.SPT.copy_to_host()[:, :, :spn.max()],
                                              new.SPT.copy_to_host()[:, :, :spn.max()]))
    res['soma_equals_trigger'] = bool(np.array_equal(new.SSN.copy_to_host(), spn) and np.array_equal(
        new.SST.copy_to_host()[:, :, :spn.max()], new.SPT.copy_to_host()[:, :, :spn.max()]))
    res['n_spikes'] = spn.sum(axis=1).tolist()
    res['mean_weight_change_rel'] = (new.weights().mean(axis=1) / new.stdp_tables['W0'].mean() - 1).tolist()
    # the same protocol with the new kernel's sequential solve (kernel(T, seq=True)): chain solve vs sequential solve
    seq = ga.Batch(sp_new, B, dt, maxspk=4096, maxsoma=4096, qcap=512)
    seq.kern = ga.kernel(seq.T_, True)
    seq.set_currents(ica)
    run_steps(seq, n0)
    seq.set_sim_params(r)
    seq.set_stdp(True)
    run_steps(seq, n1)
    ss = seq.ST.copy_to_host()
    res['chain_vs_sequential_state_equal'] = bool(np.array_equal(ss, sn))
    res['chain_vs_sequential_max_abs_diff'] = float(np.nanmax(np.abs(ss - sn)))
    res['chain_vs_sequential_spikes_equal'] = bool(np.array_equal(seq.SPN.copy_to_host(), new.SPN.copy_to_host()) and
                                                   np.array_equal(seq.SPT.copy_to_host(), new.SPT.copy_to_host()))
    # criterion (2026-11-30): everything discrete and every synapse/STDP state equal; voltages and channel states to
    # rounding (the compilers fuse multiply-adds in different places; see vc2010_gpu_axon's docstring)
    res['STATE_TOL'] = 1e-9
    res['PASS'] = (all(v for k, v in res.items() if k.endswith('_equal') and k not in (
        'state_rows_equal', 'chain_vs_sequential_state_equal'))
        and res['state_max_abs_diff'] < 1e-9 and res['chain_vs_sequential_max_abs_diff'] < 1e-9)
    return res


def bb_row(name):
    if name == 'cai':
        return g0.CAI
    for (mech, var), r in ga.BB_STATES.items():
        if name == '%s_%s' % (var, mech):
            return r
    return None


def cell_gate(model, dt):
    out = {}
    for proto in ('V1', 'V2'):
        z = np.load(os.path.join(REFS[model], 'ref_%s_%s_%s.npz' % (model, proto, dt)))
        job = json.loads(str(z['jobs']))
        mon = [list(z['mon_nodes'])]
        sp = ga.load_spec(os.path.join(SPECS, 'spec_%s_corrected.npz' % model), monitors=mon, ztau=ZTAU)
        jobs = job['jobs']
        B = len(jobs)
        bt = ga.Batch(sp, B, job['dt'], maxspk=8, maxsoma=20000, qcap=8)
        ica = np.zeros((B, 1))
        r = np.zeros((B, g0.NSP))
        for k, jb in enumerate(jobs):
            if jb.get('iclamp'):
                ica[k, 0] = jb['iclamp'][0]
                r[k, g0.S_ICDEL], r[k, g0.S_ICDUR] = jb['iclamp'][1], jb['iclamp'][2]
        bt.set_currents(ica)
        bt.set_sim_params(r)
        t0 = time.time()
        run_steps(bt, job['n_settle'])
        ton = bt.time()
        for k, jb in enumerate(jobs):
            r[k, g0.S_AMP], r[k, g0.S_F1], r[k, g0.S_F2] = jb['E'] / 2.0, jb['f1'], jb['f1'] + jb['beat']
            r[k, g0.S_AXIS] = {'y': 0.0, 'x': 1.0}[jb['axis']]
            r[k, g0.S_TON] = ton[k] - jb['shift_ms']
        bt.set_sim_params(r)
        # NEURON checks thresholds at the start of the next step (its last step is never checked); the kernel checks at
        # the end of each step: spikes and counts after n_run - 1 steps, the final states after the last step
        run_steps(bt, job['n_run'] - 1)
        ssn = bt.SSN.copy_to_host()
        sst = bt.SST.copy_to_host()
        mc = bt.MCNT.copy_to_host()
        run_steps(bt, 1)
        wall = time.time() - t0
        st = bt.ST.copy_to_host()
        for k, jb in enumerate(jobs):
            ref_s = np.sort(z['spk_t_%d' % k])
            gpu_s = sst[k, 0, :ssn[k, 0]]
            m = min(len(ref_s), len(gpu_s))
            dts = np.abs(ref_s[:m] - gpu_s[:m])
            ref_mc = np.bincount(z['mon_c_%d' % k], minlength=len(mon[0]))
            idx = z['final_idx_%d' % k]
            fv = z['final_%d' % k]
            dv = float(np.max(np.abs(st[k, g0.V, idx] - fv[:, 0])))
            dbb = 0.0
            cols = [str(x) for x in z['final_bb_cols']]
            fb = z['final_bb_%d' % k]
            for j, cname in enumerate(cols):
                rr = bb_row(cname)
                if rr is None:
                    continue
                on = fb[:, j] != 0.0
                if on.any():
                    dbb = max(dbb, float(np.max(np.abs(st[k, rr, idx[on]] - fb[on, j]))))
            key = '%s dt %s %s job %d (E %g V/m, beat %g, axis %s, iclamp %s)' % (
                model, dt, proto, k, jb['E'], jb['beat'], jb['axis'], jb.get('iclamp'))
            out[key] = dict(n_soma_ref=int(len(ref_s)), n_soma_gpu=int(len(gpu_s)),
                            max_dt_ms=float(dts.max()) if m else 0.0,
                            soma_identical=bool(len(ref_s) == len(gpu_s) and (m == 0 or dts.max() < 1e-6)),
                            monitors_identical=bool(np.array_equal(ref_mc, mc[k, :len(mon[0])])),
                            n_monitor_spikes_ref=int(ref_mc.sum()), n_monitor_spikes_gpu=int(mc[k].sum()),
                            final_v_max_abs_diff_mV=dv, final_bb_state_max_abs_diff=dbb, gpu_wall_s=wall)
    return out


def timing(path):
    sp = ga.load_spec(path, monitors='sites')
    ct = np.array([int(x) for x in sp['raw']['cell_type']])
    res = dict(spec=path, nodes=sp['N'], plans={k: [p[k] for p in sp['plans'][::6]] for k in sp['plans'][0]})
    for B in (1, 2, 4):
        bt = ga.Batch(sp, B, 0.001, maxspk=512, maxsoma=512, qcap=256)
        ica = np.zeros((B, sp['C']))
        ica[:, ct == 0], ica[:, ct == 1] = 1.168, 0.261
        bt.set_currents(ica)
        run_steps(bt, 200)                               # compile + warm-up
        t0 = time.time()
        run_steps(bt, 2000)
        el = time.time() - t0
        res['B=%d' % B] = dict(ms_per_step=1e3 * el / 2000, ms_per_step_per_network=1e3 * el / 2000 / B)
        print('timing B=%d: %.3f ms/step (%.3f per network)' % (B, 1e3 * el / 2000, 1e3 * el / 2000 / B), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('regress', 'cells', 'timing', 'all'))
    ap.add_argument('outdir')
    ap.add_argument('--netax', default=NETAX_DEFAULT)
    ap.add_argument('--dts', default='0.005,0.001', help='cells mode: the reference time steps')
    ap.add_argument('--no-fma', action='store_true',
                    help='compile every kernel of this process with NVVM -fma=0 (no fused multiply-add contraction), '
                         'so that the regression compares the arithmetic of the two kernels, not the compiler\'s '
                         'contraction choices; the production kernels use the default (contraction on)')
    a = ap.parse_args()
    os.makedirs(a.outdir)                                 # exist_ok=False
    if a.no_fma:
        from numba.cuda.cudadrv import nvvm
        _orig = nvvm.compile_ir

        def _compile_no_fma(llvmir, **options):
            options['fma'] = False
            return _orig(llvmir, **options)
        nvvm.compile_ir = _compile_no_fma
    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), gpu=str(cuda.get_current_device().name), no_fma=a.no_fma)
    if a.mode in ('regress', 'all'):
        res['regress'] = regress(a.outdir)
        print('regress:', json.dumps(res['regress']), flush=True)
    if a.mode in ('cells', 'all'):
        res['cells'] = {}
        for model in ('RSAX', 'FS1AX', 'LTSAX'):
            for dt in a.dts.split(','):
                r = cell_gate(model, dt)
                res['cells'].update(r)
                for k, v in r.items():
                    print('%s: soma %d/%d %s (max dt %.2e ms), monitors %d/%d %s, final |dv| %.2e mV, |d bb| %.2e' % (
                        k, v['n_soma_gpu'], v['n_soma_ref'], 'OK' if v['soma_identical'] else 'DIFFER', v['max_dt_ms'],
                        v['n_monitor_spikes_gpu'], v['n_monitor_spikes_ref'],
                        'OK' if v['monitors_identical'] else 'DIFFER', v['final_v_max_abs_diff_mV'],
                        v['final_bb_state_max_abs_diff']), flush=True)
        res['cells_PASS'] = all(v['soma_identical'] and v['monitors_identical'] for v in res['cells'].values())
    if a.mode in ('timing', 'all'):
        res['timing'] = timing(a.netax)
    with open(os.path.join(a.outdir, 'check.json'), 'x') as f:
        json.dump(res, f, indent=1)
    print('PASS' if res.get('regress', {}).get('PASS', True) and res.get('cells_PASS', True) else 'FAIL')


if __name__ == '__main__':
    main()
