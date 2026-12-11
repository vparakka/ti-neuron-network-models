#!/usr/bin/env python3
"""NEURON references for the GPU burn-in variant (vc2010_gpu_burnin.py), added 2026-10-18.

  spikes MODEL DT T_MS AMPS OUT.npz
      MODEL RS (isolated RS cell, vc2010_export.build) or NET (noise-free network, build('NET')).
      For each amplitude in AMPS (comma-separated, nA): finitialize(V_INIT), IClamp at soma(0.5) (del 0, dur
      1e9 ms) of the RS cell / of every RS cell of the network, T_MS ms at dt DT, no field; spikes at soma(1)
      crossing 0 mV. Saves spk_t_<k>, spk_c_<k>.
  burnin DT AMP OUT.npz
      Isolated RS cell: TI_pyramidal's burn-in (burnin.burn_in / rate40_scan.run_one) in
      NEURON: settle 0.5 s, then 20 s, then 5 s at a time up to 120 s while firing but not repeating. The full
      state (rate40_common / vc2010_gpu_burnin CAP_VARS at every node; variables of mechanisms with gbar = 0,
      or not inserted, are held at their initial value, as the GPU port does) is read after every step;
      at each crossing it is interpolated as simulate_sections does (prev1/prev2 reset at the start of each
      segment, spike time = start of the step). Saves the result of each check, the final status and
      whole-cycle rate, all spike times, and sections/bounds of the last 64 spikes.
Run with the NEURON environment (environment/README.md): python -B vc2010_burnin_nrn.py ...
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import vc2010_export as ex
import vc2010_net as vc
import rate40_common as rc
from neuron import h

CAP_VARS = ('v', 'na_m', 'na_h', 'kv_n', 'km_n', 'kca_n', 'ca_m', 'ca_h', 'cad_ca', 'cai', 'ar_m', 'cat_m', 'cat_h')
GBAR = {'na_m': 'gbar_na', 'na_h': 'gbar_na', 'kv_n': 'gbar_kv', 'km_n': 'gbar_km', 'kca_n': 'gbar_kca',
        'ca_m': 'gbar_ca', 'ca_h': 'gbar_ca', 'ar_m': 'gbar_ar', 'cat_m': 'gbar_cat', 'cat_h': 'gbar_cat'}
REF = {'na_m': '_ref_m_na', 'na_h': '_ref_h_na', 'kv_n': '_ref_n_kv', 'km_n': '_ref_n_km', 'kca_n': '_ref_n_kca',
       'ca_m': '_ref_m_ca', 'ca_h': '_ref_h_ca', 'cad_ca': '_ref_ca_cad', 'cai': '_ref_cai', 'ar_m': '_ref_m_ar',
       'cat_m': '_ref_m_cat', 'cat_h': '_ref_h_cat'}
SPEC_RS = os.path.join(HERE, 'data', 'spec_RS.npz')
SPEC_NET = os.path.join(HERE, 'data', 'spec_NET.npz')


def detectors(cells):
    spk_t, spk_c, ncs = h.Vector(), h.Vector(), []
    for ci, c in enumerate(cells):
        nc = h.NetCon(c.soma(1)._ref_v, None, sec=c.soma)
        nc.threshold = 0
        nc.record(spk_t, spk_c, ci)
        ncs.append(nc)
    return spk_t, spk_c, ncs


def spikes(model, dt, t_ms, amps, out):
    m = ex.build(model)
    cells = m['cells']
    if model == 'NET':
        ct = np.array([int(x) for x in np.load(SPEC_NET)['cell_type']])
        assert len(ct) == len(cells)
        targets = [cells[i] for i in np.flatnonzero(ct == 0)]
    else:
        targets = [cells[0]]
    ics = []
    for c in targets:
        ic = h.IClamp(c.soma(0.5))
        ic.delay, ic.dur = 0.0, 1e9
        ics.append(ic)
    spk_t, spk_c, ncs = detectors(cells)
    res = {}
    for k, a in enumerate(amps):
        for ic in ics:
            ic.amp = a
        h.dt, h.celsius = dt, vc.CELSIUS
        h.finitialize(vc.V_INIT)
        h.fcurrent()
        for _ in range(int(round(t_ms / dt))):
            h.fadvance()
        res['spk_t_%d' % k] = spk_t.as_numpy().copy()
        res['spk_c_%d' % k] = spk_c.as_numpy().copy()
    with open(out, 'xb') as fh:
        np.savez(fh, model=model, dt=dt, t_ms=t_ms, amps=np.array(amps), celsius=vc.CELSIUS, **res)


def burnin(dt, amp, out):
    m = ex.build('RS')
    c = m['cells'][0]
    nodes, _ = ex.node_table([c])
    sp = np.load(SPEC_RS)
    n_comp, n_var = len(nodes), len(CAP_VARS)
    assert n_comp == len(sp['parent'])
    const = np.zeros((n_comp, n_var))
    ptrs, where = [], []
    for i, nd in enumerate(nodes):
        seg = nd['sec'](nd['x'])
        for j, var in enumerate(CAP_VARS):
            if var == 'v':
                present = True
            elif nd['zero'] or sp['zero'][i]:
                present = False
            elif var in ('cad_ca', 'cai'):
                present = bool(sp['has_cad'][i])
            else:
                present = bool(sp[GBAR[var]][i] != 0)
            if present:
                ptrs.append(seg._ref_v if var == 'v' else getattr(seg, REF[var]))
                where.append(i * n_var + j)
            else:
                const[i, j] = sp[var][i] if var != 'v' else 0.0
    where = np.array(where)
    det_ptr = c.soma(1)._ref_v
    ic = h.IClamp(c.soma(0.5))
    ic.delay, ic.dur, ic.amp = 0.0, 1e9, amp
    h.dt, h.celsius = dt, vc.CELSIUS
    h.finitialize(vc.V_INIT)
    h.fcurrent()
    for _ in range(int(round(rc.SETTLE / (dt * 1e-3)))):
        h.fadvance()

    def read():
        s = const.copy().ravel()
        s[where] = [p[0] for p in ptrs]
        return s.reshape(n_comp, n_var)

    det = int(sp['det_node'][0])
    n_ext_max = int(round((rc.RUN_MAX - rc.RUN) / rc.CHUNK))
    st_all, sec_all, bnd_all, checks = [], [], [], []
    t_end, seg, n_ext = 0.0, rc.RUN, 0
    was_above = det_ptr[0] > 0.0
    while True:
        n_steps = int(round(seg / (dt * 1e-3)))
        state = read()
        prev1, prev2 = state.copy(), state.copy()
        for k in range(n_steps):
            t = t_end + k * dt * 1e-3
            prev2 = prev1
            prev1 = state
            h.fadvance()
            state = read()
            v_det = state[det, 0]
            is_above = v_det > 0.0
            if is_above and not was_above:
                dv = v_det - prev1[det, 0]
                w = (0.0 - prev1[det, 0]) / dv
                d2v = abs(v_det - 2.0 * prev1[det, 0] + prev2[det, 0])
                d1 = state - prev1
                d2 = np.abs(state - 2.0 * prev1 + prev2)
                st_all.append(t)
                sec_all.append(prev1 + w * d1)
                bnd_all.append(d2 / 8.0 + np.abs(d1) * (d2v / 8.0) / abs(dv))
            was_above = is_above
        t_end += n_steps * dt * 1e-3
        spk = np.array(st_all)
        rate_count = float(np.sum(spk > t_end - rc.LATE)) / rc.LATE
        res = rc.repeat_check(spk, np.array(sec_all), np.array(bnd_all), t_end, rc.LATE)
        stt = rc.status(rate_count, res, n_ext, n_ext_max)
        checks.append(dict(t_end=t_end, rate_count=rate_count, status=stt,
                           **{k: (float(v) if isinstance(v, float) else v) for k, v in res.items()}))
        print(json.dumps(checks[-1]), flush=True)
        if stt:
            break
        n_ext += 1
        seg = rc.CHUNK
    rate, late = rc.whole_cycle_rate(spk, t_end, res['cycle_p'])
    final = dict(dt=dt, amp=amp, status=stt, settled=stt == 'settled', rate=rate, rate_count=rate_count,
                 cycle_p=int(res['cycle_p']), dev_cycle=float(res['dev_cycle']), dev_late=float(res['dev_late']),
                 t_burn=t_end, n_spikes=len(spk), passed=bool(stt == 'settled' and rate >= rc.RATE_MIN),
                 checks=checks)
    print(json.dumps({k: v for k, v in final.items() if k != 'checks'}), flush=True)
    with open(out, 'xb') as fh:
        np.savez(fh, final=json.dumps(final), spikes=spk, sections_last=np.array(sec_all[-64:]),
                 bounds_last=np.array(bnd_all[-64:]), cap_vars=np.array(CAP_VARS))


if __name__ == '__main__':
    if sys.argv[1] == 'spikes':
        spikes(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), [float(x) for x in sys.argv[5].split(',')],
               sys.argv[6])
    elif sys.argv[1] == 'burnin':
        burnin(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit(__doc__)
