#!/usr/bin/env python3
"""Single-cell properties of the RS, FS and LTS templates (paper Table 2 and Fig 2B, bottom).

Isolated cells (out of network): no noise, no synapses, vc.CELSIUS (36 degC since 2026-10-15; 30 degC before), dt 0.025 ms, current
injected at soma(0.5), spikes = soma(1) crossing 0 mV (as in the network).
The paper does not give its protocols; the ones used here are:
  rest     : soma(0.5) voltage after 1000 ms without input (drift over the last 100 ms reported)
  Rin      : -0.01 nA step from 1000 to 2000 ms; (V(2000 ms) - V_rest) / -0.01 nA
  tau_m    : time from step onset until 63.2 % of that deflection
  threshold: smallest 1000 ms step (bisection, 1e-4 nA) giving >= 1 spike, and >= 2 spikes
  Rin also for steps of -0.05, -0.02, +0.01, +0.02, +0.03 nA (step-size dependence)
  f-I      : 1000 ms steps of 0 to 0.5 nA (0.01 nA steps), rate = spikes during step / 1 s

Usage: cellprops.py OUTDIR       (OUTDIR is created; must not exist)
"""
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc2010_net as vc
from neuron import h

NAMES = ('RS', 'FS', 'LTS')
T_ON, T_DUR = 1000.0, 1000.0


def setup():
    cells = [h.Layer2_pyr(), h.Layer2_basket(), h.Layer2_som()]
    clamps, spikes, ncs = [], [], []
    for c in cells:
        ic = h.IClamp(c.soma(0.5))
        ic.delay, ic.dur = T_ON, T_DUR
        clamps.append(ic)
        sv = h.Vector()
        nc = h.NetCon(c.soma(1)._ref_v, None, sec=c.soma)
        nc.threshold = 0
        nc.record(sv)
        spikes.append(sv)
        ncs.append(nc)
    return cells, clamps, spikes, ncs


def run(clamps, amps, spikes, cells=None):
    for ic, a in zip(clamps, amps):
        ic.amp = a
    vrec = [h.Vector().record(c.soma(0.5)._ref_v) for c in cells] if cells else []
    h.dt, h.celsius = vc.DT, vc.CELSIUS
    h.finitialize(vc.V_INIT)
    h.fcurrent()
    while h.t < T_ON + T_DUR:
        h.fadvance()
    counts = [int(np.sum((s.as_numpy() >= T_ON) & (s.as_numpy() < T_ON + T_DUR))) for s in spikes]
    return counts, [v.as_numpy().copy() for v in vrec]


def threshold(clamps, spikes, nmin):
    lo, hi = np.zeros(3), np.full(3, 0.3)
    while np.max(hi - lo) > 1e-4:
        mid = (lo + hi) / 2
        counts, _ = run(clamps, mid, spikes)
        for i, n in enumerate(counts):
            if n >= nmin:
                hi[i] = mid[i]
            else:
                lo[i] = mid[i]
    return hi, run(clamps, hi, spikes)[0]


def main(outdir):
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=False)
    cells, clamps, spikes, ncs = setup()
    out = {}
    # passive properties
    counts, v = run(clamps, [-0.01] * 3, spikes, cells)
    t = np.arange(len(v[0])) * vc.DT
    i_on = int(round(T_ON / vc.DT))
    for name, vv, n in zip(NAMES, v, counts):
        vr, vend = vv[i_on], vv[-1]
        dv = vend - vr
        k = np.argmax((vv[i_on:] - vr) / dv >= 1 - np.exp(-1))
        out[name] = dict(rest_mV=float(vr), rest_drift_last100ms_mV=float(vr - vv[i_on - int(round(100 / vc.DT))]),
                         Rin_MOhm=float(dv / -0.01), tau_m_ms=float(t[i_on + k] - T_ON), spikes_in_step=n)
    # thresholds (bisection, all three cells at once): >= 1 spike and >= 2 spikes in the step
    for nmin, key in ((1, 'threshold_nA'), (2, 'threshold_2spikes_nA')):
        thr, counts = threshold(clamps, spikes, nmin)
        for i, name in enumerate(NAMES):
            out[name].update({key: float(thr[i]), 'spikes_at_' + key[:-3]: counts[i]})
    # input resistance for other step amplitudes (None if the step evoked spikes)
    for amp in (-0.05, -0.02, 0.01, 0.02, 0.03):
        counts, v = run(clamps, [amp] * 3, spikes, cells)
        for name, vv, n in zip(NAMES, v, counts):
            out[name].setdefault('Rin_vs_step_MOhm', {})['%+.2f nA' % amp] = None if n else float((vv[-1] - vv[i_on]) / amp)
    # f-I
    amps = np.round(np.arange(0, 0.5001, 0.01), 2)
    rates = np.array([run(clamps, [a] * 3, spikes)[0] for a in amps], float) / (T_DUR / 1000)
    np.savetxt(os.path.join(outdir, 'fI.csv'), np.c_[amps, rates], delimiter=',', fmt='%.4g',
               header='I_nA,RS_Hz,FS_Hz,LTS_Hz', comments='')
    with open(os.path.join(outdir, 'cellprops.json'), 'x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
