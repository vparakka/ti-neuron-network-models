#!/usr/bin/env python3
"""Rheobase of a Plan W model (2026-11-21): smallest 1-s soma(0.5) step (from 100 ms; dt 0.025 ms; 36 degC;
finitialize(-65)) with >= 1 spike (NetCon at soma(1), 0 mV) in the step and none before it; bisection to 1e-3 nA.
The model is built by vc2010_axon_export.build (extracellular + tifield at zero amplitude, as in the
reference runs).  Usage (NEURON venv, python -I -B): rheobase.py MODEL OUTDIR -> OUTDIR/rheo_MODEL.json"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc2010_axon_export as ex     # noqa: E402
from neuron import h                            # noqa: E402

T0, T1 = 100.0, 1100.0


def main(model, outdir):
    m = ex.build(model)
    c = m['cells'][0]
    ic = h.IClamp(c.soma(0.5))
    ic.delay, ic.dur = T0, T1 - T0
    vec = h.Vector()
    nc = h.NetCon(c.soma(1)._ref_v, None, sec=c.soma)
    nc.threshold = 0.0
    nc.record(vec)

    def run(a):
        ic.amp = a
        h.dt, h.celsius = 0.025, ex.vc.CELSIUS
        h.finitialize(ex.vc.V_INIT)
        h.fcurrent()
        while h.t < T1 - 1e-9:
            h.fadvance()
        s = vec.as_numpy()
        return int(((s >= T0) & (s < T1)).sum()), int((s < T0).sum())

    n0 = run(0.0)
    out = {'model': model, 'spikes_at_0nA': n0}
    if n0[0] or n0[1]:
        out['rheobase_nA'] = None
        out['note'] = 'fires without input'
    else:
        lo, hi = 0.0, 0.05
        while run(hi)[0] < 1:
            lo, hi = hi, 2 * hi
            if hi > 20:
                raise RuntimeError('no spike up to 20 nA')
        while hi - lo > 1e-3:
            mid = 0.5 * (lo + hi)
            if run(mid)[0] >= 1:
                hi = mid
            else:
                lo = mid
        out['rheobase_nA'] = hi
        out['spikes_at_1p5x'] = run(1.5 * hi)
    with open(os.path.join(outdir, 'rheo_%s.json' % model.replace(':', '_')), 'x') as f:
        json.dump(out, f)
    print(json.dumps(out))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
