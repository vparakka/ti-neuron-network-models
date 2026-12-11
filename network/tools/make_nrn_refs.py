#!/usr/bin/env python3
"""NEURON references for the self-test of tinet.py check (2026-10-21; 2026-10-27: a sixth case with the FS current, for
the package iu_hpc_vc2010net_stdp_2026_10_27). Runs locally only: it needs NEURON and
the VC2010 port in network/ (vc2010_export, vc2010_net, mod/).

The 5 cases of TI_pyramidal's ti1800.py self-test and a sixth with the FS current (2026-10-27), (beat Hz, E V/m,
current, noise seed, settle s, FS current):
  (0, 800, 0, -, 0.1, 0), (20, 800, 0, -, 0.1, 0), (20, 205.3, 0, -, 0.1, 0), (20, 2.0, I, -, 0.5, 0),
  (20, 1.0, I, 7, 0.5, 0), (20, 2.0, I, -, 0.5, I_FS),
each followed by 0.5 s of TI, at dt 0.005 ms, for the noise-free network (vc2010_export.build('NET'),
vc.CELSIUS = 36 degC). As vc2010_export.ref: finitialize(V_INIT), fcurrent(), the settle without
field, then the field along +y (amp1 = amp2 = E/2, freq1 1000 Hz, freq2 1000 + beat, ton = t at the end of the
settle). IClamp at soma(0.5) of every cell (del 0, dur 1e9 ms): I at the 36 RS cells, the FS current at the 6 FS
cells and 0 at the LTS cells, plus, in
the noise case, OU noise at all 48 cells (0.05 nA, 3 ms; cell c: RandomState([7, c]) in the settle and
RandomState([1000007, c]) in the TI, each restarted, by TI_pyramidal's _generate_ou_noise); the amplitudes are
set before each fadvance (NEURON then uses them in that step, as the GPU kernel uses its value of the step).
I = 1.156366 nA: the network's 40 Hz current at dt 0.005 ms (scan rate40_net_20261018_041653). I_FS = I_FS_REF:
a current at which FS cells fire in the compared window (fs_calib_20261027_143443; any such current tests the FS
clamps).
Spikes: NetCon at soma(1), threshold 0 mV, all 48 cells.
Usage: $NRN_PYTHON -B network/tools/make_nrn_refs.py OUT.npz   ($NRN_PYTHON: Python with NEURON)      (OUT must not exist)
"""
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VC = PKG   # repository layout: vc2010_export.py, vc2010_net.py and mod/ are in network/
sys.path.insert(0, VC)
import vc2010_export as ex       # noqa: E402
import vc2010_net as vc          # noqa: E402
from neuron import h                        # noqa: E402

DT = 0.005
I_REF = 1.156366
I_FS_REF = 0.30           # nA per FS cell in the sixth case (2026-10-27)
RUN_S = 0.5
F1 = 1000.0
NOISE_AMP, NOISE_TAU = 0.05, 3.0
CASES = [(0.0, 800.0, 0.0, -1, 0.1, 0.0), (20.0, 800.0, 0.0, -1, 0.1, 0.0), (20.0, 205.3, 0.0, -1, 0.1, 0.0),
         (20.0, 2.0, I_REF, -1, 0.5, 0.0), (20.0, 1.0, I_REF, 7, 0.5, 0.0),
         (20.0, 2.0, I_REF, -1, 0.5, I_FS_REF)]   # beat, E, current, seed (-1: none), settle, FS current


def ou_noise(n_steps, dt, sigma, tau, seed=None):
    """TI_pyramidal simulator._generate_ou_noise (code copied)."""
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
    white = rng.randn(n_steps)
    c = np.sqrt(2.0 * dt / tau) * sigma
    decay = 1.0 - dt / tau
    noise = np.empty(n_steps)
    noise[0] = c * white[0]
    for k in range(1, n_steps):
        noise[k] = decay * noise[k - 1] + c * white[k]
    return noise


def sha1(p):
    return hashlib.sha1(open(p, 'rb').read()).hexdigest()


def main(out):
    if os.path.exists(out):
        raise SystemExit('%s exists' % out)
    spec = np.load(os.path.join(PKG, 'data', 'spec_NET.npz'), allow_pickle=False)
    ct = spec['cell_type'].astype(int)
    m = ex.build('NET')
    cells = m['cells']
    C = len(cells)
    if C != len(ct):
        raise SystemExit('NEURON network has %d cells, spec_NET %d' % (C, len(ct)))
    ex.set_axis(cells, 'y')
    ics = []
    for c in cells:
        ic = h.IClamp(c.soma(0.5))
        ic.delay, ic.dur, ic.amp = 0.0, 1e9, 0.0
        ics.append(ic)
    spk_t, spk_c, ncs = h.Vector(), h.Vector(), []
    for ci, c in enumerate(cells):
        nc = h.NetCon(c.soma(1)._ref_v, None, sec=c.soma)
        nc.threshold = 0
        nc.record(spk_t, spk_c, ci)
        ncs.append(nc)
    res = {}
    t0 = time.time()
    for k, (beat, E, ii, seed, settle, ifs) in enumerate(CASES):
        base = np.where(ct == 0, ii, np.where(ct == 1, ifs, 0.0))
        for ic, a in zip(ics, base):
            ic.amp = float(a)
        h.amp1_tifield = h.amp2_tifield = 0.0
        h.ton_tifield, h.toff_tifield, h.tramp_tifield = 0.0, 1e9, 0.0
        h.dt, h.celsius = DT, vc.CELSIUS
        h.finitialize(vc.V_INIT)
        h.fcurrent()
        n_settle = int(round(settle / (DT * 1e-3)))
        n_run = int(round(RUN_S / (DT * 1e-3)))
        noisy = seed >= 0
        if noisy:
            nz = [ou_noise(n_settle, DT, NOISE_AMP, NOISE_TAU, [seed, c]) for c in range(C)]
        for j in range(n_settle):
            if noisy:
                for c in range(C):
                    ics[c].amp = base[c] + nz[c][j]
            h.fadvance()
        t_on = h.t
        h.freq1_tifield, h.freq2_tifield = F1, F1 + beat
        h.ton_tifield = t_on
        h.amp1_tifield = h.amp2_tifield = E / 2.0
        if noisy:
            nz = [ou_noise(n_run, DT, NOISE_AMP, NOISE_TAU, [seed + 1000000, c]) for c in range(C)]
        for j in range(n_run):
            if noisy:
                for c in range(C):
                    ics[c].amp = base[c] + nz[c][j]
            h.fadvance()
        res['spk_t_%d' % k] = spk_t.as_numpy().copy()
        res['spk_c_%d' % k] = spk_c.as_numpy().astype(np.int32)
        res['t_on_%d' % k] = np.float64(t_on)
        res['t_end_%d' % k] = np.float64(h.t)
        res['n_settle_%d' % k] = np.int64(n_settle)
        res['n_run_%d' % k] = np.int64(n_run)
        print('case %d: beat %g Hz, E %g V/m, I %g nA, I_FS %g nA, seed %d, settle %g s: %d spikes, t_on %.6f ms, '
              '%.0f s' % (k, beat, E, ii, ifs, seed, settle, len(res['spk_t_%d' % k]), t_on, time.time() - t0),
              flush=True)
        spk_t.resize(0)
        spk_c.resize(0)
    files = ['vc2010_export.py', 'vc2010_net.py', 'vc2010_templates.hoc']
    files += sorted(os.path.join('mod', f) for f in os.listdir(os.path.join(VC, 'mod')) if f.endswith('.mod'))
    info = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), neuron=h.nrnversion(), celsius=vc.CELSIUS,
                v_init=vc.V_INIT, source_sha1={f: sha1(os.path.join(VC, f)) for f in files},
                spec_NET_sha1=sha1(os.path.join(PKG, 'data', 'spec_NET.npz')), tool_sha1=sha1(os.path.abspath(__file__)))
    with open(out, 'xb') as fh:
        np.savez(fh, cases=np.array(CASES, float), dt=DT, run_s=RUN_S, f1=F1, i_ref=I_REF, i_fs_ref=I_FS_REF, noise_amp=NOISE_AMP,
                 noise_tau=NOISE_TAU, axis='y', cell_type=ct, info=json.dumps(info), **res)
    print('wrote %s (%.0f s)' % (out, time.time() - t0), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
