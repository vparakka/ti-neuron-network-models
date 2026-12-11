#!/usr/bin/env python3
"""Vierling-Claassen et al. (2010) layer II/III network model (RS, FS and LTS cells).

Adapted from ModelDB 141273 (hoc code by D. Vierling-Claassen, NEURON 6.1) for
NEURON 8.2.7 / Python.

* Cell and synapse templates: vc2010_templates.hoc, a verbatim copy of
  lightgamma_network_DB.hoc.
* Grid, wiring (original connectivity files in confiles/con_2-3-2010-1), light
  drive, synaptic noise and model LFP follow lightgamma_network/wiring/wiring_proc/
  localconn/drive/noise/LFP_DB.hoc with the same parameters and in the same order,
  so network='fs_rs_lts' reproduces the original hoc code
  (validate_port.py).

Options that are not in the ModelDB code (all off by default):
* network='fs_rs': no LTS population (FS-RS network of paper Figs 3 and 4).
* connections=False: no cell-to-cell synapses ("disconnected cells", paper Methods).
* add_ti(): spatially uniform TI field (two parallel sinusoidal fields) along +y,
  the apical (long) axis of the pyramidal cells. Cell orientations are those of
  the original code.

Temperature: 36 degC by default since 2026-10-15 (user request). The ModelDB code and the
paper use 30 degC (forall celsius=30 in lightgamma_init_DB.hoc); run(celsius=30) or
--celsius 30 reproduces them.
"""
import argparse
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import neuron
from neuron import h, load_mechanisms

HERE = os.path.dirname(os.path.abspath(__file__))
CON_DIR = os.path.join(os.path.dirname(HERE), 'third_party', 'modeldb_141273', 'confiles', 'con_2-3-2010-1')
if not hasattr(h, 'Layer2_pyr'):
    load_mechanisms(os.path.join(HERE, 'mod'))
    h.load_file('stdrun.hoc')
    h.load_file(os.path.join(HERE, 'vc2010_templates.hoc'))

X_DIM, Y_DIM = 6, 6                  # lightgamma_init_DB.hoc
FS_X, FS_Y = 2, 2                    # centre of the spatial decay of the drive weights
FREQS = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80)   # paper: 8-80 Hz at 8 Hz intervals
DT = 0.025                           # paper (implicit Euler, NEURON default dt)
CELSIUS = float(os.environ.get('VC2010_CELSIUS', '36'))   # degC (default 36); 30 in the ModelDB code and the
#   original paper, and in this port before 2026-10-15: VC2010_CELSIUS=30 reproduces those runs (figure S2)
V_INIT = -65.0                       # finitialize(-65) in light_batch_FSdrive.hoc
FS_POS = [(x, y) for y in (0, 2, 4) for x in (0, 3)]    # create_inhib_basket(0,0,2,1)
LTS_POS = [(x, y) for y in (1, 3, 5) for x in (1, 4)]   # create_inhib_som(1,1,2,1)
RTYPE = ('ampa', 'nmda', 'gabaa', 'gabab', 'gabaaf', 'gabaad', 'gababf', 'gababd', 'ampaf', 'ampad')
# lightgamma_localconn_DB.hoc, in call order: (connectivity file, pre, post,
# target section index, receptor type, weight (uS), weight space, delay (ms), delay space)
CONNECTIONS = (
    ('Con_EE', 'E', 'E', 1, 0, 0.001635, 100, 1, 6),
    ('Con_EE', 'E', 'E', 5, 0, 0.001635, 100, 1, 6),
    ('Con_EE', 'E', 'E', 6, 0, 0.001635, 100, 1, 6),
    ('Con_EI', 'E', 'I', 0, 9, 0.001316, 100, 1, 100),
    ('Con_IE', 'I', 'E', 7, 2, 0.008, 100, 1, 100),
    ('Con_II', 'I', 'I', 0, 2, 0.023421, 100, 1, 100),
    ('Con_ES', 'E', 'S', 0, 8, 0.00099512, 50, 1, 50),
    ('Con_SE', 'S', 'E', 2, 3, 0.1059, 100, 1, 100),
    ('Con_SE', 'S', 'E', 3, 3, 0.1059, 100, 1, 100),
    ('Con_SI', 'S', 'I', 0, 3, 0.002714, 100, 1, 100),
    ('Con_IS', 'I', 'S', 0, 2, 0.1, 100, 1, 100),
)
# grid position of a cell listed in the connectivity files (lightgamma_wiring_DB.hoc)
GRID = {'E': lambda x, y: (x, y), 'I': lambda x, y: (3 * x, 2 * y), 'S': lambda x, y: (3 * x + 1, 2 * y + 1)}
# light drive (lightgamma_drive_DB.hoc, lightgamma_wiring_proc_DB.hoc)
RS_DRIVE_SECS = (3, 2, 0, 1, 7)      # apical distal, apical mid, apical base, oblique, soma
RS_DRIVE_W, FS_DRIVE_W, DRIVE_SPACE = 0.005, 0.03, 50
# synaptic noise (lightgamma_noise_DB.hoc): g_e0, g_i0, std_e, std_i (umho)
NOISE_RS_DISTAL = (0.000002, 0.00002, 0.0018, 0.0007)   # dend[2], dend[3]
NOISE_RS_PROX = (0.000002, 0.00002, 0.0009, 0.0007)     # dend[0,1,4,5,6], soma
NOISE_FS = (0.000001, 0.000025, 0.0003, 0.0007)
NOISE_LTS = (0.000001, 0.0005, 0.0001, 0.0007)
FIELD_AXIS = (0.0, 1.0, 0.0)         # +y: apical (long) axis of the pyramidal cells


class Network:
    def __init__(self, network='fs_rs_lts', drive='fs', freq=8.0, connections=True):
        if network not in ('fs_rs_lts', 'fs_rs') or drive not in ('fs', 'rs', 'none'):
            raise ValueError((network, drive))
        if drive != 'none' and not freq > 0:
            raise ValueError('drive frequency must be > 0 Hz, got %r' % (freq,))
        self.network, self.drive, self.connections = network, drive, connections
        self.freq = float(freq) if drive != 'none' else None     # no drive: no frequency
        self.ti = None
        # cells, in the order of lightgamma_network_DB.hoc
        self.E = {}
        for x in range(X_DIM):
            for y in range(Y_DIM):
                c = h.Layer2_pyr()
                c.position(x * 100, 535, y * 100)
                self.E[x, y] = c
        self.I = {p: h.Layer2_basket() for p in FS_POS}
        self.S = {p: h.Layer2_som() for p in LTS_POS} if network == 'fs_rs_lts' else {}
        self.cells = list(self.E.values()) + list(self.I.values()) + list(self.S.values())
        self.pop = ['RS'] * len(self.E) + ['FS'] * len(self.I) + ['LTS'] * len(self.S)
        self.grid = list(self.E) + list(self.I) + list(self.S)

        # cell-to-cell synapses (lightgamma_localconn_DB.hoc)
        self.netcons = []
        pops = {'E': self.E, 'I': self.I, 'S': self.S}
        if connections:
            for fn, pre, post, sec, rtype, w, wsp, dl, dsp in CONNECTIONS:
                if not (pops[pre] and pops[post]):
                    continue
                for x1, y1, x2, y2 in np.loadtxt(os.path.join(CON_DIR, fn + '.dat'), ndmin=2).astype(int):
                    px, py = GRID[pre](x1, y1)
                    qx, qy = GRID[post](x2, y2)
                    d = math.sqrt(abs(px - qx) ** 2 + abs(py - qy) ** 2)
                    self._connect(pops[pre][px, py], getattr(pops[post][qx, qy], RTYPE[rtype])[sec].s,
                                  w * math.exp(-(d ** 2) / (wsp ** 2)), dl * 1 / math.exp(-(d ** 2) / (dsp ** 2)))

        # light drive (lightgamma_init_DB.hoc, lightgamma_drive_DB.hoc, light_batch_FSdrive.hoc)
        self.fb = h.FeedX()
        self.fb.pp.MeanInterval = 1000 / 8
        self.fb.pp.number = 0
        if drive != 'none':
            self.fb.pp.MeanInterval = 1000 / self.freq
            self.fb.pp.number = 5000
        if drive == 'fs':        # FeedtoIL2(15,0,.03,50,0,50,FB)
            for x in range(X_DIM):
                for y in range(Y_DIM):
                    if (x, y) in self.I:
                        self._feed(self.I[x, y], 15, FS_DRIVE_W, x, y)
        elif drive == 'rs':      # FeedtoIIhalf(sec,0,0.005,50,0,50,FB), sec = 3, 2, 0, 1, 7
            for sec in RS_DRIVE_SECS:
                offset = 0
                for y in range(Y_DIM):
                    for x in range(offset, X_DIM, 2):
                        self._feed(self.E[x, y], sec, RS_DRIVE_W, x, y)
                    offset = 1 - offset

        # synaptic noise (lightgamma_noise_DB.hoc)
        self.noise = []
        for c in self.E.values():
            for i in (2, 3):
                self._gfluct(c.dend[i], NOISE_RS_DISTAL)
            for i in (0, 1, 4, 5, 6):
                self._gfluct(c.dend[i], NOISE_RS_PROX)
            self._gfluct(c.soma, NOISE_RS_PROX)
        for pop, par in ((self.I, NOISE_FS), (self.S, NOISE_LTS)):
            for x in range(X_DIM):
                for y in range(Y_DIM):
                    if (x, y) in pop:
                        for sec in pop[x, y].all:
                            self._gfluct(sec, par)

    def _connect(self, pre, syn, weight, delay):
        """rconnect() of lightgamma_network_DB.hoc (spike threshold 0 mV at soma(1))."""
        nc = h.NetCon(pre.soma(1)._ref_v, syn, sec=pre.soma)
        nc.weight[0] = weight
        nc.delay = delay
        nc.threshold = 0
        self.netcons.append(nc)

    def _feed(self, cell, sec, w0, x, y):
        """rconnect(FB, cell, sec, 0, weight, delay, 0) in FeedtoIL2 / FeedtoIIhalf (AMPA)."""
        d = math.sqrt(abs(FS_X - x) ** 2 + abs(FS_Y - y) ** 2)
        nc = h.NetCon(self.fb.pp, cell.ampa[sec].s)
        nc.weight[0] = w0 * math.exp(-(d ** 2) / (DRIVE_SPACE ** 2))
        nc.delay = 0 * 1 / math.exp(-(d ** 2) / (DRIVE_SPACE ** 2))
        nc.threshold = 0
        self.netcons.append(nc)

    def _gfluct(self, sec, par):
        g = h.Gfluct2(sec(0.5))
        g.g_e0, g.g_i0, g.std_e, g.std_i = par
        self.noise.append(g)

    def shape_mismatch(self):
        """Largest distance (um) between a section's first 3-d point and its parent connection point."""
        h.define_shape()
        worst = 0.0
        for c in self.cells:
            for sec in c.all:
                ps = sec.parentseg()
                if ps is None:
                    continue
                par = ps.sec
                arc = np.array([par.arc3d(i) for i in range(par.n3d())])
                xyz = np.array([[par.x3d(i), par.y3d(i), par.z3d(i)] for i in range(par.n3d())])
                p = np.array([np.interp(ps.x * par.L, arc, xyz[:, k]) for k in range(3)])
                worst = max(worst, float(np.linalg.norm(p - [sec.x3d(0), sec.y3d(0), sec.z3d(0)])))
        return worst

    def add_ti(self, amp1, amp2, freq1, freq2, ton=0.0, toff=1e9, tramp=0.0, axis=FIELD_AXIS):
        """Uniform TI field: both sinusoidal fields along `axis` (default +y, the pyramidal apical axis).

        Amplitudes in V/m, frequencies in Hz, times in ms. Inserts extracellular and tifield in every
        section and sets e_extracellular = -1e-3 * pos * E(t) (mV), pos = segment centre on the axis (um).
        """
        mismatch = self.shape_mismatch()
        if mismatch > 1e-6:
            raise RuntimeError('3-d points not connected (%.3g um)' % mismatch)
        u = np.asarray(axis, float) / np.linalg.norm(axis)
        for c in self.cells:
            for sec in c.all:
                sec.insert('extracellular')
                sec.insert('tifield')
                arc = np.array([sec.arc3d(i) for i in range(sec.n3d())])
                pos = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(sec.n3d())]) @ u
                for seg in sec:
                    seg.tifield.pos = float(np.interp(seg.x * sec.L, arc, pos))
                    h.setpointer(seg._ref_e_extracellular, 'ex', seg.tifield)
        h.amp1_tifield, h.amp2_tifield, h.freq1_tifield, h.freq2_tifield = amp1, amp2, freq1, freq2
        h.ton_tifield, h.toff_tifield, h.tramp_tifield = ton, toff, tramp
        self.ti = dict(amp1=amp1, amp2=amp2, freq1=freq1, freq2=freq2, ton=ton, toff=toff, tramp=tramp,
                       axis=[float(a) for a in u])

    def run(self, tstop, dt=DT, seed=None, record_soma=False, celsius=CELSIUS):
        """finitialize(-65), fcurrent(), fadvance() until t >= tstop (runonce of light_batch_FSdrive.hoc)."""
        h.dt = dt
        h.celsius = celsius
        lfp_vecs = []
        for c in self.E.values():
            v = h.Vector()
            v.record(c.dend[2](0.5)._ref_v)
            lfp_vecs.append(v)
        soma_vecs = []
        if record_soma:
            for c in self.cells:
                v = h.Vector()
                v.record(c.soma(0.5)._ref_v)
                soma_vecs.append(v)
        spk_t, spk_id, rec = h.Vector(), h.Vector(), []
        for gid, c in enumerate(self.cells):
            nc = h.NetCon(c.soma(1)._ref_v, None, sec=c.soma)
            nc.threshold = 0
            nc.record(spk_t, spk_id, gid)
            rec.append(nc)
        stim_t = h.Vector()
        nc_stim = h.NetCon(self.fb.pp, None)
        nc_stim.record(stim_t)
        if seed is not None:
            self.noise[0].new_seed(seed)
        h.finitialize(V_INIT)
        h.fcurrent()
        t0 = time.time()
        while h.t < tstop:
            h.fadvance()
        wall = time.time() - t0
        s = np.zeros(len(lfp_vecs[0]))
        for v in lfp_vecs:               # summation order of LFP_d() (lightgamma_LFP_DB.hoc)
            s += v.as_numpy()
        # as_numpy(): np.array() fails on an empty hoc Vector with numpy 2
        out = dict(lfp=s / (X_DIM * Y_DIM), spk_t=spk_t.as_numpy().copy(), spk_gid=spk_id.as_numpy().astype(int),
                   stim_t=stim_t.as_numpy().copy(), wall_s=wall, n_steps=len(s) - 1)
        if record_soma:
            out['vsoma'] = np.array([v.as_numpy() for v in soma_vecs], dtype=np.float32)
        return out


def main():
    ap = argparse.ArgumentParser(description='Run one simulation of the Vierling-Claassen et al. 2010 network.')
    ap.add_argument('--network', choices=('fs_rs_lts', 'fs_rs'), default='fs_rs_lts')
    ap.add_argument('--drive', choices=('fs', 'rs', 'none'), default='fs')
    ap.add_argument('--freq', type=float, default=8.0, help='light drive frequency (Hz); ignored with --drive none')
    ap.add_argument('--no-connections', action='store_true', help='remove all cell-to-cell synapses')
    ap.add_argument('--tstop', type=float, default=15100.0, help='ms (paper: 15100)')
    ap.add_argument('--dt', type=float, default=DT, help='ms (paper: 0.025; use <= 0.005 with kHz TI)')
    ap.add_argument('--celsius', type=float, default=CELSIUS, help='degC (ModelDB code and paper: 30)')
    ap.add_argument('--seed', type=int, default=None,
                    help='Gfluct2.new_seed(seed); default: NEURON default random state, as in the original')
    ap.add_argument('--ti', nargs=4, type=float, metavar=('AMP1', 'AMP2', 'F1', 'F2'),
                    help='TI field: amplitudes (V/m) and frequencies (Hz), both along the pyramidal apical axis')
    ap.add_argument('--ti-on', type=float, default=0.0, help='ms')
    ap.add_argument('--ti-off', type=float, default=1e9, help='ms')
    ap.add_argument('--ti-ramp', type=float, default=0.0, help='linear on/off ramp (ms)')
    ap.add_argument('--record-soma', action='store_true', help='also save soma(0.5) voltage of every cell')
    ap.add_argument('--out', required=True, help='output .npz (must not exist)')
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise FileExistsError(a.out)
    net = Network(a.network, a.drive, a.freq, connections=not a.no_connections)
    if a.ti:
        net.add_ti(*a.ti, ton=a.ti_on, toff=a.ti_off, tramp=a.ti_ramp)
    res = net.run(a.tstop, a.dt, a.seed, a.record_soma, celsius=a.celsius)
    meta = dict(network=a.network, drive=a.drive, freq=net.freq, connections=not a.no_connections, tstop=a.tstop,
                dt=a.dt, celsius=a.celsius, seed=a.seed, ti=net.ti, n_steps=res['n_steps'], wall_s=res['wall_s'],
                neuron=neuron.__version__, script=os.path.basename(__file__),
                date=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(a.out, 'xb') as f:
        np.savez_compressed(f, pop=np.array(net.pop), grid=np.array(net.grid), meta=json.dumps(meta),
                            **{k: v for k, v in res.items() if k not in ('wall_s', 'n_steps')})
    counts = {p: int(np.isin(res['spk_gid'], [i for i, q in enumerate(net.pop) if q == p]).sum())
              for p in ('RS', 'FS', 'LTS')}
    print(json.dumps(dict(out=a.out, wall_s=round(res['wall_s'], 1), spikes=counts)))


if __name__ == '__main__':
    main()
