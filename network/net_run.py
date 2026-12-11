#!/usr/bin/env python3
"""Run code of the IU package iu_hpc_vc2010net_stdp_2026_10_27: net_run_nostdp.py with the changes of 2026-10-27
(PI: a depolarizing current into the FS cells; STDP on the RS->RS synapses, the mean weight recorded over time):
  - the kernels are those of vc2010_gpu_burnin_stdp and vc2010_gpu_noise_stdp (the burn-in
    and noise kernels with STDP on the RS->RS NetCons, made by tools/make_stdp_modules.py);
  - set_currents, burn_in, run_ti and traces take i_fs, the clamp amplitude at soma(0.5) of every FS cell, or one
    amplitude per FS cell (a sequence in the order of the FS cells; the user's choice of per-cell FS currents);
  - run_ti: stdp=True switches STDP on at the TI onset (the settle and the burn-in keep the spec weights); with
    record_s, the launches end at every record_s s of TI and the mean RS->RS weight of each simulation is recorded
    there, at the onset and at the end; it returns the series, the final weights and the spec weights.
The 2026-10-21 docstring follows (its kernels are replaced as above).

Run code of the IU package iu_hpc_vc2010net_1800s_2026_10_21 (added 2026-10-21).

Drives the VC2010 noise-free network (spec_NET.npz: 36 RS, 6 FS, 6 LTS cells; recurrent synapses, no drive,
Gfluct2 std 0, 36 degC) on the GPU for long runs. The kernels are not changed here:
vc2010_gpu_burnin.Batch (clamp at soma(0.5) of every cell) for the burn-in, steps 6-8, the self-test
and the traces, vc2010_gpu_noise.NoiseBatch (the same + OU noise) for step 9.

  advance      the launch loop of vc2010_gpu.run_all for one batch (one launch of at most kmax steps
               per round, the chunk adapted to rounds of about target_s), with the spike drain. VC2010's detector
               (soma(1) crossing 0 mV) has no refractory period, so no fixed spike buffer is safe for 1800 s. A
               cell spikes at most once per 2 steps (the detector needs a step at or below 0 mV between two
               crossings), so a launch of n steps adds at most n // 2 + 1 spikes per cell. Before a launch that
               could reach the end of a buffer, the spikes are copied to host memory and only the last launch's
               spikes (those the next launch delivers) are kept, at the front of the buffer (SPN and SNAP1
               shifted). The buffer cannot fill, and the kernel delivers the same events.
  qcap_bound   event-queue capacity that cannot fill: per target cell, the sum over its incoming NetCons of
               floor(delay / (2 dt)) + 2 (a NetCon's pending events come from presynaptic spikes of the last
               delay + dt / 2).
  save_state, load_state
               the whole network state after a run (voltages, channel and synapse states, NetCon states, event
               queues, the spikes still to be delivered), broadcast to the B simulations of another batch.
  set_field    TI along +y ('parallel', the RS apical axis; user, 2026-10-13) or +x ('perpendicular'): amplitude
               E / 2 per carrier (E = peak of the sum, as TI_pyramidal's E_field), carriers F1 and f2, onset ton
               with phase 0, as protocol A of net_dtcheck with shift 0.
  run_ti       one protocol: a saved state (broadcast) or finitialize, an optional settle without field, then
               the TI; the clamp current on every RS cell throughout; optional noise.
The kernel's t is in ms from finitialize; spikes are returned in ms (t + 1e-10 ms, as NEURON).
"""
import math
import time

import numpy as np
from numba import cuda

import vc2010_gpu_burnin_stdp as gb      # 2026-10-27: the STDP kernels
import vc2010_gpu_noise_stdp as gn
from vc2010_gpu import NSP, S_AMP, S_F1, S_F2, S_AXIS, S_TON, S_ICDEL, S_ICDUR, V, BIG

F1 = 1000.0                  # Hz, first carrier (run_grid_gpu, net_dtcheck)
AXIS = {'parallel': 0.0, 'perpendicular': 1.0}         # the kernel's axis flag: 0 = +y, 1 = +x
SPIKE_CAP_MIN = 4096         # spikes per cell in the GPU buffer (at least 2 launches' worth, see spike_cap)
NOISE_SEED_OFFSET = 1000000  # TI seed = settle seed + 1000000 (run_grid_noisy)


def steps(seconds, dt):
    """Number of steps of `seconds` at dt (ms), as simulator.run_simulation / rate40_vc2010."""
    return int(round(seconds / (dt * 1e-3)))


def cell_types(sp):
    return np.array([int(x) for x in sp['raw']['cell_type']])           # 0 RS, 1 FS, 2 LTS


def kmax(sp, dt):
    """Steps per launch at most, as Batch: shorter than the shortest NetCon delay."""
    return int(sp['min_delay'] / dt) - 1 if sp['min_delay'] is not None else 1 << 30


def spike_cap(sp, dt):
    """Spike-buffer length per cell: room for the kept spikes of one launch and those of the next."""
    return max(SPIKE_CAP_MIN, 2 * (min(kmax(sp, dt), 1 << 20) // 2 + 1) + 2)


def qcap_bound(sp, dt):
    """Event-queue length per cell that cannot be exceeded (see the module docstring)."""
    if not sp['K']:
        return 1
    per = np.floor(np.asarray(sp['NCD'], float) / (2.0 * dt)).astype(np.int64) + 2
    inp, ini = sp['INP'], sp['INI']
    return max(1, max(int(per[ini[inp[c]:inp[c + 1]]].sum()) for c in range(sp['C'])))


@cuda.jit
def _fill3(a, val):
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    n2 = a.shape[2]
    n12 = a.shape[1] * n2
    for i in range(start, a.shape[0] * n12, stride):
        b = i // n12
        r = i - b * n12
        j = r // n2
        a[b, j, r - j * n2] = val


@cuda.jit
def _prefix3(dst, src):
    """dst[b, c, j] = src[c, j] for every b and j < src.shape[1]."""
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    m = src.shape[1]
    cm = src.shape[0] * m
    for i in range(start, dst.shape[0] * cm, stride):
        b = i // cm
        r = i - b * cm
        c = r // m
        dst[b, c, r - c * m] = src[c, r - c * m]


def _launch_1d(n):
    return max(1, min(65535, (n + 255) // 256)), 256


def _filled(shape, dtype, val):
    a = cuda.device_array(shape, dtype=dtype)
    g, t = _launch_1d(int(np.prod(shape)))
    _fill3[g, t](a, np.dtype(dtype).type(val))
    cuda.synchronize()
    return a


def make_batch(sp, B, dt, noise=None, noise_on=True, stdp_par=None):
    """A Batch (noise None) or a NoiseBatch (noise = (amp nA, tau ms)) of B simulations at the finitialize state,
    with the bound-sized spike buffer and event queue. noise_on=False: NoiseBatch with the noise-free code path
    (regression test only). stdp_par: the STDP constants (gb.STDP_DEFAULT; 2026-10-27), STDP off until set_stdp."""
    if noise is None:
        bt = gb.Batch(sp, B, dt, capture=False, maxspk=1, qcap=1, stdp_par=stdp_par)
    else:
        bt = gn.NoiseBatch(sp, B, dt, noise[0], noise[1], noise=noise_on, maxspk=1, qcap=1, stdp_par=stdp_par)
    C = sp['C']
    bt.SPT = _filled((B, C, spike_cap(sp, dt)), np.float64, 0.0)
    q = qcap_bound(sp, dt)
    bt.QT = _filled((B, C, q), np.float64, BIG)
    bt.QK = _filled((B, C, q), np.int32, 0)
    return bt


def device_bytes(bt):
    """Bytes of the batch's device arrays (static model arrays included)."""
    arrs = list(bt.static) + [getattr(bt, k) for k in ('SP', 'ICA', 'T', 'ST', 'SS', 'NS', 'FLAG', 'SPN', 'SPT',
                                                      'SNAP0', 'SNAP1', 'QT', 'QK', 'QH', 'QN', 'ERR', 'PREV',
                                                      'CAPN', 'CAPK', 'CAPS')]
    arrs += [getattr(bt, k) for k in ('KEY', 'MPOS', 'HASG', 'GSS', 'OU', 'FIRST') if hasattr(bt, k)]
    arrs += list(bt.stdp_static) + [bt.EW, bt.EPRE, bt.EPOST]          # 2026-10-27
    return int(sum(a.size * a.dtype.itemsize for a in arrs))


def set_currents(bt, i_rs, i_fs=0.0):
    """Clamp amplitude i_rs (nA) at soma(0.5) of every RS cell (as rate40's NetRun), i_fs at every FS cell or one value
    per FS cell in cell order (2026-10-27), 0 at the LTS cells."""
    ica = np.zeros((bt.B, bt.sp['C']))
    ica[:, cell_types(bt.sp) == 0] = i_rs
    ica[:, cell_types(bt.sp) == 1] = i_fs
    bt.set_currents(ica)


def set_field(bt, E, f2, axis, ton):
    """The kernel's simulation rows: per simulation E (V/m, peak of the sum; 0 = no field), f2 (Hz), onset ton
    (ms); axis 'parallel' (+y) or 'perpendicular' (+x); the clamps stay on (del 0, dur IC_DUR)."""
    rows = np.zeros((bt.B, NSP))
    rows[:, S_AMP] = np.asarray(E, float) / 2.0
    rows[:, S_F1] = F1
    rows[:, S_F2] = f2
    rows[:, S_AXIS] = AXIS[axis]
    rows[:, S_TON] = ton
    rows[:, S_ICDEL], rows[:, S_ICDUR] = 0.0, gb.IC_DUR
    bt.SP = cuda.to_device(rows)


class Spikes:
    """Host copy of a batch's spikes (ms, absolute); see advance."""

    def __init__(self, bt):
        self.B, self.C = bt.B, bt.sp['C']
        self.arch = bt.SPN.copy_to_host().astype(np.int64)     # buffer entries already copied (or not wanted)
        self.parts = [[[] for _ in range(self.C)] for _ in range(self.B)]
        self.n_drain = 0

    def flush(self, bt):
        """Copy the spikes recorded since the last flush. Returns the host buffer and counts."""
        spn = bt.SPN.copy_to_host().astype(np.int64)
        if (spn > bt.SPT.shape[2]).any():                       # cannot happen when every launch goes via advance
            raise RuntimeError('spike buffer overflow (%d > %d)' % (spn.max(), bt.SPT.shape[2]))
        spt = bt.SPT.copy_to_host()
        for b, c in zip(*np.nonzero(spn > self.arch)):
            self.parts[b][c].append(spt[b, c, self.arch[b, c]:spn[b, c]].copy())
        self.arch = spn
        return spt, spn

    def compact(self, bt):
        """flush, then keep only the spikes of the last launch, [SNAP1, SPN), at the front of the buffer."""
        spt, spn = self.flush(bt)
        s1 = bt.SNAP1.copy_to_host().astype(np.int64)
        m = spn - s1
        if (m < 0).any():
            raise RuntimeError('SNAP1 above SPN')
        new = np.zeros_like(spt)
        mm = int(m.max()) if m.size else 0
        if mm:
            j = np.arange(mm)[None, None, :]
            vals = np.take_along_axis(spt, np.minimum(s1[:, :, None] + j, spt.shape[2] - 1), axis=2)
            new[:, :, :mm] = np.where(j < m[:, :, None], vals, 0.0)
        bt.SPT.copy_to_device(new)
        bt.SPN.copy_to_device(m.astype(np.int32))
        bt.SNAP1.copy_to_device(np.zeros(m.shape, np.int32))
        self.arch = m.copy()
        self.n_drain += 1

    def clear(self):
        """Forget the spikes copied so far (e.g. those of a settle); later flushes add the newer ones."""
        self.parts = [[[] for _ in range(self.C)] for _ in range(self.B)]

    def get(self):
        """Per simulation and cell: the spike times (ms) copied so far, in order."""
        return [[np.concatenate(p) if p else np.zeros(0) for p in row] for row in self.parts]


def advance(bt, nsteps, spikes, target_s=0.3, progress=None):
    """nsteps steps of bt (the loop of run_all for one batch) with the spike drain (module docstring).
    progress: (seconds between lines, label, log function, steps of the whole phase, steps done before)."""
    left = int(nsteps)
    chunk = bt.chunk
    cap = bt.SPT.shape[2]
    t_last = t_start = time.time()
    while left > 0:
        n = min(chunk, left, bt.kmax)
        if int(bt.SPN.copy_to_host().max()) + n // 2 + 1 > cap:
            spikes.compact(bt)
        t0 = time.time()
        bt.launch(n)
        bt.stream.synchronize()
        el = time.time() - t0
        bt.wall += el
        if el < 0.5 * target_s:
            chunk = int(min(chunk * 2, 1 << 24))
        elif el > 2 * target_s:
            chunk = max(chunk // 2, 1)
        left -= n
        if progress is not None and time.time() - t_last >= progress[0]:
            every, label, log, total, before = progress
            done = before + nsteps - left
            el_all = time.time() - t_start
            rate = (nsteps - left) / el_all if el_all > 0 else 0.0
            log('  GPU %s: %.1f%% of %d steps, %.0f s elapsed, about %.0f s left' % (
                label, 100.0 * done / total, total, el_all, (total - done) / rate if rate > 0 else float('nan')))
            t_last = time.time()
    bt.chunk = chunk
    bt.check()


def save_state(bt, spikes):
    """The state of simulation 0 of bt after advance (a dict of arrays, see load_state)."""
    spikes.compact(bt)               # the spikes still to be delivered at the front of the buffer, SNAP1 = 0
    d = {k: getattr(bt, k).copy_to_host()[:1].copy() for k in ('T', 'ST', 'SS', 'NS', 'FLAG', 'SPN', 'SNAP0',
                                                                 'QH', 'QN', 'ICA', 'SP')}
    m = max(int(d['SPN'].max()), 1)
    d['SPT'] = bt.SPT.copy_to_host()[:1, :, :m].copy()
    q = max(int(d['QN'].max()), 1)
    d['QT'] = bt.QT.copy_to_host()[:1, :, :q].copy()
    d['QK'] = bt.QK.copy_to_host()[:1, :, :q].copy()
    d['step'] = np.int64(bt.step)
    d['dt'] = np.float64(bt.dt)
    return d


def load_state(bt, d):
    """Every simulation of bt starts from the saved state d (made at the same dt and spec)."""
    if float(d['dt']) != bt.dt:
        raise ValueError('state saved at dt %g, batch dt %g' % (float(d['dt']), bt.dt))
    B = bt.B
    for k in ('T', 'ST', 'SS', 'NS', 'FLAG', 'SPN', 'SNAP0', 'QH', 'QN'):
        a = np.ascontiguousarray(np.repeat(np.asarray(d[k])[:1], B, axis=0))
        dev = getattr(bt, k)
        if a.shape != dev.shape or a.dtype != dev.dtype:
            raise ValueError('%s: saved %s %s, batch %s %s' % (k, a.shape, a.dtype, dev.shape, dev.dtype))
        dev.copy_to_device(a)
    bt.SNAP1.copy_to_device(np.zeros((B, bt.sp['C']), np.int32))
    for k in ('SPT', 'QT', 'QK'):
        src = np.ascontiguousarray(np.asarray(d[k])[0])
        dev = getattr(bt, k)
        if src.shape[1] > dev.shape[2] or src.dtype != dev.dtype:
            raise ValueError('%s: saved %s %s does not fit %s %s' % (k, src.shape, src.dtype, dev.shape, dev.dtype))
        g, t = _launch_1d(B * src.size)
        _prefix3[g, t](dev, cuda.to_device(src))
    cuda.synchronize()
    bt.step = int(d['step'])


def ee_mean(bt):
    """2026-10-27: the mean RS->RS weight of each simulation (uS)."""
    return bt.weights().mean(axis=1)


def run_ti(sp, dt, B, ti_s, E, f2, axis, i_rs=0.0, start=None, settle_s=0.0, noise=None, seeds=None,
           progress=None, label='', log=print, keep_settle=False, i_fs=0.0, stdp=False, stdp_par=None, record_s=None):
    """B simulations: the saved state `start` (broadcast) or finitialize, settle_s s without field, then ti_s s of
    TI (E, f2 per simulation; axis), with i_rs nA on every RS cell throughout. noise = (amp, tau): OU noise on
    every cell, seeds s (settle) and s + 1000000 (TI), as run_grid_noisy. progress: seconds between progress
    lines (None: none). Returns dict(spikes [sim][cell] ms of the TI part (keep_settle: of the whole run), t_on ms
    [sim], wall_s, n_drain, device_bytes). 2026-10-27: i_fs nA on every FS cell; stdp: STDP from the TI onset; record_s:
    also ee_t (s of TI), ee_mean [sim, point] (uS), ee_final [sim, synapse] and ee_spec [synapse] (module docstring)."""
    bt = make_batch(sp, B, dt, noise, stdp_par=stdp_par)
    if start is not None:
        load_state(bt, start)
    set_currents(bt, i_rs, i_fs)
    set_field(bt, 0.0, F1, axis, 0.0)
    sk = Spikes(bt)
    if settle_s > 0:
        if noise is not None:
            bt.set_noise_seeds(list(seeds))
        n = steps(settle_s, dt)
        advance(bt, n, sk, progress=(progress, label + ' settle', log, n, 0) if progress else None)
    t_on = bt.time()
    sk.flush(bt)
    if not keep_settle:
        sk.clear()
    if noise is not None:
        bt.set_noise_seeds([int(s) + NOISE_SEED_OFFSET for s in seeds])
    set_field(bt, E, f2, axis, t_on)
    n = steps(ti_s, dt)
    bt.set_stdp(stdp)                                    # 2026-10-27: STDP during the TI only
    rec = steps(record_s, dt) if record_s else n
    ee_t, ee = [0.0], [ee_mean(bt)]
    done = 0
    while done < n:
        k = min(rec - done % rec, n - done)
        advance(bt, k, sk, progress=(progress, label, log, n, done) if progress else None)
        done += k
        if done % rec == 0 or done == n:
            ee_t.append(done * dt * 1e-3)
            ee.append(ee_mean(bt))
    sk.flush(bt)
    out = dict(spikes=sk.get(), t_on=t_on, wall_s=bt.wall, n_drain=sk.n_drain, device_bytes=device_bytes(bt))
    if record_s:
        out.update(ee_t=np.array(ee_t), ee_mean=np.array(ee).T, ee_final=bt.weights(), ee_spec=bt.stdp_tables['W0'])
    return out


def burn_in(sp, dt, i_rs, settle_s, run_s, late_s, progress=None, log=print, i_fs=0.0):
    """The 40 Hz scan's network protocol (rate40_vc2010.NetRun) for one simulation: finitialize, the
    clamp on every RS cell from t = 0, settle_s + run_s s; rates over the last late_s s. Returns (state,
    summary, spikes [cell] ms)."""
    bt = make_batch(sp, 1, dt)
    set_currents(bt, i_rs, i_fs)                         # 2026-10-27: and the FS current; no STDP in the burn-in
    sk = Spikes(bt)
    advance(bt, steps(settle_s, dt), sk)
    n = steps(run_s, dt)
    advance(bt, n, sk, progress=(progress, 'burn-in', log, n, 0) if progress else None)
    t_end = float(bt.time()[0])
    sk.flush(bt)
    spk = sk.get()[0]
    state = save_state(bt, sk)
    ct = cell_types(sp)
    rate = np.array([np.sum(s > t_end - late_s * 1e3) for s in spk]) / late_s
    rs = rate[ct == 0]
    summ = dict(t_end_ms=t_end, rate_cells=rate, rs_rate=float(rs.mean()), rs_rate_min=float(rs.min()),
                rs_rate_max=float(rs.max()), fs_rate=float(rate[ct == 1].mean()), lts_rate=float(rate[ct == 2].mean()),
                n_spikes=np.array([len(s) for s in spk]), gpu_seconds=bt.wall, n_drain=sk.n_drain)
    return state, summ, spk


def traces(sp, dt, ti_s, E_list, f2, axis, cells, i_rs=0.0, start=None, settle_s=0.0, every=None, i_fs=0.0):
    """Soma(0.5) voltage of `cells` for each field in E_list (one simulation each), recorded every `every` steps
    of the TI part (default: 0.01 ms, TI_pyramidal's 2 steps of 0.005 ms). Returns (t ms from the onset,
    v [sim, cell, sample] mV, spikes [sim][cell] ms from the onset)."""
    every = every or max(1, int(round(0.01 / dt)))
    B = len(E_list)
    bt = make_batch(sp, B, dt)
    if start is not None:
        load_state(bt, start)
    set_currents(bt, i_rs, i_fs)
    set_field(bt, 0.0, F1, axis, 0.0)
    sk = Spikes(bt)
    if settle_s > 0:
        advance(bt, steps(settle_s, dt), sk)
    t_on = bt.time()
    sk.flush(bt)
    sk.clear()
    set_field(bt, np.asarray(E_list, float), f2, axis, t_on)
    nodes = np.asarray(sp['CI'][cells, 3])
    n = steps(ti_s, dt)
    ts, vs = [], []
    done = 0
    while done < n:
        k = min(every, n - done)
        advance(bt, k, sk)
        done += k
        st = bt.state()
        ts.append(float(bt.time()[0] - t_on[0]))
        vs.append(st[:, V, nodes])
    sk.flush(bt)
    spk = [[s - t_on[b] for s in row] for b, row in enumerate(sk.get())]
    return np.array(ts), np.transpose(np.array(vs), (1, 2, 0)), spk


def device_info():
    d = cuda.get_current_device()
    import numba_cuda
    return dict(gpu_name=d.name.decode() if isinstance(d.name, bytes) else str(d.name),
                gpu_cc='%d.%d' % tuple(d.compute_capability), numba_cuda=getattr(numba_cuda, '__version__', '?'),
                engine='vc2010_gpu_burnin_stdp / vc2010_gpu_noise_stdp')
