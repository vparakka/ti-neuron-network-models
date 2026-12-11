#!/usr/bin/env python3
"""net_resume_nostdp.py for the IU package iu_hpc_vc2010net_stdp_2026_10_27 (2026-10-27): checkpoints also hold
the STDP arrays (EW, EPRE, EPOST: the RS->RS weights and traces of every simulation) and the STDP switch, and the
mean-weight series recorded so far; TIRun takes i_fs (one value, or one per FS cell), stdp, stdp_par and record_s as
net_run.run_ti and
ends its slices at the recording points (every record_s s of TI). VERSION 2. The 2026-10-26 docstring follows.

Checkpoints of the IU package iu_hpc_vc2010net_1800s_2026_10_21 (added 2026-10-26, at the user's request that an
unfinished task need not restart from scratch).

  TIRun          net_run_nostdp.run_ti's protocol (a saved state broadcast to every simulation, or
                 finitialize; settle_s s without field, with noise seeds s if there is noise; then ti_s s of TI,
                 seeds s + 1000000) in slices of launches. Between two slices the run can be saved (save), and a
                 later job continues it (restore, go). The state is saved only between launches, and the spikes do
                 not depend on how the steps are split into launches (launch-size independence, gate G1 of the
                 report), so a resumed run gives the spikes of an uninterrupted one. Saving reads the GPU state and
                 does not change it.
  batch_state, restore_batch
                 every device array of a Batch or NoiseBatch except its static model arrays (make_batch builds those
                 identically from the spec): the simulation rows, clamps, cell times, node, synapse and NetCon
                 states, detector flags, spike counts and snapshot indices, event queues with their heads and
                 lengths, error flags, capture arrays and, with noise, the generator states (MT19937 keys and
                 positions, the cached Gaussian), the OU values and the restart flags; and the host values step,
                 launch chunk, GPU seconds and noise seeds. The spike buffer is saved as net_run's Spikes.compact
                 leaves it (the spikes of the last launch, which the next launch delivers, at the front, SNAP1 = 0;
                 the form of the burned-in state), and the event queues up to their longest length (after moving
                 [QH, QN) to the front, a launch reads no entry at or after QN). Both refuse a batch with a device
                 array that is not listed here.
  Spike segments the spikes copied to host memory since the previous save, one file per save
                 (<checkpoint>.seg0000.npz, ...: counts per (simulation, cell) and the times, flat). A checkpoint
                 records how many segments it covers; a segment written after it is ignored and later overwritten.
"""
import json
import os
import time

import numpy as np
from numba import cuda

import net_run as NR

FULL = ('SP', 'ICA', 'T', 'ST', 'SS', 'NS', 'FLAG', 'SPN', 'SNAP0', 'SNAP1', 'QH', 'QN', 'ERR', 'PREV', 'CAPN',
        'CAPK', 'CAPS', 'EW', 'EPRE', 'EPOST')                 # saved whole (SPN, SNAP1 in the compacted form)
NOISE = ('KEY', 'MPOS', 'HASG', 'GSS', 'OU', 'FIRST')        # NoiseBatch: generator, OU values, restart flags
QUEUE = ('QT', 'QK')                                         # saved up to the longest queue length (QN)
SLICE_S = 30.0               # s of wall time per slice at most (the resolution of deadlines and checkpoints)
VERSION = 2                  # 2026-10-27: STDP arrays, switch and weight series


@cuda.jit
def _prefix_copy(dst, src, m):
    """dst[b, c, j] = src[b, c, j] for every b, c and j < m."""
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    cm = src.shape[1] * m
    for i in range(start, src.shape[0] * cm, stride):
        b = i // cm
        r = i - b * cm
        c = r // m
        dst[b, c, r - c * m] = src[b, c, r - c * m]


@cuda.jit
def _last_spikes(dst, spt, s1, spn):
    """dst[b, c, j] = spt[b, c, s1[b, c] + j] for j < spn[b, c] - s1[b, c], else 0 (Spikes.compact on the GPU)."""
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    mm = dst.shape[2]
    cm = dst.shape[1] * mm
    for i in range(start, dst.shape[0] * cm, stride):
        b = i // cm
        r = i - b * cm
        c = r // mm
        j = r - c * mm
        if j < spn[b, c] - s1[b, c]:
            dst[b, c, j] = spt[b, c, s1[b, c] + j]
        else:
            dst[b, c, j] = 0.0


def _check_arrays(bt):
    """bt's device arrays other than its static model arrays must be exactly the listed ones."""
    static = {id(a) for a in bt.static}
    names = {k for k, v in vars(bt).items() if cuda.is_cuda_array(v) and id(v) not in static}
    known = set(FULL) | set(QUEUE) | {'SPT'} | (set(NOISE) if isinstance(bt, NR.gn.NoiseBatch) else set())
    if names != known:
        raise RuntimeError('checkpoint: device arrays not covered %s, missing %s' % (sorted(names - known),
                                                                                    sorted(known - names)))


def batch_state(bt):
    """bt's state between two launches (module docstring): (arrays, host values)."""
    _check_arrays(bt)
    noise = isinstance(bt, NR.gn.NoiseBatch)
    bt.stream.synchronize()
    d = {k: getattr(bt, k).copy_to_host() for k in FULL + (NOISE if noise else ())}
    m = d['SPN'].astype(np.int64) - d['SNAP1'].astype(np.int64)         # the last launch's spikes per cell
    mm = max(int(m.max()), 1)
    tmp = cuda.device_array(bt.SPT.shape[:2] + (mm,), dtype=bt.SPT.dtype)
    g, t = NR._launch_1d(tmp.size)
    _last_spikes[g, t](tmp, bt.SPT, bt.SNAP1, bt.SPN)
    cuda.synchronize()
    d['SPT'] = tmp.copy_to_host()
    d['SPN'] = m.astype(np.int32)
    d['SNAP1'] = np.zeros_like(d['SNAP1'])
    q = max(int(d['QN'].max()), 1)
    for k in QUEUE:
        src = getattr(bt, k)
        tmp = cuda.device_array(src.shape[:2] + (q,), dtype=src.dtype)
        g, t = NR._launch_1d(tmp.size)
        _prefix_copy[g, t](tmp, src, q)
        cuda.synchronize()
        d[k] = tmp.copy_to_host()
    host = dict(B=int(bt.B), dt=float(bt.dt), noise=noise, step=int(bt.step), chunk=int(bt.chunk), wall=float(bt.wall),
                seeds=[int(s) for s in bt.seeds] if noise and bt.seeds is not None else None, stdp_on=int(bt.stdp_on))
    return d, host


def restore_batch(bt, d, host):
    """batch_state's (d, host) into bt, a new batch (make_batch) of the same spec, size, dt and kind."""
    _check_arrays(bt)
    noise = isinstance(bt, NR.gn.NoiseBatch)
    if (host['B'], host['dt'], host['noise']) != (bt.B, bt.dt, noise):
        raise ValueError('checkpoint of a batch of %s simulations, dt %s, noise %s' % (host['B'], host['dt'],
                                                                                      host['noise']))
    for k in FULL + (NOISE if noise else ()):
        a = np.ascontiguousarray(d[k])
        dev = getattr(bt, k)
        if a.shape != dev.shape or a.dtype != dev.dtype:
            raise ValueError('%s: saved %s %s, batch %s %s' % (k, a.shape, a.dtype, dev.shape, dev.dtype))
        dev.copy_to_device(a)
    for k in ('SPT',) + QUEUE:                       # into the new batch's filled buffers (SPT 0, QT BIG, QK 0)
        a = np.ascontiguousarray(d[k])
        dev = getattr(bt, k)
        if a.shape[:2] != dev.shape[:2] or a.shape[2] > dev.shape[2] or a.dtype != dev.dtype:
            raise ValueError('%s: saved %s %s does not fit %s %s' % (k, a.shape, a.dtype, dev.shape, dev.dtype))
        g, t = NR._launch_1d(a.size)
        _prefix_copy[g, t](dev, cuda.to_device(a), a.shape[2])
    cuda.synchronize()
    bt.step, bt.chunk, bt.wall = host['step'], host['chunk'], host['wall']
    bt.stdp_on = int(host['stdp_on'])
    if noise:
        bt.seeds = host['seeds']


def seg_path(path, k):
    return '%s.seg%04d.npz' % (path[:-4], k)


def _savez(path, **arrays):
    """np.savez under a temporary name, then renamed, so that a reader never sees half a file."""
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class TIRun:
    """run_ti's protocol, resumable (module docstring); the arguments are run_ti's."""

    def __init__(self, sp, dt, B, ti_s, E, f2, axis, i_rs=0.0, start=None, settle_s=0.0, noise=None, seeds=None,
                 i_fs=0.0, stdp=False, stdp_par=None, record_s=None):
        self.par = dict(dt=float(dt), B=int(B), ti_s=float(ti_s), axis=str(axis), i_rs=float(i_rs),
                        settle_s=float(settle_s), noise=None if noise is None else [float(x) for x in noise],
                        start=start is not None, i_fs=[float(x) for x in i_fs] if np.ndim(i_fs) else float(i_fs),
                        stdp=bool(stdp), stdp_par=stdp_par,
                        record_s=None if record_s is None else float(record_s))
        self.E, self.f2 = np.asarray(E, float).copy(), np.asarray(f2, float).copy()
        self.seeds = None if seeds is None else [int(s) for s in seeds]
        bt = self.bt = NR.make_batch(sp, B, dt, noise, stdp_par=stdp_par)
        if start is not None:
            NR.load_state(bt, start)
        NR.set_currents(bt, i_rs, i_fs)
        self.rec = NR.steps(record_s, dt) if record_s else None     # 2026-10-27: steps between weight records
        self.ee_t, self.ee = [], []
        NR.set_field(bt, 0.0, NR.F1, axis, 0.0)
        self.sk = NR.Spikes(bt)
        self.n_seg, self.seg0 = 0, 0                     # segments written; the first one of the TI
        self.kept = np.zeros((B, sp['C']), np.int64)     # host pieces per (simulation, cell) already in segments
        self.n_ti = NR.steps(ti_s, dt)
        self.n_all = self.n_ti + (NR.steps(settle_s, dt) if settle_s > 0 else 0)
        self.t_on = None
        if settle_s > 0:
            if noise is not None:
                bt.set_noise_seeds(self.seeds)
            self.phase, self.left = 'settle', NR.steps(settle_s, dt)
        else:
            self._onset()

    def _onset(self):
        """End of the settle, as run_ti: onset times, the spikes so far dropped, the TI seeds and the field."""
        bt = self.bt
        self.t_on = bt.time()
        self.sk.flush(bt)
        self.sk.clear()
        self.kept[:] = 0
        self.seg0 = self.n_seg
        if self.par['noise'] is not None:
            bt.set_noise_seeds([s + NR.NOISE_SEED_OFFSET for s in self.seeds])
        NR.set_field(bt, self.E, self.f2, self.par['axis'], self.t_on)
        self.phase, self.left = 'ti', self.n_ti
        bt.set_stdp(self.par['stdp'])                    # 2026-10-27: STDP during the TI only
        if self.rec:
            self._record()

    def _record(self):
        """2026-10-27: the mean RS->RS weight of each simulation at this point of the TI."""
        self.ee_t.append((self.n_ti - self.left) * self.par['dt'] * 1e-3)
        self.ee.append(NR.ee_mean(self.bt).tolist())

    def fraction(self):
        """Fraction of the run's steps done."""
        if self.phase == 'done':
            return 1.0
        return 1.0 - (self.left + (self.n_ti if self.phase == 'settle' else 0)) / self.n_all

    def go(self, deadline, save, every_s, stop_after=None, progress_s=None, log=print, label=''):
        """Slices of launches until the run is done (True) or until the clock passes deadline or stop_after s
        have passed (save() is called; False). save() is also called every every_s s."""
        t0 = t_save = t_prog = time.time()
        stop = min(deadline, t0 + stop_after if stop_after is not None else float('inf'))
        n = 1000
        while self.phase != 'done':
            if time.time() >= stop:
                save()
                return False
            if time.time() - t_save >= every_s:
                save()
                t_save = time.time()
            k = min(n, self.left)
            if self.phase == 'ti' and self.rec:          # 2026-10-27: a slice ends at the next recording point
                k = min(k, self.rec - (self.n_ti - self.left) % self.rec)
            t1 = time.time()
            NR.advance(self.bt, k, self.sk)
            el = time.time() - t1
            self.left -= k
            if self.phase == 'ti' and self.rec and ((self.n_ti - self.left) % self.rec == 0 or self.left == 0):
                self._record()
            if self.left == 0:
                if self.phase == 'settle':
                    self._onset()
                else:
                    self.sk.flush(self.bt)
                    self.phase = 'done'
            budget = max(0.5, min(SLICE_S, stop - time.time(), t_save + every_s - time.time()))
            n = int(min(max(k * budget / el, 1), 1 << 30)) if el > 0 else 2 * k
            if progress_s is not None and time.time() - t_prog >= progress_s:
                t_prog = time.time()
                log('  GPU %s: %.1f%% of the steps done, %.0f s in this job' % (label, 100 * self.fraction(),
                                                                                 t_prog - t0))
        return True

    def save(self, path, info):
        """The spikes copied since the last save as the next segment, then the checkpoint (each written under a
        temporary name, then renamed). info: the caller's values (JSON), returned by restore."""
        bt, sk = self.bt, self.sk
        bt.stream.synchronize()
        sk.flush(bt)
        cnt, new = np.zeros(self.kept.shape, np.int64), []
        for b, row in enumerate(sk.parts):
            for c, ps in enumerate(row):
                if len(ps) > self.kept[b, c]:
                    x = np.concatenate(ps[self.kept[b, c]:])
                    cnt[b, c] = x.size
                    new.append(x)
                    self.kept[b, c] = len(ps)
        _savez(seg_path(path, self.n_seg), n=cnt, t=np.concatenate(new) if new else np.zeros(0))
        self.n_seg += 1
        d, host = batch_state(bt)
        meta = dict(version=VERSION, par=self.par, phase=self.phase, left=int(self.left), n_seg=self.n_seg,
                    seg0=self.seg0, n_all=self.n_all, fraction=self.fraction(), n_drain=int(sk.n_drain), batch=host,
                    info=info, saved=time.strftime('%Y-%m-%d %H:%M:%S'))
        _savez(path, meta=np.array(json.dumps(meta)), E=self.E, f2=self.f2,
               seeds=np.array(self.seeds if self.seeds is not None else [], np.int64),
               t_on=self.t_on if self.t_on is not None else np.zeros(0), ee_t=np.array(self.ee_t, float),
               ee=np.array(self.ee, float).reshape(len(self.ee), self.par['B']), **{'bt_' + k: v for k, v in d.items()})

    def restore(self, path):
        """Loads a checkpoint that save wrote for the same run (refuses another run's); returns its info."""
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
            if meta['version'] != VERSION or meta['par'] != self.par or not np.array_equal(z['E'], self.E) or \
                    not np.array_equal(z['f2'], self.f2) or [int(s) for s in z['seeds']] != (self.seeds or []):
                raise ValueError('%s is the checkpoint of another run' % path)
            restore_batch(self.bt, {k[3:]: z[k] for k in z.files if k.startswith('bt_')}, meta['batch'])
            t_on = z['t_on']
            self.ee_t, self.ee = z['ee_t'].tolist(), z['ee'].tolist()
        self.phase, self.left = meta['phase'], int(meta['left'])
        self.n_seg, self.seg0 = int(meta['n_seg']), int(meta['seg0'])
        self.t_on = None if self.phase == 'settle' else t_on
        self.sk = sk = NR.Spikes(self.bt)                # arch = the restored (compacted) spike counts
        sk.n_drain = int(meta['n_drain'])
        for k in range(self.seg0, self.n_seg):
            with np.load(seg_path(path, k), allow_pickle=False) as s:
                n, t = s['n'], s['t']
            pos = 0
            for b, c in zip(*np.nonzero(n)):             # row-major order, as save wrote them
                sk.parts[b][c].append(t[pos:pos + n[b, c]])
                pos += n[b, c]
        self.kept = np.array([[len(p) for p in row] for row in sk.parts], np.int64)
        return meta['info']

    def result(self):
        """run_ti's return value."""
        out = dict(spikes=self.sk.get(), t_on=self.t_on, wall_s=self.bt.wall, n_drain=self.sk.n_drain,
                   device_bytes=NR.device_bytes(self.bt))
        if self.rec:                                     # 2026-10-27: as net_run.run_ti
            out.update(ee_t=np.array(self.ee_t), ee_mean=np.array(self.ee).T, ee_final=self.bt.weights(),
                       ee_spec=self.bt.stdp_tables['W0'])
        return out
