#!/usr/bin/env python3
"""Writes model/vc2010_gpu_noise.py (run once, 2026-10-21; the output must not exist).

The module is assembled from two unchanged sources, so its kernel is the validated one plus the noise lines only:
  - model/vc2010_gpu_burnin.py: _make_kernel, with the edits in EDITS (each old text must occur
    exactly once), and its import block;
  - neuron/simulator_gpu.py: numpy's legacy MT19937 +
    polar Gaussian on the GPU (_mt_next, _mt_double, _gauss, _white_kernel) and _rng_states, gpu_randn, verbatim.
The noise follows simulator._generate_ou_noise (c = sqrt(2 dt / tau) sigma, decay = 1 - dt / tau,
first value c w0, then decay x + c w), as simulator_gpu's kernel does.
Usage: python3 -B tools/make_noise_module.py

Repository note: kept to document how network/vc2010_gpu_noise.py was made. It reads the package layout (model/ next
to tools/) and the original source files, and is not meant to be run in this repository.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SRC_BURNIN = os.path.join(PKG, 'model', 'vc2010_gpu_burnin.py')
SRC_TI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(PKG))), 'TI_pyramidal',
                      'iu_hpc_2p12nA_1800s_2026_10_10', 'model', 'simulator_gpu.py')
OUT = os.path.join(PKG, 'model', 'vc2010_gpu_noise.py')

EDITS = [
    ("def _make_kernel(capture):\n",
     "def _make_kernel(capture, noise):\n"),
    ("               FLAG, SPN, SPT, SNAP0, SNAP1, QT, QK, QH, QN, ERR, PREV, CAPN, CAPK, CAPS):\n",
     "               FLAG, SPN, SPT, SNAP0, SNAP1, QT, QK, QH, QN, ERR, PREV, CAPN, CAPK, CAPS, KEY, MPOS, HASG,\n"
     "               GSS, OU, FIRST, c_n, dec_n):\n"),
    ("        if own and i == CI[c, 3]:                      # 2026-10-18: clamp at soma(0.5) of every cell\n"
     "            ic_amp = ICA[b, c]\n",
     "        if own and i == CI[c, 3]:                      # 2026-10-18: clamp at soma(0.5) of every cell\n"
     "            ic_amp = ICA[b, c]\n"
     "        nz_on = False                                  # 2026-10-21: OU noise at this clamp (noise kernel)\n"
     "        nz_r = b * C + c\n"
     "        nz_pos = 0\n"
     "        nz_hg = 0\n"
     "        nz_gs = 0.0\n"
     "        nz_ou = 0.0\n"
     "        nz_first = 0\n"
     "        if noise and own and i == CI[c, 3]:\n"
     "            nz_on = True\n"
     "            nz_pos = MPOS[nz_r]\n"
     "            nz_hg = HASG[nz_r]\n"
     "            nz_gs = GSS[nz_r]\n"
     "            nz_ou = OU[nz_r]\n"
     "            nz_first = FIRST[nz_r]\n"),
    ("                    if ic_amp != 0.0:\n"
     "                        if t < ic_end and t >= ic_del:\n"
     "                            rhs += ic_amp * (1.e2 / area)\n",
     "                    if noise:                          # 2026-10-21: clamp + noise (TI_pyramidal: i_inject + noise)\n"
     "                        if nz_on:\n"
     "                            nz_w, nz_pos, nz_hg, nz_gs = _gauss(KEY, nz_r, nz_pos, nz_hg, nz_gs)\n"
     "                            if nz_first != 0:\n"
     "                                nz_ou = c_n * nz_w\n"
     "                                nz_first = 0\n"
     "                            else:\n"
     "                                nz_ou = dec_n * nz_ou + c_n * nz_w\n"
     "                            if t < ic_end and t >= ic_del:\n"
     "                                rhs += (ic_amp + nz_ou) * (1.e2 / area)\n"
     "                    elif ic_amp != 0.0:\n"
     "                        if t < ic_end and t >= ic_del:\n"
     "                            rhs += ic_amp * (1.e2 / area)\n"),
    ("        if tid < ns:\n"
     "            SS[b, 0, s0 + tid] = sSA[tid]\n"
     "            SS[b, 1, s0 + tid] = sSB[tid]\n",
     "        if tid < ns:\n"
     "            SS[b, 0, s0 + tid] = sSA[tid]\n"
     "            SS[b, 1, s0 + tid] = sSB[tid]\n"
     "        if nz_on:                                      # 2026-10-21: generator and noise state\n"
     "            MPOS[nz_r] = nz_pos\n"
     "            HASG[nz_r] = nz_hg\n"
     "            GSS[nz_r] = nz_gs\n"
     "            OU[nz_r] = nz_ou\n"
     "            FIRST[nz_r] = nz_first\n"),
]

HEADER = '''#!/usr/bin/env python3
"""Noise variant of the GPU burn-in kernel, for step 9 of the IU package (added 2026-10-21; written by
tools/make_noise_module.py from the files and sha1 sums below; do not edit by hand).

The kernel is vc2010_gpu_burnin._make_kernel, line for line, with one compile-time switch, noise:
  noise=True   the clamp at soma(0.5) of every cell (CI[c, 3]) carries ICA[sim, cell] + x, where x is
               Ornstein-Uhlenbeck noise as TI_pyramidal's simulator._generate_ou_noise and
               simulator_gpu: one Gaussian w per step from numpy's legacy MT19937 + polar generator
               (RandomState.randn; one generator per (simulation, cell), state KEY[sim * C + cell]), x = c_n w
               at the first step after set_noise_seeds, then x = dec_n x + c_n w; c_n = sqrt(2 dt / tau) amp,
               dec_n = 1 - dt / tau. The current is applied whenever the clamp is on, also where ICA is 0 (the
               FS and LTS cells of the network).
  noise=False  the burn-in kernel's code path (for the regression test).
The generator (_mt_next, _mt_double, _gauss, _white_kernel, _rng_states, gpu_randn) is copied verbatim from
neuron/simulator_gpu.py.
Sources: vc2010_gpu_burnin.py sha1 %(sha_b)s; simulator_gpu.py sha1 %(sha_t)s.
Use the GPU environment (environment/README.md): NUMBA_CACHE_DIR=<temp> python -B ...
"""
import math

import numpy as np
from numba import cuda, float64, int32, int64

import vc2010_gpu_burnin as gb
'''

TAIL = '''

_KERNELS = {}


def kernel(capture, noise):
    k = (bool(capture), bool(noise))
    if k not in _KERNELS:
        _KERNELS[k] = _make_kernel(*k)
    return _KERNELS[k]


class NoiseBatch(gb.Batch):
    """vc2010_gpu_burnin.Batch (clamp at soma(0.5) of every cell, amplitudes ICA[sim, cell], no capture)
    with this module's kernel. noise=True: OU noise (noise_amp nA, noise_tau ms) on every cell's clamp; call
    set_noise_seeds before the first launch and whenever the noise restarts (TI_pyramidal: each run_simulation
    call). noise=False: the burn-in kernel's code path."""

    def __init__(self, sp, B, dt, noise_amp, noise_tau, noise=True, maxspk=8192, qcap=512):
        super().__init__(sp, B, dt, capture=False, maxspk=maxspk, qcap=qcap)
        self.noise = bool(noise)
        self.noise_amp, self.noise_tau = float(noise_amp), float(noise_tau)
        self.c_n = float(np.sqrt(2.0 * self.dt / self.noise_tau) * self.noise_amp)   # as _generate_ou_noise
        self.dec_n = 1.0 - self.dt / self.noise_tau
        n = B * sp['C'] if self.noise else 1
        self.KEY = cuda.to_device(np.zeros((n, 624), dtype=np.uint32))
        self.MPOS = cuda.to_device(np.zeros(n, dtype=np.int64))
        self.HASG = cuda.to_device(np.zeros(n, dtype=np.int64))
        self.GSS = cuda.to_device(np.zeros(n))
        self.OU = cuda.to_device(np.zeros(n))
        self.FIRST = cuda.to_device(np.zeros(n, dtype=np.int64))
        self.seeds = None
        self.kern = kernel(False, self.noise)

    def set_noise_seeds(self, seeds):
        """seeds: B integers. Cell c of simulation b draws from np.random.RandomState([seeds[b], c]); the noise
        restarts (first value c_n w)."""
        C = self.sp['C']
        if len(seeds) != self.B:
            raise ValueError('%d seeds for %d simulations' % (len(seeds), self.B))
        key, pos, hg, gs = _rng_states([[int(s), c] for s in seeds for c in range(C)])
        self.KEY = cuda.to_device(key)
        self.MPOS = cuda.to_device(pos)
        self.HASG = cuda.to_device(hg)
        self.GSS = cuda.to_device(gs)
        self.OU = cuda.to_device(np.zeros(self.B * C))
        self.FIRST = cuda.to_device(np.ones(self.B * C, dtype=np.int64))
        self.seeds = [int(s) for s in seeds]

    def launch(self, n):
        """Queue n steps on this batch's stream (n <= kmax), as Batch.launch with the noise arguments."""
        if self.noise and self.seeds is None:
            raise RuntimeError('NoiseBatch: set_noise_seeds before the first launch')
        st = self.stream
        if self.sp['K']:
            self.SNAP0.copy_to_device(self.SNAP1, stream=st)
            self.SNAP1.copy_to_device(self.SPN, stream=st)
        self.kern[self.B * self.sp['C'], NMAX, st](n, self.dt, self.step, *self.static, self.SP, self.ICA, self.T,
                                                   self.ST, self.SS, self.NS, self.FLAG, self.SPN, self.SPT,
                                                   self.SNAP0, self.SNAP1, self.QT, self.QK, self.QH, self.QN,
                                                   self.ERR, self.PREV, self.CAPN, self.CAPK, self.CAPS, self.KEY,
                                                   self.MPOS, self.HASG, self.GSS, self.OU, self.FIRST, self.c_n,
                                                   self.dec_n)
        self.step += n
'''


def block(lines, start, stop):
    """Lines from the first line starting with `start` up to (not including) the first later line starting with
    `stop`, trailing blank lines removed."""
    i = next(k for k, s in enumerate(lines) if s.startswith(start))
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith(stop))
    out = lines[i:j]
    while out and not out[-1].strip():
        out.pop()
    return ''.join(out)


def main():
    if os.path.exists(OUT):
        raise SystemExit('%s exists' % OUT)
    sb = open(SRC_BURNIN, encoding='utf-8').read()
    stt = open(SRC_TI, encoding='utf-8').read()
    lb, lt = sb.splitlines(keepends=True), stt.splitlines(keepends=True)
    imports = block(lb, 'from vc2010_gpu import (', 'CAP_VARS = ')
    consts = block(lb, 'CAP_VARS = ', '@cuda.jit(device=True, inline=True)')
    cap = block(lb, '@cuda.jit(device=True, inline=True)', 'def _make_kernel(capture):')
    kern = block(lb, 'def _make_kernel(capture):', '_KERNELS = {}')
    if 'nz_' in kern:
        raise SystemExit('the burn-in kernel already uses the prefix nz_')
    for old, new in EDITS:
        if kern.count(old) != 1:
            raise SystemExit('edit target found %d times:\n%s' % (kern.count(old), old))
        kern = kern.replace(old, new)
    rng = block(lt, '# numpy legacy MT19937 + polar Gaussian', '# Simulation kernel, built per cell')
    rng2 = block(lt, 'def _rng_states(seeds):', 'def _spb_for(B, noise):')
    sha = lambda s: hashlib.sha1(s.encode('utf-8')).hexdigest()
    text = (HEADER % dict(sha_b=sha(sb), sha_t=sha(stt)) + imports + '\n' + consts + '\n\n\n' + cap + '\n\n\n'
            + '# ---- 2026-10-21: verbatim from TI_pyramidal simulator_gpu.py\n' + rng + '\n\n\n' + rng2
            + '\n# ---- end of the verbatim copy\n\n\n' + kern + '\n' + TAIL)
    with open(OUT, 'x', encoding='utf-8') as fh:
        fh.write(text)
    print('wrote %s (%d lines)' % (OUT, text.count('\n')))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
