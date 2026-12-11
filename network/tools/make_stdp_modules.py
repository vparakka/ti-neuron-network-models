#!/usr/bin/env python3
"""Writes model/vc2010_gpu_burnin_stdp.py and model/vc2010_gpu_noise_stdp.py (run once,
2026-10-27; the outputs must not exist), the GPU modules with spike-timing-dependent plasticity on the RS->RS NetCons.
Both are assembled from unchanged sources, so that their kernels are the validated ones plus the STDP lines only:
  - the burn-in STDP module: model/vc2010_gpu_burnin.py with the edits in STDP_EDITS (each old text must
    occur exactly once): the STDP lines in the kernel, the STDP arrays in Batch;
  - the noise STDP module: assembled as tools/make_noise_module.py assembles vc2010_gpu_noise.py (its
    EDITS, its copy of the MT19937 generator from TI_pyramidal's simulator_gpu.py), but from the burn-in
    STDP module, and with a NoiseBatch that passes the STDP arguments.
The rule is that of the original TI_activity_network code (simulator_v2_2026-10-04.py, as v1; user, 2026-10-27; see
the burn-in STDP module's docstring).
Usage: python3 -B tools/make_stdp_modules.py

Repository note: kept to document how network/vc2010_gpu_burnin_stdp.py and
network/vc2010_gpu_noise_stdp.py were made. It reads the package layout (model/ next
to tools/) and the original source files, and is not meant to be run in this repository.
"""
import hashlib
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_noise_module as MN  # noqa: E402

SRC_BURNIN = os.path.join(PKG, 'model', 'vc2010_gpu_burnin.py')
OUT_B = os.path.join(PKG, 'model', 'vc2010_gpu_burnin_stdp.py')
OUT_N = os.path.join(PKG, 'model', 'vc2010_gpu_noise_stdp.py')
NAMES = ('jx', 'ex', 'wx', 'EEX', 'EIP', 'EII', 'EAP', 'EAM', 'EWX', 'EW', 'EPRE', 'EPOST', 'stdp', 'edec')

DOC = '''#!/usr/bin/env python3
"""STDP variant of the GPU burn-in module (2026-10-27; written by tools/make_stdp_modules.py from
vc2010_gpu_burnin.py, sha1 %(sha_b)s; do not edit by hand).

Spike-timing-dependent plasticity on the RS->RS NetCons (pre and post cell RS: 228 in spec_NET), with the rule of
the original TI_activity_network code (simulator_v2_2026-10-04.py, as v1; user, 2026-10-27): pair-based and additive,
with a pre trace and a post trace that each grow by 1 at an event and decay by exp(-dt / tau) once per step. Thread 0
of each (simulation, cell) block does it, in the original's order:
  1. detection: at a spike of a cell with incoming RS->RS NetCons, its post trace EPOST += 1, then each incoming weight
     w = min(w + EAP * EPRE, EWX)  (potentiation);
  2. the post trace and the pre traces of the cell's incoming RS->RS NetCons decay once (x edec);
  3. delivery: an RS->RS event adds EW[sim, e] * gmax to the synapse (EW starts at the spec weight, so the arithmetic
     is the spec weight's while STDP is off), then EPRE += 1 and w = max(w - EAM * EPOST, 0)  (depression).
EAP, EAM and EWX are per NetCon: a_plus, a_minus and w_max times its spec weight (stdp_tables; the defaults 0.02,
0.024 and 2 are the original's A+ = 0.01 nS, A- = 0.012 nS and w_max = 1 nS as fractions of its E->E weight, 0.5 nS;
user, 2026-10-27: the same fractions). The pre traces are per NetCon: VC2010
has a delay per NetCon, so a NetCon's trace grows at that NetCon's arrival; for equal delays this is the original's
per-neuron trace. STDP acts while the launch argument stdp is 1 (Batch.set_stdp); EW, EPRE and EPOST are device arrays
per simulation. The burn-in module's docstring follows.

'''
STDP_EDITS = [
    ('#!/usr/bin/env python3\n"""Burn-in variant of the VC2010 GPU port', '%(doc)sBurn-in variant of the VC2010 GPU port'),
    ("               SYNK, GFP, SDEC, NCW, NCD, NCS, NCPRE, TNA, TKV, TKM, TCA, TAR, TCAT, GL, SP, ICA, T, ST, SS, NS,\n",
     "               SYNK, GFP, SDEC, NCW, NCD, NCS, NCPRE, TNA, TKV, TKM, TCA, TAR, TCAT, GL, SP, ICA, T, ST, SS, NS,\n"
     "               EEX, EIP, EII, EAP, EAM, EWX, EW, EPRE, EPOST, stdp, edec,\n"),
    ("""                        if spn < MAXS:
                            SPT[b, c, spn] = tn + SPIKE_EPS
                        spn += 1
                else:
                    flag = 0
                tm = tn + .5 * dt
""", """                        if spn < MAXS:
                            SPT[b, c, spn] = tn + SPIKE_EPS
                        spn += 1
                        if stdp != 0 and EIP[c + 1] > EIP[c]:      # 2026-10-27: STDP potentiation at this spike
                            EPOST[b, c] += 1.0
                            for jx in range(EIP[c], EIP[c + 1]):
                                ex = EII[jx]
                                wx = EW[b, ex] + EAP[ex] * EPRE[b, ex]
                                if wx > EWX[ex]:
                                    wx = EWX[ex]
                                EW[b, ex] = wx
                else:
                    flag = 0
                if stdp != 0 and EIP[c + 1] > EIP[c]:              # 2026-10-27: the traces decay once per step
                    EPOST[b, c] *= edec
                    for jx in range(EIP[c], EIP[c + 1]):
                        EPRE[b, EII[jx]] *= edec
                tm = tn + .5 * dt
"""),
    ("""                    s_ = NCS[k]
                    am = NCW[k] * SYNP[s_, 3]
""", """                    s_ = NCS[k]
                    ex = EEX[k]
                    if ex >= 0:                                    # 2026-10-27: RS->RS, this simulation's weight
                        am = EW[b, ex] * SYNP[s_, 3]
                    else:
                        am = NCW[k] * SYNP[s_, 3]
"""),
    ("""                    sSA[s_ - s0] += am
                    sSB[s_ - s0] += am
                    qh += 1
""", """                    sSA[s_ - s0] += am
                    sSB[s_ - s0] += am
                    if stdp != 0 and ex >= 0:                      # 2026-10-27: STDP depression after the conductance
                        EPRE[b, ex] += 1.0
                        wx = EW[b, ex] - EAM[ex] * EPOST[b, c]
                        if wx < 0.0:
                            wx = 0.0
                        EW[b, ex] = wx
                    qh += 1
"""),
    ("class Batch:\n", '''STDP_DEFAULT = dict(a_plus=0.02, a_minus=0.024, w_max=2.0, tau=20.0)   # 2026-10-27: fractions of the spec weight


def stdp_tables(sp, par):
    """2026-10-27: the RS->RS NetCons of the spec (presynaptic cell and the cell of the target synapse both RS) and
    their STDP constants. EEX[k]: the index e of NetCon k among them (-1 for the other NetCons); EIP, EII: the e of
    the RS->RS NetCons into each cell (CSR, in e order); EAP, EAM, EWX: a_plus, a_minus and w_max times each one's spec
    weight (W0). Arrays of length 0 are given one unused entry. The cell of a NetCon's target synapse is the cell whose
    block delivers its events (load_spec's INP, INI); raw['syn_node'] is in the order before load_spec sorts the
    synapses by cell, so it must not be indexed with NCS."""
    raw = sp['raw']
    ct = np.array([int(x) for x in raw['cell_type']])
    pre, w = np.asarray(sp['NCPRE']), np.asarray(sp['NCW'], float)
    K, C = int(sp['K']), int(sp['C'])
    post = np.zeros(K, np.int64)
    for c in range(C):
        post[np.asarray(sp['INI'][sp['INP'][c]:sp['INP'][c + 1]])] = c
    ee =np.flatnonzero((ct[pre[:K]] == 0) & (ct[post] == 0)) if K else np.zeros(0, np.int64)
    eex = np.full(max(K, 1), -1, np.int32)
    eex[ee] = np.arange(len(ee), dtype=np.int32)
    order = np.argsort(post[ee], kind='stable')
    eip = np.zeros(C + 1, np.int32)
    np.add.at(eip, post[ee] + 1, 1)
    eip = np.cumsum(eip).astype(np.int32)
    w0 = w[ee]

    def one(a, dtype):
        return np.ascontiguousarray(a if len(a) else np.zeros(1), dtype=dtype)

    return dict(EEX=eex, EIP=eip, EII=one(order, np.int32), EAP=one(par['a_plus'] * w0, np.float64),
                EAM=one(par['a_minus'] * w0, np.float64), EWX=one(par['w_max'] * w0, np.float64), W0=w0, ee=ee,
                pre=pre[ee], post=post[ee])


class Batch:
'''),
    ("    def __init__(self, sp, B, dt, capture=False, maxspk=8192, qcap=512, capmax=CAPMAX):\n",
     "    def __init__(self, sp, B, dt, capture=False, maxspk=8192, qcap=512, capmax=CAPMAX, stdp_par=None):\n"),
    ("""        self.ERR = dv(np.zeros(B, np.int32))
""", """        self.ERR = dv(np.zeros(B, np.int32))
        self.stdp_par = dict(STDP_DEFAULT, **(stdp_par or {}))       # 2026-10-27: STDP on the RS->RS NetCons
        tab = self.stdp_tables = stdp_tables(sp, self.stdp_par)
        self.stdp_static = [dv(tab[k]) for k in ('EEX', 'EIP', 'EII', 'EAP', 'EAM', 'EWX')]
        n_ee = max(len(tab['W0']), 1)
        self.EW = dv(np.ascontiguousarray(np.broadcast_to(tab['W0'] if len(tab['W0']) else np.zeros(1), (B, n_ee))))
        self.EPRE = dv(np.zeros((B, n_ee)))
        self.EPOST = dv(np.zeros((B, C)))
        self.stdp_on = 0
        self.edec = math.exp(-self.dt / self.stdp_par['tau'])       # as the original: np.exp(-dt / TAU_STDP)
"""),
    ("""    def launch(self, n):
        \"\"\"Queue n steps on this batch's stream (n <= kmax).\"\"\"
""", """    def set_stdp(self, on):
        \"\"\"2026-10-27: STDP on (True) or off for the following launches; the weights and traces are kept.\"\"\"
        self.stdp_on = 1 if on else 0

    def weights(self):
        \"\"\"2026-10-27: the RS->RS weights (B, n) (uS, NEURON's NetCon weight unit).\"\"\"
        return self.EW.copy_to_host()[:, :len(self.stdp_tables['W0'])]

    def launch(self, n):
        \"\"\"Queue n steps on this batch's stream (n <= kmax).\"\"\"
"""),
    ("""                                                   self.ST, self.SS, self.NS, self.FLAG, self.SPN, self.SPT,
                                                   self.SNAP0, self.SNAP1, self.QT, self.QK, self.QH, self.QN,
                                                   self.ERR, self.PREV, self.CAPN, self.CAPK, self.CAPS)
""", """                                                   self.ST, self.SS, self.NS, *self.stdp_static, self.EW,
                                                   self.EPRE, self.EPOST, self.stdp_on, self.edec, self.FLAG,
                                                   self.SPN, self.SPT, self.SNAP0, self.SNAP1, self.QT, self.QK,
                                                   self.QH, self.QN, self.ERR, self.PREV, self.CAPN, self.CAPK,
                                                   self.CAPS)
"""),
]

HEADER_N = '''#!/usr/bin/env python3
"""Noise variant of the GPU burn-in STDP module, for step 9 with STDP (2026-10-27; written by tools/make_stdp_modules.py
from the files and sha1 sums below; do not edit by hand).

Assembled as tools/make_noise_module.py assembles vc2010_gpu_noise.py, with the same edits (its EDITS) and
the same verbatim copy of the generator, but from vc2010_gpu_burnin_stdp.py: the kernel is the STDP burn-in
kernel with the compile-time switch noise (noise=True: OU noise at every cell's clamp, see vc2010_gpu_noise;
noise=False: the STDP burn-in kernel's code path), and NoiseBatch passes the STDP arguments.
Sources: vc2010_gpu_burnin_stdp.py sha1 %(sha_b)s; simulator_gpu.py sha1 %(sha_t)s.
Use the GPU environment (environment/README.md): NUMBA_CACHE_DIR=<temp> python -B ...
"""
import math

import numpy as np
from numba import cuda, float64, int32, int64

import vc2010_gpu_burnin_stdp as gb
'''

TAIL_N = MN.TAIL.replace(
    "class NoiseBatch(gb.Batch):\n    \"\"\"vc2010_gpu_burnin.Batch",
    "class NoiseBatch(gb.Batch):\n    \"\"\"vc2010_gpu_burnin_stdp.Batch").replace(
    "    def __init__(self, sp, B, dt, noise_amp, noise_tau, noise=True, maxspk=8192, qcap=512):\n"
    "        super().__init__(sp, B, dt, capture=False, maxspk=maxspk, qcap=qcap)\n",
    "    def __init__(self, sp, B, dt, noise_amp, noise_tau, noise=True, maxspk=8192, qcap=512, stdp_par=None):\n"
    "        super().__init__(sp, B, dt, capture=False, maxspk=maxspk, qcap=qcap, stdp_par=stdp_par)\n").replace(
    """                                                   self.ST, self.SS, self.NS, self.FLAG, self.SPN, self.SPT,
                                                   self.SNAP0, self.SNAP1, self.QT, self.QK, self.QH, self.QN,
                                                   self.ERR, self.PREV, self.CAPN, self.CAPK, self.CAPS, self.KEY,
                                                   self.MPOS, self.HASG, self.GSS, self.OU, self.FIRST, self.c_n,
                                                   self.dec_n)
""", """                                                   self.ST, self.SS, self.NS, *self.stdp_static, self.EW,
                                                   self.EPRE, self.EPOST, self.stdp_on, self.edec, self.FLAG,
                                                   self.SPN, self.SPT, self.SNAP0, self.SNAP1, self.QT, self.QK,
                                                   self.QH, self.QN, self.ERR, self.PREV, self.CAPN, self.CAPK,
                                                   self.CAPS, self.KEY, self.MPOS, self.HASG, self.GSS, self.OU,
                                                   self.FIRST, self.c_n, self.dec_n)
""")


def sha(s):
    return hashlib.sha1(s.encode('utf-8')).hexdigest()


def main():
    for p in (OUT_B, OUT_N):
        if os.path.exists(p):
            raise SystemExit('%s exists' % p)
    sb = open(SRC_BURNIN, encoding='utf-8').read()
    kern0 = MN.block(sb.splitlines(keepends=True), 'def _make_kernel(capture):', '_KERNELS = {}')
    used = [n for n in NAMES if re.search(r'\b%s\b' % n, kern0)]
    if used:
        raise SystemExit('the burn-in kernel already uses the names %s' % used)
    t = sb
    for old, new in STDP_EDITS:
        if t.count(old) != 1:
            raise SystemExit('STDP edit target found %d times:\n%s' % (t.count(old), old))
        t = t.replace(old, new if '%(doc)s' not in new else new.replace('%(doc)s', DOC % dict(sha_b=sha(sb))))
    if 'NoiseBatch(gb.Batch)' not in TAIL_N or TAIL_N.count('*self.stdp_static') != 1 or \
            TAIL_N.count('stdp_par=stdp_par') != 1:
        raise SystemExit('the NoiseBatch template of make_noise_module.py has changed')
    lb = t.splitlines(keepends=True)
    lt = open(MN.SRC_TI, encoding='utf-8').read()
    ltl = lt.splitlines(keepends=True)
    imports = MN.block(lb, 'from vc2010_gpu import (', 'CAP_VARS = ')
    consts = MN.block(lb, 'CAP_VARS = ', '@cuda.jit(device=True, inline=True)')
    cap = MN.block(lb, '@cuda.jit(device=True, inline=True)', 'def _make_kernel(capture):')
    kern = MN.block(lb, 'def _make_kernel(capture):', '_KERNELS = {}')
    for old, new in MN.EDITS:
        if kern.count(old) != 1:
            raise SystemExit('noise edit target found %d times:\n%s' % (kern.count(old), old))
        kern = kern.replace(old, new)
    rng = MN.block(ltl, '# numpy legacy MT19937 + polar Gaussian', '# Simulation kernel, built per cell')
    rng2 = MN.block(ltl, 'def _rng_states(seeds):', 'def _spb_for(B, noise):')
    text_n = (HEADER_N % dict(sha_b=sha(t), sha_t=sha(lt)) + imports + '\n' + consts + '\n\n\n' + cap + '\n\n\n'
              + '# ---- 2026-10-21: verbatim from TI_pyramidal simulator_gpu.py\n' + rng + '\n\n\n' + rng2
              + '\n# ---- end of the verbatim copy\n\n\n' + kern + '\n' + TAIL_N)
    with open(OUT_B, 'x', encoding='utf-8') as fh:
        fh.write(t)
    with open(OUT_N, 'x', encoding='utf-8') as fh:
        fh.write(text_n)
    print('wrote %s (%d lines) and %s (%d lines)' % (OUT_B, t.count('\n'), OUT_N, text_n.count('\n')))


if __name__ == '__main__':
    main()
