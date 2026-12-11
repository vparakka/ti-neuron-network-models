"""GPU (numba-CUDA) solver for the TI_pyramidal cell with the Plan W L5 arbor (ti_arbor.build_cell_arbor),
for the 1800-s arbor runs on IU HPC (2026-11-23; user: "Same as before, which I believe was an IU HPC GPU package").
New code; ti_arbor.py and simulator_gpu.py are used as unchanged copies (model/).

Model and arithmetic: ti_arbor.simulate_arbor (= simulator.simulate with E_pas per node, gate
modes, zero-area nodes and monitors), step for step in float64, no noise:
  * gates: Rush-Larsen; mode 0 all 16 gates, mode 1 the 9 NaTa_t / Nap_Et2 / SKv3_1 / K_Pst / K_Tst gates, mode 2
    none. Gates, currents, Ca reversal and Ca update use simulator_gpu's device functions (the CPU model's
    own rate and current functions compiled for the GPU);
  * field at the start of each step: E(t) = (E/2) sin(2 pi f1 t) + (E/2) sin(2 pi f2 t), vext_i = -E(t) pos_i 1e-3
    (stimulation.compute_vext); zero-area nodes get the weighted sum of their neighbours' vext (_fill_zero_vext, same
    order);
  * backward-Euler voltage with the CPU's matrix: each node's diagonal and right-hand side are summed in the CPU loop's
    order (own edge first, then the children in increasing index); in the elimination every node receives its
    children's contributions in decreasing index order, as in the CPU's j = N-1 .. 0 loop; back-substitution
    V_i = (rhs_i + g_i V_parent) / diag_i;
  * after the step: soma detector (DETECT_COMP, V_THRESH, REFRACTORY; spike time = start of the step) and monitors
    (upward crossings of mon_thresh, no refractory period; counts only).
  Results agree with the CPU code to rounding (the GPU's exp/sin/log and fused multiply-adds can differ in the last
  bit), not bit for bit; ti_arbor1800.py check compares the two.
Layout: one block per simulation, `threads` threads per block. Gates, currents, field, matrix assembly, monitors and
the Ca update run one thread per node (strided); the elimination and back-substitution run one thread per unbranched
chain of nodes, chain level by chain level (level 0 = chains that end at a leaf; otherwise 1 + the largest level of the
chains that start at the last node's children), with a block barrier after each level.
Import with NUMBA_CACHE_DIR set to a temporary folder and PYTHONDONTWRITEBYTECODE=1 (channels caches).
"""
import math
import time

import numpy as np
from numba import cuda, float64

import os
import sys
_NEURON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'neuron')
if os.path.isdir(_NEURON) and _NEURON not in sys.path:   # repository layout
    sys.path.append(_NEURON)
import simulator as cpu
from simulator_gpu import (
    NaTa_t_m_inf, NaTa_t_m_tau, NaTa_t_h_inf, NaTa_t_h_tau,
    Nap_Et2_m_inf, Nap_Et2_m_tau, Nap_Et2_h_inf, Nap_Et2_h_tau,
    SKv3_1_m_inf, SKv3_1_m_tau,
    K_Pst_m_inf, K_Pst_m_tau, K_Pst_h_inf, K_Pst_h_tau,
    K_Tst_m_inf, K_Tst_m_tau, K_Tst_h_inf, K_Tst_h_tau,
    Im_m_inf, Im_m_tau,
    Ca_HVA_m_inf, Ca_HVA_m_tau, Ca_HVA_h_inf, Ca_HVA_h_tau,
    Ca_LVAst_m_inf, Ca_LVAst_m_tau, Ca_LVAst_h_inf, Ca_LVAst_h_tau,
    Ih_m_inf, Ih_m_tau, SK_E2_z_inf, SK_E2_z_tau,
    rush_larsen, nernst_ca, _ionic, _ca_current, CA_O, T_K)

THREADS = 256           # threads per block (one block = one simulation)
MAX_REGISTERS = 128     # register cap per thread
TARGET_LAUNCH_S = 0.25  # s of GPU time per kernel launch (adaptive number of steps per launch)
FAST = False            # True: skip terms that are exactly +-0 (_ionic_axon; Ca update of channel-free nodes). Tested
                        # 2026-11-23 (tools/quicktest.py, 20,000 steps): 5 % faster on the lab's 2080 Ti,
                        # equal to the full path to 2.3e-12 mV but not bit for bit, so the runs use False (the CPU
                        # code's expressions everywhere)


@cuda.jit(device=True)
def _ionic_axon(s, g, E_Na, E_K, E_pas):
    """simulator._ionic_conductance_and_current for a node whose gbar[5:10] (Im, Ca_HVA, Ca_LVAst, Ih,
    SK_E2) are 0 (mode 1): the same expressions without those five terms. Each dropped term is gbar 0 times a finite
    value, i.e. +-0, and adding +-0 leaves a sum unchanged (up to the sign of a zero sum), so the result is the
    full function's. Mode-2 nodes (all channel gbar 0) reduce further to (g_pas, g_pas * E_pas)."""
    g_NaTa = g[0] * s[1]**3 * s[2]
    g_Nap = g[1] * s[3]**3 * s[4]
    g_SKv3 = g[2] * s[5]
    g_KPst = g[3] * s[6]**2 * s[7]
    g_KTst = g[4] * s[8]**4 * s[9]
    g_pas = g[10]
    sum_g = (g_NaTa + g_Nap + g_SKv3 + g_KPst + g_KTst) + g_pas
    sum_gE = (g_NaTa * E_Na + g_Nap * E_Na +
              g_SKv3 * E_K + g_KPst * E_K + g_KTst * E_K) + g_pas * E_pas
    return sum_g, sum_gE


# ----------------------------------------------------------------------------------------------------- tree plan
def tree_plan(parent):
    """Children (CSR, increasing index), unbranched chains and their levels for the parallel tree solve."""
    parent = np.asarray(parent, np.int64)
    N = len(parent)
    if parent[0] != -1 or np.any(parent[1:] < 0) or np.any(parent[1:] >= np.arange(1, N)):
        raise ValueError("tree_plan: node 0 must be the root and every parent must precede its child")
    kids = [[] for _ in range(N)]
    for j in range(1, N):
        kids[parent[j]].append(j)                      # increasing index
    ch_ptr = np.zeros(N + 1, np.int64)
    ch_ptr[1:] = np.cumsum([len(k) for k in kids])
    ch_idx = np.array([c for k in kids for c in k], np.int64)
    heads = [0] + [j for j in range(1, N) if len(kids[parent[j]]) >= 2]
    chains, chain_of = [], {}
    for h in heads:
        ch, u = [h], h
        while len(kids[u]) == 1:
            u = kids[u][0]
            ch.append(u)
        chain_of[h] = len(chains)
        chains.append(ch)
    if sorted(n for ch in chains for n in ch) != list(range(N)):
        raise RuntimeError("tree_plan: chains do not cover every node once")
    for ch in chains:                                   # inside a chain each node's only child is the next node
        for a, b_ in zip(ch[:-1], ch[1:]):
            assert kids[a] == [b_]
    level = [0] * len(chains)
    for ci in sorted(range(len(chains)), key=lambda c: -chains[c][0]):   # child chains (larger heads) first
        tail = chains[ci][-1]
        level[ci] = 0 if not kids[tail] else 1 + max(level[chain_of[c]] for c in kids[tail])
    n_lev = max(level) + 1
    order = sorted(range(len(chains)), key=lambda c: (level[c], chains[c][0]))
    lev_ptr = np.zeros(n_lev + 1, np.int64)
    for c in order:
        lev_ptr[level[c] + 1] += 1
    lev_ptr = np.cumsum(lev_ptr)
    chain_ptr = np.zeros(len(chains) + 1, np.int64)
    chain_ptr[1:] = np.cumsum([len(ch) for ch in chains])
    depth = np.ones(N, np.int64)
    for j in range(1, N):
        depth[j] = depth[parent[j]] + 1
    return dict(ch_ptr=ch_ptr, ch_idx=ch_idx, chain_nodes=np.array([n for ch in chains for n in ch], np.int64),
                chain_ptr=chain_ptr, lev_ptr=lev_ptr, lev_chains=np.array(order, np.int64), n_levels=int(n_lev),
                n_chains=len(chains), max_chain=int(max(len(ch) for ch in chains)),
                max_chains_per_level=int(np.max(np.diff(lev_ptr))),
                depth=int(depth.max()),                 # longest root-to-leaf path, in nodes
                barrier_path=int(sum(max(len(chains[c]) for c in order[lev_ptr[L]:lev_ptr[L + 1]])
                                     for L in range(n_lev))))   # sum over levels of the longest chain


# ----------------------------------------------------------------------------------------------------- kernel
_KERNELS = {}


@cuda.jit(device=True)
def _full_a(st, gbarT, E_pas, b, i, md, s, g, dt, E_Na, E_K, E_h):
    """ti_arbor.step_arbor's first part for node i, unchanged: gates by mode (written back), then the
    full _ionic_conductance_and_current. Returns (g_ion, gE_ion, V)."""
    for q in range(18):
        s[q] = st[b, q, i]
    for q in range(11):
        g[q] = gbarT[q, i]
    V = s[0]
    ca = s[17]
    if md != 2:
        s[1] = rush_larsen(s[1], NaTa_t_m_inf(V), NaTa_t_m_tau(V), dt)
        s[2] = rush_larsen(s[2], NaTa_t_h_inf(V), NaTa_t_h_tau(V), dt)
        s[3] = rush_larsen(s[3], Nap_Et2_m_inf(V), Nap_Et2_m_tau(V), dt)
        s[4] = rush_larsen(s[4], Nap_Et2_h_inf(V), Nap_Et2_h_tau(V), dt)
        s[5] = rush_larsen(s[5], SKv3_1_m_inf(V), SKv3_1_m_tau(V), dt)
        s[6] = rush_larsen(s[6], K_Pst_m_inf(V), K_Pst_m_tau(V), dt)
        s[7] = rush_larsen(s[7], K_Pst_h_inf(V), K_Pst_h_tau(V), dt)
        s[8] = rush_larsen(s[8], K_Tst_m_inf(V), K_Tst_m_tau(V), dt)
        s[9] = rush_larsen(s[9], K_Tst_h_inf(V), K_Tst_h_tau(V), dt)
        for q in range(1, 10):
            st[b, q, i] = s[q]
        if md == 0:
            s[10] = rush_larsen(s[10], Im_m_inf(V), Im_m_tau(V), dt)
            s[11] = rush_larsen(s[11], Ca_HVA_m_inf(V), Ca_HVA_m_tau(V), dt)
            s[12] = rush_larsen(s[12], Ca_HVA_h_inf(V), Ca_HVA_h_tau(V), dt)
            s[13] = rush_larsen(s[13], Ca_LVAst_m_inf(V), Ca_LVAst_m_tau(V), dt)
            s[14] = rush_larsen(s[14], Ca_LVAst_h_inf(V), Ca_LVAst_h_tau(V), dt)
            s[15] = rush_larsen(s[15], Ih_m_inf(V), Ih_m_tau(V), dt)
            s[16] = rush_larsen(s[16], SK_E2_z_inf(ca), SK_E2_z_tau(ca), dt)
            for q in range(10, 17):
                st[b, q, i] = s[q]
    E_Ca = nernst_ca(ca, CA_O, T_K)
    g_ion, gE_ion = _ionic(V, s, g, E_Na, E_K, E_h, E_pas[i], E_Ca)
    return g_ion, gE_ion, V


def _build_kernel(N, T, NZ, NLEV, NMON, SPK, maxreg, fast):
    deco = cuda.jit(max_registers=maxreg) if maxreg else cuda.jit
    FASTK = bool(fast)

    @deco
    def kernel(st, diag, rhs, vn, vext, order,
               area, cm, gbarT, E_pas, ca_gamma, ca_tau, mode, pos,
               parent, axial, ch_ptr, ch_idx,
               zn, zptr, zidx, zw,
               chain_nodes, chain_ptr, lev_ptr, lev_chains,
               mon_idx, mon_thresh,
               f1, f2, efield, i_inj, t0s,
               k0, nk, dt, inject_comp, E_Na, E_K, E_h,
               detect_comp, v_thresh, refractory,
               was_above, t_last, n_spk, spk, overflow, mon_above, mon_n):
        b = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        s = cuda.local.array(18, float64)
        g = cuda.local.array(11, float64)
        fb1 = f1[b]
        fb2 = f2[b]
        eb = efield[b]
        t0b = t0s[b]
        ib = i_inj[b]
        wa = False
        tl = 0.0
        ns = 0
        if tid == 0:
            wa = was_above[b] != 0
            tl = t_last[b]
            ns = n_spk[b]
        for kk in range(nk):
            kg = k0 + kk
            t = t0b + kg * dt * 1e-3
            E = (eb / 2.0) * math.sin(2.0 * math.pi * fb1 * t) + \
                (eb / 2.0) * math.sin(2.0 * math.pi * fb2 * t)
            # A: gates, currents, diagonal and right-hand side before coupling, vext of every node. Nodes are taken in
            # `order` (mode 0, then mode 1, then mode 2), so that a warp's 32 nodes share a mode (the per-node
            # arithmetic does not depend on the order)
            m = tid
            while m < N:
                i = order[m]
                md = mode[i]
                if FASTK and md == 2:                   # no gates, no channels: (g_pas, g_pas * E_pas)
                    V = st[b, 0, i]
                    g_ion = gbarT[10, i]
                    gE_ion = g_ion * E_pas[i]
                elif FASTK and md == 1:                 # the 9 axonal gates, 5 channels + leak
                    for q in range(10):
                        s[q] = st[b, q, i]
                    for q in range(5):
                        g[q] = gbarT[q, i]
                    g[10] = gbarT[10, i]
                    V = s[0]
                    s[1] = rush_larsen(s[1], NaTa_t_m_inf(V), NaTa_t_m_tau(V), dt)
                    s[2] = rush_larsen(s[2], NaTa_t_h_inf(V), NaTa_t_h_tau(V), dt)
                    s[3] = rush_larsen(s[3], Nap_Et2_m_inf(V), Nap_Et2_m_tau(V), dt)
                    s[4] = rush_larsen(s[4], Nap_Et2_h_inf(V), Nap_Et2_h_tau(V), dt)
                    s[5] = rush_larsen(s[5], SKv3_1_m_inf(V), SKv3_1_m_tau(V), dt)
                    s[6] = rush_larsen(s[6], K_Pst_m_inf(V), K_Pst_m_tau(V), dt)
                    s[7] = rush_larsen(s[7], K_Pst_h_inf(V), K_Pst_h_tau(V), dt)
                    s[8] = rush_larsen(s[8], K_Tst_m_inf(V), K_Tst_m_tau(V), dt)
                    s[9] = rush_larsen(s[9], K_Tst_h_inf(V), K_Tst_h_tau(V), dt)
                    for q in range(1, 10):
                        st[b, q, i] = s[q]
                    g_ion, gE_ion = _ionic_axon(s, g, E_Na, E_K, E_pas[i])
                else:
                    g_ion, gE_ion, V = _full_a(st, gbarT, E_pas, b, i, md, s, g, dt, E_Na, E_K, E_h)
                A = area[i]
                C = cm[i] * A
                d = C / dt + g_ion * A
                rr = C / dt * V + gE_ion * A
                if i == inject_comp:
                    rr += ib * 1e-3
                diag[b, i] = d
                rhs[b, i] = rr
                vext[b, i] = -E * pos[i] * 1e-3
                m += T
            cuda.syncthreads()
            # B: zero-area nodes' vext (their neighbours are never zero-area nodes)
            q = tid
            while q < NZ:
                acc = 0.0
                for j in range(zptr[q], zptr[q + 1]):
                    acc += zw[j] * vext[b, zidx[j]]
                vext[b, zn[q]] = acc
                q += T
            cuda.syncthreads()
            # C: coupling, gathered per node in the CPU loop's order
            i = tid
            while i < N:
                d = diag[b, i]
                rr = rhs[b, i]
                vi = vext[b, i]
                p = parent[i]
                if p >= 0:
                    gi = axial[i]
                    d += gi
                    rr += gi * (vext[b, p] - vi)
                for k in range(ch_ptr[i], ch_ptr[i + 1]):
                    c = ch_idx[k]
                    gc = axial[c]
                    d += gc
                    rr -= gc * (vi - vext[b, c])
                diag[b, i] = d
                rhs[b, i] = rr
                i += T
            cuda.syncthreads()
            # D: elimination, chain level by chain level (children in decreasing index order)
            for L in range(NLEV):
                m = lev_ptr[L] + tid
                while m < lev_ptr[L + 1]:
                    chn = lev_chains[m]
                    a0 = chain_ptr[chn]
                    a1 = chain_ptr[chn + 1]
                    u = chain_nodes[a1 - 1]
                    du = diag[b, u]
                    ru = rhs[b, u]
                    for k in range(ch_ptr[u + 1] - 1, ch_ptr[u] - 1, -1):
                        c = ch_idx[k]
                        gc = axial[c]
                        f = gc / diag[b, c]
                        du -= f * gc
                        ru += f * rhs[b, c]
                    diag[b, u] = du
                    rhs[b, u] = ru
                    for kq in range(a1 - 2, a0 - 1, -1):
                        c = u
                        u = chain_nodes[kq]
                        gc = axial[c]
                        f = gc / du
                        du = diag[b, u] - f * gc
                        ru = rhs[b, u] + f * ru
                        diag[b, u] = du
                        rhs[b, u] = ru
                    m += T
                cuda.syncthreads()
            # E: back-substitution, root chain first
            for L in range(NLEV - 1, -1, -1):
                m = lev_ptr[L] + tid
                while m < lev_ptr[L + 1]:
                    chn = lev_chains[m]
                    a0 = chain_ptr[chn]
                    a1 = chain_ptr[chn + 1]
                    u = chain_nodes[a0]
                    p = parent[u]
                    if p >= 0:
                        vu = (rhs[b, u] + axial[u] * vn[b, p]) / diag[b, u]
                    else:
                        vu = rhs[b, u] / diag[b, u]
                    vn[b, u] = vu
                    for kq in range(a0 + 1, a1):
                        u = chain_nodes[kq]
                        vu = (rhs[b, u] + axial[u] * vu) / diag[b, u]
                        vn[b, u] = vu
                    m += T
                cuda.syncthreads()
            # F: detector, monitors, Ca and V
            if tid == 0:
                v_det = vn[b, detect_comp]
                is_above = v_det > v_thresh
                if is_above and not wa and (t - tl) * 1e3 >= refractory:
                    if ns < SPK:
                        spk[ns, b] = t
                    else:
                        overflow[b] = 1
                    ns += 1
                    tl = t
                wa = is_above
            q = tid
            while q < NMON:
                a_ = vn[b, mon_idx[q]] > mon_thresh
                if a_ and mon_above[b, q] == 0:
                    mon_n[b, q] += 1
                mon_above[b, q] = 1 if a_ else 0
                q += T
            i = tid
            while i < N:
                V_n = vn[b, i]
                if FASTK and mode[i] != 0:              # no Ca channels and ca_gamma 0 (checked on the host):
                    ca = st[b, 17, i]                   # -ca_gamma * I_Ca is +-0, so dca = -(ca - 1e-4) / ca_tau
                    dca = -((ca - 1e-4) / ca_tau[i])
                else:
                    for q in range(18):
                        s[q] = st[b, q, i]
                    for q in range(11):
                        g[q] = gbarT[q, i]
                    ca = s[17]
                    E_Ca = nernst_ca(ca, CA_O, T_K)
                    I_Ca = _ca_current(V_n, s, g, E_Ca)
                    dca = -ca_gamma[i] * I_Ca - (ca - 1e-4) / ca_tau[i]
                ca_new = ca + dt * dca
                if ca_new < 1e-10:
                    ca_new = 1e-10
                st[b, 17, i] = ca_new
                st[b, 0, i] = V_n
                i += T
        if tid == 0:
            was_above[b] = 1 if wa else 0
            t_last[b] = tl
            n_spk[b] = ns

    return kernel


def _kernel_for(N, T, NZ, NLEV, NMON, SPK, maxreg, fast):
    k = (N, T, NZ, NLEV, NMON, SPK, maxreg, bool(fast))
    if k not in _KERNELS:
        _KERNELS[k] = _build_kernel(*k)
    return _KERNELS[k]


def _dev(a, dtype):
    return cuda.to_device(np.ascontiguousarray(np.asarray(a, dtype=dtype)))


# ----------------------------------------------------------------------------------------------------- driver class
class ArborGPU:
    """B simulations of one arbor cell, advanced together on the GPU, with save/restore of the full state.

    Simulation b is ti_arbor.simulate_arbor(states[b], ..., positions = x_pos (parallel) or y_pos,
    f1[b], f2[b], E_field[b], dt, n_steps, t_start[b], i_inject[b], inject_comp, DETECT_COMP, V_THRESH, REFRACTORY,
    rec_soma_every=0, no noise, mode, zero-area nodes, mon_idx, mon_thresh), continued over advance() calls with one
    global step counter k (time of step k = t_start + k dt 1e-3 s), i.e. the same as one long CPU call.
    """

    def __init__(self, cell, states, f1, f2, E_field, orientation="parallel", i_inject=0.0, dt=None, t_start=0.0,
                 inject_comp=0, mon_idx=(), mon_thresh=0.0, spike_cap=300001, threads=THREADS,
                 maxreg=MAX_REGISTERS, fast=FAST):
        self.dt = float(cpu.DT if dt is None else dt)
        gb, md = np.asarray(cell["gbar"], np.float64), np.asarray(cell["mode"])
        if fast and (np.any(gb[md != 0, 5:10] != 0) or np.any(np.asarray(cell["ca_gamma"])[md != 0] != 0)
                     or np.any(gb[md == 2, :10] != 0)):
            raise ValueError("fast=True needs gbar[5:10] = 0 and ca_gamma = 0 at mode-1/2 nodes and every channel "
                             "gbar = 0 at mode-2 nodes")
        self.fast = bool(fast)
        N = self.N = int(cell["n_comp"])
        states = np.asarray(states, np.float64)
        if states.ndim == 2:
            states = states[None]
        B = self.B = states.shape[0]
        if states.shape[1:] != (N, 18):
            raise ValueError("states must be (B, %d, 18)" % N)

        def per(v):
            return np.full(B, float(v)) if np.ndim(v) == 0 else np.asarray(v, np.float64).copy()

        self.f1, self.f2, self.ef, self.ii, self.t0 = per(f1), per(f2), per(E_field), per(i_inject), per(t_start)
        for a in (self.f1, self.f2, self.ef, self.ii, self.t0):
            if a.shape != (B,):
                raise ValueError("per-simulation arrays must have B entries")
        self.T, self.spike_cap, self.inject_comp = int(threads), int(spike_cap), int(inject_comp)
        self.mon_thresh = float(mon_thresh)
        plan = self.plan = tree_plan(cell["parent"])
        pos = cell["x_pos"] if orientation == "parallel" else cell["y_pos"]
        zn = np.asarray(cell["zn"], np.int64)
        self.NZ = len(zn)
        mi = np.asarray(mon_idx, np.int64).reshape(-1)
        self.NMON = len(mi)
        self.kernel = _kernel_for(N, self.T, self.NZ, plan["n_levels"], self.NMON, self.spike_cap, maxreg,
                                  self.fast)
        f64, i64 = np.float64, np.int64
        self.c = [_dev(cell["area"], f64), _dev(cell["cm"], f64), _dev(np.asarray(cell["gbar"], f64).T, f64),
                  _dev(cell["E_pas"], f64), _dev(cell["ca_gamma"], f64), _dev(cell["ca_tau"], f64),
                  _dev(cell["mode"], i64), _dev(pos, f64),
                  _dev(cell["parent"], i64), _dev(cell["axial_g"], f64), _dev(plan["ch_ptr"], i64),
                  _dev(plan["ch_idx"] if len(plan["ch_idx"]) else [0], i64),
                  _dev(zn if self.NZ else [0], i64), _dev(cell["zptr"], i64),
                  _dev(cell["zidx"] if len(cell["zidx"]) else [0], i64),
                  _dev(cell["zw"] if len(cell["zw"]) else [0.0], f64),
                  _dev(plan["chain_nodes"], i64), _dev(plan["chain_ptr"], i64), _dev(plan["lev_ptr"], i64),
                  _dev(plan["lev_chains"], i64), _dev(mi if self.NMON else [0], i64)]
        self.p = [_dev(a, f64) for a in (self.f1, self.f2, self.ef, self.ii, self.t0)]
        self.E_Na, self.E_K, self.E_h = float(cell["E_Na"]), float(cell["E_K"]), float(cell["E_h"])
        self.d_st = _dev(states.transpose(0, 2, 1), f64)                 # (B, 18, N)
        self.w = [cuda.device_array((B, N), f64) for _ in range(4)]       # diag, rhs, vn, vext
        order = np.concatenate([np.flatnonzero(md == m_) for m_ in (0, 1, 2)])   # phase A's node order
        if sorted(order.tolist()) != list(range(N)):
            raise ValueError("gate modes must be 0, 1 or 2")
        self.w.append(_dev(order, i64))
        self.d_was = _dev(states[:, cpu.DETECT_COMP, 0] > cpu.V_THRESH, np.int8)
        self.d_tl = _dev(np.full(B, -1e30), f64)
        self.d_ns = _dev(np.zeros(B), i64)
        self.d_spk = cuda.device_array((self.spike_cap, B), f64)
        self.d_ovf = _dev(np.zeros(B), np.int8)
        nm = max(self.NMON, 1)
        mab = np.zeros((B, nm), np.int8)
        if self.NMON:
            mab[:] = states[:, mi, 0] > self.mon_thresh
        self.d_mab = _dev(mab, np.int8)
        self.d_mn = _dev(np.zeros((B, nm)), i64)
        self.k, self.gpu_s, self._nk = 0, 0.0, 50

    def advance(self, n_steps, target_launch_s=TARGET_LAUNCH_S, deadline=None, progress_s=0.0, label=""):
        """Run n_steps more steps (fewer if the wall-clock `deadline` (time.time()) passes); returns the steps run."""
        done, t0, tp = 0, time.time(), time.time()
        while done < n_steps:
            nk = int(min(self._nk, n_steps - done))
            ts = time.time()
            self.kernel[self.B, self.T](self.d_st, *self.w, *self.c, self.mon_thresh, *self.p,
                                        self.k, nk, self.dt, self.inject_comp, self.E_Na, self.E_K, self.E_h,
                                        cpu.DETECT_COMP, cpu.V_THRESH, cpu.REFRACTORY,
                                        self.d_was, self.d_tl, self.d_ns, self.d_spk, self.d_ovf, self.d_mab,
                                        self.d_mn)
            cuda.synchronize()
            el = time.time() - ts
            self.gpu_s += el
            self.k += nk
            done += nk
            if el > 0:
                self._nk = int(min(max(nk * target_launch_s / el, 20), 10 ** 7))
            if progress_s and time.time() - tp >= progress_s:
                tp = time.time()
                print("    GPU %s: %d of %d steps, %.0f s, %.3f ms/step" % (
                    label, done, n_steps, time.time() - t0, 1e3 * (time.time() - t0) / done), flush=True)
            if deadline is not None and time.time() >= deadline:
                break
        return done

    def get_state(self):
        """Everything needed to continue (host arrays; state as (B, N, 18))."""
        ns = self.d_ns.copy_to_host()
        m = int(min(ns.max() if self.B else 0, self.spike_cap))
        spk = self.d_spk[:m].copy_to_host() if m > 0 else np.zeros((0, self.B))
        return dict(k=np.int64(self.k), gpu_s=np.float64(self.gpu_s),
                    state=np.ascontiguousarray(self.d_st.copy_to_host().transpose(0, 2, 1)),
                    was_above=self.d_was.copy_to_host(), t_last=self.d_tl.copy_to_host(), n_spk=ns,
                    spikes=spk, overflow=self.d_ovf.copy_to_host(), mon_above=self.d_mab.copy_to_host(),
                    mon_n=self.d_mn.copy_to_host())

    def set_state(self, d):
        """Continue from get_state()'s dict (same cell, simulations and settings)."""
        st = np.asarray(d["state"], np.float64)
        if st.shape != (self.B, self.N, 18):
            raise ValueError("saved state has the wrong shape")
        self.k, self.gpu_s = int(d["k"]), float(d["gpu_s"])
        self.d_st.copy_to_device(np.ascontiguousarray(st.transpose(0, 2, 1)))
        self.d_was.copy_to_device(np.ascontiguousarray(d["was_above"], np.int8))
        self.d_tl.copy_to_device(np.ascontiguousarray(d["t_last"], np.float64))
        self.d_ns.copy_to_device(np.ascontiguousarray(d["n_spk"], np.int64))
        spk = np.ascontiguousarray(d["spikes"], np.float64)
        if spk.shape[0] > 0:
            self.d_spk[:spk.shape[0]].copy_to_device(spk)
        self.d_ovf.copy_to_device(np.ascontiguousarray(d["overflow"], np.int8))
        self.d_mab.copy_to_device(np.ascontiguousarray(d["mon_above"], np.int8))
        self.d_mn.copy_to_device(np.ascontiguousarray(d["mon_n"], np.int64))

    @staticmethod
    def spike_lists(d):
        """Per-simulation spike times (s) from a get_state() dict."""
        return [d["spikes"][:min(int(d["n_spk"][b]), d["spikes"].shape[0]), b].copy() for b in range(len(d["n_spk"]))]
