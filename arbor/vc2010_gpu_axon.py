#!/usr/bin/env python3
"""GPU (numba-CUDA, float64) kernel for the VC2010 network with Plan W axons (2026-11-30; plan W stage N2).

New module. It is the kernel of vc2010_gpu_burnin_stdp (capture off: per-cell clamp at soma(0.5), STDP on
the RS->RS NetCons, NEURON 8.2.7's fixed step as vc2010_gpu, spike exchange between launches) with these
changes, so that cells of thousands of nodes (the axons) fit:
  1. Layout: one block per (simulation, cell), THREADS threads; voltages (ST row V), vext (row X), every channel state
     (ST rows) and the matrix (DD, RR) live in global memory; threads stride over the cell's nodes in the order ORD
     (Blue Brain nodes, then VC2010 nodes, then zero-area nodes; the per-node arithmetic does not depend on it). The
     synapse states stay in shared memory (at most SMAX per cell).
  2. Tree solve: the cell's tree is cut into unbranched chains, grouped in levels (level 0: chains ending at a leaf;
     else 1 + the largest level of the chains starting at the last node's children). Elimination level by level (one
     thread per chain, barrier per level), back-substitution root level first. Every node receives its children's
     terms in decreasing index order and with the same expressions as NEURON's triang/bksub in the sequential kernel
     (pp = a_c / d_c; d_u -= pp b_c; rhs_u -= pp rhs_c; then rhs_i -= b_i rhs_parent; rhs_i /= d_i): the same
     operations as the sequential solve (kernel(T, seq=True) runs that one, for comparison).
  3. Blue Brain mechanisms on the axon nodes (nrn_mod, nocmodl's C code, x86_64/*.c, line for line):
     currents in NEURON's mechanism (registration) order pas, Ca_HVA, Ca_LVAst, Ca, Im, K_Pst, K_Tst, Nap_Et2, NaTa_t,
     SK_E2, SKv3_1, each as g = (i(v + 0.001) - i(v)) / 0.001; the Ca currents summed into ica in that order; states
     after the voltage update in the same order with nocmodl's cnexp formula (CaDynamics_E2 first: SK_E2 then reads
     the new cai); eca by the Nernst equation from the new cai (NEURON's ion_cur at the next step) where the ion
     style says so. Rate functions as the mod files: qt = 2.3^((celsius - 21)/10) computed on the host (the C
     library's pow, as NEURON); the 'v == x' nudges and the +10 mV shifts of K_Pst, K_Tst and Ca_LVAst; pow(x, 2) as
     x*x; pow(m, 4) and pow(x, 4.8) by the GPU's pow. States of a present mechanism are updated even if its gbar is 0
     (as NEURON); currents with gbar 0 are skipped (they add exactly 0).
  4. Two detectors per cell (threshold 0 mV, NetCon flag logic): the trigger site (CI[c, 2]; with axons the chosen
     axon terminal or node, else soma(1)) sends the cell's events (spike buffer SPT, exchanged as before); soma(1)
     (CI[c, 4]) gives the cell's spikes (buffer SST) and the STDP post spike (potentiation). Monitors: spike counts at
     listed nodes (MONN, per cell MONP).
With a spec without axons (spec_NET) trigger = soma(1) and the arithmetic is that of vc2010_gpu_burnin_stdp
(check_gpu_axon.py regress): spikes, synapse and NetCon states, STDP weights and traces and event queues
equal; voltages and channel states equal to rounding, not bit for bit, because the compiler (NVVM/ptxas) fuses
multiply-adds (FMA) in different places in the two kernels (2026-11-30: at step 33 of the test one axial sum at
dend[0](0.5) of the RS cells differs by one rounding; a CPU replication of that step equals the old kernel, and the new
kernel's value is the fused product; NVVM -fma=0 did not change it). Not bitwise equal to NEURON either (the GPU's
exp/sin/log/pow); compared with the NEURON references by spike times.
Use the GPU venv: NUMBA_CACHE_DIR=<temp> PYTHONDONTWRITEBYTECODE=1 python ...
"""
import json
import math

import numpy as np
from numba import cuda, float64

import os
import sys
_NETWORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'network')
if os.path.isdir(_NETWORK) and _NETWORK not in sys.path:   # repository layout
    sys.path.append(_NETWORK)
import vc2010_gpu as g0
from vc2010_gpu import (V, X, NA_M, NA_H, KV_N, KM_N, KCA_N, CA_M, CA_H, CAD_CA, CAI, ECA, AR_M, CAT_M,
                                   CAT_H, NV, P_A, P_B, P_CM, P_AREA, P_POSY, P_POSX, P_GPAS, P_EPAS, P_GNA,
                                   P_VSHNA, P_GKV, P_GKM, P_GKCA, P_GCA, P_GAR, P_GCAT, P_ENA, P_EK, P_CAO,
                                   I_PARENT, I_ZERO, I_CAD, I_ECAN, G_TNA, G_TKV, G_TKM, G_TKCA, G_TCA, G_RAKCA,
                                   G_RBKCA, G_CAIX, G_VSHCA, G_DEPTH, G_TAUR, G_CAINF, G_EREVAR, G_FARADAY, G_KTF,
                                   G_TMIN, G_MFAC, TABLES, S_AMP, S_F1, S_F2, S_AXIS, S_TON, S_ICDEL, S_ICDUR, NSP,
                                   NP_COLS, SMAX, SPIKE_EPS, BIG, _tab, _cnexp, _csr)
import vc2010_gpu_burnin_stdp as gb

# ---- Blue Brain state rows of ST (after the 15 rows of vc2010_gpu; cai and eca use rows CAI and ECA)
(NTA_M, NTA_H, NAP_M, NAP_H, KP_M, KP_H, KT_M, KT_H, SKV_M, CH_M, CH_H, CL_M, CL_H, CB_M, CB_H, SK_Z,
 IM_M) = range(NV, NV + 17)
NVA = NV + 17
BB_STATES = {('NaTa_t', 'm'): NTA_M, ('NaTa_t', 'h'): NTA_H, ('Nap_Et2', 'm'): NAP_M, ('Nap_Et2', 'h'): NAP_H,
             ('K_Pst', 'm'): KP_M, ('K_Pst', 'h'): KP_H, ('K_Tst', 'm'): KT_M, ('K_Tst', 'h'): KT_H,
             ('SKv3_1', 'm'): SKV_M, ('Ca_HVA', 'm'): CH_M, ('Ca_HVA', 'h'): CH_H, ('Ca_LVAst', 'm'): CL_M,
             ('Ca_LVAst', 'h'): CL_H, ('Ca', 'm'): CB_M, ('Ca', 'h'): CB_H, ('SK_E2', 'z'): SK_Z, ('Im', 'm'): IM_M}
# ---- Blue Brain parameter columns of BP[node, col]; bit k of BP[:, B_HAS] = mechanism k present
BB_MECHS = ('NaTa_t', 'Nap_Et2', 'K_Pst', 'K_Tst', 'SKv3_1', 'Ca_HVA', 'Ca_LVAst', 'Ca', 'SK_E2', 'Im',
            'CaDynamics_E2')
BB_GBAR = ('gNaTa_tbar', 'gNap_Et2bar', 'gK_Pstbar', 'gK_Tstbar', 'gSKv3_1bar', 'gCa_HVAbar', 'gCa_LVAstbar',
           'gCabar', 'gSK_E2bar', 'gImbar')
(B_GNTA, B_GNAP, B_GKP, B_GKT, B_GSKV, B_GCH, B_GCL, B_GCB, B_GSK, B_GIM, B_GAMMA, B_DECAY, B_DEPTH, B_MINCAI,
 B_HAS) = range(15)
NBP = 15
(H_NTA, H_NAP, H_KP, H_KT, H_SKV, H_CH, H_CL, H_CB, H_SK, H_IM, H_CAD) = (1 << k for k in range(11))
BB_UNSUPPORTED = ('NaTs2_t', 'Ih', 'KdShu2007', 'StochKv')
# ---- BG: Blue Brain globals
BG_QT, BG_ZTAU, BG_FARADAY, BG_KTF = range(4)
FARADAY_NOCMODL = float.fromhex('0x1.78e555060882cp+16')    # CaDynamics_E2.c: _nrnunit_FARADAY[0] (96485.3321233100141)
I_BB = 4                     # NI column: 1 = a Blue Brain node (any Blue Brain mechanism)
# ---- CI columns
C_START, C_END, C_TRIG, C_CLAMP, C_SOMA, C_LEV, C_NLEV, C_NNZ = range(8)
THREADS = 128
SHM = False                  # default of Batch(shm=...): the matrix in shared memory (set after its tests)
IC_DUR = gb.IC_DUR
SITES = ('median', 'first', 'far')


# ------------------------------------------------------------------ Blue Brain rate functions (nocmodl's C, x86_64/)
@cuda.jit(device=True, inline=True)
def _nata(v, qt):
    if v == -38.0:
        v = v + 0.0001
    ma = (0.182 * (v - -38.0)) / (1.0 - (math.exp(-(v - -38.0) / 6.0)))
    mb = (0.124 * (-v - 38.0)) / (1.0 - (math.exp(-(-v - 38.0) / 6.0)))
    mtau = (1.0 / (ma + mb)) / qt
    minf = ma / (ma + mb)
    if v == -66.0:
        v = v + 0.0001
    ha = (-0.015 * (v - -66.0)) / (1.0 - (math.exp((v - -66.0) / 6.0)))
    hb = (-0.015 * (-v - 66.0)) / (1.0 - (math.exp((-v - 66.0) / 6.0)))
    htau = (1.0 / (ha + hb)) / qt
    hinf = ha / (ha + hb)
    return minf, mtau, hinf, htau


@cuda.jit(device=True, inline=True)
def _nap(v, qt):
    minf = 1.0 / (1.0 + math.exp((v - -52.6) / -4.6))
    if v == -38.0:
        v = v + 0.0001
    ma = (0.182 * (v - -38.0)) / (1.0 - (math.exp(-(v - -38.0) / 6.0)))
    mb = (0.124 * (-v - 38.0)) / (1.0 - (math.exp(-(-v - 38.0) / 6.0)))
    mtau = 6.0 * (1.0 / (ma + mb)) / qt
    if v == -17.0:
        v = v + 0.0001
    if v == -64.4:
        v = v + 0.0001
    hinf = 1.0 / (1.0 + math.exp((v - -48.8) / 10.0))
    ha = -2.88e-6 * (v + 17.0) / (1.0 - math.exp((v + 17.0) / 4.63))
    hb = 6.94e-6 * (v + 64.4) / (1.0 - math.exp(-(v + 64.4) / 2.63))
    htau = (1.0 / (ha + hb)) / qt
    return minf, mtau, hinf, htau


@cuda.jit(device=True, inline=True)
def _kpst(v, qt):
    v = v + 10.0
    minf = (1.0 / (1.0 + math.exp(-(v + 1.0) / 12.0)))
    if v < -50.0:
        mtau = (1.25 + 175.03 * math.exp(-v * -0.026)) / qt
    else:
        mtau = ((1.25 + 13.0 * math.exp(-v * 0.026))) / qt
    hinf = 1.0 / (1.0 + math.exp(-(v + 54.0) / -11.0))
    x = ((v + 75.0) / 48.0)
    htau = (360.0 + (1010.0 + 24.0 * (v + 55.0)) * math.exp(-(x * x))) / qt
    return minf, mtau, hinf, htau


@cuda.jit(device=True, inline=True)
def _ktst(v, qt):
    v = v + 10.0
    minf = 1.0 / (1.0 + math.exp(-(v + 0.0) / 19.0))
    x = ((v + 71.0) / 59.0)
    mtau = (0.34 + 0.92 * math.exp(-(x * x))) / qt
    hinf = 1.0 / (1.0 + math.exp(-(v + 66.0) / -10.0))
    y = ((v + 73.0) / 23.0)
    htau = (8.0 + 49.0 * math.exp(-(y * y))) / qt
    return minf, mtau, hinf, htau


@cuda.jit(device=True, inline=True)
def _skv3(v):
    minf = 1.0 / (1.0 + math.exp(((v - (18.700)) / (-9.700))))
    mtau = 0.2 * 20.000 / (1.0 + math.exp(((v - (-46.560)) / (-44.140))))
    return minf, mtau


@cuda.jit(device=True, inline=True)
def _cahva(v):                       # Ca_HVA.c and Ca.c (the same rates)
    if v == -27.0:
        v = v + 0.0001
    ma = (0.055 * (-27.0 - v)) / (math.exp((-27.0 - v) / 3.8) - 1.0)
    mb = (0.94 * math.exp((-75.0 - v) / 17.0))
    minf = ma / (ma + mb)
    mtau = 1.0 / (ma + mb)
    ha = (0.000457 * math.exp((-13.0 - v) / 50.0))
    hb = (0.0065 / (math.exp((-v - 15.0) / 28.0) + 1.0))
    hinf = ha / (ha + hb)
    htau = 1.0 / (ha + hb)
    return minf, mtau, hinf, htau


@cuda.jit(device=True, inline=True)
def _calva(v, qt):
    v = v + 10.0
    minf = 1.0000 / (1.0 + math.exp((v - -30.000) / -6.0))
    mtau = (5.0000 + 20.0000 / (1.0 + math.exp((v - -25.000) / 5.0))) / qt
    hinf = 1.0000 / (1.0 + math.exp((v - -80.000) / 6.4))
    htau = (20.0000 + 50.0000 / (1.0 + math.exp((v - -40.000) / 7.0))) / qt
    return minf, mtau, hinf, htau


@cuda.jit(device=True, inline=True)
def _im(v, qt):
    ma = 3.3e-3 * math.exp(2.5 * 0.04 * (v - -35.0))
    mb = 3.3e-3 * math.exp(-2.5 * 0.04 * (v - -35.0))
    minf = ma / (ma + mb)
    mtau = (1.0 / (ma + mb)) / qt
    return minf, mtau


@cuda.jit(device=True, inline=True)
def _sk_zinf(ca):
    if ca < 1e-7:
        ca = ca + 1e-07
    return 1.0 / (1.0 + math.pow((0.00043 / ca), 4.8))


@cuda.jit(device=True, inline=True)
def _cadyn(cai, ica, gamma, decay, depth, minca, faraday, dt):
    return cai + (1. - math.exp(dt * ((-(1.0)) / decay))) * (
        (-((-(10000.0)) * (((ica) * (gamma)) / (2.0 * faraday * depth)) - ((-minca)) / decay)) / ((-(1.0)) / decay)
        - cai)


@cuda.jit(device=True, inline=True)
def _cur(g, v, vh, e, rhs, d):
    """One mechanism's (g, rhs, d) terms: il = g (v - e); rhs -= il; d += (g (vh - e) - il) / 0.001."""
    il = g * (v - e)
    return il, rhs - il, d + (g * (vh - e) - il) / .001


# ------------------------------------------------------------------ kernel
def _make_kernel(NTH, SEQ=False, STOP2=False, SHM=False):
    """SEQ=True: the tree solve of the sequential kernel (thread 0, nodes in index order; diagnostics).
    STOP2=True: return after the matrix assembly of the first step (DD, RR = assembled matrix; diagnostics; global
    arrays only). SHM=True: the cell's diagonal and right-hand side in dynamic shared memory (2 nmax doubles per block)
    instead of the global arrays DD, RR (B*N each): the same arithmetic, faster dependent access in the tree solve."""
    @cuda.jit
    def kernel(nsteps, dt, step0, NP, NI, BP, XWP, XWI, XWW, CHP, CHI, NSP_, NSI, NGP, NGI, CI, CSP, INP, INI, SYNP,
               SYNK, GFP, SDEC, NCW, NCD, NCS, NCPRE, TNA, TKV, TKM, TCA, TAR, TCAT, GL, BG, ORD, CHN, CHNP, LEVP,
               LEVC, MONN, MONP, SP, ICA, T, ST, DD, RR, IC, SS, NS, EEX, EIP, EII, EAP, EAM, EWX, EW, EPRE, EPOST,
               stdp, edec, FLAG, SPN, SPT, SNAP0, SNAP1, QT, QK, QH, QN, ERR, SFLAG, SSN, SST, MFLAG, MCNT, nmax):
        C = CI.shape[0]
        b = cuda.blockIdx.x // C
        c = cuda.blockIdx.x - b * C
        tid = cuda.threadIdx.x
        i0 = CI[c, C_START]
        nn = CI[c, C_END] - i0
        nnz = CI[c, C_NNZ]
        lev0 = CI[c, C_LEV]
        nlev = CI[c, C_NLEV]
        s0 = CSP[c]
        ns = CSP[c + 1] - s0
        Q = QT.shape[2]
        MAXS = SPT.shape[2]
        MAXSS = SST.shape[2]
        sSA = cuda.shared.array(SMAX, float64)
        sSB = cuda.shared.array(SMAX, float64)
        sh = cuda.shared.array(3, float64)
        cfac = .001 * (1. / dt)
        amp = SP[b, S_AMP]
        f1 = SP[b, S_F1]
        f2 = SP[b, S_F2]
        ton = SP[b, S_TON]
        axis = SP[b, S_AXIS]
        ic_del = SP[b, S_ICDEL]
        ic_end = SP[b, S_ICDEL] + SP[b, S_ICDUR]
        clamp = CI[c, C_CLAMP]
        ic_amp = ICA[b, c]
        trig = CI[c, C_TRIG]
        sdet = CI[c, C_SOMA]
        qt = BG[BG_QT]
        ztau = BG[BG_ZTAU]
        far_ = BG[BG_FARADAY]
        if SHM:                                        # the cell's matrix in dynamic shared memory: D at 0, rhs at nmax
            Da = cuda.shared.array(0, float64)
            Ra = Da
            db = -i0
            rb = nmax - i0
        else:                                          # global DD, RR: (B * N,), simulation b at b * N
            Da = DD
            Ra = RR
            db = b * NP.shape[0]
            rb = b * NP.shape[0]
        if tid < ns:
            sSA[tid] = SS[b, 0, s0 + tid]
            sSB[tid] = SS[b, 1, s0 + tid]
        flag = 0
        spn = 0
        sflag = 0
        ssn = 0
        qh = 0
        qn = 0
        if tid == 0:
            sh[0] = T[b, c]
            flag = FLAG[b, c]
            spn = SPN[b, c]
            sflag = SFLAG[b, c]
            ssn = SSN[b, c]
            # event queue: drop delivered entries, insert the events of spikes from the previous launch
            qh = QH[b, c]
            qn = QN[b, c]
            w = 0
            for q in range(qh, qn):
                QT[b, c, w] = QT[b, c, q]
                QK[b, c, w] = QK[b, c, q]
                w += 1
            qn = w
            qh = 0
            for kk in range(INP[c], INP[c + 1]):
                k = INI[kk]
                p = NCPRE[k]
                for j in range(SNAP0[b, p], SNAP1[b, p]):
                    if j >= MAXS:
                        ERR[b] = 2
                        break
                    te = SPT[b, p, j] + NCD[k]
                    if qn >= Q:
                        ERR[b] = 1
                        break
                    q = qn
                    while q > 0 and QT[b, c, q - 1] > te:
                        QT[b, c, q] = QT[b, c, q - 1]
                        QK[b, c, q] = QK[b, c, q - 1]
                        q -= 1
                    QT[b, c, q] = te
                    QK[b, c, q] = k
                    qn += 1
            t = sh[0] + .5 * dt
            E = 0.0
            if t >= ton:
                s = 0.001 * (t - ton)
                E = 1.0 * (amp * math.sin(2.0 * math.pi * f1 * s) + amp * math.sin(2.0 * math.pi * f2 * s))
            sh[1] = t
            sh[2] = E
        cuda.syncthreads()
        for step in range(nsteps):
            # ---- 1. t += dt/2 (sh[1]), field (sh[2]): vext of the segment centres, then of the zero-area nodes
            t = sh[1]
            Ef = sh[2]
            m = tid
            while m < nnz:
                i = ORD[i0 + m]
                pos = NP[i, P_POSY] if axis == 0.0 else NP[i, P_POSX]
                ST[b, X, i] = -0.001 * pos * Ef
                m += NTH
            cuda.syncthreads()
            m = nnz + tid
            while m < nn:
                i = ORD[i0 + m]
                acc = 0.0
                for k in range(XWP[i], XWP[i + 1]):
                    acc += XWW[k] * ST[b, X, XWI[k]]
                ST[b, X, i] = acc
                m += NTH
            cuda.syncthreads()
            # ---- 2. currents and axial terms of each node
            m = tid
            while m < nn:
                i = ORD[i0 + m]
                v = ST[b, V, i]
                rhs = 0.0
                d = 0.0
                ica = 0.0
                if NI[i, I_ZERO] == 0:
                    vh = v + .001
                    g_pas = NP[i, P_GPAS]
                    e_pas = NP[i, P_EPAS]
                    il = g_pas * (v - e_pas)
                    rhs -= il
                    d += (g_pas * (vh - e_pas) - il) / .001
                    area = NP[i, P_AREA]
                    if NI[i, I_BB] == 0:
                        # ---- VC2010 node: vc2010_gpu_burnin_stdp, line for line
                        if i == clamp and ic_amp != 0.0:
                            if t < ic_end and t >= ic_del:
                                rhs += ic_amp * (1.e2 / area)
                        for k in range(NSP_[i], NSP_[i + 1]):
                            s_ = NSI[k]
                            if SYNK[s_] == 0:
                                gs = sSB[s_ - s0] - sSA[s_ - s0]
                                il = gs * (v - SYNP[s_, 2])
                                gg = (gs * (vh - SYNP[s_, 2]) - il) / .001
                                fac = 1.e2 / area
                                rhs -= il * fac
                                d += gg * fac
                        g_ar = NP[i, P_GAR]
                        if g_ar != 0.0:
                            m_ar = ST[b, AR_M, i]
                            il = g_ar * m_ar * (v - GL[G_EREVAR])
                            rhs -= il
                            d += (g_ar * m_ar * (vh - GL[G_EREVAR]) - il) / .001
                        g_ca = NP[i, P_GCA]
                        if g_ca != 0.0:               # (channels with gbar = 0 add exactly 0 and are skipped)
                            m_ca = ST[b, CA_M, i]
                            eca = ST[b, ECA, i]
                            g = GL[G_TCA] * g_ca * m_ca * m_ca * ST[b, CA_H, i]
                            ica = (1e-4) * g * (v - eca)
                            rhs -= ica
                            d += ((1e-4) * g * (vh - eca) - ica) / .001
                        g_cat = NP[i, P_GCAT]
                        if g_cat != 0.0:
                            m_cat = ST[b, CAT_M, i]
                            g = g_cat * m_cat * m_cat * ST[b, CAT_H, i]
                            il = g * (v - 125.0)
                            rhs -= il
                            d += (g * (vh - 125.0) - il) / .001
                        for k in range(NSP_[i], NSP_[i + 1]):
                            s_ = NSI[k]
                            if SYNK[s_] == 1:
                                gs = sSB[s_ - s0] - sSA[s_ - s0]
                                il = gs * (v - SYNP[s_, 2])
                                gg = (gs * (vh - SYNP[s_, 2]) - il) / .001
                                fac = 1.e2 / area
                                rhs -= il * fac
                                d += gg * fac
                        for k in range(NGP[i], NGP[i + 1]):
                            q_ = NGI[k]
                            ge = GFP[q_, 0] + 0.0
                            if ge < 0.0:
                                ge = 0.0
                            gi = GFP[q_, 1] + 0.0
                            if gi < 0.0:
                                gi = 0.0
                            il = ge * (v - GFP[q_, 2]) + gi * (v - GFP[q_, 3])
                            gg = (ge * (vh - GFP[q_, 2]) + gi * (vh - GFP[q_, 3]) - il) / .001
                            fac = 1.e2 / area
                            rhs -= il * fac
                            d += gg * fac
                        ek = NP[i, P_EK]
                        g_kca = NP[i, P_GKCA]
                        if g_kca != 0.0:
                            g = GL[G_TKCA] * g_kca * ST[b, KCA_N, i]
                            il = (1e-4) * g * (v - ek)
                            rhs -= il
                            d += ((1e-4) * g * (vh - ek) - il) / .001
                        g_km = NP[i, P_GKM]
                        if g_km != 0.0:
                            g = GL[G_TKM] * g_km * ST[b, KM_N, i]
                            il = (1e-4) * g * (v - ek)
                            rhs -= il
                            d += ((1e-4) * g * (vh - ek) - il) / .001
                        g_kv = NP[i, P_GKV]
                        if g_kv != 0.0:
                            g = GL[G_TKV] * g_kv * ST[b, KV_N, i]
                            il = (1e-4) * g * (v - ek)
                            rhs -= il
                            d += ((1e-4) * g * (vh - ek) - il) / .001
                        g_na = NP[i, P_GNA]
                        if g_na != 0.0:
                            m_na = ST[b, NA_M, i]
                            g = GL[G_TNA] * g_na * m_na * m_na * m_na * ST[b, NA_H, i]
                            il = (1e-4) * g * (v - NP[i, P_ENA])
                            rhs -= il
                            d += ((1e-4) * g * (vh - NP[i, P_ENA]) - il) / .001
                    else:
                        # ---- Blue Brain node (mechanism order of nrn_mod's mod_func.cpp)
                        ena = NP[i, P_ENA]
                        ek = NP[i, P_EK]
                        eca = ST[b, ECA, i]
                        gx = BP[i, B_GCH]
                        if gx != 0.0:
                            mm = ST[b, CH_M, i]
                            il, rhs, d = _cur(gx * mm * mm * ST[b, CH_H, i], v, vh, eca, rhs, d)
                            ica += il
                        gx = BP[i, B_GCL]
                        if gx != 0.0:
                            mm = ST[b, CL_M, i]
                            il, rhs, d = _cur(gx * mm * mm * ST[b, CL_H, i], v, vh, eca, rhs, d)
                            ica += il
                        gx = BP[i, B_GCB]
                        if gx != 0.0:
                            mm = ST[b, CB_M, i]
                            il, rhs, d = _cur(gx * mm * mm * ST[b, CB_H, i], v, vh, eca, rhs, d)
                            ica += il
                        gx = BP[i, B_GIM]
                        if gx != 0.0:
                            il, rhs, d = _cur(gx * ST[b, IM_M, i], v, vh, ek, rhs, d)
                        gx = BP[i, B_GKP]
                        if gx != 0.0:
                            mm = ST[b, KP_M, i]
                            il, rhs, d = _cur(gx * mm * mm * ST[b, KP_H, i], v, vh, ek, rhs, d)
                        gx = BP[i, B_GKT]
                        if gx != 0.0:
                            il, rhs, d = _cur(gx * (math.pow(ST[b, KT_M, i], 4.0)) * ST[b, KT_H, i], v, vh, ek,
                                              rhs, d)
                        gx = BP[i, B_GNAP]
                        if gx != 0.0:
                            mm = ST[b, NAP_M, i]
                            il, rhs, d = _cur(gx * mm * mm * mm * ST[b, NAP_H, i], v, vh, ena, rhs, d)
                        gx = BP[i, B_GNTA]
                        if gx != 0.0:
                            mm = ST[b, NTA_M, i]
                            il, rhs, d = _cur(gx * mm * mm * mm * ST[b, NTA_H, i], v, vh, ena, rhs, d)
                        gx = BP[i, B_GSK]
                        if gx != 0.0:
                            il, rhs, d = _cur(gx * ST[b, SK_Z, i], v, vh, ek, rhs, d)
                        gx = BP[i, B_GSKV]
                        if gx != 0.0:
                            il, rhs, d = _cur(gx * ST[b, SKV_M, i], v, vh, ek, rhs, d)
                    d += cfac * NP[i, P_CM]
                p = NI[i, I_PARENT]
                vi = v + ST[b, X, i]
                if p >= 0:
                    dv = (ST[b, V, p] + ST[b, X, p]) - vi
                    rhs -= NP[i, P_B] * dv
                    d -= NP[i, P_B]
                for k in range(CHP[i], CHP[i + 1]):
                    ch = CHI[k]
                    dv = vi - (ST[b, V, ch] + ST[b, X, ch])
                    rhs += NP[ch, P_A] * dv
                    d -= NP[ch, P_A]
                Da[db + i] = d
                Ra[rb + i] = rhs
                IC[b, i] = ica
                m += NTH
            cuda.syncthreads()
            # ---- 3. tree solve: elimination by chain level, then back-substitution
            if STOP2:
                return
            if SEQ:
                if tid == 0:
                    for li in range(nn - 1, 0, -1):
                        i = i0 + li
                        p = NI[i, I_PARENT]
                        pp = NP[i, P_A] / Da[db + i]
                        Da[db + p] -= pp * NP[i, P_B]
                        Ra[rb + p] -= pp * Ra[rb + i]
                    Ra[rb + i0] /= Da[db + i0]
                    for li in range(1, nn):
                        i = i0 + li
                        Ra[rb + i] -= NP[i, P_B] * Ra[rb + NI[i, I_PARENT]]
                        Ra[rb + i] /= Da[db + i]
                nlev = 0
                cuda.syncthreads()
            for L in range(nlev):
                m = LEVP[lev0 + L] + tid
                while m < LEVP[lev0 + L + 1]:
                    chn = LEVC[m]
                    a0 = CHNP[chn]
                    a1 = CHNP[chn + 1]
                    u = CHN[a1 - 1]
                    du = Da[db + u]
                    ru = Ra[rb + u]
                    for k in range(CHP[u + 1] - 1, CHP[u] - 1, -1):
                        cc = CHI[k]
                        pp = NP[cc, P_A] / Da[db + cc]
                        du -= pp * NP[cc, P_B]
                        ru -= pp * Ra[rb + cc]
                    Da[db + u] = du
                    Ra[rb + u] = ru
                    for kq in range(a1 - 2, a0 - 1, -1):
                        cc = u
                        u = CHN[kq]
                        pp = NP[cc, P_A] / du
                        du = Da[db + u] - pp * NP[cc, P_B]
                        ru = Ra[rb + u] - pp * ru
                        Da[db + u] = du
                        Ra[rb + u] = ru
                    m += NTH
                cuda.syncthreads()
            for L in range(nlev - 1, -1, -1):
                m = LEVP[lev0 + L] + tid
                while m < LEVP[lev0 + L + 1]:
                    chn = LEVC[m]
                    a0 = CHNP[chn]
                    a1 = CHNP[chn + 1]
                    u = CHN[a0]
                    p = NI[u, I_PARENT]
                    if p >= 0:
                        ru = Ra[rb + u] - NP[u, P_B] * Ra[rb + p]
                        ru = ru / Da[db + u]
                    else:
                        ru = Ra[rb + u] / Da[db + u]
                    Ra[rb + u] = ru
                    for kq in range(a0 + 1, a1):
                        u = CHN[kq]
                        rr = Ra[rb + u] - NP[u, P_B] * ru
                        ru = rr / Da[db + u]
                        Ra[rb + u] = ru
                    m += NTH
                cuda.syncthreads()
            # ---- 4. t += dt/2, v += dv, states with the new v
            tn = t + .5 * dt
            m = tid
            while m < nn:
                i = ORD[i0 + m]
                v = ST[b, V, i] + Ra[rb + i]
                ST[b, V, i] = v
                if NI[i, I_ZERO] == 0:
                    if NI[i, I_BB] == 0:
                        # ---- VC2010 node: vc2010_gpu_burnin_stdp, line for line
                        if NP[i, P_GAR] != 0.0:
                            xi = GL[G_MFAC + 8] * (v - GL[G_TMIN + 8])
                            minf = _tab(TAR, 641.0, xi, 0)
                            mtau = _tab(TAR, 641.0, xi, 1)
                            m_ar = ST[b, AR_M, i]
                            ST[b, AR_M, i] = m_ar + dt * ((minf - m_ar) / mtau)
                        if NI[i, I_CAD] != 0:
                            ca_cad = ST[b, CAD_CA, i]
                            drive = -(10000.0) * IC[b, i] / (2.0 * GL[G_FARADAY] * GL[G_DEPTH])
                            if drive <= 0.:
                                drive = 0.
                            dca = drive + (GL[G_CAINF] - ca_cad) / GL[G_TAUR]
                            cai = ca_cad
                            ST[b, CAI, i] = cai
                            ST[b, CAD_CA, i] = ca_cad + dt * dca
                            if NI[i, I_ECAN] != 0:
                                ST[b, ECA, i] = GL[G_KTF] / 2.0 * math.log(NP[i, P_CAO] / cai)
                        if NP[i, P_GCA] != 0.0:
                            xi = GL[G_MFAC + 6] * ((v + GL[G_VSHCA]) - GL[G_TMIN + 6])
                            ST[b, CA_M, i] = _cnexp(ST[b, CA_M, i], _tab(TCA, 199.0, xi, 0), _tab(TCA, 199.0, xi, 2),
                                                    dt)
                            ST[b, CA_H, i] = _cnexp(ST[b, CA_H, i], _tab(TCA, 199.0, xi, 1), _tab(TCA, 199.0, xi, 3),
                                                    dt)
                        if NP[i, P_GCAT] != 0.0:
                            xi = GL[G_MFAC + 10] * (v - GL[G_TMIN + 10])
                            minf = _tab(TCAT, 641.0, xi, 0)
                            mtau = _tab(TCAT, 641.0, xi, 1)
                            hinf = _tab(TCAT, 641.0, xi, 2)
                            htau = _tab(TCAT, 641.0, xi, 3)
                            m0 = ST[b, CAT_M, i]
                            ST[b, CAT_M, i] = m0 + dt * ((minf - m0) / mtau)
                            h0 = ST[b, CAT_H, i]
                            ST[b, CAT_H, i] = h0 + dt * ((hinf - h0) / htau)
                        if NP[i, P_GKCA] != 0.0:
                            cai = ST[b, CAI, i]
                            if GL[G_CAIX] == 1.0:          # pow(cai, 1) == cai exactly
                                aa = GL[G_RAKCA] * cai
                            else:
                                aa = GL[G_RAKCA] * math.pow(cai, GL[G_CAIX])
                            bb = GL[G_RBKCA]
                            ST[b, KCA_N, i] = _cnexp(ST[b, KCA_N, i], aa / (aa + bb), 1.0 / GL[G_TKCA] / (aa + bb), dt)
                        if NP[i, P_GKM] != 0.0:
                            xi = GL[G_MFAC + 4] * (v - GL[G_TMIN + 4])
                            ST[b, KM_N, i] = _cnexp(ST[b, KM_N, i], _tab(TKM, 199.0, xi, 0), _tab(TKM, 199.0, xi, 1),
                                                    dt)
                        if NP[i, P_GKV] != 0.0:
                            xi = GL[G_MFAC + 2] * (v - GL[G_TMIN + 2])
                            ST[b, KV_N, i] = _cnexp(ST[b, KV_N, i], _tab(TKV, 199.0, xi, 0), _tab(TKV, 199.0, xi, 1),
                                                    dt)
                        if NP[i, P_GNA] != 0.0:
                            xi = GL[G_MFAC] * ((v + NP[i, P_VSHNA]) - GL[G_TMIN])
                            ST[b, NA_M, i] = _cnexp(ST[b, NA_M, i], _tab(TNA, 199.0, xi, 0), _tab(TNA, 199.0, xi, 2),
                                                    dt)
                            ST[b, NA_H, i] = _cnexp(ST[b, NA_H, i], _tab(TNA, 199.0, xi, 1), _tab(TNA, 199.0, xi, 3),
                                                    dt)
                    else:
                        # ---- Blue Brain node: nrn_state in registration order
                        has = int(BP[i, B_HAS])
                        if has & H_CAD:
                            cai = _cadyn(ST[b, CAI, i], IC[b, i], BP[i, B_GAMMA], BP[i, B_DECAY], BP[i, B_DEPTH],
                                         BP[i, B_MINCAI], far_, dt)
                            ST[b, CAI, i] = cai
                            if NI[i, I_ECAN] != 0:          # NEURON's ion_cur at the next step (nrn_nernst)
                                if cai <= 0.0:
                                    ST[b, ECA, i] = 1e6
                                else:
                                    ST[b, ECA, i] = GL[G_KTF] / 2.0 * math.log(NP[i, P_CAO] / cai)
                        if has & H_CH:
                            minf, mtau, hinf, htau = _cahva(v)
                            ST[b, CH_M, i] = _cnexp(ST[b, CH_M, i], minf, mtau, dt)
                            ST[b, CH_H, i] = _cnexp(ST[b, CH_H, i], hinf, htau, dt)
                        if has & H_CL:
                            minf, mtau, hinf, htau = _calva(v, qt)
                            ST[b, CL_M, i] = _cnexp(ST[b, CL_M, i], minf, mtau, dt)
                            ST[b, CL_H, i] = _cnexp(ST[b, CL_H, i], hinf, htau, dt)
                        if has & H_CB:
                            minf, mtau, hinf, htau = _cahva(v)
                            ST[b, CB_M, i] = _cnexp(ST[b, CB_M, i], minf, mtau, dt)
                            ST[b, CB_H, i] = _cnexp(ST[b, CB_H, i], hinf, htau, dt)
                        if has & H_IM:
                            minf, mtau = _im(v, qt)
                            ST[b, IM_M, i] = _cnexp(ST[b, IM_M, i], minf, mtau, dt)
                        if has & H_KP:
                            minf, mtau, hinf, htau = _kpst(v, qt)
                            ST[b, KP_M, i] = _cnexp(ST[b, KP_M, i], minf, mtau, dt)
                            ST[b, KP_H, i] = _cnexp(ST[b, KP_H, i], hinf, htau, dt)
                        if has & H_KT:
                            minf, mtau, hinf, htau = _ktst(v, qt)
                            ST[b, KT_M, i] = _cnexp(ST[b, KT_M, i], minf, mtau, dt)
                            ST[b, KT_H, i] = _cnexp(ST[b, KT_H, i], hinf, htau, dt)
                        if has & H_NAP:
                            minf, mtau, hinf, htau = _nap(v, qt)
                            ST[b, NAP_M, i] = _cnexp(ST[b, NAP_M, i], minf, mtau, dt)
                            ST[b, NAP_H, i] = _cnexp(ST[b, NAP_H, i], hinf, htau, dt)
                        if has & H_NTA:
                            minf, mtau, hinf, htau = _nata(v, qt)
                            ST[b, NTA_M, i] = _cnexp(ST[b, NTA_M, i], minf, mtau, dt)
                            ST[b, NTA_H, i] = _cnexp(ST[b, NTA_H, i], hinf, htau, dt)
                        if has & H_SK:
                            ST[b, SK_Z, i] = _cnexp(ST[b, SK_Z, i], _sk_zinf(ST[b, CAI, i]), ztau, dt)
                        if has & H_SKV:
                            minf, mtau = _skv3(v)
                            ST[b, SKV_M, i] = _cnexp(ST[b, SKV_M, i], minf, mtau, dt)
                m += NTH
            if tid < ns:
                s_ = s0 + tid
                sSA[tid] = sSA[tid] + (1. - SDEC[s_, 0]) * (-sSA[tid])
                sSB[tid] = sSB[tid] + (1. - SDEC[s_, 1]) * (-sSB[tid])
            if tid == NTH - 1:
                t2 = tn + .5 * dt
                E2 = 0.0
                if t2 >= ton:
                    s = 0.001 * (t2 - ton)
                    E2 = 1.0 * (amp * math.sin(2.0 * math.pi * f1 * s) + amp * math.sin(2.0 * math.pi * f2 * s))
                sh[1] = t2
                sh[2] = E2
            cuda.syncthreads()
            # ---- 5. detectors, STDP and event delivery (thread 0)
            if tid == 0:
                sh[0] = tn
                if ST[b, V, trig] > 0.0:                    # trigger site: the cell's events
                    if flag == 0:
                        flag = 1
                        if spn < MAXS:
                            SPT[b, c, spn] = tn + SPIKE_EPS
                        spn += 1
                else:
                    flag = 0
                if ST[b, V, sdet] > 0.0:                    # soma(1): the cell's spikes, the STDP post spike
                    if sflag == 0:
                        sflag = 1
                        if ssn < MAXSS:
                            SST[b, c, ssn] = tn + SPIKE_EPS
                        ssn += 1
                        if stdp != 0 and EIP[c + 1] > EIP[c]:      # STDP potentiation at this spike
                            EPOST[b, c] += 1.0
                            for jx in range(EIP[c], EIP[c + 1]):
                                ex = EII[jx]
                                wx = EW[b, ex] + EAP[ex] * EPRE[b, ex]
                                if wx > EWX[ex]:
                                    wx = EWX[ex]
                                EW[b, ex] = wx
                else:
                    sflag = 0
                for mo in range(MONP[c], MONP[c + 1]):
                    if ST[b, V, MONN[mo]] > 0.0:
                        if MFLAG[b, mo] == 0:
                            MFLAG[b, mo] = 1
                            MCNT[b, mo] += 1
                    else:
                        MFLAG[b, mo] = 0
                if stdp != 0 and EIP[c + 1] > EIP[c]:              # the traces decay once per step
                    EPOST[b, c] *= edec
                    for jx in range(EIP[c], EIP[c + 1]):
                        EPRE[b, EII[jx]] *= edec
                tm = tn + .5 * dt
                while qh < qn:
                    te = QT[b, c, qh]
                    if te > tm:
                        break
                    k = QK[b, c, qh]
                    s_ = NCS[k]
                    ex = EEX[k]
                    if ex >= 0:                                    # RS->RS: this simulation's weight
                        am = EW[b, ex] * SYNP[s_, 3]
                    else:
                        am = NCW[k] * SYNP[s_, 3]
                    if SYNK[s_] == 1:
                        dts = te - NS[b, 3, k]
                        F = 1.0 + (NS[b, 0, k] - 1.0) * math.exp(-dts / SYNP[s_, 5])
                        D1 = 1.0 - (1.0 - NS[b, 1, k]) * math.exp(-dts / SYNP[s_, 7])
                        D2 = 1.0 - (1.0 - NS[b, 2, k]) * math.exp(-dts / SYNP[s_, 9])
                        am = am * F * D1 * D2
                        NS[b, 0, k] = F + SYNP[s_, 4]
                        NS[b, 1, k] = D1 * SYNP[s_, 6]
                        NS[b, 2, k] = D2 * SYNP[s_, 8]
                        NS[b, 3, k] = te
                    sSA[s_ - s0] += am
                    sSB[s_ - s0] += am
                    if stdp != 0 and ex >= 0:                      # STDP depression after the conductance
                        EPRE[b, ex] += 1.0
                        wx = EW[b, ex] - EAM[ex] * EPOST[b, c]
                        if wx < 0.0:
                            wx = 0.0
                        EW[b, ex] = wx
                    qh += 1
            cuda.syncthreads()
        # ---- store
        if tid < ns:
            SS[b, 0, s0 + tid] = sSA[tid]
            SS[b, 1, s0 + tid] = sSB[tid]
        if tid == 0:
            T[b, c] = sh[0]
            FLAG[b, c] = flag
            SPN[b, c] = spn
            SFLAG[b, c] = sflag
            SSN[b, c] = ssn
            QH[b, c] = qh
            QN[b, c] = qn

    return kernel


_KERNELS = {}


def kernel(T, seq=False, stop2=False, shm=False):
    if (T, seq, stop2, shm) not in _KERNELS:
        _KERNELS[T, seq, stop2, shm] = _make_kernel(T, seq, stop2, shm)
    return _KERNELS[T, seq, stop2, shm]


# ------------------------------------------------------------------ spec
def tree_plan(parent, start, end):
    """Unbranched chains of one cell (nodes start..end-1, parents first) and their levels (module docstring 2)."""
    n = end - start
    par = np.asarray(parent[start:end], np.int64) - start
    if par[0] >= 0 or np.any(par[1:] < 0) or np.any(par[1:] >= np.arange(1, n)):
        raise ValueError('cell %d..%d: node 0 must be the root and every parent must precede its child' % (start, end))
    kids = [[] for _ in range(n)]
    for j in range(1, n):
        kids[par[j]].append(j)
    heads = [0] + [j for j in range(1, n) if len(kids[par[j]]) >= 2]
    chains, chain_of = [], {}
    for hd in heads:
        ch, u = [hd], hd
        while len(kids[u]) == 1:
            u = kids[u][0]
            ch.append(u)
        chain_of[hd] = len(chains)
        chains.append(ch)
    if sorted(x for ch in chains for x in ch) != list(range(n)):
        raise RuntimeError('chains do not cover every node once')
    level = [0] * len(chains)
    for ci in sorted(range(len(chains)), key=lambda q: -chains[q][0]):
        tail = chains[ci][-1]
        level[ci] = 0 if not kids[tail] else 1 + max(level[chain_of[q]] for q in kids[tail])
    nlev = max(level) + 1
    order = sorted(range(len(chains)), key=lambda q: (level[q], chains[q][0]))
    lev_ptr = np.zeros(nlev + 1, np.int64)
    for q in order:
        lev_ptr[level[q] + 1] += 1
    return dict(chains=[[x + start for x in ch] for ch in chains], order=order, lev_ptr=np.cumsum(lev_ptr),
                n_levels=int(nlev), longest_chain=int(max(len(ch) for ch in chains)),
                barrier_path=int(sum(max(len(chains[q]) for q in order[lev_ptr.cumsum()[L]:lev_ptr.cumsum()[L + 1]])
                                     for L in range(nlev))))


def load_spec(path, site='median', monitors='sites', ztau=None):
    """vc2010_gpu.load_spec without the node limit, plus the Blue Brain arrays, the per-cell tree plans,
    the node order, the trigger site (spec with axons: 'median', 'first' or 'far'; without: soma(1)) and the monitors
    ('sites': the three trigger sites of every cell with axons; a list of node lists per cell; None: none).
    ztau: SK_E2's GLOBAL zTau (ms) for a spec that does not store it (the S1 single-cell specs; NEURON's value with
    nrn_mod is 1.0, stored by netax_export_2026_11_30 in spec_NETAX)."""
    d = dict(np.load(path, allow_pickle=False))
    G = json.loads(str(d['globals_json']))
    N = len(d['parent'])
    C = len(d['cell_start'])
    sp = dict(path=path, model=str(d['model']), N=N, C=C, G=G, raw=d, site=None)
    sp['NP'] = np.ascontiguousarray(np.stack([d[k] for k in NP_COLS], axis=1), dtype=np.float64)
    # ---- Blue Brain parameters
    BP = np.zeros((N, NBP))
    has = np.zeros(N, np.int64)
    present = [k[7:] for k in d if k.startswith('bb_has_')]
    bad = [m for m in present if m in BB_UNSUPPORTED or m not in BB_MECHS]
    if bad:
        raise ValueError('Blue Brain mechanisms not in this kernel: %s' % bad)
    for k, mname in enumerate(BB_MECHS):
        if 'bb_has_' + mname not in d:
            continue
        on = d['bb_has_' + mname].astype(bool)
        has[on] |= (1 << k)
        if k < 10:
            BP[on, k] = d['bb_%s__%s' % (mname, BB_GBAR[k])][on]
    if 'bb_has_CaDynamics_E2' in d:
        on = d['bb_has_CaDynamics_E2'].astype(bool)
        for col, var in ((B_GAMMA, 'gamma'), (B_DECAY, 'decay'), (B_DEPTH, 'depth'), (B_MINCAI, 'minCai')):
            BP[on, col] = d['bb_CaDynamics_E2__' + var][on]
    BP[:, B_HAS] = has
    bbn = has != 0
    vc_any = np.zeros(N, bool)
    for k in ('gbar_na', 'gbar_kv', 'gbar_km', 'gbar_kca', 'gbar_ca', 'gbar_ar', 'gbar_cat'):
        vc_any |= d[k] != 0
    vc_any |= d['has_cad'] != 0
    if np.any(bbn & vc_any):
        raise ValueError('a node has both VC2010 and Blue Brain mechanisms')
    if np.any(bbn & (d['zero'] != 0)):
        raise ValueError('a zero-area node has Blue Brain mechanisms')
    cadn = (has & (1 << 10)) != 0
    if np.any(((has & ((1 << 5) | (1 << 6) | (1 << 7) | (1 << 8))) != 0) & ~cadn):
        raise ValueError('Ca channels or SK_E2 without CaDynamics_E2 (cai would not be the CaDynamics_E2 state)')
    sp['BP'] = np.ascontiguousarray(BP)
    sp['NI'] = np.ascontiguousarray(np.stack([d['parent'], d['zero'], d['has_cad'], d['eca_nernst'],
                                              bbn.astype(np.int32)], axis=1), dtype=np.int32)
    celsius = float(d['celsius'])
    qt = 2.3 ** ((celsius - 21.0) / 10.0)          # host pow (C library), as nocmodl's pow(2.3, ...)
    if bbn.any():
        if G.get('FARADAY') != FARADAY_NOCMODL:
            raise ValueError('FARADAY %r differs from nocmodl\'s %r' % (G.get('FARADAY'), FARADAY_NOCMODL))
        if 'zTau_SK_E2' not in G and ztau is None:
            raise ValueError('spec without zTau_SK_E2: give ztau')
    zt = float(G['zTau_SK_E2']) if 'zTau_SK_E2' in G else float(ztau if ztau is not None else 1.0)
    sp['BG'] = np.array([qt, zt, FARADAY_NOCMODL, G['ktf']], np.float64)
    sp['XWP'], sp['XWI'], sp['XWW'] = d['xw_ptr'].astype(np.int32), d['xw_idx'].astype(np.int32), d['xw_w']
    child = np.where(d['parent'] >= 0)[0]
    sp['CHP'], o = _csr(N, d['parent'][child])
    sp['CHI'] = child[o].astype(np.int32) if len(child) else np.zeros(1, np.int32)
    cell_of = d['cell_of']
    # synapse instances grouped by cell (and node), NetCon targets remapped (vc2010_gpu.load_spec)
    S = len(d['syn_node'])
    if S:
        syn_cell = cell_of[d['syn_node']]
        order = np.lexsort((d['syn_node'], syn_cell))
        new = np.empty(S, np.int64)
        new[order] = np.arange(S)
        syn_node = d['syn_node'][order]
        sp['SYNP'] = np.ascontiguousarray(d['syn_par'][order], dtype=np.float64)
        sp['SYNK'] = d['syn_kind'][order].astype(np.int32)
        sp['CSP'], _ = _csr(C, syn_cell[order])
        sp['NSP'], o = _csr(N, syn_node)
        sp['NSI'] = o.astype(np.int32)
        if np.diff(sp['CSP']).max() > SMAX:
            raise ValueError('a cell has more than SMAX = %d synapse instances' % SMAX)
        nc_syn = new[d['nc_syn']].astype(np.int32)
    else:
        sp['SYNP'], sp['SYNK'] = np.ones((1, 10)), np.zeros(1, np.int32)
        sp['CSP'], sp['NSP'], sp['NSI'] = np.zeros(C + 1, np.int32), np.zeros(N + 1, np.int32), np.zeros(1, np.int32)
        nc_syn = np.zeros(0, np.int32)
    Gn = len(d['gf_node'])
    if Gn:
        sp['NGP'], o = _csr(N, d['gf_node'])
        sp['NGI'] = o.astype(np.int32)
        sp['GFP'] = np.ascontiguousarray(d['gf_par'], dtype=np.float64).reshape(-1, 4)
    else:
        sp['NGP'], sp['NGI'], sp['GFP'] = np.zeros(N + 1, np.int32), np.zeros(1, np.int32), np.zeros((1, 4))
    # ---- trigger site, soma(1) detector, node order, tree plans
    soma_det = d['soma_det_node'] if 'soma_det_node' in d else d['det_node']
    if 'trig_nodes' in d:
        sites = [str(x) for x in d['trig_sites']]
        trig = d['trig_nodes'][:, sites.index(site)]
        sp['site'] = site
    else:
        trig = d['det_node']
    CI = np.zeros((C, 8), np.int32)
    CI[:, C_START], CI[:, C_END], CI[:, C_TRIG] = d['cell_start'], d['cell_end'], trig
    CI[:, C_CLAMP], CI[:, C_SOMA] = d['soma_node'], soma_det
    ordr, chn, chnp, levp, levc = [], [], [0], [], []
    plans = []
    for c in range(C):
        a, e = int(d['cell_start'][c]), int(d['cell_end'][c])
        idx = np.arange(a, e)
        z = d['zero'][a:e] != 0
        grp = [idx[~z & bbn[a:e]], idx[~z & ~bbn[a:e]], idx[z]]
        ordr.extend(np.concatenate(grp).tolist())
        CI[c, C_NNZ] = len(grp[0]) + len(grp[1])
        pl = tree_plan(d['parent'], a, e)
        plans.append(dict(n_levels=pl['n_levels'], n_chains=len(pl['chains']), longest_chain=pl['longest_chain'],
                          barrier_path=pl['barrier_path']))
        base = len(chnp) - 1
        for ch in pl['chains']:
            chn.extend(ch)
            chnp.append(len(chn))
        CI[c, C_LEV] = len(levp)
        CI[c, C_NLEV] = pl['n_levels']
        levp.extend((pl['lev_ptr'][:-1] + len(levc)).tolist())
        levp.append(int(pl['lev_ptr'][-1]) + len(levc))
        levc.extend([base + q for q in pl['order']])
    sp['CI'] = CI
    sp['ORD'] = np.array(ordr, np.int32)
    sp['CHN'], sp['CHNP'] = np.array(chn, np.int32), np.array(chnp, np.int32)
    sp['LEVP'], sp['LEVC'] = np.array(levp, np.int32), np.array(levc, np.int32)
    sp['plans'] = plans
    # ---- monitors
    if monitors == 'sites':
        mons = [list(r) for r in d['trig_nodes']] if 'trig_nodes' in d else [[] for _ in range(C)]
    elif monitors is None:
        mons = [[] for _ in range(C)]
    else:
        mons = [list(r) for r in monitors]
    sp['MONP'] = np.concatenate([[0], np.cumsum([len(r) for r in mons])]).astype(np.int32)
    sp['MONN'] = np.array([x for r in mons for x in r] or [0], np.int32)
    sp['n_mon'] = int(sp['MONP'][-1])
    K = len(d['nc_pre'])
    sp['S'], sp['K'] = S, K
    if K:
        tgt = cell_of[syn_node[nc_syn]]
        sp['INP'], o = _csr(C, tgt)
        sp['INI'] = o.astype(np.int32)
        sp['NCW'], sp['NCD'] = d['nc_w'].astype(np.float64), d['nc_delay'].astype(np.float64)
        sp['NCS'], sp['NCPRE'] = nc_syn, d['nc_pre'].astype(np.int32)
        sp['min_delay'] = float(d['nc_delay'].min())
    else:
        sp['INP'], sp['INI'] = np.zeros(C + 1, np.int32), np.zeros(1, np.int32)
        sp['NCW'], sp['NCD'], sp['NCS'], sp['NCPRE'] = np.zeros(1), np.zeros(1), np.zeros(1, np.int32), \
            np.zeros(1, np.int32)
        sp['min_delay'] = None
    gl = [G[k] for k in g0.GL_KEYS]
    for t in TABLES:
        gl += [float(d['tmin_' + t]), float(d['mfac_' + t])]
    sp['GL'] = np.array(gl, np.float64)
    for t in TABLES:
        sp['TAB_' + t] = np.ascontiguousarray(d['tab_' + t], dtype=np.float64)
    st0 = np.zeros((NVA, N))
    st0[V] = d['v']
    for k, r in g0.STATE_ROWS.items():
        if k != 'v':
            st0[r] = d[k]
    for (mname, var), r in BB_STATES.items():
        key = 'bb_%s__%s' % (mname, var)
        if key in d:
            st0[r] = d[key]
    sp['ST0'] = st0
    sp['bb_nodes'] = int(bbn.sum())
    return sp


STATIC_KEYS = ('NP', 'NI', 'BP', 'XWP', 'XWI', 'XWW', 'CHP', 'CHI', 'NSP', 'NSI', 'NGP', 'NGI', 'CI', 'CSP', 'INP',
               'INI', 'SYNP', 'SYNK', 'GFP')
NC_KEYS = ('NCW', 'NCD', 'NCS', 'NCPRE')
PLAN_KEYS = ('ORD', 'CHN', 'CHNP', 'LEVP', 'LEVC', 'MONN', 'MONP')


class Batch:
    """B simulations of one spec, same dt; one block per (simulation, cell). Clamp amplitudes per (simulation, cell)
    at soma(0.5) with del/dur from the simulation rows (default: on from t = 0); STDP off until set_stdp(True)."""

    def __init__(self, sp, B, dt, maxspk=4096, maxsoma=4096, qcap=512, stdp_par=None, threads=THREADS, shm=SHM):
        self.sp, self.B, self.dt, self.T_ = sp, B, float(dt), int(threads)
        self.shm = bool(shm)
        self.nmax = int(np.max(sp['CI'][:, C_END] - sp['CI'][:, C_START]))
        self.shm_bytes = 2 * self.nmax * 8 if self.shm else 0
        self.step = 0
        C, N = sp['C'], sp['N']
        if sp['min_delay'] is not None:
            self.kmax = int(sp['min_delay'] / self.dt) - 1
            if self.kmax < 1:
                raise ValueError('dt %g is not shorter than the shortest delay %g' % (dt, sp['min_delay']))
        else:
            self.kmax = 1 << 30
        dv = cuda.to_device
        self.static = [dv(sp[k]) for k in STATIC_KEYS]
        sdec = np.array([[math.exp(self.dt * ((-1.0) / tau1)), math.exp(self.dt * ((-1.0) / tau2))]
                         for tau1, tau2 in sp['SYNP'][:, :2]])          # host exp (C library), as NEURON
        self.static.append(dv(sdec))
        self.static += [dv(sp[k]) for k in NC_KEYS]
        self.static += [dv(sp['TAB_' + t]) for t in TABLES] + [dv(sp['GL']), dv(sp['BG'])]
        self.static += [dv(sp[k]) for k in PLAN_KEYS]
        self.stream = cuda.stream()
        rows = np.zeros((B, NSP))
        rows[:, S_ICDEL], rows[:, S_ICDUR] = 0.0, IC_DUR
        self.SP = dv(rows)
        self.ICA = dv(np.zeros((B, C)))
        self.T = dv(np.zeros((B, C)))
        self.ST = dv(np.ascontiguousarray(np.broadcast_to(sp['ST0'], (B, NVA, N))))
        self.DD = cuda.device_array(1 if self.shm else B * N)
        self.RR = cuda.device_array(1 if self.shm else B * N)
        self.IC = dv(np.zeros((B, N)))
        self.SS = dv(np.zeros((B, 2, max(sp['S'], 1))))
        K = max(sp['K'], 1)
        ns = np.zeros((B, 4, K))
        ns[:, 0:3, :] = 1.0                       # F = D1 = D2 = 1, tsyn = 0 (NET_RECEIVE INITIAL at t = 0)
        self.NS = dv(ns)
        self.FLAG = dv(np.zeros((B, C), np.int32))
        self.SPN = dv(np.zeros((B, C), np.int32))
        self.SPT = dv(np.zeros((B, C, maxspk)))
        self.SNAP0 = dv(np.zeros((B, C), np.int32))
        self.SNAP1 = dv(np.zeros((B, C), np.int32))
        self.QT = dv(np.full((B, C, qcap), BIG))
        self.QK = dv(np.zeros((B, C, qcap), np.int32))
        self.QH = dv(np.zeros((B, C), np.int32))
        self.QN = dv(np.zeros((B, C), np.int32))
        self.ERR = dv(np.zeros(B, np.int32))
        self.SFLAG = dv(np.zeros((B, C), np.int32))
        self.SSN = dv(np.zeros((B, C), np.int32))
        self.SST = dv(np.zeros((B, C, maxsoma)))
        M = max(sp['n_mon'], 1)
        self.MFLAG = dv(np.zeros((B, M), np.int32))
        self.MCNT = dv(np.zeros((B, M), np.int64))
        self.stdp_par = dict(gb.STDP_DEFAULT, **(stdp_par or {}))
        tab = self.stdp_tables = gb.stdp_tables(sp, self.stdp_par)
        self.stdp_static = [dv(tab[k]) for k in ('EEX', 'EIP', 'EII', 'EAP', 'EAM', 'EWX')]
        n_ee = max(len(tab['W0']), 1)
        self.EW = dv(np.ascontiguousarray(np.broadcast_to(tab['W0'] if len(tab['W0']) else np.zeros(1), (B, n_ee))))
        self.EPRE = dv(np.zeros((B, n_ee)))
        self.EPOST = dv(np.zeros((B, C)))
        self.stdp_on = 0
        self.edec = math.exp(-self.dt / self.stdp_par['tau'])
        self.kern = kernel(self.T_, shm=self.shm)
        self.chunk = 100
        self.wall = 0.0

    def set_currents(self, ica):
        """ica: (B, C) clamp amplitudes (nA) at soma(0.5)."""
        self.ICA = cuda.to_device(np.ascontiguousarray(np.broadcast_to(ica, (self.B, self.sp['C'])),
                                                       dtype=np.float64))

    def set_sim_params(self, rows):
        self.SP = cuda.to_device(np.ascontiguousarray(rows, dtype=np.float64))

    def set_stdp(self, on):
        self.stdp_on = 1 if on else 0

    def weights(self):
        return self.EW.copy_to_host()[:, :len(self.stdp_tables['W0'])]

    def launch(self, n):
        """Queue n steps on this batch's stream (n <= kmax)."""
        st = self.stream
        if self.sp['K']:
            self.SNAP0.copy_to_device(self.SNAP1, stream=st)
            self.SNAP1.copy_to_device(self.SPN, stream=st)
        self.kern[self.B * self.sp['C'], self.T_, st, self.shm_bytes](
            n, self.dt, self.step, *self.static, self.SP, self.ICA, self.T, self.ST, self.DD, self.RR, self.IC,
            self.SS, self.NS, *self.stdp_static, self.EW, self.EPRE, self.EPOST, self.stdp_on, self.edec, self.FLAG,
            self.SPN, self.SPT, self.SNAP0, self.SNAP1, self.QT, self.QK, self.QH, self.QN, self.ERR, self.SFLAG,
            self.SSN, self.SST, self.MFLAG, self.MCNT, self.nmax)
        self.step += n

    def check(self):
        err = self.ERR.copy_to_host()
        if err.any():
            raise RuntimeError('event queue or spike buffer overflow (codes %s)' % np.unique(err))

    def time(self):
        return self.T.copy_to_host()[:, 0]

    def state(self):
        return self.ST.copy_to_host()


def run_all(batches, nsteps, target_s=0.3):
    """vc2010_gpu.run_all (works with this Batch; no spike drain: buffers must hold the run)."""
    g0.run_all(batches, nsteps, target_s)
