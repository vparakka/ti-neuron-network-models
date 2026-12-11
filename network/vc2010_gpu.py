#!/usr/bin/env python3
"""GPU (numba-CUDA, float64) port of the VC2010 cells and noise-free network with the TI field (added 2026-10-15).

Reads a model spec written by vc2010_export.py and repeats NEURON 8.2.7's fixed-step method
(secondorder 0) for many simulations at once. One CUDA block simulates one cell of one simulation; the
cell's voltages, matrix and synapses live in shared memory, each node's channel states in its thread's
registers. Each step, as in nrn_fixed_step:
  1. t += dt/2; tifield (BEFORE BREAKPOINT): E(t) and vext = -1e-3 pos E at segment centres; vext of
     the zero-area nodes = xraxial-weighted mean of their neighbours (NEURON's extracellular with
     xg = 1e9 S/cm2 gives this to about 1e-9 mV)
  2. currents at v and v + 0.001 mV, g = (i(v + 0.001) - i(v))/0.001, in NEURON's mechanism order
     (pas, IClamp, Exp2Syn, ar, ca, cat, FDSExp2Syn, Gfluct2, kca, km, kv, na); point-process
     currents x 1e2/area; capacitance 1e-3 cm/dt; axial terms with the intracellular potential v + vext
  3. implicit-Euler tree solve (Hines; triang + bksub as NEURON), v += dv
  4. t += dt/2; states with the new v: Exp2Syn/FDSExp2Syn and the cnexp channels (ca, kca, km, kv, na)
     by nocmodl's exponential formula, ar/cat/cad by Euler; cad sets cai to ca before its update (as
     nocmodl's code does); E_Ca by the Nernst equation where the ion style says so (RS)
  5. threshold check at soma(1) (v > 0 mV, NetCon threshold 0): spike at t + 1e-10 ms (NEURON's teps);
     events at spike time + delay, delivered in time order when t_event <= t + dt/2 (NET_RECEIVE at
     t_event)
Synapse decay factors exp(dt (-1/tau)) are computed on the host (the C library's exp, as NEURON). The field
of the next half step is computed by an idle thread during the state update. Several batches (models) run
concurrently on separate CUDA streams (run_protocol_a).
Network: cells exchange spikes between kernel launches. A launch covers fewer steps than the shortest
NetCon delay, so every event is delivered in a later launch than the one in which its spike occurs (the
min-delay rule of NEURON's parallel simulations); delivery itself is at the exact step.
TABLE lookups use the spec's tables (nocmodl's interpolation). Not bitwise equal to NEURON (summation
order, exp/sin of the GPU); see gpu_validate.py.

Use the GPU environment (environment/README.md): NUMBA_CACHE_DIR=<temp> python -B ...
"""
import json
import time

import numpy as np
from numba import cuda, float64, int32
import math

# rows of the state array ST[sim, row, node]
V, X, NA_M, NA_H, KV_N, KM_N, KCA_N, CA_M, CA_H, CAD_CA, CAI, ECA, AR_M, CAT_M, CAT_H = range(15)
NV = 15
STATE_ROWS = {'v': V, 'na_m': NA_M, 'na_h': NA_H, 'kv_n': KV_N, 'km_n': KM_N, 'kca_n': KCA_N, 'ca_m': CA_M,
              'ca_h': CA_H, 'cad_ca': CAD_CA, 'cai': CAI, 'eca': ECA, 'ar_m': AR_M, 'cat_m': CAT_M, 'cat_h': CAT_H}
NP_COLS = ('a', 'b', 'cm', 'area', 'pos_y', 'pos_x', 'g_pas', 'e_pas', 'gbar_na', 'vshift_na', 'gbar_kv',
           'gbar_km', 'gbar_kca', 'gbar_ca', 'gbar_ar', 'gbar_cat', 'ena', 'ek', 'cao')
(P_A, P_B, P_CM, P_AREA, P_POSY, P_POSX, P_GPAS, P_EPAS, P_GNA, P_VSHNA, P_GKV, P_GKM, P_GKCA, P_GCA,
 P_GAR, P_GCAT, P_ENA, P_EK, P_CAO) = range(len(NP_COLS))
I_PARENT, I_ZERO, I_CAD, I_ECAN = range(4)
GL_KEYS = ('tadj_na', 'tadj_kv', 'tadj_km', 'tadj_kca', 'tadj_ca', 'Ra_kca', 'Rb_kca', 'caix_kca', 'vshift_ca',
           'depth_cad', 'taur_cad', 'cainf_cad', 'erev_ar', 'FARADAY', 'ktf')
(G_TNA, G_TKV, G_TKM, G_TKCA, G_TCA, G_RAKCA, G_RBKCA, G_CAIX, G_VSHCA, G_DEPTH, G_TAUR, G_CAINF, G_EREVAR,
 G_FARADAY, G_KTF, G_TMIN, G_MFAC) = range(17)            # G_TMIN/G_MFAC: 6 tables each, at 15 + 2 k
TABLES = ('na', 'kv', 'km', 'ca', 'ar', 'cat')
S_AMP, S_F1, S_F2, S_AXIS, S_TON, S_ICAMP, S_ICDEL, S_ICDUR = range(8)
NSP = 8
NMAX = 64                   # most nodes in one cell (FS, LTS: 42)
SMAX = 32                   # most synapse instances on one cell
SPIKE_EPS = 1e-10           # ms; NEURON's PreSyn::check sends at t + teps (teps = 1e-10)
BIG = 1e300


@cuda.jit(device=True, inline=True)
def _tab(tab, nmax, xi, col):
    """nocmodl TABLE lookup: end values outside, linear interpolation inside."""
    if xi <= 0.0:
        return tab[0, col]
    if xi >= nmax:
        return tab[int(nmax), col]
    i = int(xi)
    th = xi - i
    return tab[i, col] + th * (tab[i + 1, col] - tab[i, col])


@cuda.jit(device=True, inline=True)
def _cnexp(y, yinf, tau, dt):
    return y + (1. - math.exp(dt * ((-1.0) / tau))) * (-(yinf / tau) / ((-1.0) / tau) - y)


@cuda.jit
def _kernel(nsteps, dt, step0, ic_node, rec_every, NP, NI, XWP, XWI, XWW, CHP, CHI, NSP_, NSI, NGP, NGI, CI,
            CSP, INP, INI, SYNP, SYNK, GFP, SDEC, NCW, NCD, NCS, NCPRE, TNA, TKV, TKM, TCA, TAR, TCAT, GL, SP,
            T, ST, SS, NS, FLAG, SPN, SPT, SNAP0, SNAP1, QT, QK, QH, QN, ERR, RECN, REC):
    C = CI.shape[0]
    b = cuda.blockIdx.x // C
    c = cuda.blockIdx.x - b * C
    tid = cuda.threadIdx.x
    i0 = CI[c, 0]
    nc = CI[c, 1] - i0
    s0 = CSP[c]
    ns = CSP[c + 1] - s0
    Q = QT.shape[2]
    MAXS = SPT.shape[2]
    sV = cuda.shared.array(NMAX, float64)
    sX = cuda.shared.array(NMAX, float64)
    sD = cuda.shared.array(NMAX, float64)
    sR = cuda.shared.array(NMAX, float64)
    sA = cuda.shared.array(NMAX, float64)
    sB = cuda.shared.array(NMAX, float64)
    sPar = cuda.shared.array(NMAX, int32)
    sSA = cuda.shared.array(SMAX, float64)
    sSB = cuda.shared.array(SMAX, float64)
    sh = cuda.shared.array(3, float64)
    cfac = .001 * (1. / dt)
    amp = SP[b, S_AMP]
    f1 = SP[b, S_F1]
    f2 = SP[b, S_F2]
    ton = SP[b, S_TON]
    axis = SP[b, S_AXIS]
    # ---- load the cell: shared arrays, and this thread's node into registers
    i = i0 + tid
    own = tid < nc
    zero = 1
    if own:
        sV[tid] = ST[b, V, i]
        sX[tid] = ST[b, X, i]
        sA[tid] = NP[i, P_A]
        sB[tid] = NP[i, P_B]
        sPar[tid] = NI[i, I_PARENT] - i0 if NI[i, I_PARENT] >= 0 else -1
        zero = NI[i, I_ZERO]
    if tid < ns:
        sSA[tid] = SS[b, 0, s0 + tid]
        sSB[tid] = SS[b, 1, s0 + tid]
    m_na = h_na = n_kv = n_km = n_kca = m_ca = h_ca = ca_cad = cai = eca = m_ar = m_cat = h_cat = 0.0
    g_pas = e_pas = g_na = vsh_na = g_kv = g_km = g_kca = g_ca = g_ar = g_cat = ena = ek = cao = 0.0
    cm = area = pos = 0.0
    has_cad = ecan = 0
    if own and zero == 0:
        m_na = ST[b, NA_M, i]
        h_na = ST[b, NA_H, i]
        n_kv = ST[b, KV_N, i]
        n_km = ST[b, KM_N, i]
        n_kca = ST[b, KCA_N, i]
        m_ca = ST[b, CA_M, i]
        h_ca = ST[b, CA_H, i]
        ca_cad = ST[b, CAD_CA, i]
        cai = ST[b, CAI, i]
        eca = ST[b, ECA, i]
        m_ar = ST[b, AR_M, i]
        m_cat = ST[b, CAT_M, i]
        h_cat = ST[b, CAT_H, i]
        g_pas = NP[i, P_GPAS]
        e_pas = NP[i, P_EPAS]
        g_na = NP[i, P_GNA]
        vsh_na = NP[i, P_VSHNA]
        g_kv = NP[i, P_GKV]
        g_km = NP[i, P_GKM]
        g_kca = NP[i, P_GKCA]
        g_ca = NP[i, P_GCA]
        g_ar = NP[i, P_GAR]
        g_cat = NP[i, P_GCAT]
        ena = NP[i, P_ENA]
        ek = NP[i, P_EK]
        cao = NP[i, P_CAO]
        cm = NP[i, P_CM]
        area = NP[i, P_AREA]
        pos = NP[i, P_POSY] if axis == 0.0 else NP[i, P_POSX]
        has_cad = NI[i, I_CAD]
        ecan = NI[i, I_ECAN]
    ic_amp = 0.0
    if own and i == ic_node:
        ic_amp = SP[b, S_ICAMP]
    ic_del = SP[b, S_ICDEL]
    ic_end = SP[b, S_ICDEL] + SP[b, S_ICDUR]
    det = CI[c, 2] - i0
    flag = 0
    spn = 0
    qh = 0
    qn = 0
    if tid == 0:
        sh[0] = T[b, c]
        flag = FLAG[b, c]
        spn = SPN[b, c]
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
        # field of the first half step (later ones: idle thread NMAX - 1 during the state update)
        t = sh[0] + .5 * dt
        E = 0.0
        if t >= ton:
            s = 0.001 * (t - ton)
            E = 1.0 * (amp * math.sin(2.0 * math.pi * f1 * s) + amp * math.sin(2.0 * math.pi * f2 * s))
        sh[1] = t
        sh[2] = E
    cuda.syncthreads()
    for step in range(nsteps):
        # ---- 1. t += dt/2 (sh[1]), field (sh[2])
        t = sh[1]
        if own and zero == 0:
            sX[tid] = -0.001 * pos * sh[2]
        cuda.syncthreads()
        if own and zero != 0:
            acc = 0.0
            for k in range(XWP[i], XWP[i + 1]):
                acc += XWW[k] * sX[XWI[k] - i0]
            sX[tid] = acc
        cuda.syncthreads()
        # ---- 2. currents and axial terms of this node
        ica = 0.0
        if own:
            v = sV[tid]
            rhs = 0.0
            d = 0.0
            if zero == 0:
                vh = v + .001
                il = g_pas * (v - e_pas)
                rhs -= il
                d += (g_pas * (vh - e_pas) - il) / .001
                if ic_amp != 0.0:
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
                if g_ar != 0.0:
                    il = g_ar * m_ar * (v - GL[G_EREVAR])
                    rhs -= il
                    d += (g_ar * m_ar * (vh - GL[G_EREVAR]) - il) / .001
                if g_ca != 0.0:               # (channels with gbar = 0 add exactly 0 and are skipped)
                    g = GL[G_TCA] * g_ca * m_ca * m_ca * h_ca
                    ica = (1e-4) * g * (v - eca)
                    rhs -= ica
                    d += ((1e-4) * g * (vh - eca) - ica) / .001
                if g_cat != 0.0:
                    g = g_cat * m_cat * m_cat * h_cat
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
                if g_kca != 0.0:
                    g = GL[G_TKCA] * g_kca * n_kca
                    il = (1e-4) * g * (v - ek)
                    rhs -= il
                    d += ((1e-4) * g * (vh - ek) - il) / .001
                if g_km != 0.0:
                    g = GL[G_TKM] * g_km * n_km
                    il = (1e-4) * g * (v - ek)
                    rhs -= il
                    d += ((1e-4) * g * (vh - ek) - il) / .001
                if g_kv != 0.0:
                    g = GL[G_TKV] * g_kv * n_kv
                    il = (1e-4) * g * (v - ek)
                    rhs -= il
                    d += ((1e-4) * g * (vh - ek) - il) / .001
                if g_na != 0.0:
                    g = GL[G_TNA] * g_na * m_na * m_na * m_na * h_na
                    il = (1e-4) * g * (v - ena)
                    rhs -= il
                    d += ((1e-4) * g * (vh - ena) - il) / .001
                d += cfac * cm
            p = sPar[tid]
            vi = v + sX[tid]
            if p >= 0:
                dv = (sV[p] + sX[p]) - vi
                rhs -= sB[tid] * dv
                d -= sB[tid]
            for k in range(CHP[i], CHP[i + 1]):
                ch = CHI[k] - i0
                dv = vi - (sV[ch] + sX[ch])
                rhs += sA[ch] * dv
                d -= sA[ch]
            sD[tid] = d
            sR[tid] = rhs
        cuda.syncthreads()
        # ---- 3. tree solve
        if tid == 0:
            for li in range(nc - 1, 0, -1):
                p = sPar[li]
                pp = sA[li] / sD[li]
                sD[p] -= pp * sB[li]
                sR[p] -= pp * sR[li]
            sR[0] /= sD[0]
            for li in range(1, nc):
                sR[li] -= sB[li] * sR[sPar[li]]
                sR[li] /= sD[li]
        cuda.syncthreads()
        # ---- 4. t += dt/2, v += dv, states
        tn = t + .5 * dt
        if own:
            v = sV[tid] + sR[tid]
            sV[tid] = v
            if zero == 0:
                if g_ar != 0.0:
                    xi = GL[G_MFAC + 8] * (v - GL[G_TMIN + 8])
                    minf = _tab(TAR, 641.0, xi, 0)
                    mtau = _tab(TAR, 641.0, xi, 1)
                    m_ar = m_ar + dt * ((minf - m_ar) / mtau)
                if has_cad != 0:
                    drive = -(10000.0) * ica / (2.0 * GL[G_FARADAY] * GL[G_DEPTH])
                    if drive <= 0.:
                        drive = 0.
                    dca = drive + (GL[G_CAINF] - ca_cad) / GL[G_TAUR]
                    cai = ca_cad
                    ca_cad = ca_cad + dt * dca
                    if ecan != 0:
                        eca = GL[G_KTF] / 2.0 * math.log(cao / cai)
                if g_ca != 0.0:
                    xi = GL[G_MFAC + 6] * ((v + GL[G_VSHCA]) - GL[G_TMIN + 6])
                    m_ca = _cnexp(m_ca, _tab(TCA, 199.0, xi, 0), _tab(TCA, 199.0, xi, 2), dt)
                    h_ca = _cnexp(h_ca, _tab(TCA, 199.0, xi, 1), _tab(TCA, 199.0, xi, 3), dt)
                if g_cat != 0.0:
                    xi = GL[G_MFAC + 10] * (v - GL[G_TMIN + 10])
                    minf = _tab(TCAT, 641.0, xi, 0)
                    mtau = _tab(TCAT, 641.0, xi, 1)
                    hinf = _tab(TCAT, 641.0, xi, 2)
                    htau = _tab(TCAT, 641.0, xi, 3)
                    m0 = m_cat
                    m_cat = m0 + dt * ((minf - m0) / mtau)
                    h_cat = h_cat + dt * ((hinf - h_cat) / htau)
                if g_kca != 0.0:
                    if GL[G_CAIX] == 1.0:          # pow(cai, 1) == cai exactly
                        aa = GL[G_RAKCA] * cai
                    else:
                        aa = GL[G_RAKCA] * math.pow(cai, GL[G_CAIX])
                    bb = GL[G_RBKCA]
                    n_kca = _cnexp(n_kca, aa / (aa + bb), 1.0 / GL[G_TKCA] / (aa + bb), dt)
                if g_km != 0.0:
                    xi = GL[G_MFAC + 4] * (v - GL[G_TMIN + 4])
                    n_km = _cnexp(n_km, _tab(TKM, 199.0, xi, 0), _tab(TKM, 199.0, xi, 1), dt)
                if g_kv != 0.0:
                    xi = GL[G_MFAC + 2] * (v - GL[G_TMIN + 2])
                    n_kv = _cnexp(n_kv, _tab(TKV, 199.0, xi, 0), _tab(TKV, 199.0, xi, 1), dt)
                if g_na != 0.0:
                    xi = GL[G_MFAC] * ((v + vsh_na) - GL[G_TMIN])
                    m_na = _cnexp(m_na, _tab(TNA, 199.0, xi, 0), _tab(TNA, 199.0, xi, 2), dt)
                    h_na = _cnexp(h_na, _tab(TNA, 199.0, xi, 1), _tab(TNA, 199.0, xi, 3), dt)
        if tid < ns:
            s_ = s0 + tid
            sSA[tid] = sSA[tid] + (1. - SDEC[s_, 0]) * (-sSA[tid])
            sSB[tid] = sSB[tid] + (1. - SDEC[s_, 1]) * (-sSB[tid])
        if tid == NMAX - 1:
            t2 = tn + .5 * dt
            E2 = 0.0
            if t2 >= ton:
                s = 0.001 * (t2 - ton)
                E2 = 1.0 * (amp * math.sin(2.0 * math.pi * f1 * s) + amp * math.sin(2.0 * math.pi * f2 * s))
            sh[1] = t2
            sh[2] = E2
        cuda.syncthreads()
        # ---- 5. threshold check and event delivery
        if tid == 0:
            sh[0] = tn
            if sV[det] > 0.0:
                if flag == 0:
                    flag = 1
                    if spn < MAXS:
                        SPT[b, c, spn] = tn + SPIKE_EPS
                    spn += 1
            else:
                flag = 0
            tm = tn + .5 * dt
            while qh < qn:
                te = QT[b, c, qh]
                if te > tm:
                    break
                k = QK[b, c, qh]
                s_ = NCS[k]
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
                qh += 1
        if rec_every > 0:
            gs_ = step0 + step + 1
            if gs_ % rec_every == 0:
                j = gs_ // rec_every - 1
                if j < REC.shape[3]:
                    for r in range(RECN.shape[0]):
                        if own and RECN[r] == i:
                            REC[b, r, 0, j] = sV[tid]
                            REC[b, r, 1, j] = sX[tid]
        cuda.syncthreads()
    # ---- store
    if own:
        ST[b, V, i] = sV[tid]
        ST[b, X, i] = sX[tid]
        if zero == 0:
            ST[b, NA_M, i] = m_na
            ST[b, NA_H, i] = h_na
            ST[b, KV_N, i] = n_kv
            ST[b, KM_N, i] = n_km
            ST[b, KCA_N, i] = n_kca
            ST[b, CA_M, i] = m_ca
            ST[b, CA_H, i] = h_ca
            ST[b, CAD_CA, i] = ca_cad
            ST[b, CAI, i] = cai
            ST[b, ECA, i] = eca
            ST[b, AR_M, i] = m_ar
            ST[b, CAT_M, i] = m_cat
            ST[b, CAT_H, i] = h_cat
    if tid < ns:
        SS[b, 0, s0 + tid] = sSA[tid]
        SS[b, 1, s0 + tid] = sSB[tid]
    if tid == 0:
        T[b, c] = sh[0]
        FLAG[b, c] = flag
        SPN[b, c] = spn
        QH[b, c] = qh
        QN[b, c] = qn


def _csr(n, owner):
    """CSR lists: for each of n owners, the indices k with owner[k] == it (in index order)."""
    owner = np.asarray(owner, np.int64)
    order = np.argsort(owner, kind='stable').astype(np.int32)
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, owner + 1, 1)
    return np.cumsum(ptr).astype(np.int32), order


def load_spec(path):
    d = dict(np.load(path, allow_pickle=False))
    G = json.loads(str(d['globals_json']))
    N = len(d['parent'])
    C = len(d['cell_start'])
    sp = dict(path=path, model=str(d['model']), N=N, C=C, G=G, raw=d)
    sp['NP'] = np.ascontiguousarray(np.stack([d[k] for k in NP_COLS], axis=1), dtype=np.float64)
    sp['NI'] = np.ascontiguousarray(np.stack([d['parent'], d['zero'], d['has_cad'], d['eca_nernst']], axis=1),
                                    dtype=np.int32)
    sp['XWP'], sp['XWI'], sp['XWW'] = d['xw_ptr'].astype(np.int32), d['xw_idx'].astype(np.int32), d['xw_w']
    child = np.where(d['parent'] >= 0)[0]
    sp['CHP'], o = _csr(N, d['parent'][child])
    sp['CHI'] = child[o].astype(np.int32) if len(child) else np.zeros(1, np.int32)
    cell_of = d['cell_of']
    sizes = d['cell_end'] - d['cell_start']
    if sizes.max() > NMAX - 1:          # thread NMAX - 1 must be idle (it computes the field)
        raise ValueError('a cell has %d nodes > NMAX - 1 = %d' % (sizes.max(), NMAX - 1))
    # synapse instances grouped by cell (and node), NetCon targets remapped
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
    sp['CI'] = np.ascontiguousarray(np.stack([d['cell_start'], d['cell_end'], d['det_node'], d['soma_node']],
                                             axis=1), dtype=np.int32)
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
    gl = [G[k] for k in GL_KEYS]
    for t in TABLES:
        gl += [float(d['tmin_' + t]), float(d['mfac_' + t])]
    sp['GL'] = np.array(gl, np.float64)
    for t in TABLES:
        sp['TAB_' + t] = np.ascontiguousarray(d['tab_' + t], dtype=np.float64)
    st0 = np.zeros((NV, N))
    st0[V] = d['v']
    for k, r in STATE_ROWS.items():
        if k != 'v':
            st0[r] = d[k]
    sp['ST0'] = st0
    sp['syn_order'] = order if S else np.zeros(0, np.int64)
    return sp


class Batch:
    """B simulations of one model spec on the GPU, all with the same dt; one block per (simulation, cell)."""

    def __init__(self, sp, B, dt, maxspk=2048, qcap=512, ic_node=-1, rec_nodes=(), rec_every=0, n_rec=0):
        self.sp, self.B, self.dt = sp, B, float(dt)
        self.ic_node, self.rec_every = int(ic_node), int(rec_every)
        self.step = 0
        C = sp['C']
        if sp['min_delay'] is not None:
            self.kmax = int(sp['min_delay'] / self.dt) - 1
            if self.kmax < 1:
                raise ValueError('dt %g is not shorter than the shortest delay %g' % (dt, sp['min_delay']))
        else:
            self.kmax = 1 << 30
        dv = cuda.to_device
        self.static = [dv(sp[k]) for k in ('NP', 'NI', 'XWP', 'XWI', 'XWW', 'CHP', 'CHI', 'NSP', 'NSI', 'NGP',
                                           'NGI', 'CI', 'CSP', 'INP', 'INI', 'SYNP', 'SYNK', 'GFP', 'NCW', 'NCD',
                                           'NCS', 'NCPRE')]
        sdec = np.array([[math.exp(self.dt * ((-1.0) / tau1)), math.exp(self.dt * ((-1.0) / tau2))]
                         for tau1, tau2 in sp['SYNP'][:, :2]])          # host exp (C library), as NEURON
        self.static.insert(18, dv(sdec))
        self.static += [dv(sp['TAB_' + t]) for t in TABLES] + [dv(sp['GL'])]
        self.stream = cuda.stream()
        self.SP = dv(np.zeros((B, NSP)))
        self.T = dv(np.zeros((B, C)))
        self.ST = dv(np.ascontiguousarray(np.broadcast_to(sp['ST0'], (B, NV, sp['N']))))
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
        rn = np.array(rec_nodes, np.int32) if len(rec_nodes) else np.zeros(0, np.int32)
        self.RECN = dv(rn if len(rn) else np.full(1, -1, np.int32))
        self.REC = dv(np.zeros((B, max(len(rn), 1), 2, max(int(n_rec), 1))))
        self.chunk = 100
        self.wall = 0.0

    def set_sim_params(self, rows):
        self.SP = cuda.to_device(np.ascontiguousarray(rows, dtype=np.float64))

    def launch(self, n):
        """Queue n steps on this batch's stream (n <= kmax)."""
        st = self.stream
        if self.sp['K']:
            self.SNAP0.copy_to_device(self.SNAP1, stream=st)
            self.SNAP1.copy_to_device(self.SPN, stream=st)
        _kernel[self.B * self.sp['C'], NMAX, st](n, self.dt, self.step, self.ic_node, self.rec_every, *self.static,
                                                 self.SP, self.T, self.ST, self.SS, self.NS, self.FLAG, self.SPN,
                                                 self.SPT, self.SNAP0, self.SNAP1, self.QT, self.QK, self.QH,
                                                 self.QN, self.ERR, self.RECN, self.REC)
        self.step += n

    def check(self):
        err = self.ERR.copy_to_host()
        if err.any():
            raise RuntimeError('event queue or spike buffer overflow (codes %s)' % np.unique(err))

    def time(self):
        return self.T.copy_to_host()[:, 0]

    def run(self, nsteps, target_s=0.3):
        run_all([self], nsteps, target_s)

    def spikes(self):
        n = self.SPN.copy_to_host()
        t = self.SPT.copy_to_host()
        if (n > t.shape[2]).any():
            raise RuntimeError('spike buffer overflow (%d > %d)' % (n.max(), t.shape[2]))
        return [[t[b, c, :n[b, c]].copy() for c in range(n.shape[1])] for b in range(n.shape[0])]

    def state(self):
        return self.ST.copy_to_host()

    def netcon_state(self):
        return self.NS.copy_to_host()

    def recordings(self):
        return self.REC.copy_to_host()


def run_all(batches, nsteps, target_s=0.3):
    """Advance every batch by nsteps, concurrently (one CUDA stream per batch), in rounds of about target_s
    (display watchdog); each batch takes at most its kmax steps per launch."""
    left = {id(bt): nsteps for bt in batches}
    chunk = min(bt.chunk for bt in batches)
    while any(v > 0 for v in left.values()):
        t0 = time.time()
        for bt in batches:
            if left[id(bt)] > 0:
                n = min(chunk, left[id(bt)], bt.kmax)
                bt.launch(n)
                left[id(bt)] -= n
        for bt in batches:
            bt.stream.synchronize()
        el = time.time() - t0
        for bt in batches:
            bt.wall += el
        if el < 0.5 * target_s:
            chunk = int(min(chunk * 2, 1 << 24))
        elif el > 2 * target_s:
            chunk = max(chunk // 2, 1)
    for bt in batches:
        bt.chunk = chunk
        bt.check()


def run_protocol_a(groups, dt, settle_ms=100.0, run_ms=1000.0):
    """Protocol A of dtcheck for several models at once (one batch and stream each): finitialize state,
    round(settle/dt) steps without field, then the field (amp1 = amp2 = E/2, ton = t - shift) for
    round(run/dt) steps.
    groups: list of dicts sp (spec), sims (list of dicts E (V/m, peak of the summed field), beat (Hz),
    f1 (Hz), axis ('y'|'x'), shift_ms, optional iclamp (amp nA, delay ms, dur ms) at soma(0.5) of cell 0),
    optional rec_nodes, rec_every. Returns one dict per group: spikes[sim][cell] (ms), t_on (ms), wall_s,
    batch."""
    n_settle = int(round(settle_ms / dt))
    n_run = int(round(run_ms / dt))
    bts, rows = [], []
    for g in groups:
        sp, sims = g['sp'], g['sims']
        re = g.get('rec_every', 0)
        ic_node = int(sp['CI'][0, 3]) if any(s.get('iclamp') for s in sims) else -1
        bt = Batch(sp, len(sims), dt, ic_node=ic_node, rec_nodes=g.get('rec_nodes', ()), rec_every=re,
                   n_rec=(n_settle + n_run) // re if re else 0)
        r = np.zeros((len(sims), NSP))
        for k, s in enumerate(sims):
            if s.get('iclamp'):
                r[k, S_ICAMP], r[k, S_ICDEL], r[k, S_ICDUR] = s['iclamp']
        bt.set_sim_params(r)
        bts.append(bt)
        rows.append(r)
    run_all(bts, n_settle)
    t_on = [bt.time() for bt in bts]
    for g, bt, r, ton in zip(groups, bts, rows, t_on):
        for k, s in enumerate(g['sims']):
            r[k, S_AMP] = s['E'] / 2.0
            r[k, S_F1] = s['f1']
            r[k, S_F2] = s['f1'] + s['beat']
            r[k, S_AXIS] = {'y': 0.0, 'x': 1.0}[s['axis']]
            r[k, S_TON] = ton[k] - s['shift_ms']
        bt.set_sim_params(r)
    run_all(bts, n_run)
    return [dict(spikes=bt.spikes(), t_on=ton, wall_s=bt.wall, batch=bt, n_settle=n_settle, n_run=n_run)
            for bt, ton in zip(bts, t_on)]


def protocol_a(sp, sims, dt, settle_ms=100.0, run_ms=1000.0, rec_nodes=(), rec_every=0):
    """run_protocol_a for one model."""
    return run_protocol_a([dict(sp=sp, sims=sims, rec_nodes=rec_nodes, rec_every=rec_every)], dt, settle_ms,
                          run_ms)[0]
