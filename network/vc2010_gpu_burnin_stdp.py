#!/usr/bin/env python3
"""STDP variant of the GPU burn-in module (2026-10-27; written by tools/make_stdp_modules.py from
vc2010_gpu_burnin.py, sha1 a8ca3e063872727c54028610f952868fa71a21eb; do not edit by hand).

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

Burn-in variant of the VC2010 GPU port for the 40 Hz current scan (added 2026-10-18).

The kernel is vc2010_gpu._kernel, line for line, with three changes:
  1. current: a clamp at soma(0.5) of every cell (CI[c, 3]), amplitude ICA[sim, cell] (nA), on while
     t >= del and t < del + dur (del, dur from the sim row, as the IClamp of the validated kernel), instead of
     one clamp at cell 0; no voltage recording;
  2. capture kernel only (isolated cells): the state of cell 0 at each spike, as TI_pyramidal's
     burnin.simulate_sections computes it: every state variable of every node (CAP_VARS)
     interpolated to the detector crossing (soma(1), 0 mV), with its interpolation error bound,
         w = (0 - vdet_prev1) / (vdet - vdet_prev1)
         section = prev1 + w (x - prev1)
         bound = |x - 2 prev1 + prev2| / 8 + |x - prev1| (|vdet - 2 vdet_prev1 + vdet_prev2| / 8) / |vdet - vdet_prev1|
     (prev1: the state before the step in which the crossing is found, prev2: one step earlier). prev1/prev2
     are kept across launches (TI_pyramidal resets them at the start of each simulate_sections call, which
     only matters for a spike in the first two steps of a segment). The last CAPMAX spikes are kept in a ring
     buffer with their global step;
  3. spike buffers sized by the caller.
Everything else (NEURON 8.2.7's fixed step, synapses, spike exchange between launches) is unchanged; the
constants, device functions, load_spec and run_all are imported from vc2010_gpu.
Use the GPU environment (environment/README.md): NUMBA_CACHE_DIR=<temp> python -B ...
"""
import math

import numpy as np
from numba import cuda, float64, int32

import vc2010_gpu as g0
from vc2010_gpu import (V, X, NA_M, NA_H, KV_N, KM_N, KCA_N, CA_M, CA_H, CAD_CA, CAI, ECA, AR_M, CAT_M,
                                   CAT_H, NV, P_A, P_B, P_CM, P_AREA, P_POSY, P_POSX, P_GPAS, P_EPAS, P_GNA,
                                   P_VSHNA, P_GKV, P_GKM, P_GKCA, P_GCA, P_GAR, P_GCAT, P_ENA, P_EK, P_CAO,
                                   I_PARENT, I_ZERO, I_CAD, I_ECAN, G_TNA, G_TKV, G_TKM, G_TKCA, G_TCA, G_RAKCA,
                                   G_RBKCA, G_CAIX, G_VSHCA, G_DEPTH, G_TAUR, G_CAINF, G_EREVAR, G_FARADAY, G_KTF,
                                   G_TMIN, G_MFAC, TABLES, S_AMP, S_F1, S_F2, S_AXIS, S_TON, S_ICDEL, S_ICDUR, NSP,
                                   NMAX, SMAX, SPIKE_EPS, BIG, _tab, _cnexp, load_spec)

CAP_VARS = ('v', 'na_m', 'na_h', 'kv_n', 'km_n', 'kca_n', 'ca_m', 'ca_h', 'cad_ca', 'cai', 'ar_m', 'cat_m', 'cat_h')
CAP_ROWS = (V, NA_M, NA_H, KV_N, KM_N, KCA_N, CA_M, CA_H, CAD_CA, CAI, AR_M, CAT_M, CAT_H)     # rows of ST
NCV = len(CAP_VARS)
CAPMAX = 1024
IC_DUR = 1e12                # ms: the clamp stays on


@cuda.jit(device=True, inline=True)
def _cap(CAPS, b, slot, j, k, x, p1, p2, w, d2v8, adv):
    d1 = x - p1
    d2 = abs(x - 2.0 * p1 + p2)
    CAPS[b, slot, 0, j, k] = p1 + w * d1
    CAPS[b, slot, 1, j, k] = d2 / 8.0 + abs(d1) * d2v8 / adv


def _make_kernel(capture):
    PSH = (NCV, NMAX) if capture else (1, 1)

    @cuda.jit
    def kernel(nsteps, dt, step0, NP, NI, XWP, XWI, XWW, CHP, CHI, NSP_, NSI, NGP, NGI, CI, CSP, INP, INI, SYNP,
               SYNK, GFP, SDEC, NCW, NCD, NCS, NCPRE, TNA, TKV, TKM, TCA, TAR, TCAT, GL, SP, ICA, T, ST, SS, NS,
               EEX, EIP, EII, EAP, EAM, EWX, EW, EPRE, EPOST, stdp, edec,
               FLAG, SPN, SPT, SNAP0, SNAP1, QT, QK, QH, QN, ERR, PREV, CAPN, CAPK, CAPS):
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
        sP1 = cuda.shared.array(PSH, float64)
        sP2 = cuda.shared.array(PSH, float64)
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
        if own and i == CI[c, 3]:                      # 2026-10-18: clamp at soma(0.5) of every cell
            ic_amp = ICA[b, c]
        ic_del = SP[b, S_ICDEL]
        ic_end = SP[b, S_ICDEL] + SP[b, S_ICDUR]
        det = CI[c, 2] - i0
        flag = 0
        spn = 0
        qh = 0
        qn = 0
        cflag = FLAG[b, c]                             # 2026-10-18: every thread follows the detector flag
        capn = 0
        if capture and c == 0:
            capn = CAPN[b]
            if own:
                for j in range(NCV):
                    sP1[j, tid] = PREV[b, 0, j, tid]
                    sP2[j, tid] = PREV[b, 1, j, tid]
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
            if capture and c == 0 and own:             # 2026-10-18: prev2 <- prev1 <- state before this step
                for j in range(NCV):
                    sP2[j, tid] = sP1[j, tid]
                sP1[0, tid] = sV[tid]
                sP1[1, tid] = m_na
                sP1[2, tid] = h_na
                sP1[3, tid] = n_kv
                sP1[4, tid] = n_km
                sP1[5, tid] = n_kca
                sP1[6, tid] = m_ca
                sP1[7, tid] = h_ca
                sP1[8, tid] = ca_cad
                sP1[9, tid] = cai
                sP1[10, tid] = m_ar
                sP1[11, tid] = m_cat
                sP1[12, tid] = h_cat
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
            # ---- 4b. 2026-10-18: state at the detector crossing (capture kernel, cell 0)
            vd = sV[det]
            if capture and c == 0:
                if vd > 0.0 and cflag == 0:
                    slot = capn % CAPK.shape[1]
                    p1d = sP1[0, det]
                    p2d = sP2[0, det]
                    dvd = vd - p1d
                    w = (0.0 - p1d) / dvd
                    d2v8 = abs(vd - 2.0 * p1d + p2d) / 8.0
                    adv = abs(dvd)
                    if own:
                        _cap(CAPS, b, slot, 0, tid, sV[tid], sP1[0, tid], sP2[0, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 1, tid, m_na, sP1[1, tid], sP2[1, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 2, tid, h_na, sP1[2, tid], sP2[2, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 3, tid, n_kv, sP1[3, tid], sP2[3, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 4, tid, n_km, sP1[4, tid], sP2[4, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 5, tid, n_kca, sP1[5, tid], sP2[5, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 6, tid, m_ca, sP1[6, tid], sP2[6, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 7, tid, h_ca, sP1[7, tid], sP2[7, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 8, tid, ca_cad, sP1[8, tid], sP2[8, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 9, tid, cai, sP1[9, tid], sP2[9, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 10, tid, m_ar, sP1[10, tid], sP2[10, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 11, tid, m_cat, sP1[11, tid], sP2[11, tid], w, d2v8, adv)
                        _cap(CAPS, b, slot, 12, tid, h_cat, sP1[12, tid], sP2[12, tid], w, d2v8, adv)
                    if tid == 0:
                        CAPK[b, slot] = step0 + step + 1
                    capn += 1
            if vd > 0.0:
                cflag = 1
            else:
                cflag = 0
            # ---- 5. threshold check and event delivery
            if tid == 0:
                sh[0] = tn
                if sV[det] > 0.0:
                    if flag == 0:
                        flag = 1
                        if spn < MAXS:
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
                while qh < qn:
                    te = QT[b, c, qh]
                    if te > tm:
                        break
                    k = QK[b, c, qh]
                    s_ = NCS[k]
                    ex = EEX[k]
                    if ex >= 0:                                    # 2026-10-27: RS->RS, this simulation's weight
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
                    if stdp != 0 and ex >= 0:                      # 2026-10-27: STDP depression after the conductance
                        EPRE[b, ex] += 1.0
                        wx = EW[b, ex] - EAM[ex] * EPOST[b, c]
                        if wx < 0.0:
                            wx = 0.0
                        EW[b, ex] = wx
                    qh += 1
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
        if capture and c == 0 and own:
            for j in range(NCV):
                PREV[b, 0, j, tid] = sP1[j, tid]
                PREV[b, 1, j, tid] = sP2[j, tid]
        if tid < ns:
            SS[b, 0, s0 + tid] = sSA[tid]
            SS[b, 1, s0 + tid] = sSB[tid]
        if tid == 0:
            T[b, c] = sh[0]
            FLAG[b, c] = flag
            SPN[b, c] = spn
            QH[b, c] = qh
            QN[b, c] = qn
            if capture and c == 0:
                CAPN[b] = capn

    return kernel


_KERNELS = {}


def kernel(capture):
    if capture not in _KERNELS:
        _KERNELS[capture] = _make_kernel(capture)
    return _KERNELS[capture]


STDP_DEFAULT = dict(a_plus=0.02, a_minus=0.024, w_max=2.0, tau=20.0)   # 2026-10-27: fractions of the spec weight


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
    """B simulations of one model spec, same dt; one block per (simulation, cell). Clamp amplitudes per
    (simulation, cell) at soma(0.5), on from t = 0 (IC_DUR). capture=True: states at the spikes of cell 0
    (isolated cells)."""

    def __init__(self, sp, B, dt, capture=False, maxspk=8192, qcap=512, capmax=CAPMAX, stdp_par=None):
        self.sp, self.B, self.dt, self.capture = sp, B, float(dt), bool(capture)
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
        rows = np.zeros((B, NSP))
        rows[:, S_ICDEL], rows[:, S_ICDUR] = 0.0, IC_DUR
        self.SP = dv(rows)
        self.ICA = dv(np.zeros((B, C)))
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
        self.stdp_par = dict(STDP_DEFAULT, **(stdp_par or {}))       # 2026-10-27: STDP on the RS->RS NetCons
        tab = self.stdp_tables = stdp_tables(sp, self.stdp_par)
        self.stdp_static = [dv(tab[k]) for k in ('EEX', 'EIP', 'EII', 'EAP', 'EAM', 'EWX')]
        n_ee = max(len(tab['W0']), 1)
        self.EW = dv(np.ascontiguousarray(np.broadcast_to(tab['W0'] if len(tab['W0']) else np.zeros(1), (B, n_ee))))
        self.EPRE = dv(np.zeros((B, n_ee)))
        self.EPOST = dv(np.zeros((B, C)))
        self.stdp_on = 0
        self.edec = math.exp(-self.dt / self.stdp_par['tau'])       # as the original: np.exp(-dt / TAU_STDP)
        if self.capture:
            n0 = int(sp['CI'][0, 1] - sp['CI'][0, 0])
            prev = np.zeros((B, 2, NCV, NMAX))
            for j, r in enumerate(CAP_ROWS):        # prev1 = prev2 = the initial state (as simulate_sections)
                prev[:, :, j, :n0] = sp['ST0'][r, sp['CI'][0, 0]:sp['CI'][0, 1]]
            self.PREV = dv(prev)
            self.CAPN = dv(np.zeros(B, np.int32))
            self.CAPK = dv(np.zeros((B, capmax), np.int64))
            self.CAPS = dv(np.zeros((B, capmax, 2, NCV, n0)))
        else:
            self.PREV = dv(np.zeros((1, 2, 1, 1)))
            self.CAPN = dv(np.zeros(1, np.int32))
            self.CAPK = dv(np.zeros((1, 1), np.int64))
            self.CAPS = dv(np.zeros((1, 1, 2, 1, 1)))
        self.kern = kernel(self.capture)
        self.chunk = 100
        self.wall = 0.0

    def set_currents(self, ica):
        """ica: (B, C) clamp amplitudes (nA)."""
        self.ICA = cuda.to_device(np.ascontiguousarray(np.broadcast_to(ica, (self.B, self.sp['C'])),
                                                       dtype=np.float64))

    def set_stdp(self, on):
        """2026-10-27: STDP on (True) or off for the following launches; the weights and traces are kept."""
        self.stdp_on = 1 if on else 0

    def weights(self):
        """2026-10-27: the RS->RS weights (B, n) (uS, NEURON's NetCon weight unit)."""
        return self.EW.copy_to_host()[:, :len(self.stdp_tables['W0'])]

    def launch(self, n):
        """Queue n steps on this batch's stream (n <= kmax)."""
        st = self.stream
        if self.sp['K']:
            self.SNAP0.copy_to_device(self.SNAP1, stream=st)
            self.SNAP1.copy_to_device(self.SPN, stream=st)
        self.kern[self.B * self.sp['C'], NMAX, st](n, self.dt, self.step, *self.static, self.SP, self.ICA, self.T,
                                                   self.ST, self.SS, self.NS, *self.stdp_static, self.EW,
                                                   self.EPRE, self.EPOST, self.stdp_on, self.edec, self.FLAG,
                                                   self.SPN, self.SPT, self.SNAP0, self.SNAP1, self.QT, self.QK,
                                                   self.QH, self.QN, self.ERR, self.PREV, self.CAPN, self.CAPK,
                                                   self.CAPS)
        self.step += n

    def check(self):
        err = self.ERR.copy_to_host()
        if err.any():
            raise RuntimeError('event queue or spike buffer overflow (codes %s)' % np.unique(err))

    def time(self):
        return self.T.copy_to_host()[:, 0]

    def spikes(self):
        n = self.SPN.copy_to_host()
        t = self.SPT.copy_to_host()
        if (n > t.shape[2]).any():
            raise RuntimeError('spike buffer overflow (%d > %d)' % (n.max(), t.shape[2]))
        return [[t[b, c, :n[b, c]].copy() for c in range(n.shape[1])] for b in range(n.shape[0])]

    def spike_counts(self):
        return self.SPN.copy_to_host()

    def captures(self):
        """Per simulation: (global steps [n], sections [n, node, var], bounds [n, node, var], total count) of
        the last min(total, capmax) spikes of cell 0, oldest first."""
        n = self.CAPN.copy_to_host()
        k = self.CAPK.copy_to_host()
        s = self.CAPS.copy_to_host()
        M = k.shape[1]
        out = []
        for b in range(self.B):
            m = int(min(n[b], M))
            idx = (np.arange(n[b] - m, n[b]) % M).astype(np.int64)
            out.append((k[b, idx].copy(), np.transpose(s[b, idx, 0], (0, 2, 1)).copy(),
                        np.transpose(s[b, idx, 1], (0, 2, 1)).copy(), int(n[b])))
        return out

    def state(self):
        return self.ST.copy_to_host()


def run_all(batches, nsteps, target_s=0.3):
    """vc2010_gpu.run_all (works with this Batch)."""
    g0.run_all(batches, nsteps, target_s)
