#!/usr/bin/env python3
"""Noise variant of the GPU burn-in STDP module, for step 9 with STDP (2026-10-27; written by tools/make_stdp_modules.py
from the files and sha1 sums below; do not edit by hand).

Assembled as tools/make_noise_module.py assembles vc2010_gpu_noise.py, with the same edits (its EDITS) and
the same verbatim copy of the generator, but from vc2010_gpu_burnin_stdp.py: the kernel is the STDP burn-in
kernel with the compile-time switch noise (noise=True: OU noise at every cell's clamp, see vc2010_gpu_noise;
noise=False: the STDP burn-in kernel's code path), and NoiseBatch passes the STDP arguments.
Sources: vc2010_gpu_burnin_stdp.py sha1 f2529f6a5f6d286d9a53fe9fdc022bda7f4d699b; simulator_gpu.py sha1 9a96b9d8ea4afcc7c8c66d4ff5dd2c40f0950f8d.
Use the GPU environment (environment/README.md): NUMBA_CACHE_DIR=<temp> python -B ...
"""
import math

import numpy as np
from numba import cuda, float64, int32, int64

import vc2010_gpu_burnin_stdp as gb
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



# ---- 2026-10-21: verbatim from TI_pyramidal simulator_gpu.py
# numpy legacy MT19937 + polar Gaussian (RandomState.randn); the generator state of simulation r is key[r, 0:624]


@cuda.jit(device=True)
def _mt_next(key, r, pos):
    if pos >= 624:
        for i in range(227):
            y = (key[r, i] & 0x80000000) | (key[r, i + 1] & 0x7fffffff)
            key[r, i] = key[r, i + 397] ^ (y >> 1) ^ (0x9908b0df if (y & 1) else 0)
        for i in range(227, 623):
            y = (key[r, i] & 0x80000000) | (key[r, i + 1] & 0x7fffffff)
            key[r, i] = key[r, i - 227] ^ (y >> 1) ^ (0x9908b0df if (y & 1) else 0)
        y = (key[r, 623] & 0x80000000) | (key[r, 0] & 0x7fffffff)
        key[r, 623] = key[r, 396] ^ (y >> 1) ^ (0x9908b0df if (y & 1) else 0)
        pos = 0
    y = int64(key[r, pos])
    pos += 1
    y ^= (y >> 11)
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= (y >> 18)
    return y, pos


@cuda.jit(device=True)
def _mt_double(key, r, pos):
    a, pos = _mt_next(key, r, pos)
    c, pos = _mt_next(key, r, pos)
    return ((a >> 5) * 67108864.0 + (c >> 6)) / 9007199254740992.0, pos


@cuda.jit(device=True)
def _gauss(key, r, pos, hg, gs):
    """legacy_gauss: returns (sample, pos, has_gauss, gauss)."""
    if hg != 0:
        return gs, pos, 0, 0.0
    while True:
        d1, pos = _mt_double(key, r, pos)
        d2, pos = _mt_double(key, r, pos)
        x1 = 2.0 * d1 - 1.0
        x2 = 2.0 * d2 - 1.0
        r2 = x1 * x1 + x2 * x2
        if not (r2 >= 1.0 or r2 == 0.0):
            break
    f = math.sqrt(-2.0 * math.log(r2) / r2)
    return f * x2, pos, 1, f * x1


@cuda.jit
def _white_kernel(key, mpos, hasg, gss, out, nk, B):
    """White Gaussian samples out[b, k] with the simulation kernel's generator (for checks against randn)."""
    b = cuda.grid(1)
    if b < B:
        pos, hg, gs = mpos[b], hasg[b], gss[b]
        for k in range(nk):
            w, pos, hg, gs = _gauss(key, b, pos, hg, gs)
            out[b, k] = w


# ---------------------------------------------------------------------------------------------------------------



def _rng_states(seeds):
    """RandomState(seed).get_state() for each seed (None: an unseeded RandomState, as the CPU code)."""
    B = len(seeds)
    key = np.empty((B, 624), dtype=np.uint32)
    pos = np.empty(B, dtype=np.int64)
    hg = np.empty(B, dtype=np.int64)
    gs = np.empty(B, dtype=np.float64)
    for b, sd in enumerate(seeds):
        st = (np.random.RandomState(sd) if sd is not None else np.random.RandomState()).get_state()
        key[b], pos[b], hg[b], gs[b] = st[1], st[2], st[3], st[4]
    return key, pos, hg, gs


def gpu_randn(seeds, n):
    """np.random.RandomState(seed).randn(n) for each seed, from the simulation kernel's generator (rows = seeds)."""
    key, pos, hg, gs = _rng_states(seeds)
    B = len(seeds)
    out = cuda.device_array((B, n), dtype=np.float64)
    _white_kernel[(B + 63) // 64, 64](cuda.to_device(key), cuda.to_device(pos),
                                                          cuda.to_device(hg), cuda.to_device(gs), out, n, B)
    return out.copy_to_host()

# ---- end of the verbatim copy


def _make_kernel(capture, noise):
    PSH = (NCV, NMAX) if capture else (1, 1)

    @cuda.jit
    def kernel(nsteps, dt, step0, NP, NI, XWP, XWI, XWW, CHP, CHI, NSP_, NSI, NGP, NGI, CI, CSP, INP, INI, SYNP,
               SYNK, GFP, SDEC, NCW, NCD, NCS, NCPRE, TNA, TKV, TKM, TCA, TAR, TCAT, GL, SP, ICA, T, ST, SS, NS,
               EEX, EIP, EII, EAP, EAM, EWX, EW, EPRE, EPOST, stdp, edec,
               FLAG, SPN, SPT, SNAP0, SNAP1, QT, QK, QH, QN, ERR, PREV, CAPN, CAPK, CAPS, KEY, MPOS, HASG,
               GSS, OU, FIRST, c_n, dec_n):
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
        nz_on = False                                  # 2026-10-21: OU noise at this clamp (noise kernel)
        nz_r = b * C + c
        nz_pos = 0
        nz_hg = 0
        nz_gs = 0.0
        nz_ou = 0.0
        nz_first = 0
        if noise and own and i == CI[c, 3]:
            nz_on = True
            nz_pos = MPOS[nz_r]
            nz_hg = HASG[nz_r]
            nz_gs = GSS[nz_r]
            nz_ou = OU[nz_r]
            nz_first = FIRST[nz_r]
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
                    if noise:                          # 2026-10-21: clamp + noise (TI_pyramidal: i_inject + noise)
                        if nz_on:
                            nz_w, nz_pos, nz_hg, nz_gs = _gauss(KEY, nz_r, nz_pos, nz_hg, nz_gs)
                            if nz_first != 0:
                                nz_ou = c_n * nz_w
                                nz_first = 0
                            else:
                                nz_ou = dec_n * nz_ou + c_n * nz_w
                            if t < ic_end and t >= ic_del:
                                rhs += (ic_amp + nz_ou) * (1.e2 / area)
                    elif ic_amp != 0.0:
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
        if nz_on:                                      # 2026-10-21: generator and noise state
            MPOS[nz_r] = nz_pos
            HASG[nz_r] = nz_hg
            GSS[nz_r] = nz_gs
            OU[nz_r] = nz_ou
            FIRST[nz_r] = nz_first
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


def kernel(capture, noise):
    k = (bool(capture), bool(noise))
    if k not in _KERNELS:
        _KERNELS[k] = _make_kernel(*k)
    return _KERNELS[k]


class NoiseBatch(gb.Batch):
    """vc2010_gpu_burnin_stdp.Batch (clamp at soma(0.5) of every cell, amplitudes ICA[sim, cell], no capture)
    with this module's kernel. noise=True: OU noise (noise_amp nA, noise_tau ms) on every cell's clamp; call
    set_noise_seeds before the first launch and whenever the noise restarts (TI_pyramidal: each run_simulation
    call). noise=False: the burn-in kernel's code path."""

    def __init__(self, sp, B, dt, noise_amp, noise_tau, noise=True, maxspk=8192, qcap=512, stdp_par=None):
        super().__init__(sp, B, dt, capture=False, maxspk=maxspk, qcap=qcap, stdp_par=stdp_par)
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
                                                   self.ST, self.SS, self.NS, *self.stdp_static, self.EW,
                                                   self.EPRE, self.EPOST, self.stdp_on, self.edec, self.FLAG,
                                                   self.SPN, self.SPT, self.SNAP0, self.SNAP1, self.QT, self.QK,
                                                   self.QH, self.QN, self.ERR, self.PREV, self.CAPN, self.CAPK,
                                                   self.CAPS, self.KEY, self.MPOS, self.HASG, self.GSS, self.OU,
                                                   self.FIRST, self.c_n, self.dec_n)
        self.step += n
