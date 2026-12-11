# 2026-10-02 model package: copy of channels_2026_09_24.py, kinetics unchanged (qt at 36 C as set by the
# user). Original unchanged.
"""
Ion channel kinetics for Layer 5 pyramidal cell model.
All kinetics from Hay et al. 2011 (ModelDB #139653).
Compiled with Numba JIT for performance.
"""
import numpy as np
import numba as nb

qt = 2.3**((36.0 - 21.0) / 10.0)

# ── Rate functions (Hay et al. 2011 kinetics) ──────────────────────────────

@nb.njit(cache=True)
def _efun(x):
    """Safe x/(exp(x)-1) helper."""
    if np.abs(x) < 1e-6:
        return 1.0 - x / 2.0
    return x / (np.exp(x) - 1.0)


# ── NaTa_t: Transient Na+ (fast) ───────────────────────────────────────────

@nb.njit(cache=True)
def NaTa_t_m_inf(v):
    # NaTa_t.mod: mInf = mAlpha/(mAlpha + mBeta), same alpha/beta as NaTa_t_m_tau
    a = 0.182 * _efun(-(v + 38.0) / 6.0) * 6.0
    b = 0.124 * _efun((v + 38.0) / 6.0) * 6.0
    return a / (a + b)

@nb.njit(cache=True)
def NaTa_t_m_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    a = 0.182 * _efun(-(v + 38.0) / 6.0) * 6.0
    b = 0.124 * _efun((v + 38.0) / 6.0) * 6.0
    tau = 1.0 / (a + b) / qt
    if tau < 0.001:
        tau = 0.001
    return tau

@nb.njit(cache=True)
def NaTa_t_h_inf(v):
    return 1.0 / (1.0 + np.exp((v + 66.0) / 6.0))

@nb.njit(cache=True)
def NaTa_t_h_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    a = 0.015 * _efun((v + 66.0) / 6.0) * 6.0
    b = 0.015 * _efun(-(v + 66.0) / 6.0) * 6.0
    tau = 1.0 / (a + b) / qt
    if tau < 0.001:
        tau = 0.001
    return tau


# ── Nap_Et2: Persistent Na+ ────────────────────────────────────────────────

@nb.njit(cache=True)
def Nap_Et2_m_inf(v):
    return 1.0 / (1.0 + np.exp(-(v + 52.6) / 4.6))

@nb.njit(cache=True)
def Nap_Et2_m_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    a = 0.182 * _efun(-(v + 38.0) / 6.0) * 6.0
    b = 0.124 * _efun((v + 38.0) / 6.0) * 6.0
    tau = 6.0 * (1.0 / (a + b)) / qt
    if tau < 0.001:
        tau = 0.001
    return tau

@nb.njit(cache=True)
def Nap_Et2_h_inf(v):
    return 1.0 / (1.0 + np.exp((v + 48.8) / 10.0))

@nb.njit(cache=True)
def Nap_Et2_h_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    a = 2.88e-6 * _efun((v + 17.0) / 4.63) * 4.63
    b = 6.94e-6 * _efun(-(v + 64.4) / 2.63) * 2.63
    tau = (1.0 / (a + b)) / qt
    if tau < 0.001:
        tau = 0.001
    return tau


# ── SKv3_1: Fast delayed rectifier K+ ──────────────────────────────────────

@nb.njit(cache=True)
def SKv3_1_m_inf(v):
    return 1.0 / (1.0 + np.exp(-(v - 18.7) / 9.7))

@nb.njit(cache=True)
def SKv3_1_m_tau(v):
    return 4.0 * (1.0 / (1.0 + np.exp(-(v + 46.56) / 44.14)))


# ── K_Pst: Persistent K+ ───────────────────────────────────────────────────

@nb.njit(cache=True)
def K_Pst_m_inf(v):
    return 1.0 / (1.0 + np.exp(-(v + 11.0) / 12.0))

@nb.njit(cache=True)
def K_Pst_m_tau(v):
    # K_Pst.mod: v shifted by +10 mV, piecewise at -50 mV (shifted)
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    w = v + 10.0
    if w < -50.0:
        tau = (1.25 + 175.03 * np.exp(0.026 * w)) / qt
    else:
        tau = (1.25 + 13.0 * np.exp(-0.026 * w)) / qt
    return tau

@nb.njit(cache=True)
def K_Pst_h_inf(v):
    return 1.0 / (1.0 + np.exp((v + 64.0) / 11.0))

@nb.njit(cache=True)
def K_Pst_h_tau(v):
    # K_Pst.mod: v shifted by +10 mV
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    w = v + 10.0
    tau = (360.0 + (1010.0 + 24.0 * (w + 55.0)) * np.exp(-((w + 75.0) / 48.0)**2)) / qt
    return tau


# ── K_Tst: Transient K+ ────────────────────────────────────────────────────

@nb.njit(cache=True)
def K_Tst_m_inf(v):
    return 1.0 / (1.0 + np.exp(-(v + 10.0) / 19.0))

@nb.njit(cache=True)
def K_Tst_m_tau(v):
    # K_Tst.mod: (v + 10) + 71 = v + 81
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    tau = (0.34 + 0.92 * np.exp(-((v + 81.0) / 59.0)**2)) / qt
    return tau

@nb.njit(cache=True)
def K_Tst_h_inf(v):
    return 1.0 / (1.0 + np.exp((v + 76.0) / 10.0))

@nb.njit(cache=True)
def K_Tst_h_tau(v):
    # K_Tst.mod: (v + 10) + 73 = v + 83
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    tau = (8.0 + 49.0 * np.exp(-((v + 83.0) / 23.0)**2)) / qt
    return tau


# ── Im: M-type K+ (slow, muscarinic) ───────────────────────────────────────

@nb.njit(cache=True)
def Im_m_inf(v):
    # Im.mod: mInf = mAlpha/(mAlpha + mBeta), same alpha/beta as Im_m_tau
    a = 3.3e-3 * np.exp(0.1 * (v + 35.0))
    b = 3.3e-3 * np.exp(-0.1 * (v + 35.0))
    return a / (a + b)

@nb.njit(cache=True)
def Im_m_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    a = 3.3e-3 * np.exp(0.1 * (v + 35.0))
    b = 3.3e-3 * np.exp(-0.1 * (v + 35.0))
    tau = 1.0 / (a + b) / qt
    return tau


# ── Ca_HVA: High-voltage-activated Ca2+ ────────────────────────────────────

@nb.njit(cache=True)
def Ca_HVA_m_inf(v):
    a = 0.055 * _efun(-(v + 27.0) / 3.8) * 3.8
    b = 0.94 * np.exp(-(v + 75.0) / 17.0)
    return a / (a + b)

@nb.njit(cache=True)
def Ca_HVA_m_tau(v):
    a = 0.055 * _efun(-(v + 27.0) / 3.8) * 3.8
    b = 0.94 * np.exp(-(v + 75.0) / 17.0)
    tau = 1.0 / (a + b)
    if tau < 0.001:
        tau = 0.001
    return tau

@nb.njit(cache=True)
def Ca_HVA_h_inf(v):
    a = 0.000457 * np.exp(-(v + 13.0) / 50.0)
    b = 0.0065 / (1.0 + np.exp(-(v + 15.0) / 28.0))
    return a / (a + b)

@nb.njit(cache=True)
def Ca_HVA_h_tau(v):
    a = 0.000457 * np.exp(-(v + 13.0) / 50.0)
    b = 0.0065 / (1.0 + np.exp(-(v + 15.0) / 28.0))
    tau = 1.0 / (a + b)
    if tau < 0.001:
        tau = 0.001
    return tau


# ── Ca_LVAst: Low-voltage-activated (T-type) Ca2+ ──────────────────────────

@nb.njit(cache=True)
def Ca_LVAst_m_inf(v):
    return 1.0 / (1.0 + np.exp(-(v + 40.0) / 6.0))

@nb.njit(cache=True)
def Ca_LVAst_m_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    tau = (5.0 + 20.0 / (1.0 + np.exp((v + 35.0) / 5.0))) / qt
    if tau < 0.001:
        tau = 0.001
    return tau

@nb.njit(cache=True)
def Ca_LVAst_h_inf(v):
    return 1.0 / (1.0 + np.exp((v + 90.0) / 6.4))

@nb.njit(cache=True)
def Ca_LVAst_h_tau(v):
    # qt = 2.3**((34.0 - 21.0) / 10.0)
    tau = (20.0 + 50.0 / (1.0 + np.exp((v + 50.0) / 7.0))) / qt
    if tau < 0.001:
        tau = 0.001
    return tau


# ── Ih: HCN (hyperpolarization-activated cation) ───────────────────────────

@nb.njit(cache=True)
def Ih_m_inf(v):
    # Ih.mod (Kole et al. 2006): mAlpha = 0.001*6.43*(v+154.9)/(exp((v+154.9)/11.9)-1), mBeta = 0.001*193*exp(v/33.1)
    a = 0.00643 * _efun((v + 154.9) / 11.9) * 11.9
    b = 0.193 * np.exp(v / 33.1)
    return a / (a + b)

@nb.njit(cache=True)
def Ih_m_tau(v):
    # Ih.mod: mTau = 1/(mAlpha + mBeta), no temperature factor
    a = 0.00643 * _efun((v + 154.9) / 11.9) * 11.9
    b = 0.193 * np.exp(v / 33.1)
    tau = 1.0 / (a + b)
    return tau


# ── SK_E2: Ca2+-dependent K+ (SK) ──────────────────────────────────────────

@nb.njit(cache=True)
def SK_E2_z_inf(ca):
    """ca in mM."""
    if ca <= 0.0:
        return 0.0
    frac = (ca / 0.00043)**4.8
    return frac / (1.0 + frac)

@nb.njit(cache=True)
def SK_E2_z_tau(ca):
    return 1.0  # ms


# ── Nernst equation for calcium ─────────────────────────────────────────────

@nb.njit(cache=True)
def nernst_ca(ca_i, ca_o=2.0, T=309.15):
    """Nernst potential for Ca2+ (z=2). ca in mM. Returns mV."""
    R = 8.314  # J/(mol·K)
    F = 96485.0  # C/mol
    if ca_i <= 0.0:
        ca_i = 1e-10
    return (R * T / (2.0 * F)) * np.log(ca_o / ca_i) * 1000.0


# ── Vectorized gate update (Rush-Larsen) for all gates in a compartment ────

@nb.njit(cache=True)
def rush_larsen(gate, inf, tau, dt):
    """Exponential Euler (Rush-Larsen) update."""
    return inf + (gate - inf) * np.exp(-dt / tau)
