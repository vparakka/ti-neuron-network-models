"""
Validation of the 2026-10-02 model package against Hay et al. 2011 (PLoS Comput Biol 7(7): e1002107), Table 1
(user requests 2026-10-02: "Re-validate against Hay's Table 1 targets: spike peak, AHP depth and the f-I curve"
and "it would then also need Hay's BAC-firing targets, Table 1's right-hand columns"; pass rule chosen by the
user: within 3 SD. Hay: "we selected as acceptable models ones that had all feature values within 2-3
experimental standard deviations from the corresponding experimental mean").

Spikes are counted by the package's somatic detector (simulator: upward crossing of V_THRESH at
DETECT_COMP, REFRACTORY ms after the last counted spike), applied to the recorded somatic voltage.

1. Perisomatic step current firing (Table 1, left columns). Protocol as Hay's ModelDB
   simulationcode/Step_current_firing.hoc (v_init = -80 mV, del = 700 ms, dur = 2000 ms): init_state at
   V0 = -80 mV, 0.7 s at rest, then a 2 s somatic step.
   Reference current: Hay normalised each cell's f-I curve "by defining a 'reference frequency' of 15 Hz ...
   with the corresponding reference step current that produced this frequency. We then selected two additional
   normalized current amplitudes ... (which were 78% and 190% of the reference current)". Here I_ref = the
   smallest current (bisection to I_TOL) whose 2 s step gives at least REF_SPIKES = 29 spikes (14.5 Hz, the
   Table 1 mean at the reference frequency); the features are measured at 0.78, 1.0 and 1.9 x I_ref.
   Gated features (the AHP definitions are Hay's, Methods "Features of perisomatic step current firing"; Hay defines
   spike frequency and AP peak only by reference to [36], not in our sources, so their rules here are ours):
     freq      spikes in the 2 s step / 2 s
     AP_peak   mean somatic peak voltage of the spikes (peak = maximum within 3 ms after the detector crossing)
     fast_AHP  mean over ISIs of the minimum V in the first 5 ms after the spike peak
     slow_AHP  mean over ISIs of the minimum V from 5 ms after the peak to the next spike
               ("Mean fast and slow after-hyperpolarization (AHP) depth: the minimum voltage between two spikes
               in the train ... fast and slow, which correspond approximately to before and after the first 5 ms
               of the ISI")
   Reported, not gated: slow_AHP_time ("the time (relative to the ISI duration) of the minimum of the slow
   AHP"), ISI_CV (SD/mean of the ISIs; Hay's printed equation e080 reads ISImean/ISISD, which cannot give
   Table 1's values of about 0.1, so SD/mean is used), AI (adaptation index: mean of (ISI_n+1 - ISI_n) /
   (ISI_n+1 + ISI_n); Hay refers to [36] for it, which is not in our sources), burst_ISI ("the length (in ms) of
   the ISI between the first two spikes"), latency (first spike after step onset) and AP_halfwidth (our
   definition, used for every spike: duration above half-way between the spike's base, the lowest voltage in the
   10 ms before its detector crossing or since the previous spike, and its peak; Hay's definition is in his
   reference [36], not in our sources. A dV/dt threshold is not used: during the 1.9 nA pulse the soma charges at
   more than 100 mV/ms, so a derivative threshold would mark the pulse onset).
   The reference-level frequency passes by construction (I_ref is defined by it); only the 78% and 190% levels
   test the shape of the f-I curve. run_all also reports, ungated, the frequency at the absolute currents Hay's
   model was run at (Step_current_firing.hoc: 0.619, 0.793 and 1.507 nA).

2. BAC firing (Table 1, right columns). Protocols as Hay's simulationcode/BAC_firing.hoc: v_init = -80 mV,
   somatic pulse 1.9 nA from 295 ms for 5 ms; EPSP-like current (epsp.mod: rise tau0 0.5 ms, decay tau1 5 ms,
   peak Imax 0.5 nA) from 300 ms (BACdt = 5) at the apical site 620 um from the soma; tstop 600 ms.
   Experiments: 'BAP' (somatic pulse only) and 'BAC' (pulse + EPSP).
   Sites are path distances from the start of the apical trunk, as in Hay's code (locateSites runs
   `apic distance()`, origin apic[0](0); cell['apical_origin'] gives that point's distance from the soma centre).
   The EPSP current goes into the compartment that contains the 620 um site (NEURON places a point process at the
   centre of the segment that contains it). Dendritic voltages at 620 and 800 um are linearly
   interpolated between the two compartment centres that bracket the site along the apical path (at a branch
   point, the child with the larger diameter, as BAC_firing.hoc picks the site of largest diameter); the values
   at the nearest compartment centres are reported too.
   Reported only (used by tune as a search aid, not gated): bap_dend_width_620, the time the 620 um site
   stays above -55 mV in the 'BAP' experiment (a BAP alone should not set off a dendritic Ca2+ plateau).
   Gated features (definitions from Hay's Methods, "Features of BAC firing", where given):
     soma_ap_count   'BAP': somatic spikes ("ensuring exactly one spike for a brief suprathreshold pulse"); exact
     ap_peak         'BAP': somatic peak voltage of that spike
     ap_halfwidth    'BAP': half-width of that spike (definition as above)
     bap_620, bap_800 'BAP': peak dendritic voltage minus the pre-pulse voltage at 620 and 800 um, within the
                     back-propagating AP only: from the pulse onset to 5 ms after the first somatic spike's peak
                     (or to a second somatic crossing, if earlier). The maximum over the whole run is reported too.
     bac_ap_count    'BAC': somatic spikes ("strictly ensuring a burst of three somatic APs"); exact
     bac_mean_isi    'BAC': "the average ISI of the somatic APs during BAC firing"
     bac_ahp_depth   'BAC': mean over the burst's ISIs of the minimum somatic voltage between two spikes (our
                     definition, by analogy with the step-current AHP; Hay gives none for BAC firing)
     bac_ap_peak     'BAC': mean somatic peak of the burst's spikes, against the same Table 1 'Somatic AP peak'
                     target (Text S2: objective (4) is "the somatic features (AP peak, AHP depth and ISI) during
                     somatic and dendritic stimulation")
     ca_spike_peak   'BAC': "the maximum dendritic voltage during the Ca2+ spike in the distal trunk", at 620 um
                     after the EPSP onset
     ca_spike_width  'BAC': "computed at the base of the spike (-55 mV)": duration of the episode above -55 mV at
                     620 um that contains ca_spike_peak
Pass: |model - mean| <= N_SD x SD for every gated feature (counts must equal the target exactly, SD = 0).
"""
import time
import numpy as np
import numba as nb

from cell import build_cell, init_state
from simulator import run_simulation, step, DETECT_COMP, V_THRESH, REFRACTORY

N_SD = 3.0

# Hay et al. 2011, Table 1 (mean, SD): perisomatic step current firing at the low, reference (15 Hz) and high
# frequency (78%, 100% and 190% of the reference current)
STEP_TARGETS = {
    'freq':          ((9.0, 0.88), (14.5, 0.56), (22.5, 2.22)),
    'AI':            ((0.0036, 0.0091), (0.0023, 0.0056), (0.0046, 0.0026)),
    'ISI_CV':        ((0.1204, 0.0321), (0.1083, 0.0368), (0.0954, 0.0140)),
    'burst_ISI':     ((57.75, 33.48), (6.625, 8.65), (5.38, 0.83)),
    'latency':       ((43.25, 7.32), (19.13, 7.31), (7.25, 1.0)),
    'AP_peak':       ((26.23, 4.97), (16.52, 6.11), (16.44, 6.93)),
    'fast_AHP':      ((-51.95, 5.82), (-54.19, 5.57), (-56.56, 3.58)),
    'slow_AHP':      ((-58.04, 4.58), (-60.51, 4.67), (-59.99, 3.92)),
    'slow_AHP_time': ((0.238, 0.030), (0.279, 0.027), (0.213, 0.037)),
    'AP_halfwidth':  ((1.31, 0.17), (1.38, 0.28), (1.86, 0.41)),
}
STEP_GATED = ('freq', 'AP_peak', 'fast_AHP', 'slow_AHP')
LEVELS = (0.78, 1.0, 1.9)
LEVEL_NAMES = ('low (78%)', 'ref (100%)', 'high (190%)')

# Hay et al. 2011, Table 1: features of BAC firing (mean, SD)
BAC_TARGETS = {
    'ca_spike_peak':  (6.73, 2.54),
    'ca_spike_width': (37.43, 1.27),
    'bac_ap_count':   (3, 0),
    'bac_mean_isi':   (9.9, 0.85),
    'bac_ahp_depth':  (-65.0, 4.0),
    'ap_peak':        (25.0, 5.0),
    'bac_ap_peak':    (25.0, 5.0),    # same Table 1 row, objective (4) of Text S2
    'ap_halfwidth':   (2.0, 0.5),
    'soma_ap_count':  (1, 0),
    'bap_620':        (45.0, 10.0),
    'bap_800':        (36.0, 9.33),
}

# Step_current_firing.hoc: v_init = -80, st1.del = 700, st1.dur = 2000
V_INIT = -80.0
STEP_DEL = 0.7          # s
STEP_DUR = 2.0          # s
REF_SPIKES = 29         # 14.5 Hz x 2 s
I_TOL = 1e-3            # nA
I_MAX = 8.0             # nA, largest current tried for I_ref
# BAC_firing.hoc: v_init = -80, squareAmp = 1.9, st1.del = 295, st1.dur = 5, BACdt = 5, risetau = 0.5,
# decaytau = 5, Imax = 0.5, distalpoint = 620, tstop = 600; BAP feature sites 620 and 800 um (Hay Methods)
BAC = dict(soma_amp=1.9, soma_on=295.0, soma_dur=5.0, epsp_onset=300.0, tau0=0.5, tau1=5.0, imax=0.5,
           site=620.0, tstop=600.0)
BAP_SITES = (620.0, 800.0)
BAP_WINDOW = 5.0        # ms after the first somatic spike's peak
CA_BASE = -55.0         # mV
HW_BASE_WINDOW = 10.0   # ms before the crossing in which the spike's base (lowest V) is taken
HAY_STEP_CURRENTS = (0.619, 0.793, 1.507)   # nA, Step_current_firing.hoc (78%, 100%, 190%)


# ----------------------------------------------------------------------------------------- protocols
@nb.njit
def _run_protocol(state, n_comp, area, axial_g, parent, cm, gbar, E_Na, E_K, E_h, E_pas, ca_gamma, ca_tau,
                  dt, n_steps, soma_amp, soma_on, soma_off, dend_comp, epsp_amp, epsp_onset, tau0, tau1):
    """No field. Somatic pulse soma_amp (nA) for soma_on <= t < soma_off (ms) and, at dend_comp, the epsp.mod
    current epsp_amp * (exp(-x/tau1) - exp(-x/tau0)), x = t - epsp_onset >= 0 (epsp_amp already includes
    epsp.mod's peak normalisation). Returns the membrane voltage of every compartment after each step."""
    vext = np.zeros(n_comp)
    i_ext = np.zeros(n_comp)
    out = np.empty((n_steps, n_comp))
    for k in range(n_steps):
        t = k * dt
        i_s = soma_amp if (t >= soma_on and t < soma_off) else 0.0
        if epsp_amp != 0.0 and t >= epsp_onset:
            x = t - epsp_onset
            i_ext[dend_comp] = epsp_amp * (np.exp(-x / tau1) - np.exp(-x / tau0))
        state = step(state, n_comp, area, axial_g, parent, cm, gbar, E_Na, E_K, E_h, E_pas, vext, dt,
                     i_s, 0, ca_gamma, ca_tau, i_ext)
        for i in range(n_comp):
            out[k, i] = state[i, 0]
    return out


def epsp_peak_factor(tau0, tau1):
    """epsp.mod: tpeak = tau0*tau1*log(tau0/tau1)/(tau0-tau1); adjust = 1/((1-exp(-tpeak/tau0))-(1-exp(-tpeak/tau1)))."""
    tpeak = tau0 * tau1 * np.log(tau0 / tau1) / (tau0 - tau1)
    return 1.0 / ((1.0 - np.exp(-tpeak / tau0)) - (1.0 - np.exp(-tpeak / tau1)))


def detect(v, t):
    """The package's detector on a recorded somatic trace: upward crossings of V_THRESH, REFRACTORY apart (ms)."""
    up = np.flatnonzero((v[:-1] <= V_THRESH) & (v[1:] > V_THRESH)) + 1
    out, last = [], -1e30
    for k in up:
        if t[k] - last >= REFRACTORY:
            out.append(k)
            last = t[k]
    return np.array(out, dtype=int)


def apical_path(cell):
    """Compartments from the soma along the apical trunk and, at each branch point, the widest child."""
    parent, region, diam = cell['parent'], cell['region'], cell['diam']
    path, cur = [0], 0
    while True:
        kids = [j for j in range(cell['n_comp']) if parent[j] == cur and region[j] in (2, 3)]
        if not kids:
            return path
        cur = max(kids, key=lambda j: diam[j])
        path.append(cur)


def _from_soma_centre(cell, dist):
    """Hay's apical site distance (from the trunk start, apic[0](0)) -> path distance from the soma centre."""
    return dist + cell['apical_origin']


def site_weights(cell, dist):
    """((comp_a, w_a), (comp_b, w_b)) for linear interpolation at Hay's apical distance dist (um) along apical_path."""
    path = apical_path(cell)
    d = cell['path_dist'][path]
    dist = _from_soma_centre(cell, dist)
    k = int(np.searchsorted(d, dist))
    if k == 0 or k >= len(path):
        raise ValueError(f"site {dist} um is outside the apical path {d}")
    a, b = path[k - 1], path[k]
    w = (dist - d[k - 1]) / (d[k] - d[k - 1])
    return (a, 1.0 - w), (b, w)


def containing_comp(cell, dist):
    """The apical-path compartment whose extent contains Hay's apical distance dist."""
    dist = _from_soma_centre(cell, dist)
    for c in apical_path(cell)[1:]:
        half = cell['length'][c] / 2.0
        if cell['path_dist'][c] - half <= dist <= cell['path_dist'][c] + half:
            return c
    raise ValueError(f"no compartment contains {dist} um")


def nearest_comp(cell, dist):
    path = apical_path(cell)
    dist = _from_soma_centre(cell, dist)
    return path[int(np.argmin(np.abs(cell['path_dist'][path] - dist)))]


def _halfwidth(v, t, k_cross, k_peak, dt, k_prev=None):
    """Our AP half-width definition (see the module docstring): duration above half-way between the spike's base
    (lowest V in the HW_BASE_WINDOW ms before the crossing, or since the previous spike's crossing k_prev) and its
    peak."""
    k0 = max(0, k_cross - int(round(HW_BASE_WINDOW / dt)))
    if k_prev is not None:
        k0 = max(k0, k_prev + 1)
    if k0 >= k_cross:
        return np.nan
    base = v[k0:k_cross].min()
    half = base + (v[k_peak] - base) / 2.0
    above = v > half
    a = k_peak
    while a > 0 and above[a - 1]:
        a -= 1
    b = k_peak
    while b < len(v) - 1 and above[b + 1]:
        b += 1
    return t[b] - t[a] + dt


# ----------------------------------------------------------------------------------------- step current
def rest_before_step(cell, dt):
    st = init_state(cell, V0=V_INIT)
    return run_simulation(cell, E_field=0.0, duration=STEP_DEL, dt=dt, rec_every=0, state=st)['final_state']


def step_run(cell, rest, i_inj, dt, record=False):
    r = run_simulation(cell, E_field=0.0, duration=STEP_DUR, dt=dt, rec_every=1 if record else 0,
                       state=rest.copy(), i_inject=float(i_inj), inject_comp=0)
    return r


def step_count(cell, rest, i_inj, dt):
    return len(step_run(cell, rest, i_inj, dt)['spike_times'])


def find_i_ref(cell, rest, dt, count_fn=None):
    """Smallest current (to I_TOL) with >= REF_SPIKES spikes in the 2 s step, by bracketing then bisection.
    Returns (i_ref, n_spikes at i_ref, list of (current, count) tried)."""
    count_fn = count_fn or (lambda i: step_count(cell, rest, i, dt))
    tried = []
    lo, hi = 0.0, 0.25
    while True:
        n = count_fn(hi)
        tried.append((hi, n))
        if n >= REF_SPIKES:
            break
        lo = hi
        hi *= 2.0
        if hi > I_MAX:
            return np.nan, 0, tried
    n_hi = n
    while hi - lo > I_TOL:
        mid = 0.5 * (lo + hi)
        n = count_fn(mid)
        tried.append((mid, n))
        if n >= REF_SPIKES:
            hi, n_hi = mid, n
        else:
            lo = mid
    return hi, n_hi, tried


def step_features(r, dt):
    """Table 1 step-current features from one 2 s step (run_simulation result with rec_every = 1)."""
    v = r['soma_v']
    t = r['soma_t'] + dt          # soma_t is the step's start; v is the voltage at its end
    ks = detect(v, t)
    f = dict(freq=len(ks) / STEP_DUR, n_spikes=len(ks))
    if len(ks) == 0:
        return f
    w3 = int(round(3.0 / dt))
    kp = np.array([k + int(np.argmax(v[k:k + w3])) for k in ks])
    f['AP_peak'] = float(np.mean(v[kp]))
    f['latency'] = float(t[ks[0]])
    hw = [_halfwidth(v, t, k, p, dt, ks[j - 1] if j else None) for j, (k, p) in enumerate(zip(ks, kp))]
    f['AP_halfwidth'] = float(np.nanmean(hw)) if np.any(np.isfinite(hw)) else np.nan
    if len(ks) >= 2:
        isi = np.diff(t[ks])
        f['burst_ISI'] = float(isi[0])
        f['ISI_CV'] = float(np.std(isi) / np.mean(isi))
        f['AI'] = float(np.mean((isi[1:] - isi[:-1]) / (isi[1:] + isi[:-1]))) if len(isi) >= 2 else np.nan
        w5 = int(round(5.0 / dt))
        fast, slow, slow_t = [], [], []
        for j in range(len(ks) - 1):
            a, b = kp[j], ks[j + 1]
            fseg = v[a + 1:min(a + w5, b) + 1]
            if fseg.size:
                fast.append(fseg.min())
            if a + w5 < b:
                sseg = v[a + w5:b]
                k_min = a + w5 + int(np.argmin(sseg))
                slow.append(v[k_min])
                slow_t.append((t[k_min] - t[ks[j]]) / (t[ks[j + 1]] - t[ks[j]]))
        f['fast_AHP'] = float(np.mean(fast)) if fast else np.nan
        f['slow_AHP'] = float(np.mean(slow)) if slow else np.nan
        f['slow_AHP_time'] = float(np.mean(slow_t)) if slow_t else np.nan
    return f


# ----------------------------------------------------------------------------------------- BAC firing
def bac_run(cell, dt, epsp=True, soma=True):
    """Run Hay's 'BAC' (epsp and soma) or 'BAP' (soma only) experiment; returns (t in ms, V (n_t, n_comp))."""
    st = init_state(cell, V0=V_INIT)
    n_steps = int(round(BAC['tstop'] / dt))
    dend = containing_comp(cell, BAC['site'])
    amp = BAC['imax'] * epsp_peak_factor(BAC['tau0'], BAC['tau1']) if epsp else 0.0
    V = _run_protocol(st, cell['n_comp'], cell['area'], cell['axial_g'], cell['parent'], cell['cm'], cell['gbar'],
                      cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'], cell['ca_gamma'], cell['ca_tau'],
                      dt, n_steps, BAC['soma_amp'] if soma else 0.0, BAC['soma_on'],
                      BAC['soma_on'] + BAC['soma_dur'], dend, amp, BAC['epsp_onset'], BAC['tau0'], BAC['tau1'])
    t = (np.arange(n_steps) + 1) * dt
    return t, V


def site_v(cell, V, dist):
    (a, wa), (b, wb) = site_weights(cell, dist)
    return wa * V[:, a] + wb * V[:, b]


def bac_features(cell, dt):
    f = {}
    # 'BAP': somatic pulse only
    t, V = bac_run(cell, dt, epsp=False)
    k0 = int(np.searchsorted(t, BAC['soma_on'])) - 1
    vs = V[:, 0]
    ks = detect(vs, t)
    ks = ks[t[ks] >= BAC['soma_on']]
    f['soma_ap_count'] = len(ks)
    if len(ks):
        kp = ks[0] + int(np.argmax(vs[ks[0]:ks[0] + int(round(3.0 / dt))]))
        f['ap_peak'] = float(vs[kp])
        f['ap_halfwidth'] = float(_halfwidth(vs, t, ks[0], kp, dt))
    vd620 = site_v(cell, V, BAC['site'])
    f['bap_dend_width_620'] = float(np.sum(vd620[k0:] > CA_BASE) * dt)   # reported only (search aid)
    k1 = len(t)
    if len(ks):
        k1 = min(len(t), kp + int(round(BAP_WINDOW / dt)) + 1)
        if len(ks) > 1:
            k1 = min(k1, ks[1])
    for site in BAP_SITES:
        vd = site_v(cell, V, site)
        f[f'bap_{int(site)}'] = float(vd[k0:k1].max() - vd[k0])
        f[f'bap_{int(site)}_whole_run'] = float(vd[k0:].max() - vd[k0])      # reported only
        c = nearest_comp(cell, site)
        f[f'bap_{int(site)}_nearest_comp'] = (int(c), float(V[k0:k1, c].max() - V[k0, c]))
    # 'BAC': pulse + EPSP
    t, V = bac_run(cell, dt, epsp=True)
    vs = V[:, 0]
    ks = detect(vs, t)
    ks = ks[t[ks] >= BAC['soma_on']]
    f['bac_ap_count'] = len(ks)
    if len(ks):
        w3 = int(round(3.0 / dt))
        f['bac_ap_peak'] = float(np.mean([vs[k:k + w3].max() for k in ks]))
    if len(ks) >= 2:
        f['bac_mean_isi'] = float(np.mean(np.diff(t[ks])))
        f['bac_ahp_depth'] = float(np.mean([vs[a:b].min() for a, b in zip(ks[:-1], ks[1:])]))
        f['bac_ahp_after_burst'] = float(vs[ks[-1]:].min())   # reported only
    vd = site_v(cell, V, BAC['site'])
    ke = int(np.searchsorted(t, BAC['epsp_onset']))
    kp = ke + int(np.argmax(vd[ke:]))
    f['ca_spike_peak'] = float(vd[kp])
    above = vd > CA_BASE
    if above[kp]:
        a, b = kp, kp
        while a > 0 and above[a - 1]:
            a -= 1
        while b < len(vd) - 1 and above[b + 1]:
            b += 1
        f['ca_spike_width'] = float(t[b] - t[a] + dt)
    else:
        f['ca_spike_width'] = 0.0
    f['dend_comp'] = containing_comp(cell, BAC['site'])
    return f


# ----------------------------------------------------------------------------------------- scoring
def zscore(value, mean, sd):
    if value is None or not np.isfinite(value):
        return np.inf
    if sd == 0:
        return 0.0 if value == mean else np.inf
    return abs(value - mean) / sd


def evaluate(cell, dt, count_fn=None, with_bac=True, with_step=True):
    """All features and z-scores. Returns dict(step=..., bac=..., worst=..., passed=...)."""
    res = dict(dt=dt)
    worst = 0.0
    fails = []
    if with_step:
        rest = rest_before_step(cell, dt)
        i_ref, n_ref, tried = find_i_ref(cell, rest, dt, count_fn)
        res['i_ref'], res['i_ref_spikes'], res['i_ref_tried'] = i_ref, n_ref, tried
        levels = []
        for lv in LEVELS:
            if not np.isfinite(i_ref):
                levels.append(dict(current=np.nan))
                continue
            r = step_run(cell, rest, lv * i_ref, dt, record=True)
            ft = step_features(r, dt)
            ft['current'] = lv * i_ref
            levels.append(ft)
        res['levels'] = levels
        z = {}
        for name, targets in STEP_TARGETS.items():
            for j, (m, s) in enumerate(targets):
                val = levels[j].get(name, np.nan)
                z[(name, j)] = zscore(val, m, s)
                if name in STEP_GATED:
                    worst = max(worst, z[(name, j)])
                    if z[(name, j)] > N_SD:
                        fails.append(f'{name} {LEVEL_NAMES[j]}')
        res['step_z'] = z
    if with_bac:
        bf = bac_features(cell, dt)
        res['bac'] = bf
        zb = {}
        for name, (m, s) in BAC_TARGETS.items():
            zb[name] = zscore(bf.get(name, np.nan), m, s)
            worst = max(worst, zb[name])
            if zb[name] > N_SD:
                fails.append(name)
        res['bac_z'] = zb
    res['worst_z'] = worst
    res['fails'] = fails
    res['passed'] = len(fails) == 0
    return res


def report(res):
    """Print the validation table."""
    lines = []
    if 'levels' in res:
        lines.append(f"  Reference current (>= {REF_SPIKES} spikes in 2 s): {res['i_ref']:.4f} nA "
                     f"({res['i_ref_spikes']} spikes)")
        lines.append(f"  {'feature':14s} " + ' '.join(f'{n:>26s}' for n in LEVEL_NAMES))
        for name, targets in STEP_TARGETS.items():
            cells = []
            for j, (m, s) in enumerate(targets):
                val = res['levels'][j].get(name, np.nan)
                z = res['step_z'][(name, j)]
                cells.append(f'{val:9.4g} vs {m:.4g}±{s:.3g} z{z:4.1f}')
            gate = '*' if name in STEP_GATED else ' '
            lines.append(f"  {name:13s}{gate} " + ' '.join(f'{c:>26s}' for c in cells))
        lines.append("  (* gated; currents: " + ', '.join(f"{lv['current']:.4f}" for lv in res['levels']) + " nA)")
    if 'bac' in res:
        b = res['bac']
        for name, (m, s) in BAC_TARGETS.items():
            val = b.get(name, np.nan)
            lines.append(f"  {name:15s}* {val:9.4g} vs {m:.4g}±{s:.3g}   z {res['bac_z'][name]:4.1f}")
        lines.append(f"  (BAP at the nearest compartment centres: 620 um -> comp {b['bap_620_nearest_comp'][0]} "
                     f"{b['bap_620_nearest_comp'][1]:.1f} mV, 800 um -> comp {b['bap_800_nearest_comp'][0]} "
                     f"{b['bap_800_nearest_comp'][1]:.1f} mV; EPSP into comp {b['dend_comp']}; "
                     f"AHP after the BAC burst {b.get('bac_ahp_after_burst', np.nan):.1f} mV)")
    lines.append(f"  Worst gated z = {res['worst_z']:.2f} (limit {N_SD:g}); "
                 + ("PASS" if res['passed'] else "FAIL: " + ', '.join(res['fails'])))
    print('\n'.join(lines))


def run_all(dt, cell=None):
    """Validation step of main (dt = the run's time step)."""
    print(f"=== Hay et al. 2011 Table 1 validation (dt = {dt} ms, pass = all gated features within {N_SD:g} SD) ===")
    t0 = time.time()
    cell = cell or build_cell()
    res = evaluate(cell, dt)
    report(res)
    rest = rest_before_step(cell, dt)
    res['hay_abs_currents'] = [(i, step_count(cell, rest, i, dt) / STEP_DUR) for i in HAY_STEP_CURRENTS]
    print("  (reported only) spike frequency at Hay's absolute step currents: "
          + ', '.join(f'{i} nA -> {f:g} Hz' for i, f in res['hay_abs_currents'])
          + " (Table 1: 9, 14.5, 22.5 Hz)")
    print(f"  ({time.time() - t0:.0f} s)")
    return res
