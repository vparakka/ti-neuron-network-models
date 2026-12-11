# 2026-10-02 model package: copy of simulator_2026_09_24.py with Hay's CaDynamics_E2 in each compartment
# (ca_gamma, ca_tau) and a somatic spike detector with a refractory period (DETECT_COMP, V_THRESH,
# REFRACTORY). Original unchanged.
"""
Fixed-step hybrid integration engine for multi-compartment cell.
- Gating variables: Rush-Larsen (exponential Euler)
- Membrane voltage: backward Euler (linearised ionic conductances, implicit axial coupling, tree solve)
- Calcium: Forward Euler
All hot loops compiled with Numba JIT.
"""
import numpy as np
import numba as nb
from channels import (
    NaTa_t_m_inf, NaTa_t_m_tau, NaTa_t_h_inf, NaTa_t_h_tau,
    Nap_Et2_m_inf, Nap_Et2_m_tau, Nap_Et2_h_inf, Nap_Et2_h_tau,
    SKv3_1_m_inf, SKv3_1_m_tau,
    K_Pst_m_inf, K_Pst_m_tau, K_Pst_h_inf, K_Pst_h_tau,
    K_Tst_m_inf, K_Tst_m_tau, K_Tst_h_inf, K_Tst_h_tau,
    Im_m_inf, Im_m_tau,
    Ca_HVA_m_inf, Ca_HVA_m_tau, Ca_HVA_h_inf, Ca_HVA_h_tau,
    Ca_LVAst_m_inf, Ca_LVAst_m_tau, Ca_LVAst_h_inf, Ca_LVAst_h_tau,
    Ih_m_inf, Ih_m_tau,
    SK_E2_z_inf, SK_E2_z_tau,
    nernst_ca, rush_larsen,
)
from stimulation import compute_vext

DT = 0.005  # ms; time step used by every caller. dt-convergence study 2026-09-24 (reference 0.25 us): rest V,
            # rheobase, ISI, low-field rate changes and grid activation thresholds converged at 5 us; firing rates
            # at and above threshold (>= ~300 V/m) change by up to ~40 % at 5 us (within ~4 % at 1 us, ~1 % at 0.5 us)
SPIKE_BUFFER = 10000  # spike times kept per simulate() call (2026-10-02; was 1000, and spikes beyond it were
                      # silently dropped); simulate() raises RuntimeError if a call has more
# (The dt study quoted at DT used the 2026-09-24 model, not this package.)
# 2026-10-02 spike detector. Hay et al. 2011 count action potentials at the soma (ModelDB 139653
# simulationcode/Step_current_firing.hoc: `access L5PC.soma`, `apc = new APCount(0.5)`, `apc.thresh= -10`).
DETECT_COMP = 0        # soma
V_THRESH = -10.0       # mV, Hay's APCount threshold
REFRACTORY = 2.0       # ms; an upward crossing less than this after the last counted spike is not counted



@nb.njit(cache=True)
def _ionic_conductance_and_current(V, state_row, gbar_row, E_Na, E_K, E_h, E_pas, E_Ca):
    """Compute total ionic conductance and current for one compartment.

    Returns (g_total in mS/cm2, I_ion * area equivalent term for voltage equation).
    For semi-implicit: we split I = g*(V - E) into g*V - g*E.
    Returns (sum_g, sum_gE) where sum_g = sum of all g, sum_gE = sum of g*E.
    """
    # Unpack gbar: NaTa_t, Nap_Et2, SKv3_1, K_Pst, K_Tst, Im, Ca_HVA, Ca_LVAst, Ih, SK_E2, pas
    g_NaTa = gbar_row[0] * state_row[1]**3 * state_row[2]
    g_Nap = gbar_row[1] * state_row[3]**3 * state_row[4]
    g_SKv3 = gbar_row[2] * state_row[5]
    g_KPst = gbar_row[3] * state_row[6]**2 * state_row[7]
    g_KTst = gbar_row[4] * state_row[8]**4 * state_row[9]
    g_Im = gbar_row[5] * state_row[10]
    g_CaHVA = gbar_row[6] * state_row[11]**2 * state_row[12]
    g_CaLVA = gbar_row[7] * state_row[13]**2 * state_row[14]
    g_Ih = gbar_row[8] * state_row[15]
    g_SK = gbar_row[9] * state_row[16]
    g_pas = gbar_row[10]

    sum_g = (g_NaTa + g_Nap + g_SKv3 + g_KPst + g_KTst + g_Im +
             g_CaHVA + g_CaLVA + g_Ih + g_SK + g_pas)

    sum_gE = (g_NaTa * E_Na + g_Nap * E_Na +
              g_SKv3 * E_K + g_KPst * E_K + g_KTst * E_K +
              g_Im * E_K + g_SK * E_K +
              g_CaHVA * E_Ca + g_CaLVA * E_Ca +
              g_Ih * E_h +
              g_pas * E_pas)

    return sum_g, sum_gE



@nb.njit(cache=True)
def _ca_current_density(V, state_row, gbar_row, E_Ca):
    """Compute Ca2+ current density (mA/cm2) for calcium dynamics."""
    g_CaHVA = gbar_row[6] * state_row[11]**2 * state_row[12]
    g_CaLVA = gbar_row[7] * state_row[13]**2 * state_row[14]
    # I_Ca = g * (V - E_Ca) in mA/cm2 (g in mS/cm2, V in mV → mA/cm2)
    I_Ca = (g_CaHVA + g_CaLVA) * (V - E_Ca)
    return I_Ca



@nb.njit(cache=True)
def step(state, n_comp, area, axial_g, parent, cm, gbar,
         E_Na, E_K, E_h, E_pas,
         vext, dt,
         i_inject, inject_comp,
         ca_gamma, ca_tau, i_ext):
    """Advance state by one timestep dt (ms).

    Multi-compartment cable equation with extracellular potential:
        Cm*A*dVm/dt = -Iion*A + sum_k g_jk*(Vm_k - Vm_j) + sum_k g_jk*(Ve_k - Ve_j) + I_inj
    where Vm = Vi - Ve (transmembrane potential).

    Ve enters through axial current differences (activating function).

    state: (n_comp, 18) — state[i,0] is Vm (transmembrane potential)
    vext: (n_comp,) extracellular potential in mV
    i_inject: current injection in nA (applied to inject_comp)
    ca_gamma: (n_comp,) Ca2+ influx factor, mM/ms per uA/cm2 (Hay's gamma x 1e4/(2 F depth); 2026-10-02)
    ca_tau: (n_comp,) Ca2+ decay time constant, ms (Hay's decay; 2026-10-02)
    i_ext: (n_comp,) extra injected current in nA at each compartment (2026-10-02; zeros except in the
        BAC-firing protocols of validate)
    """
    # 1. Update gating variables (Rush-Larsen)
    for i in range(n_comp):
        V = state[i, 0]
        ca = state[i, 17]

        state[i, 1] = rush_larsen(state[i, 1], NaTa_t_m_inf(V), NaTa_t_m_tau(V), dt)
        state[i, 2] = rush_larsen(state[i, 2], NaTa_t_h_inf(V), NaTa_t_h_tau(V), dt)
        state[i, 3] = rush_larsen(state[i, 3], Nap_Et2_m_inf(V), Nap_Et2_m_tau(V), dt)
        state[i, 4] = rush_larsen(state[i, 4], Nap_Et2_h_inf(V), Nap_Et2_h_tau(V), dt)
        state[i, 5] = rush_larsen(state[i, 5], SKv3_1_m_inf(V), SKv3_1_m_tau(V), dt)
        state[i, 6] = rush_larsen(state[i, 6], K_Pst_m_inf(V), K_Pst_m_tau(V), dt)
        state[i, 7] = rush_larsen(state[i, 7], K_Pst_h_inf(V), K_Pst_h_tau(V), dt)
        state[i, 8] = rush_larsen(state[i, 8], K_Tst_m_inf(V), K_Tst_m_tau(V), dt)
        state[i, 9] = rush_larsen(state[i, 9], K_Tst_h_inf(V), K_Tst_h_tau(V), dt)
        state[i, 10] = rush_larsen(state[i, 10], Im_m_inf(V), Im_m_tau(V), dt)
        state[i, 11] = rush_larsen(state[i, 11], Ca_HVA_m_inf(V), Ca_HVA_m_tau(V), dt)
        state[i, 12] = rush_larsen(state[i, 12], Ca_HVA_h_inf(V), Ca_HVA_h_tau(V), dt)
        state[i, 13] = rush_larsen(state[i, 13], Ca_LVAst_m_inf(V), Ca_LVAst_m_tau(V), dt)
        state[i, 14] = rush_larsen(state[i, 14], Ca_LVAst_h_inf(V), Ca_LVAst_h_tau(V), dt)
        state[i, 15] = rush_larsen(state[i, 15], Ih_m_inf(V), Ih_m_tau(V), dt)
        state[i, 16] = rush_larsen(state[i, 16], SK_E2_z_inf(ca), SK_E2_z_tau(ca), dt)

    # 2. Backward-Euler voltage update: tree (Hines) solve, needs parent[i] < i
    # For compartment i with neighbours k (parent and children), all voltages solved together:
    #   (C/dt + g_ion + sum_k g_ik) Vm_new_i - sum_k g_ik Vm_new_k
    #       = C/dt * Vm_i + gE_ion + sum_k g_ik (Ve_k - Ve_i) + I_inj
    # The Ve difference terms are explicit source currents (activating function).
    diag = np.empty(n_comp)  # mS
    rhs = np.empty(n_comp)   # uA
    for i in range(n_comp):
        V = state[i, 0]
        E_Ca = nernst_ca(state[i, 17])
        g_ion, gE_ion = _ionic_conductance_and_current(V, state[i], gbar[i],
                                                        E_Na, E_K, E_h, E_pas, E_Ca)
        # Area-scaled ionic terms: g_ion * area (mS), gE_ion * area (mS*mV = uA)
        Ai = area[i]
        # Capacitance: C = cm * area (uF/cm2 * cm2 = uF)
        C = cm[i] * Ai  # uF
        diag[i] = C / dt + g_ion * Ai
        rhs[i] = C / dt * V + gE_ion * Ai
        # Current injection (nA → uA: *1e-3)
        if i == inject_comp:
            rhs[i] += i_inject * 1e-3
        rhs[i] += i_ext[i] * 1e-3  # 2026-10-02: extra injected current (nA -> uA)

    # Axial coupling to the parent, and the field source g*(Ve_parent - Ve_child)
    for j in range(n_comp):
        p = parent[j]
        if p >= 0:
            diag[j] += axial_g[j]
            diag[p] += axial_g[j]
            I_field = axial_g[j] * (vext[p] - vext[j])  # uA
            rhs[j] += I_field
            rhs[p] -= I_field

    # Eliminate each compartment into its parent, leaves first
    for j in range(n_comp - 1, -1, -1):
        p = parent[j]
        if p >= 0:
            f = axial_g[j] / diag[j]
            diag[p] -= f * axial_g[j]
            rhs[p] += f * rhs[j]

    # Back-substitute from the soma outward
    V_new = np.empty(n_comp)
    for i in range(n_comp):
        p = parent[i]
        if p >= 0:
            V_new[i] = (rhs[i] + axial_g[i] * V_new[p]) / diag[i]
        else:
            V_new[i] = rhs[i] / diag[i]

    # 3. Update calcium (Forward Euler)
    # d[Ca]/dt = -k * I_Ca / (2*F*depth) - ([Ca] - ca_rest) / tau_ca
    # depth = 0.1 um, tau_ca = 80 ms, ca_rest = 1e-4 mM
    # k = 1e4 (unit conversion factor: mA/cm2 → mM/ms with depth in um)
    # Actually: I in mA/cm2, depth in cm: 0.1um = 1e-5 cm
    # d[Ca]/dt = -I_Ca / (2*F*depth) where F=96485 C/mol
    # I_Ca in mA/cm2 = 1e-3 A/cm2
    # flux = -I_Ca(mA/cm2) * 1e-3 / (2 * 96485 * 1e-5) = -I_Ca * 1e-3 / 1.9297
    # = -I_Ca * 5.182e-4 mol/(cm3*s) → *1e3 for mM, *1e-3 for ms
    # = -I_Ca * 5.182e-4 mM/ms
    # Simplified: gamma = 5.182e-4, d[Ca]/dt = -gamma*I_Ca - (Ca-Ca0)/tau_ca

    # 2026-10-02: Hay's CaDynamics_E2 in each compartment (conductances.py): ca_gamma[i] (mM/ms per
    # uA/cm2) replaces gamma = 5.182e-4 (= gamma 1, no buffering) and ca_tau[i] (ms) replaces tau_ca = 20 ms
    ca_rest = 1e-4  # mM (CaDynamics_E2 minCai)

    for i in range(n_comp):
        V_n = V_new[i]
        ca = state[i, 17]
        E_Ca = nernst_ca(ca)
        I_Ca = _ca_current_density(V_n, state[i], gbar[i], E_Ca)
        # Inward Ca current (negative I_Ca) increases [Ca]
        dca = -ca_gamma[i] * I_Ca - (ca - ca_rest) / ca_tau[i]
        ca_new = ca + dt * dca
        if ca_new < 1e-10:
            ca_new = 1e-10
        state[i, 17] = ca_new

    # 4. Write new voltages
    for i in range(n_comp):
        state[i, 0] = V_new[i]

    return state



@nb.njit(cache=True)
def simulate(state, n_comp, area, axial_g, parent, cm, gbar,
             E_Na, E_K, E_h, E_pas,
             ca_gamma, ca_tau,
             positions, f1, f2, E_field,
             dt, n_steps, t_start,
             i_inject, inject_comp,
             detect_comp, v_thresh, refractory,
             rec_soma_every,
             noise_current=None):
    """Run simulation for n_steps.

    Args:
        ca_gamma, ca_tau: (n_comp,) Ca2+ dynamics, as in step() (2026-10-02)
        positions: (n_comp,) spatial positions for field orientation (x or y)
        detect_comp, v_thresh, refractory: spike detector: compartment, threshold (mV), refractory
            period (ms) (2026-10-02)
        rec_soma_every: record soma V every N steps (0 = don't record)
        noise_current: pre-generated noise current array (n_steps,) in nA,
                       or None for deterministic simulation

    Returns:
        spike_times: array of spike times (s): upward crossings of v_thresh at detect_comp, each at least
            refractory ms after the last counted spike (2026-10-02; was: -20 mV at the AIS, comp 2)
        soma_v: recorded soma voltage trace (if rec_soma_every > 0)
        soma_t: corresponding time points
    """
    has_noise = noise_current is not None

    # Spike detection (2026-10-02): upward crossing of v_thresh at compartment detect_comp, counted only if
    # at least `refractory` ms after the last counted spike
    spike_times = np.empty(SPIKE_BUFFER)  # preallocate
    n_spikes = 0
    t_last = -1e30  # s, time of the last counted spike
    was_above = state[detect_comp, 0] > v_thresh
    i_ext = np.zeros(n_comp)  # no extra injected current here (2026-10-02)

    # Recording buffers
    if rec_soma_every > 0:
        n_rec = n_steps // rec_soma_every + 1
    else:
        n_rec = 0
    soma_v = np.empty(n_rec)
    soma_t = np.empty(n_rec)
    rec_idx = 0

    for k in range(n_steps):
        t = t_start + k * dt * 1e-3  # convert ms → s

        # Compute extracellular potential at each compartment
        vext = compute_vext(t, f1, f2, E_field, positions, n_comp)

        # Step (inject baseline + noise)
        i_total = i_inject
        if has_noise:
            i_total = i_inject + noise_current[k]
        state = step(state, n_comp, area, axial_g, parent, cm, gbar,
                      E_Na, E_K, E_h, E_pas, vext, dt,
                      i_total, inject_comp, ca_gamma, ca_tau, i_ext)

        # Spike detection (upward crossing of v_thresh at detect_comp, with a refractory period)
        v_det = state[detect_comp, 0]
        is_above = v_det > v_thresh
        if is_above and not was_above and (t - t_last) * 1e3 >= refractory:
            if n_spikes >= spike_times.shape[0]:
                # 2026-10-02: raise instead of silently dropping the spikes beyond the buffer
                raise RuntimeError("simulate: spike buffer full (more than SPIKE_BUFFER spikes "
                                   "in one call); raise SPIKE_BUFFER in simulator.py")
            spike_times[n_spikes] = t
            n_spikes += 1
            t_last = t
        was_above = is_above

        # Record
        if rec_soma_every > 0 and k % rec_soma_every == 0:
            if rec_idx < n_rec:
                soma_v[rec_idx] = state[0, 0]
                soma_t[rec_idx] = t * 1e3  # back to ms for plotting
                rec_idx += 1

    return spike_times[:n_spikes], soma_v[:rec_idx], soma_t[:rec_idx]



def _generate_ou_noise(n_steps, dt, sigma, tau, seed=None):
    """Generate Ornstein-Uhlenbeck noise current array (vectorized, fast).

    Args:
        n_steps: number of timesteps
        dt: timestep (ms)
        sigma: noise amplitude (nA)
        tau: correlation time (ms)
        seed: random seed (None = no seeding)

    Returns: (n_steps,) array of noise current in nA
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    white = rng.randn(n_steps)
    c = np.sqrt(2.0 * dt / tau) * sigma
    decay = 1.0 - dt / tau

    noise = np.empty(n_steps)
    noise[0] = c * white[0]
    for k in range(1, n_steps):
        noise[k] = decay * noise[k - 1] + c * white[k]
    return noise



def run_simulation(cell, f1=2000.0, f2=2010.0, E_field=1.0,
                   orientation='parallel', duration=1.0, dt=DT,
                   i_inject=0.0, inject_comp=0,
                   rec_every=20, state=None,
                   noise_amp=0.0, noise_tau=3.0, noise_seed=None):
    """High-level simulation wrapper.

    Args:
        cell: dict from build_cell()
        f1, f2: carrier frequencies (Hz)
        E_field: field strength (V/m)
        orientation: 'parallel' or 'perpendicular'
        duration: simulation time (s)
        dt: timestep (ms)
        i_inject: somatic current injection (nA)
        inject_comp: compartment index for injection
        rec_every: record soma V every N steps (0 = off)
        state: initial state (if None, creates fresh)
        noise_amp: OU noise amplitude (nA), 0 = deterministic
        noise_tau: noise correlation time (ms)
        noise_seed: random seed (None = no seeding)

    Returns dict with spike_times, soma_v, soma_t, final_state
    """
    from cell import init_state

    if state is None:
        state = init_state(cell)

    positions = cell['x_pos'] if orientation == 'parallel' else cell['y_pos']
    n_steps = int(round(duration / (dt * 1e-3)))

    # Generate noise array (fast, vectorized in Python)
    noise_current = None
    if noise_amp > 0.0:
        noise_current = _generate_ou_noise(n_steps, dt, noise_amp, noise_tau,
                                            seed=noise_seed)

    spike_times, soma_v, soma_t = simulate(
        state, cell['n_comp'], cell['area'], cell['axial_g'],
        cell['parent'], cell['cm'], cell['gbar'],
        cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
        cell['ca_gamma'], cell['ca_tau'],
        positions, f1, f2, E_field,
        dt, n_steps, 0.0,
        i_inject, inject_comp,
        DETECT_COMP, V_THRESH, REFRACTORY,
        rec_every,
        noise_current
    )

    return dict(spike_times=spike_times, soma_v=soma_v, soma_t=soma_t,
                final_state=state.copy())
