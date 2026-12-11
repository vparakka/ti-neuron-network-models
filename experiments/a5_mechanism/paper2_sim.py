# 2026-10-06: copy of legacy/paper2_sim_v2_2026_09_24.py ported to the 2026-10-02 package (user request of 2026-10-06): Hay Ca
# dynamics (ca_gamma, ca_tau) and i_ext in step(), the package's spike detector (soma, -10 mV, 2 ms refractory;
# was AIS distal, -20 mV), and a burned-in start state (user's choice, 2026-10-06). Original unchanged.
"""
Extended simulator for paper2: records full state at soma and AIS
for post-hoc ionic current and gating variable analysis.
"""
import numpy as np
import numba as nb
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'neuron'))   # repo/neuron

from simulator import step, DT, DETECT_COMP, V_THRESH, REFRACTORY
from stimulation import compute_vext
from channels import nernst_ca


@nb.njit(cache=True)
def simulate_detailed(state, n_comp, area, axial_g, parent, cm, gbar,
                      E_Na, E_K, E_h, E_pas,
                      ca_gamma, ca_tau,
                      positions, f1, f2, E_field,
                      dt, n_steps, t_start,
                      i_inject, inject_comp,
                      rec_every):
    """Simulate with detailed state recording at soma (comp 0) and AIS (comp 2).

    Returns:
        spike_times: (n_spikes,) spike times in seconds
        rec: (n_rec, 38) array:
            col 0:    time (ms)
            col 1:    E(t) instantaneous field (V/m)
            col 2-19: soma state [V, 16 gates, Ca_i]
            col 20-37: AIS distal state [V, 16 gates, Ca_i]
    """
    spike_times = np.empty(2000)
    n_spikes = 0
    t_last = -1e30  # s, time of the last counted spike
    was_above = state[DETECT_COMP, 0] > V_THRESH
    i_ext = np.zeros(n_comp)  # no extra injected current (as in simulator.simulate)

    n_rec = n_steps // rec_every + 1
    rec = np.empty((n_rec, 38))
    rec_idx = 0

    for k in range(n_steps):
        t = t_start + k * dt * 1e-3

        vext = compute_vext(t, f1, f2, E_field, positions, n_comp)

        state = step(state, n_comp, area, axial_g, parent, cm, gbar,
                     E_Na, E_K, E_h, E_pas, vext, dt,
                     i_inject, inject_comp, ca_gamma, ca_tau, i_ext)

        # Spike detection: the package's detector (simulator.simulate)
        is_above = state[DETECT_COMP, 0] > V_THRESH
        if is_above and not was_above and (t - t_last) * 1e3 >= REFRACTORY:
            if n_spikes >= spike_times.shape[0]:
                raise RuntimeError("simulate_detailed: spike buffer full")
            spike_times[n_spikes] = t
            n_spikes += 1
            t_last = t
        was_above = is_above

        # Record
        if k % rec_every == 0 and rec_idx < n_rec:
            rec[rec_idx, 0] = t * 1e3  # ms
            E_val = (E_field / 2.0) * np.sin(2.0 * np.pi * f1 * t) + \
                    (E_field / 2.0) * np.sin(2.0 * np.pi * f2 * t)
            rec[rec_idx, 1] = E_val
            for j in range(18):
                rec[rec_idx, 2 + j] = state[0, j]    # soma
                rec[rec_idx, 20 + j] = state[2, j]    # AIS distal
            rec_idx += 1

    return spike_times[:n_spikes], rec[:rec_idx]


def run_detailed(cell, f1, f2, E_field, orientation='parallel',
                 duration=1.0, dt=DT, i_inject=0.0, inject_comp=0,
                 rec_every=4, settle_duration=0.5, start_state=None):
    """High-level wrapper: settle then record with detailed state.

    Args:
        cell: dict from build_cell()
        f1, f2: carrier frequencies (Hz)
        E_field: peak field strength (V/m)
        duration: recording duration (s)
        settle_duration: settling period (s) with current but no field
        rec_every: record every N steps (4 = 0.02 ms = 50 samples/carrier cycle)

    start_state: if given (e.g. burnin.burn_in(...)['state']), the settle starts from it, not from rest.

    Returns dict with spike_times, rec, gbar_soma, gbar_ais, reversal potentials.
    """
    from cell import init_state

    state = init_state(cell) if start_state is None else start_state.copy()
    i_ext = np.zeros(cell['n_comp'])
    positions = cell['x_pos'] if orientation == 'parallel' else cell['y_pos']

    # Settle with current, no field
    n_settle = int(round(settle_duration / (dt * 1e-3)))
    for k in range(n_settle):
        t = k * dt * 1e-3
        vext = compute_vext(t, f1, f2, 0.0, positions, cell['n_comp'])
        state = step(state, cell['n_comp'], cell['area'], cell['axial_g'],
                     cell['parent'], cell['cm'], cell['gbar'],
                     cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
                     vext, dt, i_inject, inject_comp, cell['ca_gamma'], cell['ca_tau'], i_ext)

    # Run with recording
    n_steps = int(round(duration / (dt * 1e-3)))
    spike_times, rec = simulate_detailed(
        state, cell['n_comp'], cell['area'], cell['axial_g'],
        cell['parent'], cell['cm'], cell['gbar'],
        cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
        cell['ca_gamma'], cell['ca_tau'],
        positions, f1, f2, E_field,
        dt, n_steps, 0.0,
        i_inject, inject_comp, rec_every)

    return dict(
        spike_times=spike_times, rec=rec,
        gbar_soma=cell['gbar'][0].copy(),
        gbar_ais=cell['gbar'][2].copy(),
        E_Na=cell['E_Na'], E_K=cell['E_K'],
        E_h=cell['E_h'], E_pas=cell['E_pas'],
    )


# ── Post-processing: compute ionic currents from recorded state ──────────

# State layout per compartment (cols 2-19 for soma, 20-37 for AIS):
#   offset+0: V
#   offset+1: NaTa_m,  +2: NaTa_h
#   offset+3: Nap_m,   +4: Nap_h
#   offset+5: SKv3_m
#   offset+6: KPst_m,  +7: KPst_h
#   offset+8: KTst_m,  +9: KTst_h
#   offset+10: Im_m
#   offset+11: CaHVA_m, +12: CaHVA_h
#   offset+13: CaLVA_m, +14: CaLVA_h
#   offset+15: Ih_m
#   offset+16: SK_z
#   offset+17: Ca_i

CHAN_NAMES = ['NaTa', 'Nap', 'SKv3', 'KPst', 'KTst', 'Im',
              'CaHVA', 'CaLVA', 'Ih', 'SK', 'pas']


def compute_ionic_currents(rec, gbar, E_Na, E_K, E_h, E_pas, comp='soma'):
    """Compute per-channel conductances and currents from recorded state.

    Args:
        rec: (n_rec, 38) recorded data from simulate_detailed
        gbar: (11,) conductance density array for this compartment
        E_Na, E_K, E_h, E_pas: reversal potentials (mV)
        comp: 'soma' (offset=2) or 'ais' (offset=20)

    Returns:
        g: dict of conductance arrays (mS/cm2)
        I: dict of current arrays (convention: positive = outward)
           Units: mS/cm2 * mV (effectively uA/cm2 equivalent)
    """
    off = 2 if comp == 'soma' else 20

    V      = rec[:, off + 0]
    NaTa_m = rec[:, off + 1]
    NaTa_h = rec[:, off + 2]
    Nap_m  = rec[:, off + 3]
    Nap_h  = rec[:, off + 4]
    SKv3_m = rec[:, off + 5]
    KPst_m = rec[:, off + 6]
    KPst_h = rec[:, off + 7]
    KTst_m = rec[:, off + 8]
    KTst_h = rec[:, off + 9]
    Im_m   = rec[:, off + 10]
    CaHVA_m = rec[:, off + 11]
    CaHVA_h = rec[:, off + 12]
    CaLVA_m = rec[:, off + 13]
    CaLVA_h = rec[:, off + 14]
    Ih_m   = rec[:, off + 15]
    SK_z   = rec[:, off + 16]
    Ca_i   = rec[:, off + 17]

    # Nernst Ca reversal
    E_Ca = np.array([nernst_ca(c) for c in Ca_i])

    # Conductances (mS/cm2)
    g = {}
    g['NaTa']  = gbar[0] * NaTa_m**3 * NaTa_h
    g['Nap']   = gbar[1] * Nap_m**3 * Nap_h
    g['SKv3']  = gbar[2] * SKv3_m
    g['KPst']  = gbar[3] * KPst_m**2 * KPst_h
    g['KTst']  = gbar[4] * KTst_m**4 * KTst_h
    g['Im']    = gbar[5] * Im_m
    g['CaHVA'] = gbar[6] * CaHVA_m**2 * CaHVA_h
    g['CaLVA'] = gbar[7] * CaLVA_m**2 * CaLVA_h
    g['Ih']    = gbar[8] * Ih_m
    g['SK']    = gbar[9] * SK_z
    g['pas']   = np.full_like(V, gbar[10])

    # Reversal potentials per channel
    E_rev = {
        'NaTa': E_Na, 'Nap': E_Na,
        'SKv3': E_K, 'KPst': E_K, 'KTst': E_K, 'Im': E_K, 'SK': E_K,
        'CaHVA': E_Ca, 'CaLVA': E_Ca,
        'Ih': E_h,
        'pas': E_pas,
    }

    # Ionic currents: I = g * (V - E_rev), positive = outward
    I = {}
    for name in CHAN_NAMES:
        E = E_rev[name]
        I[name] = g[name] * (V - E)

    # Grouped currents
    I['Na_total'] = I['NaTa'] + I['Nap']
    I['K_total']  = I['SKv3'] + I['KPst'] + I['KTst'] + I['Im'] + I['SK']
    I['Ca_total'] = I['CaHVA'] + I['CaLVA']

    return g, I


def extract_interspike_windows(rec, spike_times, window_ms=50.0,
                               min_isi_ms=30.0, comp='soma'):
    """Extract recording windows during interspike intervals (away from spikes).

    Returns list of (t_start_ms, t_end_ms, rec_slice) tuples for intervals
    where the neuron is in subthreshold regime.
    """
    off = 2 if comp == 'soma' else 20
    t_ms = rec[:, 0]
    spike_times_ms = spike_times * 1e3
    windows = []

    for i in range(len(spike_times_ms) - 1):
        isi = spike_times_ms[i + 1] - spike_times_ms[i]
        if isi < min_isi_ms:
            continue
        # Take a window in the middle of the ISI
        mid = (spike_times_ms[i] + spike_times_ms[i + 1]) / 2
        t0 = mid - window_ms / 2
        t1 = mid + window_ms / 2
        # Ensure away from spikes
        t0 = max(t0, spike_times_ms[i] + 5.0)
        t1 = min(t1, spike_times_ms[i + 1] - 5.0)
        if t1 - t0 < 10.0:
            continue
        mask = (t_ms >= t0) & (t_ms <= t1)
        if np.sum(mask) < 10:
            continue
        windows.append((t0, t1, rec[mask]))

    return windows


def cycle_average(t_ms, signal, carrier_freq_hz=1000.0):
    """Compute cycle-averaged signal over carrier periods.

    Returns (t_cycle, signal_avg) where each point is the mean over one
    carrier cycle, and t_cycle is the midpoint of each cycle.
    """
    period_ms = 1000.0 / carrier_freq_hz
    t0 = t_ms[0]
    t_end = t_ms[-1]
    n_cycles = int((t_end - t0) / period_ms)

    t_cycle = np.empty(n_cycles)
    sig_avg = np.empty(n_cycles)
    for i in range(n_cycles):
        c_start = t0 + i * period_ms
        c_end = c_start + period_ms
        mask = (t_ms >= c_start) & (t_ms < c_end)
        t_cycle[i] = (c_start + c_end) / 2
        sig_avg[i] = np.mean(signal[mask]) if np.any(mask) else 0.0

    return t_cycle, sig_avg


def compute_rectification(rec, gbar, E_Na, E_K, E_h, E_pas, comp='soma',
                          carrier_freq=1000.0):
    """Compute cycle-averaged (rectified) currents.

    Returns dict with cycle-averaged currents for each channel and time array.
    """
    t_ms = rec[:, 0]
    g, I = compute_ionic_currents(rec, gbar, E_Na, E_K, E_h, E_pas, comp)

    result = {}
    t_cyc, _ = cycle_average(t_ms, I['NaTa'], carrier_freq)
    result['t_ms'] = t_cyc
    for name in list(CHAN_NAMES) + ['Na_total', 'K_total', 'Ca_total']:
        _, result[name] = cycle_average(t_ms, I[name], carrier_freq)

    return result
