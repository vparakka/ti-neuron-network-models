"""
Burn-in for main.py (2026-10-02 copy of burnin_2026_09_24.py: spikes are now found by the
package's somatic detector, simulator DETECT_COMP / V_THRESH / REFRACTORY, and the state is
sectioned at that detector's crossing). Run the cell at i_inject
with no TI field until it has settled into indefinite firing, and return that
state so the TI runs can start from it.

"Settled" uses the same test as the indefinite-firing scan
(dt_iinject_indefinite.py, with the 2026_09_24 model files):
    settle 0.5 s, run 20 s, and while still firing but not yet repeating,
    5 s more at a time up to 120 s. Settled when the rate over the last 5 s
    is >= 2 Hz and the full model state repeats from spike to spike (cycle of
    up to 8 spikes; over the last 10 spikes and across the last 5 s).
    Repeat tolerance, set automatically: each spike's state is interpolated to
    the detector crossing (V_THRESH at DETECT_COMP), with error bound
        |2nd difference|/8 + |1st difference| x (V_det 2nd difference/8) / |V_det 1st difference|
    and two spikes count as the same state when, for every variable,
        |x_n - x_m| <= 4 x (bound_n + bound_m) + 1e-12 + 1e-9 x |x_n|.
simulate_sections and repeat_check are copies of the ones in
dt_iinject_indefinite.py, bound to simulator.step. The numba
functions are not cached, so nothing is written to __pycache__.
"""
import numpy as np
import numba as nb

from cell import init_state
from simulator import run_simulation, step, DETECT_COMP, V_THRESH, REFRACTORY
from stimulation import compute_vext

F1 = 1000.0            # Hz; has no effect with E_field = 0
SETTLE = 0.5           # s
RUN = 20.0             # s, first part of the burn-in
CHUNK = 5.0            # s, extension step while firing but not yet repeating
RUN_MAX = 120.0        # s, longest burn-in after the settle
LATE = 5.0             # s, final window for the rate and the drift check
RATE_TARGET = 2.0      # Hz
N_LAST = 10            # spikes checked cycle to cycle
P_MAX = 8              # longest cycle (spikes) allowed
TOL_FACTOR = 4.0
TOL_ABS = 1e-12
TOL_REL = 1e-9
MAX_SPIKES = 4000


@nb.njit
def simulate_sections(state, n_comp, area, axial_g, parent, cm, gbar,
                      E_Na, E_K, E_h, E_pas,
                      ca_gamma, ca_tau,
                      positions, f1, f2, E_field,
                      dt, n_steps, t_start,
                      i_inject, inject_comp,
                      detect_comp, v_thresh, refractory, max_spikes):
    """simulator.simulate's loop (no noise, no voltage recording),
    plus the full state at each spike interpolated to the detector crossing, and
    an error bound for that interpolation. Copy of
    dt_iinject_indefinite.simulate_sections."""
    n_var = state.shape[1]
    spike_times = np.empty(max_spikes)
    sections = np.empty((max_spikes, n_comp, n_var))
    bounds = np.empty((max_spikes, n_comp, n_var))
    n_spikes = 0
    n_total = 0
    t_last = -1e30   # s, last counted spike (refractory period)
    was_above = state[detect_comp, 0] > v_thresh
    i_ext = np.zeros(n_comp)  # no extra injected current (2026-10-02)
    prev1 = state.copy()    # state before the current step
    prev2 = state.copy()    # state two steps back

    for k in range(n_steps):
        t = t_start + k * dt * 1e-3  # convert ms → s

        # Compute extracellular potential at each compartment
        vext = compute_vext(t, f1, f2, E_field, positions, n_comp)

        prev2[:, :] = prev1
        prev1[:, :] = state
        state = step(state, n_comp, area, axial_g, parent, cm, gbar,
                     E_Na, E_K, E_h, E_pas, vext, dt,
                     i_inject, inject_comp, ca_gamma, ca_tau, i_ext)

        # Spike detection (upward crossing of v_thresh at detect_comp, with a refractory period)
        v_det = state[detect_comp, 0]
        is_above = v_det > v_thresh
        if is_above and not was_above and (t - t_last) * 1e3 >= refractory:
            t_last = t
            n_total += 1
            if n_spikes < max_spikes:
                spike_times[n_spikes] = t
                dv = v_det - prev1[detect_comp, 0]
                w = (v_thresh - prev1[detect_comp, 0]) / dv
                d2v = abs(v_det - 2.0 * prev1[detect_comp, 0] + prev2[detect_comp, 0])
                for i in range(n_comp):
                    for j in range(n_var):
                        d1 = state[i, j] - prev1[i, j]
                        d2 = abs(state[i, j] - 2.0 * prev1[i, j] + prev2[i, j])
                        sections[n_spikes, i, j] = prev1[i, j] + w * d1
                        bounds[n_spikes, i, j] = d2 / 8.0 + abs(d1) * (d2v / 8.0) / abs(dv)
                n_spikes += 1
        was_above = is_above

    return spike_times[:n_spikes], sections[:n_spikes], bounds[:n_spikes], n_total


def repeat_check(spike_times, sections, bounds, run, late=LATE,
                 n_last=N_LAST, p_max=P_MAX):
    """Does the state at the spikes repeat? Copy of
    dt_iinject_indefinite.repeat_check."""
    n = len(spike_times)
    out = dict(cycle_p=0, dev_cycle=np.inf, dev_late=np.inf,
               worst_comp=-1, worst_var=-1, repeats=False)
    if n < n_last + p_max:
        return out

    def scaled(a, b):
        tol = (TOL_FACTOR * (bounds[a] + bounds[b]) + TOL_ABS
               + TOL_REL * np.abs(sections[a]))
        return np.abs(sections[a] - sections[b]) / tol

    best = None
    for p in range(1, p_max + 1):
        devs = [scaled(m, m - p) for m in range(n - n_last, n)]
        worst = max(float(d.max()) for d in devs)
        if best is None or worst < best[0]:
            best = (worst, p, devs)
    dev_cycle, p, devs = best

    late_idx = np.flatnonzero(spike_times > run - late)
    dev_late, d_late = np.inf, None
    if late_idx.size:
        first = n - 1 - p * ((n - 1 - late_idx[0]) // p)
        if first < n - 1:
            d_late = scaled(n - 1, first)
            dev_late = float(d_late.max())

    candidates = devs + ([d_late] if d_late is not None else [])
    worst_d = max(candidates, key=lambda d: d.max())
    wc, wv = np.unravel_index(int(np.argmax(worst_d)), worst_d.shape)
    out.update(cycle_p=p, dev_cycle=dev_cycle, dev_late=dev_late,
               worst_comp=int(wc), worst_var=int(wv),
               repeats=bool(dev_cycle <= 1.0 and dev_late <= 1.0))
    return out


def burn_in(cell, i_inject, dt, settle=SETTLE, run=RUN, chunk=CHUNK,
            run_max=RUN_MAX, late=LATE, rate_target=RATE_TARGET):
    """Run at i_inject (no field) until settled into indefinite firing.

    Returns dict with the settled state, the burn-in length (s, after the
    settle), the rate over the last `late` s and the repeat-test results.
    Raises RuntimeError if the cell stops firing or has not settled by run_max.
    """
    state = init_state(cell)
    settle_res = run_simulation(cell, f1=F1, f2=F1, E_field=0.0,
                                orientation='parallel', duration=settle,
                                dt=dt, rec_every=0, state=state,
                                i_inject=i_inject, inject_comp=0)
    state = settle_res['final_state']

    n_ext_max = int(round((run_max - run) / chunk))
    st_parts, sec_parts, bnd_parts = [], [], []
    n_total, t_end, seg, n_ext = 0, 0.0, run, 0
    while True:
        n_steps = int(round(seg / (dt * 1e-3)))  # as in simulator.run_simulation
        st, sec, bnd, n = simulate_sections(state, cell['n_comp'], cell['area'], cell['axial_g'],
                                            cell['parent'], cell['cm'], cell['gbar'],
                                            cell['E_Na'], cell['E_K'], cell['E_h'], cell['E_pas'],
                                            cell['ca_gamma'], cell['ca_tau'],
                                            cell['x_pos'], F1, F1, 0.0,
                                            dt, n_steps, t_end, i_inject, 0,
                                            DETECT_COMP, V_THRESH, REFRACTORY, MAX_SPIKES)
        t_end += n_steps * dt * 1e-3
        st_parts.append(st)
        sec_parts.append(sec)
        bnd_parts.append(bnd)
        n_total += n
        spikes = np.concatenate(st_parts)
        rate_late = float(np.sum(spikes > t_end - late)) / late
        res = repeat_check(spikes, np.concatenate(sec_parts), np.concatenate(bnd_parts),
                           t_end, late)
        if n_total > len(spikes):
            raise RuntimeError(f"burn-in at {i_inject} nA: spike buffer full ({n_total} spikes)")
        if rate_late >= rate_target and res['repeats']:
            res.update(state=state.copy(), t_burn=t_end, rate_late=rate_late,
                       n_spikes=n_total)
            return res
        if rate_late < rate_target:
            raise RuntimeError(f"burn-in at {i_inject} nA, dt = {dt} ms: rate over the last "
                               f"{late:g} s fell to {rate_late:.2f} Hz at {t_end:.1f} s; the "
                               f"cell does not fire indefinitely at this current")
        if n_ext >= n_ext_max:
            raise RuntimeError(f"burn-in at {i_inject} nA, dt = {dt} ms: still firing "
                               f"({rate_late:.1f} Hz) but not repeating at {t_end:.1f} s")
        n_ext += 1
        seg = chunk
