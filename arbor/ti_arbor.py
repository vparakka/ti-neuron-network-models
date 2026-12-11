#!/usr/bin/env python3
"""TI_pyramidal with the Plan W L5 arbor (Wang et al. 2022's L5_TTPC2_cADpyr232_1 axon, myelinated as in Aberra
2018, after Wang's initial segment): cell assembly and solver copies (Plan W step S2, TI_pyramidal part; 2026-11-21).

Import with NUMBA_CACHE_DIR set to a temporary folder and PYTHONDONTWRITEBYTECODE=1 (channels uses
numba's cache); the functions here are compiled without a cache.

Solver (copies of neuron/simulator.py step :137-262 and simulate :296-405; originals unchanged).
Changes, nothing else:
  * E_pas per compartment (array) instead of one value;
  * gate mode per compartment: 0 = all 16 gates, as before (the TI_pyramidal compartments); 1 = only the NaTa_t,
    Nap_Et2, SKv3_1, K_Pst and K_Tst gates (arbor nodes and unmyelinated sections, whose other densities are 0);
    2 = no gates (myelin and zero-area nodes, no voltage-gated channels).  A skipped gate's conductance is
    gbar = 0 times a finite value, so currents are unchanged;
  * zero-area nodes (area 0: no capacitance, no channels) as in NEURON: their extracellular potential is the
    weighted mean of their neighbours' (weights xw_* of the NEURON export).  It changes only the Vm reported at
    those nodes, never a current (the coupling currents depend on Vi only);
  * monitors: upward crossings of mon_thresh at the mon_idx nodes (NEURON NetCon style, no refractory period),
    time = end of the step.
  The soma detector (-10 mV, 2 ms refractory), Rush-Larsen gates, backward-Euler V, forward-Euler Ca and the
  field timing (compute_vext at the start of each step) are unchanged, so with no arbor the results are
  bit-identical to simulator (check_ti_arbor.py bitwise).
  simulate_nrn: the NEURON reference protocol of vc2010_axon_export.py ref (settle without field,
  field from t_on, IClamp), with NEURON's timing when half_step is True (field and IClamp at t + dt/2, monitors
  and recordings at t + dt, recordings also at t = 0), for the comparison with the NEURON references only.

Cells:
  build_cell_arbor(spec=None, base='full'): cell.build_cell() (15 compartments) or, base='test', its
    compartments 0-2 (soma, AIS1, AIS2 = the NEURON test cell of composites), plus, if spec is given,
    the arbor from a TIAX node spec (vc2010_axon_export.py spec TIAX[:variant]): the AIS2 distal-end
    node (zero area) and every node after it, appended in spec order (parents first), the end node coupled to
    AIS2 (compartment 2) by the spec's half-segment conductance.  Arbor densities, cm, e_pas and positions are
    the spec's (aligned frame: TI_pyramidal apical axis +x; parallel field = x, perpendicular = y).
  build_cell_from_spec(spec): every NEURON node of a TI / TIAX spec (host zero-area nodes included), densities
    from the spec, for the exact comparison with the NEURON references.
"""
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
TIP = os.path.join(SIM, "neuron")
if TIP not in sys.path:
    sys.path.insert(0, TIP)
import simulator as sim0                      # noqa: E402
import cell as cell0                          # noqa: E402
import conductances as co                     # noqa: E402
from channels import (                        # noqa: E402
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
from stimulation import compute_vext                     # noqa: E402

_ionic = sim0._ionic_conductance_and_current
_ca_density = sim0._ca_current_density
CHAN = ["NaTa_t", "Nap_Et2", "SKv3_1", "K_Pst", "K_Tst", "Im", "Ca_HVA", "Ca_LVAst", "Ih", "SK_E2"]  # gbar 0-9
AXON_CHAN = CHAN[:5]
AIS_DIST = 2
MON_THRESH = 0.0          # mV, NetCon threshold of the NEURON references


# ----------------------------------------------------------------------------------------------------------- solver
@nb.njit(cache=False)
def step_arbor(state, n_comp, area, axial_g, parent, cm, gbar,
               E_Na, E_K, E_h, E_pas,
               vext, dt,
               i_inject, inject_comp,
               ca_gamma, ca_tau, i_ext, mode):
    """simulator.step with E_pas[i] and gate modes (module docstring)."""
    for i in range(n_comp):
        md = mode[i]
        if md == 2:
            continue
        V = state[i, 0]
        state[i, 1] = rush_larsen(state[i, 1], NaTa_t_m_inf(V), NaTa_t_m_tau(V), dt)
        state[i, 2] = rush_larsen(state[i, 2], NaTa_t_h_inf(V), NaTa_t_h_tau(V), dt)
        state[i, 3] = rush_larsen(state[i, 3], Nap_Et2_m_inf(V), Nap_Et2_m_tau(V), dt)
        state[i, 4] = rush_larsen(state[i, 4], Nap_Et2_h_inf(V), Nap_Et2_h_tau(V), dt)
        state[i, 5] = rush_larsen(state[i, 5], SKv3_1_m_inf(V), SKv3_1_m_tau(V), dt)
        state[i, 6] = rush_larsen(state[i, 6], K_Pst_m_inf(V), K_Pst_m_tau(V), dt)
        state[i, 7] = rush_larsen(state[i, 7], K_Pst_h_inf(V), K_Pst_h_tau(V), dt)
        state[i, 8] = rush_larsen(state[i, 8], K_Tst_m_inf(V), K_Tst_m_tau(V), dt)
        state[i, 9] = rush_larsen(state[i, 9], K_Tst_h_inf(V), K_Tst_h_tau(V), dt)
        if md == 0:
            ca = state[i, 17]
            state[i, 10] = rush_larsen(state[i, 10], Im_m_inf(V), Im_m_tau(V), dt)
            state[i, 11] = rush_larsen(state[i, 11], Ca_HVA_m_inf(V), Ca_HVA_m_tau(V), dt)
            state[i, 12] = rush_larsen(state[i, 12], Ca_HVA_h_inf(V), Ca_HVA_h_tau(V), dt)
            state[i, 13] = rush_larsen(state[i, 13], Ca_LVAst_m_inf(V), Ca_LVAst_m_tau(V), dt)
            state[i, 14] = rush_larsen(state[i, 14], Ca_LVAst_h_inf(V), Ca_LVAst_h_tau(V), dt)
            state[i, 15] = rush_larsen(state[i, 15], Ih_m_inf(V), Ih_m_tau(V), dt)
            state[i, 16] = rush_larsen(state[i, 16], SK_E2_z_inf(ca), SK_E2_z_tau(ca), dt)

    diag = np.empty(n_comp)
    rhs = np.empty(n_comp)
    for i in range(n_comp):
        V = state[i, 0]
        E_Ca = nernst_ca(state[i, 17])
        g_ion, gE_ion = _ionic(V, state[i], gbar[i], E_Na, E_K, E_h, E_pas[i], E_Ca)
        Ai = area[i]
        C = cm[i] * Ai
        diag[i] = C / dt + g_ion * Ai
        rhs[i] = C / dt * V + gE_ion * Ai
        if i == inject_comp:
            rhs[i] += i_inject * 1e-3
        rhs[i] += i_ext[i] * 1e-3

    for j in range(n_comp):
        p = parent[j]
        if p >= 0:
            diag[j] += axial_g[j]
            diag[p] += axial_g[j]
            I_field = axial_g[j] * (vext[p] - vext[j])
            rhs[j] += I_field
            rhs[p] -= I_field

    for j in range(n_comp - 1, -1, -1):
        p = parent[j]
        if p >= 0:
            f = axial_g[j] / diag[j]
            diag[p] -= f * axial_g[j]
            rhs[p] += f * rhs[j]

    V_new = np.empty(n_comp)
    for i in range(n_comp):
        p = parent[i]
        if p >= 0:
            V_new[i] = (rhs[i] + axial_g[i] * V_new[p]) / diag[i]
        else:
            V_new[i] = rhs[i] / diag[i]

    ca_rest = 1e-4
    for i in range(n_comp):
        V_n = V_new[i]
        ca = state[i, 17]
        E_Ca = nernst_ca(ca)
        I_Ca = _ca_density(V_n, state[i], gbar[i], E_Ca)
        dca = -ca_gamma[i] * I_Ca - (ca - ca_rest) / ca_tau[i]
        ca_new = ca + dt * dca
        if ca_new < 1e-10:
            ca_new = 1e-10
        state[i, 17] = ca_new

    for i in range(n_comp):
        state[i, 0] = V_new[i]
    return state


@nb.njit(cache=False)
def _fill_zero_vext(vext, zn, zptr, zidx, zw):
    for q in range(zn.shape[0]):
        s = 0.0
        for j in range(zptr[q], zptr[q + 1]):
            s += zw[j] * vext[zidx[j]]
        vext[zn[q]] = s


@nb.njit(cache=False)
def simulate_arbor(state, n_comp, area, axial_g, parent, cm, gbar,
                   E_Na, E_K, E_h, E_pas,
                   ca_gamma, ca_tau,
                   positions, f1, f2, E_field,
                   dt, n_steps, t_start,
                   i_inject, inject_comp,
                   detect_comp, v_thresh, refractory,
                   rec_soma_every,
                   noise_current, mode, zn, zptr, zidx, zw,
                   mon_idx, mon_thresh, mon_buf, spike_buffer):
    """simulator.simulate plus E_pas[i], gate modes, zero-area nodes and monitors (module docstring).
    noise_current: (n_steps,) nA, or an empty array for none.  Returns spike_times (s), soma_v, soma_t (ms),
    mon_t (n_mon, mon_buf; s, end of step), mon_n (n_mon,)."""
    has_noise = noise_current.shape[0] > 0
    spike_times = np.empty(spike_buffer)
    n_spikes = 0
    t_last = -1e30
    was_above = state[detect_comp, 0] > v_thresh
    i_ext = np.zeros(n_comp)
    n_mon = mon_idx.shape[0]
    mon_t = np.full((n_mon, mon_buf), np.nan)
    mon_n = np.zeros(n_mon, np.int64)
    mon_above = np.empty(n_mon, np.bool_)
    for q in range(n_mon):
        mon_above[q] = state[mon_idx[q], 0] > mon_thresh

    if rec_soma_every > 0:
        n_rec = n_steps // rec_soma_every + 1
    else:
        n_rec = 0
    soma_v = np.empty(n_rec)
    soma_t = np.empty(n_rec)
    rec_idx = 0

    for k in range(n_steps):
        t = t_start + k * dt * 1e-3
        vext = compute_vext(t, f1, f2, E_field, positions, n_comp)
        _fill_zero_vext(vext, zn, zptr, zidx, zw)
        i_total = i_inject
        if has_noise:
            i_total = i_inject + noise_current[k]
        state = step_arbor(state, n_comp, area, axial_g, parent, cm, gbar,
                           E_Na, E_K, E_h, E_pas, vext, dt,
                           i_total, inject_comp, ca_gamma, ca_tau, i_ext, mode)
        v_det = state[detect_comp, 0]
        is_above = v_det > v_thresh
        if is_above and not was_above and (t - t_last) * 1e3 >= refractory:
            if n_spikes >= spike_times.shape[0]:
                raise RuntimeError("simulate_arbor: spike buffer full")
            spike_times[n_spikes] = t
            n_spikes += 1
            t_last = t
        was_above = is_above
        for q in range(n_mon):
            a = state[mon_idx[q], 0] > mon_thresh
            if a and not mon_above[q]:
                if mon_n[q] < mon_buf:
                    mon_t[q, mon_n[q]] = t + dt * 1e-3
                mon_n[q] += 1
            mon_above[q] = a
        if rec_soma_every > 0 and k % rec_soma_every == 0:
            if rec_idx < n_rec:
                soma_v[rec_idx] = state[0, 0]
                soma_t[rec_idx] = t * 1e3
                rec_idx += 1

    return spike_times[:n_spikes], soma_v[:rec_idx], soma_t[:rec_idx], mon_t, mon_n


@nb.njit(cache=False)
def simulate_nrn(state, n_comp, area, axial_g, parent, cm, gbar,
                 E_Na, E_K, E_h, E_pas, ca_gamma, ca_tau,
                 positions, f1, f2, E_amp, ton_ms, dt, n_settle, n_run,
                 ic_amp, ic_del, ic_dur, inject_comp,
                 mode, zn, zptr, zidx, zw,
                 rec_idx, rec_every, mon_idx, mon_thresh, mon_buf, half_step):
    """The NEURON reference protocol (module docstring).  Field off for the first n_settle steps, then
    E(t) = E_amp/2 [sin(2 pi f1 (t - ton)) + sin(2 pi f2 (t - ton))] for t >= ton (t in ms, f in Hz); IClamp
    ic_amp (nA) for ic_del <= t < ic_del + ic_dur at inject_comp; t = the step start, + dt/2 if half_step.
    Returns rec (n_rec_nodes, n_samples: t = 0 and every rec_every steps), mon_t (ms), mon_n."""
    n_tot = n_settle + n_run
    n_s = n_tot // rec_every + 1
    rec = np.empty((rec_idx.shape[0], n_s))
    for r in range(rec_idx.shape[0]):
        rec[r, 0] = state[rec_idx[r], 0]
    n_mon = mon_idx.shape[0]
    mon_t = np.full((n_mon, mon_buf), np.nan)
    mon_n = np.zeros(n_mon, np.int64)
    mon_above = np.empty(n_mon, np.bool_)
    for q in range(n_mon):
        mon_above[q] = state[mon_idx[q], 0] > mon_thresh
    i_ext = np.zeros(n_comp)
    vext = np.zeros(n_comp)
    for k in range(n_tot):
        tf = k * dt + (0.5 * dt if half_step else 0.0)
        E = 0.0
        if k >= n_settle and tf >= ton_ms:
            E = (E_amp / 2.0) * np.sin(2.0 * np.pi * f1 * (tf - ton_ms) * 1e-3) + \
                (E_amp / 2.0) * np.sin(2.0 * np.pi * f2 * (tf - ton_ms) * 1e-3)
        for i in range(n_comp):
            vext[i] = -E * positions[i] * 1e-3
        _fill_zero_vext(vext, zn, zptr, zidx, zw)
        iamp = ic_amp if (tf >= ic_del and tf < ic_del + ic_dur) else 0.0
        state = step_arbor(state, n_comp, area, axial_g, parent, cm, gbar,
                           E_Na, E_K, E_h, E_pas, vext, dt,
                           iamp, inject_comp, ca_gamma, ca_tau, i_ext, mode)
        te = (k + 1) * dt
        for q in range(n_mon):
            a = state[mon_idx[q], 0] > mon_thresh
            if a and not mon_above[q]:
                if mon_n[q] < mon_buf:
                    mon_t[q, mon_n[q]] = te
                mon_n[q] += 1
            mon_above[q] = a
        if (k + 1) % rec_every == 0:
            for r in range(rec_idx.shape[0]):
                rec[r, (k + 1) // rec_every] = state[rec_idx[r], 0]
    return rec, mon_t, mon_n


# ------------------------------------------------------------------------------------------------------------ cells
def _load_spec(spec):
    return dict(np.load(spec, allow_pickle=True)) if isinstance(spec, str) else spec


def _node_channels(z, i):
    """gbar row (mS/cm2, 11 columns as cell) of spec node i, from the bb_ fields and g_pas."""
    row = np.zeros(11)
    for k, c in enumerate(CHAN):
        if ("bb_has_" + c) in z and z["bb_has_" + c][i]:
            row[k] = z["bb_%s__g%sbar" % (c, c)][i] * 1e3
    row[10] = z["g_pas"][i] * 1e3
    return row


def _mode(row, zero):
    if zero or not np.any(row[:10] != 0):
        return 2
    if np.any(row[5:10] != 0):
        return 0
    return 1


def _zero_csr(z, nodes, newidx):
    """CSR of the zero-area nodes among `nodes` (spec indices), weights xw_* remapped to new indices."""
    zn, ptr, idx, w = [], [0], [], []
    for i in nodes:
        if not z["zero"][i]:
            continue
        a, b = int(z["xw_ptr"][i]), int(z["xw_ptr"][i + 1])
        assert b > a, "zero node without weights"
        for j in range(a, b):
            src = int(z["xw_idx"][j])
            assert not z["zero"][src] and src in newidx, (i, src)
            idx.append(newidx[src])
            w.append(float(z["xw_w"][j]))
        zn.append(newidx[i])
        ptr.append(len(idx))
    return (np.array(zn, np.int64), np.array(ptr, np.int64), np.array(idx, np.int64), np.array(w, float))


def _empty_zero():
    return np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0, float)


def build_cell_arbor(spec=None, base="full"):
    c = cell0.build_cell()
    nb_ = c["n_comp"] if base == "full" else 3
    if base == "test":
        assert list(c["parent"][:3]) == [-1, 0, 1]
    out = dict(n_comp=nb_, area=c["area"][:nb_].copy(), axial_g=c["axial_g"][:nb_].copy(),
               parent=c["parent"][:nb_].copy(), cm=c["cm"][:nb_].copy(), gbar=c["gbar"][:nb_].copy(),
               E_Na=c["E_Na"], E_K=c["E_K"], E_h=c["E_h"], E_pas_base=c["E_pas"],
               E_pas=np.full(nb_, c["E_pas"]), x_pos=c["x_pos"][:nb_].copy(), y_pos=c["y_pos"][:nb_].copy(),
               ca_gamma=c["ca_gamma"][:nb_].copy(), ca_tau=c["ca_tau"][:nb_].copy(),
               mode=np.zeros(nb_, np.int64), base=base, n_base=nb_, arbor=None)
    out["zn"], out["zptr"], out["zidx"], out["zw"] = _empty_zero()
    if spec is None:
        return out
    z = _load_spec(spec)
    names = [str(s) for s in z["node_names"]]
    root = int(z["ax_iseg_x1_node"][0])                     # AIS2 distal end (zero area)
    host = {names.index("ti_soma(0.5)"): 0, names.index("ti_ais1(0.5)"): 1, names.index("ti_ais2(0.5)"): 2}
    assert names[root] == "ti_ais2(1.0)" and int(z["parent"][root]) == names.index("ti_ais2(0.5)")
    arb = list(range(root, len(names)))
    assert all(names[i].startswith("arb_") for i in arb[1:])
    assert all(int(z["parent"][i]) >= root for i in arb[1:])
    for i, ci in host.items():                              # the host compartments are the NEURON test cell's
        assert abs(z["pos_x"][i] - c["x_pos"][ci]) < 1e-9, (names[i], z["pos_x"][i], c["x_pos"][ci])
        assert abs(z["pos_y"][i] - c["y_pos"][ci]) < 1e-9
    newidx = dict(host)
    for k, i in enumerate(arb):
        newidx[i] = nb_ + k
    na = len(arb)
    par = np.array([AIS_DIST] + [newidx[int(z["parent"][i])] for i in arb[1:]], np.int64)
    zero = np.array([int(z["zero"][i]) for i in arb])
    gb = np.array([_node_channels(z, i) for i in arb])
    for i in arb:
        if not z["zero"][i]:
            for c_ in CHAN[5:]:
                assert not (("bb_has_" + c_) in z and z["bb_has_" + c_][i]), (names[i], c_)
            assert not z["bb_has_CaDynamics_E2"][i]
            if any(z["bb_has_" + c_][i] for c_ in ("NaTa_t", "Nap_Et2")):
                assert z["ena"][i] == c["E_Na"], (names[i], z["ena"][i])
            if any(z["bb_has_" + c_][i] for c_ in ("SKv3_1", "K_Pst", "K_Tst")):
                assert z["ek"][i] == c["E_K"], (names[i], z["ek"][i])
    md = np.array([_mode(gb[k], zero[k]) for k in range(na)], np.int64)
    assert not np.any(md == 0)
    lab = [str(z["node_label"][i]) for i in arb]
    out.update(
        n_comp=nb_ + na,
        area=np.concatenate([out["area"], np.where(zero == 1, 0.0, z["area"][arb] * 1e-8)]),
        axial_g=np.concatenate([out["axial_g"], z["rinv"][arb] * 1e-3]),
        parent=np.concatenate([out["parent"], par]),
        cm=np.concatenate([out["cm"], np.where(zero == 1, 0.0, z["cm"][arb])]),
        gbar=np.concatenate([out["gbar"], gb]),
        E_pas=np.concatenate([out["E_pas"], z["e_pas"][arb]]),
        x_pos=np.concatenate([out["x_pos"], np.where(zero == 1, 0.0, z["pos_x"][arb])]),
        y_pos=np.concatenate([out["y_pos"], np.where(zero == 1, 0.0, z["pos_y"][arb])]),
        ca_gamma=np.concatenate([out["ca_gamma"], np.zeros(na)]),
        ca_tau=np.concatenate([out["ca_tau"], np.ones(na)]),
        mode=np.concatenate([out["mode"], md]))
    assert np.all(out["parent"][1:] < np.arange(1, out["n_comp"]))
    out["zn"], out["zptr"], out["zidx"], out["zw"] = _zero_csr(z, arb, newidx)
    term = [newidx[int(i)] for i in z["ax_term_nodes"]]
    out["arbor"] = dict(
        spec_root=root, names=[names[i] for i in arb], label=lab, zero=zero,
        main_axon=np.array([int(z["node_main_axon"][i]) for i in arb]) if "node_main_axon" in z else None,
        ais_end=newidx[root], first_node=newidx[int(z["ax_first_node_node"][0])],
        cut_end=newidx[int(z["ax_cut_end_node"][0])] if "ax_cut_end_node" in z else None, terminals=term,
        source=str(z["axon_source"]), variant=str(z["axon_variant"]),
        n_mode={m: int(np.sum(md == m)) for m in (1, 2)}, n_zero=int(zero.sum()))
    return out


def build_cell_from_spec(spec):
    """Every node of a TI / TIAX NEURON spec (validation only)."""
    z = _load_spec(spec)
    n = len(z["parent"])
    zero = z["zero"].astype(int)
    gb = np.array([_node_channels(z, i) for i in range(n)])
    gam, tau = np.zeros(n), np.ones(n)
    for i in range(n):
        if not zero[i] and z["bb_has_CaDynamics_E2"][i]:
            assert z["bb_CaDynamics_E2__depth"][i] == co.DEPTH and z["bb_CaDynamics_E2__minCai"][i] == 1e-4
            gam[i] = z["bb_CaDynamics_E2__gamma"][i] * co.CA_FACTOR
            tau[i] = z["bb_CaDynamics_E2__decay"][i]
        if not zero[i] and z["ena"][i] != 0:
            assert z["ena"][i] == co.E_REV["Na"]
        if not zero[i] and z["ek"][i] != 0:
            assert z["ek"][i] == co.E_REV["K"]
    out = dict(n_comp=n, area=np.where(zero == 1, 0.0, z["area"] * 1e-8), axial_g=z["rinv"] * 1e-3,
               parent=z["parent"].astype(np.int64), cm=np.where(zero == 1, 0.0, z["cm"]), gbar=gb,
               E_Na=co.E_REV["Na"], E_K=co.E_REV["K"], E_h=co.E_REV["h"], E_pas=z["e_pas"].astype(float),
               x_pos=np.where(zero == 1, 0.0, z["pos_x"]), y_pos=np.where(zero == 1, 0.0, z["pos_y"]),
               ca_gamma=gam, ca_tau=tau, mode=np.array([_mode(gb[i], zero[i]) for i in range(n)], np.int64),
               cai0=np.where(z["cai"] > 0, z["cai"], 1e-4), soma_node=int(z["soma_node"][0]))
    out["zn"], out["zptr"], out["zidx"], out["zw"] = _zero_csr(z, range(n), {i: i for i in range(n)})
    return out


def init_state(cell, V0=-75.0, cai0=None):
    """cell.init_state for any number of compartments; cai0 (array) overrides Ca_i."""
    st = cell0.init_state(cell, V0)
    if cai0 is not None:
        st[:, 17] = cai0
        for i in range(cell["n_comp"]):
            st[i, 16] = SK_E2_z_inf(cai0[i])
    return st


def run_simulation_arbor(cell, f1=2000.0, f2=2010.0, E_field=1.0, orientation="parallel", duration=1.0,
                         dt=None, i_inject=0.0, inject_comp=0, rec_every=20, state=None, noise_amp=0.0,
                         noise_tau=3.0, noise_seed=None, mon_idx=None, mon_buf=20000,
                         spike_buffer=None):
    """simulator.run_simulation for build_cell_arbor cells, plus monitors (mon_t in s)."""
    dt = sim0.DT if dt is None else dt
    if state is None:
        state = init_state(cell)
    positions = cell["x_pos"] if orientation == "parallel" else cell["y_pos"]
    n_steps = int(round(duration / (dt * 1e-3)))
    noise = np.zeros(0)
    if noise_amp > 0.0:
        noise = sim0._generate_ou_noise(n_steps, dt, noise_amp, noise_tau, seed=noise_seed)
    mi = np.zeros(0, np.int64) if mon_idx is None else np.asarray(mon_idx, np.int64)
    st, sv, stt, mt, mn = simulate_arbor(
        state, cell["n_comp"], cell["area"], cell["axial_g"], cell["parent"], cell["cm"], cell["gbar"],
        cell["E_Na"], cell["E_K"], cell["E_h"], cell["E_pas"], cell["ca_gamma"], cell["ca_tau"],
        positions, f1, f2, E_field, dt, n_steps, 0.0, i_inject, inject_comp,
        sim0.DETECT_COMP, sim0.V_THRESH, sim0.REFRACTORY, rec_every, noise, cell["mode"],
        cell["zn"], cell["zptr"], cell["zidx"], cell["zw"], mi, MON_THRESH, mon_buf,
        sim0.SPIKE_BUFFER if spike_buffer is None else spike_buffer)
    return dict(spike_times=st, soma_v=sv, soma_t=stt, final_state=state.copy(), mon_t=mt, mon_n=mn)
