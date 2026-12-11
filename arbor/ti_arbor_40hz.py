#!/usr/bin/env python3
"""40-Hz firing test of the TI_pyramidal cell with vs without the Plan W L5 arbor (2026-11-21; user's choice:
"40-Hz firing, 10 s" with "Re-find 40 Hz").

Run with NUMBA_CACHE_DIR=<temp> PYTHONDONTWRITEBYTECODE=1 python3 -I -B.
CELL: arbor = ti_arbor.build_cell_arbor(spec TIAX corrected myelin, 'full') (the 15 TI_pyramidal
      compartments + the L5_TTPC2_cADpyr232_1 arbor at the AIS distal end); none = build_cell_arbor(None), the
      2026_10_02 cell (bit-identical to simulator, check_ti_arbor (a)).
Modes:
  fi    CELL I T OUTDIR   bracketing only: settle 0.5 s, then T s at I nA (no field); rate = soma spikes in the last
                          2 s / 2 s; writes fi_CELL_I.json
  burn  CELL I OUTDIR     burn-in at I nA, no field: burnin's protocol and test exactly as in
                          rate40_scan.run_one (settle 0.5 s, run 20 s, then 5 s more at a time up to 120 s
                          while firing >= 2 Hz but not repeating; settled = the full state repeats spike to spike,
                          burnin.repeat_check), rate = whole-cycle rate over the last 5 s, pass = settled
                          and rate >= 40 Hz.  Only the state at the last CAP spikes is kept (the repeat test uses the
                          last 18 spikes and the last 5 s; asserted to be inside them).  Writes burn_CELL_I.json and
                          state_CELL_I.npz (state at the end of the burn-in)
  field CELL STATE I E OUTDIR   from the burned-in state STATE (.npz): 10 s of TI, f1 = 1000 Hz, f2 = 1020 Hz
                          (20-Hz beat), parallel, E V/m, with I nA at the soma (as run_grid step 8, but
                          10 s instead of 60 s); soma spikes (simulator detector) and, for the arbor,
                          spike counts at the AIS end, first node, cut end and every terminal (0 mV, NetCon style);
                          writes field_CELL_I_E.json
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ti_arbor as ta                         # noqa: E402
from ti_arbor import step_arbor, _fill_zero_vext   # noqa: E402
import burnin as bi                           # noqa: E402  (TI_pyramidal is on sys.path via ta)
from stimulation import compute_vext                     # noqa: E402

DT = 0.005
RATE_MIN = 40.0
CAP = 600
SPEC = os.path.join(HERE, "data", "specs", "spec_TIAX_corrected.npz")
F1, F2, T_FIELD = 1000.0, 1020.0, 10.0


def make_cell(name):
    if name == "arbor":
        return ta.build_cell_arbor(SPEC, "full")
    assert name == "none"
    return ta.build_cell_arbor(None, "full")


@nb.njit(cache=False)
def simulate_sections_arbor(state, n_comp, area, axial_g, parent, cm, gbar,
                            E_Na, E_K, E_h, E_pas, ca_gamma, ca_tau,
                            positions, f1, f2, E_field, dt, n_steps, t_start,
                            i_inject, inject_comp, detect_comp, v_thresh, refractory,
                            cap, mode, zn, zptr, zidx, zw):
    """burnin.simulate_sections bound to ti_arbor.step_arbor (with the zero-area nodes),
    keeping the last `cap` spikes in a ring (slot = spike number % cap)."""
    n_var = state.shape[1]
    spike_times = np.empty(cap)
    sections = np.empty((cap, n_comp, n_var))
    bounds = np.empty((cap, n_comp, n_var))
    n_total = 0
    t_last = -1e30
    was_above = state[detect_comp, 0] > v_thresh
    i_ext = np.zeros(n_comp)
    prev1 = state.copy()
    prev2 = state.copy()
    for k in range(n_steps):
        t = t_start + k * dt * 1e-3
        vext = compute_vext(t, f1, f2, E_field, positions, n_comp)
        _fill_zero_vext(vext, zn, zptr, zidx, zw)
        prev2[:, :] = prev1
        prev1[:, :] = state
        state = step_arbor(state, n_comp, area, axial_g, parent, cm, gbar,
                              E_Na, E_K, E_h, E_pas, vext, dt,
                              i_inject, inject_comp, ca_gamma, ca_tau, i_ext, mode)
        v_det = state[detect_comp, 0]
        is_above = v_det > v_thresh
        if is_above and not was_above and (t - t_last) * 1e3 >= refractory:
            t_last = t
            s = n_total % cap
            spike_times[s] = t
            dv = v_det - prev1[detect_comp, 0]
            w = (v_thresh - prev1[detect_comp, 0]) / dv
            d2v = abs(v_det - 2.0 * prev1[detect_comp, 0] + prev2[detect_comp, 0])
            for i in range(n_comp):
                for j in range(n_var):
                    d1 = state[i, j] - prev1[i, j]
                    d2 = abs(state[i, j] - 2.0 * prev1[i, j] + prev2[i, j])
                    sections[s, i, j] = prev1[i, j] + w * d1
                    bounds[s, i, j] = d2 / 8.0 + abs(d1) * (d2v / 8.0) / abs(dv)
            n_total += 1
        was_above = is_above
    return spike_times, sections, bounds, n_total


def _ordered(st, sec, bnd, n):
    if n <= len(st):
        return st[:n], sec[:n], bnd[:n]
    o = (n + np.arange(len(st))) % len(st)
    return st[o], sec[o], bnd[o]


def args_of(cell):
    return (cell["n_comp"], cell["area"], cell["axial_g"], cell["parent"], cell["cm"], cell["gbar"],
            cell["E_Na"], cell["E_K"], cell["E_h"], cell["E_pas"], cell["ca_gamma"], cell["ca_tau"])


def burn(cname, i_inject, outdir):
    t0 = time.time()
    cell = make_cell(cname)
    state = ta.init_state(cell)
    state = ta.run_simulation_arbor(cell, f1=bi.F1, f2=bi.F1, E_field=0.0, orientation="parallel",
                                    duration=bi.SETTLE, dt=DT, rec_every=0, state=state, i_inject=i_inject,
                                    inject_comp=0)["final_state"]
    n_ext_max = int(round((bi.RUN_MAX - bi.RUN) / bi.CHUNK))
    keep_t, keep_s, keep_b = None, None, None
    n_total, t_end, seg, n_ext = 0, 0.0, bi.RUN, 0
    while True:
        n_steps = int(round(seg / (DT * 1e-3)))
        st, sec, bnd, n = simulate_sections_arbor(
            state, *args_of(cell), cell["x_pos"], bi.F1, bi.F1, 0.0, DT, n_steps, t_end, i_inject, 0,
            ta.sim0.DETECT_COMP, ta.sim0.V_THRESH, ta.sim0.REFRACTORY, CAP, cell["mode"],
            cell["zn"], cell["zptr"], cell["zidx"], cell["zw"])
        t_end += n_steps * DT * 1e-3
        st, sec, bnd = _ordered(st, sec, bnd, n)
        n_total += n
        if keep_t is None:
            keep_t, keep_s, keep_b = st, sec, bnd
        else:
            keep_t = np.concatenate([keep_t, st])[-CAP:]
            keep_s = np.concatenate([keep_s, sec])[-CAP:]
            keep_b = np.concatenate([keep_b, bnd])[-CAP:]
        late_all = keep_t[keep_t > t_end - bi.LATE]
        assert n_total <= CAP or keep_t[0] <= t_end - bi.LATE, "kept spikes do not cover the last 5 s"
        rate_count = float(len(late_all)) / bi.LATE
        res = bi.repeat_check(keep_t, keep_s, keep_b, t_end, bi.LATE)
        status = None
        if rate_count >= bi.RATE_TARGET and res["repeats"]:
            status = "settled"
        elif rate_count < bi.RATE_TARGET:
            status = "stopped"
        elif n_ext >= n_ext_max:
            status = "unsettled"
        if status:
            break
        n_ext += 1
        seg = bi.CHUNK
    late = keep_t[keep_t > t_end - bi.LATE]
    p = max(int(res["cycle_p"]), 1)
    k = p * ((len(late) - 1) // p) if len(late) > 1 else 0
    rate = float(k / (late[-1] - late[-1 - k])) if k > 0 else 0.0
    out = dict(cell=cname, i_inject=float(i_inject), status=status, settled=status == "settled", rate=rate,
               rate_count=rate_count, passed=bool(status == "settled" and rate >= RATE_MIN),
               cycle_p=int(res["cycle_p"]), dev_cycle=float(res["dev_cycle"]), dev_late=float(res["dev_late"]),
               worst_comp=int(res["worst_comp"]), worst_var=int(res["worst_var"]), t_burn=t_end,
               n_spikes=int(n_total), late_spikes=late.tolist(), dt=DT, seconds=time.time() - t0,
               n_comp=int(cell["n_comp"]))
    tag = "%s_%.6f" % (cname, i_inject)
    np.savez(os.path.join(outdir, "state_%s.npz" % tag), state=state, i_inject=i_inject, t_burn=t_end,
             status=status)
    with open(os.path.join(outdir, "burn_%s.json" % tag), "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "late_spikes"}))


def fi(cname, i_inject, T, outdir):
    t0 = time.time()
    cell = make_cell(cname)
    state = ta.init_state(cell)
    state = ta.run_simulation_arbor(cell, f1=bi.F1, f2=bi.F1, E_field=0.0, duration=bi.SETTLE, dt=DT,
                                    rec_every=0, state=state, i_inject=i_inject)["final_state"]
    r = ta.run_simulation_arbor(cell, f1=bi.F1, f2=bi.F1, E_field=0.0, duration=T, dt=DT, rec_every=0,
                                state=state, i_inject=i_inject)
    s = r["spike_times"]
    out = dict(cell=cname, i_inject=float(i_inject), T=float(T), n_spikes=int(len(s)),
               rate_last2s=float(np.sum(s > T - 2.0)) / 2.0, spike_times=s.tolist(), seconds=time.time() - t0)
    with open(os.path.join(outdir, "fi_%s_%.6f.json" % (cname, i_inject)), "x") as f:
        json.dump(out, f)
    print(cname, i_inject, "rate last 2 s %.2f Hz" % out["rate_last2s"], "%.0f s" % out["seconds"])


def field(cname, state_npz, i_inject, E, outdir):
    t0 = time.time()
    cell = make_cell(cname)
    z = np.load(state_npz)
    assert abs(float(z["i_inject"]) - i_inject) < 1e-12 and str(z["status"]) == "settled"
    mon, mon_names = [], []
    if cell["arbor"] is not None:
        a = cell["arbor"]
        mon = [a["ais_end"], a["first_node"], a["cut_end"]] + list(a["terminals"])
        mon_names = ["ais_end", "first_node", "cut_end"] + ["term_%d" % t for t in a["terminals"]]
    r = ta.run_simulation_arbor(cell, f1=F1, f2=F2, E_field=E, orientation="parallel", duration=T_FIELD, dt=DT,
                                i_inject=i_inject, inject_comp=0, rec_every=0, state=z["state"].copy(),
                                mon_idx=mon, mon_buf=4000)
    s = r["spike_times"]
    isi = np.diff(s) * 1e3
    out = dict(cell=cname, i_inject=float(i_inject), E=float(E), f1=F1, f2=F2, T=T_FIELD, dt=DT,
               n_spikes=int(len(s)), rate=float(len(s)) / T_FIELD, spike_times=s.tolist(),
               isi_ms_min=float(isi.min()) if len(isi) else None, isi_ms_max=float(isi.max()) if len(isi) else None,
               mon_names=mon_names, mon_counts=[int(x) for x in r["mon_n"]], seconds=time.time() - t0,
               state_file=state_npz)
    with open(os.path.join(outdir, "field_%s_%.6f_%g.json" % (cname, i_inject, E)), "x") as f:
        json.dump(out, f)
    print(cname, i_inject, E, "spikes", len(s), "rate %.3f Hz" % out["rate"],
          ("ais/first/cut %s" % out["mon_counts"][:3]) if mon else "", "%.0f s" % out["seconds"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 5 and a[0] == "fi":
        fi(a[1], float(a[2]), float(a[3]), a[4])
    elif len(a) == 4 and a[0] == "burn":
        burn(a[1], float(a[2]), a[3])
    elif len(a) == 6 and a[0] == "field":
        field(a[1], a[2], float(a[3]), float(a[4]), a[5])
    else:
        raise SystemExit(__doc__)
