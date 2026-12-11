#!/usr/bin/env python3
"""Checks of ti_arbor (Plan W S2, TI_pyramidal part; 2026-11-21).
Usage (NUMBA_CACHE_DIR=<temp> PYTHONDONTWRITEBYTECODE=1 python3 -I -B ...):
  check_ti_arbor.py all OUTDIR      (OUTDIR is created, exist_ok=False; writes checks.json + log text)
(a) bitwise: no arbor, simulator.run_simulation vs run_simulation_arbor, 0.3 s at dt 0.005 ms,
    i_inject 2.12 nA, 20-Hz TI (1000/1020 Hz) at 200 V/m parallel and perpendicular, and 0.3 s at 0 nA,
    800 V/m parallel: spike times, soma trace and final state must be identical (np.array_equal).
(b) NEURON: build_cell_from_spec (every NEURON node) with simulate_nrn (half_step True) for every job of the
    NEURON references of TI and TIAX (corrected myelin): s1_refs_a_20261121_022918 (TI) and
    s1_refs_b_20261121_032514 (TIAX), V1 and V2, dt 0.005 and 0.001 ms.  Reported per job: spike counts at
    soma(1) and at every monitor node (NEURON NetCon 0 mV), the largest spike-time difference among matched
    spikes, and the largest |dV| at the recorded nodes.
(b2) compose: build_cell_arbor(spec TIAX, base='test') vs build_cell_from_spec(spec TIAX), TIAX V2 job 4
    (800 V/m, 20 Hz, x) and V1 at dt 0.005 ms, NEURON timing: soma(0.5) trace, AIS-end / first-node / terminal
    monitors (the host's zero-area nodes are not in the composed cell, so soma(1) is not compared).
(t) timing: the full TI_pyramidal cell with the arbor, 0.2 s at dt 0.005 ms (compile excluded), ms per step,
    and the no-arbor cell for comparison.
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ti_arbor as ta                         # noqa: E402

SPEC_TI = os.path.join(HERE, "data", "specs", "spec_TI.npz")
SPEC_TIAX = os.path.join(HERE, "data", "specs", "spec_TIAX_corrected.npz")
REFS = {"TI": os.path.join(HERE, "data", "refs"),
        "TIAX": os.path.join(HERE, "data", "refs")}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def check_bitwise():
    sim0, cell0 = ta.sim0, ta.cell0
    c0 = cell0.build_cell()
    c1 = ta.build_cell_arbor(None, "full")
    out = []
    for (iinj, E, ori) in ((2.12, 200.0, "parallel"), (2.12, 200.0, "perpendicular"), (0.0, 800.0, "parallel")):
        r0 = sim0.run_simulation(c0, f1=1000.0, f2=1020.0, E_field=E, orientation=ori, duration=0.3, dt=0.005,
                                 i_inject=iinj, rec_every=20)
        r1 = ta.run_simulation_arbor(c1, f1=1000.0, f2=1020.0, E_field=E, orientation=ori, duration=0.3,
                                     dt=0.005, i_inject=iinj, rec_every=20)
        ok = (np.array_equal(r0["spike_times"], r1["spike_times"]) and np.array_equal(r0["soma_v"], r1["soma_v"])
              and np.array_equal(r0["final_state"], r1["final_state"]))
        out.append(dict(i_inject=iinj, E=E, orientation=ori, n_spikes=int(len(r0["spike_times"])), identical=ok))
        log("(a)", iinj, "nA", E, "V/m", ori, "spikes", len(r0["spike_times"]), "identical", ok)
    return out


def match(a, b):
    """Largest |difference| between spike-time lists matched in order (counts may differ)."""
    n = min(len(a), len(b))
    return float(np.max(np.abs(np.asarray(a[:n]) - np.asarray(b[:n])))) if n else 0.0


def run_job(cell, job, jb, positions_key, rec_idx, mon_idx, half=True):
    dt = job["dt"]
    st = ta.init_state(cell, -65.0, cell.get("cai0"))
    n_settle, n_run = job["n_settle"], job["n_run"]
    t_on = n_settle * dt
    ic = jb.get("iclamp") or (0.0, 0.0, 0.0)
    pos = cell[positions_key]
    rec, mt, mn = ta.simulate_nrn(
        st, cell["n_comp"], cell["area"], cell["axial_g"], cell["parent"], cell["cm"], cell["gbar"],
        cell["E_Na"], cell["E_K"], cell["E_h"], cell["E_pas"], cell["ca_gamma"], cell["ca_tau"],
        pos, jb["f1"], jb["f1"] + jb["beat"], jb["E"], t_on - jb["shift_ms"], dt, n_settle, n_run,
        float(ic[0]), float(ic[1]), float(ic[2]), cell.get("soma_node", 0), cell["mode"],
        cell["zn"], cell["zptr"], cell["zidx"], cell["zw"], np.asarray(rec_idx, np.int64), job["rec_every"],
        np.asarray(mon_idx, np.int64), ta.MON_THRESH, 20000, half)
    return rec, [mt[q, :min(mn[q], mt.shape[1])] for q in range(len(mon_idx))], mn


def check_nrn():
    out = []
    for model, spec in (("TI", SPEC_TI), ("TIAX", SPEC_TIAX)):
        z = dict(np.load(spec, allow_pickle=True))
        cell = ta.build_cell_from_spec(z)
        log("(b)", model, "detector node", str(z["node_names"][int(z["det_node"][0])]), "modes",
            {m: int(np.sum(cell["mode"] == m)) for m in (0, 1, 2)}, "zero nodes", int(len(cell["zn"])))
        for g in ("V1", "V2"):
            for dt in ("0.005", "0.001"):
                f = os.path.join(REFS[model], "ref_%s_%s_%s.npz" % (model, g, dt))
                R = np.load(f, allow_pickle=True)
                job = json.loads(str(R["jobs"]))
                mon_nodes = [int(x) for x in R["mon_nodes"]] if "mon_nodes" in R.files else []
                det = int(z["det_node"][0])
                for k, jb in enumerate(job["jobs"]):
                    t0 = time.time()
                    rec, mons, mn = run_job(cell, job, jb, "x_pos" if jb["axis"] == "x" else "y_pos",
                                            job["rec_nodes"], [det] + mon_nodes)
                    el = time.time() - t0
                    nv = R["v_%d" % k]
                    nlen = min(nv.shape[1], rec.shape[1])
                    dv = np.max(np.abs(nv[:, :nlen] - rec[:, :nlen]), axis=1)
                    spk_n = R["spk_t_%d" % k][R["spk_c_%d" % k] == 0]
                    res = dict(model=model, gate=g, dt=float(dt), job=k, E=jb["E"], beat=jb["beat"], axis=jb["axis"],
                               shift_ms=jb["shift_ms"], iclamp=jb["iclamp"], seconds=round(el, 1),
                               len_nrn=int(nv.shape[1]), len_ours=int(rec.shape[1]),
                               soma1_spikes_nrn=int(len(spk_n)), soma1_spikes_ours=int(mn[0]),
                               soma1_max_dt_ms=match(spk_n, mons[0]), max_abs_dV_mV=[float(x) for x in dv],
                               rec_nodes=job["rec_nodes"])
                    if mon_nodes:
                        mt, mc = R["mon_t_%d" % k], R["mon_c_%d" % k]
                        cn = [int(np.sum(mc == j)) for j in range(len(mon_nodes))]
                        co_ = [int(x) for x in mn[1:]]
                        res["mon_counts_equal"] = cn == co_
                        res["mon_spikes_nrn_total"] = int(sum(cn))
                        res["mon_spikes_ours_total"] = int(sum(co_))
                        res["mon_count_diff_nodes"] = [mon_nodes[j] for j in range(len(cn)) if cn[j] != co_[j]]
                        res["mon_max_dt_ms"] = max([match(mt[mc == j], mons[j + 1]) for j in range(len(cn))] + [0.0])
                    out.append(res)
                    log("(b)", model, g, dt, "job", k, "E", jb["E"], "beat", jb["beat"], jb["axis"], "shift",
                        jb["shift_ms"], "ic", jb["iclamp"], "| soma(1) spikes nrn/ours", len(spk_n), int(mn[0]),
                        "max dt %.3g ms" % res["soma1_max_dt_ms"], "| max|dV|", ["%.3g" % x for x in dv],
                        ("| mon equal %s (%d/%d) max dt %.3g ms" % (res["mon_counts_equal"],
                         res["mon_spikes_nrn_total"], res["mon_spikes_ours_total"], res["mon_max_dt_ms"])
                         if mon_nodes else ""), "| %.0f s" % el)
    return out


def check_compose():
    z = dict(np.load(SPEC_TIAX, allow_pickle=True))
    full = ta.build_cell_from_spec(z)
    comp = ta.build_cell_arbor(z, "test")
    comp["cai0"] = np.where(np.arange(comp["n_comp"]) < 3, full["cai0"][1], 1e-4)
    comp["soma_node"] = 0
    a = comp["arbor"]
    # spec index -> composed index for the arbor nodes, and soma(0.5)
    sidx = {i: comp["n_base"] + k for k, i in enumerate(range(a["spec_root"], len(z["parent"])))}
    mon_spec = [int(z["ax_iseg_x1_node"][0]), int(z["ax_first_node_node"][0])] + [int(x) for x in z["ax_term_nodes"]]
    out = []
    # densities of the host compartments: TI_pyramidal's own vs the NEURON spec's
    hostmap = {1: 0, 3: 1, 5: 2}
    gd = max(float(np.max(np.abs(comp["gbar"][c] - full["gbar"][s]))) for s, c in hostmap.items())
    ad = max(abs(comp["area"][c] - full["area"][s]) / full["area"][s] for s, c in hostmap.items())
    log("(b2) host gbar max |diff| %.3g mS/cm2, area max rel diff %.3g" % (gd, ad))
    R = np.load(os.path.join(REFS["TIAX"], "ref_TIAX_V2_0.005.npz"), allow_pickle=True)
    jobs = [("V2", json.loads(str(R["jobs"])), 4)]
    R1 = np.load(os.path.join(REFS["TIAX"], "ref_TIAX_V1_0.005.npz"), allow_pickle=True)
    jobs.append(("V1", json.loads(str(R1["jobs"])), 0))
    for g, job, k in jobs:
        jb = job["jobs"][k]
        rf, mf, nf = run_job(full, job, jb, "x_pos" if jb["axis"] == "x" else "y_pos", [1], mon_spec)
        rc, mc, ncm = run_job(comp, job, jb, "x_pos" if jb["axis"] == "x" else "y_pos", [0],
                              [sidx[i] for i in mon_spec])
        dv = float(np.max(np.abs(rf[0] - rc[0])))
        mdt = max([match(mf[j], mc[j]) for j in range(len(mon_spec))] + [0.0])
        res = dict(gate=g, job=k, E=jb["E"], beat=jb["beat"], axis=jb["axis"], soma_max_abs_dV_mV=dv,
                   mon_counts_equal=[int(x) for x in nf] == [int(x) for x in ncm], mon_spikes=int(np.sum(nf)),
                   mon_max_dt_ms=mdt, host_gbar_max_diff=gd, host_area_max_rel_diff=ad)
        out.append(res)
        log("(b2)", g, "job", k, "soma max|dV| %.3g mV" % dv, "monitor counts equal", res["mon_counts_equal"],
            "spikes", res["mon_spikes"], "max dt %.3g ms" % mdt)
    return out


def check_timing():
    z = dict(np.load(SPEC_TIAX, allow_pickle=True))
    res = {}
    for name, cell in (("no_arbor", ta.build_cell_arbor(None, "full")), ("arbor", ta.build_cell_arbor(z, "full"))):
        ta.run_simulation_arbor(cell, f1=1000.0, f2=1020.0, E_field=100.0, duration=0.001, dt=0.005)   # compile
        t0 = time.time()
        r = ta.run_simulation_arbor(cell, f1=1000.0, f2=1020.0, E_field=100.0, duration=0.2, dt=0.005,
                                    i_inject=2.12)
        el = time.time() - t0
        res[name] = dict(n_comp=int(cell["n_comp"]), seconds_0p2s=el, ms_per_step=el / 40000 * 1e3,
                         spikes=int(len(r["spike_times"])),
                         modes={m: int(np.sum(cell["mode"] == m)) for m in (0, 1, 2)})
        log("(t)", name, res[name])
    return res


def main(outdir):
    os.makedirs(outdir)
    res = {}
    res["bitwise"] = check_bitwise()
    res["timing"] = check_timing()
    res["compose"] = check_compose()
    res["nrn"] = check_nrn()
    with open(os.path.join(outdir, "checks.json"), "x") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(outdir, "log.txt"), "x") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "all":
        raise SystemExit(__doc__)
    main(sys.argv[2])
