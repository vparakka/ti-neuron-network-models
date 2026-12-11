"""10-s validation of gpu_arbor against the CPU arbor solver (2026-11-23), from the 2.09 nA burn-in,
parallel field, f1 = 1000 Hz, dt 0.005 ms, as ti_arbor_40hz.py field mode (soma spikes + monitors at the AIS
end, first node, cut end and the 103 terminals).
  gpu OUTDIR            GPU, the 7 conditions below in one batch -> OUTDIR/gpu_10s.npz
  cpu F2 E OUTDIR       CPU reference (ti_arbor.run_simulation_arbor) -> OUTDIR/cpu_F2_E.json
  compare OUTDIR        GPU vs CPU: Delta f 20 against the 2026-11-21 field runs (ti40hz_20261121_154840, the same
                        model files), Delta f 0 against OUTDIR/cpu_*.json -> OUTDIR/compare.txt
Run with NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 <python> -I -B."""
import glob
import json
import os
import sys
import time

sys.dont_write_bytecode = True
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PKG, os.path.join(PKG, "model")]
import numpy as np                                        # noqa: E402

REF20 = os.environ.get("TI40HZ_DIR") or os.path.join(os.path.dirname(PKG), "ti40hz")   # A6 field runs (arbor/run_40hz.sh); set TI40HZ_DIR
DT, I, T, F1 = 0.005, 2.09, 10.0, 1000.0
CONDS = [(1020.0, 0.0), (1020.0, 0.5), (1020.0, 1.0), (1020.0, 2.0), (1020.0, 5.0), (1000.0, 2.0), (1000.0, 5.0)]


def setup():
    import ti_arbor as ta
    cell = ta.build_cell_arbor(os.path.join(PKG, "model", "spec_TIAX_corrected.npz"), "full")
    st0 = np.load(os.path.join(PKG, "model", "state_arbor_2.090000.npz"))["state"]
    a = cell["arbor"]
    mon = [a["ais_end"], a["first_node"], a["cut_end"]] + list(a["terminals"])
    return ta, cell, st0, mon


def gpu(out):
    import gpu_arbor as ga
    ta, cell, st0, mon = setup()
    B = len(CONDS)
    g = ga.ArborGPU(cell, np.repeat(st0[None], B, 0), F1, [c[0] for c in CONDS], [c[1] for c in CONDS],
                    i_inject=I, dt=DT, mon_idx=mon, mon_thresh=ta.MON_THRESH, spike_cap=20000)
    n = int(round(T / (DT * 1e-3)))
    t0 = time.time()
    g.advance(n, progress_s=600, label="validate")
    d = g.get_state()
    np.savez(os.path.join(out, "gpu_10s.npz"), conds=np.array(CONDS), seconds=time.time() - t0, fast=g.fast,
             **{k: d[k] for k in ("state", "n_spk", "spikes", "overflow", "mon_n")})
    print("gpu done %.0f s, %.3f ms/step" % (time.time() - t0, 1e3 * (time.time() - t0) / n), flush=True)


def cpu(f2, E, out):
    ta, cell, st0, mon = setup()
    t0 = time.time()
    r = ta.run_simulation_arbor(cell, f1=F1, f2=f2, E_field=E, orientation="parallel", duration=T, dt=DT,
                                i_inject=I, inject_comp=0, rec_every=0, state=st0.copy(), mon_idx=mon, mon_buf=4000)
    with open(os.path.join(out, "cpu_%g_%g.json" % (f2, E)), "x") as f:
        json.dump(dict(f2=f2, E=E, spike_times=r["spike_times"].tolist(), mon_counts=[int(x) for x in r["mon_n"]],
                       final_state=r["final_state"].tolist(), seconds=time.time() - t0), f)
    print("cpu %g %g done %.0f s" % (f2, E, time.time() - t0), flush=True)


def compare(out):
    z = np.load(os.path.join(out, "gpu_10s.npz"))
    assert not z["overflow"].any()
    lines = ["GPU (gpu_arbor, fast=%s, %.0f s) vs CPU, 10 s from the 2.09 nA burn-in, dt %g ms" % (
        bool(z["fast"]), float(z["seconds"]), DT)]
    ok_all = True
    for b, (f2, E) in enumerate(CONDS):
        sg = z["spikes"][:int(z["n_spk"][b]), b]
        if f2 == 1020.0:
            src = os.path.join(REF20, "field_arbor_2.090000_%g.json" % E)
            r = json.load(open(src))
            assert r["f1"] == F1 and r["f2"] == f2 and r["T"] == T and r["dt"] == DT and r["i_inject"] == I
            sc, mc, fs = np.array(r["spike_times"]), np.array(r["mon_counts"]), None
        else:
            src = os.path.join(out, "cpu_%g_%g.json" % (f2, E))
            r = json.load(open(src))
            sc, mc, fs = np.array(r["spike_times"]), np.array(r["mon_counts"]), np.array(r["final_state"])
        same_n = len(sc) == len(sg)
        dtm = float(np.max(np.abs(sc - sg))) if same_n and len(sc) else float("nan")
        mon_eq = bool(np.array_equal(mc, z["mon_n"][b]))
        dst = float(np.abs(fs - z["state"][b]).max()) if fs is not None else float("nan")
        ok = same_n and dtm <= DT * 1e-3 + 1e-12 and mon_eq
        ok_all &= ok
        lines.append("f2 %g E %g: spikes CPU %d GPU %d, max |dt| %.3g s, monitors equal %s (ais/first/cut %s), "
                     "final state max |d| %s -> %s   [CPU: %s]" % (
                         f2, E, len(sc), len(sg), dtm, mon_eq, list(mc[:3]), "%.3g" % dst if fs is not None else "n/a",
                         "PASS" if ok else "FAIL", os.path.relpath(src, os.path.dirname(PKG))))
    lines.append("ALL PASS" if ok_all else "SOME FAIL")
    with open(os.path.join(out, "compare.txt"), "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gpu":
        gpu(a[1])
    elif a[0] == "cpu":
        cpu(float(a[1]), float(a[2]), a[3])
    elif a[0] == "compare":
        compare(a[1])
    else:
        raise SystemExit(__doc__)
