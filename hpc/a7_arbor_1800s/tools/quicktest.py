"""Quick local test of gpu_arbor (2026-11-23): plan stats; fast vs full kernel (must be bit-identical);
GPU (fast) vs CPU (ti_arbor.simulate_arbor) for T_S s from the 2.09 nA burn-in at 3 conditions; save/restore
(two halves vs one run, must be bit-identical).
Usage: NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 venv_gpu/bin/python -I -B tools/quicktest.py [T_S]"""
import os
import sys
import time

sys.dont_write_bytecode = True
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PKG, os.path.join(PKG, "model")]
import numpy as np                                        # noqa: E402
import ti_arbor as ta                          # noqa: E402
import gpu_arbor as ga                         # noqa: E402

T_S = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
DT, I = 0.005, 2.09
KEYS = ("state", "was_above", "t_last", "n_spk", "spikes", "mon_n", "mon_above")
cell = ta.build_cell_arbor(os.path.join(PKG, "model", "spec_TIAX_corrected.npz"), "full")
st0 = np.load(os.path.join(PKG, "model", "state_arbor_2.090000.npz"))["state"]
a = cell["arbor"]
mon = [a["ais_end"], a["first_node"], a["cut_end"]] + list(a["terminals"])
plan = ga.tree_plan(cell["parent"])
print("N", cell["n_comp"], {k: plan[k] for k in ("n_levels", "n_chains", "max_chain", "max_chains_per_level", "depth",
                                                   "barrier_path")},
      "zero nodes", len(cell["zn"]), "modes", {m: int(np.sum(cell["mode"] == m)) for m in (0, 1, 2)}, flush=True)
conds = [(1000.0, 1000.0, 0.0), (1000.0, 1000.0, 5.0), (1000.0, 1020.0, 5.0)]
n = int(round(T_S / (DT * 1e-3)))
B = len(conds)
f1, f2, E = [c[0] for c in conds], [c[1] for c in conds], [c[2] for c in conds]


def new(fast=True):
    return ga.ArborGPU(cell, np.repeat(st0[None], B, 0), f1, f2, E, i_inject=I, dt=DT, mon_idx=mon,
                       mon_thresh=ta.MON_THRESH, fast=fast)


out = {}
for fast in (True, False):
    t0 = time.time()
    new(fast).advance(200)
    tcomp = time.time() - t0
    g = new(fast)
    t0 = time.time()
    g.advance(n)
    tg = time.time() - t0
    out[fast] = g.get_state()
    print("fast=%s: compile + 200 steps %.1f s; %d steps x %d sims %.1f s (%.3f ms/step)" % (
        fast, tcomp, n, B, tg, 1e3 * tg / n), flush=True)
print("fast vs full bit-identical:", all(np.array_equal(out[True][k], out[False][k]) for k in KEYS),
      "| max |dstate| %.3g" % np.abs(out[True]["state"] - out[False]["state"]).max(), flush=True)
dG = out[True]
sG = ga.ArborGPU.spike_lists(dG)
h = new()
h.advance(n // 2)
d1 = h.get_state()
h2 = new()
h2.set_state(d1)
h2.advance(n - n // 2)
dH = h2.get_state()
print("save/restore bit-identical:", all(np.array_equal(dG[k], dH[k]) for k in KEYS), flush=True)
for b, (ff1, ff2, ee) in enumerate(conds):
    t0 = time.time()
    r = ta.run_simulation_arbor(cell, f1=ff1, f2=ff2, E_field=ee, orientation="parallel", duration=T_S, dt=DT,
                                i_inject=I, inject_comp=0, rec_every=0, state=st0.copy(), mon_idx=mon, mon_buf=1000)
    tc = time.time() - t0
    sc = r["spike_times"]
    dv = np.abs(r["final_state"] - dG["state"][b])
    ok = len(sc) == len(sG[b])
    dt_max = float(np.max(np.abs(sc - sG[b]))) if ok and len(sc) else float("nan")
    print("f2 %g E %g: CPU %d spikes (%.1f s), GPU %d; max |dt| %s s; max |dV| %.3g mV, max |dstate| %.3g; "
          "monitors equal %s (%s)" % (ff2, ee, len(sc), tc, len(sG[b]), dt_max, dv[:, 0].max(), dv.max(),
                                       bool(np.array_equal(r["mon_n"], dG["mon_n"][b])),
                                       [int(x) for x in r["mon_n"][:3]]), flush=True)
