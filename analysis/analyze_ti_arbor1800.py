#!/usr/bin/env python3
"""Analysis of the IU 1800-s run with the L5 axon arbor (TI_pyramidal + TIAX corrected, 2.09 nA), 2026-11-30.

Read only. Inputs (paths relative to axons_planW_2026_11_20/ unless stated):
  ti_arbor1800_runs/run_20261124_001227/  settings.json, ckpt/progress.json, results/arbor1800.npz, results/summary.tsv
  iu_hpc_arbor_1800s_2026_11_23/          MANIFEST.tsv, model/
  ../TI_pyramidal/ti1800_runs/run_20261010_221724/results/grid_parallel_baseline.npz   no-axon reference (2.12 nA)
  ti40hz_20261121_154840/field_arbor_2.090000_{0,0.5,1,2,5}.json and
  arbor_gpu_validate_20261123_161034/cpu_1000_{2,5}.json   CPU 10-s runs from the same 2.09-nA burn-in state
Output: a new folder ti_arbor1800_analysis_<YYYYmmdd_HHMMSS>/ here (exist_ok=False), or --out DIR (must not exist).

Measures (somatic spikes)
  dN       spike count over 1800 s minus the 0-V/m count (integer; as results/summary.txt)
  lag_k    t_k(E) - t_k(0 V/m) for the k-th spike, k = 1 .. min(N_E, N_0)
  dN_time  -lag/P0 at the last common spike (P0 = mean ISI at 0 V/m): the count change before rounding at the 1800-s cut
  df       -b/P0 from the straight-line fit lag = a + b*t over spikes at t >= 60 s (steady rate change; a = onset shift)
"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)   # repo root (MANIFEST.tsv sources are repository paths)
RUN = os.environ.get("ARBOR1800_RUN") or sys.exit("set ARBOR1800_RUN: the A7 run folder (paper: run_20261124_001227)")
PKG = os.environ.get("ARBOR1800_PKG") or sys.exit("set ARBOR1800_PKG: the package of hpc/make_package.py a7_arbor_1800s")
NOAX = os.path.join(os.environ.get("TI1800_RUN") or sys.exit("set TI1800_RUN: the A4 1800-s run (paper: run_20261010_221724)"),
                    "results", "grid_parallel_baseline.npz")
TI40HZ = os.environ.get("TI40HZ_DIR") or sys.exit("set TI40HZ_DIR: the A6 output folder (arbor/run_40hz.sh)")
VAL10 = os.environ.get("VALIDATE10S_DIR") or sys.exit("set VALIDATE10S_DIR: the folder of tools/validate_10s.py cpu runs")
CPU_REF = [(20.0, 0.0, TI40HZ + "/field_arbor_2.090000_0.json"),
           (20.0, 0.5, TI40HZ + "/field_arbor_2.090000_0.5.json"),
           (20.0, 1.0, TI40HZ + "/field_arbor_2.090000_1.json"),
           (20.0, 2.0, TI40HZ + "/field_arbor_2.090000_2.json"),
           (20.0, 5.0, TI40HZ + "/field_arbor_2.090000_5.json"),
           (0.0, 2.0, VAL10 + "/cpu_1000_2.json"),
           (0.0, 5.0, VAL10 + "/cpu_1000_5.json")]
T_TI = 1800.0
DT_S = 0.005e-3
BEATS = (0.0, 20.0)
TCHK = [60.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0]
E_GRID = [0.0] + [round(0.1 * i, 6) for i in range(1, 21)] + [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
FIT_T0 = 60.0
LAG_FIELDS = [0.2, 0.5, 1.0, 2.0, 5.0]
C_ARB, C_NOAX, C_REF = "#257de0", "#f47230", "#8a8a8a"
LBL = {"arb": "with axon arbor (2.09 nA)", "noax": "no axon (2.12 nA)"}

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def key(e):
    return round(float(e), 6)


def cnt(t, T):
    return int(np.sum(t < T))


def lag_measures(t0, t1, P0):
    K = min(len(t0), len(t1))
    tt = t0[:K]
    lag = t1[:K] - tt
    m = tt >= FIT_T0
    b, a = np.polyfit(tt[m], lag[m], 1)
    res = lag[m] - (a + b * tt[m])
    sst = float(np.sum((lag[m] - lag[m].mean()) ** 2))
    at = [float(lag[np.searchsorted(tt, T, side="right") - 1]) for T in TCHK]
    return dict(K=K, tt=tt, lag=lag, step=float(np.max(np.abs(np.diff(lag)))), slope=float(b), onset=float(a),
                r2=(1.0 - float(np.sum(res ** 2)) / sst) if sst > 0 else float("nan"), resid_sd=float(res.std()),
                lag_end=float(lag[-1]), t_end=float(tt[-1]), dNt=-float(lag[-1]) / P0, df=-float(b) / P0,
                lag_at=at, dNt_at=[-x / P0 for x in at])


def ratio(a, b):
    return a / b if b != 0 else float("nan")


def loglog_slope(es, dfs):
    y = -np.asarray(dfs, float)
    if np.any(y <= 0):
        return float("nan")
    return float(np.polyfit(np.log(np.asarray(es, float)), np.log(y), 1)[0])


# ------------------------------------------------------------------------------------------------ output folder
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else \
    os.path.join(SIM, "runs", "ti_arbor1800_analysis_" + time.strftime("%Y%m%d_%H%M%S"))
os.makedirs(OUT, exist_ok=False)

# ------------------------------------------------------------------------------------------------ arbor run
st = json.load(open(os.path.join(RUN, "settings.json")))
prog = json.load(open(os.path.join(RUN, "ckpt", "progress.json")))
z = np.load(os.path.join(RUN, "results", "arbor1800.npz"), allow_pickle=True)
beat, E, f2 = z["beat"].astype(float), z["E"].astype(float), z["f2"].astype(float)
n = z["n_spikes"].astype(int)
sp = [np.asarray(x, dtype=float) for x in z["spike_times"]]
mc = z["mon_counts"].astype(int)
mnames = [str(x) for x in z["mon_names"]]
nsim = len(n)
i0 = int(np.flatnonzero(E == 0.0)[0])


def idx(bf, e):
    if key(e) == 0.0:
        return i0
    j = np.flatnonzero((beat == bf) & np.isclose(E, e, atol=1e-9))
    assert len(j) == 1, (bf, e)
    return int(j[0])


check("C1 settings.json = settings stored in arbor1800.npz", json.loads(str(z["settings"])) == st)

ok = (nsim == 53 and len(st["conditions"]) == 53 and int(np.sum(E == 0.0)) == 1 and bool(np.isnan(beat[i0]))
      and f2[i0] == 1000.0)
for bf in BEATS:
    j = np.flatnonzero(beat == bf)
    ok = ok and len(j) == 26 and np.allclose(E[j], E_GRID[1:], atol=1e-9) and bool(np.all(f2[j] == 1000.0 + bf))
ok = ok and (float(z["ti_s"]) == T_TI and float(z["dt_ms"]) == 0.005 and float(z["i_inject_nA"]) == 2.09
             and float(z["f1"]) == 1000.0 and st["n_steps"] == 360000000 and st["orientation"] == "parallel"
             and st["beats_hz"] == [0.0, 20.0])
check("C2 conditions: 0 V/m + 26 fields x beat 0/20 Hz (f2 = 1000 + beat); 1800 s, dt 0.005 ms, 2.09 nA, f1 1000 Hz, "
      "parallel, 360,000,000 steps", ok, "%d simulations" % nsim)

man_txt = open(os.path.join(PKG, "MANIFEST.tsv")).read()
bad, nman = [], 0
for line in man_txt.splitlines():
    if line.startswith("#") or not line.strip():
        continue
    name, sha, src = line.split("\t")[:3]
    nman += 1
    if sha1(os.path.join(PKG, "model", name)) != sha:
        bad.append("package copy " + name)
    if name != "reference_noaxon_1800s.json" and sha1(os.path.join(SIM, src)) != sha:
        bad.append("source " + src)
ref_json = json.load(open(os.path.join(PKG, "model", "reference_noaxon_1800s.json")))
noax_sha = sha1(NOAX)
if ref_json["source_sha1"] != noax_sha:
    bad.append("no-axon npz sha1 != reference_noaxon_1800s.json source_sha1")
check("C3 manifest in settings.json = local MANIFEST.tsv; local package copies and their sources match all sha1s",
      st["manifest"] == man_txt and not bad and nman == 12,
      "%d files; mismatches: %s" % (nman, ", ".join(bad) if bad else "none"))

dev = json.loads(str(z["device"]))
check("C4 progress.json: all 360,000,000 steps, 1800 s, no spike-buffer overflow, spike range = npz",
      prog["k"] == st["n_steps"] and prog["t_s"] == T_TI and prog["overflow"] == 0
      and prog["n_spikes_min"] == n.min() and prog["n_spikes_max"] == n.max(),
      "spikes %d-%d; %.1f GPU-h on %s; checkpoint written %s" % (
          prog["n_spikes_min"], prog["n_spikes_max"], prog["gpu_s"] / 3600.0, dev["gpu"], prog["time"]))

ok, isi_lo, isi_hi, grid_err = True, np.inf, 0.0, 0.0
for b in range(nsim):
    t = sp[b]
    isi = np.diff(t)
    ok = ok and len(t) == n[b] and n[b] < st["spike_cap"] and t[0] > 0 and t[-1] <= T_TI and bool(np.all(isi > 0))
    isi_lo, isi_hi = min(isi_lo, isi.min()), max(isi_hi, isi.max())
    grid_err = max(grid_err, float(np.max(np.abs(t / DT_S - np.round(t / DT_S)))))
check("C5 spike trains: length = n_spikes, strictly increasing, within (0, 1800] s, below the 200,001 cap", ok,
      "ISI %.3f-%.3f ms over all 53; largest distance from the 5-us step grid %.2g steps" % (
          1e3 * isi_lo, 1e3 * isi_hi, grid_err))
check("C6 final states finite", bool(np.all(np.isfinite(z["final_state"]))), "shape %s" % (z["final_state"].shape,))

# ------------------------------------------------------------------------------------------------ no-axon reference
nz = np.load(NOAX, allow_pickle=True)
bfq, Ef, STN = nz["beat_freqs"].astype(float), nz["E_fields"].astype(float), nz["spike_times"]
noax = {}
for bf in BEATS:
    ib = np.flatnonzero(np.isclose(bfq, bf))
    for e in E_GRID:
        ie = np.flatnonzero(np.isclose(Ef, e, atol=1e-9))
        assert len(ib) == 1 and len(ie) == 1, (bf, e)
        noax[(bf, key(e))] = np.asarray(STN[ib[0], ie[0]], dtype=float)
ok = (float(nz["ti_duration_s"]) == T_TI and float(nz["dt"]) == 0.005 and float(nz["f1"]) == 1000.0
      and str(nz["orientation"]) == "parallel" and abs(float(nz["i_inject"]) - 2.12) < 1e-12
      and np.array_equal(noax[(0.0, 0.0)], noax[(20.0, 0.0)]) and ref_json["t_check_s"] == TCHK)
for (bf, e), t in noax.items():
    ok = ok and t[0] > 0 and t[-1] <= T_TI and bool(np.all(np.diff(t) > 0))
for bf in BEATS:
    rows = ref_json["beats"]["%g" % bf]
    ok = ok and len(rows) == 27
    for r in rows:
        t = noax[(bf, key(r["E"]))]
        ok = ok and r["n_spikes"] == len(t) and r["n_before_t"] == [cnt(t, T) for T in TCHK]
check("C7 no-axon reference npz: 1800 s, dt 0.005 ms, f1 1000 Hz, parallel, 2.12 nA; 0-V/m trains of beats 0 and 20 "
      "identical; counts in reference_noaxon_1800s.json = npz", ok, "sha1 %s" % noax_sha)

# ------------------------------------------------------------------------------------------------ summary.tsv recheck
my_rows = []
for bf in BEATS:
    t0n = noax[(bf, 0.0)]
    for e in E_GRID:
        b, tn = idx(bf, e), noax[(bf, key(e))]
        my_rows.append([bf, key(e), int(n[b]), int(n[b] - n[i0]), len(tn) - len(t0n)]
                       + [cnt(sp[b], T) - cnt(sp[i0], T) for T in TCHK] + [cnt(tn, T) - cnt(t0n, T) for T in TCHK]
                       + [int(mc[b, 0]), int(mc[b, 1]), int(mc[b, 2]), int(mc[b, 3:].min()), int(mc[b, 3:].max())])
lines = open(os.path.join(RUN, "results", "summary.tsv")).read().splitlines()
frows = [ln.split("\t") for ln in lines[1:]]
ndiff = sum(1 for a, r in zip(frows, my_rows) if [float(a[0]), key(a[1])] + [int(x) for x in a[2:]] != r)
check("C8 results/summary.tsv recomputed from arbor1800.npz and the no-axon npz: 54 rows x 24 columns equal",
      len(frows) == len(my_rows) == 54 and len(lines[0].split("\t")) == 24 and ndiff == 0, "%d rows differ" % ndiff)

# ------------------------------------------------------------------------------------------------ CPU 10-s cross-check
det, ok = [], True
for bf, e, f in CPU_REF:
    j = json.load(open(os.path.join(HERE, f)))
    tc = np.asarray(j["spike_times"], dtype=float)
    b = idx(bf, e)
    ti = sp[b][sp[b] <= 10.0 + 1e-9]
    dmax = float(np.max(np.abs(ti - tc))) if len(ti) == len(tc) else float("inf")
    ok = ok and dmax < DT_S / 2 and abs(j["E"] - e) < 1e-12 and abs(j["f2"] - (1000.0 + bf)) < 1e-9 \
        and j.get("T", 10.0) == 10.0 and j.get("i_inject", 2.09) == 2.09 and j.get("dt", 0.005) == 0.005
    det.append("f2 %g E %g: %d/%d spikes, max |dt| %.2g s" % (1000 + bf, e, len(ti), len(tc), dmax))
check("C9 first 10 s on the IU H100 = local CPU runs from the same burn-in state (7 conditions)", ok, "; ".join(det))

# ------------------------------------------------------------------------------------------------ monitors
ok = mnames[:3] == ["ais_end", "first_node", "cut_end"] and len(mnames) == 106 and \
    all(m.startswith("term_") for m in mnames[3:])
mon_notes = []
for b in range(nsim):
    d = mc[b] - n[b]
    if np.all(d == 0):
        continue
    gap = 1e3 * (T_TI - sp[b][-1])
    isi = 1e3 * np.diff(sp[b][-50:])
    up, down = d[:2], d[2:]
    expl = (set(up.tolist()) <= {0, 1} and set(down.tolist()) <= {-1, 0}
            and (not np.any(up == 1) or gap > isi.min() - 2.0) and (not np.any(down == -1) or gap < 5.0))
    ok = ok and expl
    mon_notes.append("beat %s Hz, %g V/m: soma %d; AIS end %+d, first node %+d, cut end %+d, terminals %+d..%+d; "
                     "last somatic spike %.3f ms before 1800 s (last 49 ISIs %.3f-%.3f ms) -> %s" % (
                         "none" if np.isnan(beat[b]) else "%g" % beat[b], E[b], n[b], d[0], d[1], d[2],
                         d[3:].min(), d[3:].max(), gap, isi.min(), isi.max(),
                         "a spike in flight at 1800 s" if expl else "NOT explained"))
check("C10 monitors: AIS end, first node, cut end and all 103 terminals count every somatic spike; any difference "
      "is a spike in flight at 1800 s", ok, "%d simulation(s) with a difference%s" % (
          len(mon_notes), "".join("\n      " + s for s in mon_notes)))

# ------------------------------------------------------------------------------------------------ timing analysis
cells = {"arb": {}, "noax": {}}
t0a, t0n = sp[i0], noax[(0.0, 0.0)]
for c, t0 in (("arb", t0a), ("noax", t0n)):
    P0 = (t0[-1] - t0[0]) / (len(t0) - 1)
    edges = np.arange(0.0, T_TI + 1e-9, 60.0)
    wrate = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        w = t0[(t0 >= lo) & (t0 < hi)]
        wrate.append(1.0 / np.mean(np.diff(w)))
    cells[c] = dict(N0=len(t0), P0=P0, f0=1.0 / P0, margin=T_TI - t0[-1], wrate=np.array(wrate),
                    isi_lo=float(np.diff(t0).min()), isi_hi=float(np.diff(t0).max()))
R = {}
for bf in BEATS:
    for e in E_GRID:
        b = idx(bf, e)
        R[(bf, key(e))] = dict(
            n_arb=int(n[b]), dN_arb=int(n[b] - n[i0]), dN_noax=len(noax[(bf, key(e))]) - len(noax[(bf, 0.0)]),
            arb=lag_measures(t0a, sp[b], cells["arb"]["P0"]),
            noax=lag_measures(noax[(bf, 0.0)], noax[(bf, key(e))], cells["noax"]["P0"]),
            dN_arb_t=[cnt(sp[b], T) - cnt(t0a, T) for T in TCHK],
            dN_noax_t=[cnt(noax[(bf, key(e))], T) - cnt(noax[(bf, 0.0)], T) for T in TCHK],
            mon=[int(mc[b, 0]), int(mc[b, 1]), int(mc[b, 2]), int(mc[b, 3:].min()), int(mc[b, 3:].max())])

steps = [R[k][c]["step"] for k in R for c in ("arb", "noax")]
check("C11 one-to-one spike matching for the lag: largest change of lag between consecutive spikes far below one ISI",
      max(steps) < 1e-3, "max %.4f ms (ISI ~24.9 ms)" % (1e3 * max(steps)))
cons = all(R[k][c]["K"] == min(R[k]["n_arb"] if c == "arb" else len(noax[k]), cells[c]["N0"])
           and int(np.sum(R[k][c]["tt"] + R[k][c]["lag"] <= T_TI)) == R[k][c]["K"] for k in R for c in ("arb", "noax"))
check("C12 lag bookkeeping: matched spikes = min(N_E, N_0) and all lie within 1800 s", cons)


def f_end(t):
    w = t[t >= FIT_T0]
    return (len(w) - 1) / (w[-1] - w[0])


worst, wk = 0.0, None
for (bf, ek), r in R.items():
    if ek == 0.0:
        continue
    for c, t1, t0 in (("arb", sp[idx(bf, ek)], t0a), ("noax", noax[(bf, ek)], noax[(bf, 0.0)])):
        rel = abs((f_end(t1) - f_end(t0)) - r[c]["df"]) / abs(r[c]["df"])
        if rel > worst:
            worst, wk = rel, (bf, ek, c)
check("C13 rate change from the fit = rate change from the mean ISI over 60-1800 s (end-point estimator) within 5%",
      worst < 0.05, "largest difference %.2f%% (beat %g Hz, %g V/m, %s)" % (100 * worst, wk[0], wk[1], LBL[wk[2]]))

# ------------------------------------------------------------------------------------------------ write tables
with open(os.path.join(OUT, "checks.txt"), "x") as f:
    for name, ok, d in checks:
        f.write("%s  %s%s\n" % ("PASS" if ok else "FAIL", name, ("\n      " + d) if d else ""))

hdr = ["beat_hz", "E_V_per_m", "n_arbor", "dN_arbor", "dN_noaxon", "dNtime_arbor", "dNtime_noaxon",
       "lag_end_arbor_ms", "lag_end_noaxon_ms", "df_fit_arbor_mHz", "df_fit_noaxon_mHz", "ratio_df_arbor_over_noaxon",
       "onset_shift_arbor_ms", "onset_shift_noaxon_ms", "r2_arbor", "r2_noaxon", "resid_sd_arbor_ms",
       "resid_sd_noaxon_ms", "max_lag_step_arbor_ms", "max_lag_step_noaxon_ms", "mon_ais_end", "mon_first_node",
       "mon_cut_end", "mon_term_min", "mon_term_max"]
with open(os.path.join(OUT, "results_by_field.tsv"), "x") as f:
    f.write("\t".join(hdr) + "\n")
    for bf in BEATS:
        for e in E_GRID:
            r = R[(bf, key(e))]
            a, q = r["arb"], r["noax"]
            rt = ratio(a["df"], q["df"]) if e > 0 else float("nan")
            f.write("\t".join(str(x) for x in [bf, key(e), r["n_arb"], r["dN_arb"], r["dN_noax"],
                                                "%.4f" % a["dNt"], "%.4f" % q["dNt"],
                                                "%.4f" % (1e3 * a["lag_end"]), "%.4f" % (1e3 * q["lag_end"]),
                                                "%.5f" % (1e3 * a["df"]), "%.5f" % (1e3 * q["df"]), "%.4f" % rt,
                                                "%.4f" % (1e3 * a["onset"]), "%.4f" % (1e3 * q["onset"]),
                                                "%.5f" % a["r2"], "%.5f" % q["r2"],
                                                "%.4f" % (1e3 * a["resid_sd"]), "%.4f" % (1e3 * q["resid_sd"]),
                                                "%.4f" % (1e3 * a["step"]), "%.4f" % (1e3 * q["step"])] + r["mon"])
                    + "\n")

with open(os.path.join(OUT, "timecourse.tsv"), "x") as f:
    f.write("beat_hz\tE_V_per_m\tcell\tt_s\tdN_integer\tlag_ms\tdNtime\n")
    for bf in BEATS:
        for e in E_GRID[1:]:
            r = R[(bf, key(e))]
            for c, dn in (("arbor", r["dN_arb_t"]), ("noaxon", r["dN_noax_t"])):
                L = r["arb" if c == "arbor" else "noax"]
                for T, d, lg, dt_ in zip(TCHK, dn, L["lag_at"], L["dNt_at"]):
                    f.write("%g\t%g\t%s\t%g\t%d\t%.4f\t%.4f\n" % (bf, key(e), c, T, d, 1e3 * lg, dt_))

with open(os.path.join(OUT, "baseline_rate_60s.tsv"), "x") as f:
    f.write("window_start_s\trate_arbor_hz\trate_noaxon_hz   (1 / mean ISI within the window, 0 V/m)\n")
    for k in range(len(cells["arb"]["wrate"])):
        f.write("%g\t%.5f\t%.5f\n" % (60.0 * k, cells["arb"]["wrate"][k], cells["noax"]["wrate"][k]))

# ------------------------------------------------------------------------------------------------ figures
plt.rcParams.update({"axes.edgecolor": "#c2c2c2", "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
                     "axes.titlesize": 10})
fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
Epos = [e for e in E_GRID if e > 0]
for col, bf in enumerate(BEATS):
    ax = axs[0, col]
    ax.plot(E_GRID, [R[(bf, key(e))]["arb"]["dNt"] for e in E_GRID], "-", color=C_ARB, lw=2,
            label=LBL["arb"] + ", from spike timing")
    ax.plot(E_GRID, [R[(bf, key(e))]["noax"]["dNt"] for e in E_GRID], "--", color=C_NOAX, lw=2,
            label=LBL["noax"] + ", from spike timing")
    ax.plot(E_GRID, [R[(bf, key(e))]["dN_arb"] for e in E_GRID], "o", color=C_ARB, ms=6,
            label=LBL["arb"] + ", spike count")
    ax.plot(E_GRID, [R[(bf, key(e))]["dN_noax"] for e in E_GRID], "s", mfc="none", mew=1.5, color=C_NOAX, ms=6,
            label=LBL["noax"] + ", spike count")
    ax.axhline(0, color="#c2c2c2", lw=0.8)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("E (V/m)")
    ax.set_ylabel("spikes vs 0 V/m over 1800 s")
    ax.set_title("beat %g Hz: change in spike count" % bf)
    ax = axs[1, col]
    ax.loglog(Epos, [-1e3 * R[(bf, key(e))]["arb"]["df"] for e in Epos], "o-", color=C_ARB, ms=5, lw=2,
              label=LBL["arb"])
    ax.loglog(Epos, [-1e3 * R[(bf, key(e))]["noax"]["df"] for e in Epos], "s--", mfc="none", mew=1.5,
              color=C_NOAX, ms=5, lw=2, label=LBL["noax"])
    ax.axhline(1e3 / T_TI, color=C_REF, lw=1, ls=":")
    ax.text(0.105, 1e3 / T_TI * 1.25, "1 spike per 1800 s", color=C_REF, fontsize=8)
    ax.set_xlabel("E (V/m)")
    ax.set_ylabel("rate decrease (mHz), fit to spike timing 60-1800 s")
    ax.set_title("beat %g Hz: steady rate change" % bf)
axs[0, 0].legend(fontsize=7.5, loc="upper right")
axs[1, 0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_dN_vs_E.png"), dpi=150)
plt.close(fig)

fig, axs = plt.subplots(2, len(LAG_FIELDS), figsize=(16, 6.4), sharex=True)
for row, bf in enumerate(BEATS):
    for col, e in enumerate(LAG_FIELDS):
        ax = axs[row, col]
        for c, clr, ls in (("arb", C_ARB, "-"), ("noax", C_NOAX, "--")):
            L = R[(bf, key(e))][c]
            ax.plot(L["tt"][::20], 1e3 * L["lag"][::20], ls, color=clr, lw=1.3, label=LBL[c])
        ax.set_title("beat %g Hz, %g V/m" % (bf, e))
        if col == 0:
            ax.set_ylabel("spike delay vs 0 V/m (ms)")
        if row == 1:
            ax.set_xlabel("time of TI (s)")
axs[0, 0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_lag_timecourse.png"), dpi=150)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ summary
A, Nn = cells["arb"], cells["noax"]
S = []
S.append("Analysis of the IU 1800-s arbor run, written %s by %s (sha1 %s)" % (
    time.strftime("%Y-%m-%d %H:%M:%S"), os.path.abspath(__file__), sha1(os.path.abspath(__file__))))
S.append("Run: %s" % RUN)
S.append("  arbor1800.npz sha1 %s; %s, %.1f GPU-h" % (sha1(os.path.join(RUN, "results", "arbor1800.npz")),
                                                       dev["gpu"], prog["gpu_s"] / 3600.0))
S.append("No-axon reference: %s (sha1 %s)" % (NOAX, noax_sha))
S.append("")
S.append("Checks: %d/%d PASS (details in checks.txt)" % (sum(c[1] for c in checks), len(checks)))
for name, ok, d in checks:
    S.append("  %s  %s" % ("PASS" if ok else "FAIL", name))
S.append("")
S.append("Baseline (0 V/m):")
for c, nm in (("arb", LBL["arb"]), ("noax", LBL["noax"])):
    x = cells[c]
    S.append("  %s: %d spikes = %.4f spikes/s; mean ISI %.5f ms (ISIs %.3f-%.3f ms); 60-s windows %.4f-%.4f Hz; "
             "last spike %.3f ms before 1800 s" % (nm, x["N0"], x["N0"] / T_TI, 1e3 * x["P0"], 1e3 * x["isi_lo"],
                                                    1e3 * x["isi_hi"], x["wrate"].min(), x["wrate"].max(),
                                                    1e3 * x["margin"]))
S.append("")
S.append("Per field (all spikes of 1800 s; dN = count; dN_time = -lag/P0 at the last common spike; df from the "
         "straight-line fit of lag over 60-1800 s):")
for bf in BEATS:
    S.append("beat %g Hz" % bf)
    S.append("   E V/m |  dN arbor  no-axon | dN_time arbor  no-axon | df mHz arbor  no-axon | ratio | onset ms arbor"
             "  no-axon | R2 arbor")
    for e in Epos:
        r = R[(bf, key(e))]
        a, q = r["arb"], r["noax"]
        S.append("   %5.2f | %+8d %+8d | %+13.3f %+8.3f | %+12.4f %+8.4f | %5.3f | %+14.4f %+8.4f | %.4f" % (
            e, r["dN_arb"], r["dN_noax"], a["dNt"], q["dNt"], 1e3 * a["df"], 1e3 * q["df"], ratio(a["df"], q["df"]),
            1e3 * a["onset"], 1e3 * q["onset"], a["r2"]))
S.append("")
for bf in BEATS:
    lo = [ratio(R[(bf, key(e))]["arb"]["df"], R[(bf, key(e))]["noax"]["df"]) for e in Epos if e <= 1.0 + 1e-9]
    hi = [ratio(R[(bf, key(e))]["arb"]["df"], R[(bf, key(e))]["noax"]["df"]) for e in Epos if e > 1.0 + 1e-9]
    first = {c: next((e for e in Epos if R[(bf, key(e))]["dN_" + c] != 0), None) for c in ("arb", "noax")}
    s_lo = {c: loglog_slope([e for e in Epos if e <= 1.0 + 1e-9],
                            [R[(bf, key(e))][c]["df"] for e in Epos if e <= 1.0 + 1e-9]) for c in ("arb", "noax")}
    s_hi = {c: loglog_slope([e for e in Epos if e >= 1.0 - 1e-9],
                            [R[(bf, key(e))][c]["df"] for e in Epos if e >= 1.0 - 1e-9]) for c in ("arb", "noax")}
    npos = sum(1 for e in Epos for c in ("arb", "noax") if R[(bf, key(e))][c]["df"] >= 0)
    S.append("beat %g Hz: df arbor/no-axon %.3f-%.3f at 0.1-1 V/m, %.3f-%.3f at 1.1-5 V/m; first field with a count "
             "change: arbor %s, no-axon %s V/m; log-log slope of |df| vs E (descriptive fit): arbor %.2f / %.2f, "
             "no-axon %.2f / %.2f (0.1-1 / 1-5 V/m); fields with df >= 0: %d" % (
                 bf, np.nanmin(lo), np.nanmax(lo), np.nanmin(hi), np.nanmax(hi), first["arb"], first["noax"], s_lo["arb"], s_hi["arb"],
                 s_lo["noax"], s_hi["noax"], npos))
S.append("")
S.append("Count bookkeeping: a spike leaves the 1800-s count when the accumulated delay passes the 0-V/m train's "
         "last-spike margin (arbor %d steps = %.3f ms, no axon %d steps = %.3f ms; 1 step = 5 us)" % (
             round(A["margin"] / DT_S), 1e3 * A["margin"], round(Nn["margin"] / DT_S), 1e3 * Nn["margin"]))
for bf in BEATS:
    for c in ("arb", "noax"):
        first = next((e for e in Epos if R[(bf, key(e))]["dN_" + c] != 0), None)
        if first is None:
            continue
        prev = Epos[Epos.index(first) - 1] if Epos.index(first) > 0 else None
        S.append("  beat %g Hz, %s: first count change at %g V/m; delay at the last common spike %d steps there, "
                 "%s; margin %d steps" % (
                     bf, LBL[c], first, round(R[(bf, key(first))][c]["lag_end"] / DT_S),
                     "%d steps at %g V/m" % (round(R[(bf, key(prev))][c]["lag_end"] / DT_S), prev) if prev else "-",
                     round(cells[c]["margin"] / DT_S)))
S.append("")
S.append("Files: checks.txt, results_by_field.tsv, timecourse.tsv (60-1800 s), baseline_rate_60s.tsv, "
         "fig1_dN_vs_E.png, fig2_lag_timecourse.png")
with open(os.path.join(OUT, "summary.txt"), "x") as f:
    f.write("\n".join(S) + "\n")
print("\n".join(S))
print("output:", OUT)
