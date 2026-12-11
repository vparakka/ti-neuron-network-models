#!/usr/bin/env python3
"""IU HPC driver (2026-11-23): 1800 s of TI for the TI_pyramidal cell with the Plan W L5 axon arbor (TIAX corrected),
at beat frequencies 0 and 20 Hz and every field <= 5 V/m of the no-axon 1800-s run's step-8 grid.
Request (PI, via the user, 2026-11-23): "re-run the long run on the model with the new axon, at 0 and 20 Hz beat
frequency, and at those lower field strengths up to 5 V/m". User's choices (2026-11-23): the original grid <= 5 V/m
(53 simulations: 0 V/m once, 26 fields x 2 beats) and an IU HPC GPU package as for the no-axon run.

Model: ti_arbor.build_cell_arbor(model/spec_TIAX_corrected.npz, 'full') (the 15 TI_pyramidal compartments
plus the L5_TTPC2_cADpyr232_1 arbor: 3176 nodes), 2.09 nA at the soma (the arbor cell's 40-Hz current, chosen
2026-11-22 by the strict rule: smallest 0.01-nA multiple that settles at >= 40 Hz), from its burn-in
(model/state_arbor_2.090000.npz: settled at 50 s, 40.1152 Hz); dt 0.005 ms; f1 = 1000 Hz, f2 = f1 + beat; parallel
field (x = apical axis); t = 0 at the start of TI, as in the no-axon step 8 and the 2026-11-21 10-s arbor runs.
Solver: gpu_arbor (float64, one GPU block per simulation; `check` compares it with the CPU solver).
No-axon reference: model/reference_noaxon_1800s.json (run_20261010_221724 step 8, 2.12 nA, same grid).

Commands (job.sh runs them; submit.sh submits them; README.md):
  check [--check-s S] [--timing-steps K] [--time-task T]   self-test (GPU vs CPU over S s at 3 conditions;
        save/restore) and the time estimate for the 53 simulations
  setup RUN [--ti S]       writes RUN/settings.json (login node, no GPU)
  task RUN [--time-limit L --job-start S]   runs or continues the 53 simulations; a checkpoint every CKPT_S s of
        wall time and STOP_S s before the job's time limit. Exit 3 = stopped for the time limit (checkpoint saved),
        4 = another job is running the task
  finish RUN               results/summary.tsv, summary.txt and delta_n.png
  status RUN               progress
  missing RUN              prints 'task' (not complete), 'finish' (complete, no summary) or nothing
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model")
sys.path[:0] = [HERE, MODEL]
import numpy as np                                        # noqa: E402

SPEC = os.path.join(MODEL, "spec_TIAX_corrected.npz")
STATE = os.path.join(MODEL, "state_arbor_2.090000.npz")
REF = os.path.join(MODEL, "reference_noaxon_1800s.json")
I_INJECT = 2.09          # nA (arbor cell's 40-Hz current, 2026-11-22)
DT = 0.005               # ms (as the no-axon 1800-s run)
F1 = 1000.0              # Hz
BEATS = (0.0, 20.0)      # Hz (request)
TI_DURATION_S = 1800.0   # s of TI (request: "the long run")
SPIKE_CAP = 200001       # somatic spikes per simulation (111 Hz on average over 1800 s; the runs fire about 40 Hz)
CKPT_S = 1800.0          # s of wall time between checkpoints
STOP_S = 900.0           # stop this many s before the job's time limit
CHECK_CONDS = [(F1, 0.0), (F1, 5.0), (F1 + 20.0, 5.0)]   # (f2, E) of the self-test


def log(msg=""):
    print("[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def verify_manifest():
    bad = []
    for line in open(os.path.join(HERE, "MANIFEST.tsv")):
        if line.startswith("#") or not line.strip():
            continue
        name, sha = line.rstrip("\n").split("\t")[:2]
        p = os.path.join(MODEL, name)
        if not os.path.exists(p) or hashlib.sha1(open(p, "rb").read()).hexdigest() != sha:
            bad.append(name)
    if bad:
        raise SystemExit("model files missing or changed (MANIFEST.tsv): %s" % ", ".join(bad))


def parse_limit(s):
    """Slurm time (D-HH:MM:SS, HH:MM:SS, MM:SS or MM) -> s."""
    d = 0
    if "-" in s:
        d_, s = s.split("-", 1)
        d = int(d_)
    p = [int(x) for x in s.split(":")]
    if len(p) == 1:
        sec = p[0] * 60
    elif len(p) == 2:
        sec = p[0] * 60 + p[1]
    else:
        sec = p[0] * 3600 + p[1] * 60 + p[2]
    return d * 86400 + sec


def conditions():
    ref = json.load(open(REF))
    E = [float(e) for e in ref["E_fields"]]
    assert E[0] == 0.0 and all(0.0 < e <= 5.0 for e in E[1:])
    conds = [dict(beat=None, f2=F1, E=0.0)]                    # 0 V/m: no field, the beat does not matter
    for bf in BEATS:
        conds += [dict(beat=bf, f2=F1 + bf, E=e) for e in E[1:]]
    return conds


def build():
    import ti_arbor as ta
    cell = ta.build_cell_arbor(SPEC, "full")
    z = np.load(STATE)
    assert abs(float(z["i_inject"]) - I_INJECT) < 1e-12 and str(z["status"]) == "settled"
    a = cell["arbor"]
    mon = [a["ais_end"], a["first_node"], a["cut_end"]] + list(a["terminals"])
    names = ["ais_end", "first_node", "cut_end"] + ["term_%d" % t for t in a["terminals"]]
    return ta, cell, z["state"].copy(), mon, names


def new_gpu(ga, ta, cell, st0, mon, conds, spike_cap=SPIKE_CAP):
    B = len(conds)
    return ga.ArborGPU(cell, np.repeat(st0[None], B, 0), F1, [c[0] for c in conds], [c[1] for c in conds],
                       orientation="parallel", i_inject=I_INJECT, dt=DT, t_start=0.0, inject_comp=0, mon_idx=mon,
                       mon_thresh=ta.MON_THRESH, spike_cap=spike_cap)


def device():
    from numba import cuda
    d = cuda.get_current_device()
    import numba
    import numba_cuda
    return dict(gpu=d.name.decode() if isinstance(d.name, bytes) else str(d.name),
                cc="%d.%d" % d.compute_capability, sms=int(d.MULTIPROCESSOR_COUNT), numba=numba.__version__,
                numba_cuda=numba_cuda.__version__, numpy=np.__version__, python=sys.version.split()[0])


# --------------------------------------------------------------------------------------------------------- check
def cmd_check(a):
    verify_manifest()
    import gpu_arbor as ga
    info = device()
    log("device %s" % info)
    ta, cell, st0, mon, _ = build()
    p = ga.tree_plan(cell["parent"])
    log("cell: %d nodes; chains %d in %d levels, longest %d nodes, depth %d, barrier path %d; fast=%s" % (
        cell["n_comp"], p["n_chains"], p["n_levels"], p["max_chain"], p["depth"], p["barrier_path"], ga.FAST))
    n = int(round(a.check_s / (DT * 1e-3)))
    ok_all = True
    t0 = time.time()
    g = new_gpu(ga, ta, cell, st0, mon, CHECK_CONDS)
    g.advance(n)
    dG = g.get_state()
    sG = ga.ArborGPU.spike_lists(dG)
    log("GPU self-test run: %d steps x %d conditions in %.1f s (compilation included)" % (n, len(CHECK_CONDS),
                                                                                        time.time() - t0))
    for b, (f2, E) in enumerate(CHECK_CONDS):
        t1 = time.time()
        r = ta.run_simulation_arbor(cell, f1=F1, f2=f2, E_field=E, orientation="parallel", duration=a.check_s,
                                    dt=DT, i_inject=I_INJECT, inject_comp=0, rec_every=0, state=st0.copy(),
                                    mon_idx=mon, mon_buf=1000)
        sc = r["spike_times"]
        same_n = len(sc) == len(sG[b])
        dtm = float(np.max(np.abs(sc - sG[b]))) if same_n and len(sc) else 0.0
        dst = float(np.abs(r["final_state"] - dG["state"][b]).max())
        mon_eq = bool(np.array_equal(r["mon_n"], dG["mon_n"][b]))
        ok = same_n and dtm <= DT * 1e-3 + 1e-12 and mon_eq and dst < 1e-6
        ok_all &= ok
        log("GPU vs CPU, f2 %g Hz, %g V/m, %g s: spikes %d / %d, max |dt| %.3g s, monitors equal %s, final state "
            "max |d| %.3g (CPU %.1f s) -> %s" % (f2, E, a.check_s, len(sc), len(sG[b]), dtm, mon_eq, dst,
                                                 time.time() - t1, "PASS" if ok else "FAIL"))
    h = new_gpu(ga, ta, cell, st0, mon, CHECK_CONDS)
    h.advance(n // 2)
    d1 = h.get_state()
    h2 = new_gpu(ga, ta, cell, st0, mon, CHECK_CONDS)
    h2.set_state(d1)
    h2.advance(n - n // 2)
    dH = h2.get_state()
    same = all(np.array_equal(dG[k], dH[k]) for k in ("state", "was_above", "t_last", "n_spk", "spikes", "mon_n",
                                                         "mon_above"))
    ok_all &= same
    log("save/restore (2 x %d steps vs %d): bit-identical %s -> %s" % (n // 2, n, same, "PASS" if same else "FAIL"))
    conds = [(c["f2"], c["E"]) for c in conditions()]
    g = new_gpu(ga, ta, cell, st0, mon, conds)
    g.advance(500)
    t1 = time.time()
    g.advance(a.timing_steps)
    ms = 1e3 * (time.time() - t1) / a.timing_steps
    n_run = int(round(TI_DURATION_S / (DT * 1e-3)))
    hours = ms * 1e-3 * n_run / 3600.0
    per_job = (parse_limit(a.time_task) - STOP_S - 600.0) / 3600.0
    log("timing: %d simulations x %d steps: %.4f ms/step -> %g s of TI about %.1f h of GPU time (estimate); "
        "with TIME_TASK %s about %d job(s)" % (len(conds), a.timing_steps, ms, TI_DURATION_S, hours, a.time_task,
                                               int(np.ceil(hours / max(per_job, 0.1)))))
    log("CHECK %s" % ("ALL PASS" if ok_all else "FAILED"))
    return 0 if ok_all else 1


# --------------------------------------------------------------------------------------------------------- setup
def settings_path(run):
    return os.path.join(run, "settings.json")


def cmd_setup(a):
    verify_manifest()
    conds = conditions()
    st = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), package=HERE, ti_s=float(a.ti), dt_ms=DT, f1_hz=F1,
              beats_hz=list(BEATS), i_inject_nA=I_INJECT, orientation="parallel", spike_cap=SPIKE_CAP,
              n_steps=int(round(a.ti / (DT * 1e-3))), conditions=conds, state_file=os.path.basename(STATE),
              spec_file=os.path.basename(SPEC), reference=os.path.basename(REF),
              manifest=open(os.path.join(HERE, "MANIFEST.tsv")).read())
    with open(settings_path(a.run), "x") as f:
        json.dump(st, f, indent=1)
    print("%d simulations (0 V/m once; beats %s Hz x %d fields <= 5 V/m), %g s of TI each" % (
        len(conds), "/".join("%g" % b for b in BEATS), (len(conds) - 1) // len(BEATS), a.ti))


def load_settings(run):
    return json.load(open(settings_path(run)))


# --------------------------------------------------------------------------------------------------------- task
def _lock_path(run):
    return os.path.join(run, "task.lock")


def _me():
    return dict(job=os.environ.get("SLURM_JOB_ID", ""), host=socket.gethostname(), pid=os.getpid(),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def _holder_alive(h):
    if h.get("job"):
        try:
            out = subprocess.run(["squeue", "-h", "-j", h["job"], "-o", "%T"], capture_output=True, text=True,
                                 timeout=60).stdout.strip()
            return out in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED")
        except (OSError, subprocess.SubprocessError):
            return True                                      # cannot tell: assume it runs
    if h.get("host") == socket.gethostname():
        try:
            os.kill(int(h["pid"]), 0)
            return True
        except (OSError, ValueError):
            return False
    return True


def acquire(run):
    p = _lock_path(run)
    me = _me()
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps(me).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                h = json.load(open(p))
            except (OSError, ValueError):
                h = {}
            if h.get("job") and h.get("job") == me["job"]:
                os.remove(p)                                # this job's own leftover (requeue)
                continue
            if _holder_alive(h):
                log("task.lock held by %s; stopping" % h)
                return False
            log("stale task.lock %s removed" % h)
            os.remove(p)
    return False


def release(run):
    try:
        os.remove(_lock_path(run))
    except OSError:
        pass


def save_ckpt(run, g):
    d = os.path.join(run, "ckpt")
    os.makedirs(d, exist_ok=True)
    s = g.get_state()
    tmp = os.path.join(d, "ckpt_tmp.npz")
    np.savez(tmp, **s)
    os.replace(tmp, os.path.join(d, "ckpt.npz"))
    prog = dict(k=int(g.k), t_s=g.k * DT * 1e-3, time=time.strftime("%Y-%m-%d %H:%M:%S"), gpu_s=g.gpu_s,
                n_spikes_min=int(s["n_spk"].min()), n_spikes_max=int(s["n_spk"].max()),
                overflow=int(s["overflow"].sum()))
    tmpj = os.path.join(d, "progress_tmp.json")
    with open(tmpj, "w") as f:
        json.dump(prog, f)
    os.replace(tmpj, os.path.join(d, "progress.json"))
    return s


def cmd_task(a):
    run = os.path.abspath(a.run)
    verify_manifest()
    st = load_settings(run)
    if os.path.exists(os.path.join(run, "results", "arbor1800.npz")):
        log("task already complete")
        return 0
    if not acquire(run):
        return 4
    try:
        import gpu_arbor as ga
        info = device()
        log("device %s" % info)
        ta, cell, st0, mon, names = build()
        conds = [(c["f2"], c["E"]) for c in st["conditions"]]
        g = new_gpu(ga, ta, cell, st0, mon, conds, st["spike_cap"])
        n_total = int(st["n_steps"])
        ck = os.path.join(run, "ckpt", "ckpt.npz")
        if os.path.exists(ck):
            g.set_state(dict(np.load(ck)))
            log("resumed from the checkpoint at step %d of %d (%.1f s of TI)" % (g.k, n_total, g.k * DT * 1e-3))
        else:
            log("started: %d simulations, %d steps each" % (len(conds), n_total))
        deadline = None
        if a.time_limit:
            start = float(a.job_start) if a.job_start else time.time()
            deadline = start + parse_limit(a.time_limit) - STOP_S
            log("time limit %s: stops by %s" % (a.time_limit, time.strftime("%Y-%m-%d %H:%M:%S",
                                                                           time.localtime(deadline))))
        while g.k < n_total:
            nxt = time.time() + CKPT_S
            dl = nxt if deadline is None else min(nxt, deadline)
            g.advance(n_total - g.k, deadline=dl, progress_s=0)
            s = save_ckpt(run, g)
            if s["overflow"].any():
                raise RuntimeError("spike buffer full (more than %d spikes in a simulation)" % st["spike_cap"])
            log("checkpoint: step %d of %d (%.1f s of TI), %.3f ms/step so far" % (
                g.k, n_total, g.k * DT * 1e-3, 1e3 * g.gpu_s / max(g.k, 1)))
            if g.k < n_total and deadline is not None and time.time() >= deadline:
                log("stopping for the time limit (checkpoint saved)")
                return 3
        s = g.get_state()
        spikes = ga.ArborGPU.spike_lists(s)
        res = os.path.join(run, "results")
        os.makedirs(res, exist_ok=True)
        sp = np.empty(len(spikes), dtype=object)
        for b, x in enumerate(spikes):
            sp[b] = x
        tmp = os.path.join(res, "arbor1800_tmp.npz")
        np.savez(tmp, beat=np.array([np.nan if c["beat"] is None else c["beat"] for c in st["conditions"]]),
                 f1=F1, f2=np.array([c["f2"] for c in st["conditions"]]),
                 E=np.array([c["E"] for c in st["conditions"]]), spike_times=sp, n_spikes=s["n_spk"],
                 mon_names=np.array(names), mon_counts=s["mon_n"], final_state=s["state"], ti_s=st["ti_s"],
                 dt_ms=DT, i_inject_nA=I_INJECT, gpu_seconds=g.gpu_s, device=json.dumps(info),
                 settings=json.dumps(st))
        os.replace(tmp, os.path.join(res, "arbor1800.npz"))
        log("task complete: %d simulations, %g s of TI, spikes %d-%d, %.1f GPU h" % (
            len(conds), st["ti_s"], s["n_spk"].min(), s["n_spk"].max(), g.gpu_s / 3600.0))
        return 0
    finally:
        release(run)


# --------------------------------------------------------------------------------------------------------- finish
def cmd_finish(a):
    run = os.path.abspath(a.run)
    z = np.load(os.path.join(run, "results", "arbor1800.npz"), allow_pickle=True)
    ref = json.load(open(REF))
    ti = float(z["ti_s"])
    beat, E, n = z["beat"], z["E"], z["n_spikes"].astype(int)
    sp = z["spike_times"]
    tchk = [t for t in ref["t_check_s"] if t <= ti + 1e-9]
    i0 = int(np.flatnonzero(E == 0.0)[0])
    n0 = int(n[i0])
    n0_t = [int(np.sum(sp[i0] < t)) for t in tchk]
    mc = z["mon_counts"]
    rows, txt = [], []
    txt.append("TI_pyramidal + L5 axon arbor (TIAX corrected), %.2f nA, %g s of TI, f1 %g Hz, parallel, dt %g ms; "
               "no-axon reference: %s (%.2f nA)" % (float(z["i_inject_nA"]), ti, float(z["f1"]), float(z["dt_ms"]),
                                                    ref["source"], ref["i_inject_nA"]))
    txt.append("0 V/m: arbor %d spikes (%.4f Hz); no-axon %d" % (n0, n0 / ti, ref["beats"]["0"][0]["n_spikes"]))
    hdr = ["beat_hz", "E_V_per_m", "n_arbor", "dN_arbor", "dN_noaxon"] + \
          ["dN_arbor_t%g" % t for t in tchk] + ["dN_noaxon_t%g" % t for t in tchk] + \
          ["mon_ais_end", "mon_first_node", "mon_cut_end", "mon_term_min", "mon_term_max"]
    for bf in BEATS:
        rr = {r["E"]: r for r in ref["beats"]["%g" % bf]}
        r0 = rr[0.0]
        txt.append("beat %g Hz: E (V/m): dN arbor | dN no-axon (spikes over %g s)" % (bf, ti))
        for b in [i0] + list(np.flatnonzero(beat == bf)):
            e = float(E[b])
            dn = int(n[b]) - n0
            dnt = [int(np.sum(sp[b] < t)) - x for t, x in zip(tchk, n0_t)]
            rf = rr[e]
            dref = rf["n_spikes"] - r0["n_spikes"] if ti == ref["ti_duration_s"] else None
            dref_t = [rf["n_before_t"][ref["t_check_s"].index(t)] - r0["n_before_t"][ref["t_check_s"].index(t)]
                      for t in tchk]
            rows.append([bf, e, int(n[b]), dn, "" if dref is None else dref] + dnt + dref_t +
                        [int(mc[b, 0]), int(mc[b, 1]), int(mc[b, 2]), int(mc[b, 3:].min()), int(mc[b, 3:].max())])
            txt.append("  %5.2f: %+6d | %s   (AIS end/first node/cut end %d/%d/%d, terminals %d-%d)" % (
                e, dn, "%+6d" % dref if dref is not None else "  n/a", mc[b, 0], mc[b, 1], mc[b, 2],
                mc[b, 3:].min(), mc[b, 3:].max()))
    with open(os.path.join(run, "results", "summary.tsv"), "x") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    with open(os.path.join(run, "results", "summary.txt"), "x") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, bf in zip(axs, BEATS):
            rs = [r for r in rows if r[0] == bf]
            ax.plot([r[1] for r in rs], [r[3] for r in rs], "o-", ms=3, label="with axon arbor (%.2f nA)" %
                    float(z["i_inject_nA"]))
            if all(r[4] != "" for r in rs):
                ax.plot([r[1] for r in rs], [r[4] for r in rs], "s--", ms=3, label="no axon (%.2f nA)" %
                        ref["i_inject_nA"])
            ax.axhline(0, color="k", lw=0.5)
            ax.set_yscale("symlog", linthresh=1)
            ax.set_xlabel("E (V/m)")
            ax.set_title("beat %g Hz" % bf)
            ax.grid(alpha=0.3)
        axs[0].set_ylabel("spikes vs 0 V/m over %g s" % ti)
        axs[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(run, "results", "delta_n.png"), dpi=150)
        plt.close(fig)
    except Exception as e:                                   # the tables are the result; the figure is optional
        print("figure skipped:", e)
    return 0


# --------------------------------------------------------------------------------------------------------- status
def cmd_status(a):
    run = os.path.abspath(a.run)
    st = load_settings(run)
    print("run %s: %d simulations, %g s of TI (%d steps)" % (run, len(st["conditions"]), st["ti_s"], st["n_steps"]))
    if os.path.exists(os.path.join(run, "results", "arbor1800.npz")):
        print("task complete" + ("; summary written" if os.path.exists(os.path.join(run, "results", "summary.txt"))
                                 else "; finish not run yet"))
        return 0
    pj = os.path.join(run, "ckpt", "progress.json")
    if os.path.exists(pj):
        p = json.load(open(pj))
        print("checkpoint %s: step %d of %d (%.1f%%, %.1f s of TI), %.3f ms/step, spikes %d-%d" % (
            p["time"], p["k"], st["n_steps"], 100.0 * p["k"] / st["n_steps"], p["t_s"],
            1e3 * p["gpu_s"] / max(p["k"], 1), p["n_spikes_min"], p["n_spikes_max"]))
    else:
        print("no checkpoint yet")
    if os.path.exists(_lock_path(run)):
        print("task.lock: %s" % open(_lock_path(run)).read())
    return 0


def cmd_missing(a):
    run = os.path.abspath(a.run)
    if not os.path.exists(os.path.join(run, "results", "arbor1800.npz")):
        print("task")
    elif not os.path.exists(os.path.join(run, "results", "summary.txt")):
        print("finish")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--check-s", type=float, default=0.1)
    c.add_argument("--timing-steps", type=int, default=20000)
    c.add_argument("--time-task", default="2-00:00:00")
    s = sub.add_parser("setup")
    s.add_argument("run")
    s.add_argument("--ti", type=float, default=TI_DURATION_S)
    t = sub.add_parser("task")
    t.add_argument("run")
    t.add_argument("--time-limit", default="")
    t.add_argument("--job-start", default="")
    for name in ("finish", "status", "missing"):
        sub.add_parser(name).add_argument("run")
    a = ap.parse_args()
    return dict(check=cmd_check, setup=cmd_setup, task=cmd_task, finish=cmd_finish, status=cmd_status,
                missing=cmd_missing)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
