#!/usr/bin/env python3
"""Spontaneous spikes of a host + axon without input (Plan W S1, 2026-11-21).
Usage (NEURON venv, python -I -B): spont.py HOST VARIANT BUILDS_DIR OUTDIR [DIAG]
DIAG (report-only diagnostics, not model changes): epasHOST = every axon e_pas set to the host soma's e_pas;
nap0 = gNap_Et2bar = 0 in the axon; written as spont_HOST_VARIANT_DIAG.json.
3 s at dt 0.025 ms from finitialize(-65), 36 degC (as composites rest); spikes = upward 0-mV crossings
(NetCon) at soma(1) and at the axon[0] end; writes OUTDIR/spont_HOST_VARIANT.json (new)."""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import composites as cp      # noqa: E402
import axon_attach as aa     # noqa: E402


def main(host, variant, builds, outdir, diag=""):
    h = cp.load()
    tmpl, src, axis = cp.HOSTS[host]
    c, soma, hs = cp.make_host(h, host)
    mons = {"soma(1)": soma(1)}
    if variant != "none":
        spec = json.load(open(os.path.join(builds, src, "spec_%s.json" % variant)))
        if host == "TI":
            r = aa.attach(h, spec, c.ais2, 1.0, axis, drop_iseg=True, prefix="arb")
        else:
            r = aa.attach(h, spec, soma, spec["sections"][0]["parent_x"], axis, drop_iseg=False, prefix="axon",
                          e_pas=cp.axon_e_pas(host, soma))       # FS: -73 mV (user decision 2026-11-21)
            mons["axon[0](1)"] = r["sections"][0](1)
        for sec in r["sections"]:
            for seg in sec:
                if diag == "epasHOST":
                    seg.e_pas = soma(0.5).e_pas
                if diag == "nap0" and h.ismembrane("Nap_Et2", sec=sec):
                    seg.gNap_Et2bar_Nap_Et2 = 0.0
    vecs, ncs = {}, []
    for k, seg in mons.items():
        vecs[k] = h.Vector()
        nc = h.NetCon(seg._ref_v, None, sec=seg.sec)
        nc.threshold = 0.0
        nc.record(vecs[k])
        ncs.append(nc)
    h.dt, h.celsius = cp.DT, cp.CELSIUS
    h.finitialize(cp.V_INIT)
    h.fcurrent()
    while h.t < cp.T_REST - 1e-9:
        h.fadvance()
    out = {"host": host, "variant": variant, "diag": diag, "host_soma_e_pas": soma(0.5).e_pas,
           "axon_e_pas_override": r["e_pas_override"] if variant != "none" else None, "spikes": {k: list(v.as_numpy()) for k, v in vecs.items()}}
    with open(os.path.join(outdir, "spont_%s_%s%s.json" % (host, variant, "_" + diag if diag else "")), "x") as f:
        json.dump(out, f)
    for k, v in out["spikes"].items():
        s = v
        print(host, variant, diag, k, "n=%d" % len(s), "first %.1f ms" % s[0] if s else "",
              "rate in last 2 s %.2f Hz" % (sum(1 for x in s if x >= 1000.0) / 2.0))


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
