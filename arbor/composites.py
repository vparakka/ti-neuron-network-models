#!/usr/bin/env python3
"""Plan W, step S1 (2026-11-21): host cells with the Blue Brain axons attached, in NEURON; counts, attachment
checks and resting profiles.

Usage (NEURON venv, python -I -B):  composites.py rest HOST VARIANT BUILDS_DIR OUTDIR
  HOST: RS | FS1 | FS2 | LTS | TI;  VARIANT: none | corrected | aberra;  writes OUTDIR/rest_HOST_VARIANT.json (new)
Hosts and axons (spec variants 'corrected' and 'aberra' from BUILDS_DIR/<cell>/spec_<variant>.json):
  RS   VC2010 Layer2_pyr     + L23_PC_cADpyr229_1 axon (from axon[0]), source axis = its apical axis -> +y
  FS1  VC2010 Layer2_basket  + L23_LBC_cNAC187_1 axon (from axon[0]), Blue Brain +y -> +y
  FS2  VC2010 Layer2_basket  + L23_LBC_cNAC187_2 axon (from axon[0]), Blue Brain +y -> +y
       FS1/FS2 axon e_pas = the FS host soma's -73 mV (user decision 2026-11-21; axon_e_pas below); outputs made
       before that decision used Blue Brain's -60.2 mV
  LTS  VC2010 Layer2_som     + L23_MC_cACint209_1 axon (from axon[0]), Blue Brain +y -> +y
  TI   test cell: TI_pyramidal soma + 2 AIS compartments (morphology, conductances with the
       tuned values, Hay forms = Blue Brain mods at 36 degC, nseg 1 each, AIS1(0) at soma(1), AIS2(0) at AIS1(1),
       soma centre at x = 0, AIS along -x to x = -60 um) + the L5_TTPC2_cADpyr232_1 arbor after Wang's initial
       segment, connected at AIS2(1); source axis = its apical axis -> +x (TI_pyramidal's apical direction)
  The axon is connected where the spec's axon[0] was (soma(parent_x), 0.5 for these cells) and starts at that
  point (axon_attach). VARIANT none = the host without an axon.
Resting runs: celsius 36, dt 0.025 ms, finitialize(-65), 3 s without input; V at t = 3 s (and 2.5 s, to show it
is steady) at every segment of the host and the axon, with path distance from soma(0.5).
VC2010 templates and mechanisms: vc2010_templates.hoc with nrn_mod (which holds copies
of the port's mod files), loaded before vc2010_net is imported, so the port does not load its own.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
VC = os.path.join(SIM, "network")
TIP = os.path.join(SIM, "neuron")
MODS = os.path.join(HERE, "nrn_mod")
CELSIUS, DT, V_INIT, T_REST = 36.0, 0.025, -65.0, 3000.0
HOSTS = {"RS": ("Layer2_pyr", "L23_PC_cADpyr229_1", (0.0, 1.0, 0.0)),
         "FS1": ("Layer2_basket", "L23_LBC_cNAC187_1", (0.0, 1.0, 0.0)),
         "FS2": ("Layer2_basket", "L23_LBC_cNAC187_2", (0.0, 1.0, 0.0)),
         "LTS": ("Layer2_som", "L23_MC_cACint209_1", (0.0, 1.0, 0.0)),
         "TI": (None, "L5_TTPC2_cADpyr232_1", (1.0, 0.0, 0.0))}
# User decision 2026-11-21: the FS axon's leak reverses at the FS host soma's e_pas (-73 mV) instead of Blue Brain's
# -60.2 mV (with -60.2 mV the VC2010 FS cell fired 58-72 Hz without input).  Other hosts keep the exported e_pas.
AXON_E_PAS_FROM_HOST = ("FS1", "FS2")
FS_HOST_E_PAS = -73.0


def axon_e_pas(host, soma):
    """e_pas override for the axon attached to this host (None = as exported)."""
    if host not in AXON_E_PAS_FROM_HOST:
        return None
    v = soma(0.5).e_pas
    assert v == FS_HOST_E_PAS, v
    return v


TI_GNAME = {"NaTa_t": "gNaTa_tbar_NaTa_t", "Nap_Et2": "gNap_Et2bar_Nap_Et2", "SKv3_1": "gSKv3_1bar_SKv3_1",
            "K_Pst": "gK_Pstbar_K_Pst", "K_Tst": "gK_Tstbar_K_Tst", "Im": "gImbar_Im", "Ca_HVA": "gCa_HVAbar_Ca_HVA",
            "Ca_LVAst": "gCa_LVAstbar_Ca_LVAst", "Ih": "gIhbar_Ih", "SK_E2": "gSK_E2bar_SK_E2"}

_loaded = False


def load():
    global _loaded
    import neuron
    from neuron import h
    if not _loaded:
        neuron.load_mechanisms(MODS)
        h.load_file("stdrun.hoc")
        h.load_file(os.path.join(VC, "vc2010_templates.hoc"))
        _loaded = True
    return h


class TICell:
    """TI_pyramidal soma + AIS (compartments 0-2 of morphology) with the tuned densities."""

    def __init__(self, h):
        sys.path.insert(0, TIP)
        import morphology as mo
        import conductances as co
        m = mo.build_morphology()
        rv = co.region_values()
        assert np.allclose(m["x_pos"][:3], [0.0, -22.5, -47.5]) and m["Ra"] == 100.0
        self.soma = h.Section(name="ti_soma")
        self.ais1 = h.Section(name="ti_ais1")
        self.ais2 = h.Section(name="ti_ais2")
        geo = ((self.soma, 10.0, -10.0, 0), (self.ais1, -10.0, -35.0, 1), (self.ais2, -35.0, -60.0, 2))
        for sec, x0, x1, i in geo:
            assert abs((x0 - x1) - m["length"][i]) < 1e-12
            sec.pt3dclear()
            sec.pt3dadd(x0, 0.0, 0.0, float(m["diam"][i]))
            sec.pt3dadd(x1, 0.0, 0.0, float(m["diam"][i]))
            sec.nseg, sec.Ra, sec.cm = 1, m["Ra"], float(m["cm"][i])
        self.ais1.connect(self.soma(1), 0)
        self.ais2.connect(self.ais1(1), 0)
        for sec, reg in ((self.soma, "soma"), (self.ais1, "ais"), (self.ais2, "ais")):
            v = rv[reg]
            sec.insert("pas")
            sec.insert("CaDynamics_E2")
            for ch in co.CHANNELS:
                if ch in v:
                    sec.insert(ch)
                    setattr(sec(0.5), TI_GNAME[ch], v[ch])
            sec(0.5).g_pas, sec(0.5).e_pas = v["g_pas"], co.E_REV["pas"]
            sec(0.5).gamma_CaDynamics_E2, sec(0.5).decay_CaDynamics_E2 = v["gamma"], v["decay"]
            sec(0.5).ena, sec(0.5).ek = co.E_REV["Na"], co.E_REV["K"]
            assert h.ehcn_Ih == co.E_REV["h"]                    # GLOBAL in Ih.mod
        self.all = [self.soma, self.ais1, self.ais2]


def make_host(h, host):
    tmpl = HOSTS[host][0]
    if tmpl is None:
        c = TICell(h)
        return c, c.soma, list(c.all)
    c = getattr(h, tmpl)()
    return c, c.soma, list(c.all)


def rest_run(h, soma, sec_groups):
    h.distance(0, soma(0.5))
    recs = []
    for grp, secs in sec_groups:
        for s in secs:
            for seg in s:
                recs.append((grp, s.name(), seg.x, h.distance(seg), seg))
    h.dt, h.celsius = DT, CELSIUS
    h.finitialize(V_INIT)
    h.fcurrent()
    vmid = None
    while h.t < T_REST - 1e-9:
        h.fadvance()
        if vmid is None and h.t >= 2500.0 - 1e-9:
            vmid = [r[4].v for r in recs]
    return [{"group": r[0], "sec": r[1], "x": r[2], "path_um": r[3], "v_end": r[4].v, "v_2500": vm}
            for r, vm in zip(recs, vmid)]


def summarize(prof):
    out = {}
    for g in sorted({p["group"] for p in prof}):
        v = [p["v_end"] for p in prof if p["group"] == g]
        out[g] = {"n": len(v), "v_min": min(v), "v_max": max(v)}
    out["max_abs_dV_3000_2500"] = max(abs(p["v_end"] - p["v_2500"]) for p in prof)
    return out


def mode_rest(host, variant, builds, outdir):
    """One process per (host, variant): VC2010 template cells are not freed by del."""
    h = load()
    sys.path.insert(0, VC)
    sys.path.insert(0, HERE)                               # python -I leaves the script folder off sys.path
    import vc2010_net as vc                     # uses the templates loaded above
    import axon_attach as aa
    assert vc.CELSIUS == CELSIUS and vc.V_INIT == V_INIT
    tmpl, src, axis = HOSTS[host]
    res = {"host": host, "variant": variant, "template": tmpl or "TI test cell", "axon_source": src,
           "target_axis": axis}
    c, soma, hs = make_host(h, host)
    if variant == "none":
        prof = rest_run(h, soma, [("host", hs)])
        res.update({"soma_v_end": prof[0]["v_end"], "summary": summarize(prof), "profile": prof})
    else:
        spec = json.load(open(os.path.join(builds, src, "spec_%s.json" % variant)))
        if host == "TI":
            r = aa.attach(h, spec, c.ais2, 1.0, axis, drop_iseg=True, prefix="arb")
        else:
            r = aa.attach(h, spec, soma, spec["sections"][0]["parent_x"], axis, drop_iseg=False, prefix="axon",
                          e_pas=axon_e_pas(host, soma))
            for s in r["sections"]:
                c.all.append(sec=s)
        kept = spec["sections"][1:] if host == "TI" else spec["sections"]
        mm = None
        if host != "TI":
            obj = type("O", (), {})()
            obj.cells = [c]
            mm = vc.Network.shape_mismatch(obj)
        prof = rest_run(h, soma, [("host", hs), ("axon", r["sections"])])
        res.update({
            "n_sections": len(r["sections"]), "n_segments": r["n_segments"],
            "n_segments_spec": sum(s["nseg"] for s in kept),
            "L_um": sum(s.L for s in r["sections"]), "L_spec_um": sum(s["L"] for s in kept),
            "area_um2": sum(seg.area() for s in r["sections"] for seg in s),
            "area_spec_um2": sum(seg["area_um2"] for s in kept for seg in s["segments"]),
            "style_mismatch": r["style_mismatch"], "shape_mismatch_um": mm, "R": r["R"].tolist(),
            "axon_e_pas_override": r["e_pas_override"],
            "attach_point_um": r["attach_point"].tolist(),
            "bbp_axon_start_offset_from_soma_center_um": float(np.linalg.norm(
                np.asarray(spec["sections"][0]["pt3d"][0][:3]) - np.asarray(spec["soma_center_um"]))),
            "soma_v_end": prof[0]["v_end"], "summary": summarize(prof), "profile": prof})
    with open(os.path.join(outdir, "rest_%s_%s.json" % (host, variant)), "x") as f:
        json.dump(res, f)
    extra = "" if variant == "none" else (" segs %d/%d L %.2f/%.2f area %.2f/%.2f style_mm %d shape_mm %s" % (
        res["n_segments"], res["n_segments_spec"], res["L_um"], res["L_spec_um"], res["area_um2"],
        res["area_spec_um2"], len(res["style_mismatch"]), res["shape_mismatch_um"]))
    print(host, variant, "soma %.3f mV" % res["soma_v_end"], json.dumps(res["summary"]), extra)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "rest":
        mode_rest(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        raise SystemExit(__doc__)
