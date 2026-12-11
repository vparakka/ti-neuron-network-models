#!/usr/bin/env python3
"""Plan W, step S1 (2026-11-21): build one Blue Brain source cell with Aberra/Wang's myelinated axon, apply the
myelin correction, export the axon (section level) and run the per-axon checks.

Usage (NEURON venv, run with python -I):   build_axon.py CELL OUTDIR      (OUTDIR must exist)
Writes OUTDIR/CELL/ (new, exist_ok=False):
  spec_aberra.json, spec_corrected.json   axon[0] + every new axonal section (Myelin/Node/Unmyelin), BBP frame
  checks.json                              counts, labels, NaTa_t check, ena/ek, ion styles, resting profiles
  build.log is the caller's stdout.

Procedure (Wang 2022 code, run unchanged from nrn_cells/, which links Wang's hoc files and cells):
  defvars.hoc, interp_coordinates.hoc, cell_chooser.hoc, edit_morphology.hoc (+ myelin_biophysics.hoc).
  Parameters = Wang's nrn_model_ver 'M_A_my' (load_params.m:28, output_morph_params.m:73-83): no replacement, no
  pruning, myelinated, all scale factors 1, min_myelinD 0.2 um, max_myelin_order 0; temp 36 degC (Plan W, not 37).
  cell_chooser() is called with myelinate_ax = 0, then myelinate_axon() (edit_morphology.hoc:95-104) is run here
  step by step so that the inner (axon) diameters are recorded before scale_diam_g(Myelin_secList, 2); then
  cell_chooser's own post-myelination steps (cell_chooser.hoc:76-83: insert xtra + extracellular, setpointers(),
  get_main_ax2()). mod_ax = 0 (cut end left active).
Variants:
  aberra     as built: myelin sections carry the outer (fiber) diameter, cm 0.02 uF/cm2, g_pas 1/1.125e6 S/cm2.
  corrected  myelin pt3d diameters set back to the recorded inner diameters (axial resistance from the axon
             diameter); per segment, cm and g_pas are multiplied by A_outer/A_inner (segment areas from NEURON with
             the outer and inner pt3d diameters), so each segment keeps the sheath's total capacitance and leak.
Coordinates are exported in the original Blue Brain frame (Wang's x_rotate, cell_chooser.hoc:249-288, maps
(x, y, z) -> (x, -z, y); it is inverted here).
"""
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODS = os.path.join(HERE, "nrn_mod")
RUN = os.path.join(HERE, "nrn_cells")
CELSIUS = 36.0
EXCLUDE_MECHS = ("xtra", "extracellular")
REST_T, REST_DT, V_INIT = 3000.0, 0.025, -65.0       # resting profile: 3 s without input, dt 0.025 ms
BIF_RATIO = 0.3                                      # main apical bifurcation rule of ttpc_check_2026_11_20.py


def unrotate(x, y, z):
    """Inverse of Wang's x_rotate: rotated (x, -z0, y0) -> original (x0, y0, z0) = (x, z, -y)."""
    return x, z, -y


def pts(sec):
    return [list(unrotate(sec.x3d(i), sec.y3d(i), sec.z3d(i))) + [sec.diam3d(i)] for i in range(int(sec.n3d()))]


def arc_point(sec, xrel):
    """3-D point (original frame) at relative arc position xrel of sec."""
    p = np.array([pp[:3] for pp in pts(sec)])
    arc = np.array([sec.arc3d(i) for i in range(int(sec.n3d()))])
    s = xrel * arc[-1]
    return np.array([np.interp(s, arc, p[:, k]) for k in range(3)])


def mech_params(h):
    """{mechanism: [PARAMETER names without suffix]} for every density mechanism."""
    out = {}
    mt = h.MechanismType(0)
    nm = h.ref("")
    for i in range(int(mt.count())):
        mt.select(i)
        mt.selected(nm)
        name = nm[0]
        ms = h.MechanismStandard(name, 1)
        names = []
        for j in range(int(ms.count())):
            vn = h.ref("")
            ms.name(vn, j)
            names.append(vn[0])
        out[name] = names
    return out


def seg_record(h, sec, seg, params):
    rec = {"x": seg.x, "diam": seg.diam, "area_um2": seg.area(), "cm": seg.cm, "mechs": {}}
    for m in seg:
        mn = m.name()
        if mn in EXCLUDE_MECHS:
            continue
        rec["mechs"][mn] = {pn: getattr(seg, pn) for pn in params.get(mn, [])}
    for ion in ("na", "k", "ca"):
        if h.ismembrane(ion + "_ion", sec=sec):
            rec["e" + ion] = getattr(seg, "e" + ion)
    if h.ismembrane("ca_ion", sec=sec):
        rec["cai"], rec["cao"] = seg.cai, seg.cao
    return rec


def subtree_len(sec, kids):
    return sec.L + sum(subtree_len(c, kids) for c in kids.get(sec.name(), []))


def apical_axis(h, cell, soma_c):
    """Unit vector soma(0.5) -> main apical bifurcation (ttpc_check rule, ratio 0.3), original frame."""
    apic = list(cell.apical)
    if not apic:
        return None, None
    kids = {}
    for s in apic:
        sr = h.SectionRef(sec=s)
        if sr.has_parent():
            kids.setdefault(sr.parent.name(), []).append(s)
    roots = [s for s in apic if h.SectionRef(sec=s).parent.name() == cell.soma[0].name()]
    s = max(roots, key=lambda r: subtree_len(r, kids))
    while True:
        ch = sorted(kids.get(s.name(), []), key=lambda c: subtree_len(c, kids), reverse=True)
        if not ch:
            break
        if len(ch) >= 2 and subtree_len(ch[1], kids) / subtree_len(ch[0], kids) >= BIF_RATIO:
            break
        s = ch[0]
    p = arc_point(s, 1.0)
    v = p - soma_c
    info = {"bifurcation_section": s.name(), "bifurcation_point_um": p.tolist(),
            "path_um": h.distance(cell.soma[0](0.5), s(1)), "length_um": float(np.linalg.norm(v))}
    return v / np.linalg.norm(v), info


def label(sec, h):
    n = sec.name()
    if n.endswith("axon[0]"):
        return "iseg"
    for key, lab in (("Myelin", "myelin"), ("Node", "node"), ("Unmyelin", "unmyelinated")):
        if n.startswith(key):
            return lab
    return "other:" + n


def axon_sections(h, cell):
    """axon[0] and its whole subtree, depth-first preorder (parents before children)."""
    root = cell.axon[0]
    order, stack = [], [root]
    while stack:
        s = stack.pop()
        order.append(s)
        sr = h.SectionRef(sec=s)
        stack.extend(reversed([sr.child[i] for i in range(int(sr.nchild()))]))
    return order


def main_axon_py(h, cell):
    """Python replica of get_main_ax2 (edit_morphology.hoc:707-748): from axon[0], always the child whose diam(0)
    is strictly largest (first one on ties)."""
    out, s = [], cell.axon[0]
    while True:
        out.append(s.name())
        sr = h.SectionRef(sec=s)
        n = int(sr.nchild())
        if n == 0:
            return out
        best, bd = 0, 0.0
        for i in range(n):
            if sr.child[i](0).diam > bd:
                bd, best = sr.child[i](0).diam, i
        s = sr.child[best]


def export(h, cell, secs, params, labels, main_ax, terminals, soma_c, axis, axis_info, variant, cname, meta):
    h.distance(0, cell.soma[0](0.5))
    sec_out = []
    for s in secs:
        sr = h.SectionRef(sec=s)
        par = sr.parent
        styles = {}
        for ion in ("na", "k", "ca"):
            if h.ismembrane(ion + "_ion", sec=s):
                styles[ion] = int(h.ion_style(ion + "_ion", sec=s))
        sec_out.append({
            "name": s.name(), "parent": par.name(), "parent_x": float(s.parentseg().x),
            "orientation": float(s.orientation()), "label": labels[s.name()], "main_axon": s.name() in main_ax,
            "terminal": s.name() in terminals, "L": s.L, "Ra": s.Ra, "nseg": int(s.nseg), "pt3d": pts(s),
            "path_um_x0": h.distance(s(0)), "path_um_x1": h.distance(s(1)), "ion_styles": styles,
            "segments": [seg_record(h, s, seg, params) for seg in s]})
    spec = {"cell": cname, "variant": variant, "celsius": h.celsius, "frame": "Blue Brain original (x_rotate undone)",
            "soma_center_um": soma_c.tolist(), "soma_name": cell.soma[0].name(),
            "apical_axis_unit": None if axis is None else axis.tolist(), "apical_axis_info": axis_info,
            "angle_apical_axis_to_plus_y_deg": None if axis is None else
            float(np.degrees(np.arccos(np.clip(axis[1], -1, 1)))),
            "sections": sec_out, **meta}
    return spec


def resting_profile(h, cell, secs):
    """Run 3 s without input from V_INIT; V at every axon segment centre and soma(0.5) at t = 3 s and 2.5 s."""
    h.distance(0, cell.soma[0](0.5))
    recs = [(cell.soma[0].name(), 0.5, "soma", 0.0, cell.soma[0](0.5))]
    for s in secs:
        for seg in s:
            recs.append((s.name(), seg.x, None, h.distance(seg), seg))
    h.dt, h.celsius = REST_DT, CELSIUS
    h.finitialize(V_INIT)
    h.fcurrent()
    vmid = None
    while h.t < REST_T - 1e-9:
        h.fadvance()
        if vmid is None and h.t >= 2500.0 - 1e-9:
            vmid = [r[4].v for r in recs]
    vend = [r[4].v for r in recs]
    return [{"sec": r[0], "x": r[1], "path_um": r[3], "v_end": ve, "v_2500": vm,
             "e_pas": r[4].e_pas if h.ismembrane("pas", sec=r[4].sec) else None}
            for r, ve, vm in zip(recs, vend, vmid)]


def main(cname, outdir):
    # Wang's assign_order() recurses once per section depth (interp_coordinates.hoc: "requires NSTACK >= 100000")
    os.environ["NEURON_MODULE_OPTIONS"] = "-NSTACK 200000 -NFRAME 20000"
    import neuron
    from neuron import h
    od = os.path.join(outdir, cname)
    os.makedirs(od)                                           # exist_ok=False
    neuron.load_mechanisms(MODS)
    os.chdir(RUN)
    h.load_file("stdrun.hoc")
    for f in ("defvars.hoc", "interp_coordinates.hoc", "cell_chooser.hoc", "edit_morphology.hoc"):
        assert h.load_file(f) == 1, f
    # Wang's 'M_A_my' (output_morph_params.m:73-83); myelination run below; temp 36 (Plan W)
    for a in ("replace_ax = 0", "prune_ax = 0", "myelinate_ax = 0", "mod_ax = 0", "scale_ax = 1", "scale_mainax = 1",
              "scale_apic_diam = 1", "scale_basal_diam = 1", "scale_soma_area = 1", "scale_basal_L = 1",
              "min_myelinD = 0.2", "max_myelin_order = 0", "temp = 36", "resave = 0"):
        assert h(a) == 1, a
    names = [h.cell_name_list.o(i).s for i in range(int(h.cell_name_list.count()))]
    if cname not in names:
        h.cell_name_list.append(h.String(cname))
        names.append(cname)
    h.cell_id = names.index(cname) + 1
    h.cell_chooser()
    cell = h.cell
    assert abs(h.celsius - CELSIUS) < 1e-12
    axon_before = {"n_sections": len(list(cell.axonal)), "total_L_um": sum(s.L for s in cell.axonal)}
    # main axon before myelination (get_main_ax2 inside cell_chooser, original sections; rotated frame)
    pre_main = list(h.main_ax_list)
    pre_term = pre_main[-1]
    pre_term_end = np.array([pre_term.x3d(pre_term.n3d() - 1), pre_term.y3d(pre_term.n3d() - 1),
                             pre_term.z3d(pre_term.n3d() - 1)])
    pre_main_info = {"sections": [x.name() for x in pre_main], "L_um": sum(x.L for x in pre_main),
                     "terminal_end_um": list(unrotate(*pre_term_end))}
    # myelinate_axon(cell.axonal), edit_morphology.hoc:95-104, step by step
    h.add_myelin(cell.axonal)
    inner = {s.name(): [s.diam3d(i) for i in range(int(s.n3d()))] for s in h.Myelin_secList}
    h.scale_diam_g(h.Myelin_secList, 2)
    h.geom_nseg(40, h.axonal)
    h.myelin_biophys()
    h("forsec axonal cell.all.append()")
    h("forsec iseg_secList cell.axonal.append()")
    h("forsec axonal cell.axonal.append()")
    # cell_chooser.hoc:76-83 (post-myelination)
    h("forall { insert xtra insert extracellular }")
    h.setpointers()
    h.main_ax_list = h.get_main_ax2()
    main_ax_A = [s.name() for s in h.main_ax_list]            # A: Wang's pipeline (new sections' diam not yet
    for s in h.allsec():                                       #    recomputed from pt3d: ties at 500 um)
        for seg in s:
            seg.area()                                         # force NEURON's geometry update
    h("objref main_ax_upd")
    h("main_ax_upd = get_main_ax2()")
    main_ax_B = [s.name() for s in h.main_ax_upd]              # B: same rule, updated geometry
    main_ax_py = main_axon_py(h, cell)
    tails = [s for s in axon_sections(h, cell) if h.SectionRef(sec=s).nchild() == 0]
    dist = [float(np.linalg.norm(np.array([t.x3d(t.n3d() - 1), t.y3d(t.n3d() - 1), t.z3d(t.n3d() - 1)])
                                 - pre_term_end)) for t in tails]
    tC = tails[int(np.argmin(dist))]
    chain = [tC]
    while not chain[-1].name().endswith("axon[0]"):
        chain.append(h.SectionRef(sec=chain[-1]).parent)
    main_ax_C = [s.name() for s in reversed(chain)]            # C: pre-myelination main axon, mapped by its end
    main_ax = main_ax_C
    h("forall { uninsert xtra }")      # xtra only served setpointers(); extracellular cannot be uninserted and
                                       # stays (xraxial = xg = 1e9, xc = 0, e_extracellular = 0) in the resting runs
    leftover = [s.name() for s in h.allsec() if "axon" in s.name() and not s.name().endswith("axon[0]")]
    secs = axon_sections(h, cell)
    labels = {s.name(): label(s, h) for s in secs}
    terminals = {s.name() for s in secs if h.SectionRef(sec=s).nchild() == 0}
    soma_c = arc_point(cell.soma[0], 0.5)
    axis, axis_info = apical_axis(h, cell, soma_c)
    params = mech_params(h)
    meta = {"template": cell.hname(), "params": "Wang M_A_my, temp 36", "axon_before_myelination": axon_before,
            "main_axon_used_for_labels": "C (pending user decision)",
            "main_axon_A_wang_pipeline": main_ax_A, "main_axon_B_updated_geometry": main_ax_B,
            "main_axon_C_premyelination_mapped": main_ax_C, "main_axon_premyelination": pre_main_info,
            "main_axon_C_end_match_um": float(min(dist)),
            "main_axon_python_replica_equals_B": main_ax_B == main_ax_py,
            "extracellular_in_resting_runs": True,
            "leftover_axon_sections": leftover}
    rest = {}
    spec_a = export(h, cell, secs, params, labels, set(main_ax), terminals, soma_c, axis, axis_info, "aberra",
                    cname, meta)
    rest["aberra"] = resting_profile(h, cell, secs)
    # corrected myelin
    ratio_log = []
    for s in h.Myelin_secList:
        a_out = [seg.area() for seg in s]
        d_in = inner[s.name()]
        for i in range(int(s.n3d())):
            s.pt3dchange(i, d_in[i])
        a_in = [seg.area() for seg in s]
        for seg, ao, ai in zip(s, a_out, a_in):
            seg.cm = seg.cm * ao / ai
            seg.g_pas = seg.g_pas * ao / ai
            ratio_log.append(ao / ai)
    meta["corrected_area_ratio_min_max"] = [min(ratio_log), max(ratio_log)]
    spec_c = export(h, cell, secs, params, labels, set(main_ax), terminals, soma_c, axis, axis_info, "corrected",
                    cname, meta)
    rest["corrected"] = resting_profile(h, cell, secs)
    for nm, sp in (("spec_aberra.json", spec_a), ("spec_corrected.json", spec_c)):
        with open(os.path.join(od, nm), "x") as f:
            json.dump(sp, f)
    # checks
    by = {}
    for s in secs:
        lab = labels[s.name()]
        d = by.setdefault(lab, {"sections": 0, "segments": 0, "L_um": 0.0, "terminals": 0})
        d["sections"] += 1
        d["segments"] += int(s.nseg)
        d["L_um"] += s.L
        d["terminals"] += int(s.name() in terminals)
    nat_zero = [s.name() for s in secs if labels[s.name()] in ("node", "unmyelinated")
                and (not h.ismembrane("NaTa_t", sec=s) or min(seg.NaTa_t.gNaTa_tbar for seg in s) <= 0)]
    en = {}
    for s in secs:
        lab = labels[s.name()]
        for seg in s:
            for k in ("ena", "ek"):
                if hasattr(seg, k) and h.ismembrane(k[1:] + "_ion", sec=s):
                    en.setdefault(lab, {}).setdefault(k, set()).add(round(getattr(seg, k), 6))
            if h.ismembrane("pas", sec=s):
                en.setdefault(lab, {}).setdefault("e_pas", set()).add(round(seg.e_pas, 6))
            en.setdefault(lab, {}).setdefault("mechs", set()).update(m.name() for m in seg if m.name()
                                                                      not in EXCLUDE_MECHS)
    styles = {}
    for s in secs:
        for ion in ("na", "k", "ca"):
            if h.ismembrane(ion + "_ion", sec=s):
                styles.setdefault(labels[s.name()], {}).setdefault(ion, set()).add(int(h.ion_style(ion + "_ion",
                                                                                                   sec=s)))
    h.distance(0, cell.soma[0](0.5))
    checks = {
        "cell": cname, "template": cell.hname(), "celsius": h.celsius,
        "counts_by_label": by,
        "totals": {"sections": len(secs), "segments": sum(int(s.nseg) for s in secs), "L_um": sum(s.L for s in secs),
                   "terminals": len(terminals),
                   "max_path_um": max(h.distance(s(1)) for s in secs)},
        "main_axon": {"sections": len(main_ax), "L_um": sum(s.L for s in secs if s.name() in main_ax),
                      "terminal": main_ax[-1], "terminal_path_um": h.distance(secs[[s.name() for s in
                                                                                    secs].index(main_ax[-1])](1)),
                      "python_replica_equals_B": main_ax_B == main_ax_py,
                      "C_end_match_um": float(min(dist)), "premyelination": pre_main_info,
                      "candidates": {k: {"sections": len(v), "L_um": sum(x.L for x in secs if x.name() in v),
                                         "terminal": v[-1],
                                         "terminal_end_um": [pp for pp in pts(secs[[x.name() for x in
                                                             secs].index(v[-1])])[-1][:3]]}
                                     for k, v in (("A", main_ax_A), ("B", main_ax_B), ("C", main_ax_C))}},
        "axon_before_myelination": axon_before,
        "leftover_axon_sections": leftover,
        "node_or_unmyelinated_without_NaTa_t": nat_zero,
        "reversals_mechs_by_label": {lab: {k: sorted(v) for k, v in d.items()} for lab, d in en.items()},
        "ion_styles_by_label": {lab: {k: sorted(v) for k, v in d.items()} for lab, d in styles.items()},
        "corrected_area_ratio_min_max": meta["corrected_area_ratio_min_max"],
        "soma_center_um": soma_c.tolist(), "apical_axis_unit": None if axis is None else axis.tolist(),
        "apical_axis_info": axis_info, "angle_apical_axis_to_plus_y_deg": spec_a["angle_apical_axis_to_plus_y_deg"],
        "resting_profile": rest,
    }
    with open(os.path.join(od, "checks.json"), "x") as f:
        json.dump(checks, f, indent=1)
    summ = {k: checks[k] for k in ("counts_by_label", "totals", "main_axon", "node_or_unmyelinated_without_NaTa_t",
                                   "leftover_axon_sections", "corrected_area_ratio_min_max",
                                   "angle_apical_axis_to_plus_y_deg")}
    print(json.dumps(summ, indent=1))
    for var in ("aberra", "corrected"):
        r = rest[var]
        va = [d["v_end"] for d in r[1:]]
        dv = max(abs(d["v_end"] - d["v_2500"]) for d in r)
        print("%s rest: soma %.3f mV, axon %.3f..%.3f mV, max |V(3000)-V(2500)| %.2e mV"
              % (var, r[0]["v_end"], min(va), max(va), dv))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
