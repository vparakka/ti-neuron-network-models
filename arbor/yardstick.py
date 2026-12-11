#!/usr/bin/env python3
"""Plan W S1 intact-cell yardstick (2026-11-21): TI thresholds of Wang's intact cells with and without axons.

Usage (NEURON venv, python -I -B):  yardstick.py CELL VARIANT AXIS OUTDIR
  CELL     L5_TTPC2_cADpyr232_1 | L23_PC_cADpyr229_1 (Wang's clones)
  VARIANT  axon  the myelinated axon exactly as build_axon builds it (Wang's code, M_A_my, corrected
                 myelin geometry), cut end active
           stub  the published Blue Brain model: replace_axon() (two 30-um axon sections) - the template call that
                 Aberra/Wang commented out, restored in nrn_cells/cells/blue_brain_cells/<CELL>_stub;
                 its sections have no 3-D points and are laid from the soma connection along -(par axis)
           none  the axon removed (every section of cell.axonal deleted)
  AXIS     par (the cell's somatodendritic axis: soma(0.5) -> main apical bifurcation, as build_axon) | perp (the
           cell frame's x axis made orthogonal to it)
Writes OUTDIR/yard_CELL_VARIANT_AXIS.json (new).
Survey criterion (Plan W S1): the lowest field on the 30-value log grid 10-800 V/m (run_grid:
np.unique(np.round(np.logspace(1, log10(800), 30), 1)), continued upward with the same ratio up to 4000 V/m if
needed) that gives >= 1 spike in 1 s of TI after a 0.1-s discard; 20-Hz beat (1000 and 1020 Hz, E/2 each, as
TI_pyramidal stimulation.compute_vext and tifield.mod), no current.  Spikes: soma(0.5), upward -10 mV crossings
(NetCon), as TI_pyramidal's detector threshold.  Each run: celsius 36, dt 0.005 ms, finitialize(-65), 300 ms
without field (spikes there are reported), then the field from t = 300 ms (ramp 0) for 1.1 s; counted window
[400, 1400) ms.  Search: bisection over the grid indices (assumes monotonicity; the two grid values just below the
threshold are also run, and any spike there is reported as non-monotonic).
"""
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ["NEURON_MODULE_OPTIONS"] = "-NSTACK 200000 -NFRAME 20000"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_axon as ba      # noqa: E402  (constants and helpers only)

DT, SETTLE, TI_DUR, DISCARD = 0.005, 300.0, 1100.0, 100.0
F1, BEAT = 1000.0, 20.0
GRID = list(np.unique(np.round(np.logspace(np.log10(10), np.log10(800), 30), 1)))
RATIO = (800.0 / 10.0) ** (1.0 / 29.0)
EXT = []
_e = 800.0
while _e * RATIO <= 4000.0:
    _e *= RATIO
    EXT.append(round(_e, 1))


def load_template(h, celldir):
    os.chdir(celldir)
    # 2026-11-21: L23_PC_cADpyr229_1's template.hoc names the synapses template inside load_synapses() but its
    # load_file("synapses/synapses.hoc") line is commented out, so HOC refused the template; the definition is
    # loaded first (synapses stay off: the template is created with synapses_enabled = 0).
    if os.path.isfile(os.path.join("synapses", "synapses.hoc")):
        assert h.load_file("synapses/synapses.hoc") == 1
    for f in ("constants.hoc", "morphology.hoc", "biophysics.hoc", "template.hoc"):
        assert h.load_file(f) == 1, f
    tname = [ln.split()[1] for ln in open("template.hoc") if ln.startswith("begintemplate")][0]
    return getattr(h, tname)(0)


def build(h, cname, variant):
    import neuron
    neuron.load_mechanisms(ba.MODS)
    h.load_file("stdrun.hoc")
    h.load_file("import3d.hoc")
    cells = os.path.join(ba.RUN, "cells", "blue_brain_cells")
    if variant == "axon":
        os.chdir(ba.RUN)
        for f in ("defvars.hoc", "interp_coordinates.hoc", "cell_chooser.hoc", "edit_morphology.hoc"):
            assert h.load_file(f) == 1, f
        for a in ("replace_ax = 0", "prune_ax = 0", "myelinate_ax = 0", "mod_ax = 0", "scale_ax = 1",
                  "scale_mainax = 1", "scale_apic_diam = 1", "scale_basal_diam = 1", "scale_soma_area = 1",
                  "scale_basal_L = 1", "min_myelinD = 0.2", "max_myelin_order = 0", "temp = 36", "resave = 0"):
            assert h(a) == 1, a
        names = [h.cell_name_list.o(i).s for i in range(int(h.cell_name_list.count()))]
        h.cell_id = names.index(cname) + 1
        h.cell_chooser()
        cell = h.cell
        h.add_myelin(cell.axonal)
        inner = {s.name(): [s.diam3d(i) for i in range(int(s.n3d()))] for s in h.Myelin_secList}
        h.scale_diam_g(h.Myelin_secList, 2)
        h.geom_nseg(40, h.axonal)
        h.myelin_biophys()
        h("forsec axonal cell.all.append()")
        h("forsec iseg_secList cell.axonal.append()")
        h("forsec axonal cell.axonal.append()")
        h("forall { uninsert xtra }")            # inserted by cell_chooser for setpointers(); not used here
        for s in h.Myelin_secList:               # corrected myelin geometry, as build_axon
            a_out = [seg.area() for seg in s]
            for i, d in enumerate(inner[s.name()]):
                s.pt3dchange(i, d)
            for seg, ao in zip(s, a_out):
                ai = seg.area()
                seg.cm = seg.cm * ao / ai
                seg.g_pas = seg.g_pas * ao / ai
        allsecs = list(h.allsec())
    else:
        d = os.path.join(cells, cname + ("_stub" if variant == "stub" else ""))
        cell = load_template(h, d)
        if variant == "none":
            for s in list(cell.axonal):
                h.delete_section(sec=s)
        allsecs = list(cell.all)
    h.celsius = ba.CELSIUS
    return cell, allsecs


def frame_axes(h, cell):
    p = np.array([[cell.soma[0].x3d(i), cell.soma[0].y3d(i), cell.soma[0].z3d(i)]
                  for i in range(int(cell.soma[0].n3d()))])
    arc = np.array([cell.soma[0].arc3d(i) for i in range(int(cell.soma[0].n3d()))])
    sc = np.array([np.interp(0.5 * arc[-1], arc, p[:, k]) for k in range(3)])
    # apical axis in the CURRENT frame (ba.apical_axis works in Blue Brain's original frame via unrotate; here the
    # frame is whatever the cell is in, so the same rule is applied to raw coordinates)
    apic = list(cell.apical)
    kids = {}
    for s in apic:
        sr = h.SectionRef(sec=s)
        if sr.has_parent():
            kids.setdefault(sr.parent.name(), []).append(s)
    roots = [s for s in apic if h.SectionRef(sec=s).parent.name() == cell.soma[0].name()]
    s = max(roots, key=lambda r: ba.subtree_len(r, kids))
    while True:
        ch = sorted(kids.get(s.name(), []), key=lambda c: ba.subtree_len(c, kids), reverse=True)
        if not ch or (len(ch) >= 2 and ba.subtree_len(ch[1], kids) / ba.subtree_len(ch[0], kids) >= ba.BIF_RATIO):
            break
        s = ch[0]
    n = int(s.n3d()) - 1
    u = np.array([s.x3d(n), s.y3d(n), s.z3d(n)]) - sc
    u /= np.linalg.norm(u)
    ex = np.array([1.0, 0.0, 0.0])
    w = ex - np.dot(ex, u) * u
    return u, w / np.linalg.norm(w), s.name()


def set_stub_geometry(h, cell, u):
    """The stub sections of replace_axon() have no 3-D points: lay them from their soma connection point along -u
    (opposite the somatodendritic axis: the real axon's initial direction and TI_pyramidal's AIS direction)."""
    ps = cell.axon[0].parentseg()
    par = ps.sec
    arc = np.array([par.arc3d(i) for i in range(int(par.n3d()))])
    xyz = np.array([[par.x3d(i), par.y3d(i), par.z3d(i)] for i in range(int(par.n3d()))])
    p0 = np.array([np.interp(ps.x * arc[-1], arc, xyz[:, k]) for k in range(3)])
    for sec in (cell.axon[0], cell.axon[1]):
        assert int(sec.n3d()) == 0
        d, L = sec.diam, sec.L
        p1 = p0 - L * u
        sec.pt3dadd(float(p0[0]), float(p0[1]), float(p0[2]), d)
        sec.pt3dadd(float(p1[0]), float(p1[1]), float(p1[2]), d)
        p0 = p1
    return [float(cell.axon[0].diam), float(cell.axon[1].diam), float(cell.axon[0].L + cell.axon[1].L)]


def add_field(h, allsecs, u):
    for sec in allsecs:
        sec.insert("extracellular")
        sec.insert("tifield")
        arc = np.array([sec.arc3d(i) for i in range(int(sec.n3d()))])
        pos = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(int(sec.n3d()))]) @ u
        for seg in sec:
            seg.tifield.pos = float(np.interp(seg.x * sec.L, arc, pos))
            h.setpointer(seg._ref_e_extracellular, "ex", seg.tifield)


def main(cname, variant, axis, outdir):
    from neuron import h
    out = os.path.join(outdir, "yard_%s_%s_%s.json" % (cname, variant, axis))
    if os.path.exists(out):
        raise SystemExit("exists: " + out)
    cell, allsecs = build(h, cname, variant)
    upar, uperp, bif = frame_axes(h, cell)
    u = upar if axis == "par" else uperp
    stub = set_stub_geometry(h, cell, upar) if variant == "stub" else None
    add_field(h, allsecs, u)
    vec = h.Vector()
    nc = h.NetCon(cell.soma[0](0.5)._ref_v, None, sec=cell.soma[0])
    nc.threshold = -10.0
    nc.record(vec)
    nseg = sum(int(s.nseg) for s in allsecs)
    runs = {}

    def run(E):
        if E in runs:
            return runs[E]["n_window"]
        h.amp1_tifield = h.amp2_tifield = 0.0
        h.freq1_tifield, h.freq2_tifield = F1, F1 + BEAT
        h.ton_tifield, h.toff_tifield, h.tramp_tifield = SETTLE, 1e9, 0.0
        h.dt, h.celsius = DT, ba.CELSIUS
        h.finitialize(ba.V_INIT)
        h.fcurrent()
        h.amp1_tifield = h.amp2_tifield = E / 2.0
        while h.t < SETTLE + TI_DUR - 1e-9:
            h.fadvance()
        s = vec.as_numpy().copy()
        r = {"n_settle": int((s < SETTLE).sum()),
             "n_window": int(((s >= SETTLE + DISCARD) & (s < SETTLE + TI_DUR)).sum()),
             "n_total": int(len(s)), "first_spike_ms": float(s[0]) if len(s) else None}
        runs[E] = r
        print("E %.1f V/m: %s" % (E, r), flush=True)
        return r["n_window"]

    grid = GRID + EXT
    i_hi = None
    for i in range(GRID.index(800.0), len(grid)):
        if run(grid[i]) >= 1:
            i_hi = i
            break
    res = {"cell": cname, "variant": variant, "axis": axis, "u": u.tolist(), "u_par": upar.tolist(),
           "u_perp": uperp.tolist(), "apical_bifurcation_section": bif, "n_segments": nseg,
           "stub_diams_L_um": stub,
           "grid": grid, "dt": DT, "settle_ms": SETTLE, "ti_ms": TI_DUR, "discard_ms": DISCARD}
    if i_hi is None:
        res["threshold_V_per_m"] = None
        res["note"] = "no spike up to %.1f V/m" % grid[-1]
    else:
        lo, hi = -1, i_hi
        if run(grid[0]) >= 1:
            hi = 0
        else:
            lo = 0
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if run(grid[mid]) >= 1:
                    hi = mid
                else:
                    lo = mid
        for j in (hi - 1, hi - 2):
            if j >= 0:
                run(grid[j])
        res["threshold_V_per_m"] = grid[hi]
        res["non_monotonic_below"] = [grid[j] for j in range(hi) if grid[j] in runs and
                                      runs[grid[j]]["n_window"] >= 1]
    res["runs"] = {"%.1f" % k: v for k, v in sorted(runs.items())}
    with open(out, "x") as f:
        json.dump(res, f, indent=1)
    print("THRESHOLD", cname, variant, axis, res["threshold_V_per_m"])


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
