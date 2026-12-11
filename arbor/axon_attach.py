#!/usr/bin/env python3
"""Attach a Plan W axon (spec_*.json from build_axon.py) to a host section in NEURON (2026-11-21).

attach(h, spec, parent_sec, parent_x, target_axis, drop_iseg=False, prefix="ax")
  * drop_iseg False (VC2010 cells): every spec section from axon[0] on; the root is connected at
    parent_sec(parent_x).  drop_iseg True (TI_pyramidal): axon[0] (Wang's initial segment) is left out and its
    children are connected at parent_sec(parent_x) (the distal end of the Hay AIS).
  * Geometry: p_host = R (p_bbp - anchor) + P_attach, where anchor = the first 3-D point of the first root and
    P_attach = the 3-D point of parent_sec at parent_x (so the axon starts exactly where it is connected).
    R is the smallest rotation taking the source axis to target_axis: the source axis is the spec's somatodendritic
    axis (soma(0.5) -> main apical bifurcation) for the pyramidal sources (PYRAMIDAL_SOURCES) and Blue Brain +y
    for interneurons.
  * Biophysics per segment exactly as exported: nseg, Ra, cm, every PARAMETER of every density mechanism
    (ions excluded), ena / ek; ion styles are checked against the export (mismatches are returned, not fixed).
  * e_pas (default None = as exported): if given, every axon segment's e_pas is set to it after the export's values
    (user decision 2026-11-21: the FS axon's leak reverses at the FS host soma's e_pas, -73 mV; see
    composites.axon_e_pas).
Returns a dict: sections (list, parents first), by_name (spec name -> Section), R, anchor_bbp, attach_point,
style_mismatch (list), n_segments, e_pas_override.
"""
import numpy as np


def rotation(a, t):
    """Smallest rotation matrix taking unit vector a to unit vector t."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    t = np.asarray(t, float) / np.linalg.norm(t)
    v = np.cross(a, t)
    c = float(np.dot(a, t))
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0.0, 1.0, 0.0])
        p /= np.linalg.norm(p)
        return 2.0 * np.outer(p, p) - np.eye(3)            # 180 deg about p
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def point_at(sec, x):
    arc = np.array([sec.arc3d(i) for i in range(int(sec.n3d()))])
    p = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(int(sec.n3d()))])
    s = x * arc[-1]
    return np.array([np.interp(s, arc, p[:, k]) for k in range(3)])


PYRAMIDAL_SOURCES = ("L5_TTPC2_cADpyr232", "L23_PC_cADpyr229")


def source_axis(spec):
    """Pyramidal sources: soma(0.5) -> main apical bifurcation; interneurons: Blue Brain +y (some interneuron
    templates, e.g. L23_LBC_cNAC187_1, list dendrites as 'apical', which is not a somatodendritic axis)."""
    if spec["cell"].startswith(PYRAMIDAL_SOURCES):
        return np.asarray(spec["apical_axis_unit"], float)
    return np.array([0.0, 1.0, 0.0])


def attach(h, spec, parent_sec, parent_x, target_axis, drop_iseg=False, prefix="ax", e_pas=None):
    secs = spec["sections"]
    iseg = secs[0]["name"]
    keep = secs[1:] if drop_iseg else secs
    keep_names = {s["name"] for s in keep}
    roots = [s for s in keep if s["parent"] not in keep_names]
    if drop_iseg:
        assert all(r["parent"] == iseg for r in roots), "drop_iseg: roots must be children of axon[0]"
    else:
        assert len(roots) == 1 and roots[0]["name"] == iseg
    R = rotation(source_axis(spec), target_axis)
    anchor = np.asarray(roots[0]["pt3d"][0][:3], float)
    for r in roots[1:]:
        assert np.linalg.norm(np.asarray(r["pt3d"][0][:3]) - anchor) < 1e-3, "roots do not start at one point"
    P = point_at(parent_sec, parent_x)
    by, out = {}, []
    for i, s in enumerate(keep):
        sec = h.Section(name="%s_%d" % (prefix, i))
        sec.pt3dclear()
        for x, y, z, d in s["pt3d"]:
            q = R @ (np.array([x, y, z]) - anchor) + P
            sec.pt3dadd(float(q[0]), float(q[1]), float(q[2]), float(d))
        sec.nseg = s["nseg"]
        sec.Ra = s["Ra"]
        if s["name"] in by or s["parent"] not in by:
            sec.connect(parent_sec(parent_x), s["orientation"])
        else:
            sec.connect(by[s["parent"]](s["parent_x"]), s["orientation"])
        by[s["name"]] = sec
        out.append((sec, s))
    mismatch = []
    nseg_total = 0
    for sec, s in out:
        mechs = sorted({m for rec in s["segments"] for m in rec["mechs"] if not m.endswith("_ion")})
        for m in mechs:
            sec.insert(m)
        segs = list(sec)
        assert len(segs) == len(s["segments"])
        for seg, rec in zip(segs, s["segments"]):
            assert abs(seg.x - rec["x"]) < 1e-9
            seg.cm = rec["cm"]
            for m in mechs:
                for pn, val in rec["mechs"].get(m, {}).items():
                    setattr(seg, pn, val)
            for ion in ("na", "k"):
                if "e" + ion in rec:
                    setattr(seg, "e" + ion, rec["e" + ion])
            if e_pas is not None:
                assert "pas" in mechs, "e_pas override: %s has no pas" % s["name"]
                seg.e_pas = float(e_pas)
            nseg_total += 1
        for ion, st in s["ion_styles"].items():
            got = int(h.ion_style(ion + "_ion", sec=sec))
            if got != st:
                mismatch.append((sec.name(), ion, st, got))
    return {"sections": [o[0] for o in out], "by_name": by, "R": R, "anchor_bbp": anchor, "attach_point": P,
            "style_mismatch": mismatch, "n_segments": nseg_total, "e_pas_override": e_pas}
