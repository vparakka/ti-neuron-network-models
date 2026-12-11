#!/usr/bin/env python3
"""Summarize the Plan W S1 source-cell builds (2026-11-21).
Usage: analyze_builds.py BUILDS_DIR OUTDIR   (OUTDIR is created, exist_ok=False)
Per cell: counts by label, totals, apical-axis angle to Blue Brain +y, resting summary, reversal potentials and
mechanisms by label, and the main-axon candidates:
  A  Wang's pipeline (get_main_ax2 inside cell_chooser right after myelination; new sections' diam not yet
     recomputed from pt3d)
  B  the same rule (largest diam(0) child, first on ties) applied here to the exported, updated diameters
     (spec_aberra.json: Aberra geometry, as Wang's code sees it)
  C  the pre-myelination main axon (get_main_ax2 on the original sections) mapped to the myelinated terminal whose
     end point coincides with its end
"""
import json
import os
import sys

import numpy as np


def rule_B(spec):
    S = {s["name"]: s for s in spec["sections"]}
    kids = {}
    for s in spec["sections"]:
        kids.setdefault(s["parent"], []).append(s["name"])
    n = spec["sections"][0]["name"]
    out = [n]
    while kids.get(n):
        c = kids[n]
        d = [S[k]["segments"][0]["diam"] for k in c]
        best, bd = 0, 0.0
        for i, x in enumerate(d):
            if x > bd:
                best, bd = i, x
        n = c[best]
        out.append(n)
    return out


def path_info(spec, names):
    S = {s["name"]: s for s in spec["sections"]}
    t = S[names[-1]]
    return {"sections": len(names), "L_um": sum(S[n]["L"] for n in names), "terminal": names[-1],
            "terminal_path_um": t["path_um_x1"], "terminal_end_um": t["pt3d"][-1][:3]}


def main(builds, outdir):
    os.makedirs(outdir)
    cells = sorted(d for d in os.listdir(builds) if os.path.isdir(os.path.join(builds, d)))
    res, rows = {}, []
    for c in cells:
        ck = json.load(open(os.path.join(builds, c, "checks.json")))
        sp = json.load(open(os.path.join(builds, c, "spec_aberra.json")))
        A = sp["main_axon_A_wang_pipeline"]
        B = rule_B(sp)
        C = sp["main_axon_C_premyelination_mapped"]
        r = {"counts_by_label": ck["counts_by_label"], "totals": ck["totals"],
             "angle_apical_axis_to_plus_y_deg": ck["angle_apical_axis_to_plus_y_deg"],
             "apical_axis_info": ck["apical_axis_info"], "corrected_area_ratio_min_max":
             ck["corrected_area_ratio_min_max"], "node_or_unmyelinated_without_NaTa_t":
             ck["node_or_unmyelinated_without_NaTa_t"], "leftover_axon_sections": ck["leftover_axon_sections"],
             "reversals_mechs_by_label": ck["reversals_mechs_by_label"],
             "ion_styles_by_label": ck["ion_styles_by_label"],
             "axon_before_myelination": ck["axon_before_myelination"],
             "main_axon": {"A": path_info(sp, A), "B": path_info(sp, B), "C": path_info(sp, C),
                           "A_eq_B": A == B, "A_eq_C": A == C, "B_eq_C": B == C,
                           "premyelination": sp["main_axon_premyelination"],
                           "C_end_match_um": sp["main_axon_C_end_match_um"]},
             "rest": {}}
        for v in ("aberra", "corrected"):
            pr = ck["resting_profile"][v]
            va = [d["v_end"] for d in pr[1:]]
            r["rest"][v] = {"soma": pr[0]["v_end"], "axon_min": min(va), "axon_max": max(va),
                            "max_abs_dV_3000_2500": max(abs(d["v_end"] - d["v_2500"]) for d in pr)}
        res[c] = r
        t = r["totals"]
        cb = r["counts_by_label"]
        rows.append([c, t["sections"], t["segments"], "%.1f" % t["L_um"], t["terminals"], "%.1f" % t["max_path_um"],
                     cb.get("myelin", {}).get("sections", 0), cb.get("node", {}).get("sections", 0),
                     cb.get("unmyelinated", {}).get("sections", 0),
                     "%.2f" % r["angle_apical_axis_to_plus_y_deg"] if r["angle_apical_axis_to_plus_y_deg"] is not None
                     else "-",
                     "%.1f/%d" % (r["main_axon"]["A"]["L_um"], r["main_axon"]["A"]["sections"]),
                     "%.1f/%d" % (r["main_axon"]["B"]["L_um"], r["main_axon"]["B"]["sections"]),
                     "%.1f/%d" % (r["main_axon"]["C"]["L_um"], r["main_axon"]["C"]["sections"]),
                     "%.1f" % r["axon_before_myelination"]["total_L_um"],
                     "%.3f" % r["rest"]["corrected"]["soma"], "%.3g" % r["rest"]["corrected"]["max_abs_dV_3000_2500"],
                     "%.3f" % r["rest"]["aberra"]["soma"], "%.3g" % r["rest"]["aberra"]["max_abs_dV_3000_2500"],
                     "%.3f-%.3f" % tuple(r["corrected_area_ratio_min_max"])])
    hdr = ["cell", "sections", "segments", "L_um", "terminals", "max_path_um", "myelin", "node", "unmyel",
           "apical_angle_to_+y_deg", "mainA_L/secs", "mainB_L/secs", "mainC_L/secs", "axon_L_before_um",
           "rest_soma_corr_mV", "dV_corr", "rest_soma_aberra_mV", "dV_aberra", "Aout/Ain"]
    with open(os.path.join(outdir, "builds_summary.json"), "x") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(outdir, "builds_summary.tsv"), "x") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print("\t".join(hdr))
    for r in rows:
        print("\t".join(str(x) for x in r))
    for c in cells:
        m = res[c]["main_axon"]
        print(c, "A==B", m["A_eq_B"], "A==C", m["A_eq_C"], "B==C", m["B_eq_C"], "C end match %.3g um" %
              m["C_end_match_um"], "| ends A", [round(x, 1) for x in m["A"]["terminal_end_um"]],
              "B", [round(x, 1) for x in m["B"]["terminal_end_um"]], "C", [round(x, 1) for x in
                                                                         m["C"]["terminal_end_um"]])
        rv = res[c]["reversals_mechs_by_label"]
        print("   ", {lab: {k: v for k, v in d.items() if k != "mechs"} for lab, d in rv.items()})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
