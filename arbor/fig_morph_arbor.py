#!/usr/bin/env python3
"""Figure 1's morphology drawing (neuron/plotting.py fig1_morphology, lines 37-93) extended with the
Plan W axon arbor used in the arbor simulations (TIAX corrected: Wang et al. 2022's L5_TTPC2_cADpyr232_1 axon,
myelinated as in Aberra et al. 2018, attached at the AIS distal end). 2026-11-23, user request ("Extend this image to
include the axon and arbor used in these simulations as well"). Original plotting code and figures unchanged.

Run:  PYTHONDONTWRITEBYTECODE=1 $NRN_PYTHON -I -B arbor/fig_morph_arbor.py OUTDIR   ($NRN_PYTHON: Python with NEURON)
      (OUTDIR is created; it must not exist)

Arbor geometry: NEURON 3-D points of the composite built exactly as vc2010_axon_export.build('TIAX'), the
build whose segment positions the simulations use (pos_x = x3d, pos_y = y3d, interpolated at segment centres). The
arbor is 3-D; the figure shows its projection on the x-y plane (x = apical axis = parallel field, y = lateral =
perpendicular field), the plane of the 15-compartment drawing. The 15-compartment cell is drawn as in fig1_morphology
(same colours, widths, markers, annotation texts and offsets, Ca2+ hot zone); the density text box and the title are
left out because the image to be extended did not show them, and the annotations get a white background for legibility.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
W = os.path.dirname(os.path.abspath(__file__))
TIP = os.path.join(os.path.dirname(W), "neuron")
sys.path.insert(0, W)
sys.path.insert(1, TIP)
import numpy as np                                        # noqa: E402
import matplotlib                                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else sys.exit('usage: fig_morph_arbor.py OUTDIR   (OUTDIR must not exist)')
os.makedirs(out, exist_ok=False)

# ------------------------------------------------------------------ arbor geometry (NEURON)
import vc2010_axon_export as ex               # noqa: E402

m = ex.build("TIAX")
cell = m["cells"][0]
lab = m["labels"]
main = set(m["main_axon"])
term = set(m["terminals"])
spec = np.load(os.path.join(W, "data", "specs", "spec_TIAX_corrected.npz"), allow_pickle=True)
cut_sec = str(spec["node_names"][int(spec["ax_cut_end_node"][0])]).split("(")[0]
secs = list(m["axon"]["sections"])
geo = []
for sec in secs:
    p = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i), sec.diam3d(i)] for i in range(sec.n3d())])
    geo.append((sec.name(), lab[sec.name()], sec.name() in main, sec.name() in term, p))
ais_end = np.array([cell.ais2.x3d(cell.ais2.n3d() - 1), cell.ais2.y3d(cell.ais2.n3d() - 1)])
allp = np.concatenate([g[4] for g in geo])
cut = [g[4][-1] for g in geo if g[0] == cut_sec][0]
low = [g for g in geo if g[4][:, 0].min() == allp[:, 0].min()][0]
info = dict(
    n_sections=len(geo), labels={k: int(sum(1 for g in geo if g[1] == k)) for k in ("myelin", "node", "unmyelinated")},
    n_main=len(main), n_terminals=len(term), ais_end_xy=ais_end.tolist(),
    arbor_x_range=[float(allp[:, 0].min()), float(allp[:, 0].max())],
    arbor_y_range=[float(allp[:, 1].min()), float(allp[:, 1].max())],
    arbor_z_range=[float(allp[:, 2].min()), float(allp[:, 2].max())],
    cut_end_section=cut_sec, cut_end_xyz=cut[:3].tolist(), lowest_section=low[0],
    added_below_ais_end_um=float(ais_end[0] - allp[:, 0].min()),
    total_length_um=float(sum(s.L for s in secs)),
    main_axon_path_um=float(sum(s.L for s in secs if s.name() in main)))
np.savez(os.path.join(out, "arbor_geometry.npz"), names=np.array([g[0] for g in geo]),
         labels=np.array([g[1] for g in geo]), main=np.array([g[2] for g in geo]),
         terminal=np.array([g[3] for g in geo]), ptr=np.cumsum([0] + [len(g[4]) for g in geo]),
         xyzd=allp)
with open(os.path.join(out, "arbor_geometry_info.json"), "x") as f:
    json.dump(info, f, indent=1)
print(json.dumps(info, indent=1))

# ------------------------------------------------------------------ figure
from morphology import build_morphology        # noqa: E402

morph = build_morphology()
x, y, d = morph["x_pos"], morph["y_pos"], morph["diam"]
parent, region = morph["parent"], morph["region"]
colors = {0: "#e74c3c", 1: "#e67e22", 2: "#27ae60", 3: "#2980b9", 4: "#8e44ad"}
labels = {0: "Soma", 1: "AIS", 2: "Apical", 3: "Tuft", 4: "Basal"}
AX_COL = {"myelin": "#7f8c8d", "unmyelinated": "#c9a227"}
MAIN_COL = "#2c3e50"

fig, ax = plt.subplots(1, 1, figsize=(10, 8))
# arbor (below the 15 compartments)
for name, lb, is_main, is_term, p in geo:
    if lb == "node":
        mid = p[len(p) // 2]
        ax.plot(mid[0], mid[1], ".", color="k", markersize=1.6, zorder=2)
    else:
        ax.plot(p[:, 0], p[:, 1], "-", color=MAIN_COL if is_main else AX_COL[lb],
                linewidth=1.6 if is_main else 0.7, solid_capstyle="round", zorder=1.5 if is_main else 1)
# 15 compartments, as fig1_morphology
for i in range(len(x)):
    p_ = parent[i]
    color = colors[region[i]]
    if p_ >= 0:
        ax.plot([x[p_], x[i]], [y[p_], y[i]], "-", color=color, linewidth=max(1, d[i] * 0.8),
                solid_capstyle="round", zorder=3)
    ax.plot(x[i], y[i], "o", color=color, markersize=max(3, d[i] * 1.5), markeredgecolor="k",
            markeredgewidth=0.3, zorder=4)
bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75)
arr = dict(arrowstyle="->", color="gray")
ax.annotate("Soma", (x[0], y[0]), (x[0] - 80, y[0] + 30), fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
ax.annotate("AIS", (x[2], y[2]), (x[2] - 60, y[2] - 30), fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
ax.annotate("Apical\ntrunk", (x[5], y[5]), (x[5] + 30, y[5] + 60), fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
ax.annotate("Tuft", (x[9], y[9]), (x[9] + 30, y[9] - 30), fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
ax.annotate("Basal", (x[12], y[12]), (x[12] - 80, y[12] - 20), fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
ax.axvspan(685, 885, alpha=0.15, color="red", label="Ca$^{2+}$ hot zone")
# arbor landmarks
ax.plot(cut[0], cut[1], "x", color="k", markersize=7, markeredgewidth=1.5, zorder=5)
ax.annotate("Main-axon cut end\n(x = %.0f $\\mu$m)" % cut[0], (cut[0], cut[1]), (cut[0] - 190, cut[1] + 150),
            fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
lp = low[4][np.argmin(low[4][:, 0])]
ax.annotate("Deepest terminal\n(x = %.0f $\\mu$m)" % lp[0], (lp[0], lp[1]), (lp[0] + 40, lp[1] + 170),
            fontsize=8, arrowprops=arr, bbox=bb, zorder=6)
y_dim = allp[:, 1].min() - 45
ax.annotate("", (allp[:, 0].min(), y_dim), (ais_end[0], y_dim),
            arrowprops=dict(arrowstyle="<->", color="k", linewidth=0.8, shrinkA=0, shrinkB=0), zorder=6)
for xv in (allp[:, 0].min(), ais_end[0]):
    ax.plot([xv, xv], [y_dim - 12, y_dim + 12], "-", color="k", linewidth=0.8, zorder=6)
ax.text(0.5 * (allp[:, 0].min() + ais_end[0]), y_dim + 18,
        "axon extends %.0f $\\mu$m beyond the AIS end (x = %.0f $\\mu$m)" % (info["added_below_ais_end_um"],
                                                                         ais_end[0]),
        ha="center", va="bottom", fontsize=8, bbox=bb, zorder=6)
# legend
for r in sorted(colors.keys()):
    ax.plot([], [], "o", color=colors[r], label=labels[r], markersize=6)
ax.plot([], [], "-", color=MAIN_COL, linewidth=1.6, label="Axon: main axon (myelinated)")
ax.plot([], [], "-", color=AX_COL["myelin"], linewidth=1.2, label="Axon: collaterals (myelinated)")
ax.plot([], [], "-", color=AX_COL["unmyelinated"], linewidth=1.2, label="Axon: unmyelinated")
ax.plot([], [], ".", color="k", markersize=4, label="Node of Ranvier")
ax.legend(loc="lower right", fontsize=7, framealpha=0.8)
ax.set_xlabel("Position along somatodendritic axis ($\\mu$m)")
ax.set_ylabel("Lateral position ($\\mu$m)")
ax.set_aspect("equal")
ax.set_xlim(allp[:, 0].min() - 70, 1050)
ax.set_ylim(y_dim - 40, allp[:, 1].max() + 40)
ax.grid(True, alpha=0.3)
for ext, dpi in (("pdf", 300), ("png", 200)):
    fig.savefig(os.path.join(out, "fig1_morphology_with_arbor.%s" % ext), bbox_inches="tight", dpi=dpi)
plt.close(fig)
print("saved", os.path.join(out, "fig1_morphology_with_arbor.png"))
