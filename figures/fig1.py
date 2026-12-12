"""Figure 1: models and stimulus.

(a) neuron/plotting.py fig1_morphology (as in the manuscript: no density box, no title);
(b) arbor/fig_morph_arbor.py, from its saved arbor_geometry.npz (figures/data/arbor/);
(c) plotting.py fig2_ti_principle; (d) network/vc2010_analysis.py
morphology_figure, from the cell points saved by extract_vc2010_cells.py.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

sys.path.insert(1, os.path.join(J.TOP, 'neuron'))
plt = J.plt

COLORS = {0: '#e74c3c', 1: '#e67e22', 2: '#27ae60', 3: '#2980b9', 4: '#8e44ad'}
LABELS = {0: 'Soma', 1: 'AIS', 2: 'Apical', 3: 'Tuft', 4: 'Basal'}
HOT = J.blend('red', 0.15)                       # the original axvspan(alpha=0.15, color='red')
ARR = dict(arrowstyle='->', color='gray', lw=0.6, shrinkA=1, shrinkB=1)
ARBOR = os.path.join(J.DATA, 'arbor')   # the paper's arbor/fig_morph_arbor.py output (fig_morph_arbor_20261123_155257)
AX_COL = {'myelin': '#7f8c8d', 'unmyelinated': '#c9a227'}
MAIN_COL = '#2c3e50'


def neuron15(ax, scale=1.0, annotate=True, legend=None):
    """The 15-compartment cell drawn as in fig1_morphology (marker sizes scaled by `scale`)."""
    from morphology import build_morphology
    m = build_morphology()
    x, y, d, parent, region = m['x_pos'], m['y_pos'], m['diam'], m['parent'], m['region']
    ax.axvspan(685, 885, color=HOT, lw=0, label='Ca$^{2+}$ hot zone', zorder=0)
    for i in range(len(x)):
        p = parent[i]
        if p >= 0:
            ax.plot([x[p], x[i]], [y[p], y[i]], '-', color=COLORS[region[i]], lw=max(1, d[i] * 0.8) * scale,
                    solid_capstyle='round', zorder=3)
        ax.plot(x[i], y[i], 'o', color=COLORS[region[i]], ms=max(3, d[i] * 1.5) * scale, mec='k', mew=0.3,
                zorder=4)
    if annotate:
        bb = dict(boxstyle='round,pad=0.1', fc='white', ec='none')
        kw = dict(fontsize=J.FS, arrowprops=ARR, bbox=bb, zorder=6)
        ax.annotate('Soma', (x[0], y[0]), (x[0] - 80, y[0] + 30), ha='right', **kw)
        ax.annotate('AIS', (x[2], y[2]), (x[2] - 60, y[2] - 30), ha='right', **kw)
        ax.annotate('Apical\ntrunk', (x[5], y[5]), (x[5] + 30, y[5] + 60), **kw)
        ax.annotate('Tuft', (x[9], y[9]), (x[9] - 60, y[9] - 40), ha='right', va='top', **kw)
        ax.annotate('Basal', (x[12], y[12]), (x[12] - 80, y[12] - 20), ha='right', va='top', **kw)
    return x, y


def panel_a(sf):
    ax = sf.subplots()
    neuron15(ax)
    for r in sorted(COLORS):
        ax.plot([], [], 'o', color=COLORS[r], label=LABELS[r], ms=5, mec='k', mew=0.3)
    h, lb = ax.get_legend_handles_labels()
    ax.legend(h[1:] + h[:1], lb[1:] + lb[:1], loc='center left', bbox_to_anchor=(1.01, 0.5))
    ax.set_xlabel('Position along somatodendritic axis (%s)' % J.UM)
    ax.set_ylabel('Lateral position (%s)' % J.UM)
    ax.set_aspect('equal')
    ax.set_xlim(-190, 1010)
    ax.set_ylim(-175, 175)
    ax.set_yticks([-100, 0, 100])
    ax.grid(True)


def panel_b(sf, legend=True):
    """Reduced neuron with the Plan W axon arbor (x-y projection), as fig_morph_arbor.py."""
    z = np.load(os.path.join(ARBOR, 'arbor_geometry.npz'))
    info = json.load(open(os.path.join(ARBOR, 'arbor_geometry_info.json')))
    labels, main, ptr, P = z['labels'], z['main'], z['ptr'], z['xyzd']
    ax = sf.subplots()
    for k in range(len(labels)):
        p = P[ptr[k]:ptr[k + 1]]
        if labels[k] == 'node':
            mid = p[len(p) // 2]
            ax.plot(mid[0], mid[1], '.', color='k', ms=1.2, mew=0, zorder=2)
        else:
            ax.plot(p[:, 0], p[:, 1], '-', color=MAIN_COL if main[k] else AX_COL[str(labels[k])],
                    lw=1.0 if main[k] else 0.45, solid_capstyle='round', zorder=1.5 if main[k] else 1)
    x, y = neuron15(ax, scale=0.55, annotate=False)
    bb = dict(boxstyle='round,pad=0.1', fc='white', ec='none')
    kw = dict(fontsize=J.FS, arrowprops=ARR, bbox=bb, zorder=6)
    ax.annotate('Soma', (x[0], y[0]), (x[0] + 30, y[0] + 120), **kw)
    ax.annotate('Apical trunk', (x[5], y[5]), (x[5] - 20, y[5] + 150), **kw)
    ax.annotate('Tuft', (x[9], y[9]), (x[9] - 30, y[9] - 150), **kw)
    cut = np.array(info['cut_end_xyz'])
    ax.plot(cut[0], cut[1], 'x', color='k', ms=5, mew=1.0, zorder=5)
    ax.annotate('Main-axon cut end\n' + J.num('(x = %.0f ', cut[0]) + J.UM + ')', (cut[0], cut[1]),
                (cut[0] - 230, cut[1] + 170), **kw)
    lp = P[np.argmin(P[:, 0])]
    ax.annotate('Deepest terminal\n' + J.num('(x = %.0f ', lp[0]) + J.UM + ')', (lp[0], lp[1]),
                (lp[0] + 60, lp[1] + 190), **kw)
    ais_end = np.array(info['ais_end_xy'])
    xmin = P[:, 0].min()
    y_dim = P[:, 1].min() - 55
    ax.annotate('', (xmin, y_dim), (ais_end[0], y_dim),
                arrowprops=dict(arrowstyle='<->', color='k', lw=0.6, shrinkA=0, shrinkB=0), zorder=6)
    for xv in (xmin, ais_end[0]):
        ax.plot([xv, xv], [y_dim - 15, y_dim + 15], '-', color='k', lw=0.6, zorder=6)
    ax.text(xmin, y_dim - 25, '%.0f %s beyond the AIS end' % (info['added_below_ais_end_um'], J.UM),
            ha='left', va='top', fontsize=J.FS, zorder=6)
    if legend:
        ax.plot([], [], '-', color=MAIN_COL, lw=1.0, label='Main axon (myelinated)')
        ax.plot([], [], '-', color=AX_COL['myelin'], lw=1.0, label='Collaterals (myelinated)')
        ax.plot([], [], '-', color=AX_COL['unmyelinated'], lw=1.0, label='Unmyelinated')
        ax.plot([], [], '.', color='k', ms=3, label='Node of Ranvier')
        h, lb = ax.get_legend_handles_labels()
        keep = [i for i, s in enumerate(lb) if not s.startswith('Ca')]
        sf.legend([h[i] for i in keep], [lb[i] for i in keep], loc='outside lower center', ncol=2,
                  handlelength=1.2)
    ax.set_xlabel('Position along somatodendritic axis (%s)' % J.UM)
    ax.set_ylabel('Lateral position (%s)' % J.UM)
    ax.set_aspect('equal')
    ax.set_xlim(xmin - 50, 1010)
    ax.set_ylim(y_dim - 130, P[:, 1].max() + 80)
    ax.set_yticks([-750, -500, -250, 0, 250, 500])
    ax.grid(True)
    return info


def panel_c(sf):
    axes = sf.subplots(4, 1, sharex=True)   # one row per component: the 1 kHz traces are too dense for dashes
    t = np.linspace(0, 0.1, 10000)
    f1, f2, E = 1000, 1020, 1.0
    s1, s2 = (E / 2) * np.sin(2 * np.pi * f1 * t), (E / 2) * np.sin(2 * np.pi * f2 * t)
    env = E * np.abs(np.cos(np.pi * (f2 - f1) * t))
    axes[0].plot(t * 1000, s1, color='#3b6fd6', lw=0.35)
    axes[0].set_title('Component 1: %d Hz' % f1, loc='left')
    axes[1].plot(t * 1000, s2, color='#e0403a', lw=0.35)
    axes[1].set_title('Component 2: %d Hz' % f2, loc='left')
    axes[2].plot(t * 1000, s1 + s2, 'k', lw=0.3)
    axes[2].plot(t * 1000, env, '--', color='#e0403a', lw=1.0, label='Envelope')
    axes[2].plot(t * 1000, -env, '--', color='#e0403a', lw=1.0)
    axes[2].set_title('Sum (dashed: envelope)', loc='left')
    axes[3].plot(t * 1000, env, '-', color='#e0403a', lw=1.2)
    axes[3].set_title('Envelope: %d Hz beat' % (f2 - f1), loc='left')
    axes[3].set_xlabel('Time (ms)')
    for ax in axes:
        ax.grid(True)
    sf.supylabel('E (%s)' % J.VM)
    axes[0].set_yticks([-0.5, 0, 0.5])
    axes[1].set_yticks([-0.5, 0, 0.5])
    axes[2].set_yticks([-1, 0, 1])
    axes[3].set_yticks([0, 0.5, 1])


def panel_d(sf):
    z = np.load(os.path.join(J.DATA, 'network', 'vc2010_cells_geometry.npz'))
    col = {'RS': '#2a78d6', 'FS': '#eb6834', 'LTS': '#1baf7a'}
    axs = sf.subplots(1, 4, gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    for ax, name in zip(axs, ('RS', 'FS', 'LTS')):
        xy, ptr, diam = z[name + '_xy'], z[name + '_ptr'], z[name + '_diam']
        for k in range(len(diam)):
            p = xy[ptr[k]:ptr[k + 1]]
            ax.plot(p[:, 0], p[:, 1], color=col[name], lw=max(0.6, 0.3 * diam[k]), solid_capstyle='butt')
        ax.set_aspect('equal')
        ax.set_title('%s (%s)' % (name, str(z[name + '_hname'])), loc='left')
        ax.set_xlabel('x (%s)' % J.UM)
        ax.grid(True)
    axs[0].set_ylabel('y (%s)' % J.UM)
    for ax in axs[:3]:
        xl, yl = ax.get_xlim(), ax.get_ylim()
        w, hgt = xl[1] - xl[0], yl[1] - yl[0]
        ax.annotate('', xy=(xl[1] + 0.14 * w, yl[0] + 0.90 * hgt), xytext=(xl[1] + 0.14 * w, yl[0] + 0.45 * hgt),
                    arrowprops=dict(arrowstyle='->', color='k', lw=0.8))
        ax.text(xl[1] + 0.20 * w, yl[0] + 0.675 * hgt, 'TI field (+y)', rotation=90, ha='left', va='center',
                fontsize=J.FS)
        ax.set_xlim(xl[0], xl[1] + 0.34 * w)
        ax.set_ylim(yl)
    ax = axs[3]
    drv = [(x, y) for x in range(6) for y in range(6) if (x + y) % 2 == 0]
    ax.scatter([p[0] for p in drv], [p[1] for p in drv], s=40, facecolors='none', edgecolors='#898781', lw=0.6,
               label='RS with RS drive')
    ax.scatter(*zip(*[(x, y) for x in range(6) for y in range(6)]), s=7, color=col['RS'], lw=0, label='RS')
    ax.scatter(z['FS_POS'][:, 0] + 0.3, z['FS_POS'][:, 1] + 0.3, s=12, marker='s', color=col['FS'], lw=0,
               label='FS')
    ax.scatter(z['LTS_POS'][:, 0] + 0.3, z['LTS_POS'][:, 1] + 0.3, s=16, marker='^', color=col['LTS'], lw=0,
               label='LTS')
    ax.scatter([z['FS_XY'][0]], [z['FS_XY'][1]], s=60, marker='+', color='k', lw=0.8, label='Drive weight centre')
    ax.set(xticks=range(6), yticks=range(6), xlim=(-0.6, 5.8), ylim=(-0.6, 5.8), aspect='equal')
    ax.set_xlabel('Grid x index')
    ax.set_ylabel('Grid y index', labelpad=1)
    ax.set_title('Wiring grid', loc='left')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.03), handletextpad=0.2, borderaxespad=0)


def main():
    fig = J.new(J.W2, 16.2)
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[3.9, 7.4, 4.9])
    panel_a(top)
    J.letter(top, 'a')
    sb, sc = mid.subfigures(1, 2, width_ratios=[1.12, 0.88])
    info = panel_b(sb)
    J.letter(sb, 'b')
    panel_c(sc)
    J.letter(sc, 'c')
    panel_d(bot)
    J.letter(bot, 'd')
    J.save(fig, 'Figure1')
    return info


if __name__ == '__main__':
    main()
