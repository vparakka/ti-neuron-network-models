"""Figure S3: network responses to strong fields during 1 min of TI (steps 6-8 of the 60-s run).

Source: TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_runs/analysis_20261027_110704/summary.json
(steps678), as analyze_tinet60.py figure A. The per-panel threshold text and the subtitle of the
original are not drawn.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

A = os.path.join(J.RES, 'network', 'b1_analysis')   # paper: tinet_runs/analysis_20261027_110704
POPS = ('RS', 'FS', 'LTS')
GRIDS = ('grid_parallel', 'grid_perpendicular', 'grid_parallel_baseline')
LABEL = {'grid_parallel': 'Parallel (+y), no current', 'grid_perpendicular': 'Perpendicular (+x), no current',
         'grid_parallel_baseline': 'Parallel, 40 Hz current'}
COLOR = {'grid_parallel': '#2a78d6', 'grid_perpendicular': '#eb6834', 'grid_parallel_baseline': '#1baf7a'}
MARKER = {'grid_parallel': 'o', 'grid_perpendicular': 's', 'grid_parallel_baseline': '^'}


def main():
    S = json.load(open(os.path.join(A, 'summary.json')))
    fig = J.new(J.W2, 10.5)
    axes = fig.subplots(2, 3, sharex=True)
    for k, p in enumerate(POPS):
        for g in GRIDS:
            E, G = np.array(S['steps678'][g]['E_fields']), S['steps678'][g][p]
            axes[0, k].plot(E, G['rate'], color=COLOR[g], marker=MARKER[g], ms=2.5, lw=0.9, label=LABEL[g])
            axes[1, k].plot(E, [np.nan if v is None else v for v in G['plv_pooled']], color=COLOR[g],
                            marker=MARKER[g], ms=2.5, lw=0.9)
        top = max(1.0, max(max(S['steps678'][g][p]['rate']) for g in GRIDS))
        axes[0, k].set_ylim(-0.03 * top, 1.12 * top)
        axes[1, k].set_ylim(-0.03, 1.05)
        for row in (0, 1):
            ax = axes[row, k]
            ax.grid(True)
            ax.set_xscale('symlog', linthresh=1.0, linscale=0.4)
            ax.set_xlim(-0.05, 900)
            ax.set_xticks([0, 1, 10, 100, 800])
            ax.set_xticklabels(['0', '1', '10', '100', '800'])
            ax.minorticks_off()
        axes[0, k].set_title('%s (%d cells)' % (p, S['n_cells'][p]), loc='left')
        axes[1, k].set_xlabel('E (%s)' % J.VM)
        if all(v is None for g in GRIDS for v in S['steps678'][g][p]['plv_pooled']):
            axes[1, k].text(0.5, 0.5, 'Fewer than 3 spikes\nat every field: no PLV', transform=axes[1, k].transAxes,
                            ha='center', va='center', color='#52514e')
    axes[0, 0].set_ylabel('Mean firing rate (Hz)')
    axes[1, 0].set_ylabel('PLV of pooled spikes\nto the 20 Hz beat')
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc='outside upper center', ncol=3)
    J.save(fig, 'FigureS3')
    for g in GRIDS:
        E = np.array(S['steps678'][g]['E_fields'])
        print(g, {p: (S['steps678'][g][p]['threshold_1hz'], round(S['steps678'][g][p]['rate'][-1], 3)) for p in POPS},
              'E max', E[-1])


if __name__ == '__main__':
    main()
