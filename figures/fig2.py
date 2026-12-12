"""Figure 2: strong fields on a quiescent neuron (no injected current, parallel field unless stated).

(a) TI_pyramidal/papers_2026_11_20_215Vm/fig3_215Vm_traces_20261120_100914.npz (plotting fig3_voltage_traces at
100, 215 and 600 V/m); (b-d) analysis_duration.analyze_grid on the 60 s GPU grids
TI_pyramidal/results_gpu_2026_10_07_20261007_191611/grid_parallel.npz and grid_perpendicular.npz, drawn as
plotting.py fig4-fig7. Changes: one colour scale for both rate maps (the perpendicular map is zero);
panel (c) shows the parallel curve only (perpendicular: no field up to 800 V/m gave a rate above 1 Hz).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

TI = os.path.join(J.TOP, 'neuron')
sys.path.insert(1, TI)
from analysis_duration import analyze_grid  # noqa: E402

plt = J.plt
R = os.path.join(J.DATA, 'a1_60s')   # two grids of the paper's A1 run (results_gpu_2026_10_07_20261007_191611)
TRACES = os.path.join(J.RES, 'neuron', 'fig3', 'fig3_215Vm_traces_20261120_100914.npz')


def panel_a(sf):
    z = np.load(TRACES)
    axes = sf.subplots(3, 1, sharex=True)
    for ax, (E, lab) in zip(axes, ((100, 'Subthreshold'), (215, 'Near threshold'), (600, 'Suprathreshold'))):
        ax.plot(z['soma_t_%d' % E], z['soma_v_%d' % E], 'k-', lw=0.4)
        n = len(z['spike_times_%d' % E])
        ax.set_title('%s: %d %s' % (lab, E, J.VM), loc='left')
        ax.text(1.0, 1.02, '%d spike%s' % (n, '' if n == 1 else 's'), transform=ax.transAxes, ha='right',
                va='bottom')
        ax.grid(True)
    axes[-1].set_xlabel('Time (ms)')
    axes[-1].set_xlim(0, 200)
    sf.supylabel('Somatic membrane potential (mV)')
    return {E: len(z['spike_times_%d' % E]) for E in (100, 215, 600)}


def panel_b(sf, dp, dq):
    axes = sf.subplots(1, 2, sharey=True)
    vmax = max(dp['rate_map'].max(), dq['rate_map'].max())
    for ax, d, t in zip(axes, (dp, dq), ('Parallel', 'Perpendicular')):
        im = ax.pcolormesh(d['E_fields'], d['beat_freqs'], d['rate_map'], shading='auto', cmap='hot', vmin=0,
                           vmax=vmax, rasterized=False)
        ax.set_title(t, loc='left')
        ax.set_xlabel('E (%s)' % J.VM)
        ax.spines[['top', 'right']].set_visible(True)
    axes[0].set_ylabel('Beat frequency (Hz)')
    sf.colorbar(im, ax=axes, label='Firing rate (Hz)', shrink=0.95, pad=0.02)


def panel_c(sf, dp):
    ax = sf.subplots()
    th = dp['thresholds'].copy()
    th[np.isinf(th)] = np.nan
    ax.plot(dp['beat_freqs'], th, 'o-', color='#1f3fbf', lw=1.2, ms=3.5)
    ax.set_xlabel('Beat frequency (Hz)')
    ax.set_ylabel('Threshold E (%s)' % J.VM)
    ax.set_xlim(-5, 155)
    ax.grid(True)
    return th


def panel_d(sf, dp):
    ax1, ax2 = sf.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.15, 1]))
    plv = dp['plv_map'].copy()
    plv[0, :] = np.nan
    im = ax1.pcolormesh(dp['E_fields'], dp['beat_freqs'][1:], plv[1:], shading='auto', cmap='viridis', vmin=0,
                        vmax=1)
    cb = sf.colorbar(im, ax=ax1, pad=0.02, ticks=[0, 0.5, 1])
    cb.ax.set_title('PLV', fontsize=J.FS, pad=3)
    ax1.set_xlabel('E (%s)' % J.VM)
    ax1.set_ylabel('Beat frequency (Hz)')
    ax1.spines[['top', 'right']].set_visible(True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    sty = (('o', '-'), ('s', (0, (4, 1.5))), ('^', (0, (4, 1.2, 1, 1.2))), ('D', (0, (1, 1))))   # not colour alone
    print('panel d: %d field points' % len(dp['E_fields']))
    for k, bt in enumerate((10, 20, 50, 100)):
        i = int(np.argmin(np.abs(dp['beat_freqs'] - bt)))
        ax2.plot(dp['E_fields'], plv[i, :], ls=sty[k][1], marker=sty[k][0], color=colors[k], lw=1.0,
                 ms=2.6 if sty[k][0] != 'D' else 2.2, label='%.0f Hz' % dp['beat_freqs'][i])
    ax2.set_xlabel('E (%s)' % J.VM)
    ax2.set_ylabel('PLV')
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xticks([0, 250, 500, 750])
    ax2.legend(title='Beat', loc='lower right', handlelength=2.4)
    ax2.grid(True)


def main():
    dp = analyze_grid(os.path.join(R, 'grid_parallel.npz'))
    dq = analyze_grid(os.path.join(R, 'grid_perpendicular.npz'))
    assert dq['rate_map'].max() == 0 and np.all(np.isinf(dq['thresholds']))
    fig = J.new(J.W2, 16.0)
    sa, sb, s3 = fig.subfigures(3, 1, height_ratios=[5.6, 5.0, 5.4])
    spikes = panel_a(sa)
    J.letter(sa, 'a')
    panel_b(sb, dp, dq)
    J.letter(sb, 'b')
    sc, sd = s3.subfigures(1, 2, width_ratios=[1, 2.05])
    th = panel_c(sc, dp)
    J.letter(sc, 'c')
    panel_d(sd, dp)
    J.letter(sd, 'd')
    J.save(fig, 'Figure2')
    print('spikes', spikes, 'thresholds', th.tolist(), 'rate max %.3f' % dp['rate_map'].max())


if __name__ == '__main__':
    main()
