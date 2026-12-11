#!/usr/bin/env python3
"""Figures of the package iu_hpc_vc2010net_stdp_2026_10_27 (2026-10-27): plotting_net.py's figures 1-11
(that module, imported unchanged), with the FS resting current and STDP of this package:
  - figure 9 (traces from the burned-in state) has the FS current as well as the RS current, as steps 8 and 9. The
    traces of figures 3 and 9 are without STDP (net_run.traces has none; 0.2 and 0.5 s of TI);
  - new figure 12: the mean RS->RS weight of a simulation (the mean over its RS->RS NetCons, in nS) against the time
    of TI, one panel per step: steps 6 and 8 one line per field, step 9 the mean over the repetitions with its SEM
    (shaded) per field. The lines are coloured by the field on one sequential scale (symmetric-log, as the field axes
    of figures 4-11; the colour bar gives the fields), 0 V/m is black and dashed; the dotted line is the initial mean
    weight. With several beats, the panels show the 20 Hz beat (or the first beat).
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm   # noqa: E402

import plotting_net as PN0    # noqa: E402

POPS = PN0.POPS
_SEQ = LinearSegmentedColormap.from_list('fields', plt.cm.Blues(np.linspace(0.3, 1.0, 256)))


def fig9_baseline_voltage_traces(tr, E_list, i_inject, i_fs, ti_s, figdir):
    """plotting_net.fig9_baseline_voltage_traces with both currents in the labels."""
    labels = [f'Baseline only (RS {i_inject:.3f} nA, FS {i_fs:.3f} nA, no TI)' if E == 0 else
              f'Baseline + {E:g} V/m TI' for E in E_list]
    PN0._trace_fig(tr, labels, lambda n: f'{n / ti_s:.0f} Hz',
                   'Baseline currents + TI stimulation (20 Hz beat, parallel)', 'fig9_baseline_traces', figdir)


def _ee(path, noisy):
    """(t, mean weight in nS [field, point] or (mean, sem), fields, beat, n_reps, initial mean in nS, NetCons) of a
    merged file, or None without STDP arrays."""
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as d:
        if 'ee_mean' not in d.files:
            return None
        bf, E, t, w = d['beat_freqs'], d['E_fields'], d['ee_t'], d['ee_mean'] * 1e3
        w0 = float(np.mean(d['ee_spec'])) * 1e3
        n_ee = int(len(d['ee_spec']))
    i = int(np.argmin(np.abs(bf - 20.0)))
    if noisy:
        x = w[i]                                          # [field, rep, point]
        n = x.shape[1]
        return t, (x.mean(axis=1), x.std(axis=1) / np.sqrt(n)), E, float(bf[i]), n, w0, n_ee
    return t, w[i], E, float(bf[i]), 1, w0, n_ee


def fig12_weight_vs_time(par_file, baseline_file, noisy_file, figdir):
    """The mean RS->RS weight against the time of TI (module docstring)."""
    panels = [('Step 6: field only (no currents)', _ee(par_file, False)),
              ('Step 8: baseline currents', _ee(baseline_file, False)),
              ('Step 9: currents + noise', _ee(noisy_file, True))]
    panels = [(title, d) for title, d in panels if d is not None]
    if not panels:
        print('  fig12: no STDP arrays in the merged files, not drawn')
        return
    allE = np.concatenate([d[2] for _, d in panels])
    pos = allE[allE > 0]
    norm = SymLogNorm(linthresh=float(pos.min()) if len(pos) else 1.0, vmin=0.0, vmax=float(allE.max()) or 1.0,
                      base=10)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
    for ax, (title, (t, w, E, beat, n, w0, n_ee)) in zip(axes[0], panels):
        noisy = isinstance(w, tuple)
        for j in np.argsort(E, kind='stable'):
            zero = E[j] == 0
            col = 'k' if zero else _SEQ(norm(E[j]))
            kw = dict(color=col, lw=1.5 if zero else 1.0, ls='--' if zero else '-', zorder=3 if zero else 2,
                      label='0 V/m' if zero else None)
            if noisy:
                m, s = w[0][j], w[1][j]
                ax.plot(t, m, **kw)
                ax.fill_between(t, m - s, m + s, color=col, alpha=0.15, lw=0)
            else:
                ax.plot(t, w[j], **kw)
        ax.axhline(w0, color='0.5', lw=0.8, ls=':', zorder=1, label=f'initial mean ({w0:.4f} nS)')
        ax.set_xlabel('Time of TI (s)')
        ax.set_ylabel('Mean RS→RS weight (nS)')
        ax.set_title(f'{title}\n{beat:g} Hz beat, {len(E)} fields'
                     + (f', mean ± SEM of {n} repetitions' if noisy else ''), fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='best')
        ax.set_xlim(t[0], t[-1])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=_SEQ)
    cb = fig.colorbar(sm, ax=list(axes[0]), fraction=0.025, pad=0.02)
    ticks = [v for v in (0, 0.1, 1, 10, 100, 1000) if allE.min() <= v <= allE.max()]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f'{v:g}' for v in ticks])
    cb.set_label('Field (V/m)')
    fig.suptitle(f'STDP: mean weight of the {n_ee} RS→RS NetCons during TI (parallel field)', fontsize=11)
    PN0._savefig(fig, 'fig12_rs_rs_weight_vs_time', figdir)


def generate_all_figures(sp, NR, dt, par_file, baseline_file, noisy_file, i_inject, i_fs, burn_state, figdir):
    """plotting_net.generate_all_figures with the FS current in figure 9 and figure 12 (2026-10-27)."""
    print("Generating figures...")
    ct = np.array([int(x) for x in sp['raw']['cell_type']])
    cells = PN0.first_cells(ct)
    PN0.fig1_morphology(sp, figdir)
    PN0.fig2_ti_principle(figdir)
    E3 = [100.0, 300.0, 600.0]
    t, v, spk = NR.traces(sp, dt, 0.2, E3, 1020.0, 'parallel', cells, settle_s=0.1)
    PN0.fig3_voltage_traces((t, v, spk, cells), E3, figdir)
    data_par = PN0.pop_data(par_file)
    for pop in POPS:
        PN0.fig4_rate_heatmap(data_par[pop], pop, figdir)
        PN0.fig6_threshold_curves(data_par[pop], pop, figdir)
        PN0.fig7_phase_locking(data_par[pop], pop, figdir)
    if baseline_file is not None:
        E9 = [0.0, 100.0, 400.0]
        t, v, spk = NR.traces(sp, dt, 0.5, E9, 1020.0, 'parallel', cells, i_rs=i_inject, start=burn_state,
                              i_fs=i_fs)
        fig9_baseline_voltage_traces((t, v, spk, cells), E9, i_inject, i_fs, 0.5, figdir)
        data_bl = PN0.pop_data(baseline_file)
        noisy = None
        if noisy_file is not None:
            with np.load(noisy_file, allow_pickle=False) as nd:
                n_rates, n_bf, n_E, n_ct = nd['rates'], nd['beat_freqs'], nd['E_fields'], nd['cell_type']
                n_zoom = nd['is_zoom'] if 'is_zoom' in nd.files else np.zeros(len(n_E), dtype=bool)
        for p, pop in enumerate(POPS):
            rate_change, baseline_rate = PN0.fig10_rate_change_heatmap(data_bl[pop], pop, figdir)
            if noisy_file is not None:
                noisy = (n_rates[..., n_ct == p].mean(axis=3), n_bf, n_E, n_zoom)
            PN0.fig11_rate_change_curves(data_bl[pop], rate_change, baseline_rate, noisy, pop, figdir)
    fig12_weight_vs_time(par_file, baseline_file, noisy_file, figdir)
    print("All figures generated.")
