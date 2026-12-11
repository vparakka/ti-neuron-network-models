#!/usr/bin/env python3
"""plotting_net_nostdp.py of iu_hpc_vc2010net_60s_20Hz_2026_10_26 for the log field sweep of 2026-10-27 (package
iu_hpc_vc2010net_sweep_2026_10_27: steps 6, 8 and 9 over 0-1000 V/m with zoom fields, no perpendicular grid). Changes:
  - no perpendicular data: figures 5 and 8 are not drawn, figure 6 shows the parallel threshold only;
  - every field axis is symmetric-log (linear below the smallest field above 0 V/m, so that 0 V/m is shown);
  - the zoom fields (is_zoom of the merged files) are marked with open circles on the curves;
  - figure 10's panels are 0-2 V/m, 0-10 V/m and the whole sweep; figure 11's noisy panel covers every noisy field
    and its deterministic panel the whole sweep.
The 2026-10-26 docstring follows.

plotting_net_2026_10_21.py of iu_hpc_vc2010net_1800s_2026_10_21 for runs with some of the beats (2026-10-26; the
package iu_hpc_vc2010net_60s_20Hz_2026_10_26 runs the 20 Hz beat only). Changes, which leave the figures of a run
with all 12 beats as they were:
  - with one beat, the beat-by-field maps (figures 4, 5, 7 left, 10) are drawn as a curve against the field
    (_beat_map);
  - figure 7 uses the beats above 0 Hz (the 2026-10-21 version took the first row as 0 Hz);
  - figures 7 and 11 draw each beat once (a beat nearest to several target beats was drawn once per target), and
    figure 11's 0 Hz line only if 0 Hz was run;
  - figure 11's ANOVA across beats needs at least 2 beats (with one beat the panel says so).
The 2026-10-21 docstring follows.

Network versions of TI_pyramidal's figures 1-11 (plotting.py, unchanged copy in this folder) for the IU
package iu_hpc_vc2010net_1800s_2026_10_21 (added 2026-10-21; user's choice: figures 1-11).

Population maps (RS, FS, LTS): each cell's firing rate (analysis_duration.compute_firing_rate: 0.1 s discard) and
phase locking (compute_plv, beats > 0), computed in the tasks as analyze_grid computes them for TI_pyramidal's one
cell, then averaged over the population's cells; thresholds: find_threshold (rate > 1 Hz) on the population's
mean rate map. Figures 4-8, 10 and 11 are drawn once per population, with plotting's layout, axes,
colours and text (the population is added to the title and to the file name: ..._RS, ..._FS, ..._LTS).
  fig1   morphology: one cell of each type, spec node positions (segment centres, x-y plane, relative to
         soma(0.5)), with the field directions +y (parallel) and +x (perpendicular)
  fig2   plotting.fig2_ti_principle, unchanged (it does not depend on the model)
  fig3   soma(0.5) voltage of the first RS, FS and LTS cell, no current: 0.1 s settle from rest, then 0.2 s of
         TI at 100, 300 and 600 V/m (TI_pyramidal's fields; its labels sub-/near-/supra-threshold describe its
         cell, so the panels give the field only), parallel, 1000/1020 Hz
  fig9   the same cells from the burned-in state with the current: 0.5 s at 0, 100 and 400 V/m
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402

import sys
_NEURON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'neuron')
if os.path.isdir(_NEURON) and _NEURON not in sys.path:   # repository layout
    sys.path.append(_NEURON)
import plotting as P0         # noqa: E402
from analysis_duration import find_threshold   # noqa: E402

POPS = ('RS', 'FS', 'LTS')


def _savefig(fig, name, figdir):
    """plotting._savefig with the folder as an argument."""
    os.makedirs(figdir, exist_ok=True)
    fig.savefig(os.path.join(figdir, f'{name}.pdf'), bbox_inches='tight', dpi=300)
    fig.savefig(os.path.join(figdir, f'{name}.png'), bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f"  Saved {name}")


def pop_data(grid_file):
    """Per population: analyze_grid's dict (beat_freqs, E_fields, rate_map, plv_map, thresholds) of the population
    means, plus n_cells and the merged file's is_zoom (2026-10-27)."""
    with np.load(grid_file, allow_pickle=False) as d:
        bf, E, ct = d['beat_freqs'], d['E_fields'], d['cell_type']
        rate, plv = d['rate'], d['plv']
        zoom = d['is_zoom'] if 'is_zoom' in d.files else np.zeros(len(E), dtype=bool)
    out = {}
    for p, name in enumerate(POPS):
        sel = ct == p
        rm = rate[:, :, sel].mean(axis=2)
        out[name] = dict(beat_freqs=bf, E_fields=E, rate_map=rm, plv_map=plv[:, :, sel].mean(axis=2),
                         thresholds=np.array([find_threshold(rm[i], E) for i in range(len(bf))]),
                         n_cells=int(sel.sum()), is_zoom=zoom)
    return out


def first_cells(ct):
    return [int(np.flatnonzero(ct == p)[0]) for p in range(len(POPS))]


def _pt(pop, data):
    return f'{pop} (mean of {data["n_cells"]} cells)'


def _field_axis(ax, E):
    """Symmetric-log field axis (2026-10-27): linear below the smallest field above 0 V/m, logarithmic above it."""
    E = np.asarray(E, dtype=float)
    pos = E[E > 0]
    if len(pos) and pos.max() / pos.min() > 20:
        ax.set_xscale('symlog', linthresh=float(pos.min()), linscale=0.5)
        ticks = [v for v in (0, 0.1, 1, 10, 100, 1000) if E.min() <= v <= E.max()]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{v:g}' for v in ticks])


def _mark_zoom(ax, E, y, zoom):
    """Open circles at the zoom fields (2026-10-27)."""
    zoom = np.asarray(zoom, dtype=bool)
    if zoom.any():
        ax.plot(np.asarray(E)[zoom], np.asarray(y)[zoom], 'o', mfc='none', mec='#e74c3c', mew=1.0, markersize=7,
                label='zoom fields')


def _beat_map(fig, ax, E, bf, Z, cmap, label, zoom=None, **kw):
    """Z (beat x field) as the 2026-10-21 heatmap with its colour bar; with one beat, its row against the field
    (2026-10-26), the zoom fields marked (2026-10-27); a symmetric-log field axis (2026-10-27)."""
    if len(bf) > 1:
        im = ax.pcolormesh(E, bf, Z, shading='auto', cmap=cmap, **kw)
        fig.colorbar(im, ax=ax, label=label)
        ax.set_ylabel('Beat frequency (Hz)')
    else:
        ax.plot(E, Z[0], 'k-o', lw=1.5, markersize=3, label=f'{bf[0]:g} Hz beat')
        if zoom is not None:
            _mark_zoom(ax, E, Z[0], zoom)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    _field_axis(ax, E)


def _once(bf, targets):
    """(k, index into bf, beat) for each target beat's nearest beat, each index once (in target order)."""
    seen, out = set(), []
    for k, t in enumerate(targets):
        i = int(np.argmin(np.abs(bf - t)))
        if i not in seen:
            seen.add(i)
            out.append((k, i, bf[i]))
    return out


def fig1_morphology(sp, figdir):
    """One cell of each type: segment centres joined to their parent segment centre, x-y plane."""
    d = sp['raw']
    ct = np.array([int(x) for x in d['cell_type']])
    zero, parent = d['zero'], d['parent']
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), gridspec_kw={'width_ratios': [1, 1, 1]})
    for ax, c, pop in zip(axes, first_cells(ct), POPS):
        i0, i1, soma = int(sp['CI'][c, 0]), int(sp['CI'][c, 1]), int(sp['CI'][c, 3])
        x = d['pos_x'] - d['pos_x'][soma]
        y = d['pos_y'] - d['pos_y'][soma]
        sec = [str(d['node_names'][k]).split('(')[0] for k in range(i0, i1)]   # e.g. Layer2_pyr[0].soma(0.5)

        def seg_parent(i):
            """The nearest segment centre above node i; the root end (x = 0) of a section stands for that section's
            first segment centre."""
            p = parent[i]
            while p >= 0 and zero[p]:
                if parent[p] < 0:
                    kids = [k for k in range(i0, i1) if parent[k] == p and not zero[k] and sec[k - i0] == sec[p - i0]]
                    return kids[0] if kids and kids[0] != i else -1
                p = parent[p]
            return p

        somas = []
        for i in range(i0, i1):
            if zero[i]:
                continue
            p = seg_parent(i)
            if sec[i - i0].split('.')[-1] == 'soma':
                somas.append(i)
            if p >= 0:
                ax.plot([x[p], x[i]], [y[p], y[i]], '-', color='#2980b9', lw=1.2, zorder=1)
            ax.plot(x[i], y[i], 'o', color='#2980b9', markersize=3, markeredgecolor='k', markeredgewidth=0.3,
                    zorder=2)
        for i in somas:
            ax.plot(x[i], y[i], 'o', color='#e74c3c', markersize=8, markeredgecolor='k', markeredgewidth=0.5,
                    zorder=3)
        n_seg = int(np.sum(zero[i0:i1] == 0))
        name = str(d['node_names'][i0]).split('.')[0]
        ax.set_title(f'{pop}: {name}, {n_seg} segments', fontsize=9)
        ax.set_xlabel('x ($\\mu$m, from soma)')
        ax.set_ylabel('y ($\\mu$m, from soma)')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, alpha=0.3)
    axes[0].plot([], [], 'o', color='#e74c3c', label='soma', markersize=8)
    axes[0].plot([], [], 'o', color='#2980b9', label='dendrites')
    axes[0].legend(loc='lower right', fontsize=7, framealpha=0.8)
    fig.suptitle('VC2010 network cells (spec_NET: 36 RS, 6 FS, 6 LTS; x-y projection); TI field: parallel = +y',
                 fontsize=11)
    fig.tight_layout()
    _savefig(fig, 'fig1_morphology', figdir)


def fig2_ti_principle(figdir):
    P0.FIGDIR = figdir
    P0.fig2_ti_principle()


def _trace_fig(tr, labels, text, title, name, figdir):
    t, v, spk, cells = tr
    fig, axes = plt.subplots(3, 3, figsize=(12, 6), sharex=True)
    for r, label in enumerate(labels):
        for k, (c, pop) in enumerate(zip(cells, POPS)):
            ax = axes[r, k]
            ax.plot(t, v[r, k], 'k-', lw=0.5)
            ax.set_title(f'{label} — {pop} cell {c}', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.text(0.98, 0.95, text(len(spk[r][c])), transform=ax.transAxes, ha='right', va='top', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        axes[r, 0].set_ylabel('V (mV)')
    for k in range(3):
        axes[-1, k].set_xlabel('Time (ms)')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _savefig(fig, name, figdir)


def fig3_voltage_traces(tr, E_list, figdir):
    _trace_fig(tr, [f'{E:g} V/m' for E in E_list], lambda n: f'{n} spikes',
               'Soma voltage — Parallel TI stimulation (1 kHz carrier, 20 Hz beat)', 'fig3_voltage_traces', figdir)


def fig9_baseline_voltage_traces(tr, E_list, i_inject, ti_s, figdir):
    labels = [f'Baseline only ({i_inject:.3f} nA, no TI)' if E == 0 else f'Baseline + {E:g} V/m TI' for E in E_list]
    _trace_fig(tr, labels, lambda n: f'{n / ti_s:.0f} Hz',
               'Baseline current + TI stimulation (20 Hz beat, parallel)', 'fig9_baseline_traces', figdir)


def fig4_rate_heatmap(data, pop, figdir):
    """Firing rate against beat and field, parallel field (2026-10-27: the only orientation)."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    _beat_map(fig, ax, data['E_fields'], data['beat_freqs'], data['rate_map'], 'hot', 'Firing rate (Hz)',
              zoom=data['is_zoom'])
    ax.set_xlabel('E-field (V/m)')
    ax.set_title(f'Firing Rate — Parallel Orientation — {_pt(pop, data)}')
    _savefig(fig, f'fig4_rate_heatmap_parallel_{pop}', figdir)


def fig6_threshold_curves(data_par, pop, figdir):
    """E-field threshold vs beat frequency, parallel field (2026-10-27: no perpendicular grid)."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    bf = data_par['beat_freqs']
    th_par = data_par['thresholds'].copy()
    th_par[np.isinf(th_par)] = np.nan
    ax.plot(bf, th_par, 'bo-', lw=2, markersize=6, label='Parallel')
    ax.set_xlabel('Beat frequency (Hz)')
    ax.set_ylabel('Threshold E-field (V/m)')
    ax.set_title(f'Activation Threshold vs Beat Frequency — {_pt(pop, data_par)}')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-5, 155)
    _savefig(fig, f'fig6_threshold_curves_{pop}', figdir)


def fig7_phase_locking(data_par, pop, figdir):
    """Phase-locking analysis: PLV heatmap + PLV vs E-field curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    bf = data_par['beat_freqs']
    pos = bf > 0                                      # PLV is computed for beats above 0 Hz only
    plv = data_par['plv_map'].copy()
    plv[~pos, :] = np.nan
    if pos.any():
        _beat_map(fig, ax1, data_par['E_fields'], bf[pos], plv[pos], 'viridis', 'PLV', zoom=data_par['is_zoom'],
                  vmin=0, vmax=1)
        if pos.sum() == 1:
            ax1.set_ylim(-0.05, 1.05)
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_title(f'Phase-Locking Value — Parallel — {_pt(pop, data_par)}', fontsize=9)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    bf_targets = [10, 20, 50, 100]
    for k, bf_idx, actual_bf in _once(bf, bf_targets):
        if actual_bf == 0:
            continue
        ax2.plot(data_par['E_fields'], plv[bf_idx, :], '-o', color=colors[k],
                 lw=1.5, markersize=3, label=f'{actual_bf:.0f} Hz')
        _mark_zoom(ax2, data_par['E_fields'], plv[bf_idx, :], data_par['is_zoom'])
    ax2.set_xlabel('E-field (V/m)')
    ax2.set_ylabel('PLV')
    ax2.set_title('PLV vs E-field')
    ax2.legend(fontsize=8, title='Beat freq')
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    _field_axis(ax2, data_par['E_fields'])
    fig.tight_layout()
    _savefig(fig, f'fig7_phase_locking_{pop}', figdir)


def fig10_rate_change_heatmap(data_bl, pop, figdir):
    """Three panels: 0-2 V/m, 0-10 V/m and the whole sweep (2026-10-27)."""
    E_fields = data_bl['E_fields']
    zoom = data_bl['is_zoom']
    e0_idx = np.argmin(np.abs(E_fields))
    baseline_rate_scalar = np.mean(data_bl['rate_map'][:, e0_idx])
    print(f"  {pop}: baseline rate (E=0, current only): {baseline_rate_scalar:.1f} Hz")
    rate_change = data_bl['rate_map'] - baseline_rate_scalar
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16, 5),
                                         gridspec_kw={'width_ratios': [1, 1, 1.2]})
    bf = data_bl['beat_freqs']
    ul_mask = E_fields <= 2.05
    ul_rc = rate_change[:, ul_mask]
    vmax_ul = max(abs(np.nanmin(ul_rc)), abs(np.nanmax(ul_rc)), 1.0)
    _beat_map(fig, ax0, E_fields[ul_mask], bf, ul_rc, 'RdBu_r', '$\\Delta$ Rate (Hz)', zoom=zoom[ul_mask],
              vmin=-vmax_ul, vmax=vmax_ul)
    ax0.set_xlabel('E-field (V/m)')
    ax0.set_title('Ultra-low field (0–2 V/m)')
    low_mask = E_fields <= 10.5
    low_rc = rate_change[:, low_mask]
    vmax_low = max(abs(np.nanmin(low_rc)), abs(np.nanmax(low_rc)), 1.0)
    _beat_map(fig, ax1, E_fields[low_mask], bf, low_rc, 'RdBu_r', '$\\Delta$ Rate (Hz)', zoom=zoom[low_mask],
              vmin=-vmax_low, vmax=vmax_low)
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_title('Low-field regime (0–10 V/m)')
    vmax_full = max(abs(np.nanmin(rate_change)), abs(np.nanmax(rate_change)), 1.0)
    _beat_map(fig, ax2, E_fields, bf, rate_change, 'RdBu_r', '$\\Delta$ Rate (Hz)', zoom=zoom, vmin=-vmax_full,
              vmax=vmax_full)
    ax2.set_xlabel('E-field (V/m)')
    ax2.set_title(f'Full range (0–{E_fields.max():g} V/m)')
    fig.suptitle(f'Firing rate change from baseline (current + TI, parallel) — {_pt(pop, data_bl)}',
                 fontsize=11)
    fig.tight_layout()
    _savefig(fig, f'fig10_rate_change_heatmap_{pop}', figdir)
    return rate_change, baseline_rate_scalar


def fig11_rate_change_curves(data_bl, rate_change, baseline_rate, noisy, pop, figdir, linthresh=1e-3):
    """3-panel: noisy with SEM (every noisy field, 2026-10-27) + deterministic (the whole sweep, 2026-10-27) +
    high-field bar (plotting's code; the noisy rates are the population means, noisy = (rates [beat,
    field, rep], beat_freqs, E_fields, is_zoom) or None)."""
    from scipy import stats
    n_panels = 3 if noisy is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4.5))
    if n_panels == 2:
        axes = [None, axes[0], axes[1]]
    E_fields = data_bl['E_fields']
    bf = data_bl['beat_freqs']
    if noisy is not None:
        ax0 = axes[0]
        noisy_rates, noisy_bf, noisy_E, noisy_zoom = noisy
        n_reps = noisy_rates.shape[2]
        e0_idx = np.argmin(np.abs(noisy_E))
        baseline_noisy = np.mean(noisy_rates[:, e0_idx, :])
        delta_noisy = noisy_rates - baseline_noisy
        mean_delta = np.mean(delta_noisy, axis=2)
        sem_delta = np.std(delta_noisy, axis=2) / np.sqrt(n_reps)
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        bf_plot = [0, 10, 20, 50, 100]
        for k, bf_idx, actual_bf in _once(noisy_bf, bf_plot):
            style = '--' if actual_bf == 0 else '-'
            c = 'k' if actual_bf == 0 else colors[k]
            lbl = '0 Hz (carrier)' if actual_bf == 0 else f'{actual_bf:.0f} Hz'
            ax0.errorbar(noisy_E, mean_delta[bf_idx, :], yerr=sem_delta[bf_idx, :],
                         fmt=style + 'o', color=c, lw=1.2, markersize=3, capsize=2, label=lbl)
            _mark_zoom(ax0, noisy_E, mean_delta[bf_idx, :], noisy_zoom)
        ax0.axhline(0, color='k', lw=0.5, ls=':')
        ax0.set_xlabel('E-field (V/m)')
        ax0.set_ylabel('$\\Delta$ Firing rate (Hz)')
        ax0.set_title(f'With noise (n={n_reps}/pt) — {pop}')
        ax0.legend(fontsize=6, title='Beat freq', loc='upper left')
        ax0.grid(True, alpha=0.3)
        _field_axis(ax0, noisy_E)
        nonzero_E = noisy_E > 0.05
        groups = []
        group_labels = []
        for i, b in enumerate(noisy_bf):
            groups.append(delta_noisy[i, nonzero_E, :].ravel())
            group_labels.append(b)
        if len(groups) < 2:              # one beat: no ANOVA across beats (2026-10-26); note clear of the legend
            ax0.text(0.02, 0.02, f'One beat ({noisy_bf[0]:g} Hz): no ANOVA across beats', transform=ax0.transAxes,
                     fontsize=6, va='bottom', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            p_anova = 1.0
        else:
            f_stat, p_anova = stats.f_oneway(*groups)
            n_obs = sum(len(g) for g in groups)
            sig_str = f'F({len(groups)-1},{n_obs-len(groups)})={f_stat:.2f}'
            if p_anova < 0.001:
                sig_str += ', p<0.001'
            elif p_anova < 0.05:
                sig_str += f', p={p_anova:.3f}'
            else:
                sig_str += f', p={p_anova:.2f} (n.s.)'
            ax0.text(0.02, 0.98, f'ANOVA: {sig_str}', transform=ax0.transAxes, fontsize=6, va='top', ha='left',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        if p_anova < 0.05:
            carrier_group = groups[0]
            posthoc_lines = []
            n_comparisons = len(groups) - 1
            for i in range(1, len(groups)):
                t_stat, p_val = stats.ttest_ind(carrier_group, groups[i])
                p_corrected = min(p_val * n_comparisons, 1.0)
                marker = ''
                if p_corrected < 0.001:
                    marker = '***'
                elif p_corrected < 0.01:
                    marker = '**'
                elif p_corrected < 0.05:
                    marker = '*'
                if marker:
                    posthoc_lines.append(f'{group_labels[i]:.0f} Hz vs 0 Hz: {marker} (p={p_corrected:.3f})')
            if posthoc_lines:
                posthoc_text = 'Post-hoc (Bonf.):\n' + '\n'.join(posthoc_lines)
            else:
                posthoc_text = 'Post-hoc: no pairwise\ndifferences (Bonf.)'
            ax0.text(0.02, 0.82, posthoc_text, transform=ax0.transAxes, fontsize=5, va='top', ha='left',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax1 = axes[1]
    colors_det = plt.cm.tab10(np.linspace(0, 1, 10))
    bf_targets_det = [5, 10, 20, 50, 100]
    for k, bf_idx, actual_bf in _once(bf, bf_targets_det):
        if actual_bf == 0:
            continue
        ax1.plot(E_fields, rate_change[bf_idx, :], '-o', color=colors_det[k], lw=1.5, markersize=4,
                 label=f'{actual_bf:.0f} Hz')
        _mark_zoom(ax1, E_fields, rate_change[bf_idx, :], data_bl['is_zoom'])
    if np.any(bf == 0):                               # the carrier line only if 0 Hz was run (2026-10-26)
        bf_idx0 = np.argmin(np.abs(bf - 0.0))
        ax1.plot(E_fields, rate_change[bf_idx0, :], 'k--s', lw=1.5, markersize=4, label='0 Hz (carrier)')
    ax1.axhline(0, color='k', lw=0.5, ls=':')
    ax1.set_yscale('symlog', linthresh=linthresh)
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_ylabel('$\\Delta$ Firing rate (Hz, symlog)')
    ax1.set_title(f'Deterministic (0–{E_fields.max():g} V/m) — {_pt(pop, data_bl)}', fontsize=9)
    ax1.legend(fontsize=6, title='Beat freq')
    ax1.grid(True, alpha=0.3)
    _field_axis(ax1, E_fields)
    ax2 = axes[2]
    E_target = 500.0
    E_idx = np.argmin(np.abs(E_fields - E_target))
    delta_at_E = rate_change[:, E_idx]
    bar_width = np.min(np.diff(bf[bf > 0])) * 0.7 if np.sum(bf > 0) > 1 else 8
    bar_colors = ['#e74c3c' if d < 0 else '#2980b9' for d in delta_at_E]
    ax2.bar(bf, delta_at_E, width=bar_width, color=bar_colors, edgecolor='k', alpha=0.8)
    ax2.axhline(0, color='k', lw=0.5)
    ax2.set_xlabel('Beat frequency (Hz)')
    ax2.set_ylabel('$\\Delta$ Firing rate (Hz)')
    ax2.set_title(f'Rate change at {E_fields[E_idx]:.0f} V/m')
    ax2.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    _savefig(fig, f'fig11_rate_change_curves_{pop}', figdir)


def generate_all_figures(sp, NR, dt, par_file, baseline_file, noisy_file, i_inject, burn_state, figdir):
    """All figures into figdir (as plotting.generate_all_figures; 2026-10-27: no perpendicular grid, so no
    figures 5 and 8)."""
    print("Generating figures...")
    ct = np.array([int(x) for x in sp['raw']['cell_type']])
    cells = first_cells(ct)
    fig1_morphology(sp, figdir)
    fig2_ti_principle(figdir)
    E3 = [100.0, 300.0, 600.0]
    t, v, spk = NR.traces(sp, dt, 0.2, E3, 1020.0, 'parallel', cells, settle_s=0.1)
    fig3_voltage_traces((t, v, spk, cells), E3, figdir)
    data_par = pop_data(par_file)
    for pop in POPS:
        fig4_rate_heatmap(data_par[pop], pop, figdir)
        fig6_threshold_curves(data_par[pop], pop, figdir)
        fig7_phase_locking(data_par[pop], pop, figdir)
    if baseline_file is not None:
        E9 = [0.0, 100.0, 400.0]
        t, v, spk = NR.traces(sp, dt, 0.5, E9, 1020.0, 'parallel', cells, i_rs=i_inject, start=burn_state)
        fig9_baseline_voltage_traces((t, v, spk, cells), E9, i_inject, 0.5, figdir)
        data_bl = pop_data(baseline_file)
        noisy = None
        if noisy_file is not None:
            with np.load(noisy_file, allow_pickle=False) as nd:
                n_rates, n_bf, n_E, n_ct = nd['rates'], nd['beat_freqs'], nd['E_fields'], nd['cell_type']
                n_zoom = nd['is_zoom'] if 'is_zoom' in nd.files else np.zeros(len(n_E), dtype=bool)
        for p, pop in enumerate(POPS):
            rate_change, baseline_rate = fig10_rate_change_heatmap(data_bl[pop], pop, figdir)
            if noisy_file is not None:
                noisy = (n_rates[..., n_ct == p].mean(axis=3), n_bf, n_E, n_zoom)
            fig11_rate_change_curves(data_bl[pop], rate_change, baseline_rate, noisy, pop, figdir)
    print("All figures generated.")
