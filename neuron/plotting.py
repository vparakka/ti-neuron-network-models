# 2026-10-02 model package: copy of plotting_2026_09_24.py using the 2026-10-02 modules; figure 1's density
# panel is computed from the package's densities. Original unchanged.
"""
All paper figures for TI pyramidal cell model.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.collections import LineCollection
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


FIGDIR = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs'), 'figures')   # repo/runs/figures/ unless all_figures(figdir=...)


def _savefig(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, f'{name}.pdf'), bbox_inches='tight', dpi=300)
    fig.savefig(os.path.join(FIGDIR, f'{name}.png'), bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f"  Saved {name}")


def fig1_morphology():
    """Cell morphology schematic with channel density annotations."""
    from morphology import build_morphology
    from conductances import build_conductances

    morph = build_morphology()
    g, E, ca = build_conductances(morph)

    fig, ax = plt.subplots(1, 1, figsize=(6, 8))

    x = morph['x_pos']
    y = morph['y_pos']
    d = morph['diam']
    parent = morph['parent']
    region = morph['region']

    colors = {0: '#e74c3c', 1: '#e67e22', 2: '#27ae60', 3: '#2980b9', 4: '#8e44ad'}
    labels = {0: 'Soma', 1: 'AIS', 2: 'Apical', 3: 'Tuft', 4: 'Basal'}

    for i in range(len(x)):
        p = parent[i]
        color = colors[region[i]]
        if p >= 0:
            ax.plot([x[p], x[i]], [y[p], y[i]], '-', color=color,
                    linewidth=max(1, d[i]*0.8), solid_capstyle='round')
        # Draw compartment as circle
        ax.plot(x[i], y[i], 'o', color=color, markersize=max(3, d[i]*1.5),
                markeredgecolor='k', markeredgewidth=0.3)

    # Annotations
    ax.annotate('Soma', (x[0], y[0]), (x[0]-80, y[0]+30),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate('AIS', (x[2], y[2]), (x[2]-60, y[2]-30),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate('Apical\ntrunk', (x[5], y[5]), (x[5]+30, y[5]+60),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate('Tuft', (x[9], y[9]), (x[9]+30, y[9]-30),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate('Basal', (x[12], y[12]), (x[12]-80, y[12]-20),
                fontsize=8, arrowprops=dict(arrowstyle='->', color='gray'))

    # Ca2+ hot zone
    ax.axvspan(685, 885, alpha=0.15, color='red', label='Ca$^{2+}$ hot zone')

    # Channel density sidebar
    # 2026-10-02: density panel computed from the package's densities (pS/um2 = 10 x mS/cm2)
    def _ps(name, comp):
        return g[name][comp] * 10.0
    im_at = [labels[r] for r in sorted(labels) if np.any(g['Im'][region == r] > 0)]
    ax.text(1050, 0, f"pS/um2: NaTa AIS {_ps('NaTa_t', 2):,.0f}, soma {_ps('NaTa_t', 0):,.0f}\n"
            f"Kv3.1 AIS {_ps('SKv3_1', 2):,.0f}, soma {_ps('SKv3_1', 0):,.0f}\nIh: exp gradient\n"
            f"Ca_HVA/LVA: hot zone\nIm: {', '.join(im_at)}", fontsize=6,
            va='center', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Legend
    for r in sorted(colors.keys()):
        ax.plot([], [], 'o', color=colors[r], label=labels[r], markersize=6)
    ax.legend(loc='lower right', fontsize=7, framealpha=0.8)

    ax.set_xlabel('Position along somatodendritic axis ($\\mu$m)')
    ax.set_ylabel('Lateral position ($\\mu$m)')
    ax.set_title('Layer 5 Pyramidal Cell — 15 Compartments')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    _savefig(fig, 'fig1_morphology')


def fig2_ti_principle():
    """TI principle: carriers, sum, envelope."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True)

    t = np.linspace(0, 0.1, 10000)  # 100 ms
    f1, f2 = 1000, 1020
    E = 1.0

    s1 = (E/2) * np.sin(2*np.pi*f1*t)
    s2 = (E/2) * np.sin(2*np.pi*f2*t)
    s_sum = s1 + s2
    envelope = E * np.abs(np.cos(np.pi*(f2-f1)*t))

    axes[0].plot(t*1000, s1, 'b', lw=0.5, alpha=0.7)
    axes[0].plot(t*1000, s2, 'r', lw=0.5, alpha=0.7)
    axes[0].set_ylabel('E (V/m)')
    axes[0].set_title(f'Carrier signals: {f1} Hz and {f2} Hz')
    axes[0].legend([f'{f1} Hz', f'{f2} Hz'], fontsize=7, loc='upper right')

    axes[1].plot(t*1000, s_sum, 'k', lw=0.3)
    axes[1].plot(t*1000, envelope, 'r--', lw=1.5, label='Envelope')
    axes[1].plot(t*1000, -envelope, 'r--', lw=1.5)
    axes[1].set_ylabel('E (V/m)')
    axes[1].set_title('Superposition')
    axes[1].legend(fontsize=7, loc='upper right')

    # Zoom into envelope
    axes[2].plot(t*1000, envelope, 'r-', lw=2)
    axes[2].set_ylabel('|Envelope| (V/m)')
    axes[2].set_xlabel('Time (ms)')
    axes[2].set_title(f'Beat frequency envelope: {f2-f1} Hz')

    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _savefig(fig, 'fig2_ti_principle')


def fig3_voltage_traces(cell):
    """Example voltage traces at different E-field strengths."""
    from simulator import run_simulation, DT
    from cell import init_state

    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)

    configs = [
        (100.0, 'Subthreshold (100 V/m)'),
        (215.0, 'Near-threshold (215 V/m)'),  # 2026-11-20: was 300 V/m (user request)
        (600.0, 'Suprathreshold (600 V/m)'),
    ]

    for ax, (E, label) in zip(axes, configs):
        state = init_state(cell)
        # Settle
        settle = run_simulation(cell, E_field=0.0, duration=0.1, dt=DT,
                                rec_every=0, state=state)
        # Simulate 200ms
        result = run_simulation(cell, f1=1000.0, f2=1020.0, E_field=E,
                                orientation='parallel', duration=0.2, dt=DT,
                                rec_every=2, state=settle['final_state'])
        ax.plot(result['soma_t'], result['soma_v'], 'k-', lw=0.5)
        ax.set_ylabel('V (mV)')
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        n_spikes = len(result['spike_times'])
        ax.text(0.98, 0.95, f'{n_spikes} spike' + ('' if n_spikes == 1 else 's'), transform=ax.transAxes,  # 2026-11-20: '1 spike'
                ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    axes[-1].set_xlabel('Time (ms)')
    fig.suptitle('Soma voltage — Parallel TI stimulation (1 kHz carrier, 20 Hz beat)', fontsize=11)
    fig.tight_layout()
    _savefig(fig, 'fig3_voltage_traces')


def fig4_rate_heatmap(results_file, title_suffix='Parallel'):
    """Firing rate heatmap (beat_freq x E_field)."""
    from analysis_duration import analyze_grid  # 2026-10-07: TI duration from the .npz
    data = analyze_grid(results_file)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    im = ax.pcolormesh(data['E_fields'], data['beat_freqs'],
                       data['rate_map'], shading='auto', cmap='hot')
    cb = fig.colorbar(im, ax=ax, label='Firing rate (Hz)')
    ax.set_xlabel('E-field (V/m)')
    ax.set_ylabel('Beat frequency (Hz)')
    ax.set_title(f'Firing Rate — {title_suffix} Orientation')

    fignum = 4 if title_suffix == 'Parallel' else 5
    _savefig(fig, f'fig{fignum}_rate_heatmap_{title_suffix.lower()}')
    return data


def fig5_rate_heatmap_perp(results_file):
    """Firing rate heatmap — perpendicular orientation."""
    return fig4_rate_heatmap(results_file, title_suffix='Perpendicular')


def fig6_threshold_curves(data_par, data_perp):
    """E-field threshold vs beat frequency, both orientations overlaid."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    bf = data_par['beat_freqs']

    # Replace inf with NaN for plotting
    th_par = data_par['thresholds'].copy()
    th_perp = data_perp['thresholds'].copy()
    th_par[np.isinf(th_par)] = np.nan
    th_perp[np.isinf(th_perp)] = np.nan

    ax.plot(bf, th_par, 'bo-', lw=2, markersize=6, label='Parallel')
    ax.plot(bf, th_perp, 'rs-', lw=2, markersize=6, label='Perpendicular')

    ax.set_xlabel('Beat frequency (Hz)')
    ax.set_ylabel('Threshold E-field (V/m)')
    ax.set_title('Activation Threshold vs Beat Frequency')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-5, 155)

    _savefig(fig, 'fig6_threshold_curves')


def fig7_phase_locking(data_par):
    """Phase-locking analysis: PLV heatmap + PLV vs E-field curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # PLV heatmap
    plv = data_par['plv_map'].copy()
    # Mask zero beat frequency
    plv[0, :] = np.nan

    im = ax1.pcolormesh(data_par['E_fields'], data_par['beat_freqs'][1:],
                        plv[1:], shading='auto', cmap='viridis', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax1, label='PLV')
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_ylabel('Beat frequency (Hz)')
    ax1.set_title('Phase-Locking Value — Parallel')

    # PLV vs E-field at selected beat frequencies
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    bf_targets = [10, 20, 50, 100]
    for k, bf_t in enumerate(bf_targets):
        bf_idx = np.argmin(np.abs(data_par['beat_freqs'] - bf_t))
        actual_bf = data_par['beat_freqs'][bf_idx]
        if actual_bf == 0:
            continue
        ax2.plot(data_par['E_fields'], plv[bf_idx, :], '-o', color=colors[k],
                 lw=1.5, markersize=3, label=f'{actual_bf:.0f} Hz')
    ax2.set_xlabel('E-field (V/m)')
    ax2.set_ylabel('PLV')
    ax2.set_title('PLV vs E-field')
    ax2.legend(fontsize=8, title='Beat freq')
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    _savefig(fig, 'fig7_phase_locking')


def fig8_orientation_comparison(data_par, data_perp):
    """Orientation comparison: firing rate curves and rate difference."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    bf = data_par['beat_freqs']
    E_fields = data_par['E_fields']

    # Left: firing rate vs E-field for both orientations at 20 Hz beat
    bf_idx = np.argmin(np.abs(bf - 20.0))
    actual_bf = bf[bf_idx]
    ax1.plot(E_fields, data_par['rate_map'][bf_idx, :], 'b-o', lw=2, markersize=3,
             label='Parallel')
    ax1.plot(E_fields, data_perp['rate_map'][bf_idx, :], 'r-s', lw=2, markersize=3,
             label='Perpendicular')
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_ylabel('Firing rate (Hz)')
    ax1.set_title(f'Firing rate vs E-field ({actual_bf:.0f} Hz beat)')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right: rate difference at suprathreshold E-field (600 V/m)
    E_target = 600.0
    E_idx = np.argmin(np.abs(E_fields - E_target))
    rate_par = data_par['rate_map'][:, E_idx]
    rate_perp = data_perp['rate_map'][:, E_idx]
    rate_diff = rate_par - rate_perp

    bar_width = np.min(np.diff(bf[bf > 0])) * 0.7 if np.sum(bf > 0) > 1 else 8
    ax2.bar(bf, rate_diff, width=bar_width, color='steelblue', edgecolor='k', alpha=0.8)
    ax2.set_xlabel('Beat frequency (Hz)')
    ax2.set_ylabel('$\\Delta$ Firing rate (Hz)')
    ax2.set_title(f'Rate difference (parallel $-$ perp) at {E_fields[E_idx]:.0f} V/m')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(0, color='k', lw=0.5)

    fig.tight_layout()
    _savefig(fig, 'fig8_orientation_comparison')


def fig9_baseline_voltage_traces(cell, i_inject=1.740, start_state=None):
    """Voltage traces with baseline current: no TI, low TI, high TI.

    start_state: optional burned-in state (from burnin.burn_in);
        if given, each panel starts from it instead of a 0.5 s settle.
    """
    from simulator import run_simulation, DT
    from cell import init_state

    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)

    configs = [
        (0.0, f'Baseline only ({i_inject:.3f} nA, no TI)'),
        (100.0, f'Baseline + 100 V/m TI'),
        (400.0, f'Baseline + 400 V/m TI'),
    ]

    for ax, (E, label) in zip(axes, configs):
        if start_state is not None:
            # 2026-10-01: start from a burned-in state (settled into indefinite firing at i_inject)
            state = start_state.copy()
        else:
            state = init_state(cell)
            # Settle 500ms with baseline current (no field)
            settle = run_simulation(cell, E_field=0.0, duration=0.5, dt=DT,
                                    rec_every=0, state=state,
                                    i_inject=i_inject, inject_comp=0)
            state = settle['final_state']
        # Simulate 500ms
        result = run_simulation(cell, f1=1000.0, f2=1020.0, E_field=E,
                                orientation='parallel', duration=0.5, dt=DT,
                                rec_every=2, state=state,
                                i_inject=i_inject, inject_comp=0)
        ax.plot(result['soma_t'], result['soma_v'], 'k-', lw=0.5)
        ax.set_ylabel('V (mV)')
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        n_spikes = len(result['spike_times'])
        rate = n_spikes / 0.5
        ax.text(0.98, 0.95, f'{rate:.0f} Hz', transform=ax.transAxes,
                ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    axes[-1].set_xlabel('Time (ms)')
    fig.suptitle('Baseline current + TI stimulation (20 Hz beat, parallel)', fontsize=11)
    fig.tight_layout()
    _savefig(fig, 'fig9_baseline_traces')


def _get_baseline_rate(i_inject=1.740):
    """Compute true baseline firing rate with current only, no TI field."""
    from cell import build_cell, init_state
    from simulator import run_simulation, DT
    from analysis import compute_firing_rate

    cell = build_cell()
    state = init_state(cell)
    settle = run_simulation(cell, E_field=0.0, duration=0.5, dt=DT,
                            rec_every=0, state=state,
                            i_inject=i_inject, inject_comp=0)
    result = run_simulation(cell, E_field=0.0, duration=1.0, dt=DT,
                            rec_every=0, state=settle['final_state'],
                            i_inject=i_inject, inject_comp=0)
    return compute_firing_rate(result['spike_times'], duration=1.0)


def fig10_rate_change_heatmap(baseline_file, nofield_file):
    """Three heatmaps: ultra-low (0-2 V/m), low (0-10 V/m), full range."""
    from analysis_duration import analyze_grid  # 2026-10-07: TI duration from the .npz

    data_bl = analyze_grid(baseline_file)

    # Use E=0 column as true baseline (now included in grid)
    E_fields = data_bl['E_fields']
    e0_idx = np.argmin(np.abs(E_fields))
    baseline_rate_scalar = np.mean(data_bl['rate_map'][:, e0_idx])
    print(f"  Baseline rate (E=0, current only): {baseline_rate_scalar:.1f} Hz")

    rate_change = data_bl['rate_map'] - baseline_rate_scalar

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16, 5),
                                         gridspec_kw={'width_ratios': [1, 1, 1.2]})

    # Left: ultra-low field (0-2 V/m)
    ul_mask = E_fields <= 2.05
    ul_E = E_fields[ul_mask]
    ul_rc = rate_change[:, ul_mask]
    vmax_ul = max(abs(np.nanmin(ul_rc)), abs(np.nanmax(ul_rc)), 1.0)
    im0 = ax0.pcolormesh(ul_E, data_bl['beat_freqs'], ul_rc,
                         shading='auto', cmap='RdBu_r',
                         vmin=-vmax_ul, vmax=vmax_ul)
    fig.colorbar(im0, ax=ax0, label='$\\Delta$ Rate (Hz)')
    ax0.set_xlabel('E-field (V/m)')
    ax0.set_ylabel('Beat frequency (Hz)')
    ax0.set_title('Ultra-low field (0\u20132 V/m)')

    # Middle: low field (0-10 V/m)
    low_mask = E_fields <= 10.5
    low_E = E_fields[low_mask]
    low_rc = rate_change[:, low_mask]
    vmax_low = max(abs(np.nanmin(low_rc)), abs(np.nanmax(low_rc)), 1.0)
    im1 = ax1.pcolormesh(low_E, data_bl['beat_freqs'], low_rc,
                         shading='auto', cmap='RdBu_r',
                         vmin=-vmax_low, vmax=vmax_low)
    fig.colorbar(im1, ax=ax1, label='$\\Delta$ Rate (Hz)')
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_ylabel('Beat frequency (Hz)')
    ax1.set_title('Low-field regime (0\u201310 V/m)')

    # Right: full range
    vmax_full = max(abs(np.nanmin(rate_change)), abs(np.nanmax(rate_change)), 1.0)
    im2 = ax2.pcolormesh(E_fields, data_bl['beat_freqs'], rate_change,
                         shading='auto', cmap='RdBu_r',
                         vmin=-vmax_full, vmax=vmax_full)
    fig.colorbar(im2, ax=ax2, label='$\\Delta$ Rate (Hz)')
    ax2.set_xlabel('E-field (V/m)')
    ax2.set_ylabel('Beat frequency (Hz)')
    ax2.set_title('Full range (0\u2013800 V/m)')

    fig.suptitle('Firing rate change from baseline (current + TI, parallel)',
                 fontsize=11)
    fig.tight_layout()
    _savefig(fig, 'fig10_rate_change_heatmap')
    return data_bl, rate_change, baseline_rate_scalar


def fig11_rate_change_curves(data_bl, rate_change, baseline_rate,
                             noisy_file=None, linthresh=1e-3):
    """3-panel: noisy ultra-low with SEM + deterministic low + high-field bar.

    linthresh: middle-panel symlog y-axis is linear for |y| < linthresh (Hz).
    """
    from scipy import stats

    n_panels = 3 if noisy_file is not None else 2
    fig, axes = plt.subplots(1, n_panels,
                             figsize=(5 * n_panels, 4.5))
    if n_panels == 2:
        axes = [None, axes[0], axes[1]]  # pad for consistent indexing

    E_fields = data_bl['E_fields']
    bf = data_bl['beat_freqs']

    # --- Panel 0: noisy ultra-low field with SEM ---
    if noisy_file is not None:
        ax0 = axes[0]
        nd = np.load(noisy_file, allow_pickle=True)
        noisy_rates = nd['rates']          # (n_beat, n_field, n_reps)
        noisy_bf = nd['beat_freqs']
        noisy_E = nd['E_fields']
        n_reps = noisy_rates.shape[2]

        # Baseline rate: mean across reps at E=0
        e0_idx = np.argmin(np.abs(noisy_E))
        baseline_noisy = np.mean(noisy_rates[:, e0_idx, :])

        # Delta rates
        delta_noisy = noisy_rates - baseline_noisy
        mean_delta = np.mean(delta_noisy, axis=2)  # (n_beat, n_field)
        sem_delta = np.std(delta_noisy, axis=2) / np.sqrt(n_reps)

        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        bf_plot = [0, 10, 20, 50, 100]
        for k, bf_t in enumerate(bf_plot):
            bf_idx = np.argmin(np.abs(noisy_bf - bf_t))
            actual_bf = noisy_bf[bf_idx]
            style = '--' if actual_bf == 0 else '-'
            c = 'k' if actual_bf == 0 else colors[k]
            lbl = '0 Hz (carrier)' if actual_bf == 0 else f'{actual_bf:.0f} Hz'
            ax0.errorbar(noisy_E, mean_delta[bf_idx, :],
                         yerr=sem_delta[bf_idx, :],
                         fmt=style + 'o', color=c, lw=1.2, markersize=3,
                         capsize=2, label=lbl)

        ax0.axhline(0, color='k', lw=0.5, ls=':')
        ax0.set_xlabel('E-field (V/m)')
        ax0.set_ylabel('$\\Delta$ Firing rate (Hz)')
        ax0.set_title(f'Ultra-low field (n={n_reps}/pt)')
        ax0.legend(fontsize=6, title='Beat freq', loc='upper left')
        ax0.grid(True, alpha=0.3)

        # --- ANOVA: effect of beat frequency on rate at each E-field ---
        # Pool across E-fields > 0 for power
        nonzero_E = noisy_E > 0.05
        # Collect per-beat-freq delta rates pooled across nonzero E-fields
        groups = []
        group_labels = []
        for i, b in enumerate(noisy_bf):
            vals = delta_noisy[i, nonzero_E, :].ravel()
            groups.append(vals)
            group_labels.append(b)

        # One-way ANOVA
        f_stat, p_anova = stats.f_oneway(*groups)

        # Annotate ANOVA result
        # 2026-10-02: within-groups df is N - k (was len(groups[0]) - 1)
        n_obs = sum(len(g) for g in groups)
        sig_str = f'F({len(groups)-1},{n_obs-len(groups)})={f_stat:.2f}'
        if p_anova < 0.001:
            sig_str += ', p<0.001'
        elif p_anova < 0.05:
            sig_str += f', p={p_anova:.3f}'
        else:
            sig_str += f', p={p_anova:.2f} (n.s.)'
        ax0.text(0.02, 0.98, f'ANOVA: {sig_str}',
                 transform=ax0.transAxes, fontsize=6,
                 va='top', ha='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Post-hoc: if significant, compare each beat freq to 0 Hz
        if p_anova < 0.05:
            carrier_group = groups[0]  # 0 Hz
            posthoc_lines = []
            n_comparisons = len(groups) - 1
            for i in range(1, len(groups)):
                t_stat, p_val = stats.ttest_ind(carrier_group, groups[i])
                p_corrected = min(p_val * n_comparisons, 1.0)  # Bonferroni
                marker = ''
                if p_corrected < 0.001:
                    marker = '***'
                elif p_corrected < 0.01:
                    marker = '**'
                elif p_corrected < 0.05:
                    marker = '*'
                if marker:
                    posthoc_lines.append(
                        f'{group_labels[i]:.0f} Hz vs 0 Hz: {marker} '
                        f'(p={p_corrected:.3f})')
            if posthoc_lines:
                posthoc_text = 'Post-hoc (Bonf.):\n' + '\n'.join(posthoc_lines)
            else:
                posthoc_text = 'Post-hoc: no pairwise\ndifferences (Bonf.)'
            ax0.text(0.02, 0.82, posthoc_text,
                     transform=ax0.transAxes, fontsize=5,
                     va='top', ha='left',
                     bbox=dict(boxstyle='round', facecolor='lightyellow',
                               alpha=0.8))

    # --- Panel 1: deterministic 0-10 V/m ---
    ax1 = axes[1] if noisy_file is not None else axes[1]
    colors_det = plt.cm.tab10(np.linspace(0, 1, 10))
    bf_targets_det = [5, 10, 20, 50, 100]
    low_mask = E_fields <= 10.5
    for k, bf_t in enumerate(bf_targets_det):
        bf_idx = np.argmin(np.abs(bf - bf_t))
        actual_bf = bf[bf_idx]
        if actual_bf == 0:
            continue
        ax1.plot(E_fields[low_mask], rate_change[bf_idx, low_mask], '-o',
                 color=colors_det[k], lw=1.5, markersize=4,
                 label=f'{actual_bf:.0f} Hz')
    bf_idx0 = np.argmin(np.abs(bf - 0.0))
    ax1.plot(E_fields[low_mask], rate_change[bf_idx0, low_mask], 'k--s',
             lw=1.5, markersize=4, label='0 Hz (carrier)')
    ax1.axhline(0, color='k', lw=0.5, ls=':')
    # 2026-10-10: symmetric log y-axis (linear for |y| < linthresh); keeps zeros and sign
    ax1.set_yscale('symlog', linthresh=linthresh)
    ax1.set_xlabel('E-field (V/m)')
    ax1.set_ylabel('$\\Delta$ Firing rate (Hz, symlog)')
    ax1.set_title(f'Deterministic (0\u201310 V/m)')
    ax1.legend(fontsize=6, title='Beat freq')
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: rate change at 500 V/m ---
    ax2 = axes[2] if noisy_file is not None else axes[2]
    E_target = 500.0
    E_idx = np.argmin(np.abs(E_fields - E_target))
    delta_at_E = rate_change[:, E_idx]

    bar_width = np.min(np.diff(bf[bf > 0])) * 0.7 if np.sum(bf > 0) > 1 else 8
    bar_colors = ['#e74c3c' if d < 0 else '#2980b9' for d in delta_at_E]
    ax2.bar(bf, delta_at_E, width=bar_width, color=bar_colors, edgecolor='k',
            alpha=0.8)
    ax2.axhline(0, color='k', lw=0.5)
    ax2.set_xlabel('Beat frequency (Hz)')
    ax2.set_ylabel('$\\Delta$ Firing rate (Hz)')
    ax2.set_title(f'Rate change at {E_fields[E_idx]:.0f} V/m')
    ax2.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    _savefig(fig, 'fig11_rate_change_curves')


def generate_all_figures(cell, par_file, perp_file, baseline_file=None,
                         noisy_file=None, i_inject=1.740, start_state=None, figdir=None):
    """Generate all figures.

    2026-10-02: i_inject and start_state are passed to figure 9, so it is drawn once,
    with the run's current and burned-in state (defaults: 1.740 nA and a 0.5 s settle,
    as before); figdir, if given, replaces FIGDIR as the folder of every figure.
    """
    global FIGDIR
    if figdir is not None:
        FIGDIR = figdir
    print("Generating figures...")
    fig1_morphology()
    fig2_ti_principle()
    fig3_voltage_traces(cell)
    data_par = fig4_rate_heatmap(par_file, 'Parallel')
    data_perp = fig5_rate_heatmap_perp(perp_file)
    fig6_threshold_curves(data_par, data_perp)
    fig7_phase_locking(data_par)
    fig8_orientation_comparison(data_par, data_perp)

    if baseline_file is not None:
        fig9_baseline_voltage_traces(cell, i_inject=i_inject, start_state=start_state)
        data_bl, rate_change, baseline_rate = fig10_rate_change_heatmap(
            baseline_file, par_file)
        fig11_rate_change_curves(data_bl, rate_change, baseline_rate,
                                 noisy_file=noisy_file)

    print("All figures generated.")
