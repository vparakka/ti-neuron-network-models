#!/usr/bin/env python3
# 2026-10-06: copy of legacy/paper2_main_v2_2026_09_24.py ported to the 2026-10-02 package (user request of 2026-10-06): Hay Ca
# dynamics (ca_gamma, ca_tau) and i_ext in step(), the package's spike detector (soma, -10 mV, 2 ms refractory;
# was AIS distal, -20 mV), and a burned-in start state (user's choice, 2026-10-06). Original unchanged.
"""
Paper 2: Ion channel mechanisms underlying TI neurostimulation effects.

Runs detailed simulations at 1, 10, 100 V/m with baseline current,
analyzes per-channel dynamics, and generates figures in repo/runs/paper2/.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import sys
import time
import multiprocessing as mp

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'neuron'))   # repo/neuron

import main as MAIN  # sets simulator.DT = MAIN.DT
from cell import build_cell
from burnin import burn_in
from hires_save import save_pdf_png
from paper2_sim import (run_detailed, compute_ionic_currents,
                                   cycle_average, compute_rectification, CHAN_NAMES)
from channels import nernst_ca
from simulator import DT as SIM_DT

# ── Configuration ─────────────────────────────────────────────────────────

F1 = 1000.0                          # carrier frequency (Hz)
I_INJECT = MAIN.I_INJECT             # baseline somatic current (nA): main's (user's choice, 2026-10-06)
E_FIELDS = [0.0, 1.0, 10.0, 100.0]  # field strengths to test (V/m)
BEAT_FREQS = [0, 5, 10, 20, 30]     # beat frequencies (Hz)
DURATION = 1.0                       # recording duration (s)
SETTLE = 0.5                         # settling duration (s)
DT = SIM_DT                          # time step (ms), shared with simulator
REC_EVERY = int(round(0.02 / DT))    # record every N steps (0.02 ms)

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'runs', 'paper2')   # repo/runs/paper2/
FIGDIR = os.path.join(OUTDIR, 'figures')
RESDIR = os.path.join(OUTDIR, 'results')

# Plot style
plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 8, 'figure.dpi': 150,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

# Color scheme
FIELD_COLORS = {0.0: '#888888', 1.0: '#2196F3', 10.0: '#FF9800', 100.0: '#E91E63'}
BEAT_COLORS = {0: '#888888', 5: '#4CAF50', 10: '#2196F3', 20: '#FF9800', 30: '#E91E63'}
CHAN_COLORS = {
    'NaTa': '#E53935', 'Nap': '#FF7043',
    'SKv3': '#1E88E5', 'KPst': '#42A5F5', 'KTst': '#64B5F6',
    'Im': '#7E57C2', 'SK': '#AB47BC',
    'CaHVA': '#43A047', 'CaLVA': '#66BB6A',
    'Ih': '#FDD835', 'pas': '#BDBDBD',
    'Na_total': '#C62828', 'K_total': '#1565C0', 'Ca_total': '#2E7D32',
}


# ── Run simulations ──────────────────────────────────────────────────────

def _run_one(args):
    """Worker for one (E_field, beat_freq) condition."""
    E_field, beat_freq, start_state = args
    cell = build_cell()
    f2 = F1 + beat_freq
    result = run_detailed(cell, F1, f2, E_field,
                          orientation='parallel', duration=DURATION,
                          dt=DT, i_inject=I_INJECT, inject_comp=0,
                          rec_every=REC_EVERY, settle_duration=SETTLE, start_state=start_state)
    # Return minimal data to save memory
    return (E_field, beat_freq, result['spike_times'],
            result['rec'], result['gbar_soma'], result['gbar_ais'],
            result['E_Na'], result['E_K'], result['E_h'], result['E_pas'])


def run_all_simulations():
    """Run all conditions and return results dict."""
    t0 = time.time()
    burn = burn_in(build_cell(), I_INJECT, DT)
    print(f"  Burn-in at {I_INJECT} nA, dt = {DT} ms: settled after {burn['t_burn']:.1f} s "
          f"({burn['rate_late']:.2f} Hz, cycle of {burn['cycle_p']} spike(s)); {time.time()-t0:.1f}s")
    np.savez(os.path.join(RESDIR, 'burnin_state.npz'), state=burn['state'], t_burn=burn['t_burn'],
             rate_late=burn['rate_late'], cycle_p=burn['cycle_p'], i_inject=I_INJECT, dt=DT)
    tasks = []
    for E in E_FIELDS:
        for bf in BEAT_FREQS:
            tasks.append((E, bf, burn['state']))

    print(f"Running {len(tasks)} simulations...")
    t0 = time.time()

    # Use multiprocessing for speed
    n_workers = min(10, len(tasks))
    with mp.Pool(n_workers) as pool:
        raw_results = pool.map(_run_one, tasks)

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s")

    # Organize into dict keyed by (E_field, beat_freq)
    results = {}
    for r in raw_results:
        E_field, beat_freq = r[0], r[1]
        results[(E_field, beat_freq)] = {
            'spike_times': r[2], 'rec': r[3],
            'gbar_soma': r[4], 'gbar_ais': r[5],
            'E_Na': r[6], 'E_K': r[7], 'E_h': r[8], 'E_pas': r[9],
        }
        n_spk = len(r[2])
        rate = n_spk / (DURATION - 0.1) if n_spk > 0 else 0
        print(f"  E={E_field:6.1f} V/m, beat={beat_freq:3d} Hz: "
              f"{n_spk} spikes, {rate:.1f} Hz")

    return results


# ── Analysis helpers ──────────────────────────────────────────────────────

def firing_rate(spike_times, discard=0.1):
    valid = spike_times[spike_times > discard]
    return len(valid) / (DURATION - discard)


def get_envelope(t_ms, E_field, beat_freq):
    """Compute TI envelope at given times."""
    if beat_freq == 0:
        return np.full_like(t_ms, E_field)
    t_s = t_ms * 1e-3
    return E_field * np.abs(np.cos(np.pi * beat_freq * t_s))


# ── Figure generation ─────────────────────────────────────────────────────

def savefig(fig, name):
    dpi, w, h = save_pdf_png(fig, FIGDIR, name, pdf_kw={})  # PDF as before (rcParams); PNG: PowerPoint maximum
    plt.close(fig)
    print(f"  Saved {name} (PNG {w} x {h} px at {dpi} dpi)")


def fig1_pure_hf_traces(results):
    """Figure 1: Pure high-frequency (beat=0) voltage traces at 1, 10, 100 V/m."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

    for ax, E in zip(axes, [0.0, 1.0, 10.0, 100.0]):
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        V_soma = r['rec'][:, 2]
        mask = (t_ms >= 100) & (t_ms <= 600)
        ax.plot(t_ms[mask], V_soma[mask], 'k-', lw=0.5)
        rate = firing_rate(r['spike_times'])
        label = f'E = {E:.0f} V/m' if E > 0 else 'No field'
        ax.set_ylabel('V (mV)')
        ax.set_title(f'{label}  (beat = 0 Hz, carrier only)   Rate: {rate:.1f} Hz',
                      fontsize=10)
        ax.set_ylim(-85, 45)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel('Time (ms)')
    fig.suptitle('Effect of Pure High-Frequency Stimulation (1 kHz carrier, no TI envelope)',
                 fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, 'fig1_pure_hf_traces')


def fig2_rate_comparison(results):
    """Figure 2: Firing rate across beat frequencies at each field strength."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, E in zip(axes, [1.0, 10.0, 100.0]):
        rates = []
        for bf in BEAT_FREQS:
            rates.append(firing_rate(results[(E, bf)]['spike_times']))
        baseline = firing_rate(results[(0.0, 0)]['spike_times'])

        ax.bar(range(len(BEAT_FREQS)), rates, color=[BEAT_COLORS[bf] for bf in BEAT_FREQS],
               edgecolor='k', linewidth=0.5)
        ax.axhline(baseline, color='k', ls='--', lw=1, label=f'Baseline ({baseline:.1f} Hz)')
        ax.set_xticks(range(len(BEAT_FREQS)))
        ax.set_xticklabels([str(bf) for bf in BEAT_FREQS])
        ax.set_xlabel('Beat frequency (Hz)')
        ax.set_ylabel('Firing rate (Hz)')
        ax.set_title(f'E = {E:.0f} V/m')
        ax.legend(fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Firing Rate: TI Beat Frequencies vs Pure Carrier (beat=0 Hz)',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, 'fig2_rate_comparison')


def _carrier_amplitude_fft(V, t_ms, carrier_freq=1000.0):
    """Extract carrier-frequency oscillation amplitude using FFT."""
    if len(V) < 20:
        return 0.0
    dt = t_ms[1] - t_ms[0]  # ms
    fs = 1000.0 / dt  # Hz (sampling rate)
    N = len(V)
    # Detrend with mean removal
    V_dm = V - np.mean(V)
    fft = np.fft.rfft(V_dm)
    freqs = np.fft.rfftfreq(N, d=dt * 1e-3)  # Hz
    # Find bin closest to carrier frequency
    idx = np.argmin(np.abs(freqs - carrier_freq))
    # Amplitude = 2 * |FFT[idx]| / N (factor 2 for single-sided)
    amp = 2.0 * np.abs(fft[idx]) / N
    return amp


def fig3_carrier_oscillations(results):
    """Figure 3: Carrier-frequency membrane oscillations.

    Shows raw voltage in short ISI windows, comparing field-on to no-field.
    The difference isolates the carrier-driven oscillation.
    """
    fig, axes = plt.subplots(3, 2, figsize=(12, 8))

    r0 = results[(0.0, 0)]
    t0_ms = r0['rec'][:, 0]
    V0_soma = r0['rec'][:, 2]
    V0_ais = r0['rec'][:, 20]

    for row, E in enumerate([1.0, 10.0, 100.0]):
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        V_soma = r['rec'][:, 2]
        V_ais = r['rec'][:, 20]

        # Find quiet ISI window (>40ms ISI, take 5ms in the middle)
        spikes_ms = r['spike_times'] * 1e3
        t_start, t_end = 300, 305
        for i in range(len(spikes_ms) - 1):
            isi = spikes_ms[i + 1] - spikes_ms[i]
            if isi > 40:
                mid = (spikes_ms[i] + spikes_ms[i + 1]) / 2
                t_start, t_end = mid - 2.5, mid + 2.5
                break
        mask = (t_ms >= t_start) & (t_ms <= t_end)
        mask0 = (t0_ms >= t_start) & (t0_ms <= t_end)

        # Compute FFT-based carrier amplitude
        amp_soma = _carrier_amplitude_fft(V_soma[mask], t_ms[mask])
        amp_ais = _carrier_amplitude_fft(V_ais[mask], t_ms[mask])
        amp0_soma = _carrier_amplitude_fft(V0_soma[mask0], t0_ms[mask0])
        # Field-driven amplitude ≈ field amplitude - baseline amplitude
        amp_field_soma = max(0, amp_soma - amp0_soma)
        amp_field_ais = max(0, amp_ais - _carrier_amplitude_fft(V0_ais[mask0], t0_ms[mask0]))

        t_plot = t_ms[mask] - t_ms[mask][0]

        # Left: raw voltage traces with and without field
        ax = axes[row, 0]
        ax.plot(t_plot, V_soma[mask], 'b-', lw=1, label=f'E={E:.0f} V/m')
        ax.plot(t0_ms[mask0] - t0_ms[mask0][0], V0_soma[mask0],
                'k--', lw=0.8, alpha=0.5, label='No field')
        ax.set_ylabel('V soma (mV)')
        ax.legend(fontsize=7, loc='upper right')
        ax.set_title(f'E = {E:.0f} V/m  |  Carrier amp (soma): '
                      f'{amp_field_soma*1000:.0f} $\\mu$V', fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Right: difference (field-driven oscillation only)
        ax = axes[row, 1]
        n = min(np.sum(mask), np.sum(mask0))
        V_diff_soma = V_soma[mask][:n] - V0_soma[mask0][:n]
        V_diff_ais = V_ais[mask][:n] - V0_ais[mask0][:n]
        t_diff = t_plot[:n]
        ax.plot(t_diff, V_diff_soma * 1000, 'b-', lw=1, label='Soma')
        ax.plot(t_diff, V_diff_ais * 1000, 'r-', lw=1, alpha=0.7, label='AIS')
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel(r'$\Delta V$ ($\mu$V)')
        ax.set_title(f'Field-driven oscillation  |  AIS: '
                      f'{amp_field_ais*1000:.0f} $\\mu$V', fontsize=10)
        ax.legend(fontsize=7, loc='upper right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    for ax in axes[2]:
        ax.set_xlabel('Time (ms)')

    fig.suptitle('Carrier-Frequency Membrane Voltage Oscillations During Interspike Interval',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig3_carrier_oscillations')


def fig4_sodium_dynamics(results):
    """Figure 4: Sodium channel dynamics at soma during carrier cycles."""
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

    for col, E in enumerate([1.0, 10.0, 100.0]):
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        gbar_soma = r['gbar_soma']
        g, I = compute_ionic_currents(r['rec'], gbar_soma,
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')

        # Find ISI window
        spikes_ms = r['spike_times'] * 1e3
        t0, t1 = 200, 210  # default
        for i in range(len(spikes_ms) - 1):
            isi = spikes_ms[i + 1] - spikes_ms[i]
            if isi > 40:
                mid = (spikes_ms[i] + spikes_ms[i + 1]) / 2
                t0, t1 = mid - 5, mid + 5
                break
        mask = (t_ms >= t0) & (t_ms <= t1)
        t_plot = t_ms[mask] - t_ms[mask][0]

        # Row 0: NaTa_t m gate
        ax = fig.add_subplot(gs[0, col])
        m = r['rec'][:, 2 + 1][mask]  # soma NaTa_m
        ax.plot(t_plot, m, 'r-', lw=1)
        ax.set_title(f'E = {E:.0f} V/m', fontsize=11)
        ax.set_ylabel('NaTa_t m gate')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 1: NaTa_t conductance
        ax = fig.add_subplot(gs[1, col])
        ax.plot(t_plot, g['NaTa'][mask], 'r-', lw=1)
        ax.set_ylabel('g_NaTa (mS/cm$^2$)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 2: Na current (NaTa + Nap)
        ax = fig.add_subplot(gs[2, col])
        ax.plot(t_plot, I['NaTa'][mask], 'r-', lw=1, label='NaTa')
        ax.plot(t_plot, I['Nap'][mask], color='#FF7043', lw=1, label='Nap')
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('I_Na (mS/cm$^2$ * mV)')
        ax.set_xlabel('Time (ms)')
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Sodium Channel Dynamics During Carrier Cycles (Soma, beat=0 Hz)',
                 fontsize=13)
    savefig(fig, 'fig4_sodium_dynamics')


def fig5_potassium_lag(results):
    """Figure 5: K+ channel kinetics lag behind Na+ at carrier frequency."""
    fig = plt.figure(figsize=(14, 7))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.35)

    for col, E in enumerate([1.0, 10.0, 100.0]):
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        gbar_ais = r['gbar_ais']
        g, I = compute_ionic_currents(r['rec'], gbar_ais,
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='ais')

        # Find ISI window at AIS
        spikes_ms = r['spike_times'] * 1e3
        t0, t1 = 200, 210
        for i in range(len(spikes_ms) - 1):
            isi = spikes_ms[i + 1] - spikes_ms[i]
            if isi > 40:
                mid = (spikes_ms[i] + spikes_ms[i + 1]) / 2
                t0, t1 = mid - 5, mid + 5
                break
        mask = (t_ms >= t0) & (t_ms <= t1)
        t_plot = t_ms[mask] - t_ms[mask][0]

        # Row 0: Na vs K conductance at AIS
        ax = fig.add_subplot(gs[0, col])
        g_na = g['NaTa'][mask]
        g_k = g['SKv3'][mask]
        # Normalize for comparison
        if np.max(g_na) > 0:
            ax.plot(t_plot, g_na / np.max(g_na), 'r-', lw=1, label='NaTa (norm)')
        if np.max(g_k) > 0:
            ax.plot(t_plot, g_k / np.max(g_k), 'b-', lw=1, label='SKv3 (norm)')
        ax.set_title(f'E = {E:.0f} V/m (AIS)', fontsize=11)
        ax.set_ylabel('Normalized conductance')
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 1: SKv3 m gate
        ax = fig.add_subplot(gs[1, col])
        skv3_m = r['rec'][:, 20 + 5][mask]  # AIS SKv3_m
        ax.plot(t_plot, skv3_m, 'b-', lw=1)
        ax.set_ylabel('SKv3_1 m gate (AIS)')
        ax.set_xlabel('Time (ms)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('K$^+$ Channel Response Lag at Carrier Frequency (AIS, beat=0 Hz)',
                 fontsize=13)
    savefig(fig, 'fig5_potassium_lag')


def fig6_rectification(results):
    """Figure 6: Cycle-averaged (rectified) currents vs field strength."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    for ax, comp, comp_label in zip(axes, ['soma', 'soma', 'ais'],
                                     ['Soma (Na channels)', 'Soma (all)',
                                      'AIS (Na + K)']):
        pass  # placeholder

    # Rewrite: compare cycle-averaged Na current across E-fields
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Top-left: Mean NaTa current (cycle-averaged) over full sim at soma
    ax = axes[0, 0]
    for E in [1.0, 10.0, 100.0]:
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        gbar = r['gbar_soma']
        g, I = compute_ionic_currents(r['rec'], gbar,
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        tc, I_avg = cycle_average(t_ms, I['Na_total'], F1)
        # Subtract baseline
        r0 = results[(0.0, 0)]
        g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                         r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                         comp='soma')
        tc0, I0_avg = cycle_average(r0['rec'][:, 0], I0['Na_total'], F1)
        # Use same length
        n = min(len(tc), len(tc0))
        ax.plot(tc[:n], I_avg[:n] - I0_avg[:n],
                color=FIELD_COLORS[E], lw=1, label=f'{E:.0f} V/m')
    ax.axhline(0, color='k', ls='-', lw=0.5)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel(r'$\Delta$ I$_\mathrm{Na}$ (cycle-avg)')
    ax.set_title('Cycle-averaged Na$^+$ current change (Soma)')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Top-right: Same for AIS
    ax = axes[0, 1]
    for E in [1.0, 10.0, 100.0]:
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        gbar = r['gbar_ais']
        g, I = compute_ionic_currents(r['rec'], gbar,
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='ais')
        tc, I_avg = cycle_average(t_ms, I['Na_total'], F1)
        r0 = results[(0.0, 0)]
        g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_ais'],
                                         r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                         comp='ais')
        tc0, I0_avg = cycle_average(r0['rec'][:, 0], I0['Na_total'], F1)
        n = min(len(tc), len(tc0))
        ax.plot(tc[:n], I_avg[:n] - I0_avg[:n],
                color=FIELD_COLORS[E], lw=1, label=f'{E:.0f} V/m')
    ax.axhline(0, color='k', ls='-', lw=0.5)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel(r'$\Delta$ I$_\mathrm{Na}$ (cycle-avg)')
    ax.set_title('Cycle-averaged Na$^+$ current change (AIS)')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Bottom-left: Mean K current at soma
    ax = axes[1, 0]
    for E in [1.0, 10.0, 100.0]:
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        tc, I_avg = cycle_average(t_ms, I['K_total'], F1)
        r0 = results[(0.0, 0)]
        g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                         r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                         comp='soma')
        tc0, I0_avg = cycle_average(r0['rec'][:, 0], I0['K_total'], F1)
        n = min(len(tc), len(tc0))
        ax.plot(tc[:n], I_avg[:n] - I0_avg[:n],
                color=FIELD_COLORS[E], lw=1, label=f'{E:.0f} V/m')
    ax.axhline(0, color='k', ls='-', lw=0.5)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel(r'$\Delta$ I$_\mathrm{K}$ (cycle-avg)')
    ax.set_title('Cycle-averaged K$^+$ current change (Soma)')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Bottom-right: Net current change (Na + K + all)
    ax = axes[1, 1]
    for E in [1.0, 10.0, 100.0]:
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        I_total = sum(I[ch] for ch in CHAN_NAMES)
        tc, I_avg = cycle_average(t_ms, I_total, F1)
        r0 = results[(0.0, 0)]
        g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                         r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                         comp='soma')
        I0_total = sum(I0[ch] for ch in CHAN_NAMES)
        tc0, I0_avg = cycle_average(r0['rec'][:, 0], I0_total, F1)
        n = min(len(tc), len(tc0))
        ax.plot(tc[:n], I_avg[:n] - I0_avg[:n],
                color=FIELD_COLORS[E], lw=1, label=f'{E:.0f} V/m')
    ax.axhline(0, color='k', ls='-', lw=0.5)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel(r'$\Delta$ I$_\mathrm{total}$ (cycle-avg)')
    ax.set_title('Cycle-averaged total ionic current change (Soma)')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.suptitle('Carrier-Frequency Rectification: Cycle-Averaged Current Changes (beat=0 Hz)',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig6_rectification')


def fig7_beat_envelope_modulation(results):
    """Figure 7: How the beat envelope modulates rectified Na current at 100 V/m."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 9))

    for col, bf in enumerate([0, 20]):
        r = results[(100.0, bf)]
        t_ms = r['rec'][:, 0]

        # Voltage trace
        ax = axes[0, col]
        V_soma = r['rec'][:, 2]
        mask = (t_ms >= 100) & (t_ms <= 400)
        ax.plot(t_ms[mask], V_soma[mask], 'k-', lw=0.3)
        if bf > 0:
            env = get_envelope(t_ms[mask], 100.0, bf)
            ax2 = ax.twinx()
            ax2.plot(t_ms[mask], env, 'r-', lw=1, alpha=0.5)
            ax2.set_ylabel('Envelope (V/m)', color='r', fontsize=9)
        ax.set_ylabel('V soma (mV)')
        ax.set_title(f'Beat = {bf} Hz, E = 100 V/m', fontsize=11)
        ax.spines['top'].set_visible(False)

        # Cycle-averaged Na current
        ax = axes[1, col]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        tc, I_na_avg = cycle_average(t_ms, I['Na_total'], F1)
        mask_c = (tc >= 100) & (tc <= 400)
        ax.plot(tc[mask_c], I_na_avg[mask_c], 'r-', lw=1)
        if bf > 0:
            env_c = get_envelope(tc[mask_c], 1.0, bf)  # normalized
            ax2 = ax.twinx()
            ax2.plot(tc[mask_c], env_c, 'b--', lw=1, alpha=0.5)
            ax2.set_ylabel('Envelope (norm)', color='b', fontsize=9)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('Cycle-avg I_Na (Soma)')
        ax.spines['top'].set_visible(False)

        # Cycle-averaged K current
        ax = axes[2, col]
        tc, I_k_avg = cycle_average(t_ms, I['K_total'], F1)
        mask_c = (tc >= 100) & (tc <= 400)
        ax.plot(tc[mask_c], I_k_avg[mask_c], 'b-', lw=1)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('Cycle-avg I_K (Soma)')
        ax.set_xlabel('Time (ms)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Beat Envelope Modulation of Rectified Ionic Currents (E = 100 V/m)',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig7_beat_envelope_modulation')


def fig8_current_balance_bars(results):
    """Figure 8: Mean current change by channel at each field strength."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    channels_to_show = ['NaTa', 'Nap', 'SKv3', 'KPst', 'KTst', 'Im',
                         'CaHVA', 'CaLVA', 'Ih', 'SK', 'pas']

    r0 = results[(0.0, 0)]
    g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                     r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                     comp='soma')
    # Baseline time-averaged currents (exclude spikes: use V < -40 mV)
    V0 = r0['rec'][:, 2]
    quiet0 = V0 < -40.0
    I0_means = {ch: np.mean(I0[ch][quiet0]) for ch in channels_to_show}

    for ax, E in zip(axes, [1.0, 10.0, 100.0]):
        r = results[(E, 0)]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        V = r['rec'][:, 2]
        quiet = V < -40.0

        delta_I = []
        colors = []
        for ch in channels_to_show:
            dI = np.mean(I[ch][quiet]) - I0_means[ch] if np.any(quiet) else 0.0
            delta_I.append(dI)
            colors.append(CHAN_COLORS[ch])

        x = np.arange(len(channels_to_show))
        ax.bar(x, delta_I, color=colors, edgecolor='k', linewidth=0.5)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(channels_to_show, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(r'$\Delta$ I (subthreshold mean)')
        ax.set_title(f'E = {E:.0f} V/m, beat = 0 Hz')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Mean Subthreshold Ionic Current Changes by Channel (Soma, carrier only)',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, 'fig8_current_balance_bars')


def fig9_beat_vs_nobeat_currents(results):
    """Figure 9: Compare channel currents with beat=0 vs beat=20 Hz at 100 V/m."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))

    for col, bf in enumerate([0, 20]):
        r = results[(100.0, bf)]
        t_ms = r['rec'][:, 0]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')

        mask = (t_ms >= 200) & (t_ms <= 400)

        # Row 0: Na currents (cycle-averaged)
        ax = axes[0, col]
        tc, I_na = cycle_average(t_ms[mask], I['Na_total'][mask], F1)
        tc2, I_nap = cycle_average(t_ms[mask], I['Nap'][mask], F1)
        ax.plot(tc, I_na, 'r-', lw=1, label='Na total')
        ax.plot(tc2, I_nap, color='#FF7043', lw=1, label='Nap only')
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('Cycle-avg I_Na')
        ax.set_title(f'Beat = {bf} Hz, E = 100 V/m')
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 1: K currents
        ax = axes[1, col]
        for ch, label in [('SKv3', 'SKv3'), ('Im', 'Im'), ('SK', 'SK')]:
            tc_ch, I_ch = cycle_average(t_ms[mask], I[ch][mask], F1)
            ax.plot(tc_ch, I_ch, color=CHAN_COLORS[ch], lw=1, label=label)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('Cycle-avg I_K')
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 2: Ih and Ca
        ax = axes[2, col]
        for ch in ['Ih', 'Ca_total']:
            tc_ch, I_ch = cycle_average(t_ms[mask], I[ch][mask], F1)
            ax.plot(tc_ch, I_ch, color=CHAN_COLORS.get(ch, '#666666'), lw=1, label=ch)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('Cycle-avg I')
        ax.set_xlabel('Time (ms)')
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Per-Channel Cycle-Averaged Currents: Carrier Only vs 20 Hz Beat (Soma, 100 V/m)',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig9_beat_vs_nobeat_currents')


def fig10_spike_advance(results):
    """Figure 10: Spike timing perturbation at 10 V/m - carrier advances spikes."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Compare no-field vs 10 V/m spike timing
    r0 = results[(0.0, 0)]
    r10 = results[(10.0, 0)]
    t0_ms = r0['rec'][:, 0]
    t10_ms = r10['rec'][:, 0]
    V0 = r0['rec'][:, 2]
    V10 = r10['rec'][:, 2]

    # Find a pair of spikes and show the approach to threshold
    spk0 = r0['spike_times'] * 1e3
    spk10 = r10['spike_times'] * 1e3

    # Find 3rd spike in each (after settling)
    if len(spk0) >= 4 and len(spk10) >= 4:
        # Show around the 3rd spike
        s0 = spk0[2]
        s10 = spk10[2]
        # Window: 20 ms before spike to 5 ms after
        mask0 = (t0_ms >= s0 - 20) & (t0_ms <= s0 + 5)
        mask10 = (t10_ms >= s10 - 20) & (t10_ms <= s10 + 5)

        ax = axes[0]
        # Align to spike time
        ax.plot(t0_ms[mask0] - s0, V0[mask0], 'k-', lw=1, label='No field')
        ax.plot(t10_ms[mask10] - s10, V10[mask10], color=FIELD_COLORS[10.0],
                lw=1, label='10 V/m carrier')
        ax.set_ylabel('V soma (mV)')
        ax.set_title('Spike-aligned voltage traces: carrier perturbation', fontsize=11)
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # ISI histogram comparison
    ax = axes[1]
    for E, color, label in [(0.0, 'k', 'No field'),
                             (10.0, FIELD_COLORS[10.0], '10 V/m carrier')]:
        r = results[(E, 0)]
        spk = r['spike_times']
        valid = spk[spk > 0.1]
        if len(valid) > 2:
            isis = np.diff(valid) * 1e3  # ms
            ax.hist(isis, bins=30, alpha=0.5, color=color, label=label, density=True)
    ax.set_xlabel('ISI (ms)')
    ax.set_ylabel('Density')
    ax.set_title('Interspike interval distribution: carrier shortens ISIs', fontsize=11)
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    savefig(fig, 'fig10_spike_advance')


def fig11_gating_summary(results):
    """Figure 11: Time-averaged gating variable changes across field strengths."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    gates_info = [
        ('NaTa_m', 2 + 1, 'NaTa m (soma)'),
        ('NaTa_h', 2 + 2, 'NaTa h (soma)'),
        ('Nap_m',  2 + 3, 'Nap m (soma)'),
        ('SKv3_m', 2 + 5, 'SKv3 m (soma)'),
        ('Im_m',   2 + 10, 'Im m (soma)'),
        ('Ih_m',   2 + 15, 'Ih m (soma)'),
    ]

    r0 = results[(0.0, 0)]
    V0 = r0['rec'][:, 2]
    quiet0 = V0 < -40.0

    for idx, (name, col_idx, label) in enumerate(gates_info):
        ax = axes[idx // 3, idx % 3]
        g0_val = np.mean(r0['rec'][:, col_idx][quiet0])

        e_vals = [1.0, 10.0, 100.0]
        beat_vals = [0, 10, 20]
        x = np.arange(len(e_vals))
        width = 0.25

        for bi, bf in enumerate(beat_vals):
            deltas = []
            for E in e_vals:
                r = results[(E, bf)]
                V = r['rec'][:, 2]
                quiet = V < -40.0
                if np.any(quiet):
                    val = np.mean(r['rec'][:, col_idx][quiet])
                else:
                    val = np.mean(r['rec'][:, col_idx])
                deltas.append(val - g0_val)
            ax.bar(x + bi * width, deltas, width, label=f'beat={bf} Hz',
                   color=BEAT_COLORS[bf], edgecolor='k', linewidth=0.3)

        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_xticks(x + width)
        ax.set_xticklabels([f'{e:.0f}' for e in e_vals])
        ax.set_xlabel('E-field (V/m)')
        ax.set_ylabel(f'$\\Delta$ {name}')
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Subthreshold Gating Variable Changes: Effect of Field Strength and Beat Frequency',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig11_gating_summary')


def fig12_persistent_na_role(results):
    """Figure 12: Role of persistent Na (Nap_Et2) in subthreshold rectification."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Nap has slower kinetics than NaTa, making it more responsive to
    # cycle-averaged changes in membrane potential

    # Top row: Nap gating at 10 and 100 V/m
    for col, E in enumerate([10.0, 100.0]):
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]

        ax = axes[0, col]
        # Nap m gate at soma
        nap_m = r['rec'][:, 2 + 3]
        # Find ISI
        spikes_ms = r['spike_times'] * 1e3
        t0, t1 = 200, 220
        for i in range(len(spikes_ms) - 1):
            isi = spikes_ms[i + 1] - spikes_ms[i]
            if isi > 40:
                mid = (spikes_ms[i] + spikes_ms[i + 1]) / 2
                t0, t1 = mid - 10, mid + 10
                break
        mask = (t_ms >= t0) & (t_ms <= t1)
        t_plot = t_ms[mask] - t_ms[mask][0]
        ax.plot(t_plot, nap_m[mask], color='#FF7043', lw=1)
        ax.set_title(f'E = {E:.0f} V/m, beat = 0 Hz')
        ax.set_ylabel('Nap m gate (soma)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Bottom row: Nap current contribution vs NaTa
    for col, E in enumerate([10.0, 100.0]):
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        r0 = results[(0.0, 0)]
        g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                         r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                         comp='soma')

        ax = axes[1, col]
        # Time-averaged currents excluding spikes
        V = r['rec'][:, 2]
        V0_arr = r0['rec'][:, 2]
        quiet = V < -40.0
        quiet0 = V0_arr < -40.0

        channels = ['NaTa', 'Nap', 'SKv3', 'Im', 'Ih', 'pas']
        dI = []
        for ch in channels:
            if np.any(quiet) and np.any(quiet0):
                dI.append(np.mean(I[ch][quiet]) - np.mean(I0[ch][quiet0]))
            else:
                dI.append(0.0)

        colors = [CHAN_COLORS[ch] for ch in channels]
        ax.bar(range(len(channels)), dI, color=colors, edgecolor='k', linewidth=0.5)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_xticks(range(len(channels)))
        ax.set_xticklabels(channels, rotation=45, ha='right')
        ax.set_ylabel(r'$\Delta$ I (subthreshold mean)')
        ax.set_title(f'E = {E:.0f} V/m')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Persistent Na$^+$ (Nap) Contribution to Subthreshold Rectification',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig12_persistent_na_role')


def fig14_calcium_sk_adaptation(results):
    """Figure 14: Ca2+ accumulation and SK channel adaptation: beat=0 vs beat=20 at 100 V/m.

    This figure shows the key mechanism: continuous carrier (beat=0) causes sustained
    Ca2+ accumulation and SK activation, limiting firing. TI modulation (beat>0) allows
    periodic Ca clearance during envelope troughs, reducing SK-mediated adaptation.
    """
    fig, axes = plt.subplots(4, 2, figsize=(14, 10), sharex='col')

    for col, bf in enumerate([0, 20]):
        r = results[(100.0, bf)]
        t_ms = r['rec'][:, 0]
        mask = (t_ms >= 100) & (t_ms <= 500)
        t_plot = t_ms[mask]

        # Row 0: Soma voltage
        ax = axes[0, col]
        V = r['rec'][:, 2][mask]
        ax.plot(t_plot, V, 'k-', lw=0.4)
        if bf > 0:
            env = get_envelope(t_plot, 100.0, bf) / 100.0 * 20 - 80
            ax.plot(t_plot, env, 'r-', lw=1, alpha=0.3, label='envelope (scaled)')
        rate = firing_rate(r['spike_times'])
        ax.set_title(f'Beat = {bf} Hz, E = 100 V/m  |  Rate: {rate:.1f} Hz', fontsize=11)
        ax.set_ylabel('V (mV)')
        ax.set_ylim(-85, 45)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 1: Intracellular Ca2+
        ax = axes[1, col]
        Ca = r['rec'][:, 2 + 17][mask]  # soma Ca_i
        ax.plot(t_plot, Ca * 1000, color='#43A047', lw=1)  # convert to uM
        ax.set_ylabel('[Ca$^{2+}$]$_i$ ($\\mu$M)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 2: SK_E2 z gate (Ca-dependent K+ channel)
        ax = axes[2, col]
        SK_z = r['rec'][:, 2 + 16][mask]  # soma SK_z
        ax.plot(t_plot, SK_z, color='#AB47BC', lw=1)
        ax.set_ylabel('SK z gate')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Row 3: SK current
        ax = axes[3, col]
        g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                       r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                       comp='soma')
        ax.plot(t_plot, I['SK'][mask], color='#AB47BC', lw=1)
        ax.axhline(0, color='k', ls='-', lw=0.5)
        ax.set_ylabel('I$_{SK}$')
        ax.set_xlabel('Time (ms)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Ca$^{2+}$-Dependent K$^+$ (SK) Adaptation: Carrier Only vs TI Modulation (100 V/m)',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig14_calcium_sk_adaptation')


def fig15_isi_analysis(results):
    """Figure 15: ISI distributions showing how carrier and TI affect spike timing."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, E in zip(axes, [1.0, 10.0, 100.0]):
        for bf, color, label in [(0, BEAT_COLORS[0], 'beat=0 (carrier)'),
                                  (20, BEAT_COLORS[20], 'beat=20 Hz')]:
            r = results[(E, bf)]
            spk = r['spike_times']
            valid = spk[spk > 0.1]
            if len(valid) > 2:
                isis = np.diff(valid) * 1e3
                ax.hist(isis, bins=np.linspace(0, 150, 30), alpha=0.5,
                         color=color, label=label, density=True)
        # Add baseline
        r0 = results[(0.0, 0)]
        spk0 = r0['spike_times']
        valid0 = spk0[spk0 > 0.1]
        if len(valid0) > 2:
            isis0 = np.diff(valid0) * 1e3
            ax.hist(isis0, bins=np.linspace(0, 150, 30), alpha=0.3,
                     color='k', label='no field', density=True)
        ax.set_xlabel('ISI (ms)')
        ax.set_ylabel('Density')
        ax.set_title(f'E = {E:.0f} V/m')
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Interspike Interval Distributions: Effect of Field Strength and Beat Frequency',
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, 'fig15_isi_analysis')


def fig13_mechanism_summary(results):
    """Figure 13: Summary of mechanisms across field strengths.

    Shows how different E-field regimes engage different mechanisms:
    - 1 V/m: negligible channel changes, timing perturbation only
    - 10 V/m: small Na rectification, timing perturbation dominant
    - 100 V/m: significant Na rectification, beat-envelope modulation begins
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    # Top row: Soma V traces (short windows) at each E-field with beat=0 and beat=20
    for col, E in enumerate([1.0, 10.0, 100.0]):
        ax = axes[0, col]
        for bf, ls, lbl in [(0, '-', 'beat=0'), (20, '--', 'beat=20')]:
            r = results[(E, bf)]
            t_ms = r['rec'][:, 0]
            V = r['rec'][:, 2]
            mask = (t_ms >= 200) & (t_ms <= 400)
            ax.plot(t_ms[mask], V[mask], ls=ls, lw=0.5,
                    color=BEAT_COLORS[bf], label=lbl)
        rate0 = firing_rate(results[(E, 0)]['spike_times'])
        rate20 = firing_rate(results[(E, 20)]['spike_times'])
        ax.set_title(f'E={E:.0f} V/m\nbeat=0: {rate0:.1f} Hz, beat=20: {rate20:.1f} Hz',
                      fontsize=9)
        ax.set_ylabel('V (mV)')
        ax.set_ylim(-85, 45)
        ax.legend(fontsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0, 1].set_xlabel('Time (ms)')

    # Bottom row: Quantitative summary bars (delta rate from baseline, and
    # mean Na current change)
    ax = axes[1, 0]
    baseline_rate = firing_rate(results[(0.0, 0)]['spike_times'])
    for bi, bf in enumerate(BEAT_FREQS):
        rates = [firing_rate(results[(E, bf)]['spike_times']) - baseline_rate
                 for E in [1.0, 10.0, 100.0]]
        x = np.arange(3) + bi * 0.15
        ax.bar(x, rates, 0.14, label=f'beat={bf}',
               color=BEAT_COLORS[bf], edgecolor='k', linewidth=0.3)
    ax.set_xticks(np.arange(3) + 0.3)
    ax.set_xticklabels(['1', '10', '100'])
    ax.set_xlabel('E-field (V/m)')
    ax.set_ylabel(r'$\Delta$ Rate (Hz)')
    ax.set_title('Firing rate change from baseline')
    ax.legend(fontsize=6, ncol=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Mean subthreshold Na current change
    ax = axes[1, 1]
    r0 = results[(0.0, 0)]
    g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                     r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                     comp='soma')
    V0 = r0['rec'][:, 2]
    quiet0 = V0 < -40.0
    I0_na_mean = np.mean(I0['Na_total'][quiet0])

    for bi, bf in enumerate(BEAT_FREQS):
        dI_na = []
        for E in [1.0, 10.0, 100.0]:
            r = results[(E, bf)]
            g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                           r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                           comp='soma')
            V = r['rec'][:, 2]
            quiet = V < -40.0
            dI_na.append(np.mean(I['Na_total'][quiet]) - I0_na_mean if np.any(quiet) else 0)
        x = np.arange(3) + bi * 0.15
        ax.bar(x, dI_na, 0.14, label=f'beat={bf}',
               color=BEAT_COLORS[bf], edgecolor='k', linewidth=0.3)
    ax.set_xticks(np.arange(3) + 0.3)
    ax.set_xticklabels(['1', '10', '100'])
    ax.set_xlabel('E-field (V/m)')
    ax.set_ylabel(r'$\Delta$ I$_\mathrm{Na}$ (subthreshold)')
    ax.set_title('Na$^+$ rectification current')
    ax.legend(fontsize=6, ncol=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Mean subthreshold K current change
    ax = axes[1, 2]
    I0_k_mean = np.mean(I0['K_total'][quiet0])
    for bi, bf in enumerate(BEAT_FREQS):
        dI_k = []
        for E in [1.0, 10.0, 100.0]:
            r = results[(E, bf)]
            g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                           r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                           comp='soma')
            V = r['rec'][:, 2]
            quiet = V < -40.0
            dI_k.append(np.mean(I['K_total'][quiet]) - I0_k_mean if np.any(quiet) else 0)
        x = np.arange(3) + bi * 0.15
        ax.bar(x, dI_k, 0.14, label=f'beat={bf}',
               color=BEAT_COLORS[bf], edgecolor='k', linewidth=0.3)
    ax.set_xticks(np.arange(3) + 0.3)
    ax.set_xticklabels(['1', '10', '100'])
    ax.set_xlabel('E-field (V/m)')
    ax.set_ylabel(r'$\Delta$ I$_\mathrm{K}$ (subthreshold)')
    ax.set_title('K$^+$ current change')
    ax.legend(fontsize=6, ncol=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.suptitle('Mechanism Summary: How TI Modulates Firing Across Field Strength Regimes',
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, 'fig13_mechanism_summary')


def save_summary_data(results):
    """Save quantitative summary data for the paper."""
    summary = {}

    # Firing rates
    for E in E_FIELDS:
        for bf in BEAT_FREQS:
            key = f'rate_E{E}_beat{bf}'
            summary[key] = firing_rate(results[(E, bf)]['spike_times'])

    # Subthreshold mean currents
    r0 = results[(0.0, 0)]
    g0, I0 = compute_ionic_currents(r0['rec'], r0['gbar_soma'],
                                     r0['E_Na'], r0['E_K'], r0['E_h'], r0['E_pas'],
                                     comp='soma')
    V0 = r0['rec'][:, 2]
    quiet0 = V0 < -40.0

    for E in [1.0, 10.0, 100.0]:
        for bf in [0, 20]:
            r = results[(E, bf)]
            g, I = compute_ionic_currents(r['rec'], r['gbar_soma'],
                                           r['E_Na'], r['E_K'], r['E_h'], r['E_pas'],
                                           comp='soma')
            V = r['rec'][:, 2]
            quiet = V < -40.0
            for ch in CHAN_NAMES:
                key = f'dI_{ch}_E{E}_beat{bf}'
                if np.any(quiet) and np.any(quiet0):
                    summary[key] = float(np.mean(I[ch][quiet]) - np.mean(I0[ch][quiet0]))
                else:
                    summary[key] = 0.0

    # Carrier-frequency voltage amplitude at soma and AIS (detrended)
    for E in [1.0, 10.0, 100.0]:
        r = results[(E, 0)]
        t_ms = r['rec'][:, 0]
        V_soma = r['rec'][:, 2]
        V_ais = r['rec'][:, 20]
        # Use a quiet 5 ms window in middle of an ISI
        spikes_ms = r['spike_times'] * 1e3
        t0, t1 = 200, 205
        for i in range(len(spikes_ms) - 1):
            isi = spikes_ms[i + 1] - spikes_ms[i]
            if isi > 40:
                mid = (spikes_ms[i] + spikes_ms[i + 1]) / 2
                t0, t1 = mid - 2.5, mid + 2.5
                break
        mask = (t_ms >= t0) & (t_ms <= t1)
        summary[f'V_amp_soma_E{E}'] = float(_carrier_amplitude_fft(V_soma[mask], t_ms[mask]))
        summary[f'V_amp_ais_E{E}'] = float(_carrier_amplitude_fft(V_ais[mask], t_ms[mask]))

    np.savez(os.path.join(RESDIR, 'summary.npz'), **summary)
    print("  Saved summary data")

    # Print key values
    print("\n=== KEY RESULTS ===")
    baseline = summary['rate_E0.0_beat0']
    print(f"Baseline rate: {baseline:.1f} Hz")
    for E in [1.0, 10.0, 100.0]:
        print(f"\nE = {E:.0f} V/m:")
        print(f"  Carrier-freq V amplitude: soma={summary[f'V_amp_soma_E{E}']*1000:.1f} uV, "
              f"AIS={summary[f'V_amp_ais_E{E}']*1000:.1f} uV")
        for bf in BEAT_FREQS:
            rate = summary[f'rate_E{E}_beat{bf}']
            print(f"  beat={bf:3d} Hz: {rate:.1f} Hz (delta={rate-baseline:+.1f})")
        # Na and K current changes
        for bf in [0, 20]:
            dI_na = summary[f'dI_NaTa_E{E}_beat{bf}'] + summary[f'dI_Nap_E{E}_beat{bf}']
            dI_k = sum(summary[f'dI_{ch}_E{E}_beat{bf}']
                       for ch in ['SKv3', 'KPst', 'KTst', 'Im', 'SK'])
            print(f"  beat={bf:3d}: dI_Na={dI_na:.4f}, dI_K={dI_k:.4f}")

    return summary


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    os.makedirs(FIGDIR)  # exist_ok=False: never reuse a folder
    os.makedirs(RESDIR)

    print("=" * 60)
    print("Paper 2: Ion Channel Mechanisms of TI Neurostimulation")
    print("=" * 60)

    # Run all simulations
    results = run_all_simulations()

    # Generate figures
    print("\nGenerating figures...")
    fig1_pure_hf_traces(results)
    fig2_rate_comparison(results)
    fig3_carrier_oscillations(results)
    fig4_sodium_dynamics(results)
    fig5_potassium_lag(results)
    fig6_rectification(results)
    fig7_beat_envelope_modulation(results)
    fig8_current_balance_bars(results)
    fig9_beat_vs_nobeat_currents(results)
    fig10_spike_advance(results)
    fig11_gating_summary(results)
    fig12_persistent_na_role(results)
    fig13_mechanism_summary(results)
    fig14_calcium_sk_adaptation(results)
    fig15_isi_analysis(results)

    # Save summary data
    print("\nSaving summary data...")
    summary = save_summary_data(results)

    print(f"\nDone! Figures saved to {FIGDIR}/")
