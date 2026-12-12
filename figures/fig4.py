"""Figure 4: why weak-field effects are small (0.2000 nA; A5).

Traces from $FIG4_TRACES/fig4_traces.npz (fig4_rerun_traces.py: the 2026-10-06 runs repeated; rates and current changes
identical to TI_pyramidal/paper2/results_2026_10_06/summary.npz). Drawn as paper2_main.py:
(a) fig3_carrier_oscillations, (b) fig8_current_balance_bars, (c) fig14_calcium_sk_adaptation.
Changes: channel names as in the manuscript; current units (uA cm^-2, mS cm^-2 x mV, positive outward) added.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jstyle as J  # noqa: E402

plt = J.plt
Z = np.load(os.path.join(J.run_dir('FIG4_TRACES', 'the folder written by figures/fig4_rerun_traces.py'),
                         'fig4_traces.npz'))
CHANS = ['NaTa', 'Nap', 'SKv3', 'KPst', 'KTst', 'Im', 'CaHVA', 'CaLVA', 'Ih', 'SK', 'pas']
NAMES = {'NaTa': 'NaT', 'Nap': 'NaP', 'SKv3': 'Kv3.1', 'KPst': 'Kp', 'KTst': 'Kt', 'Im': 'Im', 'CaHVA': 'CaHVA',
         'CaLVA': 'CaLVA', 'Ih': 'Ih', 'SK': 'SK', 'pas': 'Leak'}
CHAN_COLORS = {'NaTa': '#E53935', 'Nap': '#FF7043', 'SKv3': '#1E88E5', 'KPst': '#42A5F5', 'KTst': '#64B5F6',
               'Im': '#7E57C2', 'SK': '#AB47BC', 'CaHVA': '#43A047', 'CaLVA': '#66BB6A', 'Ih': '#FDD835',
               'pas': '#BDBDBD'}
UA = 'µA cm$^{-2}$'


def g(E, b, k):
    return Z['E%g_b%d_%s' % (E, b, k)]


def carrier_amp(V, t_ms, f=1000.0):
    """paper2_main._carrier_amplitude_fft."""
    if len(V) < 20:
        return 0.0
    dt = t_ms[1] - t_ms[0]
    N = len(V)
    fft = np.fft.rfft(V - np.mean(V))
    freqs = np.fft.rfftfreq(N, d=dt * 1e-3)
    return 2.0 * np.abs(fft[int(np.argmin(np.abs(freqs - f)))]) / N


def rate(spikes, discard=0.1, duration=1.0):
    return len(spikes[spikes > discard]) / (duration - discard)


def panel_a(sf):
    sl, sr = sf.subfigures(1, 2)
    axes = np.column_stack([sl.subplots(3, 1, sharex=True), sr.subplots(3, 1, sharex=True)])
    t0, V0s, V0a = g(0, 0, 't'), g(0, 0, 'vsoma'), g(0, 0, 'vais')
    amps = {}
    for row, E in enumerate((1.0, 10.0, 100.0)):
        t, Vs, Va, sp = g(E, 0, 't'), g(E, 0, 'vsoma'), g(E, 0, 'vais'), g(E, 0, 'spikes') * 1e3
        ts, te = 300, 305
        for i in range(len(sp) - 1):
            if sp[i + 1] - sp[i] > 40:
                mid = (sp[i] + sp[i + 1]) / 2
                ts, te = mid - 2.5, mid + 2.5
                break
        m, m0 = (t >= ts) & (t <= te), (t0 >= ts) & (t0 <= te)
        a_s = max(0, carrier_amp(Vs[m], t[m]) - carrier_amp(V0s[m0], t0[m0]))
        a_a = max(0, carrier_amp(Va[m], t[m]) - carrier_amp(V0a[m0], t0[m0]))
        amps[E] = (a_s * 1000, a_a * 1000, ts, te)
        tp = t[m] - t[m][0]
        ax = axes[row, 0]
        ax.plot(tp, Vs[m], '-', color='#1f3fbf', lw=0.9)
        ax.plot(t0[m0] - t0[m0][0], V0s[m0], '--', color=J.blend('k', 0.5), lw=0.8)
        ax.set_title('E = %.0f %s: somatic ripple %.0f µV' % (E, J.VM, a_s * 1000), loc='left')
        ax.grid(True)
        ax = axes[row, 1]
        n = min(m.sum(), m0.sum())
        ax.plot(tp[:n], (Vs[m][:n] - V0s[m0][:n]) * 1000, '-', color='#1f3fbf', lw=0.9, label='Soma')
        ax.plot(tp[:n], (Va[m][:n] - V0a[m0][:n]) * 1000, ls=(0, (3, 1.5)), color=J.blend('r', 0.7), lw=0.9,
                label='AIS')   # dashed, so colour is not the only cue
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title('Change from no field: AIS ripple %.0f µV' % (a_a * 1000), loc='left')
        ax.grid(True)
    sl.legend([plt.Line2D([], [], color='#1f3fbf', lw=0.9), plt.Line2D([], [], color=J.blend('k', 0.5), lw=0.8,
                                                                      ls='--')],
              ['Field on (soma)', 'No field (soma)'], loc='outside upper right', ncol=2, handlelength=1.6)
    sr.legend(*axes[0, 1].get_legend_handles_labels(), loc='outside upper right', ncol=2, handlelength=2.2)
    for ax in axes[2]:
        ax.set_xlabel('Time (ms)')
    for r in range(3):
        axes[r, 0].set_ylabel('V (mV)')
        axes[r, 1].set_ylabel('ΔV (µV)')
    sl.align_ylabels(axes[:, 0])
    sr.align_ylabels(axes[:, 1])
    return amps


def panel_b(sf):
    axes = sf.subplots(1, 3)
    q0 = g(0, 0, 'vsoma') < -40.0
    I0 = {ch: np.mean(g(0, 0, 'I_' + ch)[q0]) for ch in CHANS}
    out = {}
    for ax, E in zip(axes, (1.0, 10.0, 100.0)):
        q = g(E, 0, 'vsoma') < -40.0
        dI = [np.mean(g(E, 0, 'I_' + ch)[q]) - I0[ch] for ch in CHANS]
        out[E] = dict(zip(CHANS, dI))
        x = np.arange(len(CHANS))
        ax.bar(x, dI, color=[CHAN_COLORS[c] for c in CHANS], edgecolor='k', linewidth=0.4)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[c] for c in CHANS], rotation=90)
        ax.set_title('E = %.0f %s, carrier alone' % (E, J.VM), loc='left')
        ax.grid(True, axis='y')
    axes[0].set_ylabel('ΔI (%s)' % UA)
    return out


def panel_c(sf):
    axes = sf.subplots(4, 2, sharex=True)
    rates = {}
    for col, bf in enumerate((0, 20)):
        t = g(100, bf, 't')
        m = (t >= 100) & (t <= 500)
        tp = t[m]
        ax = axes[0, col]
        ax.plot(tp, g(100, bf, 'vsoma')[m], 'k-', lw=0.35)
        if bf > 0:
            env = 100.0 * np.abs(np.cos(np.pi * bf * tp * 1e-3)) / 100.0 * 20 - 80
            ax.plot(tp, env, '-', color=J.blend('r', 0.45), lw=0.8, label='Envelope (scaled)')
            sf.legend(*ax.get_legend_handles_labels(), loc='outside upper right', handlelength=1.6)   # was inside the axes, over a spike
        r = rate(g(100, bf, 'spikes'))
        rates[bf] = r
        ax.set_title('%s, E = 100 %s: %.1f Hz' % ('Carrier alone' if bf == 0 else '%d Hz beat' % bf, J.VM, r),
                     loc='left')
        ax.set_ylim(-85, 45)
        axes[1, col].plot(tp, g(100, bf, 'cai')[m] * 1000, color='#43A047', lw=0.9)
        axes[2, col].plot(tp, g(100, bf, 'skz')[m], color='#AB47BC', lw=0.9)
        axes[3, col].plot(tp, g(100, bf, 'I_SK')[m], color='#AB47BC', lw=0.6)
        axes[3, col].axhline(0, color='k', lw=0.5)
        axes[3, col].set_xlabel('Time (ms)')
        for ax in axes[:, col]:
            ax.grid(True)
    for r, lab in enumerate(('V (mV)', '[Ca$^{2+}$]$_i$ (µM)', 'SK gate z', 'I$_{SK}$ (%s)' % UA)):
        axes[r, 0].set_ylabel(lab)
    sf.align_ylabels(axes[:, 0])
    sf.align_ylabels(axes[:, 1])
    return rates


def main():
    fig = J.new(J.W2, 20.5)
    sa, sb, sc = fig.subfigures(3, 1, height_ratios=[6.9, 4.9, 8.7])
    amps = panel_a(sa)
    J.letter(sa, 'a')
    dI = panel_b(sb)
    J.letter(sb, 'b')
    rates = panel_c(sc)
    J.letter(sc, 'c')
    J.save(fig, 'Figure4')
    print('ripple (soma uV, AIS uV, window ms):', {k: tuple(round(x, 2) for x in v) for k, v in amps.items()})
    print('rates at 100 V/m:', rates)
    print('dI at 100 V/m:', {k: round(v, 4) for k, v in dI[100.0].items()})


if __name__ == '__main__':
    main()
