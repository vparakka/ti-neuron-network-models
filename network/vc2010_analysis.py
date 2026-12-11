#!/usr/bin/env python3
"""Figures and numbers of Vierling-Claassen et al. (2010) from the simulations in this folder.

Inputs : results folder of batch.py, output folder of cellprops.py and,
         optionally, a folder of seeded FS-drive runs (batch.py --seeds ... --only
         fs_rs:fs fs_rs_lts:fs).
Outputs: new folder with fig2B_fI, fig3 to fig6 (panels B-F of the paper), fig_morphology
         (cells in their original orientation, TI field axis, grid), fig_wavelet_variants
         (power at drive frequency, zero-padded vs circular), fig_seeds (Figs 3 and 6 over
         noise realizations), summary.json. Run length is read from each run's metadata.

Analysis as in the paper's Methods; choices the paper leaves open are marked ASSUMPTION.
  spike probability: spikes within 10 ms after each light pulse / number of pulses, per cell,
      pulses from 100 ms on; mean and SEM across cells (FS drive: 6 FS; RS drive: 36 RS, as in
      the captions of Figs 3B-6B).
  model LFP: mean voltage at dend[2](0.5) of the 36 RS cells (lightgamma_LFP_DB.hoc), averaged
      over fifteen 1-s blocks (100-15100 ms); every block holds an integer number of cycles,
      so the blocks are aligned to the stimulus.
  spectrogram: complex Morlet wavelet w = A exp(-t^2/2 s^2) exp(2 i pi f0 t), s = m/(2 pi f0),
      m = 7, A = 1/(s sqrt(2 pi)), f0 = 1-88 Hz in 1 Hz steps, power = |x * w|^2.
      ASSUMPTION: mean of the 1-s average removed first; support +-3.5 s; zero-padded 'same'
      convolution; convolution sum times the sample interval (s), so a sinusoid of amplitude a
      gives power ~ a^2/4 (mV^2).
      VARIANT (fig_wavelet_variants, fig_seeds): circular convolution (the 1-s average holds an
      integer number of drive cycles, so it is treated as periodic); no edge attenuation.
  power at drive frequency: mean over the 1 s of the spectrogram row at the drive frequency.
  PSTH: spikes of all 36 RS cells after each pulse of a complete cycle, 2 ms bins, divided by
      the number of cycles (spikes per bin per cycle, summed over RS cells). The last bin of a
      cycle is shorter than 2 ms when the period is not a multiple of 2 ms; it is scaled to 2 ms.

Usage: vc2010_analysis.py RESULTS_DIR CELLPROPS_DIR OUTDIR [SEEDS_DIR]   (OUTDIR must not exist)
"""
import glob
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
FREQS = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80)
T0 = 100.0                     # first 100 ms disregarded (paper)
WAVELET_F = np.arange(1, 89)
DRIVEN_RS = [6 * x + y for x in range(6) for y in range(6) if (x + y) % 2 == 0]   # RS gid = 6 x + y
COL = {'RS': '#2a78d6', 'FS': '#eb6834', 'LTS': '#1baf7a'}
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
FIGS = {3: ('fs_rs', 'fs', 'FS-RS network, FS drive'), 4: ('fs_rs', 'rs', 'FS-RS network, RS drive'),
        5: ('fs_rs_lts', 'rs', 'FS-RS-LTS network, RS drive'), 6: ('fs_rs_lts', 'fs', 'FS-RS-LTS network, FS drive')}
PAPER = {
    'table2': {'RS': dict(rest_mV=-69, Rin_MOhm=157, tau_m_ms=16.35, threshold_nA=0.07),
               'FS': dict(rest_mV=-71, Rin_MOhm=185, tau_m_ms=9.6, threshold_nA=0.11),
               'LTS': dict(rest_mV=-71, Rin_MOhm=275, tau_m_ms=15.4, threshold_nA=0.042)},
    'rates': 'RS 15.7 Hz in disconnected cells and 9.2 Hz in network; FS and LTS < 1 Hz without excitatory input',
    'fig3': 'FS spike probability high through gamma, lower above 48 Hz; power at drive frequency peaks at 32 Hz; '
            'band-pass 24-40 Hz; RS suppression ~15 ms after FS pulses (8-48 Hz)',
    'fig4': 'RS spike probability peaks in the gamma band; power at drive frequency high-pass',
    'fig5': 'RS spike probability falls smoothly with frequency; power peaks at 8 Hz, slight second peak in gamma',
    'fig6': 'band-pass; power peaks at 24 Hz and stays high at 32 Hz; RS suppression ~20 ms',
}
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2,
                     'ytick.labelcolor': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 8.5, 'axes.titlecolor': INK, 'legend.frameon': False,
                     'figure.facecolor': 'white', 'savefig.dpi': 200})


def load(path):
    d = np.load(path)
    meta = json.loads(str(d['meta']))
    return dict(lfp=d['lfp'], spk_t=d['spk_t'], spk_gid=d['spk_gid'], stim_t=d['stim_t'],
                pop=d['pop'].astype(str), meta=meta, dt=meta['dt'], T1=meta['tstop'])


def morlet_power(x, fs, freqs=WAVELET_F, m=7.0, circular=False):
    N = len(x)
    X = np.fft.fft(x) if circular else None
    out = np.empty((len(freqs), N))
    for i, f0 in enumerate(freqs):
        s = m / (2 * np.pi * f0)
        n = int(3.5 * s * fs)
        k = np.arange(-n, n + 1)
        w = np.exp(-(k / fs) ** 2 / (2 * s ** 2)) * np.exp(2j * np.pi * f0 * k / fs) / (s * np.sqrt(2 * np.pi))
        if circular:                     # kernel wrapped onto the period N
            kern = np.zeros(N, complex)
            np.add.at(kern, k % N, w)
            y = np.fft.ifft(X * np.fft.fft(kern))
        else:
            y = fftconvolve(x, w, mode='same')
        out[i] = np.abs(y / fs) ** 2
    return out


def block_average(r):
    dt = r['dt']
    i0, nb, nblk = int(round(T0 / dt)), int(round(1000.0 / dt)), int((r['T1'] - T0) // 1000)
    assert nblk >= 1 and i0 + nblk * nb <= len(r['lfp'])
    return np.mean([r['lfp'][i0 + k * nb: i0 + (k + 1) * nb] for k in range(nblk)], axis=0)


def spike_prob(r, pop):
    stim = r['stim_t'][(r['stim_t'] >= T0) & (r['stim_t'] + 10 <= r['T1'])]
    p = []
    for g in np.where(r['pop'] == pop)[0]:
        st = np.sort(r['spk_t'][r['spk_gid'] == g])
        p.append((np.searchsorted(st, stim + 10) - np.searchsorted(st, stim)).sum() / len(stim))
    p = np.array(p)
    return p, float(p.mean()), float(p.std(ddof=1) / np.sqrt(len(p)))


def psth(r, f, binw=2.0):
    T = 1000.0 / f
    stim = r['stim_t'][(r['stim_t'] >= T0) & (r['stim_t'] + T <= r['T1'])]
    st = np.sort(r['spk_t'][np.isin(r['spk_gid'], np.where(r['pop'] == 'RS')[0])])
    edges = np.append(np.arange(0, T - 1e-9, binw), T)
    counts = np.zeros(len(edges) - 1)
    for s in stim:
        counts += np.histogram(st[np.searchsorted(st, s):np.searchsorted(st, s + T)] - s, edges)[0]
    counts *= binw / np.diff(edges)          # last, shorter bin of a cycle scaled to 2 ms
    return edges, counts / len(stim), len(stim)


def rates(r):
    out = {}
    for p in ('RS', 'FS', 'LTS'):
        g = np.where(r['pop'] == p)[0]
        if len(g):
            n = np.sum(np.isin(r['spk_gid'], g) & (r['spk_t'] >= T0) & (r['spk_t'] < r['T1']))
            out[p] = float(n / len(g) / ((r['T1'] - T0) / 1000))
    return out


def label(ax, s):
    ax.text(-0.12, 1.08, s, transform=ax.transAxes, fontsize=11, fontweight='bold', color=INK, va='bottom')


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, '%s.%s' % (name, ext)), bbox_inches='tight')
    plt.close(fig)


def condition_figure(num, res_dir, out):
    network, drive, title = FIGS[num]
    runs = {f: load(os.path.join(res_dir, '%s_%s_%02dHz.npz' % (network, drive, f))) for f in FREQS}
    pop = 'FS' if drive == 'fs' else 'RS'
    sp = {f: spike_prob(runs[f], pop) for f in FREQS}
    avg = {f: block_average(runs[f]) for f in FREQS}
    fs = 1000.0 / runs[8]['dt']
    spec = {f: morlet_power(avg[f] - avg[f].mean(), fs) for f in FREQS}
    pdrive = {f: float(spec[f][f - 1].mean()) for f in FREQS}
    pcirc = {f: float(morlet_power(avg[f] - avg[f].mean(), fs, [f], circular=True)[0].mean()) for f in FREQS}
    ps = {f: psth(runs[f], f) for f in FREQS}

    fig = plt.figure(figsize=(11, 13.5))
    gs = fig.add_gridspec(6, 5, height_ratios=[1.25, 0.95, 1, 1, 0.9, 0.9], hspace=0.75, wspace=0.38, top=0.94)
    fig.suptitle('Figure %d (replication): %s' % (num, title), x=0.07, y=0.975, ha='left', fontsize=11, color=INK)
    # B: spike probability
    ax = fig.add_subplot(gs[0, 0:2])
    m = [sp[f][1] for f in FREQS]
    e = [sp[f][2] for f in FREQS]
    ax.errorbar(FREQS, m, yerr=e, color=COL[pop], lw=2, marker='o', ms=5, capsize=2.5, elinewidth=1)
    ax.set(xlabel='Drive frequency (Hz)', ylabel='Spike probability per cycle', xticks=FREQS, ylim=(0, None))
    ax.set_title('%s spike probability (mean ± SEM, %d %s cells)' % (pop, len(sp[8][0]), pop), loc='left')
    ax.grid(axis='y', color=GRID, lw=0.6)
    label(ax, 'B')
    # E: power at drive frequency
    ax = fig.add_subplot(gs[0, 2:4])
    ax.plot(FREQS, [pdrive[f] for f in FREQS], color=INK2, lw=2, marker='o', ms=5)
    ax.set(xlabel='Drive frequency (Hz)', ylabel='Power (mV$^2$)', xticks=FREQS, ylim=(0, None))
    ax.set_title('Mean power at drive frequency, 1-s averaged LFP', loc='left')
    ax.grid(axis='y', color=GRID, lw=0.6)
    label(ax, 'E')
    # C: averaged LFP, first 500 ms, 8 / 32 / 56 Hz
    sub = gs[1, :].subgridspec(1, 3, wspace=0.12)
    t = np.arange(len(avg[8])) * runs[8]['dt']
    lo = min(avg[f][t < 500].min() for f in (8, 32, 56))
    hi = max(avg[f][t < 500].max() for f in (8, 32, 56))
    for k, f in enumerate((8, 32, 56)):
        ax = fig.add_subplot(sub[0, k])
        ax.plot(t[t < 500], avg[f][t < 500], color=INK, lw=0.8)
        stim = runs[f]['stim_t'] - T0
        stim = stim[(stim >= 0) & (stim < 500)]
        ax.plot(stim, np.full(len(stim), hi + 0.06 * (hi - lo)), '|', color=COL[pop], ms=5, mew=1)
        ax.set(xlim=(0, 500), ylim=(lo - 0.04 * (hi - lo), hi + 0.12 * (hi - lo)), xlabel='Time (ms)')
        ax.set_title('%d Hz %s drive' % (f, pop), loc='left')
        if k == 0:
            ax.set_ylabel('Model LFP (mV)')
            label(ax, 'C')
        else:
            ax.set_yticklabels([])
    # D: spectrograms
    sub = gs[2:4, :].subgridspec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.08], wspace=0.15, hspace=0.45)
    vmax = max(spec[f].max() for f in FREQS)
    for k, f in enumerate(FREQS):
        ax = fig.add_subplot(sub[k // 5, k % 5])
        im = ax.imshow(spec[f][:, ::40], origin='lower', aspect='auto', cmap=SEQ, vmin=0, vmax=vmax,
                       extent=[0, 1000, WAVELET_F[0] - 0.5, WAVELET_F[-1] + 0.5], interpolation='nearest')
        ax.set_title('%d Hz' % f, loc='left')
        ax.set_yticks([8, 24, 40, 56, 72, 88])
        if k % 5:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('Frequency (Hz)')
        if k < 5:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('Time (ms)')
        if k == 0:
            label(ax, 'D')
    cax = fig.add_subplot(sub[:, 5])
    fig.colorbar(im, cax=cax).set_label('Power (mV$^2$)', color=INK2)
    # F: PSTH of RS cells
    sub = gs[4:6, :].subgridspec(2, 5, wspace=0.15, hspace=0.6)
    ymax = max(ps[f][1].max() for f in FREQS)
    for k, f in enumerate(FREQS):
        ax = fig.add_subplot(sub[k // 5, k % 5])
        edges, h, _ = ps[f]
        ax.bar(edges[:-1], h, width=np.diff(edges), align='edge', color=COL['RS'], edgecolor='white', linewidth=0.3)
        ax.set(xlim=(0, edges[-1]), ylim=(0, ymax * 1.05))
        ax.set_title('%d Hz' % f, loc='left')
        if k % 5:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('RS spikes / 2 ms / cycle')
        if k >= 5:
            ax.set_xlabel('Time after pulse (ms)')
        if k == 0:
            label(ax, 'F')
    save(fig, out, 'fig%d_%s_%s_drive' % (num, network, drive))
    return dict(spike_prob_mean={f: sp[f][1] for f in FREQS}, spike_prob_sem={f: sp[f][2] for f in FREQS},
                spike_prob_driven_RS_only=({f: float(sp[f][0][DRIVEN_RS].mean()) for f in FREQS}
                                           if pop == 'RS' else None),
                power_at_drive_mV2=pdrive, power_peak_Hz=max(pdrive, key=pdrive.get),
                power_at_drive_circular_mV2=pcirc, power_peak_circular_Hz=max(pcirc, key=pcirc.get),
                spike_prob_peak_Hz=max(FREQS, key=lambda f: sp[f][1]),
                rates_Hz={f: rates(runs[f]) for f in FREQS},
                psth_cycles={f: ps[f][2] for f in FREQS}, paper=PAPER['fig%d' % num])


def fi_figure(cp_dir, out):
    d = np.genfromtxt(os.path.join(cp_dir, 'fI.csv'), delimiter=',', names=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for name in ('RS', 'FS', 'LTS'):
        y = d[name + '_Hz']
        ax.plot(d['I_nA'], y, color=COL[name], lw=2, marker='o', ms=2.5, label=name)
        ax.text(d['I_nA'][-1] + 0.008, y[-1], name, color=INK2, va='center', fontsize=8)
    ax.set(xlabel='Injected current (nA)', ylabel='Firing rate (Hz)', xlim=(0, 0.55), ylim=(0, None))
    ax.set_title('Figure 2B bottom (replication): isolated model cells', loc='left')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.legend(loc='upper left')
    save(fig, out, 'fig2B_fI_model_cells')


def morphology_figure(out):
    sys.path.insert(0, HERE)
    import vc2010_net as vc
    from neuron import h
    cells = {'RS': h.Layer2_pyr(), 'FS': h.Layer2_basket(), 'LTS': h.Layer2_som()}
    h.define_shape()
    fig, axs = plt.subplots(1, 4, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    for ax, (name, c) in zip(axs, cells.items()):
        x0, y0 = (c.soma.x3d(0) + c.soma.x3d(1)) / 2, (c.soma.y3d(0) + c.soma.y3d(1)) / 2
        for sec in c.all:
            xs = [sec.x3d(i) - x0 for i in range(sec.n3d())]
            ys = [sec.y3d(i) - y0 for i in range(sec.n3d())]
            ax.plot(xs, ys, color=COL[name], lw=max(0.8, 0.45 * sec.diam), solid_capstyle='butt')
        ax.set_aspect('equal')
        ax.set_title('%s (%s)' % (name, c.hname().split('[')[0]), loc='left')
        ax.set_xlabel('x (µm)')
        ax.grid(color=GRID, lw=0.5)
    axs[0].set_ylabel('y (µm)')
    for ax in axs[:3]:
        xl, yl = ax.get_xlim(), ax.get_ylim()
        w, hgt = xl[1] - xl[0], yl[1] - yl[0]
        ax.annotate('', xy=(xl[1] + 0.12 * w, yl[0] + 0.88 * hgt), xytext=(xl[1] + 0.12 * w, yl[0] + 0.52 * hgt),
                    arrowprops=dict(arrowstyle='->', color=INK, lw=1.2))
        ax.text(xl[1] + 0.17 * w, yl[0] + 0.70 * hgt, 'TI field axis (+y)', rotation=90, ha='left', va='center',
                fontsize=7, color=INK)
        ax.set_xlim(xl[0], xl[1] + 0.26 * w)
        ax.set_ylim(yl)
    ax = axs[3]
    drv = [(x, y) for x in range(6) for y in range(6) if (x + y) % 2 == 0]
    ax.scatter([p[0] for p in drv], [p[1] for p in drv], s=110, facecolors='none', edgecolors=MUTED, lw=1,
               label='RS with RS drive')
    ax.scatter(*zip(*[(x, y) for x in range(6) for y in range(6)]), s=22, color=COL['RS'], label='RS')
    ax.scatter(*zip(*[(x + 0.3, y + 0.3) for x, y in vc.FS_POS]), s=30, marker='s', color=COL['FS'], label='FS')
    ax.scatter(*zip(*[(x + 0.3, y + 0.3) for x, y in vc.LTS_POS]), s=36, marker='^', color=COL['LTS'], label='LTS')
    ax.scatter([vc.FS_X], [vc.FS_Y], s=160, marker='+', color=INK, label='drive weight centre')
    ax.set(xticks=range(6), yticks=range(6), xlabel='grid x index', ylabel='grid y index', xlim=(-0.6, 6.4),
           ylim=(-0.6, 6.6), aspect='equal')
    ax.set_title('Grid indices used for wiring distances', loc='left')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.suptitle('Model cells in their original (ModelDB) orientation; both TI fields are applied along +y, '
                 'the apical axis of the RS cells', x=0.05, ha='left', fontsize=10, color=INK)
    save(fig, out, 'fig_morphology_orientation')


def variant_figure(summary, out):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, num in zip(axs, FIGS):
        s = summary['fig%d' % num]
        ax.plot(FREQS, [s['power_at_drive_mV2'][f] for f in FREQS], color=INK2, lw=2, marker='o', ms=4,
                label='zero-padded (Figs 3-6)')
        ax.plot(FREQS, [s['power_at_drive_circular_mV2'][f] for f in FREQS], color='#6250d6', lw=2, ls='--',
                marker='s', ms=4, label='circular')
        ax.set(xlabel='Drive frequency (Hz)', xticks=FREQS[::2], ylim=(0, None))
        ax.set_title('Fig %d: %s' % (num, FIGS[num][2]), loc='left', fontsize=8)
        ax.grid(axis='y', color=GRID, lw=0.6)
    axs[0].set_ylabel('Power at drive frequency (mV$^2$)')
    axs[0].legend(loc='upper right', fontsize=7)
    save(fig, out, 'fig_wavelet_variants')


def seed_analysis(res_dir, seeds_dir, out):
    """Figs 3 and 6 (FS drive) over noise realizations: default state (results) + seeded runs."""
    res, fig = {}, plt.figure(figsize=(11, 6.4))
    axs = fig.subplots(2, 3)
    for row, num in enumerate((3, 6)):
        network = FIGS[num][0]
        seeds = sorted(int(p.rsplit('seed', 1)[1][:-4]) for p in
                       glob.glob(os.path.join(seeds_dir, '%s_fs_08Hz_seed*.npz' % network)))
        d = dict(realizations=['default'] + ['seed%d' % k for k in seeds], power_zero=[], power_circular=[],
                 spike_prob=[])
        for src, suffix in [(res_dir, '')] + [(seeds_dir, '_seed%d' % k) for k in seeds]:
            pz, pc, sp = [], [], []
            for f in FREQS:
                r = load(os.path.join(src, '%s_fs_%02dHz%s.npz' % (network, f, suffix)))
                avg = block_average(r)
                x, fs = avg - avg.mean(), 1000.0 / r['dt']
                pz.append(float(morlet_power(x, fs, [f])[0].mean()))
                pc.append(float(morlet_power(x, fs, [f], circular=True)[0].mean()))
                sp.append(spike_prob(r, 'FS')[1])
            d['power_zero'].append(pz)
            d['power_circular'].append(pc)
            d['spike_prob'].append(sp)
        for key in ('power_zero', 'power_circular'):
            A = np.array(d[key])
            d['peak_Hz_' + key[6:]] = [int(FREQS[i]) for i in A.argmax(1)]
            d['n_32_gt_24_' + key[6:]] = int(np.sum(A[:, 3] > A[:, 2]))
        d['n_realizations'] = len(d['realizations'])
        for col, (key, ylab, c) in enumerate((('power_zero', 'Power (mV$^2$), zero-padded', INK2),
                                              ('power_circular', 'Power (mV$^2$), circular', '#6250d6'),
                                              ('spike_prob', 'FS spike probability per cycle', COL['FS']))):
            ax, A = axs[row, col], np.array(d[key])
            for a in A:
                ax.plot(FREQS, a, color='#c3c2b7', lw=0.8)
            ax.errorbar(FREQS, A.mean(0), yerr=A.std(0, ddof=1), color=c, lw=2, marker='o', ms=4, capsize=2,
                        label='mean ± SD, %d realizations' % len(A))
            ax.set(xlabel='Drive frequency (Hz)', ylabel=ylab, xticks=FREQS[::2], ylim=(0, None))
            ax.set_title('Fig %d: %s' % (num, FIGS[num][2]), loc='left', fontsize=8)
            ax.grid(axis='y', color=GRID, lw=0.6)
            if row == 0:
                ax.legend(loc='lower center', fontsize=7)
        res['fig%d' % num] = d
    fig.suptitle('Noise realizations (thin grey: each realization; default state + seeds %s)' % seeds,
                 x=0.05, ha='left', fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, 'fig_seeds_fig3_fig6')
    return res


def main(res_dir, cp_dir, out, seeds_dir=None):
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=False)
    summary = dict(inputs=dict(results=os.path.abspath(res_dir), cellprops=os.path.abspath(cp_dir)), paper=PAPER)
    cp = json.load(open(os.path.join(cp_dir, 'cellprops.json')))
    summary['cellprops_model'] = cp
    fi_figure(cp_dir, out)
    base = {n: load(os.path.join(res_dir, n + '.npz')) for n in ('fs_rs_none', 'fs_rs_lts_none', 'disconnected_none')}
    summary['baseline_rates_Hz'] = {n: rates(r) for n, r in base.items()}
    for num in FIGS:
        summary['fig%d' % num] = condition_figure(num, res_dir, out)
        print('fig%d done' % num, flush=True)
    morphology_figure(out)
    variant_figure(summary, out)
    if seeds_dir:
        summary['seeds'] = seed_analysis(res_dir, seeds_dir, out)
    with open(os.path.join(out, 'summary.json'), 'x') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ('baseline_rates_Hz',)}, indent=1))
    for num in FIGS:
        s = summary['fig%d' % num]
        print('fig%d' % num, 'power peak', s['power_peak_Hz'], 'Hz; spike prob peak', s['spike_prob_peak_Hz'], 'Hz')
        print('  spike prob', ' '.join('%d:%.2f' % (f, s['spike_prob_mean'][f]) for f in FREQS))
        print('  power     ', ' '.join('%d:%.3g' % (f, s['power_at_drive_mV2'][f]) for f in FREQS))
        print('  circular   peak', s['power_peak_circular_Hz'], ' '.join('%d:%.3g' % (f, s['power_at_drive_circular_mV2'][f]) for f in FREQS))
    for k, d in summary.get('seeds', {}).items():
        print(k, d['realizations'], 'peaks zero', d['peak_Hz_zero'], 'circular', d['peak_Hz_circular'],
              '32>24 zero %d/%d circular %d/%d' % (d['n_32_gt_24_zero'], d['n_realizations'], d['n_32_gt_24_circular'], d['n_realizations']))


if __name__ == '__main__':
    main(*sys.argv[1:5])
