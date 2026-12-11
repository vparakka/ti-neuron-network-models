"""
Paper 1 Fig. 3 drawn by plotting.fig3_voltage_traces itself after its 2026-11-20 edit (user approval of
2026-11-20): middle panel 215 V/m instead of 300 V/m, and a singular spike-count label ('1 spike', not '1 spikes').
The edit is in neuron/plotting.py (docs/PROVENANCE.md).

No source patching: the module's function runs as it is, with DT from main (0.005 ms) and the paper-1 saver
hires_save.save_pdf_png (as in experiments/a1_a2_neuron_60s/figures_gpu.py, via plotting's _savefig).
run_simulation is wrapped by a recorder (results unchanged) so that every panel can be compared with the 215 V/m run of
the same day, made by source patching before the edit
(results/neuron/fig3/fig3_215Vm_traces_20261120_100914.npz): traces, sample times and spike times must be identical.

Outputs (new; never overwritten): repo/runs/figures/fig3_215Vm_<stamp>/: fig3_voltage_traces.{pdf,png} +
png_sizes_2026_10_06.tsv, fig3_final_numbers.json (spike times in s) and
p1_fig3_voltage_traces_215Vm_1600px.png.
Run: NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 python3 -u fig3_final.py
"""
import inspect
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TI = os.path.join(os.path.dirname(HERE), 'neuron')   # repo/neuron
sys.path.insert(0, TI)

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import main as M  # noqa: E402  (sets simulator.DT = M.DT)
import simulator as S  # noqa: E402
import plotting as P  # noqa: E402
from cell import build_cell  # noqa: E402
from hires_save import save_pdf_png  # noqa: E402

REF = os.path.join(os.path.dirname(TI), 'results', 'neuron', 'fig3', 'fig3_215Vm_traces_20261120_100914.npz')


def main():
    stamp = time.strftime('%Y%m%d_%H%M%S')
    print('stamp', stamp, '| DT', S.DT, 'ms', flush=True)
    assert S.DT == M.DT == 0.005
    src = inspect.getsource(P.fig3_voltage_traces)
    assert "(215.0, 'Near-threshold (215 V/m)')," in src and "('' if n_spikes == 1 else 's')" in src
    assert "(300.0, 'Near-threshold (300 V/m)')" not in src
    figdir = os.path.join(os.path.dirname(TI), 'runs', 'figures', f'fig3_215Vm_{stamp}')
    out_json = os.path.join(figdir, 'fig3_final_numbers.json')
    out_1600 = os.path.join(figdir, 'p1_fig3_voltage_traces_215Vm_1600px.png')
    for p in (figdir, out_json, out_1600):
        assert not os.path.exists(p), p

    cell = build_cell()
    os.makedirs(figdir, exist_ok=False)
    saved = {}

    def saver(fig, name):
        saved['png'] = save_pdf_png(fig, figdir, name)
        plt.close(fig)
        print(f'  Saved {name} (PNG {saved["png"][1]} x {saved["png"][2]} px at {saved["png"][0]} dpi)', flush=True)

    P._savefig = saver  # plotting's figures save through this module global
    calls = []
    orig = S.run_simulation

    def rec(*a, **k):
        r = orig(*a, **k)
        calls.append(({kk: vv for kk, vv in k.items() if kk != 'state'}, r))
        return r

    S.run_simulation = rec
    try:
        P.fig3_voltage_traces(cell)
    finally:
        S.run_simulation = orig
    panels = {float(k['E_field']): r for k, r in calls if k.get('E_field', 0.0) != 0.0}
    assert sorted(panels) == [100.0, 215.0, 600.0]

    ref = np.load(REF)
    out = dict(stamp=stamp, dt_ms=S.DT, figdir=os.path.relpath(figdir, TI), png_dpi_w_h=list(saved['png']),
               reference_npz=os.path.relpath(REF, TI), panels={})
    for E in sorted(panels):
        r, key = panels[E], f'{E:g}'
        st, v, t = np.asarray(r['spike_times']), np.asarray(r['soma_v']), np.asarray(r['soma_t'])
        same = (np.array_equal(ref[f'spike_times_{key}'], st) and np.array_equal(ref[f'soma_v_{key}'], v)
                and np.array_equal(ref[f'soma_t_{key}'], t))
        out['panels'][key] = dict(n_spikes=int(st.size), spike_times_s=st.tolist(), identical_to_reference=bool(same))
        print(f'E = {E:5.0f} V/m: {st.size} spike(s) at (s) {st.tolist()} | identical to the 215 V/m run: {same}',
              flush=True)
    assert all(p['identical_to_reference'] for p in out['panels'].values())
    with open(out_json, 'x') as f:
        json.dump(out, f, indent=1)

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(os.path.join(figdir, 'fig3_voltage_traces.png')).convert('RGB')
    w, h = im.size
    small = im.resize((1600, round(h * 1600 / w)), Image.LANCZOS)
    with open(out_1600, 'xb') as f:
        small.save(f, format='PNG', optimize=True)
    print('1600-px copy:', small.size, os.path.basename(out_1600), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
