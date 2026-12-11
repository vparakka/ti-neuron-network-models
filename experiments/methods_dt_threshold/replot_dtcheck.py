"""Redraw the final figures of the 2026-10-04 dt x i_inject scans with another field-on dt check summary (user request
2026-10-04: highlights from the high-field dt test rerun at 0.2000 nA). Reads each scan folder's final .npz (only
read), rebuilds the subtitle as the scan's main() does, and writes NEW files <figure>_dtcheck_<tag>.png/.pdf there.
    python3 replot_dtcheck.py <dtcheck folder> <tag> <scan folder> [<scan folder> ...]
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'neuron'))   # repo/neuron
import numpy as np
import dt_iinject_scan as base
import dt_iinject_indefinite as indef


def replot(folder, dtc, tag):
    if os.path.exists(os.path.join(folder, 'dt_iinject_indefinite_scan.npz')):
        m, npz, name = indef, 'dt_iinject_indefinite_scan.npz', 'lowest_iinject_indefinite_vs_dt'
    else:
        m, npz, name = base, 'dt_iinject_scan.npz', 'lowest_iinject_vs_dt'
    d = np.load(os.path.join(folder, npz), allow_pickle=True)
    dt_values, i_lowest, i_below = d['dt_values'], d['i_lowest'], d['i_below']
    knee = base.find_knee(dt_values, i_lowest)
    sub = (m.protocol_text() + f"\nFinished: {len(d['rec_i'])} runs in {float(d['elapsed_s']) / 60:.1f} min · "
           f"{int(np.isfinite(i_lowest).sum())}/{len(dt_values)} dt bracketed to {base.I_TOL:g} nA")
    if m is indef:
        sub += (f" · {int(np.sum(d['rec_outcome'] == indef.UNSETTLED))} runs unsettled at {indef.RUN_MAX:g} s "
                f"(counted as not passing)")
    missing = base.unbracketed_text(dt_values, d['status'])
    if missing:
        sub += '\n' + missing
    dtcheck = base.load_dtcheck(dtc, dt_values)
    sub += '\n' + dtcheck['text']
    png, pdf = (os.path.join(folder, f'{name}_dtcheck_{tag}.{ext}') for ext in ('png', 'pdf'))
    for p in (png, pdf):
        if os.path.exists(p):
            sys.exit(f'{p} exists; not overwritten')
    m.plot_lowest_current(dt_values, i_lowest, i_below, sub, knee=knee, out_png=png, out_pdf=pdf, dtcheck=dtcheck)
    print('wrote', png, 'and', pdf, '| knee:', None if knee is None else (float(dt_values[knee]), float(i_lowest[knee])),
          '| dt-check status:', dict(zip(map(float, dt_values), dtcheck['status'])))


if __name__ == '__main__':
    for f in sys.argv[3:]:
        replot(os.path.abspath(f), os.path.abspath(sys.argv[1]), sys.argv[2])
