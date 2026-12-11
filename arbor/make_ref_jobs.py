#!/usr/bin/env python3
"""Job files for the Plan W S1 NEURON references (2026-11-21), in the JOBS.json format of
vc2010_axon_export.py ref (= vc2010_export ref).
Usage: make_ref_jobs.py SPECS_DIR RHEO_DIR OUTDIR [--run=MS] [--v2fine=reduced] MODEL [MODEL ...]
  (writes OUTDIR/jobs_<MODEL>_<gate>_<dt>.json; --run shortens the 1000-ms protocol, e.g. 300 for the largest cells,
  whose 1-s runs at dt 0.001 ms take hours in NEURON: extracellular costs ~7x, 6.4 ms/step for RSAX; --v2fine=reduced
  keeps only 800 V/m 20 Hz on the main and the other axis in V2 at dt 0.001 ms)
Gates, as gpu_validate.py (100 ms settle, then 1000 ms):
  V1  soma(0.5) step of 1.5 x the model's rheobase (rheobase.py) for the 1000 ms, no field
  V2  no current; E = 400 and 800 V/m with beats 0, 20, 150 Hz along the main axis; 800 V/m 20 Hz with the onset
      shifted by 1/4 envelope period; 800 V/m 20 Hz along the other axis.  Main axis: +y for the VC2010 cells (their
      apical axis), +x for the TI test cell (TI_pyramidal's parallel direction); other axis: +x / +y.
dt 0.005 and 0.001 ms; voltages recorded every 0.025 ms at soma(0.5), soma(1), the axon[0] end (TI: AIS end), the
first node and the first three terminals (none of the axonal ones for models without an axon)."""
import json
import os
import sys

import numpy as np

SETTLE, RUN = 100.0, 1000.0


def main(specs, rheo, outdir, models):
    run, reduced = RUN, False
    while models and models[0].startswith('--'):
        if models[0].startswith('--run='):
            run = float(models[0].split('=')[1])
        elif models[0] == '--v2fine=reduced':
            reduced = True
        else:
            raise SystemExit('unknown option ' + models[0])
        models = models[1:]
    for model in models:
        name = model.replace(':', '_')
        fn = os.path.join(specs, 'spec_%s.npz' % name)
        if not os.path.exists(fn):                          # axon models without ':variant' are ':corrected'
            fn = os.path.join(specs, 'spec_%s_corrected.npz' % name)
        sp = np.load(fn)
        rec = [int(sp['soma_node'][0]), int(sp['det_node'][0])]
        if 'ax_iseg_x1_node' in sp.files:
            rec += [int(sp['ax_iseg_x1_node'][0])] + [int(x) for x in sp['ax_first_node_node']] + \
                   [int(x) for x in sp['ax_term_nodes'][:3]]
        rb = json.load(open(os.path.join(rheo, 'rheo_%s.json' % name)))['rheobase_nA']
        main_ax, other = ('x', 'y') if model.split(':')[0] in ('TI', 'TIAX') else ('y', 'x')
        f = dict(f1=1000.0, axis=main_ax, shift_ms=0.0, iclamp=None)
        v1 = [dict(f, E=0.0, beat=0.0, iclamp=[1.5 * rb, SETTLE, run])]
        v2 = [dict(f, E=E, beat=b) for E in (400.0, 800.0) for b in (0.0, 20.0, 150.0)]
        v2 += [dict(f, E=800.0, beat=20.0, shift_ms=1000.0 / 20.0 / 4), dict(f, E=800.0, beat=20.0, axis=other)]
        for gate, js in (('V1', v1), ('V2', v2)):
            for dt in (0.005, 0.001):
                if gate == 'V2' and dt == 0.001 and reduced:
                    js = [j for j in js if j['E'] == 800.0 and j['beat'] == 20.0 and j['shift_ms'] == 0.0]
                job = dict(dt=dt, n_settle=int(round(SETTLE / dt)), n_run=int(round(run / dt)),
                           rec_every=int(round(0.025 / dt)), rec_nodes=rec, jobs=js, model=model,
                           rheobase_nA=rb)
                with open(os.path.join(outdir, 'jobs_%s_%s_%s.json' % (name, gate, dt)), 'x') as fh:
                    json.dump(job, fh, indent=1)
        print(model, 'rheobase %.4f nA' % rb, 'rec_nodes', rec)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
