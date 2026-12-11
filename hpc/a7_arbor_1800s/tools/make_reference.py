"""Writes model/reference_noaxon_1800s.json (2026-11-23): the field grid and spike counts of the no-axon 1800-s run's
step 8 (TI_pyramidal/ti1800_runs/run_20261010_221724/results/grid_parallel_baseline.npz: 2.12 nA, parallel, f1 1000 Hz)
at Delta f 0 and 20 Hz and every field <= 5 V/m, for the arbor package's conditions and summary. Counts of somatic spikes
with time < t for t = 60, 300, 600, 900, 1200, 1500 and 1800 s.
Usage: python -I -B tools/make_reference.py SOURCE_NPZ OUT_JSON"""
import hashlib
import json
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
d = np.load(src, allow_pickle=True)
assert float(d["ti_duration_s"]) == 1800.0 and float(d["f1"]) == 1000.0 and str(d["orientation"]) == "parallel"
beats, E = d["beat_freqs"], d["E_fields"]
sel = np.flatnonzero(E <= 5.0 + 1e-9)
T_CHECK = [60.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0]
ref = dict(source=src, source_sha1=hashlib.sha1(open(src, "rb").read()).hexdigest(),
           i_inject_nA=float(d["i_inject"]), dt_ms=float(d["dt"]), f1_hz=float(d["f1"]),
           ti_duration_s=float(d["ti_duration_s"]), engine=str(d["engine"]), precision=str(d["precision"]),
           burnin_t_burn_s=float(d["burnin_t_burn"]), burnin_rate_late_hz=float(d["burnin_rate_late"]),
           E_fields=[float(e) for e in E[sel]], t_check_s=T_CHECK, beats={})
for bf in (0.0, 20.0):
    i = int(np.flatnonzero(beats == bf)[0])
    rows = []
    for j in sel:
        s = np.asarray(d["spike_times"][i, j], float)
        rows.append(dict(E=float(E[j]), n_spikes=int(len(s)), n_before_t=[int(np.sum(s < t)) for t in T_CHECK]))
    ref["beats"]["%g" % bf] = rows
with open(out, "x") as f:
    json.dump(ref, f, indent=1)
print(len(sel), "fields;", {k: [r["n_spikes"] for r in v][:3] for k, v in ref["beats"].items()})
