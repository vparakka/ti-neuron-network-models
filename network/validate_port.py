#!/usr/bin/env python3
"""Check that vc2010_net.py reproduces the original ModelDB 141273 hoc code.

The original hoc files (modeldb_141273_original/, only read) and the port are run in
separate processes for 600 ms (ModelDB demo length, FS-RS-LTS network) with 8 Hz FS drive
and 8 Hz RS drive. The model LFP (LFP_d() of lightgamma_LFP_DB.hoc, sampled after every
fadvance as in light_batch_FSdrive.hoc) is compared sample by sample.
RS drive in the original: the RS block of lightgamma_drive_DB.hoc (commented out in the
ModelDB file) is called after loading, and the six FS drive NetCons are set to weight 0.
Both codes run at the same temperature, CELSIUS (default: vc2010_net.CELSIUS, 36 degC since
2026-10-15): the original's forall celsius=30 (lightgamma_init_DB.hoc:52) is overridden after loading.

Usage: validate_port.py OUTDIR [CELSIUS]     (OUTDIR is created; must not exist)
"""
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(os.path.dirname(HERE), 'third_party', 'modeldb_141273')   # third_party/fetch_modeldb_141273.sh
TSTOP, FREQ = 600.0, 8.0


def worker(kind, drive, out, celsius):
    if kind == 'orig':
        from neuron import h, load_mechanisms
        load_mechanisms(os.path.join(HERE, 'mod'))
        os.chdir(ORIG)
        h.load_file('lightgamma_init_DB.hoc')
        h.celsius = float(celsius)       # the original sets forall celsius=30
        if drive == 'rs':
            for nc in list(h.AMPAconnects)[-6:]:
                nc.weight[0] = 0
            for sec in (3, 2, 0, 1, 7):
                h.FeedtoIIhalf(sec, 0, 0.005, 50, 0, 50, h.FB)
        h.FB.pp.number = 5000
        h.FB.pp.MeanInterval = 1000 / FREQ
        h.finitialize(-65)
        h.fcurrent()
        lfp = []
        while h.t < TSTOP:
            h.fadvance()
            lfp.append(h.LFP_d())
        lfp = np.array(lfp)
    else:
        sys.path.insert(0, HERE)
        import vc2010_net as vc
        res = vc.Network('fs_rs_lts', drive, FREQ).run(TSTOP, celsius=float(celsius))
        lfp = res['lfp'][1:]
        print('wall_s', res['wall_s'])
    np.save(out, lfp)


def main(outdir, celsius=None):
    if celsius is None:
        sys.path.insert(0, HERE)
        import vc2010_net as vc
        celsius = vc.CELSIUS
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    report = {'celsius': celsius}
    for drive in ('fs', 'rs'):
        arr = {}
        for kind in ('orig', 'port'):
            out = os.path.join(outdir, '%s_%s.npy' % (kind, drive))
            with open(os.path.join(outdir, '%s_%s.log' % (kind, drive)), 'x') as log:
                subprocess.run([sys.executable, __file__, 'worker', kind, drive, out, str(celsius)], check=True,
                               stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
            arr[kind] = np.load(out)
        a, b = arr['orig'], arr['port']
        n = min(len(a), len(b))
        report[drive] = dict(n_orig=len(a), n_port=len(b), identical=bool(len(a) == len(b) and np.array_equal(a, b)),
                             max_abs_diff_mV=float(np.max(np.abs(a[:n] - b[:n]))),
                             lfp_range_mV=[float(a.min()), float(a.max())])
    with open(os.path.join(outdir, 'report.json'), 'x') as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report))


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        worker(*sys.argv[2:6])
    else:
        main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
