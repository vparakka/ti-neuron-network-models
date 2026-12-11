#!/usr/bin/env python3
"""Network simulations for paper Figs 3-6 and the baseline rates in Methods.

Default (no options): FS-RS and FS-RS-LTS networks x FS and RS light drive x 8-80 Hz (8 Hz
steps), 15.1 s each (paper Methods), plus an undriven baseline for each network and one run
with all cell-to-cell synapses removed ("disconnected cells"); NEURON default random state.
--seeds S1 S2 ...: the driven runs once per seed (Gfluct2.new_seed), no baselines.
--only NETWORK:DRIVE ...: restrict the driven runs, e.g. --only fs_rs:fs fs_rs_lts:fs.
Each run is a separate process of vc2010_net.py.

Usage: batch.py OUTDIR [N_WORKERS] [--seeds ...] [--only ...]   (OUTDIR must not exist)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FREQS = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80)
TSTOP = 15100.0


def conditions(seeds=None, only=None):
    runs = []
    for network in ('fs_rs', 'fs_rs_lts'):
        for drive in ('fs', 'rs'):
            if only and '%s:%s' % (network, drive) not in only:
                continue
            for f in FREQS:
                for s in seeds or [None]:
                    runs.append(('%s_%s_%02dHz' % (network, drive, f) + ('' if s is None else '_seed%d' % s),
                                 ['--network', network, '--drive', drive, '--freq', str(f)]
                                 + ([] if s is None else ['--seed', str(s)])))
        if not (seeds or only):
            runs.append(('%s_none' % network, ['--network', network, '--drive', 'none']))
    if not (seeds or only):
        runs.append(('disconnected_none', ['--network', 'fs_rs_lts', '--drive', 'none', '--no-connections']))
    return runs


def main(outdir, workers, seeds=None, only=None):
    outdir = os.path.abspath(outdir)
    runs = conditions(seeds, only)
    if not runs:
        raise ValueError('no runs selected')
    os.makedirs(os.path.join(outdir, 'logs'), exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')

    def one(item):
        name, args = item
        cmd = [sys.executable, os.path.join(HERE, 'vc2010_net.py'), *args, '--tstop', str(TSTOP),
               '--out', os.path.join(outdir, name + '.npz')]
        t0 = time.time()
        with open(os.path.join(outdir, 'logs', name + '.log'), 'x') as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, cwd=HERE).returncode
        print('%s %s rc=%d %.0f s' % (time.strftime('%H:%M:%S'), name, rc, time.time() - t0), flush=True)
        return dict(name=name, cmd=cmd, returncode=rc, wall_s=round(time.time() - t0, 1))

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(one, runs))
    with open(os.path.join(outdir, 'manifest.json'), 'x') as f:
        json.dump(dict(tstop=TSTOP, workers=workers, seeds=seeds, only=only,
                       total_wall_s=round(time.time() - t0, 1), runs=done), f, indent=1)
    print('done', sum(d['returncode'] == 0 for d in done), 'of', len(done), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Batch of network runs (see module docstring).')
    ap.add_argument('outdir')
    ap.add_argument('workers', nargs='?', type=int, default=11)
    ap.add_argument('--seeds', nargs='+', type=int, help='one run per seed (Gfluct2.new_seed)')
    ap.add_argument('--only', nargs='+', help='NETWORK:DRIVE pairs, e.g. fs_rs:fs fs_rs_lts:fs')
    a = ap.parse_args()
    main(a.outdir, a.workers, a.seeds, a.only)
