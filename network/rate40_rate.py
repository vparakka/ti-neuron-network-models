#!/usr/bin/env python3
"""VC2010 40 Hz current scan with rate-only criteria (added 2026-10-18; user's choices of 2026-10-17/18).

TI_pyramidal's state-repeat test leaves most currents of the isolated RS cell 'unsettled' although they fire
steadily (rate40_smoke_20261018_040539; NEURON agrees, burnin_validation_20261018_034057 G3), so the user chose a
rate-only criterion for the isolated cell as well:
  iso_rate  isolated RS cell, all 23 dt of the dt check: finitialize, clamp at soma(0.5) on from t = 0, settle
            0.5 s, run 20 s; pass if the whole-cycle rate over the last 5 s, (spikes in it - 1) / (last - first
            spike time), is >= 40 Hz. No repeat test.
  net       rate40_vc2010.NetRun, unchanged: the same clamp in all 36 RS cells of the noise-free
            network, settle 0.5 s, run 20 s, pass if the mean RS rate (spikes in the last 5 s / 5 s) is >= 40 Hz;
            the 20 dt >= 0.25 us.
Search (coarse grid, then 12 parts per round to 1e-4 nA), scheduler and specs: rate40_vc2010,
unchanged. Spikes at soma(1) crossing 0 mV; 36 degC; no field.
Usage (GPU venv): NUMBA_CACHE_DIR=<temp> python -B rate40_rate.py
    scan OUTDIR [--iso DT,...|none] [--net DT,...|none]     (OUTDIR is created; must not exist)
Writes OUTDIR/scan.log, runs.jsonl, summary.json (rewritten every 10 min; "complete": true at the end).
"""
import datetime
import hashlib
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import vc2010_gpu_burnin as gb
import rate40_common as rc
import rate40_vc2010 as r4

ISO_RS_MIN = 40.0          # Hz, whole-cycle rate over the last 5 s


class IsoRateRun:
    """One GPU batch: the isolated RS cell at one dt for several currents, rate only."""
    kind = 'iso_rate'

    def __init__(self, sp, dt, currents):
        self.dt, self.currents = dt, [float(c) for c in currents]
        self.bt = gb.Batch(sp, len(currents), dt, capture=False, maxspk=8192)
        self.bt.set_currents(np.array(self.currents)[:, None])
        self.phase, self.left = 'settle', r4.steps(rc.SETTLE, dt)
        self.res = None
        self.finished = False

    def phase_done(self):
        if self.phase == 'settle':
            self.phase, self.left = 'run', r4.steps(rc.RUN, self.dt)
            return
        t_end = self.bt.time()
        try:
            self.bt.check()
            sp_all = self.bt.spikes()
            err = None
        except RuntimeError as e:
            sp_all, err = None, str(e)
        self.res = []
        for b, cur in enumerate(self.currents):
            if sp_all is None:
                self.res.append(dict(kind='iso_rate', dt=self.dt, i_inject=cur, status='buffer_full', error=err,
                                     passed=False))
                continue
            s = sp_all[b][0]
            late = s[s > t_end[b] - rc.LATE * 1e3]
            rate = float((len(late) - 1) / (late[-1] - late[0]) * 1e3) if len(late) > 1 else 0.0
            self.res.append(dict(kind='iso_rate', dt=self.dt, i_inject=cur, status='done', rate=rate,
                                 rate_count=len(late) / rc.LATE, n_spikes=int(len(s)), t_end_ms=float(t_end[b]),
                                 late_isi_ms=np.diff(late).tolist()[-10:], passed=bool(rate >= ISO_RS_MIN)))
        self.finished = True


class RateSearch(r4.Search):
    def run(self, currents):
        return IsoRateRun(self.sp, self.dt, currents)


def sha1s():
    out = r4.sha1s()
    out['rate40_rate.py'] = hashlib.sha1(open(os.path.join(HERE, 'rate40_rate.py'),
                                                         'rb').read()).hexdigest()
    return out


def scan(out, iso_dt, net_dt):
    out = os.path.abspath(out)
    os.makedirs(out)
    logf = open(os.path.join(out, 'scan.log'), 'x')

    def log(msg):
        line = '[%s] %s' % (datetime.datetime.now().strftime('%m-%d %H:%M:%S'), msg)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    sps = {m: gb.load_spec(os.path.join(r4.SPEC_DIR, 'spec_%s.npz' % m)) for m in ('RS', 'NET')}
    searches = ([RateSearch('iso_rate', d, sps['RS']) for d in iso_dt]
                + [r4.Search('net', d, sps['NET']) for d in net_dt])
    S = dict(started=datetime.datetime.now().isoformat('T', 'seconds'), complete=False, coarse=r4.COARSE,
             celsius={m: float(sps[m]['raw']['celsius']) for m in sps}, iso_dt=list(iso_dt), net_dt=list(net_dt),
             iso_rate_min=ISO_RS_MIN, net_rs_min=r4.NET_RS_MIN, i_tol=rc.I_TOL,
             protocol=dict(settle_s=rc.SETTLE, run_s=rc.RUN, late_s=rc.LATE), code_sha1=sha1s(), searches=[])
    spath = os.path.join(out, 'summary.json')
    log('iso_rate dt %s; net dt %s; coarse %s' % (iso_dt, net_dt, r4.COARSE))
    last = 0.0
    for el in r4.schedule(searches, out, log):
        if el - last > 600 or el < 1:
            S['searches'] = [s.summary() for s in searches]
            S['elapsed_s'] = round(el, 1)
            r4.write_json(spath, S)
            last = el
    S['searches'] = [s.summary() for s in searches]
    S['complete'] = True
    S['finished'] = datetime.datetime.now().isoformat('T', 'seconds')
    r4.write_json(spath, S)
    log('done')


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] != 'scan':
        raise SystemExit(__doc__)

    def opt(name, default):
        if name in a:
            v = a[a.index(name) + 1]
            return [] if v == 'none' else [float(x) for x in v.split(',')]
        return default

    scan(a[1], opt('--iso', r4.ISO_DT), opt('--net', r4.NET_DT))
