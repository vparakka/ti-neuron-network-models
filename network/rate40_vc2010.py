#!/usr/bin/env python3
"""Lowest current for indefinite firing at >= 40 Hz, by dt, for the VC2010 RS cells (added 2026-10-18; the
user's choices of 2026-10-17/18). GPU: vc2010_gpu_burnin.py; 36 degC (vc.CELSIUS); no TI field.

  iso  isolated RS cell (survey spec spec_RS.npz), all 23 dt of the dt check (net_dtcheck.DT_VALUES).
       As TI_pyramidal/rate40_2026_10_07/rate40_scan.run_one: finitialize, clamp at soma(0.5) on
       from t = 0, settle 0.5 s, burn-in 20 s, then 5 s more at a time up to 120 s while firing but not
       repeating; pass = settled (rate over the last 5 s >= 2 Hz and the full state repeats spike to spike,
       burnin.repeat_check, copied in rate40_common) and whole-cycle rate over the last
       5 s >= 40 Hz. Spikes: soma(1) crossing 0 mV (VC2010's detector; no refractory period).
  net  noise-free network (survey spec spec_NET.npz: recurrent synapses, no drive, Gfluct2 std 0), the same
       clamp at soma(0.5) of all 36 RS cells, the 20 dt >= 0.25 us. The network fires irregularly, so there is
       no repeat test (user, 2026-10-17): settle 0.5 s and 20 s; pass = mean rate of the 36 RS cells over the
       last 5 s >= 40 Hz.
Search per (model, dt), as rate40_scan.main: the coarse grid COARSE, then the bracket (highest failing
below the lowest passing grid value) cut into 12 parts per round (11 currents at once) until <= 1e-4 nA wide.
All (model, dt) searches run at once on the GPU (one CUDA stream per batch).
Usage (GPU venv): NUMBA_CACHE_DIR=<temp> python -B rate40_vc2010.py
    scan OUTDIR [--iso DT,DT,...|none] [--net DT,DT,...|none]     (OUTDIR is created; must not exist)
Writes OUTDIR/scan.log, OUTDIR/runs.jsonl (one line per current), OUTDIR/summary.json (rewritten every
10 min; "complete": true at the end).
"""
import datetime
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import vc2010_gpu_burnin as gb
import rate40_common as rc
import net_dtcheck as dc

SPEC_DIR = os.path.join(HERE, 'data')   # specs exported by setup_network.sh (checked against the paper's)
COARSE = [round(0.5 + 0.1 * k, 1) for k in range(16)] + [3.0]          # nA: 0.5-2.0 in 0.1 steps, 3.0
ISO_DT = sorted(dc.DT_VALUES)
NET_DT = [d for d in sorted(dc.DT_VALUES) if d >= 0.00025]
NET_RS_MIN = 40.0           # Hz, mean RS rate (network)
TARGET_S = 0.3              # s per round of launches (display watchdog)
CODE = ['vc2010_gpu.py', 'vc2010_gpu_burnin.py', 'rate40_common.py',
        'rate40_vc2010.py', 'net_dtcheck.py']


def steps(seconds, dt):
    return int(round(seconds / (dt * 1e-3)))          # as simulator.run_simulation


class IsoRun:
    """One GPU batch: the isolated RS burn-in at one dt for several currents."""
    kind = 'iso'

    def __init__(self, sp, dt, currents):
        self.dt, self.currents = dt, [float(c) for c in currents]
        self.bt = gb.Batch(sp, len(currents), dt, capture=True, maxspk=16)
        self.bt.set_currents(np.array(self.currents)[:, None])
        self.phase, self.left = 'settle', steps(rc.SETTLE, dt)
        self.n_ext, self.n_ext_max = 0, int(round((rc.RUN_MAX - rc.RUN) / rc.CHUNK))
        self.t_end, self.gs0, self.n0 = 0.0, None, None
        self.res = [None] * len(currents)
        self.kept = [None] * len(currents)          # last 64 spikes (times, sections, bounds), for validation
        self.finished = False

    def phase_done(self):
        dt = self.dt
        if self.phase == 'settle':
            self.gs0 = self.bt.step
            self.n0 = [c[3] for c in self.bt.captures()]           # spikes during the settle
            self.phase, self.left, self.seg_steps = 'burn', steps(rc.RUN, dt), steps(rc.RUN, dt)
            return
        self.t_end += self.seg_steps * dt * 1e-3
        for b, (k, sec, bnd, ntot) in enumerate(self.bt.captures()):
            if self.res[b] is not None:
                continue
            sel = k > self.gs0
            t = (k[sel] - self.gs0 - 1) * dt * 1e-3              # start of the step (simulate_sections)
            sec, bnd = sec[sel], bnd[sel]
            n_burn = ntot - self.n0[b]
            short = n_burn > len(t) and (len(t) == 0 or t[0] > self.t_end - rc.LATE)   # ring lost window spikes
            rate_count = float(np.sum(t > self.t_end - rc.LATE)) / rc.LATE
            r = rc.repeat_check(t, sec, bnd, self.t_end, rc.LATE)
            st = rc.status(rate_count, r, self.n_ext, self.n_ext_max, buffer_full=short)
            if st:
                rate, late = rc.whole_cycle_rate(t, self.t_end, r['cycle_p'])
                self.res[b] = dict(kind='iso', dt=dt, i_inject=self.currents[b], status=st,
                                   settled=st == 'settled', rate=rate, rate_count=rate_count,
                                   cycle_p=int(r['cycle_p']), dev_cycle=float(r['dev_cycle']),
                                   dev_late=float(r['dev_late']), worst_comp=r['worst_comp'],
                                   worst_var=gb.CAP_VARS[r['worst_var']] if r['worst_var'] >= 0 else None,
                                   t_burn=self.t_end, n_spikes=int(n_burn),
                                   passed=bool(st == 'settled' and rate >= rc.RATE_MIN),
                                   late_isi_ms=(np.diff(late) * 1e3).tolist()[-20:])
                self.kept[b] = (t[-64:].copy(), sec[-64:].copy(), bnd[-64:].copy())
        if all(x is not None for x in self.res):
            self.finished = True
            return
        self.n_ext += 1
        self.phase, self.left, self.seg_steps = 'ext', steps(rc.CHUNK, dt), steps(rc.CHUNK, dt)


class NetRun:
    """One GPU batch: the network with the clamp on every RS cell, one dt, several currents."""
    kind = 'net'

    def __init__(self, sp, dt, currents):
        self.dt, self.currents = dt, [float(c) for c in currents]
        self.ct = np.array([int(x) for x in sp['raw']['cell_type']])
        self.bt = gb.Batch(sp, len(currents), dt, capture=False, maxspk=8192)
        ica = np.zeros((len(currents), sp['C']))
        ica[:, self.ct == 0] = np.array(self.currents)[:, None]
        self.bt.set_currents(ica)
        self.phase, self.left = 'settle', steps(rc.SETTLE, dt)
        self.res = None
        self.finished = False

    def phase_done(self):
        if self.phase == 'settle':
            self.phase, self.left = 'run', steps(rc.RUN, self.dt)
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
                self.res.append(dict(kind='net', dt=self.dt, i_inject=cur, status='buffer_full', error=err,
                                     passed=False))
                continue
            n = np.array([np.sum(s > t_end[b] - rc.LATE * 1e3) for s in sp_all[b]]) / rc.LATE
            rs = n[self.ct == 0]
            self.res.append(dict(kind='net', dt=self.dt, i_inject=cur, status='done', rate=float(rs.mean()),
                                 rs_rate_min=float(rs.min()), rs_rate_max=float(rs.max()),
                                 fs_rate=float(n[self.ct == 1].mean()), lts_rate=float(n[self.ct == 2].mean()),
                                 t_end_ms=float(t_end[b]), passed=bool(rs.mean() >= NET_RS_MIN)))
        self.finished = True


class Search:
    """rate40_scan.main's search for one (model, dt)."""

    def __init__(self, kind, dt, sp, coarse=COARSE):
        self.kind, self.dt, self.sp, self.coarse = kind, dt, sp, list(coarse)
        self.results, self.stage, self.lo, self.hi, self.pts = {}, 'coarse', None, None, None
        self.final = None

    def run(self, currents):
        return (IsoRun if self.kind == 'iso' else NetRun)(self.sp, self.dt, currents)

    def first(self):
        return self.run(self.coarse)

    def on_done(self, run):
        for r in (run.res if isinstance(run.res, list) else []):
            self.results[r['i_inject']] = r
        cs = sorted(self.results)
        if self.stage == 'coarse':
            passing = [c for c in cs if self.results[c]['passed']]
            if not passing:
                self.final = dict(note='no coarse current passes')
                return None
            self.hi = passing[0]
            below = [c for c in cs if c < self.hi]
            if not below:
                self.final = dict(note='the lowest coarse current passes', lowest_passing=self.hi)
                return None
            self.lo, self.stage = below[-1], 'refine'
        else:
            for c in self.pts:
                if self.results[c]['passed']:
                    self.hi = c
                    break
                self.lo = c
        if self.hi - self.lo > rc.I_TOL:
            self.pts = sorted({round(self.lo + (self.hi - self.lo) * j / 12, 6) for j in range(1, 12)}
                              - {self.lo, self.hi})
            return self.run(self.pts)
        nonmono = [c for c in sorted(self.results) if c > self.hi and not self.results[c]['passed']]
        self.final = dict(lowest_passing=self.hi, highest_failing_below=self.lo,
                          rate_lowest_passing=self.results[self.hi].get('rate'),
                          rate_highest_failing=self.results[self.lo].get('rate'),
                          failing_above_result=nonmono)
        return None

    def summary(self):
        return dict(kind=self.kind, dt=self.dt, stage=self.stage, bracket=[self.lo, self.hi], final=self.final,
                    n_currents=len(self.results))


def schedule(searches, out, log, target_s=TARGET_S):
    active = []
    for s in searches:
        r = s.first()
        r.search = s
        active.append(r)
    chunk = 100
    runs_fh = open(os.path.join(out, 'runs.jsonl'), 'x')
    t_start = time.time()
    while active:
        t0 = time.time()
        for r in active:
            n = min(chunk, r.left, r.bt.kmax)
            r.bt.launch(n)
            r.left -= n
        for r in active:
            r.bt.stream.synchronize()
        el = time.time() - t0
        if el < 0.5 * target_s:
            chunk = int(min(chunk * 2, 1 << 24))
        elif el > 2 * target_s:
            chunk = max(chunk // 2, 1)
        nxt = []
        for r in active:
            if r.left > 0:
                nxt.append(r)
                continue
            if r.kind == 'iso':
                r.bt.check()
            r.phase_done()
            if not r.finished:
                nxt.append(r)
                continue
            s = r.search
            for x in (r.res if isinstance(r.res, list) else []):
                runs_fh.write(json.dumps(x) + '\n')
                log('%s dt %-9g %.6f nA  %-11s rate %8.3f Hz  %s  pass %s' % (
                    x['kind'], x['dt'], x['i_inject'], x['status'], x.get('rate', float('nan')),
                    ('p %d t_burn %.1f s' % (x['cycle_p'], x['t_burn'])) if x['kind'] == 'iso' else
                    ('RS %.1f-%.1f FS %.1f LTS %.1f' % (x['rs_rate_min'], x['rs_rate_max'], x['fs_rate'],
                                                        x['lts_rate'])) if 'rs_rate_min' in x else '',
                    x['passed']))
            runs_fh.flush()
            new = s.on_done(r)
            log('%s dt %g: %s' % (s.kind, s.dt, 'bracket (%s, %s]' % (s.lo, s.hi) if new else
                                  'FINAL %s' % json.dumps(s.final)))
            if new:
                new.search = s
                nxt.append(new)
            del r
        active = nxt
        yield time.time() - t_start
    runs_fh.close()


def sha1s():
    files = CODE + sorted(os.path.relpath(p, HERE) for p in __import__('glob').glob(os.path.join(HERE, 'mod', '*.mod')))
    out = {f: hashlib.sha1(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in files}
    for m in ('RS', 'NET'):
        p = os.path.join(SPEC_DIR, 'spec_%s.npz' % m)
        out[os.path.relpath(p, HERE)] = hashlib.sha1(open(p, 'rb').read()).hexdigest()
    return out


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def scan(out, iso_dt, net_dt):
    out = os.path.abspath(out)
    os.makedirs(out)
    logf = open(os.path.join(out, 'scan.log'), 'x')

    def log(msg):
        line = '[%s] %s' % (datetime.datetime.now().strftime('%m-%d %H:%M:%S'), msg)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    sps = {m: gb.load_spec(os.path.join(SPEC_DIR, 'spec_%s.npz' % m)) for m in ('RS', 'NET')}
    searches = ([Search('iso', d, sps['RS']) for d in iso_dt] + [Search('net', d, sps['NET']) for d in net_dt])
    S = dict(started=datetime.datetime.now().isoformat('T', 'seconds'), complete=False, coarse=COARSE,
             celsius={m: float(sps[m]['raw']['celsius']) for m in sps},
             iso_dt=list(iso_dt), net_dt=list(net_dt), rate_min=rc.RATE_MIN, net_rs_min=NET_RS_MIN,
             i_tol=rc.I_TOL, protocol=dict(settle_s=rc.SETTLE, run_s=rc.RUN, chunk_s=rc.CHUNK,
                                            run_max_s=rc.RUN_MAX, late_s=rc.LATE), code_sha1=sha1s(),
             searches=[])
    spath = os.path.join(out, 'summary.json')
    log('iso dt %s; net dt %s; coarse %s' % (iso_dt, net_dt, COARSE))
    last = 0.0
    for el in schedule(searches, out, log):
        if el - last > 600 or el < 1:
            S['searches'] = [s.summary() for s in searches]
            S['elapsed_s'] = round(el, 1)
            write_json(spath, S)
            last = el
    S['searches'] = [s.summary() for s in searches]
    S['complete'] = True
    S['finished'] = datetime.datetime.now().isoformat('T', 'seconds')
    write_json(spath, S)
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

    scan(a[1], opt('--iso', ISO_DT), opt('--net', NET_DT))
