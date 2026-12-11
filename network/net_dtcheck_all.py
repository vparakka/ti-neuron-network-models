#!/usr/bin/env python3
"""Driver of the VC2010 field-on dt check (net_dtcheck.py) on the GPU (added 2026-10-15).

  survey OUT
      Export the four model specs (RS, FS, LTS, NET; NEURON venv) to OUT/specs/. At the reference dt
      (net_dtcheck.DT_REF), run protocol A at 20 Hz along +y, no current, shift 0, at grid indices 0-29
      (and 30-49 for a model with no counted spike there). k0 = lowest index with >= 1 counted spike (network:
      RS population). Writes OUT/survey.json and OUT/points_A_proposed.json (16 points per model).
  check SURVEY POINTS OUT
      With the specs in SURVEY/specs and the approved POINTS file: the reference set (every point x the
      onset shifts 0, 1/4, 1/2, 3/4) at the reference dt, then every other dt from the smallest to the largest
      (shift 0). Writes OUT/reference.npz, OUT/dt<dt>/<model>.npz and OUT/dtcheck_summary.json (rewritten
      after each dt, "complete": true at the end).
Output folders must not exist; nothing is overwritten.
Usage (GPU venv): NUMBA_CACHE_DIR=<temp> python -B net_dtcheck_all.py ...
"""
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import net_dtcheck as dc
import vc2010_gpu as gpu

NRN_PY = os.environ.get('NRN_PYTHON', sys.executable)   # Python with NEURON (environment/README.md)
EXPORT = os.path.join(HERE, 'vc2010_export.py')
CODE = ['vc2010_net.py', 'vc2010_templates.hoc', 'vc2010_export.py',
        'vc2010_gpu.py', 'net_dtcheck.py', 'net_dtcheck_all.py']


def sha1s(extra=()):
    files = CODE + sorted(os.path.relpath(p, HERE) for p in glob.glob(os.path.join(HERE, 'mod', '*.mod')))
    out = {f: hashlib.sha1(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in files}
    for p in extra:
        out[os.path.basename(p)] = hashlib.sha1(open(p, 'rb').read()).hexdigest()
    return out


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def fire_col(sp, model):
    return 0 if model == 'NET' else int(sp['raw']['cell_type'][0])


def survey(out):
    out = os.path.abspath(out)
    os.makedirs(os.path.join(out, 'specs'))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')

    def export(m):
        with open(os.path.join(out, 'specs', 'spec_%s.log' % m), 'x') as fh:
            subprocess.run([NRN_PY, '-B', EXPORT, 'spec', m, os.path.join(out, 'specs', 'spec_%s.npz' % m)],
                           check=True, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(export, dc.MODELS))
    dc.check_math()
    specs = {m: os.path.join(out, 'specs', 'spec_%s.npz' % m) for m in dc.MODELS}
    S = dict(dt_ref=dc.DT_REF, beat=dc.SURVEY_BEAT, axis='y', f1=dc.F1, settle_ms=dc.SETTLE_A, run_ms=dc.RUN,
             discard_ms=dc.DISCARD, offsets=list(dc.OFFSETS), started=datetime.datetime.now().isoformat('T', 'seconds'),
             code_sha1=sha1s(specs.values()), models={})
    proposed = {}
    sps = {m: gpu.load_spec(specs[m]) for m in dc.MODELS}
    col = {m: fire_col(sps[m], m) for m in dc.MODELS}
    ks = {m: [] for m in dc.MODELS}
    cnt = {m: [] for m in dc.MODELS}
    wall = {m: 0.0 for m in dc.MODELS}
    todo = list(dc.MODELS)
    for block in (range(0, dc.K_GRID), range(dc.K_GRID, dc.K_MAX + 1)):      # all models at once on the GPU
        if not todo:
            break
        pts = [('y', dc.SURVEY_BEAT, dc.grid_value(k)) for k in block]
        out_b = dc.run_points_multi({m: (sps[m], pts) for m in todo}, dc.DT_REF)
        for m in todo:
            c, w = out_b[m]
            ks[m] += list(block)
            cnt[m] += [c[p, 0, :].tolist() for p in range(len(pts))]
            wall[m] += w
            print('%s: indices %d-%d done (%.0f s GPU)' % (m, block[0], block[-1], w), flush=True)
        todo = [m for m in todo if not any(r[col[m]] >= 1 for r in cnt[m])]
    for m in dc.MODELS:
        ks_m, cnt_m, col_m = ks[m], cnt[m], col[m]
        fired = [k for k, r in zip(ks_m, cnt_m) if r[col_m] >= 1]
        k0 = fired[0] if fired else None
        S['models'][m] = dict(k=ks_m, E=[dc.grid_value(k) for k in ks_m], counts_per_population=cnt_m,
                              population_tested=dc.POPS[col_m], k0=k0, E_k0=dc.grid_value(k0) if fired else None,
                              gpu_wall_s=round(wall[m], 1))
        if fired:
            if k0 + dc.OFFSETS[-1] > dc.K_MAX:
                S['models'][m]['note'] = 'k0 + 6 is above index %d' % dc.K_MAX
            proposed[m] = [list(p) for p in dc.points_from_k0(k0)]
        write_json(os.path.join(out, 'survey.json'), S)
        print('%s: k0 = %s (%s V/m)' % (m, k0, S['models'][m]['E_k0']), flush=True)
    S['finished'] = datetime.datetime.now().isoformat('T', 'seconds')
    write_json(os.path.join(out, 'survey.json'), S)
    with open(os.path.join(out, 'points_A_proposed.json'), 'x') as fh:
        json.dump(proposed, fh, indent=1)


def save_eval(path, model, points, dt, ev, wall):
    with open(path, 'xb') as fh:
        np.savez(fh, model=model, dt=dt, dt_ref=dc.DT_REF, tol_method=dc.TOL_METHOD, rel_floor=dc.REL_FLOOR,
                 shifts=np.array(dc.SHIFTS), f1=dc.F1, run=dc.RUN, discard=dc.DISCARD, settle_a=dc.SETTLE_A,
                 a_orientation=np.array([p[0] for p in points]), a_beat=np.array([p[1] for p in points]),
                 a_E=np.array([p[2] for p in points]), populations=np.array(dc.POPS),
                 a_n_ref=ev['n_ref'], a_n_ref_shift=ev['n_ref_shift'], a_n_dt=ev['n_dt'], a_tol=ev['tol'],
                 a_diff=ev['diff'], a_ok=ev['ok'], passed=ev['passed'], gpu_wall_s=wall)


def check(survey_dir, points_file, out):
    out = os.path.abspath(out)
    os.makedirs(out)
    specs = {m: os.path.join(os.path.abspath(survey_dir), 'specs', 'spec_%s.npz' % m) for m in dc.MODELS}
    points = {m: [tuple(p) for p in v] for m, v in json.load(open(points_file)).items()}
    models = [m for m in dc.MODELS if m in points]
    sps = {m: gpu.load_spec(specs[m]) for m in models}
    pops = {m: ([0, 1, 2] if m == 'NET' else [fire_col(sps[m], m)]) for m in models}
    summary = dict(dt_ref=dc.DT_REF, dt_values=sorted(dc.DT_VALUES), rel_floor=dc.REL_FLOOR, tol_method=dc.TOL_METHOD,
                   points_file=os.path.abspath(points_file), points={m: [list(p) for p in points[m]] for m in models},
                   specs=specs, code_sha1=sha1s(list(specs.values()) + [points_file]), complete=False,
                   started=datetime.datetime.now().isoformat('T', 'seconds'), finished=None, results=[])
    spath = os.path.join(out, 'dtcheck_summary.json')
    write_json(spath, summary)
    t0 = time.time()
    fracs = (0.0,) + dc.SHIFTS
    ref, ref_wall = {}, {}
    out_r = dc.run_points_multi({m: (sps[m], points[m]) for m in models}, dc.DT_REF, fracs)
    for m in models:
        ref[m], ref_wall[m] = out_r[m]
        print('reference dt %g ms, %s: %d runs in %.0f s (GPU, models run together)' % (
            dc.DT_REF, m, len(points[m]) * len(fracs), ref_wall[m]), flush=True)
    with open(os.path.join(out, 'reference.npz'), 'xb') as fh:
        np.savez(fh, dt_ref=dc.DT_REF, fracs=np.array(fracs), **{'counts_' + m: ref[m] for m in models},
                 **{'wall_' + m: ref_wall[m] for m in models})
    summary['results'].append(dict(dt=dc.DT_REF, status='reference', models={m: dict(gpu_wall_s=round(ref_wall[m], 1))
                                                                            for m in models}))
    write_json(spath, summary)
    for dt in sorted(dc.DT_VALUES):
        if dt == dc.DT_REF:
            continue
        os.makedirs(os.path.join(out, 'dt%g' % dt))
        r = dict(dt=dt, models={})
        out_d = dc.run_points_multi({m: (sps[m], points[m]) for m in models}, dt)
        for m in models:
            at, wall = out_d[m]
            ev = dc.evaluate(ref[m], at)
            save_eval(os.path.join(out, 'dt%g' % dt, '%s.npz' % m), m, points[m], dt, ev, wall)
            okp = ev['ok'][:, pops[m]].all(axis=1)
            r['models'][m] = dict(passed=ev['passed'], n_ok=int(okp.sum()), n_points=len(points[m]),
                                  gpu_wall_s=round(wall, 1))
            print(dc.table(m, points[m], ev, pops[m]), flush=True)
        r['status'] = 'pass' if all(v['passed'] for v in r['models'].values()) else 'fail'
        summary['results'].append(r)
        write_json(spath, summary)
        print('dt = %g ms: %s (%s)' % (dt, r['status'], ', '.join('%s %d/%d' % (m, v['n_ok'], v['n_points'])
                                                                 for m, v in r['models'].items())), flush=True)
    summary['complete'] = True
    summary['finished'] = datetime.datetime.now().isoformat('T', 'seconds')
    summary['elapsed_s'] = round(time.time() - t0, 1)
    write_json(spath, summary)
    print('done in %.1f h' % ((time.time() - t0) / 3600), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'survey':
        survey(sys.argv[2])
    elif sys.argv[1] == 'check':
        check(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
