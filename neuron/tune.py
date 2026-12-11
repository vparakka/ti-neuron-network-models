"""
Tuning of the 2026-10-02 model package toward Hay et al. 2011 (user's choices, 2026-10-02: tune "inside Hay's
Table 2 limits, preferring the values closest to Hay's; every change recorded", only if Hay's values miss the
Table 1 targets; extended to the dendrites: "a second fit, as Hay did").

    python3 tune.py [--resume <tune folder>] [--generations N] [--dt DT] [--workers N] [--out DIR]
                               [--stage dual|bac] [--x0 best.json] [--sigma0 S]

--stage bac fits the BAC-firing features only (cheap: no step-current runs), as Hay also fitted each target set
alone before the dual fit; --x0 starts the search at the 'x' of a best.json (e.g. a bac-stage result) instead of
Hay's values; --sigma0 sets the initial step size. The objective always keeps the distance-to-Hay term.

Free parameters: Hay's free parameters of Table 2 for the soma and the apical dendrites. Not tuned: the leak
(fixed to Hay's values by the user's choice), Ih (Hay fixed it: "except for Ih which we fixed") and the AIS
(Table S2 values; Hay published no limits for them). Each parameter is a factor on Hay's value in
conductances.HAY, searched in log space within Table 2's limits. Hay's code doubles every dendritic
density and Table 2 lists actual (not doubled) values ("all dendritic conductance densities were doubled,
although reported here in actual (not doubled) value"), so the apical density limits are doubled. Where Table 2's
lower limit is 0, the factor's lower bound is LOW_FACTOR (1% of Hay's value).

Objective (minimised by CMA-ES, the covariance matrix adaptation evolution strategy, Hansen's standard
settings, implemented below):
    cost = W_MISS x sum over gated features of excess^2  +  sum over parameters of ln(factor)^2
    excess = max(0, z - Z_TARGET) with z = |model - mean| / SD from validate (Table 1); for the
             count features (SD 0) excess = COUNT_EXCESS x |model - target|; for a feature that cannot be
             computed (no spikes, no ISI) excess = UNDEFINED_EXCESS.
Z_TARGET = 2.75: a small margin inside the user's pass rule (3 SD, validate.N_SD), so a candidate that
passes here still passes after small changes of dt (independent review, 2026-10-02). The second term keeps the
parameters as close to Hay's values as possible.
A candidate passes when every excess is 0. Candidates are evaluated at DT_TUNE (ms), each in its own process.
Search aid (not part of the pass rule; zero whenever the count is right): while the brief somatic pulse alone
gives more than one spike, the soma_ap_count excess also grows with bap_dend_width_620 / SHAPE_WIDTH_MS (how long
the 620 um site stays above -55 mV after the pulse alone). In this cell the second spike comes from a dendritic Ca2+
plateau that the BAP alone sets off, and the count by itself gives the search no direction (first run,
tune_20261002_175825, STOPPED.txt).

Output: a new folder repo/runs/hay_retune/tune_<stamp>/: settings.json, evaluations.jsonl (every candidate:
factors, cost, distance, excesses, features), cma_state.npz (after each generation, for --resume), best.json
(best passing candidate, or best overall if none passes).
"""
import os
import sys
import json
import time
import argparse
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conductances as C  # noqa: E402

PS = 1e-4   # pS/um2 -> S/cm2
# (region, parameter, lower, upper) in Hay's code units (S/cm2; ms; dimensionless gamma). Hay et al. 2011 Table 2
# ("Parameter limits for ion channel density and Ca2+ dynamics parameters used in the evolutionary algorithm",
# pS/um2): s. Nat 0-40,000; s. Nap 0-100; s. Kp 0-10,000; s. Kt 0-1,000; s. Kv3.1 0-20,000; s. Ca_HVA 0-10;
# s. Ca_LVA 0-100; s. SK 0-1,000; s.tau_decay 20-1,000; s.gamma 0.0005-0.05; a. Nat 0-200; a. Kv3.1 0-200;
# a. Ca_HVA 0-25; a. Ca_LVA 0-1000 ("Values of apical Ca2+ channels are given for the high density distal zone");
# a. SK 0-50; a. m 0-5; a.tau_decay 20-200; a.gamma 0.0005-0.05. Apical densities x 2 (Hay's code doubling).
FREE = [
    ('soma', 'NaTa_t', 0.0, 40000 * PS), ('soma', 'Nap_Et2', 0.0, 100 * PS), ('soma', 'K_Pst', 0.0, 10000 * PS),
    ('soma', 'K_Tst', 0.0, 1000 * PS), ('soma', 'SKv3_1', 0.0, 20000 * PS), ('soma', 'Ca_HVA', 0.0, 10 * PS),
    ('soma', 'Ca_LVAst', 0.0, 100 * PS), ('soma', 'SK_E2', 0.0, 1000 * PS), ('soma', 'decay', 20.0, 1000.0),
    ('soma', 'gamma', 0.0005, 0.05),
    ('apical', 'NaTa_t', 0.0, 2 * 200 * PS), ('apical', 'SKv3_1', 0.0, 2 * 200 * PS),
    ('apical', 'Ca_HVA', 0.0, 2 * 25 * PS), ('apical', 'Ca_LVAst', 0.0, 2 * 1000 * PS),
    ('apical', 'SK_E2', 0.0, 2 * 50 * PS), ('apical', 'Im', 0.0, 2 * 5 * PS), ('apical', 'decay', 20.0, 200.0),
    ('apical', 'gamma', 0.0005, 0.05),
]
LOW_FACTOR = 0.01
Z_TARGET = 2.75       # tuning target, inside the pass rule of 3 SD (see the module docstring)
W_MISS = 100.0
COUNT_EXCESS = 10.0
UNDEFINED_EXCESS = 20.0
SHAPE_WIDTH_MS = 10.0  # ms of plateau at 620 um after the pulse alone per unit of extra excess (search aid)
DT_TUNE = 0.005
LAMBDA = 24          # candidates per generation (2 x the default 4 + 3 ln 18 = 12.7, for this plateau-rich problem)
SIGMA0 = 0.4         # initial step size in ln(factor)
GENERATIONS = 60


def bounds():
    lo, hi = [], []
    for r, p, a, b in FREE:
        hay = C.HAY[r][p]
        lo.append(np.log(max(a / hay, LOW_FACTOR)))
        hi.append(np.log(b / hay))
    return np.array(lo), np.array(hi)


def factors_from_x(x):
    return {(r, p): float(np.exp(xi)) for (r, p, _, _), xi in zip(FREE, x)}


def excesses(res):
    """Gated excess over Z_TARGET for every gated feature of a validate.evaluate result."""
    import validate as V
    out = {}
    if 'levels' in res:
        for name in V.STEP_GATED:
            for j, (m, s) in enumerate(V.STEP_TARGETS[name]):
                val = res['levels'][j].get(name, np.nan)
                out[f'{name}[{j}]'] = UNDEFINED_EXCESS if not np.isfinite(val) else max(0.0, abs(val - m) / s - Z_TARGET)
    for name, (m, s) in V.BAC_TARGETS.items():
        val = res['bac'].get(name, np.nan)
        if val is None or not np.isfinite(val):
            out[name] = UNDEFINED_EXCESS
        elif s == 0:
            out[name] = COUNT_EXCESS * abs(val - m)
            if name == 'soma_ap_count' and val > m:   # search aid, see the module docstring
                out[name] += res['bac'].get('bap_dend_width_620', 0.0) / SHAPE_WIDTH_MS
        else:
            out[name] = max(0.0, abs(val - m) / s - Z_TARGET)
    return out


def evaluate_x(args):
    """Worker: build the cell with the factors, run the validation, return the scored result."""
    x, dt, stage = args
    import validate as V
    from cell import build_cell
    t0 = time.time()
    f = factors_from_x(x)
    try:
        cell = build_cell(tuned=f)
        res = V.evaluate(cell, dt, with_step=(stage == 'dual'))
        ex = excesses(res)
        miss = float(sum(e * e for e in ex.values()))
        err = None
    except Exception as e:     # a candidate that breaks the protocols (e.g. no I_ref) is just a bad candidate
        res, ex, miss, err = None, {}, 1e6, repr(e)
    dist = float(np.sum(np.asarray(x) ** 2))
    summary = None
    if res is not None:
        summary = dict(i_ref=res.get('i_ref'), levels=[{k: v for k, v in lv.items()} for lv in res.get('levels', [])],
                       bac={k: (v if not isinstance(v, tuple) else list(v)) for k, v in res.get('bac', {}).items()},
                       worst_z=res.get('worst_z'), fails=res.get('fails'))
    return dict(x=list(map(float, x)), factors={f'{r}.{p}': v for (r, p), v in f.items()}, dt=dt,
                cost=W_MISS * miss + dist, miss=miss, dist=dist, passed=(res is not None and miss == 0.0),
                excess=ex, summary=summary, error=err, seconds=time.time() - t0)


def _write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=_json_default)
    os.replace(tmp, path)


def _write_state(path, state):
    tmp = path + '.tmp.npz'
    np.savez(tmp, **state)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class CMA:
    """Minimal CMA-ES (Hansen, "The CMA Evolution Strategy: A Tutorial", default parameters)."""

    def __init__(self, x0, sigma, lam, seed=0):
        self.n = n = len(x0)
        self.m = np.array(x0, float)
        self.sigma = float(sigma)
        self.lam = lam
        self.mu = lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)

    def ask(self):
        vals, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(vals, 1e-20))
        z = self.rng.standard_normal((self.lam, self.n))
        y = z * D @ B.T
        return self.m + self.sigma * y

    def tell(self, X, costs):
        X = np.asarray(X)
        order = np.argsort(costs)
        xs = X[order[:self.mu]]
        m_old = self.m.copy()
        self.m = self.w @ xs
        y = (self.m - m_old) / self.sigma
        vals, B = np.linalg.eigh(self.C)
        invsqrtC = B @ np.diag(1 / np.sqrt(np.maximum(vals, 1e-20))) @ B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * invsqrtC @ y
        hsig = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chiN
                < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        ys = (xs - m_old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (ys.T * self.w) @ ys)
        self.C = (self.C + self.C.T) / 2
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))
        self.gen += 1

    def state(self):
        return dict(m=self.m, sigma=self.sigma, C=self.C, pc=self.pc, ps=self.ps, gen=self.gen,
                    rng=json.dumps(self.rng.bit_generator.state))

    def load(self, s):
        self.m, self.sigma, self.C = s['m'], float(s['sigma']), s['C']
        self.pc, self.ps, self.gen = s['pc'], s['ps'], int(s['gen'])
        self.rng.bit_generator.state = json.loads(str(s['rng']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', default=None)
    ap.add_argument('--generations', type=int, default=GENERATIONS)
    ap.add_argument('--dt', type=float, default=DT_TUNE)
    ap.add_argument('--workers', type=int, default=LAMBDA)
    ap.add_argument('--out', default=None, help='parent folder (default repo/runs/hay_retune)')
    ap.add_argument('--stage', choices=('dual', 'bac'), default='dual')
    ap.add_argument('--x0', default=None, help="best.json whose 'x' is the starting point")
    ap.add_argument('--sigma0', type=float, default=SIGMA0)
    args = ap.parse_args()
    lo, hi = bounds()
    if args.resume:
        out = args.resume
        settings = json.load(open(os.path.join(out, 'settings.json')))
        if '--dt' in sys.argv and float(args.dt) != float(settings['dt']):
            sys.exit(f"--dt {args.dt} differs from the run's dt {settings['dt']}; not resumed")
        args.dt = settings['dt']
        args.stage = settings.get('stage', 'dual')
        args.sigma0 = settings.get('sigma0', args.sigma0)
        if '--generations' not in sys.argv:
            args.generations = settings.get('generations', args.generations)
        for key, now in (('z_target', Z_TARGET), ('w_miss', W_MISS), ('count_excess', COUNT_EXCESS),
                         ('lam', LAMBDA), ('shape_width_ms', SHAPE_WIDTH_MS)):
            if key in settings and settings[key] != now:
                sys.exit(f"setting {key} = {settings[key]} of the run differs from this script's {now}; not resumed")
    else:
        out = os.path.join(args.out or os.path.join(os.path.dirname(HERE), 'runs', 'hay_retune'), time.strftime('tune_%Y%m%d_%H%M%S'))
        os.makedirs(out)  # never reuse a folder
        settings = dict(free=FREE, hay={f'{r}.{p}': C.HAY[r][p] for r, p, _, _ in FREE}, low_factor=LOW_FACTOR,
                        z_target=Z_TARGET, w_miss=W_MISS, count_excess=COUNT_EXCESS,
                        undefined_excess=UNDEFINED_EXCESS, shape_width_ms=SHAPE_WIDTH_MS, dt=args.dt,
                        lam=LAMBDA, sigma0=args.sigma0, generations=args.generations, stage=args.stage,
                        x0_from=args.x0,
                        bounds_ln=dict(lo=lo.tolist(), hi=hi.tolist()))
        _write_json(os.path.join(out, 'settings.json'), settings)
    x0 = np.zeros(len(FREE))
    if args.x0:
        x0 = np.clip(np.array(json.load(open(args.x0))['x'], float), lo, hi)
    es = CMA(x0, args.sigma0, LAMBDA, seed=20261002)
    state_file = os.path.join(out, 'cma_state.npz')
    if args.resume and os.path.exists(state_file):
        es.load(np.load(state_file, allow_pickle=True))
    log = open(os.path.join(out, 'evaluations.jsonl'), 'a')
    best = None
    best_file = os.path.join(out, 'best.json')
    if os.path.exists(best_file):
        best = json.load(open(best_file))
    # compile the numba functions once in the parent, so the forked workers inherit them
    import validate as V
    from cell import build_cell, init_state
    from simulator import run_simulation
    cell0 = build_cell(tuned={})
    run_simulation(cell0, E_field=0.0, duration=0.001, dt=args.dt, rec_every=1)
    V._run_protocol(init_state(cell0), cell0['n_comp'], cell0['area'], cell0['axial_g'], cell0['parent'],
                    cell0['cm'], cell0['gbar'], cell0['E_Na'], cell0['E_K'], cell0['E_h'], cell0['E_pas'],
                    cell0['ca_gamma'], cell0['ca_tau'], args.dt, 10, 0.0, 0.0, 0.0, 3, 0.0, 0.0, 0.5, 5.0)
    with mp.Pool(args.workers) as pool:
        if es.gen == 0 and not args.resume:
            # generation 0: Hay's values themselves
            r0 = pool.map(evaluate_x, [(np.zeros(len(FREE)), args.dt, args.stage)])[0]
            r0['generation'] = -1
            log.write(json.dumps(r0, default=_json_default) + '\n'); log.flush()
            best = r0
            _write_json(best_file, best)
        while es.gen < args.generations:
            t0 = time.time()
            X = es.ask()
            Xc = np.clip(X, lo, hi)
            res = pool.map(evaluate_x, [(x, args.dt, args.stage) for x in Xc], chunksize=1)
            costs = []
            for x, xc, r in zip(X, Xc, res):
                r['generation'] = es.gen
                r['x_unclipped'] = list(map(float, x))
                log.write(json.dumps(r, default=_json_default) + '\n')
                costs.append(r['cost'] + 1e3 * float(np.sum((x - xc) ** 2)))
                key = lambda q: (not q['passed'], q['cost'])
                if best is None or key(r) < key(best):
                    best = r
            log.flush()
            es.tell(X, costs)
            _write_json(best_file, best)        # best first, then the CMA state (atomic replacements)
            _write_state(state_file, es.state())
            n_pass = sum(r['passed'] for r in res)
            print(f"gen {es.gen:3d}: best cost this gen {min(costs):9.3f} (passing {n_pass}/{len(res)}); "
                  f"overall best {'PASS' if best['passed'] else 'fail'} cost {best['cost']:.3f} "
                  f"(miss {best['miss']:.3f}, dist {best['dist']:.3f}); sigma {es.sigma:.3f}; {time.time()-t0:.0f} s",
                  flush=True)
    print(f"done: {out}")


if __name__ == '__main__':
    main()
