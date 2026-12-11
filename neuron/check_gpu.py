"""
Checks the GPU code of 2026-10-07 against the original CPU code (writes check.log and the checks' .npz files to a
new folder repo/runs/gpu_check_<stamp>/):
  1  white noise: the GPU generator vs np.random.RandomState(seed).randn
  2  1 s and 3  60 s runs as run_grid's protocols: CPU (simulator.run_simulation) vs GPU 'fp64' and
     'mixed' (simulator_gpu.run_batch)
  4  Na-removed control on the GPU (checks_gpu) vs the CPU control of the 2026-10-06 pipeline run
  5  dt check on the GPU vs the CPU dt check of the 2026-10-06 run (same burn-in, recomputed here on the CPU)
  6  precision check, 'mixed' vs 'fp64', 60 s of TI
Run:  NUMBA_CACHE_DIR=$(mktemp -d) python -B check_gpu.py   (GPU environment: environment/README.md)
"""
import os
import sys
import time
import multiprocessing as mp

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DT, I_INJ = 0.005, 0.2   # main.DT and I_INJECT
REF = os.path.join(os.path.dirname(HERE), 'results', 'neuron', 'cpu_reference_20261006')   # from the CPU pipeline run of 2026-10-06 (1 s of TI)


def _cpu(args):
    from cell import build_cell, init_state
    from simulator import run_simulation
    beat, E, i_inj, settle, run, seed = args
    cell = build_cell()
    kw = dict(noise_amp=0.05, noise_tau=3.0) if seed is not None else {}
    st = run_simulation(cell, f1=1000.0, f2=1000.0 + beat, E_field=0.0, duration=settle, dt=DT, rec_every=0,
                        state=init_state(cell), i_inject=i_inj, noise_seed=seed, **kw)['final_state']
    r = run_simulation(cell, f1=1000.0, f2=1000.0 + beat, E_field=E, duration=run, dt=DT, rec_every=0, state=st,
                       i_inject=i_inj, noise_seed=None if seed is None else seed + 1000000, **kw)
    return r['spike_times'], r['final_state']


def _gpu(cases, run, prec):
    import simulator_gpu as G
    from cell import build_cell, init_state
    cell = build_cell()
    out = [None] * len(cases)
    groups = {}
    for k, c in enumerate(cases):
        groups.setdefault((c[3], c[5] is not None), []).append(k)
    for (settle, noisy), ks in groups.items():
        C = [cases[k] for k in ks]
        kw = dict(f1=1000.0, f2=1000.0 + np.array([c[0] for c in C]), dt=DT, i_inject=np.array([c[2] for c in C]),
                  precision=prec)
        if noisy:
            kw.update(noise_amp=0.05, noise_tau=3.0)
        s = G.run_batch(cell, np.repeat(init_state(cell)[None], len(C), 0), E_field=0.0, duration=settle,
                        noise_seeds=[c[5] for c in C] if noisy else None, **kw)
        r = G.run_batch(cell, s['final_state'], E_field=np.array([c[1] for c in C]), duration=run,
                        noise_seeds=[c[5] + 1000000 for c in C] if noisy else None, **kw)
        for n, k in enumerate(ks):
            out[k] = (r['spike_times'][n], r['final_state'][n])
    return out


def main():
    outdir = os.path.join(os.path.dirname(HERE), 'runs', f'gpu_check_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(outdir)
    logf = open(os.path.join(outdir, 'check.log'), 'w')

    def log(m):
        print(m, flush=True)
        logf.write(m + '\n')
        logf.flush()

    one = [(b, E, 0.0, 0.1, None) for b in (0.0, 20.0, 150.0) for E in (10.0, 205.3, 800.0)]
    one += [(20.0, E, I_INJ, 0.5, None) for E in (0.0, 2.0, 10.0, 800.0)]
    one += [(20.0, E, I_INJ, 0.5, s) for E, s in ((0.0, 1), (1.0, 2), (2.0, 3))]
    sixty = [(0.0, 800.0, 0.0, 0.1, None), (20.0, 10.0, I_INJ, 0.5, None), (20.0, 1.0, I_INJ, 0.5, 2)]
    sets = [('1 s', 1.0, [c[:4] + (None, c[4]) for c in one]), ('60 s', 60.0, [c[:4] + (None, c[4]) for c in sixty])]
    t0 = time.time()
    with mp.get_context('fork').Pool(10) as pool:   # CPU runs first: the pool forks before CUDA starts
        cpu = {tag: pool.map(_cpu, [(c[0], c[1], c[2], c[3], run, c[5]) for c in cases]) for tag, run, cases in sets}
    log(f'CPU runs: {time.time() - t0:.0f} s on 10 processes')

    import simulator_gpu as G
    from cell import build_cell
    log(f'GPU: {G.device_info()}')
    seeds = [1, 2, 25200, 1000001, 1025200]
    w = G.gpu_randn(seeds, 300000)
    d = max(np.abs(w[j] - np.random.RandomState(sd).randn(300000)).max() for j, sd in enumerate(seeds))
    log(f'1  white noise, seeds {seeds}, 300000 samples each: largest difference from RandomState.randn {d:.2e}')
    for n, (tag, run, cases) in enumerate(sets):
        log(f'{n + 2}  {tag} runs (CPU vs GPU):')
        for prec in ('fp64', 'mixed'):
            t0 = time.time()
            gpu = _gpu(cases, run, prec)
            for c, (sc, fc), (sg, fg) in zip(cases, cpu[tag], gpu):
                m = min(len(sc), len(sg))
                dts = np.abs(sc[:m] - sg[:m]).max() * 1e3 if m else 0.0
                log(f'  {prec:5s} beat {c[0]:5g} Hz E {c[1]:6g} V/m I {c[2]:.1f} nA seed {c[5]}: spikes CPU {len(sc)}, '
                    f'GPU {len(sg)}; largest spike-time difference {dts:.3g} ms; final |dV| '
                    f'{np.abs(fc[:, 0] - fg[:, 0]).max():.2g} mV')
            log(f'  {prec}: GPU {time.time() - t0:.0f} s')

    import checks_gpu as CG
    log('4  Na-removed control on the GPU vs the CPU control of 2026-10-06:')
    t0 = time.time()
    ctl = CG.na_removed_control(I_INJ, DT, outdir=outdir)
    ref = np.load(os.path.join(REF, 'na_removed_control.npz'))
    log(f'  passed {ctl["passed"]}; counts equal to CPU: {np.array_equal(ctl["counts"], ref["counts"])}; largest '
        f'|vmax difference| {np.abs(ctl["vmax"] - ref["vmax"]).max():.2g} mV; {time.time() - t0:.0f} s '
        f'(CPU: {float(ref["elapsed_s"]):.0f} s)')

    from burnin import burn_in
    t0 = time.time()
    burn = burn_in(build_cell(), I_INJ, DT)
    log(f'5  burn-in (CPU, {time.time() - t0:.0f} s); dt check on the GPU vs the CPU dt check of 2026-10-06:')
    t0 = time.time()
    chk = CG.check_dt_field_on(DT, i_inject=I_INJ, start_state=burn['state'], outdir=outdir)
    ref = np.load(os.path.join(REF, 'dtcheck_field_on.npz'))
    keys = ['a_n_ref', 'a_n_ref_shift', 'a_n_dt', 'b_n_ref', 'b_n_ref_shift', 'b_n_dt', 'b_n0_ref', 'b_n0_dt']
    same = {k: bool(np.array_equal(chk[k], ref[k])) for k in keys}
    log(f'  passed {chk["passed"]}; counts equal to CPU: {same}; {time.time() - t0:.0f} s '
        f'(CPU: {float(ref["elapsed_s"]):.0f} s)')

    log('6  precision check (mixed vs fp64, 60 s of TI):')
    pc = CG.precision_check(DT, I_INJ, burn['state'], outdir=outdir)
    log(f'  passed {pc["passed"]}; {pc["elapsed_s"]:.0f} s; table in the console output, data in {pc["file"]}')
    logf.close()


if __name__ == '__main__':
    main()
