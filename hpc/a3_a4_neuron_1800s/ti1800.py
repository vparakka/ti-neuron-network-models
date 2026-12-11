"""
ti1800.py: the 2.12 nA run of the TI pyramidal-cell model with 1800 s of TI per simulation, as Slurm GPU jobs on IU's
Quartz or Big Red 200 (written 2026-10-09; see README.md).

It is TI_pyramidal/iinject_2p12_2026_10_08/run_steps5up.py (steps 5-10 of main_gpu.py at
i_inject = 2.12 nA, 60 s of TI) with these changes:
  - TI_DURATION = 1800 s, set at run time in run_grid before run_grid_gpu imports it (the
    field-on dt check keeps its own 1 s of TI);
  - SPIKE_BUFFER = 1800 s / 2 ms refractory period + 1 = 900001, set at run time as in resume_step8.py,
    so the buffer cannot fill;
  - the work is split into jobs that each fit a Slurm time limit:
      prep     steps 1 (cell), 3 (burn-in at 2.12 nA; the burned-in state is saved and used by every later job) and
               5 (field-on dt check; the run stops if it fails)
      task i   i = 0, 1, 2: steps 6, 7, 8 (grids: parallel, perpendicular, parallel + 2.12 nA);
               i >= 3: step 9 (noisy grid) for one chunk of its 25200 simulations, with run_grid_noisy's conditions,
               order, seeds and protocol (each simulation has its own seeds, so a chunk gives the same simulations
               as the whole grid)
      finish   step 9's chunks merged into grid_parallel_noisy.npz (run_grid_noisy's file and fields), then step 10
               figures
Steps 2 (validation) and 4 (Na-removed control) are skipped, as in the 2.12 nA run. model/ holds unchanged copies of
the model files; their sha1 sums are checked against MANIFEST.tsv at every start.

Usage (job.sh runs these; ntasks, status and missing need no GPU):
  ti1800.py check [--chunk N] [--bench-seconds S]   GPU vs CPU self-test, then a timing run with time estimates
  ti1800.py ntasks [--chunk N]                      number of array tasks
  ti1800.py prep RUN_DIR [--chunk N]                steps 1, 3, 5
  ti1800.py task RUN_DIR --index I                  one grid or one noisy-grid chunk
  ti1800.py finish RUN_DIR                          merge, figures
  ti1800.py status RUN_DIR | missing RUN_DIR        progress | indices of tasks without a complete output
--ti and --n-reps (prep, ntasks) change the TI duration and the noisy grid's repetitions; they are for short test
runs only (defaults: 1800 s, 100).
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import pickle
import platform
import socket
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'model')
sys.path.insert(0, MODEL)

I_INJECT = 2.12          # nA: the 2026-10-08 run (40.1 Hz at baseline)
TI_DURATION_S = 1800.0   # s of TI per simulation (request of 2026-10-10; 300.0 in the 2026-10-09 package)
N_REPS = 100             # step 9 as run_steps5up.py: 100 reps, noise 0.05 nA, tau 3.0
NOISE_AMP, NOISE_TAU = 0.05, 3.0
NOISY_CHUNK = 4096       # simulations per noisy-grid task; at 1800 s, 4096 x 900001 doubles = 29.5 GB of spike buffer
                         # (8192, simulator_gpu.MAX_BATCH, would need 59 GB: more than an A100's 40 GB)
SETTLE_NOISY = 0.5       # s, run_grid_noisy's noisy settle
GRID_TASKS = ['grid_parallel', 'grid_perpendicular', 'grid_parallel_baseline']   # steps 6, 7, 8 (their .npz names)
NOISY_FILE = 'grid_parallel_noisy.npz'
# step 9's conditions, as run_grid_gpu.run_grid_noisy (checked against its source in setup())
F1 = 1000.0
NOISY_BEATS = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160], dtype=float)
NOISY_FIELDS = np.arange(0.0, 2.05, 0.1)
NOISY_SOURCE = ["f1 = 1000.0",
                "beat_freqs = np.array([0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160],",
                "f2_values = f1 + beat_freqs",
                "E_fields = np.arange(0.0, 2.05, 0.1)",
                "seed_counter = 1",
                "for i, f2 in enumerate(f2_values):",
                "for j, E in enumerate(E_fields):",
                "for rep in range(n_reps):",
                "orientation=orientation, precision=precision, duration=0.5, i_inject=i_inject, noise_amp=noise_amp,",
                "noise_tau=noise_tau, noise_seeds=seeds)",
                "noise_seeds=[s + 1000000 for s in seeds]",
                "rates[i, j, rep] = compute_firing_rate(res['spike_times'][idx], duration=TI_DURATION)"]


def log(msg=''):
    print(msg, flush=True)


def stamp():
    return time.strftime('%Y%m%d_%H%M%S')


def verify_manifest():
    """sha1 of every model file against MANIFEST.tsv; stops on any difference. Returns the number of files."""
    bad, n = [], 0
    with open(os.path.join(HERE, 'MANIFEST.tsv')) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            name, sha1 = line.rstrip('\n').split('\t')[:2]
            n += 1
            p = os.path.join(MODEL, name)
            if not os.path.isfile(p) or hashlib.sha1(open(p, 'rb').read()).hexdigest() != sha1:
                bad.append(name)
    if bad or n == 0:
        raise SystemExit(f'ti1800.py: model files differ from MANIFEST.tsv: {bad or "no entries"}')
    return n


def setup(ti):
    """Imports the model with TI_DURATION = ti s and SPIKE_BUFFER = ti / refractory period + 1; checks that
    run_grid_noisy still has the conditions of noisy_conditions(). Returns (main_gpu, simulator, run_grid_gpu)."""
    verify_manifest()
    import run_grid as RG0
    RG0.TI_DURATION = float(ti)                  # before run_grid_gpu imports it
    import main_gpu as MG             # imports main, which sets simulator.DT
    import simulator as S
    S.SPIKE_BUFFER = int(math.ceil(float(ti) * 1000.0 / S.REFRACTORY)) + 1
    import run_grid_gpu as RG
    if RG.TI_DURATION != float(ti):
        raise RuntimeError(f'run_grid_gpu.TI_DURATION is {RG.TI_DURATION}, not {ti}')
    src = inspect.getsource(RG.run_grid_noisy)
    missing = [s for s in NOISY_SOURCE if s not in src]
    if missing:
        raise RuntimeError(f'run_grid_noisy no longer matches noisy_conditions(): {missing}')
    return MG, S, RG


def task_names(chunk, n_reps):
    n = len(NOISY_BEATS) * len(NOISY_FIELDS) * n_reps
    return GRID_TASKS + [f'noisy_{k:03d}' for k in range(math.ceil(n / chunk))]


def task_output(run, name):
    if name.startswith('noisy_'):
        return os.path.join(run, 'results', 'noisy_chunks', name + '.npz')
    return os.path.join(run, 'results', name + '.npz')


def complete(path, ti):
    """True if path is a readable .npz of a run with ti s of TI."""
    try:
        with np.load(path, allow_pickle=False) as d:
            return abs(float(d['ti_duration_s']) - float(ti)) < 1e-9
    except Exception:
        return False


def load_settings(run):
    p = os.path.join(run, 'run_settings.json')
    if not os.path.isfile(p):
        raise SystemExit(f'ti1800.py: no run_settings.json in {run} (prep has not run there)')
    with open(p) as f:
        return json.load(f)


def prep_done(run):
    return os.path.isfile(os.path.join(run, 'prep_done.json'))


def load_burn(run):
    with open(os.path.join(run, 'burnin.pkl'), 'rb') as f:
        return pickle.load(f)


def noisy_conditions(n_reps):
    """Step 9's simulations in run_grid_noisy's order (beat, field, rep): f2, E and settle seed of each."""
    f2_values = F1 + NOISY_BEATS
    f2s, Es, seeds = [], [], []
    seed_counter = 1
    for i, f2 in enumerate(f2_values):
        for j, E in enumerate(NOISY_FIELDS):
            for rep in range(n_reps):
                f2s.append(f2)
                Es.append(E)
                seeds.append(seed_counter)
                seed_counter += 1
    return np.array(f2s), np.array(Es), seeds


# ---------------------------------------------------------------------------------------------------------------
def cmd_check(a):
    """Self-test of the GPU code against the CPU code (as part 2 of check_gpu.py, shorter runs), then a
    timing run that estimates each task's time at TI_DURATION_S."""
    MG, S, RG = setup(TI_DURATION_S)
    import numba
    import simulator_gpu as G
    from cell import build_cell, init_state
    dt = S.DT
    info = G.device_info()
    log(f'Host {socket.gethostname()}, Python {platform.python_version()}, numpy {np.__version__}, '
        f'numba {numba.__version__}, numba-cuda {info["numba_cuda"]}')
    log(f'GPU {info["gpu_name"]} (compute capability {info["gpu_cc"]})')
    try:
        from numba import cuda
        log(f'CUDA driver {cuda.cudadrv.driver.driver.get_version()}, CUDA runtime {cuda.runtime.get_version()}')
    except Exception as e:
        log(f'CUDA versions not available: {e}')
    log(f'dt = {dt} ms, SPIKE_BUFFER = {S.SPIKE_BUFFER}, precision {MG.PRECISION}')

    log("\n1. Self-test: GPU 'fp64' (simulator_gpu.run_batch) vs CPU (simulator.run_simulation),"
        " settle then 0.5 s of TI")
    cell = build_cell()
    st0 = init_state(cell)
    cases = [(0.0, 800.0, 0.0, None, 0.1), (20.0, 800.0, 0.0, None, 0.1), (20.0, 205.3, 0.0, None, 0.1),
             (20.0, 2.0, I_INJECT, None, 0.5), (20.0, 1.0, I_INJECT, 7, 0.5)]   # beat Hz, E V/m, nA, seed, settle s
    run_s, ok = 0.5, True
    for beat, E, ii, seed, settle in cases:
        kw = dict(noise_amp=NOISE_AMP, noise_tau=NOISE_TAU) if seed is not None else {}
        c = S.run_simulation(cell, f1=F1, f2=F1 + beat, E_field=0.0, duration=settle, dt=dt, rec_every=0,
                             state=st0.copy(), i_inject=ii, noise_seed=seed, **kw)   # run_simulation overwrites state
        c = S.run_simulation(cell, f1=F1, f2=F1 + beat, E_field=E, duration=run_s, dt=dt, rec_every=0,
                             state=c['final_state'], i_inject=ii,
                             noise_seed=None if seed is None else seed + 1000000, **kw)
        gkw = dict(noise_amp=NOISE_AMP, noise_tau=NOISE_TAU, noise_seeds=[seed]) if seed is not None else {}
        g = G.run_batch(cell, st0[None], f1=F1, f2=F1 + beat, E_field=0.0, precision='fp64', duration=settle,
                        i_inject=ii, **gkw)
        if seed is not None:
            gkw['noise_seeds'] = [seed + 1000000]
        g = G.run_batch(cell, g['final_state'], f1=F1, f2=F1 + beat, E_field=E, precision='fp64', duration=run_s,
                        i_inject=ii, **gkw)
        tc, tg = np.asarray(c['spike_times']), np.asarray(g['spike_times'][0])
        same_n = len(tc) == len(tg)
        dts = float(np.max(np.abs(tc - tg))) * 1e3 if same_n and len(tc) else 0.0
        dv = float(np.max(np.abs(np.asarray(c['final_state'])[:, 0] - g['final_state'][0][:, 0])))
        good = same_n and dts <= dt + 1e-12 and dv <= 1e-6
        ok = ok and good
        log(f'  beat {beat:5.0f} Hz  E {E:6.1f} V/m  I {ii:4.2f} nA  seed {seed}: spikes CPU {len(tc)}, GPU {len(tg)}; '
            f'largest spike-time difference {dts:g} ms; final |dV| {dv:.2g} mV  {"ok" if good else "FAIL"}')
    log(f'  Self-test {"passed" if ok else "FAILED"} (limits: same spike counts, spike times within one dt, '
        f'final |dV| <= 1e-6 mV)')
    if not ok:
        sys.exit(1)

    T = a.bench_seconds
    f2s, Es, seeds = noisy_conditions(N_REPS)
    n_total = len(seeds)
    n = min(a.chunk, n_total)
    n_chunks = math.ceil(n_total / a.chunk)
    log(f'\n2. Timing: {T:g} s of TI per simulation, {MG.PRECISION}; estimates scale this linearly to '
        f'{TI_DURATION_S:g} s')

    def timed(B, noisy, label):
        st = np.repeat(st0[None], B, axis=0)
        kw = dict(i_inject=I_INJECT)
        if noisy:
            kw.update(noise_amp=NOISE_AMP, noise_tau=NOISE_TAU, noise_seeds=[s + 1000000 for s in seeds[:B]])
        f2 = f2s[:B] if noisy else F1 + 20.0
        E = Es[:B] if noisy else 100.0
        t0 = time.time()
        G.run_batch(cell, st, f1=F1, f2=f2, E_field=E, precision=MG.PRECISION, duration=0.001, **kw)  # compiles
        tc = time.time() - t0
        t0 = time.time()
        G.run_batch(cell, st, f1=F1, f2=f2, E_field=E, precision=MG.PRECISION, duration=T, **kw)
        el = time.time() - t0
        log(f'  {label}: {B} simulations x {T:g} s in {el:.1f} s (compile and 1 ms run first: {tc:.1f} s)')
        return el

    t_noisy = timed(n, True, f'noisy-grid chunk, step 9 ({n} sims)')
    t_792 = timed(792, False, 'grid size of step 8 (792 sims)')
    t_360 = timed(360, False, 'grid size of steps 6 and 7 (360 sims)')
    ti = TI_DURATION_S
    est = [('grid_parallel (step 6)', t_360 * (ti + 0.1) / T), ('grid_perpendicular (step 7)', t_360 * (ti + 0.1) / T),
           ('grid_parallel_baseline (step 8)', t_792 * ti / T),
           (f'each noisy chunk (step 9; {n_chunks} chunks of up to {n})', t_noisy * (ti + SETTLE_NOISY) / T)]
    log(f'  Estimated time per task at {ti:g} s of TI (linear extrapolation; plus a few minutes of start-up):')
    for k, v in est:
        log(f'    {k}: about {v / 3600:.1f} h')
    gpu_h = (sum(v for _, v in est[:3]) + n_chunks * est[3][1]) / 3600
    log(f'  GPU hours in all: about {gpu_h:.0f} (estimate; the last noisy chunk is smaller)')
    log(f'  Longest task: about {max(v for _, v in est) / 3600:.1f} h. Set TIME_TASK in config.sh above it (with a '
        f'margin) and within the partition limit (sinfo -p PARTITION -o "%P %l"); if it does not fit, lower NOISY_CHUNK.')


def cmd_ntasks(a):
    print(len(task_names(a.chunk, a.n_reps)))


def cmd_prep(a):
    run = os.path.abspath(a.run_dir)
    if not os.path.isdir(run):
        raise SystemExit(f'ti1800.py: {run} does not exist')
    res = os.path.join(run, 'results')
    os.makedirs(res)                             # exist_ok=False: a run folder is used once
    MG, S, RG = setup(a.ti)
    import numba
    import simulator_gpu as G
    dt = S.DT
    names = task_names(a.chunk, a.n_reps)
    settings = dict(i_inject_nA=I_INJECT, ti_duration_s=float(a.ti), dt_ms=dt, precision=MG.PRECISION,
                    spike_buffer=S.SPIKE_BUFFER, n_reps=a.n_reps, noise_amp=NOISE_AMP, noise_tau=NOISE_TAU,
                    noisy_chunk=a.chunk, tasks=names, steps_run=[1, 3, 5, 6, 7, 8, 9, 10], steps_skipped=[2, 4],
                    source='TI_pyramidal/iinject_2p12_2026_10_08/run_steps5up.py',
                    model_files=verify_manifest(), created=time.strftime('%Y-%m-%d %H:%M:%S'),
                    host=socket.gethostname(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                    python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                    **G.device_info())
    with open(os.path.join(run, 'run_settings.json'), 'x') as f:
        json.dump(settings, f, indent=1)

    log('=' * 60)
    log(f'TI pyramidal cell, i_inject = {I_INJECT} nA, {a.ti:g} s of TI per simulation: prep (steps 1, 3, 5)')
    log(f'  dt = {dt} ms, GPU precision {MG.PRECISION}, SPIKE_BUFFER = {S.SPIKE_BUFFER}, GPU {settings["gpu_name"]}')
    log(f'  run folder {run}; {len(names)} tasks follow')
    log('=' * 60)
    log('\n[1/10] Building cell...')
    cell = MG.build_cell()
    log(f'  {cell["n_comp"]} compartments, {cell["gbar"].shape[1]} channel types')
    log('\n[2/10] Validation: skipped (as the 2.12 nA run)')
    log(f'\n[3/10] Burn-in at {I_INJECT} nA, dt = {dt} ms...')
    t0 = time.time()
    burn = MG.burn_in(cell, I_INJECT, dt)
    log(f'  Settled into indefinite firing after {burn["t_burn"]:.1f} s ({burn["rate_late"]:.1f} Hz, cycle of '
        f'{burn["cycle_p"]} spike(s)); {time.time() - t0:.1f}s')
    tmp = os.path.join(run, 'burnin.pkl.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(burn, f)
    os.replace(tmp, os.path.join(run, 'burnin.pkl'))
    log('\n[4/10] Na-removed control: skipped (as the 2.12 nA run)')
    log(f'\n[5/10] Field-on dt check at dt = {dt} ms...')
    chk = MG.check_dt_field_on(dt, i_inject=I_INJECT, start_state=burn['state'], n_workers=10, outdir=res)
    if not chk['passed']:
        raise RuntimeError(f"Field-on dt check failed at dt = {dt} ms; see the table above and {chk['file']}")
    if MG.PRECISION == 'mixed':
        log("\n[5b/10] Precision check of the GPU's 'mixed' precision against 'fp64'...")
        pc = MG.precision_check(dt, I_INJECT, burn['state'], outdir=res)
        if not pc['passed']:
            raise RuntimeError(f"Precision check failed; see the table above and {pc['file']}.")
    with open(os.path.join(run, 'prep_done.json'), 'x') as f:
        json.dump(dict(t_burn_s=float(burn['t_burn']), rate_late_hz=float(burn['rate_late']),
                       cycle_p=int(burn['cycle_p']), dt_check_passed=True,
                       finished=time.strftime('%Y-%m-%d %H:%M:%S')), f, indent=1)
    log(f'\nprep done; tasks: {", ".join(f"{i} {n}" for i, n in enumerate(names))}')


def noisy_chunk(run, st, k, MG, RG, burn):
    """Simulations k*chunk to (k+1)*chunk - 1 of run_grid_noisy, with its code applied to that slice."""
    import simulator_gpu as G
    from cell import build_cell
    from analysis import compute_firing_rate
    n_reps, chunk, ii = st['n_reps'], st['noisy_chunk'], st['i_inject_nA']
    amp, tau = st['noise_amp'], st['noise_tau']
    f2s, Es, seeds = noisy_conditions(n_reps)
    total = len(seeds)
    lo, hi = k * chunk, min(total, (k + 1) * chunk)
    log(f'Noisy grid search (GPU): parallel + {ii:.3f} nA + noise {amp} nA, simulations {lo}-{hi - 1} of {total} '
        f'({n_reps} reps/condition), {RG.TI_DURATION:g} s each')
    cell = build_cell()
    st0 = np.asarray(burn['state'])
    t0 = time.time()
    settle = G.run_batch(cell, np.repeat(st0[None], hi - lo, axis=0), f1=F1, f2=f2s[lo:hi], E_field=0.0,
                         orientation='parallel', precision=MG.PRECISION, duration=SETTLE_NOISY, i_inject=ii,
                         noise_amp=amp, noise_tau=tau, noise_seeds=seeds[lo:hi])
    res = G.run_batch(cell, settle['final_state'], f1=F1, f2=f2s[lo:hi], E_field=Es[lo:hi], orientation='parallel',
                      precision=MG.PRECISION, duration=RG.TI_DURATION, i_inject=ii, noise_amp=amp, noise_tau=tau,
                      noise_seeds=[s + 1000000 for s in seeds[lo:hi]], progress_s=RG.PROGRESS_S,
                      label=f'noisy chunk {k}')
    elapsed = time.time() - t0
    log(f'  Completed in {elapsed:.1f}s ({elapsed / (hi - lo) * 1000:.1f} ms/sim)')
    spikes = res['spike_times']
    out = task_output(run, f'noisy_{k:03d}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + '.tmp.npz'
    np.savez(tmp, lo=lo, hi=hi, rates=np.array([compute_firing_rate(s, duration=RG.TI_DURATION) for s in spikes]),
             n_spikes=np.array([len(s) for s in spikes]), spike_time_sum=np.array([float(np.sum(s)) for s in spikes]),
             ti_duration_s=RG.TI_DURATION, n_reps=n_reps, noisy_chunk=chunk, gpu_seconds=elapsed, **G.device_info())
    os.replace(tmp, out)
    log(f'  Saved: {out}')


def cmd_task(a):
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    if not prep_done(run):
        raise SystemExit(f'ti1800.py: prep has not finished in {run}')
    names = st['tasks']
    if not 0 <= a.index < len(names):
        raise SystemExit(f'ti1800.py: task index {a.index} is not in 0-{len(names) - 1}')
    name, ti = names[a.index], st['ti_duration_s']
    out = task_output(run, name)
    log(f'Task {a.index} of {run}: {name} ({ti:g} s of TI)')
    if complete(out, ti):
        log(f'  already complete: {out}')
        return
    if os.path.exists(out):
        os.replace(out, f'{out}.incomplete_{stamp()}')
    MG, S, RG = setup(ti)
    if (MG.PRECISION, S.SPIKE_BUFFER, S.DT) != (st['precision'], st['spike_buffer'], st['dt_ms']):
        raise RuntimeError('precision, SPIKE_BUFFER or dt differ from run_settings.json')
    burn = load_burn(run)
    res = os.path.join(run, 'results')
    t0 = time.time()
    if name == 'grid_parallel':
        log('\n[6/10] Grid search — parallel orientation (GPU)...')
        RG.run_grid(orientation='parallel', outdir=res, precision=MG.PRECISION)
    elif name == 'grid_perpendicular':
        log('\n[7/10] Grid search — perpendicular orientation (GPU)...')
        RG.run_grid(orientation='perpendicular', outdir=res, precision=MG.PRECISION)
    elif name == 'grid_parallel_baseline':
        log('\n[8/10] Grid search — parallel + baseline current (from the burned-in state, GPU)...')
        RG.run_grid_with_current(i_inject=st['i_inject_nA'], orientation='parallel', outdir=res,
                                 start_state=burn['state'], burn_info=burn, precision=MG.PRECISION)
    else:
        log(f'\n[9/10] Noisy grid search, {name} (ultra-low field; from the burned-in state, GPU)...')
        noisy_chunk(run, st, int(name.split('_')[1]), MG, RG, burn)
    if not complete(out, ti):
        raise RuntimeError(f'{out} was not written')
    log(f'  {name}: {time.time() - t0:.1f}s')


def merge_noisy(run, st, MG, RG, burn, outfile):
    """Step 9's chunks in order -> rates (beat, field, rep), saved with run_grid_noisy's fields plus chunk details."""
    n_reps, chunk = st['n_reps'], st['noisy_chunk']
    total = len(NOISY_BEATS) * len(NOISY_FIELDS) * n_reps
    rates, secs, gpus = [], [], []
    for name in [n for n in st['tasks'] if n.startswith('noisy_')]:
        k = int(name.split('_')[1])
        with np.load(task_output(run, name)) as d:
            if (int(d['lo']), int(d['hi'])) != (k * chunk, min(total, (k + 1) * chunk)) or int(d['n_reps']) != n_reps:
                raise RuntimeError(f'{name}: simulations {int(d["lo"])}-{int(d["hi"])} do not match chunk {k}')
            rates.append(d['rates'])
            secs.append(float(d['gpu_seconds']))
            gpus.append(str(d['gpu_name']))
    rates = np.concatenate(rates)
    if rates.size != total:
        raise RuntimeError(f'{rates.size} noisy-grid rates, expected {total}')
    rates = rates.reshape(len(NOISY_BEATS), len(NOISY_FIELDS), n_reps)   # run_grid_noisy's order
    RG._save(outfile, beat_freqs=NOISY_BEATS, E_fields=NOISY_FIELDS, rates=rates, f1=F1, orientation='parallel',
             precision=MG.PRECISION, i_inject=st['i_inject_nA'], noise_amp=st['noise_amp'], noise_tau=st['noise_tau'],
             n_reps=n_reps, burned_in=True, gpu_seconds=float(np.sum(secs)), **RG._burnin_fields(burn),
             noisy_chunk=chunk, chunk_gpu_seconds=np.array(secs), chunk_gpu_names=np.array(gpus))
    log(f'Merged {len(secs)} noisy-grid chunks into {outfile}')


def cmd_finish(a):
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    ti, names = st['ti_duration_s'], st['tasks']
    missing = [i for i, n in enumerate(names) if not complete(task_output(run, n), ti)]
    if not prep_done(run) or missing:
        raise SystemExit(f'ti1800.py: {run} is not ready: prep done {prep_done(run)}, tasks without output {missing} '
                         f'(./submit.sh missing {run})')
    MG, S, RG = setup(ti)
    burn = load_burn(run)
    res = os.path.join(run, 'results')
    noisy_file = os.path.join(res, NOISY_FILE)
    if complete(noisy_file, ti):
        log(f'Merged noisy grid already there: {noisy_file}')
    else:
        merge_noisy(run, st, MG, RG, burn, noisy_file)
    figdir = os.path.join(run, f'figures_{stamp()}')
    os.makedirs(figdir)
    log('\n[10/10] Generating figures...')
    cell = MG.build_cell()
    MG.generate_all_figures(cell, task_output(run, 'grid_parallel'), task_output(run, 'grid_perpendicular'),
                            task_output(run, 'grid_parallel_baseline'), noisy_file, i_inject=st['i_inject_nA'],
                            start_state=burn['state'], figdir=figdir)
    log('\n' + '=' * 60)
    log('Pipeline complete!')
    log(f'  Results: {res}/')
    log(f'  Figures: {figdir}/')
    log('=' * 60)


def cmd_status(a):
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    ti = st['ti_duration_s']
    log(f'{run}: {st["i_inject_nA"]} nA, {ti:g} s of TI, dt {st["dt_ms"]} ms, {len(st["tasks"])} tasks '
        f'(GPU at prep: {st.get("gpu_name")})')
    log(f'  prep: {"done" if prep_done(run) else "not done"}')
    for i, n in enumerate(st['tasks']):
        log(f'  task {i:3d}  {n:24s} {"done" if complete(task_output(run, n), ti) else "-"}')
    log(f'  merged noisy grid: {"done" if complete(os.path.join(run, "results", NOISY_FILE), ti) else "-"}')
    figs = sorted(d for d in os.listdir(run) if d.startswith('figures_'))
    log(f'  figures: {", ".join(figs) if figs else "-"}')


def cmd_missing(a):
    run = os.path.abspath(a.run_dir)
    st = load_settings(run)
    if not prep_done(run):
        raise SystemExit(f'ti1800.py: prep has not finished in {run}; start a new run (./submit.sh run)')
    print(','.join(str(i) for i, n in enumerate(st['tasks']) if not complete(task_output(run, n), st['ti_duration_s'])))


def main():
    p = argparse.ArgumentParser(description='2.12 nA run of the TI pyramidal-cell model with 1800 s of TI, as Slurm '
                                'GPU jobs (see the docstring and README.md)')
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--chunk', type=int, default=NOISY_CHUNK)
    c.add_argument('--bench-seconds', type=float, default=2.0)
    c = sub.add_parser('ntasks')
    c.add_argument('--chunk', type=int, default=NOISY_CHUNK)
    c.add_argument('--n-reps', type=int, default=N_REPS)
    c = sub.add_parser('prep')
    c.add_argument('run_dir')
    c.add_argument('--chunk', type=int, default=NOISY_CHUNK)
    c.add_argument('--ti', type=float, default=TI_DURATION_S, help='s of TI (test runs only)')
    c.add_argument('--n-reps', type=int, default=N_REPS, help='noisy-grid repetitions (test runs only)')
    c = sub.add_parser('task')
    c.add_argument('run_dir')
    c.add_argument('--index', type=int, required=True)
    for name in ('finish', 'status', 'missing'):
        sub.add_parser(name).add_argument('run_dir')
    a = p.parse_args()
    if getattr(a, 'chunk', 1) < 1:
        p.error('--chunk must be at least 1')
    dict(check=cmd_check, ntasks=cmd_ntasks, prep=cmd_prep, task=cmd_task, finish=cmd_finish, status=cmd_status,
         missing=cmd_missing)[a.cmd](a)


if __name__ == '__main__':
    main()
