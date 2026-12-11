"""
Resume of run_steps5up.py at step 8 (2026-10-08). The first run (results_20261008_154221/, log
run_20261008_154221.log) finished steps 3, 5, 6 and 7, then stopped in step 8 with "spike buffer full (more than
SPIKE_BUFFER spikes in one simulation)": at 2.12 nA plus the TI field, at least one 60 s simulation counted more than
10000 spikes.
The one change: simulator.SPIKE_BUFFER is set at run time (the file is unchanged) to the largest count the
detector can give in one call, ceil(TI duration / REFRACTORY) + 1 = 60000 ms / 2 ms + 1 = 30001, so it cannot fill.
Spike times are unchanged by the buffer size. Steps 1 and 3 are rerun (deterministic; the burn-in result is printed to
compare with the first run's log), steps 6-7 are taken from results_20261008_154221/, and steps 8-10 run as in
run_steps5up.py. Outputs go to new folders results_<stamp>/ and figures_<stamp>/ in repo/runs/a3_neuron_2p12nA_60s/.
Run with resume_step8.sh.
"""
import os
import sys
import time
import json
import math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runs', 'a3_neuron_2p12nA_60s')   # outputs: repo/runs/a3_neuron_2p12nA_60s/
TI = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'neuron')   # repo/neuron
sys.path.insert(0, TI)

import main_gpu as MG  # noqa: E402
from main_gpu import simulator, build_cell, generate_all_figures, burn_in, N_STEPS, PRECISION  # noqa: E402
import run_grid_gpu as RG  # noqa: E402

I_INJECT = 2.12  # nA (user, 2026-10-08)
FIRST_RUN = (os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else   # the run that stopped in step 8
             sys.exit('usage: resume_step8.py <results folder of the run_steps5up.py run>'))
SPIKE_BUFFER = int(math.ceil(RG.TI_DURATION * 1000.0 / simulator.REFRACTORY)) + 1
simulator.SPIKE_BUFFER = SPIKE_BUFFER


def main():
    stamp = time.strftime('%Y%m%d_%H%M%S')
    resultsdir = os.path.join(RUNS_DIR, f'results_{stamp}')
    figdir = os.path.join(RUNS_DIR, f'figures_{stamp}')
    os.makedirs(resultsdir)
    os.makedirs(figdir)
    dt, i_inject = simulator.DT, I_INJECT
    par_file = os.path.join(FIRST_RUN, 'grid_parallel.npz')
    perp_file = os.path.join(FIRST_RUN, 'grid_perpendicular.npz')
    json.dump({'dt_ms': dt, 'i_inject_nA': i_inject, 'precision': PRECISION, 'spike_buffer': SPIKE_BUFFER,
               'steps_run': [1, 3, 8, 9, 10], 'steps_5_6_7_from': FIRST_RUN, 'main_gpu': MG.__file__},
              open(os.path.join(resultsdir, 'run_settings.json'), 'w'), indent=1)

    print("=" * 60)
    print("Resume at step 8 of run_steps5up (main_gpu at i_inject = 2.12 nA)")
    print(f"  dt = {dt} ms, i_inject = {i_inject} nA, GPU precision: {PRECISION}, SPIKE_BUFFER = {SPIKE_BUFFER}")
    print(f"  steps 5-7 from {FIRST_RUN}")
    print("=" * 60)

    print(f"\n[1/{N_STEPS}] Building cell...")
    cell = build_cell()

    print(f"\n[3/{N_STEPS}] Burn-in at {i_inject} nA, dt = {dt} ms (first run: 40.0 s, 40.2 Hz, cycle of 3)...")
    t0 = time.time()
    burn = burn_in(cell, i_inject, dt)
    print(f"  Settled into indefinite firing after {burn['t_burn']:.1f} s "
          f"({burn['rate_late']:.1f} Hz, cycle of {burn['cycle_p']} spike(s)); {time.time()-t0:.1f}s")

    print(f"\n[8/{N_STEPS}] Grid search — parallel + baseline current (from the burned-in state, GPU)...")
    t0 = time.time()
    baseline_file = RG.run_grid_with_current(i_inject=i_inject, orientation='parallel', outdir=resultsdir,
                                             start_state=burn['state'], burn_info=burn, precision=PRECISION)
    print(f"  Baseline current grid: {time.time()-t0:.1f}s")

    print(f"\n[9/{N_STEPS}] Noisy grid search (ultra-low field, 100 reps; from the burned-in state, GPU)...")
    t0 = time.time()
    noisy_file = RG.run_grid_noisy(i_inject=i_inject, noise_amp=0.05, noise_tau=3.0, n_reps=100,
                                   orientation='parallel', outdir=resultsdir,
                                   start_state=burn['state'], burn_info=burn, precision=PRECISION)
    print(f"  Noisy grid: {time.time()-t0:.1f}s")

    print(f"\n[10/{N_STEPS}] Generating figures...")
    generate_all_figures(cell, par_file, perp_file, baseline_file, noisy_file,
                         i_inject=i_inject, start_state=burn['state'], figdir=figdir)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"  Results: {resultsdir}/ (steps 6-7: {FIRST_RUN}/)")
    print(f"  Figures: {figdir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
