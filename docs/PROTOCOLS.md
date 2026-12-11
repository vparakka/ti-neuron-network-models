# Running the protocols

Commands are run from the repository root after the setup in the [README](../README.md). Three Python environments
are used ([environment/README.md](../environment/README.md)); below, `python3` is the CPU environment (the GPU
environment also works), `$GPY` the Python of the GPU environment and `$NRN` the folder of the NEURON environment.
Scripts that use Numba need `NUMBA_CACHE_DIR` set to a temporary folder; the commands set it with `C=$(mktemp -d)`.

Outputs go to new time-stamped folders, mostly under `runs/` (not tracked); a script whose output folder exists
refuses to start. The paper's outputs are in `results/`, named in each section. The protocol codes (A1–A8, B1–B4)
are those of the paper's Table 2; [PAPER_MAP.md](PAPER_MAP.md) lists the figures and tables they produce.

## Neuron model

### A1 and A2: 60-s grids without current and at 0.2000 nA (one GPU)

```bash
PYTHON=$GPY bash experiments/a1_a2_neuron_60s/run_figures_gpu.sh
```

Runs `neuron/main_gpu.py` detached (log in `runs/a1_a2_neuron_60s/`): 1 build the cell; 2 validation against Hay et
al. 2011, Table 1; 3 burn-in at 0.2000 nA; 4 Na-removed control (the spike detector must count nothing); 5 field-on
time-step check and 5b precision check of the GPU; 6 and 7 the grids of beat frequency × field without injected
current, parallel and perpendicular (A1); 8 the grid at 0.2000 nA from the burned-in state (A2 without noise); 9 the
noisy grid, 100 repetitions per point (A2 with noise); 10 figures. Outputs: `runs/results_gpu_<stamp>/` and
`runs/figures_gpu_<stamp>/`. The same pipeline on the CPU is `neuron/main.py`.

Numbers quoted in the paper (run A5 first: they use the burned-in state that `paper2_main.py` saves):

```bash
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B analysis/numbers_paper1.py runs/results_gpu_<stamp>
```

writes `numbers_paper1.json` into that folder. Paper: `results/neuron/a1_a2_60s/` (the numbers and the step-9 noisy
grid).

Figure 3 of the 0.2000-nA pipeline as in the paper (middle panel at 215 V/m):
`C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B analysis/fig3_final.py`. It checks every trace against
`results/neuron/fig3/fig3_215Vm_traces_20261120_100914.npz` and writes `runs/figures/fig3_215Vm_<stamp>/`.

### A3: 2.12 nA (about 40 Hz at baseline)

60 s, one GPU: steps 5–10 of the pipeline at 2.12 nA.

```bash
PYTHON=$GPY bash experiments/a3_neuron_2p12nA_60s/run_steps5up.sh
```

In the paper's run, step 8 stopped with `spike buffer full`; `resume_step8.sh` repeats steps 1 and 3, takes steps 6
and 7 from the first run and runs steps 8–10 with a spike buffer that cannot fill (the spike times do not depend on
the buffer size):

```bash
PYTHON=$GPY bash experiments/a3_neuron_2p12nA_60s/resume_step8.sh runs/a3_neuron_2p12nA_60s/results_<stamp>
```

Outputs: `runs/a3_neuron_2p12nA_60s/results_<stamp>/`, `figures_<stamp>/`. Paper: `results/neuron/a3_60s/` (the step-9
noisy grid).

The noisy designs at 5 and 30 min ran on a cluster: packages `hpc/a3_neuron_300s` and `hpc/a3_a4_neuron_1800s`
(see [Cluster packages](#cluster-packages)). Paper: `results/neuron/ti300/` and `results/neuron/ti1800/` (run
settings and step-9 noisy grids).

### A4: 30 min at 0, 0.5 and 1 V/m

The 0, 0.5 and 1 V/m points of the 30-min run of `hpc/a3_a4_neuron_1800s` (20-Hz beat; one noise-free and 100 noisy
simulations per field). `results/neuron/ti1800/reference_noaxon_1800s.json` holds the noise-free spike trains of that
run that A7 compares with.

### A5: mechanism at 1, 10 and 100 V/m

```bash
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B experiments/a5_mechanism/paper2_main.py      # writes runs/paper2/
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B analysis/numbers_paper2.py
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B analysis/numbers_paper2_addendum.py
```

The two numbers scripts write `numbers_paper2.json` and `numbers_paper2_addendum.json` into `runs/paper2/`. Paper:
`results/neuron/a5_mechanism/`.

### A6: 40-Hz firing with and without the axon arbor (CPU, 10 s per field)

`arbor/run_40hz.sh OUTDIR NPROC TASKFILE` runs the lines of a task file in parallel (`ti_arbor_40hz.py`; modes in its
docstring). The task files in `experiments/a6_arbor_40hz/` list every run of the paper's A6 folder, one line per
output in `results/arbor/ti40hz/` (11 rate-current runs, 16 burn-ins, 42 field runs):

```bash
bash arbor/run_40hz.sh runs/a6_fi 8 experiments/a6_arbor_40hz/tasks_fi.txt         # rate vs current (bracketing)
bash arbor/run_40hz.sh runs/a6_burn 8 experiments/a6_arbor_40hz/tasks_burn.txt     # burn-ins at currents near 40 Hz
bash arbor/run_40hz.sh runs/a6_fields 8 experiments/a6_arbor_40hz/tasks_fields.txt # 21 fields, 0-800 V/m
```

`tasks_fields.txt` starts from the burned-in states of the paper's run, `results/arbor/ti40hz/state_none_2.120000.npz`
(no arbor, 2.12 nA) and `state_arbor_2.090000.npz` (arbor, 2.09 nA); to start from your own burn-ins, change those
paths (they are relative to `arbor/`). Paper: `results/arbor/ti40hz/` (every JSON output).

### A7: 30 min with the axon arbor

Package `hpc/a7_arbor_1800s` (53 runs; 28.7 H100 GPU-hours in the paper). Its `tools/validate_10s.py` (modes `gpu`,
`cpu` and `compare`, in its docstring) compares the GPU solver with the CPU solver over 10 s; `compare` also reads
the A6 field runs from `TI40HZ_DIR` (for example a copy of `results/arbor/ti40hz/`). Paper:
`results/arbor/validate_10s/`. Analysis:

```bash
ARBOR1800_RUN=<A7 run> ARBOR1800_PKG=<A7 package> TI1800_RUN=<A4 run> \
TI40HZ_DIR=results/arbor/ti40hz VALIDATE10S_DIR=results/arbor/validate_10s \
python3 -B analysis/analyze_ti_arbor1800.py [--out OUTDIR]
```

`TI40HZ_DIR` and `VALIDATE10S_DIR` can name your own A6 and `validate_10s` outputs instead. Paper:
`results/arbor/a7_analysis/` (paper's runs: A7 `run_20261124_001227`, A4 `run_20261010_221724`).

### A8: yardstick, intact Blue Brain cells (NEURON)

```bash
NRN_PYTHON=$NRN/bin/python bash arbor/run_yardstick.sh runs/a8_yardstick
```

Two cells × {axon, stub, none} × {parallel, perpendicular}, six at a time. Paper: `results/arbor/yardstick/` (logs).

## Network model

### B1: 60 s, noise-free and noisy, no STDP

Package `hpc/b1_network_60s` (2226 simulations, 60.2 H100 GPU-hours in the paper). Analysis:

```bash
MPLCONFIGDIR=$(mktemp -d) python3 -B analysis/analyze_tinet60.py <B1 run> [OUT_BASE]
```

Paper: `results/network/b1_analysis/` (paper's run: `run_20261026_214010`).

### B2: STDP, 3 min, log sweep 0.1–1000 V/m; repetitions at 0, 0.5 and 1 V/m

Packages `hpc/b2_network_stdp_180s` (the sweep, 100 noisy simulations per field) and `hpc/b2_network_stdp_reps`
(further repetitions at 0, 0.5 and 1 V/m, pooled with the sweep's to 1600 per field). Analyses:

```bash
C=$(mktemp -d) NUMBA_CACHE_DIR=$C MPLCONFIGDIR=$C python3 -B analysis/analyze_tinet_stdp.py <B2 run> [OUT_BASE]
python3 -B pool_reps.py <reps run>     # in the assembled reps package, after ./submit.sh finish
```

`analyze_tinet_stdp.py` also reads the B1 analysis and run if `TINET60_ANALYSIS` and `TINET60_RUN` name them.
Paper: `results/network/b2_analysis/` (run `run_20261028_154109`) and `results/network/b2_reps_pooled/` (run
`run_20261101_214242`).

### B3 and B4: 30 min, STDP on and off, chaos test

Package `hpc/b3_b4_network_1800s_pair` (`./submit.sh pair`). Analysis:

```bash
PAIR_RUN_ON=<run, STDP on> PAIR_RUN_OFF=<run, STDP off> STDP_RUN=<B2 run> TI1800_RUN=<A4 run> \
MPLCONFIGDIR=$(mktemp -d) python3 -B analysis/analyze_tinet_1800s_pair.py
```

Optional: `PAIR_DUP_RUN` and `REPS_RUN` (a duplicate run of the paper, compared with the B2 repetitions). Writes
`runs/tinet_1800s_pair_analysis_<stamp>/`. Paper: `results/network/b3_b4_analysis/` (runs
`run_20261106_155313_stdp_on` and `_stdp_off`).

## Cluster packages

Each folder of `hpc/` holds a package's own files: its driver, `config.sh`, `job.sh`, `submit.sh`, `setup_env.sh`,
`requirements.txt` and `README.md`. Assemble a package, copy it to the cluster and follow its README:

```bash
python3 hpc/make_package.py b1_network_60s /path/to/new_folder    # model/ and MANIFEST.tsv from the repository
# on the cluster: fill in config.sh (account, partition, e-mail), then
bash setup_env.sh
./submit.sh check      # self-test on one GPU; then ./submit.sh run (other modes in the README)
```

The network packages need `network/setup_network.sh` first (they ship `network/data/spec_NET.npz`), and the arbor
package needs `arbor/setup_arbor.sh`.

| Package | Protocol | `submit.sh` modes |
|---|---|---|
| `a3_neuron_300s` | A3, 5 min | check, run, missing |
| `a3_a4_neuron_1800s` | A3, 30 min; A4 | check, run, missing |
| `a7_arbor_1800s` | A7 | check, run, missing, task, finish, status |
| `b1_network_60s` | B1 | check, run, missing, extend |
| `b2_network_stdp_180s` | B2 sweep | check, run, missing, finish, extend |
| `b2_network_stdp_reps` | B2 repetitions | check, run, missing, finish, extend, reps |
| `b3_b4_network_1800s_pair` | B3, B4 | check, run, missing, finish, extend, reps, pair |

## Methods

### Neuron: tuning and validation

The tuned factors are in `neuron/conductances.py` (`TUNED`); they equal those of the stage-2 best candidate,
`results/neuron/retune/tune_20261002_184032/best.json`. The two CMA-ES stages of the paper, with the settings
recorded in their `settings.json`:

```bash
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B neuron/tune.py --stage bac --dt 0.01 --sigma0 0.3 --generations 80 \
    --x0 results/neuron/retune/bacmap_20261002/x0_from_bacmap.json
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B neuron/tune.py --stage dual --dt 0.01 --sigma0 0.2 --generations 60 \
    --x0 <stage-1 folder>/best.json
```

Outputs: `runs/hay_retune/`. Validation against Hay et al. 2011 (Table 1) is step 2 of the pipeline (A1).

The paper's validation logs are in `results/neuron/retune/validation/`: the tuned neuron at the four time steps of
section 2.3 (`validate_tuned_dt<dt>.log`; worst gated feature 2.63–2.65 SD from the mean, reference current
0.3818 nA) and Hay's values without tuning at 0.01 and 0.005 ms (`untuned.log`; 11 gated features fail). To redo
them (20 s to 2 min per run on one core; logs in `runs/validation/`):

```bash
mkdir -p runs/validation
for dt in 0.0025 0.005 0.01 0.02; do
C=$(mktemp -d) NUMBA_CACHE_DIR=$C PYTHONPATH=neuron python3 -B - $dt > runs/validation/validate_tuned_dt$dt.log <<'EOF'
import sys, conductances as C, validate as V
print('TUNED:', C.TUNED)
res = V.run_all(float(sys.argv[1]))
print('i_ref', res['i_ref'], 'fails', res['fails'])
EOF
done
C=$(mktemp -d) NUMBA_CACHE_DIR=$C PYTHONPATH=neuron python3 -B - > runs/validation/untuned.log <<'EOF'
import validate as V
from cell import build_cell
for dt in (0.01, 0.005):
    res = V.evaluate(build_cell(tuned={}), dt)
    print(f'--- dt {dt}: Hay values untuned (tuned={{}})')
    V.report(res)
EOF
```

Apart from the run-time line `(N s)`, the new logs equal the paper's.
`neuron/check_gpu.py` compares the GPU solver with the CPU solver and with the CPU reference in
`results/neuron/cpu_reference_20261006/` (writes `runs/gpu_check_<stamp>/`).

### Neuron: time step and threshold (figure S1(a)), and the 40-Hz current

```bash
nohup bash experiments/methods_dt_threshold/chain.sh </dev/null >/dev/null 2>&1 &
# after it has finished:
nohup bash experiments/methods_dt_threshold/chain_dtcheck0p2.sh </dev/null >/dev/null 2>&1 &
```

`chain.sh` runs the field-on time-step check at every scan time step, the indefinite-firing scan of time step ×
current and the sustained-firing scan; `chain_dtcheck0p2.sh` repeats the high-field check at 0.2000 nA and redraws
the scans' figures. Python: `$PYTHON` (default `python3`). Logs: `runs/methods_dt_threshold/`; scans:
`runs/results_dt_iinject/`. Paper: `results/neuron/methods_dt_threshold/`.

The lowest current for indefinite firing at ≥ 40 Hz (time step 0.005 ms, no field):

```bash
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B experiments/methods_rate40/rate40_scan.py
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -B experiments/methods_rate40/verify_indefinite.py CURRENT [CURRENT ...]
```

Outputs: `runs/methods_rate40/`. Paper: `results/neuron/methods_rate40/`.

### Network: port, temperature and GPU checks

| Check | Command (environment) | Paper |
|---|---|---|
| NEURON port vs ModelDB 141273 | `$NRN/bin/python -B network/validate_port.py OUTDIR [CELSIUS]` | `results/network/validation_30C/`, `validation_36C/` |
| Replication of Vierling-Claassen et al. 2010 at 30 °C (figure S2) | `VC2010_CELSIUS=30 $NRN/bin/python -B network/batch.py OUT_SIMS [N_WORKERS]`, the same with `--seeds 2 3 4 5 6 --only fs_rs:fs fs_rs_lts:fs` into `OUT_SEEDS`, `VC2010_CELSIUS=30 $NRN/bin/python -B network/cellprops.py OUT_CELLS`, then `VC2010_CELSIUS=30 $NRN/bin/python -B network/vc2010_analysis.py OUT_SIMS OUT_CELLS OUTDIR OUT_SEEDS` | `results/network/figures_30C_20261013_233453/` |
| GPU port vs NEURON | `NRN_PYTHON=$NRN/bin/python $GPY -B network/gpu_validate.py OUTDIR` | `results/network/gpu_validation_20261015_235208/` |
| GPU burn-in variant vs NEURON | `NRN_PYTHON=$NRN/bin/python $GPY -B network/gpu_burnin_validate.py OUTDIR` | |

The network runs at 36 °C; `VC2010_CELSIUS=30` sets the temperature of the original model and of the paper's
replication. `results/network/celsius_regression_20261018_162120/` holds 50-ms runs at both temperatures.

### Network: time step (figure S1(b)) and the RS current

```bash
C=$(mktemp -d); export NUMBA_CACHE_DIR=$C NRN_PYTHON=$NRN/bin/python
$GPY -B network/net_dtcheck_all.py survey OUT_SURVEY
$GPY -B network/net_dtcheck_all.py check OUT_SURVEY OUT_SURVEY/points_A_proposed.json OUT_CHECK
python3 -B network/plot_dtcheck_lenient.py OUT_CHECK OUTDIR
$GPY -B network/rate40_vc2010.py scan OUT_SCAN --iso none       # the lowest RS current for >= 40 Hz, by time step
python3 -B network/plot_rate40_vc2010.py OUT_SCAN OUT_CHECK OUTDIR2
```

Paper: `results/network/dtcheck_A_20261016_174218/` (the plot command also runs on it) and
`results/network/rate40_net_20261018_041653/`.

### Network: FS and RS currents of B2–B4 (figure S4)

`network/calib_fs.py`, `calib_fs_cells.py` and `calib_rs.py` (GPU environment; usage in their docstrings) ran the
calibration stages; their outputs, with the currents of every simulation, are in
`results/network/fs_calib_20261027_143443/`. The calibration figure:

```bash
cd results/network/fs_calib_20261027_143443
MPLCONFIGDIR=$(mktemp -d) python3 -B ../../../network/plot_fs_calib.py \
    --fsscan stage6_fs_fine_irs1.160_dt0.001.json --fsscan-irs 1.16 \
    --rsscan stage7_rs_fs0.261_dt0.001/round_0.json stage7_rs_fs0.261_dt0.001/round_1.json \
    --pkg-irs 1.168 --pkg-ifs 0.261 \
    --switch stage4a_uniform_dt0.001.json stage5_rs_fs0.280_dt0.001/round_0.json stage5_rs_fs0.280_dt0.001/round_1.json \
    --out /path/to/fig_fs_calibration
```

With these arguments the original script redrew the paper's figure pixel for pixel.

### Arbor: builds, rheobase and NEURON references

`arbor/setup_arbor.sh` builds the axons, the composite cells and the specs. Further steps (NEURON environment):

```bash
$NRN/bin/python -I -B arbor/rheobase.py MODEL OUTDIR            # rheobase; paper: results/arbor/rheobase/
$NRN/bin/python -I -B arbor/fig_morph_arbor.py OUTDIR           # the morphology drawing with the arbor
NRN_PYTHON=$NRN/bin/python PYTHON=$NRN/bin/python bash arbor/run_refs.sh OUT_REFS NPROC [--run=MS] [--v2fine=reduced] MODEL [MODEL ...]
```

The checks of the solvers against NEURON need the references of three `run_refs.sh` runs, copied together into
`arbor/data/refs/` (about 200 MB, so not included):

```bash
NRN_PYTHON=$NRN/bin/python PYTHON=$NRN/bin/python bash arbor/run_refs.sh runs/refs_1 NPROC LTSAX TI
NRN_PYTHON=$NRN/bin/python PYTHON=$NRN/bin/python bash arbor/run_refs.sh runs/refs_2 NPROC --run=300 --v2fine=reduced RSAX TIAX
NRN_PYTHON=$NRN/bin/python PYTHON=$NRN/bin/python bash arbor/run_refs.sh runs/refs_3 NPROC --run=300 --v2fine=reduced FS1AX
mkdir -p arbor/data/refs && cp runs/refs_*/refs/*.npz arbor/data/refs/
C=$(mktemp -d) NUMBA_CACHE_DIR=$C python3 -I -B arbor/check_ti_arbor.py all OUTDIR      # CPU arbor solver
C=$(mktemp -d) NUMBA_CACHE_DIR=$C $GPY -B arbor/check_gpu_axon.py cells OUTDIR         # GPU kernel of the network with axons
```

`check_gpu_axon.py cells` compares the GPU kernel with the NEURON references of the network cells with axons (RSAX,
FS1AX and LTSAX) at time steps 0.005 and 0.001 ms.
