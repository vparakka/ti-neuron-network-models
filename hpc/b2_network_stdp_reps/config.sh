# Settings for setup_env.sh, submit.sh and job.sh (read by bash). ACCOUNT, PARTITION, GPUS, PY_MODULE and EMAIL are
# the values of your IU copy of the 1800 s package (Quartz, 2026-10-26); check them before submitting.

ACCOUNT=""             # your allocation's Slurm Account Name (RT Projects, "Home" page)
PARTITION="h100-single"      # Big Red 200: gpu (A100 40 GB). Quartz: v100 (V100 32 GB), h100-single or h100-multi (H100
                             # 80 GB). Quartz's QOS limits (2026-10-26): h100-single 40 running jobs per user, h100-multi 2
GPUS="h100:1"                # --gpus-per-node: 1 GPU per job ("h100:1" for Quartz's h100-single, "1" for Big Red 200)
CPUS=4                       # --cpus-per-task
MEM="48G"                    # host memory per job
EMAIL=""      # optional: address for Slurm's END/FAIL mail

PY_MODULE="python/gpu/3.12.5"         # Python module to load (the environment below was made with Python 3.12.5)
VENV="$HOME/venvs/ti300_2026_10_09"   # the TI_pyramidal IU packages' environment (same requirements.txt)
RUN_BASE="/N/slate/$USER/tinet_stdp_reps_runs"   # on Slate: outputs, final states and spike files; each
                                                   # ./submit.sh run, extend or reps makes RUN_BASE/run_<stamp>/
                                                   # (2026-11-01: a new base, apart from the old runs)
# ./submit.sh reps (2026-11-01, user): more step-9 repetitions, pooled later with the 100 of OLD_RUN
OLD_RUN="/N/slate/$USER/tinet_stdp_runs/run_20261028_154109"   # the finished FS + STDP run (its burnin.npz)
REPS_FIELDS="0,0.5,1"  # V/m, ascending
REPS_N=1500            # new repetitions per field: 4,500 simulations = 45 tasks of NOISY_CHUNK 100
REPS_SEED0=200001      # first settle seed (OLD_RUN's: 1-1400 coarse, 100001-100500 zoom)
STEP8_FIELDS="0.0833,0.1"  # V/m (2026-11-01, user): step 8 again from the burn-in with V + N(0, 0.1 mV) ("": none)

DT_MS="0.001"          # time step (ms): 1 microsecond (user, 2026-10-26)
I_INJECT_NA="1.168"    # current at soma(0.5) of each of the 36 RS cells (nA); with I_FS_NA, the pair chosen on
                       # 2026-10-28 from the calibration at dt 0.001 ms (../fs_calib_20261027_143443, report D52)
I_FS_NA="0.261"        # current at soma(0.5) of each of the 6 FS cells (nA; 2026-10-28)
TI_S="180"             # s of TI per simulation (2026-10-27, PI feedback). A finished run continues to a longer TI,
                       # from its final states, with ./submit.sh extend RUN_DIR TI_S
BEATS_HZ="20"          # beat frequencies (Hz, comma-separated; 2026-10-26: 20 Hz only). Each must be one of run_grid's
                       # and run_grid_noisy's beats: 0, 10, 20, 30, 40, 50, 60, 80, 100, 120

GRID_CHUNK=100         # simulations per grid task (steps 6, 8): 100 = a grid's 14 coarse fields in one task and its
                       # zoom fields in one more. 1 = one field per GPU: the same results, about 15 times the GPU time
                       # per simulation (H100: 1 simulation x 2 s took 36.0 s, 66 simulations x 60 s 4,736 s)
NOISY_CHUNK=100        # simulations per noisy-grid task: 100 = one field strength (its 100 repetitions) per GPU (step
                       # 9: 14 coarse tasks per beat, plus 5 per zoom interval)
TIME_CHECK="01:00:00"  # ./submit.sh check: self-test and timing
TIME_PREP="04:00:00"   # burn-in and dt check; set it from the check job's estimate
TIME_TASK="06:00:00"   # each job of an array task, within the partition's limit (h100-single: 2-00:00:00). Estimate
                       # at 180 s from the 60-s IU run (2.74 h per noisy task): a noisy task about 8.2 h, so 2 jobs;
                       # a grid task about 1 h. A task that needs longer saves a checkpoint 15 min before the limit
                       # and continues in a new job
TIME_FINISH="04:00:00" # merge (the grid files hold all spike times) and figures
AUTO_RESUBMIT=1        # 1: a task that stopped for its time limit submits its next job itself (sbatch from the
                       # compute node); 0: continue such tasks with ./submit.sh missing RUN_DIR
MAX_JOBS_PER_TASK=20   # AUTO_RESUBMIT stops after this many stops of one task (the check job estimates the jobs)
