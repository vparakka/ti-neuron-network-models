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
RUN_BASE="/N/slate/$USER/tinet_runs"   # on Slate: outputs, final states and spike files; each ./submit.sh run or
                                          # extend makes RUN_BASE/run_<stamp>/

DT_MS="0.001"          # time step (ms): 1 microsecond (user, 2026-10-26)
I_INJECT_NA="1.15515"  # current at soma(0.5) of each of the 36 RS cells (nA): the network's 40 Hz current at DT_MS
                       # (rate40_net_20261018_041653 at dt 0.001 ms: lowest passing current, mean RS rate 40.017 Hz)
TI_S="60"              # s of TI per simulation (2026-10-26). A finished run continues to a longer TI, from its final
                       # states, with ./submit.sh extend RUN_DIR TI_S
BEATS_HZ="20"          # beat frequencies (Hz, comma-separated; 2026-10-26: 20 Hz only). Each must be one of run_grid's
                       # and run_grid_noisy's beats: 0, 10, 20, 30, 40, 50, 60, 80, 100, 120

GRID_CHUNK=1           # simulations per grid task: 1 = one field strength per GPU (steps 6, 7, 8: 30, 30 and 66 tasks
                       # per beat). A larger chunk runs several fields per GPU: fewer GPU-hours, the same results
NOISY_CHUNK=100        # simulations per noisy-grid task: 100 = one field strength (its 100 repetitions) per GPU (step
                       # 9: 21 tasks per beat)
TIME_CHECK="01:00:00"  # ./submit.sh check: self-test and timing
TIME_PREP="04:00:00"   # burn-in and dt check; set it from the check job's estimate
TIME_TASK="06:00:00"   # each job of an array task, within the partition's limit (h100-single: 2-00:00:00). Estimate
                       # from the H100 check of 2026-10-26: a noisy task about 2.8 h, a grid task about 0.3 h. A task
                       # that needs longer saves a checkpoint 15 min before the limit and continues in a new job
TIME_FINISH="04:00:00" # merge (the grid files hold all spike times) and figures
AUTO_RESUBMIT=1        # 1: a task that stopped for its time limit submits its next job itself (sbatch from the
                       # compute node); 0: continue such tasks with ./submit.sh missing RUN_DIR
MAX_JOBS_PER_TASK=20   # AUTO_RESUBMIT stops after this many stops of one task (the check job estimates the jobs)
