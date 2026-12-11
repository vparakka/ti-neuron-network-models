# Settings for setup_env.sh, submit.sh and job.sh (read by bash). ACCOUNT, PARTITION, GPUS, PY_MODULE, EMAIL and VENV
# are the values of your IU copy of the 2026-11-04 pair package (Quartz); check them before submitting.

ACCOUNT=""             # your allocation's Slurm Account Name (RT Projects, "Home" page)
PARTITION="h100-single"      # Quartz: h100-single (H100 80 GB; time limit 2-00:00:00), v100. Big Red 200: gpu (A100)
GPUS="h100:1"                # --gpus-per-node: "h100:1" for Quartz's h100-single, "1" for Big Red 200's gpu
CPUS=4                       # --cpus-per-task
MEM="16G"                    # host memory per job (the 53 simulations' state and spike buffers need about 1 GB)
EMAIL=""      # optional: address for Slurm's END/FAIL mail

PY_MODULE="python/gpu/3.12.5"         # Python module to load (the environment below was made with Python 3.12.5)
VENV="$HOME/venvs/ti300_2026_10_09"   # the TI_pyramidal IU packages' environment (same requirements.txt)
RUN_BASE="/N/slate/$USER/ti_arbor1800_runs"   # ./submit.sh run makes RUN_BASE/run_<stamp>/

TI_S="1800"            # s of TI per simulation (request: the long run, as the no-axon run's 1800 s)
TIME_CHECK="01:00:00"  # ./submit.sh check: self-test and timing
TIME_TASK="2-00:00:00" # each job of the task (all 53 simulations on one GPU), within the partition's limit
                       # (h100-single: 2-00:00:00). The task saves a checkpoint every 30 min and 15 min before the limit
                       # and continues in a new job (AUTO_RESUBMIT). Set it from the check job's estimate if you like
TIME_FINISH="01:00:00" # summary tables and figure
AUTO_RESUBMIT=1        # 1: a task stopped by its time limit submits its next job itself; 0: continue it with
                       # ./submit.sh missing RUN_DIR
MAX_JOBS=10            # AUTO_RESUBMIT stops after this many time-limit stops
