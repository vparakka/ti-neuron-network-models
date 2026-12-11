# Settings for setup_env.sh, submit.sh and job.sh (read by bash). Fill in ACCOUNT and PARTITION before submitting.

ACCOUNT=""             # your allocation's Slurm Account Name (RT Projects, "Home" page)
PARTITION=""           # Big Red 200: gpu (A100 40 GB). Quartz: v100 (V100 32 GB), h100-single or h100-multi (H100 80 GB)
GPUS="1"               # --gpus-per-node: 1 GPU per job. The IU KB example for Quartz's h100-single uses "h100:1"
CPUS=4                 # --cpus-per-task
MEM="48G"              # host memory per job; at 1800 s a noisy-grid chunk of 4096 simulations copies a 29.5 GB spike buffer
EMAIL=""               # optional: address for Slurm's END/FAIL mail

PY_MODULE=""           # Python >= 3.11 module to load, if any (list them with: module spider python)
VENV="$HOME/venvs/ti300_2026_10_09"   # the 300 s package's environment (same requirements.txt)
RUN_BASE="$HOME/ti1800_runs"          # each ./submit.sh run makes a new RUN_BASE/run_<stamp>/

NOISY_CHUNK=4096       # simulations per noisy-grid task (25200 in all: 7 tasks, 6 x 4096 + 624). At 1800 s a chunk's spike
                       # buffer is NOISY_CHUNK x 900001 doubles: 29.5 GB at 4096; 8192 would need 59 GB, more than an A100's
                       # 40 GB. Lower it if a task would not fit the time limit or the GPU's memory (Quartz V100 32 GB: 2048).
TIME_CHECK="01:00:00"  # ./submit.sh check: self-test and timing
TIME_PREP="02:00:00"   # burn-in and dt check
TIME_TASK="2-00:00:00" # each array task (grids and noisy chunks): set it from the check job's estimates, within the
                       # partition's limit (sinfo -p PARTITION -o "%P %l")
TIME_FINISH="01:00:00" # merge and figures
