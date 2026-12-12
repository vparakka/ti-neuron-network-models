# Provenance

The code was developed in the authors' working copy, a folder on a laboratory workstation in which every version of
a script kept its date in its name (`simulator_2026_10_02.py`, `vc2010_gpu_2026_10_15.py`, ...) and in which the
cluster packages were made as copies. This repository was assembled from that working copy by a script on
2026-12-10/11. [provenance_files.tsv](provenance_files.tsv) lists every file copied from it, with its source path and
the sha1 of the source and of the copy.

## What was changed

Code and data files (171):

| Change | Files |
|---|---|
| none: byte-identical to the source | 36 |
| line ends converted from CRLF to LF | 9 |
| dated module names replaced by plain names, as whole words (`simulator_2026_10_02` → `simulator`), in code and text | 117 |
| edits: working-copy folders, interpreters and machine-specific paths replaced by repository paths or environment variables; each edit was applied an exact, checked number of times | 83 |
| review comments removed (dated notes with a reviewer's initials, and lists of potential issues from code reviews); the Python syntax tree was checked to be unchanged | 7 |

Results files (278): 218 are byte-identical to the paper's outputs. In the other 60, absolute paths that the scripts
recorded (folders of the authors' workstation, cluster and temporary folders, and a user name) were replaced by the
placeholders `<working copy>`, `<cluster scratch>`, `<cluster home>`, `<temp>` and `<user>`; no number changed, and
every JSON file still parses.

Files written for this repository: this `docs/` folder, `README.md`, `LICENSE` (GPL-3.0), `THIRD_PARTY.md`, `.gitignore`,
`environment/`,
the download scripts and checksums in `third_party/`, `network/setup_network.sh`, `network/tools/check_specs.py` and
`make_templates.py`, `network/data/spec_checksums.json`, `arbor/setup_arbor.sh` and the checksum files in
`arbor/data/`, `hpc/make_package.py`, and the A6 task lists in `experiments/a6_arbor_40hz/` (one line per output of
the paper's A6 folder).

### Changes beyond names and paths

- **Cluster packages, plotting module.** The packages of the paper's runs carried a copy of the neuron's plotting
  module from before the figure edit of 2026-11-20; a package assembled from this repository gets `neuron/plotting.py`,
  which differs from it only in Figure 3 of the pipeline (middle panel at 215 V/m instead of 300 V/m, and the label
  `1 spike` instead of `1 spikes`). Simulations are not affected.
- **Imports in the repository layout.** `network/plotting_net.py`, `network/plotting_net_nostdp.py`,
  `arbor/gpu_arbor.py` and `arbor/vc2010_gpu_axon.py` add `neuron/` or `network/` to `sys.path` when that folder
  exists; in a cluster package, where all model files share one folder, nothing changes.
- **Temperature of the network.** `network/vc2010_net.py` reads it from `VC2010_CELSIUS` (default 36 °C, the
  temperature of the paper's network runs; 30 °C is that of the original model and of the replication, figure S2).
  Before 2026-10-15 the working copy had 30 °C in the code.
- **`arbor/check_gpu_axon.py`.** Without `spec_NETAX.npz` (the network with axons, which no protocol of the paper uses)
  the SK time constant falls back to 1.0 ms, the value in that spec and the default of `SK_E2.mod`.
- **`analysis/analyze_tinet_1800s_pair.py`.** The comparison with a duplicate run (`PAIR_DUP_RUN`, `REPS_RUN`) is
  optional; the run folders are given by environment variables instead of fixed paths, as in the other analyses.
- **Command-line arguments instead of fixed folders:** `experiments/a3_neuron_2p12nA_60s/resume_step8.py` (the first
  run's results folder) and `arbor/fig_morph_arbor.py` (the output folder). `arbor/run_40hz.sh`, `run_refs.sh` and
  `run_yardstick.sh` turn relative output and task paths into absolute ones, because they run their commands in
  `arbor/`.
- **`network/plot_fs_calib.py`** reads the calibration's stage-1 files from
  `results/network/fs_calib_20261027_143443/` (the original read them from its own folder).
- **`network/tools/make_nrn_refs*.py`** read the repository layout; `make_noise_module.py` and `make_stdp_modules.py`
  are kept to document how the generated GPU modules were made and are not meant to be run here.
- **Shell launchers** take the interpreter from `$PYTHON` or `$NRN_PYTHON`, put the Numba cache in a new temporary
  folder and write under `runs/`. Cluster accounts and e-mail addresses in `config.sh` were replaced by settings to
  fill in.

### Figure scripts (added 2026-12-11)

`figures/` was added after the first release: 18 scripts from the authors' last revision folder of the journal-size
figures, whose outputs are the figure files of the manuscript, with 8 input files and the 4 font files they use. The
scripts got the same renames as the rest of the code (32 names, in 14 scripts) and 41 checked edits that point their
inputs at `results/`, at `figures/data/` or at environment variables for the reader's own runs, and their outputs at
`FIG_OUT`. The input files are copied from the paper's folders; in three JSON files the recorded paths were replaced
by the placeholders above. `figures/README.md` and `figures/run_all.sh` were written for this repository.

## Checks

On the authors' workstation (Python 3.12.12, NumPy 2.1.3, Numba 0.62.1, numba-cuda 0.30.4, NEURON 8.2.7; GeForce
RTX 2080 Ti), 2026-12-11:

- **Same numbers as the paper's code.** Short runs with the original working-copy modules and with this repository's
  modules, compared array by array with `numpy.array_equal`: the neuron model on the CPU (in the CPU and in the GPU
  environment) and a two-simulation GPU batch; the NEURON network, 100 ms without and with the TI field; GPU network
  batches with and without STDP, with the specs rebuilt by `setup_network.sh`; the arbor's CPU solver and GPU batch from
  the paper's 2.09-nA burn-in state, with the paper's spec and with the spec rebuilt by `setup_arbor.sh`. Every array
  was identical.
- **Setup scripts.** `network/setup_network.sh` and `arbor/setup_arbor.sh` ran from a fresh copy with the downloaded
  third-party files; every array of the exported specs was identical to those of the paper's runs.
- **Every script runs.** Each Python script of the repository, and of the seven cluster packages assembled with
  `hpc/make_package.py`, was run in its environment up to its last import or its argument handling. All passed, except
  two scripts that stop with their usage message when called without arguments, and the A7 package's `gpu_arbor.py`.
  That module is imported by the package driver after the driver puts `model/` on the path, and it imports correctly
  then.
- **Figure scripts** (2026-12-11). In a copy of the repository, with the run-folder variables of
  [figures/README.md](../figures/README.md) set to the paper's run folders, `figures/run_all.sh` redrew all 15 figure
  files: every PNG preview was byte-identical to the manuscript's, and every PDF and EPS file was identical apart from
  its creation date. `fig4_rerun_traces.py` repeated the five A5 runs of figure 4: its 85 arrays were identical to
  those behind the manuscript's figure. `extract_vc2010_cells.py` gave identical cell points (15 arrays), and
  `make_fonts.py` rebuilt the four font files, identical apart from the modification date in their `head` table.
- **Not repeated.** The protocols themselves were not rerun from this repository: they took days of GPU time on the
  workstation and the clusters. `results/` holds the paper's own outputs.

## Glossary

Comments and docstrings keep the authors' dated notes. Names in them that are not in this repository:

| Name | Meaning |
|---|---|
| `TI_pyramidal`, "the 2026-10-02 package" | the working-copy folder of the neuron model and the model version of the paper: `neuron/` |
| `TI_activity_network/vierling_claassen_2010_2026_10_13`, VC2010 | the network of Vierling-Claassen et al. 2010: `network/` |
| `axons_planW_2026_11_20`, Plan W | the work on the axon arbors: `arbor/`. Its stages: S1 builds, composite cells and NEURON references; S2 the neuron with the arbor; N, N2 the network with axons |
| IU, IU HPC, `iu_hpc_*` | the Slurm clusters of Indiana University on which the long runs ran, and the cluster packages: `hpc/` |
| steps 1–10 | the steps of the pipeline `neuron/main.py` and `main_gpu.py` ([PROTOCOLS.md](PROTOCOLS.md), A1) |
| protocol A | the field-on time-step check (`neuron/dtcheck.py`, `network/net_dtcheck.py`) |
| TI, TIAX ("TIAX corrected") | the neuron without and with the arbor (with the corrected myelin) |
| RS, FS, LTS, NET; RSAX, FS1AX, FS2AX, LTSAX | the network's cell types and the network; the cell types with axons |
| PI, user, D followed by a number | the authors; entries of the authors' log of decisions |
| `report`, `Section`, `Table` numbers in comments | the authors' internal reports, not the paper |
