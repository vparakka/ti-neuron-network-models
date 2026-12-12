# Temporal interference stimulation: neuron and network models

Code and processed results for the paper *Temporal interference stimulation at human-realistic field strengths has
weak effects on a layer-5 pyramidal neuron model and no detectable effect on a cortical network model*
(authors and reference to be added on publication).

The repository holds three models and the drivers, cluster packages and analyses that ran the paper's protocols
(Table 2 of the paper: A1–A8 for the neuron, B1–B4 for the network):

| Folder | Contents |
|---|---|
| [`neuron/`](neuron) | the reduced 15-compartment layer-5b pyramidal neuron (Hay et al. 2011, retuned): CPU solver (Numba) and GPU solver (numba-CUDA, float64), the protocol pipeline (`main.py`, `main_gpu.py`), validation, tuning and figure code |
| [`network/`](network) | the layer II/III network of Vierling-Claassen et al. 2010 (36 RS, 6 FS and 6 LTS cells): the NEURON port with the TI field (`vc2010_net.py`, `mod/tifield.mod`), the GPU port with and without STDP, and its checks and calibrations |
| [`arbor/`](arbor) | the neuron with the myelinated axon arbor of the Blue Brain cell L5_TTPC2_cADpyr232_1 (built with the code of Wang et al. 2022 and Aberra et al. 2018): CPU and GPU solvers, NEURON references, the 40-Hz test (A6), the intact-cell yardstick (A8), and the GPU kernel of the network with axons |
| [`experiments/`](experiments) | drivers of the protocols run on a workstation (A1–A3, A5, A6) and of the time-step and 40-Hz scans of the Methods |
| [`hpc/`](hpc) | the Slurm packages of the long runs (A3 5 and 30 min, A4, A7, B1, B2, B3/B4), assembled by `hpc/make_package.py` |
| [`analysis/`](analysis) | the analyses of the cluster runs and the scripts that compute the numbers quoted in the paper |
| [`figures/`](figures) | the scripts that draw the paper's figure files (journal size, PDF and EPS) from `results/` and, for four figures, from the reader's own runs ([figures/README.md](figures/README.md)) |
| [`results/`](results) | the paper's processed outputs (tables, summaries, JSON, reference states; no figures), for comparison with a rerun |
| [`third_party/`](third_party) | download scripts, with checksums, for the third-party models ([THIRD_PARTY.md](THIRD_PARTY.md)); the downloads are not part of the repository |
| [`environment/`](environment) | the pinned Python environments |
| [`docs/`](docs) | [PROTOCOLS.md](docs/PROTOCOLS.md): how to run each protocol; [PAPER_MAP.md](docs/PAPER_MAP.md): each figure and table of the paper and the code and results behind it; [PROVENANCE.md](docs/PROVENANCE.md): how this repository was made from the authors' working copy and what was checked |

## Requirements

- Linux and Python 3.12 with the packages pinned in [`environment/`](environment) (NumPy, SciPy, Numba, Matplotlib;
  numba-cuda for the GPU code; NEURON 8.2.7 for the network and the arbor).
- An NVIDIA GPU with double-precision arithmetic for the GPU solvers. The 60-s neuron protocols ran on a GeForce RTX
  2080 Ti; the long runs ran on A100 and H100 GPUs of a Slurm cluster (`hpc/`).
- A C compiler and `make` for NEURON's `nrnivmodl`.

## Setup

1. Make the environments ([environment/README.md](environment/README.md)).
2. Fetch the third-party models ([THIRD_PARTY.md](THIRD_PARTY.md)). The network needs only the first one; the arbor
   needs all four.

   ```bash
   bash third_party/fetch_modeldb_141273.sh     # Vierling-Claassen et al. 2010
   bash third_party/fetch_modeldb_241165.sh     # Aberra et al. 2018
   python3 -I third_party/fetch_bbp_portal.py   # four cells of the Blue Brain portal (2015 archive)
   # Wang et al. 2022: download nrn.zip by hand into third_party/wang2022/ (see the README there)
   ```

3. Build the NEURON models and the GPU specs, in the NEURON environment (`NRN` below is its folder):

   ```bash
   PATH=$NRN/bin:$PATH PYTHON=$NRN/bin/python bash network/setup_network.sh
   PATH=$NRN/bin:$PATH PYTHON=$NRN/bin/python bash arbor/setup_arbor.sh      # after setup_network.sh
   ```

   Each script compares every array of the specs it exports with those of the paper's runs and ends with
   `RESULT: all specs identical to the paper's`. `arbor/setup_arbor.sh` took 26 to 38 min on the authors' workstation.

The neuron model (`neuron/`) needs no setup.

## Reproducing the paper

[docs/PROTOCOLS.md](docs/PROTOCOLS.md) gives the commands for every protocol and for the checks of the Methods, and
says where each writes its outputs (new time-stamped folders under `runs/`, which is not tracked) and which folder of
`results/` holds the paper's outputs. [docs/PAPER_MAP.md](docs/PAPER_MAP.md) goes the other way, from each figure and
table of the paper to the commands, and the scripts in `figures/` redraw the figure files
([figures/README.md](figures/README.md)). The long protocols are cluster jobs: A7 took 28.7 H100 GPU-hours and B1 60.2
H100 GPU-hours (paper, Table 2).

Noise comes from seeded generators, so every protocol is repeatable. On the authors' workstation the solvers in this
repository give bitwise the same results as the code that produced the paper
([docs/PROVENANCE.md](docs/PROVENANCE.md)). Other hardware or library versions can change the last bits of
floating-point results; in the network, which is chaotic (protocol B3), such differences grow over time, so compare
statistics rather than single spike times.

## Conventions

- Scripts never overwrite: each run writes into a new folder (created with `exist_ok=False`) or refuses to start.
- Set `NUMBA_CACHE_DIR` to a temporary folder for scripts that use Numba (the shell launchers do this), so that no
  cache files are written into the source folders.
- Docstrings and comments keep the authors' dated notes of how each script came about; folder names in them that are
  not in this repository refer to the authors' working copy ([docs/PROVENANCE.md](docs/PROVENANCE.md)).

## License

GNU General Public License v3.0 ([LICENSE](LICENSE)). The third-party models fetched by the scripts in `third_party/` are
not part of this repository and keep their own terms ([THIRD_PARTY.md](THIRD_PARTY.md)).

## Citation

To be added on publication.
