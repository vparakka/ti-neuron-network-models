# Environments

The paper's simulations used three Python 3.12 environments (Python 3.12.12 on the laboratory workstation, 3.12.5
on Indiana University's clusters) with the package versions pinned here. Other versions may work, but the bitwise
comparisons in [docs/PROVENANCE.md](../docs/PROVENANCE.md) were made with exactly these.

| Environment | Requirements | Used by |
|---|---|---|
| CPU | [requirements-cpu.txt](requirements-cpu.txt) | the neuron model's CPU solver (`neuron/`), the arbor CPU solver (`arbor/ti_arbor*.py`), `analysis/` and the figure scripts |
| GPU | [requirements-gpu.txt](requirements-gpu.txt) | the GPU solvers (`neuron/*_gpu.py`, `network/vc2010_gpu*.py`, `arbor/gpu_arbor.py`, `arbor/vc2010_gpu_axon.py`), `experiments/` and the cluster packages in `hpc/` |
| NEURON | [requirements-neuron.txt](requirements-neuron.txt) | every script that imports `neuron` (the NEURON simulator): the network's NEURON code, the arbor builds and NEURON references, and both setup scripts |

For example:

```bash
python3.12 -m venv ~/venvs/ti_gpu    && ~/venvs/ti_gpu/bin/pip install -r environment/requirements-gpu.txt
python3.12 -m venv ~/venvs/ti_neuron && ~/venvs/ti_neuron/bin/pip install -r environment/requirements-neuron.txt
```

The GPU environment also contains every CPU package, so two environments (GPU and NEURON) are enough on a machine
with an NVIDIA GPU.

**GPU.** An NVIDIA GPU with double-precision arithmetic; all results in the paper come from the float64 (`fp64`)
kernels. The CUDA 12.9 libraries are installed by pip, so only a driver that supports CUDA 12.9 is needed. The
paper's runs used a GeForce RTX 2080 Ti (driver 580.126.09) on the laboratory workstation and A100-SXM4-40GB and
H100 GPUs on Indiana University's clusters.

**NEURON.** Version 8.2.7 from pip (`neuron.__version__` reports `8.2.7+`). `network/setup_network.sh` and
`arbor/setup_arbor.sh` compile mechanisms with `nrnivmodl`, which needs a C compiler and `make`; put the NEURON
environment's `bin/` first on `PATH` so that its `nrnivmodl` is found.

## Environment variables

| Variable | Meaning |
|---|---|
| `PYTHON` | interpreter that shell launchers use for Numba scripts (default `python3`) |
| `NRN_PYTHON` | interpreter with NEURON, for scripts that start NEURON processes from another environment (default: the running interpreter; `python3` in shell scripts) |
| `NUMBA_CACHE_DIR` | Numba caches compiled functions next to the modules unless this points elsewhere; the launchers set it to a new temporary folder |
| `PYTHONDONTWRITEBYTECODE=1` | keeps `__pycache__` folders out of the repository (optional) |

The analysis scripts read further variables that name the run folders they analyse; see
[docs/PROTOCOLS.md](../docs/PROTOCOLS.md).
