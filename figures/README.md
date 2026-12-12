# Figures

The scripts that draw the figure files of the paper as submitted: 15 cm wide, 8-pt FreeSans embedded as a TrueType
(Type 42) font, as PDF and EPS, with a 300-dpi PNG preview. One script per figure (`fig1.py` to `fig9.py`,
`figS1.py` to `figS4.py`; figure S2 is three files, S2a to S2c). `jstyle.py` holds the shared style; `check_outputs.py`
checks the files.

## Running

With the CPU environment ([environment/README.md](../environment/README.md)), from the repository root:

    FIG_OUT=runs/figures_$(date +%Y%m%d_%H%M%S) bash figures/run_all.sh

`FIG_OUT` must be a new folder. Each script writes `FigureN.pdf`, `FigureN.eps` and `FigureN_preview.png` there; one
script can also be run alone (`FIG_OUT=... python -B figures/fig6.py`). `check_outputs.py` (needs Ghostscript and
poppler-utils) then writes `check_outputs.tsv`: the size of each figure, the fonts embedded in the PDF and the EPS,
and how closely the EPS matches the PDF when both are rendered at 150 dpi.

## Inputs

Most inputs are the paper's own outputs in [`results/`](../results). Small inputs that are not there are in `data/`:

| File in `data/` | What it is (folder in the authors' working copy) | Used by |
|---|---|---|
| `arbor/arbor_geometry.npz`, `arbor_geometry_info.json` | the arbor drawing data saved by `arbor/fig_morph_arbor.py` (`fig_morph_arbor_20261123_155257`) | `fig1.py`, `fig5.py` |
| `a1_60s/grid_parallel.npz`, `grid_perpendicular.npz` | the strong-field grids of the A1 60-s run (`results_gpu_2026_10_07_20261007_191611`) | `fig2.py` |
| `network/dtcheck_lenient.json` | the knees of protocol A at four tolerance floors, by `network/plot_dtcheck_lenient.py` (`figures_dtcheck_lenient_20261022_111556`) | `figS1.py` |
| `network/vc2010_30C_summary.json`, `vc2010_36C_summary.json` | the summaries of `network/vc2010_analysis.py` for the figure-S2 runs (`figures_20261013_164537`, `figures_36C_20261015_223549`); `figS2.py` checks its numbers against them | `figS2.py` |
| `network/vc2010_cells_geometry.npz` | the 3-D points of the three network cells, by `extract_vc2010_cells.py` | `fig1.py` |

Four figures also need larger run outputs, which are not in the repository (files over 2 MB; 129 MB for figure S2).
Set these environment variables to the folders of your runs ([docs/PROTOCOLS.md](../docs/PROTOCOLS.md)):

| Variable | Figure | Folder | The paper's folder |
|---|---|---|---|
| `A1_RESULTS` | 3(a) | the results folder of the 0.2 nA 60-s run, `experiments/a1_a2_neuron_60s` (`grid_parallel_noisy.npz`, `grid_parallel_baseline.npz`) | `results_gpu_2026_10_07_20261007_191611` |
| `A3_RESULTS` | 3(b) | the results folder of the 2.12 nA 60-s run, `experiments/a3_neuron_2p12nA_60s` | `iinject_2p12_2026_10_08/results_20261008_174907` |
| `FIG4_TRACES` | 4 | the folder written by `python -B figures/fig4_rerun_traces.py OUTDIR`, which repeats the five A5 runs of figure 4 with their traces saved; it needs `A5_RESULTS`, the results folder of `experiments/a5_mechanism/paper2_main.py` (`burnin_state.npz`, `summary.npz`; the paper's: `paper2/results_2026_10_06`), and writes a comparison with that run's `summary.npz` | — |
| `STDP_RUN` | 7(b) | the B2 180-s run, `hpc/b2_network_stdp_180s`; `fig7.py` checks that its `results/grid_parallel_noisy.npz` has the sha1 recorded in `results/network/b2_analysis/summary.json` | `run_20261028_154109` |
| `VC2010_30C_RESULTS` | S2(a), (b) | the runs of `network/batch.py` at 30 °C (`VC2010_CELSIUS=30`) | `results_20261013_153901` |
| `VC2010_36C_RESULTS` | S2(c) | the runs of `network/batch.py` at 36 °C | `results_36C_20261015_223549` |

The docstrings name the inputs by their folders in the authors' working copy
([docs/PROVENANCE.md](../docs/PROVENANCE.md)); the tables above give the files of this repository.

## Fonts

`fonts/` holds GNU FreeFont FreeSans (regular, bold, oblique, bold oblique) with only the DSIG table removed, by
`make_fonts.py`: with that table, matplotlib 3.9 embeds FreeSans as a Type 42 font that Ghostscript rejects in the
EPS. FreeFont is free software (GPL-3 with the font exception; [THIRD_PARTY.md](../THIRD_PARTY.md)). `jstyle.py`
uses only these files, so the figures do not depend on the fonts installed on the computer.
