# From the paper to the code

Each figure of the paper, the protocol behind it ([PROTOCOLS.md](PROTOCOLS.md)), the code that produced its data or
drew it, and the paper's processed outputs in `results/`. Figure numbers are those of the manuscript draft of
11 December 2026 (supplementary figures S1–S4).

The figure files of the manuscript (journal size, PDF and EPS) are drawn by the scripts in
[`figures/`](../figures/README.md) (column "Drawn by"), from `results/`, from small inputs in `figures/data/` and, for
figures 3, 4, 7 and S2, from the reader's own runs. The column "Code" gives the code that produced each figure's data
and the figure code of the original pipelines.

## Main figures

| Figure | Drawn by | Protocol | Code | Paper's outputs |
|---|---|---|---|---|
| 1 Models | `figures/fig1.py` | — | `neuron/plotting.py` `fig1_morphology` and `fig2_ti_principle` (step 10 of the pipeline); `arbor/fig_morph_arbor.py` (the neuron with the arbor); `network/vc2010_analysis.py` `fig_morphology_orientation` | — |
| 2 Neuron without injected current | `figures/fig2.py` | A1 | `neuron/plotting.py` `fig3_voltage_traces` to `fig7_phase_locking` (step 10 of `experiments/a1_a2_neuron_60s/run_figures_gpu.sh`); the voltage traces with the middle panel at 215 V/m by `analysis/fig3_final.py`; numbers by `analysis/numbers_paper1.py` | `results/neuron/a1_a2_60s/`, `results/neuron/fig3/` |
| 3 Neuron with injected current | `figures/fig3.py` | A2, A3, A4 | `neuron/plotting.py` `fig11_rate_change_curves`, drawn by step 10 of each run: `run_figures_gpu.sh` (0.2000 nA), `run_steps5up.sh` with `resume_step8.sh` (2.12 nA, 60 s), and `./submit.sh finish` of `hpc/a3_neuron_300s` and `hpc/a3_a4_neuron_1800s` (5 and 30 min) | `results/neuron/a1_a2_60s/`, `a3_60s/`, `ti300/`, `ti1800/` (step-9 noisy grids) |
| 4 Mechanism | `figures/fig4.py` | A5 | `experiments/a5_mechanism/paper2_main.py` (its figures 3, 8 and 14); numbers by `analysis/numbers_paper2.py` and `numbers_paper2_addendum.py` | `results/neuron/a5_mechanism/` |
| 5 Axon arbor | `figures/fig5.py` | A6, A7, A8 | `arbor/fig_morph_arbor.py`; A6: `arbor/run_40hz.sh` with `experiments/a6_arbor_40hz/`; A7: `hpc/a7_arbor_1800s` and `analysis/analyze_ti_arbor1800.py` (`fig1_dN_vs_E.png`, `fig2_lag_timecourse.png`); A8: `arbor/run_yardstick.sh` | `results/arbor/ti40hz/`, `a7_analysis/`, `validate_10s/`, `yardstick/`, `rheobase/` |
| 6 Network without STDP | `figures/fig6.py` | B1 | `hpc/b1_network_60s`; `analysis/analyze_tinet60.py` (`fig_B_step9_rate_change`) | `results/network/b1_analysis/` |
| 7 Network with STDP | `figures/fig7.py` | B2 | `hpc/b2_network_stdp_180s`, `hpc/b2_network_stdp_reps`; `analysis/analyze_tinet_stdp.py` (`fig_B_step9_rate_change`, `fig_D_stdp_weights`); `pool_reps.py` of the reps package | `results/network/b2_analysis/`, `b2_reps_pooled/` |
| 8 30 min, STDP on and off: step 8 | `figures/fig8.py` | B3, B4 | `hpc/b3_b4_network_1800s_pair`; `analysis/analyze_tinet_1800s_pair.py` (`fig1_step8.png`) | `results/network/b3_b4_analysis/` |
| 9 30 min, STDP on and off: step 9 and weights | `figures/fig9.py` | B4 | `analysis/analyze_tinet_1800s_pair.py` (`fig2_step9_weights.png`) | `results/network/b3_b4_analysis/` |

## Supplementary figures

| Figure | Drawn by | Code | Paper's outputs |
|---|---|---|---|
| S1 Time-step checks: (a) single neuron; (b) protocol A for the isolated network cells and the network | `figures/figS1.py` | (a) `experiments/methods_dt_threshold/chain.sh` and `chain_dtcheck0p2.sh`; (b) `network/net_dtcheck_all.py` and `network/plot_dtcheck_lenient.py` | (a) `results/neuron/methods_dt_threshold/`; (b) `results/network/dtcheck_A_20261016_174218/` |
| S2 Replication of Vierling-Claassen et al. 2010 at 30 °C (its figure 6 also at 36 °C) | `figures/figS2.py` (files S2a–c) | `network/batch.py`, `cellprops.py` and `vc2010_analysis.py` with `VC2010_CELSIUS=30` (its figures 3 and 6, FS drive) | `results/network/figures_30C_20261013_233453/`, `validation_30C/` |
| S3 Network without STDP: rate and phase locking against field | `figures/figS3.py` | `analysis/analyze_tinet60.py` (`fig_A_rate_plv_vs_field`) | `results/network/b1_analysis/` |
| S4 FS and RS currents of the network with STDP | `figures/figS4.py` | `network/plot_fs_calib.py` (command in [PROTOCOLS.md](PROTOCOLS.md)); `analysis/analyze_tinet_stdp.py` (`fig_C_step8_levels`) | `results/network/fs_calib_20261027_143443/`, `b2_analysis/` |

The retuning of the neuron has no figure; its outputs are listed under "Numbers in the text".

## Numbers in the text

| Topic | Code | Paper's outputs |
|---|---|---|
| Retuning (section 2.3): 11 gated features fail with Hay's values; after retuning the worst gated feature lies 2.63–2.65 SD from the mean at 0.0025–0.02 ms, and the reference current is 0.38 nA | `neuron/tune.py`, `neuron/validate.py` (commands in [PROTOCOLS.md](PROTOCOLS.md)) | `results/neuron/retune/`; the validation logs in `results/neuron/retune/validation/` |
| Thresholds, rates and phase locking of A1 and A2 | `analysis/numbers_paper1.py` | `results/neuron/a1_a2_60s/numbers_paper1_2026_10_08.json` |
| Mechanism (A5) | `analysis/numbers_paper2.py`, `numbers_paper2_addendum.py` | `results/neuron/a5_mechanism/` |
| 40-Hz current of the neuron | `experiments/methods_rate40/` | `results/neuron/methods_rate40/` |
| 40-Hz current of the neuron with the arbor (2.09 nA) | `arbor/run_40hz.sh` with `tasks_burn.txt` | `results/arbor/ti40hz/burn_*.json` |
| RS current of the network | `network/rate40_vc2010.py` | `results/network/rate40_net_20261018_041653/` |
| FS and RS currents of B2–B4 | `network/calib_*.py` | `results/network/fs_calib_20261027_143443/` |
| Port and GPU validation of the network | `network/validate_port.py`, `network/gpu_validate.py` | `results/network/validation_30C/`, `validation_36C/`, `gpu_validation_20261015_235208/` |
| B1–B4 statistics | the analyses above (`summary.json`, `summary.md` and the CSV files of each analysis) | `results/network/` |
| A7 statistics | `analysis/analyze_ti_arbor1800.py` (`summary.txt`, `results_by_field.tsv`, `checks.txt`) | `results/arbor/a7_analysis/` |
