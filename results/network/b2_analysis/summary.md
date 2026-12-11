# Analysis of run_20261028_154109

Run folder: `<working copy>/TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_stdp_runs/run_20261028_154109` (copied from IU); package `iu_hpc_vc2010net_stdp_2026_10_27`. dt 0.001 ms; 1.168 nA per RS cell and 0.261 nA per FS cell (burn-in, steps 8 and 9); STDP on the 228 RS->RS NetCons (73 cell pairs) during the TI of steps 6, 8 and 9, from the spec weights (mean 1.6333 nS; A+ 2% and A- 2.4% of each initial weight, w_max 2 x, tau 20 ms); 180 s of TI per simulation at the 20 Hz beat (f1 1000 Hz), parallel field; coarse fields 0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000 V/m and the zoom fields (step 6: 561, 630, 707, 794, 891; step 8: 0.0167, 0.0333, 0.05, 0.0667, 0.0833; step 9: 233, 271, 316, 368, 429 V/m); step 9: 100 repetitions per field, OU noise 0.05 nA with tau 3 ms at every cell. On IU from the prep job's start (2026-10-28 16:45:13) to the finish job's end (2026-10-29 18:45:18): 26.0 h. GPU hours on the H100 (from the merged files): step 6 2.02, step 8 2.03, step 9 164.8, burn-in 0.11, dt check 0.008; in all 169.0.

Rate: spikes after the first 0.1 s of TI divided by 179.9 s. PLV: vector strength of the spike phases relative to the 20 Hz beat (same 0.1 s left out), with the Rayleigh p of `compute_plv`. Population rates are means over the population's cells (36 RS, 6 FS, 6 LTS); the population PLV is that of the pooled spikes. Weight change: the mean weight of the 228 RS->RS NetCons after 180 s of TI relative to its initial value, in %. Step 9 saved no spike times (rates and weights only), so it has no PLV and no time course of the rates.

## In brief

- Checks: all 40 checks below passed (merged files equal their chunks; rates, PLV and p recomputed from the spike times; STDP outputs consistent; the GPU's weights of all 38 simulations of steps 6 and 8 reproduced by a CPU replay of the rule from their own spikes to within 2.6e-12 of the mean initial weight; the zoom fields follow from the coarse rates). The prep's field-on dt check failed at 1 of 16 points (reported only, as decided 2026-10-21): parallel field, 20 Hz beat, 1258.8 V/m, FS: 115 spikes at dt 0.001 ms vs 132 at 3.125e-05 ms (|diff| 17 > tol 13.2); the same point fails, with the same counts, in the 60-s run.
- Burn-in (no STDP, last 5 s): RS 40.62 Hz (cells 31.4-57.8 Hz), FS 1.77 Hz, LTS 44.93 Hz; the only FS cell above 1 Hz is cell 41 (10.4 Hz; the next highest 0.2 Hz).
- Step 6 (no current): no cell fires up to 500 V/m. First spikes at 561 V/m (48 spikes, 48 of them in the first 0.1 s). LTS exceed 1 Hz from 630 V/m (40 Hz there, PLV 0.805), RS from 891 V/m (1.33 Hz), FS from 1000 V/m (3.36 Hz). The RS->RS weights stay at their initial values where no RS cell fires (exactly, at 13 of 19 fields); they fall by 0.48% to 3.53% at 561, 630, 707, 794, 891, 1000 V/m.
- Step 8 (currents, no noise, one simulation per field): the RS rate in 5-s bins is bimodal. Of the 612 bins of the 17 simulations at 0-200 V/m, 258 are at or above 45.25 Hz (mean RS 47.24 Hz, LTS 56.59 Hz, FS cell 41 0.64 Hz) and 354 below (RS 42.17, LTS 50.81, FS cell 41 5.43 Hz); the least-populated 0.5-Hz bin between the two modes holds 5. 6 simulations stay at the high level (at least 90% of their bins; RS 46.42-47.63 Hz, LTS 55.21-57.30 Hz), 9 at the low level (at most 10%; RS 41.13-43.04 Hz, LTS 46.61-53.97 Hz), and 2 switch (0.0167 and 50 V/m). The level does not follow the field (RS 0 V/m 41.84 Hz, 0.0167 V/m 46.85 Hz, 0.0333 V/m 47.63 Hz, 0.05 V/m 42.66 Hz, 0.0667 V/m 47.43 Hz, 0.0833 V/m 47.43 Hz, 0.1 V/m 47.23 Hz, 0.2 V/m 41.38 Hz, 0.5 V/m 41.92 Hz, 1 V/m 46.98 Hz, 2 V/m 46.42 Hz), so the changes from 0 V/m at 0.0167-200 V/m (RS -0.72 to +5.79 Hz, LTS -0.61 to +10.09 Hz) do not grow with the field. This is what met the zoom rule's 1-Hz criterion at 0.1 V/m (RS +5.39 Hz) and sent the step-8 zoom to 0-0.1 V/m. At 500 and 1000 V/m the field raises LTS to 64.2 and 81.2 Hz (0-200 V/m: at most 57.3 Hz) and FS to 3.74 and 21.05 Hz (at most 1.95 Hz), and the pooled RS spikes lock to the beat (PLV 0.13 and 0.43; at 0-200 V/m at most 0.02).
- Step 9 (currents and noise, 100 repetitions per field): RS 43.66 Hz at 0 V/m (SD of the reps 0.472), Holm p < 0.05 at every field from 200 V/m, change > 1 Hz from 368 V/m; FS 2.05 Hz at 0 V/m (SD of the reps 0.266), Holm p < 0.05 at every field from 200 V/m, change > 1 Hz from 429 V/m; LTS 49.34 Hz at 0 V/m (SD of the reps 1.227), Holm p < 0.05 at every field from 200 V/m, change > 1 Hz from 233 V/m. At 200 V/m the change is RS +0.39, FS +0.32, LTS +0.67 Hz; at 500 V/m +1.91, +1.87, +12.84 Hz; at 1000 V/m +2.22, +19.98, +31.61 Hz. Below the first Holm-significant field no field differs from 0 V/m after the correction (uncorrected p < 0.05: RS at 20, 100 V/m); over 0-2 V/m the slopes are RS +0.045 Hz per V/m (p = 0.13) and LTS +0.067 (p = 0.41). A change of 0.187 Hz (RS), 0.106 Hz (FS) or 0.486 Hz (LTS) between one field and 0 V/m would have been detected with 80% power. Mann-Whitney U (Holm) marks the same fields as Welch's test. Every repetition's RS rate at 0 V/m (42.99-45.33 Hz) lies between the mean RS rates of the two step-8 levels (42.17 and 47.24 Hz).
- STDP, step 9: at 0 V/m the mean RS->RS weight (mean of the reps) peaks at +26.8% at 4 s and then declines; after 180 s it is +4.35% (SD of the reps 4.85%; range -7.0% to +16.1%); 52% of the NetCons ended potentiated, 48% depressed, 35% at w_max and 15% at 0 (means over the reps; the same NetCons tend to potentiate: 63 of 228 in at least 90% of the reps, 51 in at most 10%). The change differs from that at 0 V/m (Holm p < 0.05) at every field from 316 V/m: +1.59% at 316, -1.52% at 500 and -38.78% at 1000 V/m. Over the last 60 s (120-180 s) the mean weight at 0 V/m changed by -0.45% (95% CI -0.71 to -0.19): not yet at a steady state.
- STDP, step 8: the single simulations at 0-200 V/m end between -18.7% and +11.0% (high RS level in the last 30 s: -18.7% to +11.0%; low: -14.3% to +1.6%): the two RS levels do not separate by the mean weight; -8.7% at 500 and -36.4% at 1000 V/m.
- For comparison, the 60-s run without STDP and FS current (1.15515 nA per RS cell; `tinet_runs/analysis_20261027_110704/summary.json`): step-8 single simulations at 0.1-2 V/m within -0.042 to +0.036 Hz (RS) and -0.245 to +0.214 Hz (LTS) of 0 V/m; step-9 SD of the repetitions at 0 V/m 0.018 Hz (RS) and 0.097 Hz (LTS). Here: step 8 at 0.1-2 V/m (5 fields) -0.46 to +5.39 Hz (RS) and +1.44 to +10.09 Hz (LTS); step-9 SD 0.472 Hz (RS) and 1.227 Hz (LTS).

## Checks

- `grid_parallel.npz` (step 6): 417,194 spikes; pointers consistent: True; per-train counts equal `n_spikes`: True; spike times 0.000761-179.999466 s; unsorted trains: 0; rate, PLV and Rayleigh p of every cell recomputed from the spike times: largest differences 0 Hz, 0, 0. Against its chunks (coarse grid_parallel_000, zoom grid_parallel_zoom_000): fields, arrays, STDP outputs and spike trains equal: True; GPU seconds equal: True.
- `grid_parallel_baseline.npz` (step 8): 6,651,119 spikes; pointers consistent: True; per-train counts equal `n_spikes`: True; spike times 0.000326-179.999971 s; unsorted trains: 0; rate, PLV and Rayleigh p of every cell recomputed from the spike times: largest differences 0 Hz, 1.73e-18, 1.11e-16. Against its chunks (coarse grid_parallel_baseline_000, zoom grid_parallel_baseline_zoom_000): fields, arrays, STDP outputs and spike trains equal: True; GPU seconds equal: True.
- `grid_parallel_noisy.npz` (step 9): 100 repetitions per field, 1,900 simulations, all seeds distinct: True, seeds as in run_settings (coarse from 1, zoom from 100001): True; cell types as in the grids: True; spikes per cell minus rate x 179.9 s (the spikes of the first 0.1 s): 0 to 11. Against its 19 chunks (matched by seed): each field once: True; arrays equal: True; GPU seconds equal: True.
- STDP outputs of `grid_parallel`: record times 0, 1, ..., 180 s: True; first recorded mean minus the initial mean 0 uS, last recorded mean minus the mean of the final weights 0 uS; `ee_mean_dw`, `ee_std_dw`, `ee_mean_rel_dw`, `ee_frac_pot`, `ee_frac_dep` recomputed from `ee_final`: largest differences 0, 0, 0, 0, 0; weights below 0: 0, above w_max: 0; initial weights as in run_settings: True.
- STDP outputs of `grid_parallel_baseline`: record times 0, 1, ..., 180 s: True; first recorded mean minus the initial mean 0 uS, last recorded mean minus the mean of the final weights 0 uS; `ee_mean_dw`, `ee_std_dw`, `ee_mean_rel_dw`, `ee_frac_pot`, `ee_frac_dep` recomputed from `ee_final`: largest differences 0, 0, 0, 0, 0; weights below 0: 0, above w_max: 0; initial weights as in run_settings: True.
- STDP outputs of `grid_parallel_noisy`: record times 0, 1, ..., 180 s: True; first recorded mean minus the initial mean 0 uS, last recorded mean minus the mean of the final weights 0 uS; `ee_mean_dw`, `ee_std_dw`, `ee_mean_rel_dw`, `ee_frac_pot`, `ee_frac_dep` recomputed from `ee_final`: largest differences 0, 0, 0, 0, 0; weights below 0: 0, above w_max: 0; initial weights as in run_settings: True.
- STDP replay (this script; the rule of `tinet.stdp_replay`, which matched the GPU to 4.3e-19 uS in the package's tests, in event-driven form on the kernel's time grid; step 8 with the burn-in's 35,624 spikes before the onset): 38 simulations, 34,253,283 RS->RS events and 5,314,404 RS spikes; spike times within 2.9e-11 ms of the grid; largest |replay - GPU| of the recorded mean weights 1.6e-13 and of the final weights 2.6e-12 of the mean initial weight (limit 1e-09): passed.
- Zoom: the population rates in zoom.json equal those of the merged coarse fields (largest difference 4.3e-14 Hz); the rule applied to them gives the intervals and fields of zoom.json and run_settings for every step: True.
- Burn-in: prep_done.json, burnin.npz and the merged files agree: True; RS >= 40 Hz and 0 < FS <= 5.7 Hz (the prep check): True. LTS fired in every simulation of steps 8 and 9 (smallest population rate 44.15 Hz), so none went into the FS state of the calibration (LTS silent).
- Job logs (44 files): 25 job segments ended with exit 0 (prep, 23 tasks, finish) and 19 stopped at the time limit with a checkpoint (exit 3) and continued in a new job; other exit codes: none; tracebacks: 0. Final states of 23 tasks in `final_state/`. Figure folders of the IU finish job: `figures_20261029_184356` 20 PNG, 20 PDF.

## Step 6: no current, one simulation per field

| Population | First field with any spike (V/m) | First field with rate > 1 Hz (V/m) | Rate at 561 / 630 / 707 / 794 / 891 / 1000 V/m (Hz) | PLV of the pooled spikes at 1000 V/m | Cells with Rayleigh p < 0.05 at 1000 V/m | Spikes in the first 0.1 s, all fields |
|:--|--:|--:|--:|--:|--:|--:|
| RS | 561 | 891 | 0 / 0 / 0.317 / 0.555 / 1.33 / 6.05 | 0.96 | 11 of 36 | 228 |
| FS | 561 | 1000 | 0 / 0 / 0 / 0 / 0 / 3.36 | 1.00 | 1 of 6 | 44 |
| LTS | 561 | 630 | 0 / 40 / 60 / 60 / 80 / 93.2 | 0.49 | 6 of 6 | 183 |

Mean RS->RS weight change after 180 s: 561 V/m -2.241%; 630 V/m -2.241%; 707 V/m -3.526%; 794 V/m -3.526%; 891 V/m -3.527%; 1000 V/m -0.479%.

## Step 8: currents, no noise, one simulation per field

Bins: 5 s (the first from 0.1 s). High / low: RS rate of the bin at or above / below 45.25 Hz (sub-state split, fields 0-200 V/m only). FS cell 41: the FS cell with the highest burn-in rate.

| E (V/m) | RS (Hz) | FS (Hz) | FS cell 41 (Hz) | LTS (Hz) | RS change from 0 V/m (Hz) | PLV RS / LTS | Bins at the high RS level (of 36) | Switches | RS first / last 30 s (Hz) | Weight change (%) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 41.84 | 1.82 | 10.9 | 47.22 | +0.00 | 0.00 / 0.00 | 3 | 2 | 45.4 / 41.5 | -10.62 |
| 0.0167 (zoom) | 46.85 | 0.42 | 2.5 | 55.46 | +5.01 | 0.00 / 0.00 | 31 | 2 | 46.5 / 43.3 | -6.55 |
| 0.0333 (zoom) | 47.63 | 0.09 | 0.5 | 57.00 | +5.79 | 0.00 / 0.00 | 35 | 1 | 46.6 / 47.7 | +1.12 |
| 0.05 (zoom) | 42.66 | 0.11 | 0.7 | 53.54 | +0.82 | 0.00 / 0.00 | 0 | 0 | 42.4 / 42.5 | -14.30 |
| 0.0667 (zoom) | 47.43 | 0.13 | 0.8 | 57.00 | +5.59 | 0.00 / 0.00 | 36 | 0 | 47.5 / 47.5 | -1.64 |
| 0.0833 (zoom) | 47.43 | 0.06 | 0.3 | 55.21 | +5.59 | 0.00 / 0.00 | 36 | 0 | 47.4 / 47.8 | +6.07 |
| 0.1 | 47.23 | 0.24 | 1.4 | 56.07 | +5.39 | 0.00 / 0.00 | 35 | 1 | 45.6 / 47.4 | +11.01 |
| 0.2 | 41.38 | 1.05 | 6.3 | 48.66 | -0.46 | 0.00 / 0.00 | 0 | 0 | 42.2 / 41.2 | -7.99 |
| 0.5 | 41.92 | 0.60 | 3.6 | 52.32 | +0.08 | 0.00 / 0.00 | 1 | 2 | 43.6 / 41.5 | -10.83 |
| 1 | 46.98 | 0.06 | 0.4 | 57.30 | +5.14 | 0.00 / 0.00 | 36 | 0 | 47.0 / 47.0 | +2.73 |
| 2 | 46.42 | 0.05 | 0.3 | 56.83 | +4.58 | 0.00 / 0.00 | 35 | 1 | 46.1 / 46.5 | -18.71 |
| 5 | 41.13 | 1.11 | 6.6 | 47.69 | -0.72 | 0.00 / 0.00 | 0 | 0 | 41.3 / 41.2 | -12.21 |
| 10 | 42.58 | 0.25 | 1.5 | 53.97 | +0.74 | 0.00 / 0.00 | 0 | 0 | 42.1 / 43.1 | -10.15 |
| 20 | 41.78 | 1.95 | 11.7 | 46.61 | -0.06 | 0.00 / 0.00 | 0 | 0 | 41.9 / 41.7 | +1.59 |
| 50 | 44.58 | 0.14 | 0.9 | 54.53 | +2.74 | 0.00 / 0.00 | 10 | 1 | 42.8 / 46.9 | -8.74 |
| 100 | 43.04 | 0.92 | 5.5 | 52.27 | +1.20 | 0.00 / 0.01 | 0 | 0 | 42.6 / 43.0 | -5.27 |
| 200 | 42.31 | 0.68 | 4.1 | 53.55 | +0.47 | 0.02 / 0.04 | 0 | 0 | 42.4 / 42.3 | -13.11 |
| 500 | 46.66 | 3.74 | 22.4 | 64.21 | +4.82 | 0.13 / 0.19 | — | — | 47.6 / 46.5 | -8.71 |
| 1000 | 45.75 | 21.05 | 49.7 | 81.25 | +3.91 | 0.43 / 0.47 | — | — | 45.7 / 45.8 | -36.42 |

Simulations at the high RS level in the first 5-s bin: 3 of 17; in the last: 7 of 17. Cells with Rayleigh p < 0.05 at 1000 V/m: RS 36 of 36, LTS 6 of 6.

## Step 9: currents and noise, 100 repetitions per field

| Population | Rate at 0 V/m, mean (SD of reps) | First field from which every field has Holm p < 0.05 | Fields with Welch p < 0.05, raw / Holm (of 18) | Slope over 0-2 V/m, Hz per V/m (95% CI), p | Smallest change detectable (80% power) |
|:--|--:|--:|--:|--:|--:|
| RS | 43.663 Hz (0.472) | 200 V/m | 10 / 8 | +0.045 (-0.014 to 0.1), p = 0.13 | 0.187 Hz |
| FS | 2.052 Hz (0.266) | 200 V/m | 8 / 8 | +0.00017 (-0.034 to 0.035), p = 0.99 | 0.106 Hz |
| LTS | 49.343 Hz (1.227) | 200 V/m | 8 / 8 | +0.067 (-0.093 to 0.23), p = 0.41 | 0.486 Hz |

| E (V/m) | RS change (95% CI), Holm p | FS change (95% CI), Holm p | LTS change (95% CI), Holm p |
|--:|--:|--:|--:|
| 0.1 | +0.026 (-0.106 to +0.158), 1 | +0.024 (-0.053 to +0.100), 1 | -0.076 (-0.440 to +0.288), 1 |
| 0.2 | +0.027 (-0.104 to +0.158), 1 | -0.008 (-0.082 to +0.065), 1 | +0.049 (-0.290 to +0.388), 1 |
| 0.5 | +0.112 (-0.031 to +0.255), 0.88 | +0.015 (-0.074 to +0.104), 1 | +0.049 (-0.347 to +0.446), 1 |
| 1 | +0.109 (-0.032 to +0.250), 0.88 | -0.006 (-0.085 to +0.072), 1 | +0.129 (-0.245 to +0.502), 1 |
| 2 | +0.096 (-0.050 to +0.242), 0.88 | +0.010 (-0.071 to +0.091), 1 | +0.097 (-0.277 to +0.471), 1 |
| 5 | +0.102 (-0.041 to +0.246), 0.88 | -0.026 (-0.107 to +0.056), 1 | +0.164 (-0.216 to +0.544), 1 |
| 10 | +0.053 (-0.085 to +0.192), 1 | -0.007 (-0.088 to +0.074), 1 | +0.057 (-0.325 to +0.440), 1 |
| 20 | +0.162 (+0.013 to +0.311), 0.3 | -0.051 (-0.131 to +0.028), 1 | +0.331 (-0.046 to +0.708), 0.76 |
| 50 | +0.150 (-0.002 to +0.301), 0.42 | -0.048 (-0.130 to +0.033), 1 | +0.372 (-0.014 to +0.758), 0.59 |
| 100 | +0.184 (+0.041 to +0.327), 0.12 | +0.084 (-0.001 to +0.168), 0.52 | +0.186 (-0.204 to +0.576), 1 |
| 200 | +0.394 (+0.250 to +0.538), 2.3e-06 | +0.317 (+0.240 to +0.393), 3.9e-13 | +0.669 (+0.302 to +1.037), 0.0046 |
| 233 (zoom) | +0.471 (+0.324 to +0.618), 2.1e-08 | +0.412 (+0.332 to +0.491), 7.7e-19 | +1.026 (+0.654 to +1.398), 1.9e-06 |
| 271 (zoom) | +0.662 (+0.519 to +0.805), 1.4e-15 | +0.489 (+0.416 to +0.563), 7.5e-28 | +1.875 (+1.535 to +2.214), 8.1e-21 |
| 316 (zoom) | +0.898 (+0.738 to +1.058), 7.7e-21 | +0.718 (+0.640 to +0.796), 6.5e-43 | +2.818 (+2.444 to +3.191), 9.7e-33 |
| 368 (zoom) | +1.095 (+0.939 to +1.251), 4.9e-29 | +0.959 (+0.884 to +1.033), 2.4e-63 | +4.579 (+4.213 to +4.946), 1.3e-60 |
| 429 (zoom) | +1.514 (+1.356 to +1.673), 2.1e-43 | +1.254 (+1.187 to +1.320), 5.1e-87 | +7.990 (+7.644 to +8.336), 1.0e-105 |
| 500 | +1.910 (+1.739 to +2.081), 1.6e-50 | +1.869 (+1.802 to +1.935), 1.4e-116 | +12.844 (+12.485 to +13.202), 2.0e-140 |
| 1000 | +2.220 (+2.114 to +2.326), 8.0e-84 | +19.984 (+19.929 to +20.039), 3.6e-207 | +31.609 (+31.364 to +31.854), 6.1e-143 |

## STDP: mean RS->RS weight

Step 9, per field (means over the 100 repetitions; potentiated / depressed: the final weight beyond 2e-06 of the initial one, as the package). Change over 120-180 s: the mean weight at 180 s minus that at 120 s, in % of the initial mean.

| E (V/m) | Change at 180 s, mean (SD) | vs 0 V/m (95% CI), Holm p | Potentiated / depressed | At w_max / at 0 | Change over 120-180 s (95% CI) | r with the RS rate |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | +4.35% (4.85) | — | 52% / 48% | 35% / 15% | -0.45% (-0.71 to -0.19) | 0.17 |
| 0.1 | +3.12% (4.29) | -1.23 (-2.51 to +0.04), 0.64 | 51% / 49% | 35% / 15% | -0.71% (-1.05 to -0.37) | 0.29 |
| 0.2 | +4.64% (4.86) | +0.28 (-1.07 to +1.64), 1 | 52% / 48% | 34% / 15% | -0.19% (-0.44 to +0.06) | 0.27 |
| 0.5 | +4.17% (4.80) | -0.18 (-1.53 to +1.16), 1 | 52% / 48% | 34% / 14% | -0.66% (-0.97 to -0.36) | -0.02 |
| 1 | +3.55% (4.89) | -0.80 (-2.16 to +0.55), 1 | 52% / 48% | 34% / 15% | -0.62% (-0.97 to -0.27) | 0.11 |
| 2 | +4.34% (4.59) | -0.02 (-1.33 to +1.30), 1 | 52% / 48% | 34% / 15% | -0.62% (-0.94 to -0.31) | 0.29 |
| 5 | +3.05% (4.67) | -1.31 (-2.64 to +0.02), 0.64 | 51% / 49% | 34% / 15% | -0.43% (-0.78 to -0.07) | 0.20 |
| 10 | +3.73% (4.01) | -0.62 (-1.86 to +0.62), 1 | 52% / 48% | 34% / 15% | -0.62% (-0.90 to -0.34) | 0.14 |
| 20 | +4.20% (4.58) | -0.15 (-1.47 to +1.16), 1 | 52% / 48% | 35% / 15% | -0.62% (-0.92 to -0.32) | 0.13 |
| 50 | +3.52% (4.32) | -0.83 (-2.12 to +0.45), 1 | 52% / 48% | 35% / 15% | -0.52% (-0.85 to -0.20) | 0.22 |
| 100 | +4.44% (4.46) | +0.08 (-1.22 to +1.38), 1 | 52% / 48% | 34% / 15% | -0.37% (-0.63 to -0.11) | 0.03 |
| 200 | +3.71% (4.43) | -0.64 (-1.94 to +0.65), 1 | 52% / 48% | 34% / 16% | -0.58% (-0.88 to -0.29) | 0.15 |
| 233 (zoom) | +3.55% (4.63) | -0.81 (-2.13 to +0.51), 1 | 51% / 49% | 34% / 15% | -0.28% (-0.57 to +0.01) | 0.18 |
| 271 (zoom) | +2.41% (4.99) | -1.95 (-3.32 to -0.58), 0.073 | 51% / 49% | 35% / 16% | -0.38% (-0.67 to -0.09) | 0.09 |
| 316 (zoom) | +1.59% (4.49) | -2.77 (-4.07 to -1.46), 0.0006 | 50% / 50% | 34% / 15% | -0.57% (-0.87 to -0.26) | 0.03 |
| 368 (zoom) | +0.59% (3.78) | -3.76 (-4.98 to -2.55), 8.0e-08 | 50% / 50% | 34% / 14% | -0.43% (-0.73 to -0.13) | 0.02 |
| 429 (zoom) | +0.30% (3.96) | -4.06 (-5.29 to -2.82), 1.2e-08 | 50% / 50% | 35% / 14% | -0.38% (-0.65 to -0.10) | 0.16 |
| 500 | -1.52% (3.97) | -5.88 (-7.11 to -4.64), 3.5e-16 | 49% / 51% | 35% / 15% | -0.13% (-0.35 to +0.10) | 0.43 |
| 1000 | -38.78% (3.50) | -43.13 (-44.31 to -41.95), 1.5e-133 | 30% / 70% | 22% / 20% | -0.23% (-0.47 to +0.01) | 0.80 |

Mean weight change at 0 V/m (step 9, mean of the reps) at 10 s +16.82%, 30 s +7.52%, 60 s +5.93%, 120 s +4.81%, 180 s +4.35%.
NetCons potentiated in at least 90% of the 100 repetitions at 0 V/m: 63 of 228; in at most 10%: 51.

## Figures

- `fig_A_rate_plv_vs_field`: population rate (top; step 9 with its 95% CI) and PLV of the pooled spikes (bottom; steps 6 and 8) against the field.
- `fig_B_step9_rate_change`: step 9, change of the population rate from 0 V/m (mean of 100 repetitions with its 95% CI; filled markers: Holm p < 0.05; y axis linear within +-1 Hz, logarithmic beyond).
- `fig_C_step8_levels`: step 8, RS rate in 5-s bins at every field (left), the histogram of those bins for 0-200 V/m with the split (middle), and the rate of FS cell 41 against the RS rate in the same bins (right).
- `fig_D_stdp_weights`: mean RS->RS weight change against time (step 9, mean of the reps, with the 95% CI at 0 V/m; step 8, single simulations coloured by the RS level of their last 30 s) and after 180 s against the field (steps 6, 8, 9).
- The package's own figures (1-12) are in the run folder's `figures_20261029_184356/`.

## Notes

- The two RS levels of step 8 are a description of the 5-s rates (the split at 45.25 Hz is this script's); this run cannot tell whether they come from the FS current (set to the highest value before the network switches to the FS state, 2026-10-28), from STDP, or from both: the burn-in (no STDP, 20 s) ended at the low level.
- Step 9 gives each repetition its own noise and starts STDP from the same weights. Every repetition's RS rate at 0 V/m lies between the two step-8 levels; step 9 saved no time course, so whether a repetition switches between the levels or sits between them cannot be checked here.
- Welch's test treats the 100 repetitions of a field as independent samples (same burn-in state, different noise seeds); Mann-Whitney U is given as a check that needs no normality.
- The zoom of step 8 (0.0167-0.0833 V/m) was spent on the level difference, not on a field effect.
