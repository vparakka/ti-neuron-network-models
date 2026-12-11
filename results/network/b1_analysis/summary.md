# Analysis of run_20261026_214010

Run folder: `<working copy>/TI_activity_network/vierling_claassen_2010_2026_10_13/tinet_runs/run_20261026_214010` (copied from IU). dt 0.001 ms; 1.15515 nA per RS cell (steps 8 and 9); 60 s of TI per simulation at the 20 Hz beat (f1 1000 Hz); step 9: 100 repetitions per field, OU noise 0.05 nA with tau 3 ms at every cell. GPU hours on the H100 (from the merged files): grid_parallel 0.64, grid_perpendicular 0.65, grid_parallel_baseline 1.32, burn-in 0.10, grid_parallel_noisy 57.50; in all 60.2.

Rate: spikes after the first 0.1 s of TI divided by 59.9 s. PLV: vector strength of the spike phases relative to the 20 Hz beat (same 0.1 s left out), with the Rayleigh p of `compute_plv`. Population rates are means over the population's cells (36 RS, 6 FS, 6 LTS); the population PLV is that of the pooled spikes of its cells (the package's figures average the per-cell PLV instead; both are in `steps6-8_population.csv`).

## In brief

- Without the current (steps 6 and 7), no cell fires at all up to 508.4 V/m parallel and 508.4 V/m perpendicular (the first 0.1 s of TI included). LTS cells exceed 1 Hz from 591.3 V/m in both orientations (60 Hz parallel and 72.7 Hz perpendicular at 800 V/m); RS cells exceed 1 Hz only perpendicular at 800 V/m (21.2 Hz; parallel 0.556 Hz); FS cells fire 40 spikes in all of steps 6 and 7, 38 of them in the first 0.1 s of TI, which the rates leave out.
- With the 40 Hz current (step 8, one simulation per field), single simulations at 0.1-2 V/m differ from 0 V/m by up to 0.042 Hz (RS) and 0.245 Hz (LTS). The change stays above that range from 82.9 V/m (RS) and 96.5 V/m (LTS) and reaches +2.89 Hz (RS, +7.2% of 39.95 Hz) and +36.12 Hz (LTS, +78.2% of 46.19 Hz) at 800 V/m. Every RS cell is phase-locked to the beat (Rayleigh p < 0.05) from 238.8 V/m and every LTS cell from 151.8 V/m; the PLV of the pooled spikes at 800 V/m is 0.41 (RS) and 0.50 (LTS). FS cells fire no spike.
- With current and noise (step 9, 100 repetitions per field), fields of 0.1-2 V/m did not change the RS or LTS rate detectably: no field differs from 0 V/m after Holm's correction (uncorrected p < 0.05: 0 of 20 fields for RS, 1 for LTS), and neither slope differs from 0 (RS +0.00082 Hz per V/m, 95% CI -0.00046 to 0.0021, p = 0.21; LTS +0.00099, -0.0064 to 0.0083, p = 0.79). A change of 0.00725 Hz (RS, 0.018% of 40.68 Hz) or 0.0385 Hz (LTS, 0.079% of 48.65 Hz) between one field and 0 V/m would have been detected with 80% power (alpha 0.05, uncorrected). FS cells fire no spike.
- At 0 V/m the rates with noise (step 9, mean of 100 repetitions) are 40.68 Hz (RS) and 48.65 Hz (LTS); without noise (step 8, one simulation) 39.95 and 46.19 Hz.

## Checks

- `grid_parallel.npz`: 43,330 spikes; pointers consistent: True; per-train counts equal `n_spikes`: True; spike times 0.000933-59.996703 s; unsorted trains: 0; rate, PLV and Rayleigh p of every cell recomputed from the spike times: largest differences 0 Hz, 0, 0.
- `grid_perpendicular.npz`: 95,589 spikes; pointers consistent: True; per-train counts equal `n_spikes`: True; spike times 0.000882-59.999666 s; unsorted trains: 0; rate, PLV and Rayleigh p of every cell recomputed from the spike times: largest differences 0 Hz, 0, 0.
- `grid_parallel_baseline.npz`: 6,866,944 spikes; pointers consistent: True; per-train counts equal `n_spikes`: True; spike times 0.000839-59.999996 s; unsorted trains: 0; rate, PLV and Rayleigh p of every cell recomputed from the spike times: largest differences 0 Hz, 6.94e-18, 1.11e-16.
- `grid_parallel_noisy.npz`: 100 repetitions per field, all 2,100 seeds distinct: True; cell types as in the other grids: True; spikes per cell minus rate x 59.9 s (the spikes of the first 0.1 s): 0 to 8.
- Burn-in (prep on IU): mean rate over its last 5 s RS 40.02 Hz (cells 30.8-56.8 Hz), FS 0.00 Hz, LTS 45.97 Hz.
- Step 8, rate in 10-s bins (0.1, 10, 20, 30, 40, 50, 60 s): RS at 0 V/m 39.9-40.1 Hz; LTS at 0 V/m 46-46.5 Hz; RS at 800 V/m 42.8-42.9 Hz; LTS at 800 V/m 82.1-82.6 Hz.
- Figure folders of the IU finish jobs: `figures_20261027_101451` 50 files, 25 PNGs, 25 of them equal to the latest complete folder's; `figures_20261027_101556` 4 files, 2 PNGs, 2 of them equal to the latest complete folder's; `figures_20261027_103716` 50 files, 25 PNGs, 25 of them equal to the latest complete folder's; latest complete folder `figures_20261027_103716`.

## Steps 6 and 7: no current, one simulation per field (10-800 V/m)

| Population | Orientation | First field with rate > 1 Hz (V/m) | Rate at 687.8 / 800 V/m (Hz) | PLV of the pooled spikes at 800 V/m | Cells with Rayleigh p < 0.05 at 800 V/m | First field with any spike, the first 0.1 s included (V/m) | Spikes in the first 0.1 s, all fields |
|:--|:--|--:|--:|--:|--:|--:|--:|
| RS | parallel | none | 0.417 / 0.556 | 1.00 | 4 of 36 | 591.3 | 108 |
| RS | perpendicular | 800 | 0.89 / 21.2 | 0.95 | 36 of 36 | 591.3 | 157 |
| FS | parallel | none | 0 / 0 | — | 0 of 6 | 591.3 | 18 |
| FS | perpendicular | none | 0 / 0.00556 | — | 0 of 6 | 591.3 | 20 |
| LTS | parallel | 591.3 | 34.2 / 60 | 0.71 | 6 of 6 | 591.3 | 71 |
| LTS | perpendicular | 591.3 | 40 / 72.7 | 0.53 | 6 of 6 | 591.3 | 65 |

## Step 8: 40 Hz current, parallel field, one simulation per field (0-800 V/m)

- RS: 39.95 Hz at 0 V/m. Change from 0 V/m over 0.1-2 V/m (one simulation each): -0.042 to +0.036 Hz. From 82.9 V/m on, the change stays above that range at every higher field; from 238.8 V/m on, every RS cell is phase-locked to the beat (Rayleigh p < 0.05) at every higher field.
- LTS: 46.19 Hz at 0 V/m. Change from 0 V/m over 0.1-2 V/m (one simulation each): -0.245 to +0.214 Hz. From 96.5 V/m on, the change stays above that range at every higher field; from 151.8 V/m on, every LTS cell is phase-locked to the beat (Rayleigh p < 0.05) at every higher field.
- FS: no spike at any field (FS spikes in all of step 8: 0).

| E (V/m) | 2 | 10 | 52.7 | 96.5 | 151.8 | 205.3 | 323.1 | 437.1 | 591.3 | 800 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| RS rate change (Hz) | -0.02 | -0.03 | -0.01 | +0.07 | +0.15 | +0.31 | +0.71 | +1.29 | +1.88 | +2.89 |
| RS PLV (pooled) | 0.00 | 0.00 | 0.00 | 0.01 | 0.03 | 0.06 | 0.14 | 0.23 | 0.34 | 0.41 |
| LTS rate change (Hz) | -0.02 | +0.03 | +0.14 | +0.29 | +0.58 | +1.28 | +3.61 | +9.05 | +20.16 | +36.12 |
| LTS PLV (pooled) | 0.01 | 0.01 | 0.01 | 0.02 | 0.04 | 0.08 | 0.20 | 0.29 | 0.43 | 0.50 |

## Step 9: current and noise, parallel field, 0-2 V/m, 100 repetitions per field

| Population | Rate at 0 V/m, mean (SD of reps) | Largest change from 0 V/m over 0.1-2 V/m | Fields with Welch p < 0.05, raw / Holm | Slope of rate on field, Hz per V/m (95% CI), p | Smallest change detectable (80% power, alpha 0.05) |
|:--|--:|--:|--:|--:|--:|
| RS | 40.679 Hz (0.018) | +0.0044 Hz at 0.6 V/m (p = 0.098) | 0 / 0 of 20 | +0.00082 (-0.00046 to 0.0021), p = 0.21 | 0.00725 Hz |
| FS | no spike (0 Hz in every simulation) | — | — | — | — |
| LTS | 48.648 Hz (0.097) | -0.0311 Hz at 0.2 V/m (p = 0.031) | 1 / 0 of 20 | +0.00099 (-0.0064 to 0.0083), p = 0.79 | 0.0385 Hz |

FS cells fired no spike after the first 0.1 s in any of the 2,100 step-9 simulations (FS spikes in the first 0.1 s: 0).

## Figures

- `fig_A_rate_plv_vs_field`: population rate (top) and PLV of the pooled spikes (bottom) against the field for steps 6-8; no PLV is drawn where a population fired fewer than 3 spikes.
- `fig_B_step9_rate_change`: step 9, change of the population rate from 0 V/m (mean of 100 repetitions with its 95% CI; * Holm p < 0.05) and, for comparison, the step-8 single simulations at the same fields.
- The package's own figures 1-11 (network versions, per population) are in the run folder's `figures_20261027_103716/`.
