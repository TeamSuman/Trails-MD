# Sub-optimal-CV benchmark: WTMetaD on bad CVs vs low-knowledge exploration


Pre-registered criteria (written before any run):

* WTMetaD **struggles** with a bad CV: best-of-sweep bad-CV WTMetaD finds fewer basins (median over seeds) than the best true-CV WTMetaD at the same budget, or needs >= 3x more steps to reach K basins (K = median basins of the true-CV run; Kaplan-Meier median over seeds, censored at the budget; inf = median not reached).
* Low-knowledge **win**: an arm finds >= as many basins (median) as best-of-sweep bad-CV WTMetaD and reaches K basins (K = median found by the bad-CV run) >= 2x faster (KM medians), or finds (in >= half of its seeds) a basin that bad-CV WTMetaD never finds in any seed of any sweep configuration.
* **Overall win** (PI framing) = struggles AND win. Best-of-sweep is chosen on the same seeds it is reported on (optimistic for WTMetaD, i.e. conservative for the claim). The true-CV reference gets a smaller sweep than bad CVs where the sweep was reduced (see config).

## muller_brown_hot

budget 1.00e+06 steps per run, 5 seeds (some arms fewer if noted), 3 true basins. Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.

| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |
|---|---|---|---|---|---|---|---|
| WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2` | true | 3 [3, 3] / 3 | 2.3e+04 | 1.00 | 0.10 | 1.00e+06 | 7 |
| WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1` | true | 3 [3, 3] / 3 | 2.66e+04 | 1.00 | 0.18 | 1.00e+06 | 7 |
| WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf30_h2` | partial | 3 [3, 3] / 3 | 1.87e+04 | 1.00 | 0.38 | 1.00e+06 | 5 |
| WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1` | partial | 3 [3, 3] / 3 | 3.59e+04 | 0.80 | 0.45 | 1.00e+06 | 5 |
| WTMetaD (best-of-sweep) `wtmetad_cv_rotated_bf10_h2` | rotated | 3 [3, 3] / 3 | 1.65e+04 | 0.90 | 0.47 | 1.00e+06 | 5 |
| WTMetaD (default bf10 h1) `wtmetad_cv_rotated_bf10_h1` | rotated | 3 [3, 3] / 3 | 2.66e+04 | 1.00 | 0.50 | 1.00e+06 | 5 |
| WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h2` | pca_start | 3 [3, 3] / 3 | 3.38e+04 | 1.00 | 0.17 | 1.00e+06 | 7 |
| WTMetaD (default bf10 h1) `wtmetad_cv_pca_start_bf10_h1` | pca_start | 3 [3, 3] / 3 | 3.81e+04 | 1.00 | 0.17 | 1.00e+06 | 7 |
| `trailsmd_density_gen` | generic features, no CV | 3 [3, 3] / 3 | 5.46e+04 | 1.00 | 0.17 | 1.00e+06 | 2 |
| `trailsmd_fps_gen` | generic features, no CV | 3 [3, 3] / 3 | 6.46e+04 | 1.00 | 0.26 | 1.00e+06 | 4 |
| `least_counts_gen` | generic features, no CV | 3 [3, 3] / 3 | 7.34e+04 | 1.00 | 0.21 | 1.00e+06 | 1 |
| `fps_gen` | generic features, no CV | 3 [3, 3] / 3 | 7.76e+04 | 1.00 | 0.27 | 1.00e+06 | 2 |
| `pathgennie_gen` | generic features, no CV | 3 [3, 3] / 3 | 1.41e+05 | 1.00 | 0.65 | 1.00e+06 | 1 |
| `wtmetad_true_cvs_fair` (exact-hill reference impl.) | true | 3 [3, 3] / 3 | 2.3e+04 | 1.00 | 0.18 | 1.00e+06 | 58 |

Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:

* WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2`: 1:0, 2:8.61e+03, 3:2.3e+04
* WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1`: 1:0, 2:1.22e+04, 3:2.66e+04
* WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf30_h2`: 1:0, 2:1.79e+04, 3:1.87e+04
* WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1`: 1:0, 2:2.37e+04, 3:3.59e+04
* WTMetaD (best-of-sweep) `wtmetad_cv_rotated_bf10_h2`: 1:0, 2:1.43e+04, 3:1.65e+04
* WTMetaD (default bf10 h1) `wtmetad_cv_rotated_bf10_h1`: 1:0, 2:2.23e+04, 3:2.66e+04
* WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h2`: 1:0, 2:2.44e+04, 3:3.38e+04
* WTMetaD (default bf10 h1) `wtmetad_cv_pca_start_bf10_h1`: 1:0, 2:2.95e+04, 3:3.81e+04
* `trailsmd_density_gen`: 1:0, 2:3.44e+04, 3:5.46e+04
* `trailsmd_fps_gen`: 1:0, 2:4.46e+04, 3:6.46e+04
* `least_counts_gen`: 1:0, 2:4.6e+04, 3:7.34e+04
* `fps_gen`: 1:0, 2:4.16e+04, 3:7.76e+04
* `pathgennie_gen`: 1:0, 2:9.13e+04, 3:1.41e+05

Sweep (mean basins found over seeds; KM last basin): true: bf10_h1 found 3.0 (KM-last 2.66e+04); bf30_h2 found 3.0 (KM-last 2.3e+04) | partial: bf10_h1 found 3.0 (KM-last 3.59e+04); bf10_h2 found 3.0 (KM-last 2.52e+04); bf30_h1 found 3.0 (KM-last 2.66e+04); bf30_h2 found 3.0 (KM-last 1.87e+04) | rotated: bf10_h1 found 3.0 (KM-last 2.66e+04); bf10_h2 found 3.0 (KM-last 1.65e+04); bf30_h1 found 3.0 (KM-last 2.37e+04); bf30_h2 found 3.0 (KM-last 2.08e+04) | pca_start: start_bf10_h1 found 3.0 (KM-last 3.81e+04); start_bf10_h2 found 3.0 (KM-last 3.38e+04); start_bf30_h1 found 3.0 (KM-last 3.52e+04); start_bf30_h2 found 3.0 (KM-last 3.59e+04)

Rotated CV angle rule: unit vector at (angle of start-minimum -> farthest-minimum displacement) + 45 deg counter-clockwise: path -50.1 deg, CV -5.1 deg.

PCA-of-start-basin CV: `pca2_latent`, eigenvalues of the 2 retained components (seed 0): [0.03153905399665979, 0.004425871094913833].

## hidden_barrier_mb

budget 5.00e+06 steps per run, 3 seeds (some arms fewer if noted), 6 true basins. Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.

| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |
|---|---|---|---|---|---|---|---|
| WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2` | true | 6 [6, 6] / 6 | 1.95e+05 | 0.56 | 0.02 | 5.00e+06 | 61 |
| WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1` | true | 6 [6, 6] / 6 | 3.3e+05 | 0.50 | 0.05 | 5.00e+06 | 60 |
| WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf30_h1` | partial | 6 [6, 6] / 6 | 3.26e+06 | 0.39 | 0.06 | 5.00e+06 | 47 |
| WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1` | partial | 5 [5, 6] / 6 | inf | 0.28 | 0.12 | 5.00e+06 | 47 |
| WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h2` | pca_start | 6 [6, 6] / 6 | 1.14e+06 | 0.39 | 0.15 | 5.00e+06 | 46 |
| WTMetaD (default bf10 h1) `wtmetad_cv_pca_start_bf10_h1` | pca_start | 6 [6, 6] / 6 | 1.62e+06 | 0.44 | 0.15 | 5.00e+06 | 46 |
| `trailsmd_density_gen` | generic features, no CV | 6 [6, 6] / 6 | 5.11e+05 | 0.39 | 0.23 | 5.00e+06 | 26 |
| `trailsmd_fps_gen` | generic features, no CV | 6 [6, 6] / 6 | 5.23e+05 | 0.39 | 0.24 | 5.00e+06 | 44 |
| `least_counts_gen` | generic features, no CV | 6 [6, 6] / 6 | 9.59e+05 | 0.44 | 0.28 | 5.00e+06 | 13 |
| `fps_gen` | generic features, no CV | 6 [6, 6] / 6 | 8.79e+05 | 0.44 | 0.20 | 5.00e+06 | 14 |
| `pathgennie_gen` | generic features, no CV | 2 [2, 2] / 6 | inf | 0.00 | 0.66 | 5.00e+06 | 11 |
| `trailsmd_density_obs` | generic features, no CV | 3 [3, 3] / 6 | inf | 0.17 | 0.29 | 5.00e+06 | 18 |

Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:

* WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2`: 1:0, 2:2.86e+04, 3:1.09e+05, 4:1.26e+05, 5:1.75e+05, 6:1.95e+05
* WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1`: 1:0, 2:4.58e+04, 3:1.49e+05, 4:1.78e+05, 5:3.22e+05, 6:3.3e+05
* WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf30_h1`: 1:0, 2:8.03e+04, 3:9.18e+04, 4:2.5e+06, 5:2.62e+06, 6:3.26e+06
* WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1`: 1:0, 2:1.06e+05, 3:1.38e+05, 4:1.06e+06, 5:1.25e+06, 6:inf
* WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h2`: 1:0, 2:4.88e+04, 3:1.61e+05, 4:1.98e+05, 5:2.87e+05, 6:1.14e+06
* WTMetaD (default bf10 h1) `wtmetad_cv_pca_start_bf10_h1`: 1:0, 2:6.02e+04, 3:3.39e+05, 4:1.31e+06, 5:1.44e+06, 6:1.62e+06
* `trailsmd_density_gen`: 1:0, 2:1.15e+05, 3:2.58e+05, 4:3.39e+05, 5:4.88e+05, 6:5.11e+05
* `trailsmd_fps_gen`: 1:0, 2:7.45e+04, 3:3.39e+05, 4:3.67e+05, 5:5.11e+05, 6:5.23e+05
* `least_counts_gen`: 1:0, 2:2.29e+05, 3:6.66e+05, 4:7.01e+05, 5:9.48e+05, 6:9.59e+05
* `fps_gen`: 1:0, 2:9.75e+04, 3:4.48e+05, 4:4.94e+05, 5:8.67e+05, 6:8.79e+05
* `pathgennie_gen`: 1:0, 2:2.68e+05, 3:inf, 4:inf, 5:inf, 6:inf
* `trailsmd_density_obs`: 1:0, 2:5.4e+05, 3:5.51e+05, 4:inf, 5:inf, 6:inf

Sweep (mean basins found over seeds; KM last basin): true: bf10_h1 found 6.0 (KM-last 3.3e+05); bf30_h2 found 6.0 (KM-last 1.95e+05) | partial: bf10_h1 found 5.3 (KM-last inf); bf10_h2 found 5.7 (KM-last 4.81e+06); bf30_h1 found 5.7 (KM-last 3.26e+06); bf30_h2 found 5.3 (KM-last inf) | pca_start: start_bf10_h1 found 6.0 (KM-last 1.62e+06); start_bf10_h2 found 6.0 (KM-last 1.14e+06); start_bf30_h1 found 6.0 (KM-last 1.64e+06); start_bf30_h2 found 6.0 (KM-last 2.67e+06)

PCA-of-start-basin CV: `pca2_latent`, eigenvalues of the 2 retained components (seed 0): [0.026941286307570218, 0.018159694753123838].

## mechanism_switch

budget 6.00e+06 steps per run, 3 seeds (some arms fewer if noted), 3 true basins. Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.

| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |
|---|---|---|---|---|---|---|---|
| WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2` | true | 3 [3, 3] / 3 | 3.9e+05 | 0.33 | 0.00 | 6.00e+06 | 99 |
| WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1` | true | 3 [3, 3] / 3 | 6.65e+05 | 1.00 | 0.02 | 6.00e+06 | 98 |
| WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf10_h2` | partial | 3 [3, 3] / 3 | 1.79e+06 | 0.50 | 0.12 | 6.00e+06 | 42 |
| WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1` | partial | 2 [2, 2] / 3 | inf | 0.50 | 0.12 | 6.00e+06 | 42 |
| WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h1` | pca_start | 1 [1, 2] / 3 | inf | 0.00 | 0.16 | 6.00e+06 | 41 |
| `trailsmd_density_gen` | generic features, no CV | 3 [3, 3] / 3 | 2.26e+06 | 0.17 | 0.37 | 6.00e+06 | 10 |
| `trailsmd_fps_gen` | generic features, no CV | 3 [3, 3] / 3 | 2.67e+06 | 0.00 | 0.40 | 6.00e+06 | 9 |
| `least_counts_gen` | generic features, no CV | 2 [2, 2] / 3 | inf | 0.33 | 0.57 | 6.00e+06 | 7 |
| `fps_gen` | generic features, no CV | 3 [2, 3] / 3 | 4.99e+06 | 0.33 | 0.41 | 6.00e+06 | 7 |
| `pathgennie_gen` | generic features, no CV | 1 [1, 2] / 3 | inf | 0.17 | 0.62 | 6.00e+06 | 6 |

Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:

* WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2`: 1:0, 2:9e+04, 3:3.9e+05
* WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1`: 1:0, 2:2.15e+05, 3:6.65e+05
* WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf10_h2`: 1:0, 2:9e+04, 3:1.79e+06
* WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1`: 1:0, 2:1.05e+05, 3:inf
* WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h1`: 1:0, 2:inf, 3:inf
* `trailsmd_density_gen`: 1:0, 2:1.38e+06, 3:2.26e+06
* `trailsmd_fps_gen`: 1:0, 2:1.22e+06, 3:2.67e+06
* `least_counts_gen`: 1:0, 2:4.29e+06, 3:inf
* `fps_gen`: 1:0, 2:2.32e+06, 3:4.99e+06
* `pathgennie_gen`: 1:0, 2:inf, 3:inf

Sweep (mean basins found over seeds; KM last basin): true: bf10_h1 found 3.0 (KM-last 6.65e+05); bf30_h2 found 3.0 (KM-last 3.9e+05) | partial: bf10_h1 found 2.3 (KM-last inf); bf10_h2 found 3.0 (KM-last 1.79e+06); bf30_h1 found 2.3 (KM-last inf); bf30_h2 found 2.3 (KM-last inf) | pca_start: start_bf10_h1 found 1.3 (KM-last inf); start_bf10_h2 found 1.0 (KM-last inf); start_bf30_h1 found 1.0 (KM-last inf); start_bf30_h2 found 1.0 (KM-last inf)

PCA-of-start-basin CV: `pca2_latent`, eigenvalues of the 2 retained components (seed 0): [0.06141652962501409, 0.05079703972692434].

## many_basin

budget 1.00e+06 steps per run, 3 seeds (some arms fewer if noted), 21 true basins. Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.

| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |
|---|---|---|---|---|---|---|---|
| WTMetaD (best-of-sweep) `wtmetad_cv_true_bf10_h1` | true | 20 [20, 20] / 21 | inf | - | 0.05 | 1.00e+06 | 56 |
| WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h1` | pca_start | 19 [18, 20] / 21 | inf | - | 0.11 | 1.00e+06 | 8 |
| `trailsmd_density_gen` | generic features, no CV | 21 [21, 21] / 21 | 4.92e+05 | - | 0.04 | 1.00e+06 | 5 |
| `trailsmd_fps_gen` | generic features, no CV | 21 [20, 21] / 21 | 7.97e+05 | - | 0.04 | 1.00e+06 | 5 |
| `least_counts_gen` | generic features, no CV | 17 [16, 18] / 21 | inf | - | 0.04 | 1.00e+06 | 3 |
| `fps_gen` | generic features, no CV | 21 [21, 21] / 21 | 4.49e+05 | - | 0.03 | 1.00e+06 | 3 |
| `pathgennie_gen` | generic features, no CV | 16 [14, 17] / 21 | inf | - | 0.30 | 1.00e+06 | 3 |

Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:

* WTMetaD (best-of-sweep) `wtmetad_cv_true_bf10_h1`: 1:0, 2:1.39e+04, 3:2.35e+04, 4:2.4e+04, 5:3.07e+04, 6:3.12e+04, 7:4.03e+04, 8:5.86e+04, 9:7.44e+04, 10:7.87e+04, 11:1.18e+05, 12:1.33e+05 ...
* WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf10_h1`: 1:0, 2:2.3e+04, 3:3.02e+04, 4:3.89e+04, 5:5.42e+04, 6:6.24e+04, 7:7.58e+04, 8:7.78e+04, 9:7.92e+04, 10:8.4e+04, 11:1.01e+05, 12:1.04e+05 ...
* `trailsmd_density_gen`: 1:0, 2:3.84e+04, 3:3.94e+04, 4:4.42e+04, 5:5.76e+04, 6:6.34e+04, 7:6.53e+04, 8:7.68e+04, 9:8.26e+04, 10:8.74e+04, 11:9.98e+04, 12:1.04e+05 ...
* `trailsmd_fps_gen`: 1:0, 2:2.02e+04, 3:3.74e+04, 4:4.8e+04, 5:4.9e+04, 6:5.18e+04, 7:7.2e+04, 8:9.12e+04, 9:9.6e+04, 10:1.03e+05, 11:1.03e+05, 12:1.05e+05 ...
* `least_counts_gen`: 1:0, 2:3.65e+04, 3:4.9e+04, 4:5.47e+04, 5:7.1e+04, 6:7.49e+04, 7:1.42e+05, 8:1.6e+05, 9:1.7e+05, 10:1.9e+05, 11:2.18e+05, 12:2.48e+05 ...
* `fps_gen`: 1:0, 2:1.82e+04, 3:3.84e+04, 4:4.13e+04, 5:5.86e+04, 6:6.05e+04, 7:7.2e+04, 8:7.39e+04, 9:8.06e+04, 10:8.16e+04, 11:8.83e+04, 12:1.03e+05 ...
* `pathgennie_gen`: 1:0, 2:3.58e+04, 3:5.62e+04, 4:6.31e+04, 5:8.04e+04, 6:9.12e+04, 7:1.91e+05, 8:2.49e+05, 9:2.85e+05, 10:4.28e+05, 11:4.53e+05, 12:4.53e+05 ...

Sweep (mean basins found over seeds; KM last basin): true: bf10_h1 found 20.3 (KM-last inf) | pca_start: start_bf10_h1 found 19.0 (KM-last inf); start_bf10_h2 found 18.3 (KM-last inf); start_bf30_h1 found 19.0 (KM-last inf); start_bf30_h2 found 18.7 (KM-last inf)

PCA-of-start-basin CV: `pca2_latent`, eigenvalues of the 2 retained components (seed 0): [0.03844847650904838, 0.017057085873462635].

## embedded_switches

budget 1.50e+06 steps per run, 3 seeds (some arms fewer if noted), 32 true basins. Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.

| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |
|---|---|---|---|---|---|---|---|
| WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2` | true | 31 [30, 32] / 32 | inf | 0.67 | 0.52 | 1.50e+06 | 46 |
| WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1` | true | 22 [22, 23] / 32 | inf | 0.45 | 0.59 | 1.50e+06 | 46 |
| WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf30_h2` | pca_start | 8 [8, 8] / 32 | inf | 0.11 | 0.74 | 1.50e+06 | 89 |
| WTMetaD (default bf10 h1) `wtmetad_cv_pca_start_bf10_h1` | pca_start | 7 [6, 8] / 32 | inf | 0.10 | 0.74 | 1.50e+06 | 90 |
| `trailsmd_density_gen` | generic features, no CV | 7 [7, 8] / 32 | inf | 0.09 | 0.79 | 1.50e+06 | 4 |
| `trailsmd_fps_gen` | generic features, no CV | 6 [5, 7] / 32 | inf | 0.07 | 0.79 | 1.50e+06 | 3 |
| `least_counts_gen` | generic features, no CV | 6 [6, 6] / 32 | inf | 0.06 | 0.79 | 1.50e+06 | 3 |
| `fps_gen` | generic features, no CV | 8 [8, 8] / 32 | inf | 0.10 | 0.77 | 1.50e+06 | 3 |
| `pathgennie_gen` | generic features, no CV | 6 [6, 7] / 32 | inf | 0.07 | 0.71 | 1.50e+06 | 2 |
| `trailsmd_density_obs` | generic features, no CV | 6 [5, 6] / 32 | inf | 0.06 | 0.78 | 1.50e+06 | 4 |

Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:

* WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2`: 1:0, 2:2.16e+04, 3:2.74e+04, 4:5.76e+04, 5:7.49e+04, 6:1.01e+05, 7:1.57e+05, 8:1.7e+05, 9:2.26e+05, 10:2.56e+05, 11:2.62e+05, 12:2.81e+05 ...
* WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1`: 1:0, 2:2.74e+04, 3:6.19e+04, 4:6.34e+04, 5:8.78e+04, 6:1.18e+05, 7:1.73e+05, 8:2.19e+05, 9:2.53e+05, 10:3.84e+05, 11:4.02e+05, 12:4.16e+05 ...
* WTMetaD (best-of-sweep) `wtmetad_cv_pca_start_bf30_h2`: 1:0, 2:4.61e+04, 3:9.94e+04, 4:3.48e+05, 5:5.5e+05, 6:9.48e+05, 7:9.66e+05, 8:9.92e+05, 9:inf, 10:inf, 11:inf, 12:inf ...
* WTMetaD (default bf10 h1) `wtmetad_cv_pca_start_bf10_h1`: 1:0, 2:4.9e+04, 3:2.94e+05, 4:4.94e+05, 5:6.91e+05, 6:1e+06, 7:1.46e+06, 8:inf, 9:inf, 10:inf, 11:inf, 12:inf ...
* `trailsmd_density_gen`: 1:0, 2:4.61e+04, 3:9.22e+04, 4:3.72e+05, 5:3.95e+05, 6:1.02e+06, 7:1.28e+06, 8:inf, 9:inf, 10:inf, 11:inf, 12:inf ...
* `trailsmd_fps_gen`: 1:0, 2:5.18e+04, 3:1.84e+05, 4:4.58e+05, 5:1.05e+06, 6:1.13e+06, 7:inf, 8:inf, 9:inf, 10:inf, 11:inf, 12:inf ...
* `least_counts_gen`: 1:0, 2:3.74e+04, 3:1.47e+05, 4:6.71e+05, 5:7.43e+05, 6:1.37e+06, 7:inf, 8:inf, 9:inf, 10:inf, 11:inf, 12:inf ...
* `fps_gen`: 1:0, 2:1.73e+04, 3:1.3e+05, 4:2.76e+05, 5:3.02e+05, 6:5.3e+05, 7:1.19e+06, 8:1.28e+06, 9:inf, 10:inf, 11:inf, 12:inf ...
* `pathgennie_gen`: 1:0, 2:5.94e+04, 3:7.57e+05, 4:9.35e+05, 5:1.14e+06, 6:1.47e+06, 7:inf, 8:inf, 9:inf, 10:inf, 11:inf, 12:inf ...
* `trailsmd_density_obs`: 1:0, 2:5.76e+04, 3:3.31e+05, 4:4.52e+05, 5:7.6e+05, 6:1.1e+06, 7:inf, 8:inf, 9:inf, 10:inf, 11:inf, 12:inf ...

Sweep (mean basins found over seeds; KM last basin): true: bf10_h1 found 22.3 (KM-last inf); bf30_h2 found 31.0 (KM-last inf) | pca_start: start_bf10_h1 found 7.7 (KM-last inf); start_bf30_h2 found 8.0 (KM-last inf)

PCA-of-start-basin CV: `pca2_obs`, eigenvalues of the 2 retained components (seed 0): [1.223642699921558, 0.8179352615116054].

## decoy_trap

budget 2.00e+06 steps per run, 3 seeds (some arms fewer if noted), 4 true basins. Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.

| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |
|---|---|---|---|---|---|---|---|
| WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2` | true | 4 [4, 4] / 4 | 1.89e+04 | 1.00 | 0.12 | 2.00e+06 | 16 |
| WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1` | true | 4 [4, 4] / 4 | 2.98e+04 | 1.00 | 0.11 | 2.00e+06 | 15 |
| WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf30_h2` | partial | 2 [2, 3] / 4 | inf | 0.42 | 0.34 | 2.00e+06 | 12 |
| WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1` | partial | 2 [2, 2] / 4 | inf | 0.25 | 0.41 | 2.00e+06 | 13 |
| `trailsmd_density_gen` | generic features, no CV | 4 [4, 4] / 4 | 1.62e+05 | 0.25 | 0.51 | 2.00e+06 | 6 |
| `trailsmd_fps_gen` | generic features, no CV | 4 [4, 4] / 4 | 1.7e+05 | 0.50 | 0.53 | 2.00e+06 | 17 |
| `least_counts_gen` | generic features, no CV | 4 [4, 4] / 4 | 1.68e+05 | 0.17 | 0.45 | 2.00e+06 | 4 |
| `fps_gen` | generic features, no CV | 4 [4, 4] / 4 | 4.9e+05 | 0.50 | 0.42 | 2.00e+06 | 4 |
| `pathgennie_gen` | generic features, no CV | 2 [2, 2] / 4 | inf | 0.25 | 0.71 | 2.00e+06 | 3 |

Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:

* WTMetaD (best-of-sweep) `wtmetad_cv_true_bf30_h2`: 1:0, 2:7.36e+03, 3:9.28e+03, 4:1.89e+04
* WTMetaD (default bf10 h1) `wtmetad_cv_true_bf10_h1`: 1:0, 2:9.28e+03, 3:1.25e+04, 4:2.98e+04
* WTMetaD (best-of-sweep) `wtmetad_cv_partial_bf30_h2`: 1:0, 2:7.36e+03, 3:inf, 4:inf
* WTMetaD (default bf10 h1) `wtmetad_cv_partial_bf10_h1`: 1:0, 2:8.32e+03, 3:inf, 4:inf
* `trailsmd_density_gen`: 1:0, 2:3.58e+04, 3:1.45e+05, 4:1.62e+05
* `trailsmd_fps_gen`: 1:0, 2:3.14e+04, 3:1.17e+05, 4:1.7e+05
* `least_counts_gen`: 1:0, 2:2.56e+04, 3:1.47e+05, 4:1.68e+05
* `fps_gen`: 1:0, 2:4.86e+04, 3:4.54e+05, 4:4.9e+05
* `pathgennie_gen`: 1:0, 2:1.81e+05, 3:inf, 4:inf

Sweep (mean basins found over seeds; KM last basin): true: bf10_h1 found 4.0 (KM-last 2.98e+04); bf30_h2 found 4.0 (KM-last 1.89e+04) | partial: bf10_h1 found 2.0 (KM-last inf); bf10_h2 found 2.0 (KM-last inf); bf30_h1 found 2.0 (KM-last inf); bf30_h2 found 2.7 (KM-last inf)

## Verdicts against the pre-registered criteria

| landscape | bad CV | WTMetaD found, best-of-sweep (per seed) / default median | true-CV found (per seed) | K | KM steps to K: bad vs true | slow-down | P(bad faster than true) | struggles? | best low-knowledge arm (found, KM steps to K_bad, ratio bad/arm, P(arm faster than bad), extra basins) | win? | overall | true CV = all latent coords? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| muller_brown_hot | partial | 3 [3, 3, 3, 3, 3] / 3 | 3 [3, 3, 3, 3, 3] | 3 | 1.87e+04 vs 2.3e+04 | 0.8x | 0.68 | no | `trailsmd_density_gen`: 3, 5.46e+04, 0.3x, 0.00, extra - | no | no | yes |
| muller_brown_hot | rotated | 3 [3, 3, 3, 3, 3] / 3 | 3 [3, 3, 3, 3, 3] | 3 | 1.65e+04 vs 2.3e+04 | 0.7x | 0.80 | no | `trailsmd_density_gen`: 3, 5.46e+04, 0.3x, 0.00, extra - | no | no | yes |
| muller_brown_hot | pca_start | 3 [3, 3, 3, 3, 3] / 3 | 3 [3, 3, 3, 3, 3] | 3 | 3.38e+04 vs 2.3e+04 | 1.5x | 0.00 | no | `trailsmd_density_gen`: 3, 5.46e+04, 0.6x, 0.00, extra - | no | no | yes |
| hidden_barrier_mb | partial | 6 [5, 6, 6] / 5 | 6 [6, 6, 6] | 6 | 3.26e+06 vs 1.95e+05 | 16.7x | 0.00 | YES (time >= 3x / never) | `trailsmd_density_gen`: 6, 5.11e+05, 6.4x, 1.00, extra - | YES | **WIN** | yes |
| hidden_barrier_mb | pca_start | 6 [6, 6, 6] / 6 | 6 [6, 6, 6] | 6 | 1.14e+06 vs 1.95e+05 | 5.9x | 0.00 | YES (time >= 3x / never) | `trailsmd_density_gen`: 6, 5.11e+05, 2.2x, 0.67, extra - | YES | **WIN (marginal)** | yes |
| mechanism_switch | partial | 3 [3, 3, 3] / 2 | 3 [3, 3, 3] | 3 | 1.79e+06 vs 3.9e+05 | 4.6x | 0.00 | YES (time >= 3x / never) | `trailsmd_density_gen`: 3, 2.26e+06, 0.8x, 0.33, extra - | no | no | yes |
| mechanism_switch | pca_start | 1 [1, 1, 2] / 1 | 3 [3, 3, 3] | 3 | inf vs 3.9e+05 | - | 0.00 | YES (fewer basins) | `trailsmd_density_gen`: 3, n/a (K=1), -, n/a, extra [2] | YES | **WIN** | yes |
| many_basin | pca_start | 19 [18, 19, 20] / 19 | 20 [20, 20, 21] | 20 | inf vs 5.99e+05 | - | 0.11 | YES (fewer basins), marginal: seed ranges overlap | `trailsmd_density_gen`: 21, 3e+05, 2.2x, 1.00, extra - | YES | **WIN (marginal)** | yes |
| embedded_switches | pca_start | 8 [8, 8, 8] / 7 | 31 [30, 31, 32] | 31 | inf vs 1.49e+06 | - | 0.00 | YES (fewer basins) | `fps_gen`: 8, 1.28e+06, 0.8x, 0.33, extra - | no | no | no (true CVs are a subset/function of the latent coordinates) |
| decoy_trap | partial | 2 [2, 2, 4] / 2 | 4 [4, 4, 4] | 4 | inf vs 1.89e+04 | - | 0.00 | YES (fewer basins), marginal: seed ranges overlap | `least_counts_gen`: 4, 2.56e+04, 0.3x, 0.00, extra - | YES | **WIN (marginal)** | yes |

All arms for every verdict row (found median, KM steps to K_bad, ratio bad/arm, P(arm faster), extra basins, win):

* muller_brown_hot / partial (bad-CV KM to K=3: 1.87e+04): `trailsmd_density_gen` 3, 5.46e+04, 0.3x, 0.00, -, no; `trailsmd_fps_gen` 3, 6.46e+04, 0.3x, 0.00, -, no; `least_counts_gen` 3, 7.34e+04, 0.3x, 0.00, -, no; `fps_gen` 3, 7.76e+04, 0.2x, 0.00, -, no; `pathgennie_gen` 3, 1.41e+05, 0.1x, 0.00, -, no
* muller_brown_hot / rotated (bad-CV KM to K=3: 1.65e+04): `trailsmd_density_gen` 3, 5.46e+04, 0.3x, 0.00, -, no; `trailsmd_fps_gen` 3, 6.46e+04, 0.3x, 0.00, -, no; `least_counts_gen` 3, 7.34e+04, 0.2x, 0.00, -, no; `fps_gen` 3, 7.76e+04, 0.2x, 0.00, -, no; `pathgennie_gen` 3, 1.41e+05, 0.1x, 0.00, -, no
* muller_brown_hot / pca_start (bad-CV KM to K=3: 3.38e+04): `trailsmd_density_gen` 3, 5.46e+04, 0.6x, 0.00, -, no; `trailsmd_fps_gen` 3, 6.46e+04, 0.5x, 0.04, -, no; `least_counts_gen` 3, 7.34e+04, 0.5x, 0.00, -, no; `fps_gen` 3, 7.76e+04, 0.4x, 0.00, -, no; `pathgennie_gen` 3, 1.41e+05, 0.2x, 0.00, -, no
* hidden_barrier_mb / partial (bad-CV KM to K=6: 3.26e+06): `trailsmd_density_gen` 6, 5.11e+05, 6.4x, 1.00, -, WIN; `trailsmd_fps_gen` 6, 5.23e+05, 6.2x, 1.00, -, WIN; `least_counts_gen` 6, 9.59e+05, 3.4x, 1.00, -, WIN; `fps_gen` 6, 8.79e+05, 3.7x, 1.00, -, WIN; `pathgennie_gen` 2, inf, 0.0x, 0.00, -, no; `trailsmd_density_obs` 3, inf, 0.0x, 0.00, -, no
* hidden_barrier_mb / pca_start (bad-CV KM to K=6: 1.14e+06): `trailsmd_density_gen` 6, 5.11e+05, 2.2x, 0.67, -, WIN; `trailsmd_fps_gen` 6, 5.23e+05, 2.2x, 0.67, -, WIN; `least_counts_gen` 6, 9.59e+05, 1.2x, 0.56, -, no; `fps_gen` 6, 8.79e+05, 1.3x, 0.56, -, no; `pathgennie_gen` 2, inf, 0.0x, 0.00, -, no; `trailsmd_density_obs` 3, inf, 0.0x, 0.00, -, no
* mechanism_switch / partial (bad-CV KM to K=3: 1.79e+06): `trailsmd_density_gen` 3, 2.26e+06, 0.8x, 0.33, -, no; `trailsmd_fps_gen` 3, 2.67e+06, 0.7x, 0.33, -, no; `least_counts_gen` 2, inf, 0.0x, 0.00, -, no; `fps_gen` 3, 4.99e+06, 0.4x, 0.00, -, no; `pathgennie_gen` 1, inf, 0.0x, 0.00, -, no
* mechanism_switch / pca_start (bad-CV KM to K=1: n/a (K=1)): `trailsmd_density_gen` 3, n/a (K=1), -, n/a, [2], WIN; `trailsmd_fps_gen` 3, n/a (K=1), -, n/a, [2], WIN; `least_counts_gen` 2, n/a (K=1), -, n/a, -, no; `fps_gen` 3, n/a (K=1), -, n/a, [2], WIN; `pathgennie_gen` 1, n/a (K=1), -, n/a, -, no
* many_basin / pca_start (bad-CV KM to K=19: 6.53e+05): `trailsmd_density_gen` 21, 3e+05, 2.2x, 1.00, -, WIN; `trailsmd_fps_gen` 21, 4.2e+05, 1.6x, 0.89, -, WIN; `least_counts_gen` 17, inf, 0.0x, 0.11, -, no; `fps_gen` 21, 3.08e+05, 2.1x, 1.00, -, WIN; `pathgennie_gen` 16, inf, 0.0x, 0.00, -, no
* embedded_switches / pca_start (bad-CV KM to K=8: 9.92e+05): `trailsmd_density_gen` 7, inf, 0.0x, 0.11, -, no; `trailsmd_fps_gen` 6, inf, 0.0x, 0.33, -, no; `least_counts_gen` 6, inf, 0.0x, 0.00, -, no; `fps_gen` 8, 1.28e+06, 0.8x, 0.33, -, no; `pathgennie_gen` 6, inf, 0.0x, 0.00, -, no; `trailsmd_density_obs` 6, inf, 0.0x, 0.00, -, no
* decoy_trap / partial (bad-CV KM to K=2: 7.36e+03): `trailsmd_density_gen` 4, 3.58e+04, 0.2x, 0.00, -, WIN; `trailsmd_fps_gen` 4, 3.14e+04, 0.2x, 0.00, -, WIN; `least_counts_gen` 4, 2.56e+04, 0.3x, 0.00, -, WIN; `fps_gen` 4, 4.86e+04, 0.2x, 0.00, -, WIN; `pathgennie_gen` 2, 1.81e+05, 0.0x, 0.00, -, no
