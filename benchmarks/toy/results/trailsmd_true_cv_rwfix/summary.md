# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | 2.50e+06 | 10 | trailsmd_density_true | 6 [6, 6] / 6 | 0.35 | 0.24 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | trailsmd_fps_true | 6 [6, 6] / 6 | 0.35 | 0.29 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | wtmetad_true_cvs | 6 [4, 6] / 6 | 0.73 | 0.19 | 0.000 |
| muller_brown | 2.50e+06 | 10 | trailsmd_density_true | 3 [3, 3] / 3 | 0.70 | 0.32 | 0.000 |
| muller_brown | 2.50e+06 | 10 | trailsmd_fps_true | 3 [3, 3] / 3 | 0.85 | 0.37 | 0.000 |
| muller_brown | 2.50e+06 | 10 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.23 | 0.000 |
| wolfe_quapp | 1.20e+06 | 10 | trailsmd_density_true | 3 [3, 3] / 3 | 0.33 | 0.47 | 0.000 |
| wolfe_quapp | 1.20e+06 | 10 | trailsmd_fps_true | 3 [3, 3] / 3 | 0.40 | 0.45 | 0.000 |
| wolfe_quapp | 1.20e+06 | 10 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.28 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- hidden_barrier_mb / trailsmd_density_true: 0:0, 1:574400, 2:574400, 3:137856, 4:356128, 5:413568
- hidden_barrier_mb / trailsmd_fps_true: 0:0, 1:574400, 2:516960, 3:91904, 4:264224, 5:310176
- hidden_barrier_mb / wtmetad_true_cvs: 0:0, 1:2227584, 2:2006880, 3:247584, 4:1107072, 5:1194432
- muller_brown / trailsmd_density_true: 0:0, 1:57600, 2:79200
- muller_brown / trailsmd_fps_true: 0:0, 1:79200, 2:108000
- muller_brown / wtmetad_true_cvs: 0:0, 1:273376, 2:260416
- wolfe_quapp / trailsmd_density_true: 0:0, 1:38400, 2:35200
- wolfe_quapp / trailsmd_fps_true: 0:0, 1:32000, 2:38400
- wolfe_quapp / wtmetad_true_cvs: 0:0, 1:175040, 2:168320

## Post-hoc reweighting + crude MSM (median [Q1, Q3] over seeds)

weights: RiteWeight (unbiased methods) or WTMetaD final-bias. MSM: k-means microstates, lag 1 frame, spectral lumping. rec/spur = true basins matched by a macrostate (>=70 % weighted purity) / unmatched macrostates. popTV = total-variation error of basin populations (reweighted frames | MSM stationary); FES = RMSE in kT over sampled bins with exact F < 10 kT (d<=3; `-` otherwise).

### MSM / FES on true CVs

| landscape | method | seeds | basins found | macro rec | macro spur | popTV frames | popTV MSM | FES RMSE | ESS frac |
|---|---|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | trailsmd_density_true | 10 | 6 [6, 6] / 6 | 6 [6, 6] | 5 [3, 6] | 0.164 [0.132, 0.189] | 0.164 [0.132, 0.189] | 2.253 [1.761, 2.776] | 0.113 [0.088, 0.137] |
| hidden_barrier_mb | trailsmd_fps_true | 10 | 6 [6, 6] / 6 | 6 [6, 6] | 4 [2, 7] | 0.227 [0.172, 0.290] | 0.227 [0.171, 0.289] | 1.956 [1.418, 2.244] | 0.114 [0.064, 0.161] |
| hidden_barrier_mb | wtmetad_true_cvs | 10 | 6 [4, 6] / 6 | 6 [4, 6] | 0 [0, 0] | 0.203 [0.129, 0.236] | 0.189 [0.126, 0.217] | 2.120 [1.274, 2.534] | 0.072 [0.058, 0.079] |
| muller_brown | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 2 [1, 2] | 0.024 [0.019, 0.054] | 0.023 [0.019, 0.054] | 2.219 [1.851, 2.538] | 0.098 [0.090, 0.107] |
| muller_brown | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.022 [0.018, 0.033] | 0.022 [0.018, 0.033] | 2.145 [1.632, 2.677] | 0.141 [0.135, 0.156] |
| muller_brown | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | 0.020 [0.011, 0.037] | 0.080 [0.054, 0.091] | 0.525 [0.496, 0.549] | 0.051 [0.046, 0.057] |
| wolfe_quapp | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.182 [0.125, 0.236] | 0.182 [0.124, 0.236] | 0.539 [0.519, 0.558] | 0.204 [0.177, 0.248] |
| wolfe_quapp | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.115 [0.064, 0.169] | 0.115 [0.064, 0.169] | 0.514 [0.475, 0.534] | 0.260 [0.230, 0.272] |
| wolfe_quapp | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 2] | 0.257 [0.210, 0.299] | 0.257 [0.218, 0.298] | 0.403 [0.397, 0.439] | 0.131 [0.111, 0.160] |

### MSM / FES on observed features

| landscape | method | seeds | basins found | macro rec | macro spur | popTV frames | popTV MSM | FES RMSE | ESS frac |
|---|---|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | trailsmd_density_true | 10 | 6 [6, 6] / 6 | 0 [0, 0] | 4 [4, 4] | 0.341 [0.330, 0.366] | 0.341 [0.330, 0.366] | 1.761 [1.347, 1.962] | 0.221 [0.211, 0.249] |
| hidden_barrier_mb | trailsmd_fps_true | 10 | 6 [6, 6] / 6 | 0 [0, 0] | 4 [4, 4] | 0.358 [0.348, 0.372] | 0.358 [0.348, 0.372] | 1.216 [1.072, 1.375] | 0.236 [0.222, 0.249] |
| hidden_barrier_mb | wtmetad_true_cvs | 10 | 6 [4, 6] / 6 | 3 [3, 3] | 0 [0, 1] | 0.203 [0.129, 0.236] | 0.183 [0.126, 0.213] | 1.051 [1.001, 1.137] | 0.072 [0.058, 0.079] |
| muller_brown | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 2 [1, 2] | 0.024 [0.019, 0.054] | 0.023 [0.019, 0.054] | 2.219 [1.851, 2.538] | 0.098 [0.090, 0.107] |
| muller_brown | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.022 [0.018, 0.033] | 0.022 [0.018, 0.033] | 2.145 [1.632, 2.677] | 0.141 [0.135, 0.156] |
| muller_brown | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | 0.020 [0.011, 0.037] | 0.080 [0.054, 0.091] | 0.525 [0.496, 0.549] | 0.051 [0.046, 0.057] |
| wolfe_quapp | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.182 [0.125, 0.236] | 0.182 [0.124, 0.236] | 0.539 [0.519, 0.558] | 0.204 [0.177, 0.248] |
| wolfe_quapp | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.115 [0.064, 0.169] | 0.115 [0.064, 0.169] | 0.514 [0.475, 0.534] | 0.260 [0.230, 0.272] |
| wolfe_quapp | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 2] | 0.257 [0.210, 0.299] | 0.257 [0.218, 0.298] | 0.403 [0.397, 0.439] | 0.131 [0.111, 0.160] |

