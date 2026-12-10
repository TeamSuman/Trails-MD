# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| embedded_switches | 1.50e+06 | 20 | least_counts | 6 [5, 6] / 32 | 0.06 | 0.78 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | plain_md | 6 [5, 6] / 32 | 0.07 | 0.78 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | trailsmd_density_obs | 5 [4, 6] / 32 | 0.05 | 0.79 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | trailsmd_density_true | 15 [13, 17] / 32 | 0.23 | 0.48 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | trailsmd_fps_true | 19 [18, 20] / 32 | 0.33 | 0.62 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | wtmetad_true_cvs | 14 [12, 15] / 32 | 0.22 | 0.65 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | least_counts | 3 [3, 3] / 6 | 0.18 | 0.30 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | plain_md | 2 [1, 2] / 6 | 0.02 | 0.69 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | trailsmd_density_obs | 3 [3, 3] / 6 | 0.17 | 0.30 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | trailsmd_density_true | 6 [6, 6] / 6 | 0.35 | 0.24 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | trailsmd_fps_true | 6 [6, 6] / 6 | 0.35 | 0.29 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 10 | wtmetad_true_cvs | 6 [4, 6] / 6 | 0.73 | 0.19 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 10 | least_counts | 3 [3, 3] / 3 | 0.65 | 0.36 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 10 | plain_md | 1 [1, 2] / 3 | 0.15 | 0.70 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 10 | trailsmd_density_obs | 3 [3, 3] / 3 | 0.60 | 0.36 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 10 | trailsmd_density_true | 3 [3, 3] / 3 | 0.70 | 0.24 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 10 | trailsmd_fps_true | 3 [3, 3] / 3 | 0.70 | 0.24 | 0.001 |
| hidden_barrier_mb_control | 2.50e+06 | 10 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.26 | 0.000 |
| many_basin | 1.50e+06 | 10 | least_counts | 18 [16, 19] / 21 | - | 0.07 | 0.000 |
| many_basin | 1.50e+06 | 10 | plain_md | 15 [13, 17] / 21 | - | 0.39 | 0.000 |
| many_basin | 1.50e+06 | 10 | trailsmd_density_obs | 21 [21, 21] / 21 | - | 0.06 | 0.000 |
| many_basin | 1.50e+06 | 10 | trailsmd_density_true | 21 [21, 21] / 21 | - | 0.06 | 0.000 |
| many_basin | 1.50e+06 | 10 | trailsmd_fps_true | 20 [20, 21] / 21 | - | 0.05 | 0.000 |
| many_basin | 1.50e+06 | 10 | wtmetad_true_cvs | 19 [18, 19] / 21 | - | 0.16 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | least_counts | 2 [2, 2] / 3 | 0.20 | 0.62 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | plain_md | 1 [1, 2] / 3 | 0.05 | 0.63 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | trailsmd_density_obs | 3 [3, 3] / 3 | 0.00 | 0.51 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | trailsmd_density_true | 3 [3, 3] / 3 | 0.00 | 0.51 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | trailsmd_fps_true | 3 [3, 3] / 3 | 0.10 | 0.56 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.13 | 0.000 |
| muller_brown | 2.50e+06 | 20 | least_counts | 3 [3, 3] / 3 | 0.72 | 0.38 | 0.000 |
| muller_brown | 2.50e+06 | 20 | plain_md | 1 [1, 1] / 3 | 0.07 | 0.75 | 0.000 |
| muller_brown | 2.50e+06 | 20 | trailsmd_density_obs | 3 [3, 3] / 3 | 0.62 | 0.34 | 0.000 |
| muller_brown | 2.50e+06 | 20 | trailsmd_density_true | 3 [3, 3] / 3 | 0.62 | 0.33 | 0.000 |
| muller_brown | 2.50e+06 | 20 | trailsmd_fps_true | 3 [3, 3] / 3 | 0.90 | 0.37 | 0.000 |
| muller_brown | 2.50e+06 | 20 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.23 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | least_counts | 3 [3, 3] / 3 | 0.33 | 0.45 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | plain_md | 1 [1, 2] / 3 | 0.10 | 0.74 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | trailsmd_density_obs | 3 [3, 3] / 3 | 0.33 | 0.47 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | trailsmd_density_true | 3 [3, 3] / 3 | 0.33 | 0.47 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | trailsmd_fps_true | 3 [3, 3] / 3 | 0.37 | 0.45 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.28 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- embedded_switches / least_counts: 0:0, 1:97920, 2:224640, 3:1180800, 4:inf, 5:inf, 6:inf, 7:inf ...
- embedded_switches / plain_md: 0:0, 1:80640, 2:138240, 3:950400, 4:inf, 5:inf, 6:inf, 7:inf ...
- embedded_switches / trailsmd_density_obs: 0:0, 1:69120, 2:357120, 3:973440, 4:inf, 5:inf, 6:inf, 7:inf ...
- embedded_switches / trailsmd_density_true: 0:0, 1:69120, 2:115200, 3:270720, 4:731520, 5:777600, 6:950400, 7:846720 ...
- embedded_switches / trailsmd_fps_true: 0:0, 1:69120, 2:97920, 3:213120, 4:184320, 5:282240, 6:460800, 7:587520 ...
- embedded_switches / wtmetad_true_cvs: 0:0, 1:34560, 2:136160, 3:252960, 4:328640, 5:469120, 6:1318880, 7:1167520 ...
- hidden_barrier_mb / least_counts: 0:0, 1:838624, 2:850112, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / plain_md: 0:0, 1:inf, 2:inf, 3:1539392, 4:inf, 5:inf
- hidden_barrier_mb / trailsmd_density_obs: 0:0, 1:539936, 2:551424, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / trailsmd_density_true: 0:0, 1:574400, 2:574400, 3:137856, 4:356128, 5:413568
- hidden_barrier_mb / trailsmd_fps_true: 0:0, 1:574400, 2:516960, 3:91904, 4:264224, 5:310176
- hidden_barrier_mb / wtmetad_true_cvs: 0:0, 1:2227584, 2:2006880, 3:247584, 4:1107072, 5:1194432
- hidden_barrier_mb_control / least_counts: 0:0, 1:101024, 2:128576
- hidden_barrier_mb_control / plain_md: 0:0, 1:inf, 2:inf
- hidden_barrier_mb_control / trailsmd_density_obs: 0:0, 1:64288, 2:101024
- hidden_barrier_mb_control / trailsmd_density_true: 0:0, 1:165312, 2:192864
- hidden_barrier_mb_control / trailsmd_fps_true: 0:0, 1:119392, 2:146944
- hidden_barrier_mb_control / wtmetad_true_cvs: 0:0, 1:580416, 2:614016
- many_basin / least_counts: 0:0, 1:124800, 2:96000, 3:230400, 4:288000, 5:inf, 6:76800, 7:355200 ...
- many_basin / plain_md: 0:0, 1:172800, 2:96000, 3:326400, 4:441600, 5:inf, 6:153600, 7:969600 ...
- many_basin / trailsmd_density_obs: 0:0, 1:144000, 2:86400, 3:124800, 4:134400, 5:451200, 6:48000, 7:307200 ...
- many_basin / trailsmd_density_true: 0:0, 1:115200, 2:76800, 3:201600, 4:96000, 5:528000, 6:67200, 7:336000 ...
- many_basin / trailsmd_fps_true: 0:0, 1:67200, 2:48000, 3:96000, 4:96000, 5:556800, 6:48000, 7:307200 ...
- many_basin / wtmetad_true_cvs: 0:0, 1:313440, 2:64800, 3:164320, 4:149120, 5:inf, 6:51840, 7:237760 ...
- mechanism_switch / least_counts: 0:0, 1:5048384, 2:inf
- mechanism_switch / plain_md: 0:0, 1:inf, 2:inf
- mechanism_switch / trailsmd_density_obs: 0:0, 1:1049664, 2:2199296
- mechanism_switch / trailsmd_density_true: 0:0, 1:1099648, 2:2499200
- mechanism_switch / trailsmd_fps_true: 0:0, 1:499840, 2:1549504
- mechanism_switch / wtmetad_true_cvs: 0:0, 1:1341248, 2:3953056
- muller_brown / least_counts: 0:0, 1:72000, 2:93600
- muller_brown / plain_md: 0:0, 1:inf, 2:inf
- muller_brown / trailsmd_density_obs: 0:0, 1:64800, 2:86400
- muller_brown / trailsmd_density_true: 0:0, 1:57600, 2:79200
- muller_brown / trailsmd_fps_true: 0:0, 1:79200, 2:100800
- muller_brown / wtmetad_true_cvs: 0:0, 1:280064, 2:306816
- wolfe_quapp / least_counts: 0:0, 1:28800, 2:35200
- wolfe_quapp / plain_md: 0:0, 1:inf, 2:inf
- wolfe_quapp / trailsmd_density_obs: 0:0, 1:38400, 2:38400
- wolfe_quapp / trailsmd_density_true: 0:0, 1:38400, 2:35200
- wolfe_quapp / trailsmd_fps_true: 0:0, 1:32000, 2:41600
- wolfe_quapp / wtmetad_true_cvs: 0:0, 1:178400, 2:168320

## Post-hoc reweighting + crude MSM (median [Q1, Q3] over seeds)

weights: RiteWeight (unbiased methods) or WTMetaD final-bias. MSM: k-means microstates, lag 1 frame, spectral lumping. rec/spur = true basins matched by a macrostate (>=70 % weighted purity) / unmatched macrostates. popTV = total-variation error of basin populations (reweighted frames | MSM stationary); FES = RMSE in kT over sampled bins with exact F < 10 kT (d<=3; `-` otherwise).

### MSM / FES on true CVs

| landscape | method | seeds | basins found | macro rec | macro spur | popTV frames | popTV MSM | FES RMSE | ESS frac |
|---|---|---|---|---|---|---|---|---|---|
| embedded_switches | least_counts | 20 | 6 [5, 6] / 32 | 4 [4, 5] | 0 [0, 0] | 0.875 [0.859, 0.909] | 0.875 [0.859, 0.909] | - | 0.010 [0.002, 0.054] |
| embedded_switches | plain_md | 20 | 6 [5, 6] / 32 | 5 [4, 6] | 0 [0, 1] | 0.937 [0.906, 0.969] | 0.937 [0.906, 0.969] | - | 0.023 [0.008, 0.041] |
| embedded_switches | trailsmd_density_obs | 20 | 5 [4, 6] / 32 | 4 [4, 5] | 0 [0, 0] | 0.914 [0.875, 0.937] | 0.914 [0.875, 0.937] | - | 0.002 [0.000, 0.005] |
| embedded_switches | trailsmd_density_true | 20 | 15 [13, 17] / 32 | 14 [13, 16] | 0 [0, 0] | 0.877 [0.804, 0.913] | 0.877 [0.804, 0.913] | - | 0.047 [0.022, 0.086] |
| embedded_switches | trailsmd_fps_true | 20 | 19 [18, 20] / 32 | 19 [17, 20] | 0 [0, 1] | 0.889 [0.860, 0.924] | 0.889 [0.860, 0.924] | - | 0.003 [0.001, 0.013] |
| embedded_switches | wtmetad_true_cvs | 20 | 14 [12, 15] / 32 | 14 [12, 15] | 0 [0, 0] | 0.820 [0.776, 0.832] | 0.820 [0.776, 0.832] | - | 0.090 [0.079, 0.107] |
| hidden_barrier_mb | least_counts | 10 | 3 [3, 3] / 6 | 3 [3, 3] | 2 [1, 3] | 0.606 [0.606, 0.624] | 0.606 [0.606, 0.625] | 1.500 [1.268, 2.151] | 0.170 [0.155, 0.192] |
| hidden_barrier_mb | plain_md | 10 | 2 [1, 2] / 6 | 1 [1, 2] | 0 [0, 1] | 0.484 [0.271, 0.621] | 0.484 [0.272, 0.621] | 1.008 [0.860, 2.733] | 0.518 [0.014, 0.954] |
| hidden_barrier_mb | trailsmd_density_obs | 10 | 3 [3, 3] / 6 | 3 [3, 3] | 2 [1, 3] | 0.606 [0.606, 0.618] | 0.606 [0.606, 0.618] | 1.774 [1.311, 2.374] | 0.189 [0.145, 0.213] |
| hidden_barrier_mb | trailsmd_density_true | 10 | 6 [6, 6] / 6 | 6 [6, 6] | 6 [3, 6] | 0.167 [0.131, 0.191] | 0.167 [0.131, 0.191] | 2.248 [1.874, 2.780] | 0.114 [0.088, 0.137] |
| hidden_barrier_mb | trailsmd_fps_true | 10 | 6 [6, 6] / 6 | 6 [6, 6] | 6 [2, 8] | 0.230 [0.179, 0.301] | 0.230 [0.179, 0.301] | 1.965 [1.417, 2.277] | 0.114 [0.066, 0.162] |
| hidden_barrier_mb | wtmetad_true_cvs | 10 | 6 [4, 6] / 6 | 6 [4, 6] | 0 [0, 0] | 0.203 [0.129, 0.236] | 0.189 [0.126, 0.217] | 2.120 [1.274, 2.534] | 0.072 [0.058, 0.079] |
| hidden_barrier_mb_control | least_counts | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 4 [2, 9] | 0.096 [0.026, 0.225] | 0.096 [0.026, 0.224] | 2.583 [2.121, 3.023] | 0.132 [0.019, 0.159] |
| hidden_barrier_mb_control | plain_md | 10 | 1 [1, 2] / 3 | 1 [1, 1] | 1 [0, 2] | 0.022 [0.022, 0.024] | 0.022 [0.022, 0.024] | 0.987 [0.961, 1.060] | 0.941 [0.940, 0.945] |
| hidden_barrier_mb_control | trailsmd_density_obs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 3 [1, 6] | 0.022 [0.016, 0.047] | 0.022 [0.015, 0.045] | 1.875 [1.630, 2.448] | 0.092 [0.083, 0.125] |
| hidden_barrier_mb_control | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 4 [3, 6] | 0.024 [0.016, 0.029] | 0.024 [0.016, 0.029] | 1.926 [1.446, 2.422] | 0.105 [0.097, 0.114] |
| hidden_barrier_mb_control | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 6 [4, 9] | 0.022 [0.020, 0.049] | 0.022 [0.020, 0.049] | 1.624 [1.422, 1.952] | 0.097 [0.093, 0.098] |
| hidden_barrier_mb_control | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 1] | 0.026 [0.020, 0.031] | 0.025 [0.010, 0.053] | 0.892 [0.862, 0.929] | 0.070 [0.056, 0.076] |
| many_basin | least_counts | 10 | 18 [16, 19] / 21 | 0 [0, 1] | 30 [26, 34] | - | - | - | 0.009 [0.007, 0.024] |
| many_basin | plain_md | 10 | 15 [13, 17] / 21 | 1 [0, 1] | 28 [26, 34] | - | - | - | 0.051 [0.002, 0.077] |
| many_basin | trailsmd_density_obs | 10 | 21 [21, 21] / 21 | 0 [0, 0] | 11 [10, 23] | - | - | - | 0.015 [0.012, 0.016] |
| many_basin | trailsmd_density_true | 10 | 21 [21, 21] / 21 | 0 [0, 0] | 27 [20, 36] | - | - | - | 0.017 [0.011, 0.025] |
| many_basin | trailsmd_fps_true | 10 | 20 [20, 21] / 21 | 0 [0, 0] | 34 [30, 37] | - | - | - | 0.010 [0.006, 0.015] |
| many_basin | wtmetad_true_cvs | 10 | 19 [18, 19] / 21 | 4 [3, 4] | 25 [20, 32] | - | - | - | 0.034 [0.023, 0.044] |
| mechanism_switch | least_counts | 10 | 2 [2, 2] / 3 | 2 [2, 3] | 0 [0, 0] | - | - | - | 0.101 [0.040, 0.610] |
| mechanism_switch | plain_md | 10 | 1 [1, 2] / 3 | 1 [1, 2] | 0 [0, 0] | - | - | - | 0.944 [0.412, 0.947] |
| mechanism_switch | trailsmd_density_obs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.312 [0.255, 0.386] |
| mechanism_switch | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.290 [0.253, 0.326] |
| mechanism_switch | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.311 [0.260, 0.329] |
| mechanism_switch | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.032 [0.022, 0.048] |
| muller_brown | least_counts | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 2] | 0.024 [0.016, 0.031] | 0.024 [0.016, 0.031] | 2.306 [1.902, 2.758] | 0.119 [0.113, 0.129] |
| muller_brown | plain_md | 20 | 1 [1, 1] / 3 | 1 [1, 1] | 1 [0, 3] | 0.024 [0.024, 0.025] | 0.024 [0.024, 0.024] | 0.618 [0.562, 0.748] | 0.959 [0.944, 0.963] |
| muller_brown | trailsmd_density_obs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 2 [1, 2] | 0.027 [0.018, 0.060] | 0.027 [0.018, 0.060] | 2.269 [1.988, 2.848] | 0.102 [0.090, 0.107] |
| muller_brown | trailsmd_density_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 2 [1, 2] | 0.030 [0.020, 0.078] | 0.030 [0.020, 0.078] | 2.338 [1.979, 2.924] | 0.100 [0.089, 0.114] |
| muller_brown | trailsmd_fps_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.020 [0.016, 0.033] | 0.020 [0.016, 0.033] | 2.217 [1.890, 2.858] | 0.140 [0.135, 0.154] |
| muller_brown | wtmetad_true_cvs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | 0.023 [0.011, 0.037] | 0.082 [0.066, 0.089] | 0.543 [0.493, 0.565] | 0.049 [0.044, 0.056] |
| wolfe_quapp | least_counts | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.147 [0.061, 0.225] | 0.148 [0.061, 0.225] | 0.469 [0.438, 0.575] | 0.229 [0.190, 0.238] |
| wolfe_quapp | plain_md | 20 | 1 [1, 2] / 3 | 1 [1, 2] | 4 [1, 6] | 0.325 [0.325, 0.328] | 0.325 [0.325, 0.328] | 0.606 [0.464, 1.112] | 0.912 [0.009, 0.956] |
| wolfe_quapp | trailsmd_density_obs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.149 [0.095, 0.190] | 0.149 [0.096, 0.190] | 0.555 [0.525, 0.619] | 0.223 [0.179, 0.247] |
| wolfe_quapp | trailsmd_density_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.172 [0.103, 0.233] | 0.172 [0.103, 0.233] | 0.568 [0.528, 0.614] | 0.217 [0.175, 0.269] |
| wolfe_quapp | trailsmd_fps_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.121 [0.082, 0.181] | 0.121 [0.082, 0.181] | 0.523 [0.506, 0.540] | 0.244 [0.223, 0.271] |
| wolfe_quapp | wtmetad_true_cvs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.265 [0.196, 0.324] | 0.269 [0.211, 0.324] | 0.419 [0.398, 0.462] | 0.125 [0.101, 0.154] |

### MSM / FES on observed features

| landscape | method | seeds | basins found | macro rec | macro spur | popTV frames | popTV MSM | FES RMSE | ESS frac |
|---|---|---|---|---|---|---|---|---|---|
| embedded_switches | least_counts | 20 | 6 [5, 6] / 32 | 3 [2, 4] | 25 [21, 33] | 0.935 [0.911, 0.937] | 0.935 [0.911, 0.937] | - | 0.002 [0.000, 0.005] |
| embedded_switches | plain_md | 20 | 6 [5, 6] / 32 | 5 [4, 5] | 30 [24, 32] | 0.906 [0.899, 0.937] | 0.906 [0.899, 0.937] | - | 0.003 [0.001, 0.012] |
| embedded_switches | trailsmd_density_obs | 20 | 5 [4, 6] / 32 | 3 [2, 4] | 22 [12, 32] | 0.929 [0.886, 0.937] | 0.929 [0.886, 0.937] | - | 0.004 [0.001, 0.009] |
| embedded_switches | trailsmd_density_true | 20 | 15 [13, 17] / 32 | 14 [13, 16] | 20 [12, 22] | 0.851 [0.817, 0.895] | 0.851 [0.817, 0.895] | - | 0.003 [0.000, 0.007] |
| embedded_switches | trailsmd_fps_true | 20 | 19 [18, 20] / 32 | 19 [17, 20] | 12 [10, 16] | 0.842 [0.804, 0.894] | 0.842 [0.804, 0.894] | - | 0.001 [0.001, 0.003] |
| embedded_switches | wtmetad_true_cvs | 20 | 14 [12, 15] / 32 | 12 [11, 13] | 24 [19, 25] | 0.820 [0.776, 0.832] | 0.820 [0.776, 0.832] | - | 0.090 [0.079, 0.107] |
| hidden_barrier_mb | least_counts | 10 | 3 [3, 3] / 6 | 3 [3, 3] | 1 [1, 1] | 0.620 [0.606, 0.622] | 0.620 [0.606, 0.622] | 2.528 [1.874, 2.824] | 0.191 [0.160, 0.205] |
| hidden_barrier_mb | plain_md | 10 | 2 [1, 2] / 6 | 1 [1, 1] | 0 [0, 0] | 0.618 [0.607, 0.621] | 0.617 [0.607, 0.621] | 1.340 [1.318, 1.369] | 0.966 [0.966, 0.968] |
| hidden_barrier_mb | trailsmd_density_obs | 10 | 3 [3, 3] / 6 | 3 [3, 3] | 1 [1, 1] | 0.606 [0.606, 0.612] | 0.606 [0.606, 0.612] | 2.472 [2.267, 3.779] | 0.168 [0.145, 0.173] |
| hidden_barrier_mb | trailsmd_density_true | 10 | 6 [6, 6] / 6 | 0 [0, 0] | 4 [4, 4] | 0.341 [0.330, 0.365] | 0.341 [0.330, 0.364] | 1.602 [1.308, 1.948] | 0.226 [0.214, 0.250] |
| hidden_barrier_mb | trailsmd_fps_true | 10 | 6 [6, 6] / 6 | 0 [0, 0] | 4 [4, 4] | 0.357 [0.348, 0.371] | 0.356 [0.348, 0.371] | 1.179 [0.995, 1.205] | 0.238 [0.223, 0.244] |
| hidden_barrier_mb | wtmetad_true_cvs | 10 | 6 [4, 6] / 6 | 3 [3, 3] | 0 [0, 1] | 0.203 [0.129, 0.236] | 0.183 [0.126, 0.213] | 1.051 [1.001, 1.137] | 0.072 [0.058, 0.079] |
| hidden_barrier_mb_control | least_counts | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.024 [0.019, 0.032] | 0.025 [0.019, 0.032] | 1.533 [1.426, 1.825] | 0.158 [0.150, 0.164] |
| hidden_barrier_mb_control | plain_md | 10 | 1 [1, 2] / 3 | 1 [1, 1] | 0 [0, 2] | 0.022 [0.022, 0.022] | 0.022 [0.022, 0.022] | 0.885 [0.838, 0.987] | 0.962 [0.959, 0.963] |
| hidden_barrier_mb_control | trailsmd_density_obs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.024 [0.018, 0.180] | 0.024 [0.018, 0.180] | 1.843 [1.559, 2.626] | 0.137 [0.130, 0.201] |
| hidden_barrier_mb_control | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 0 [0, 0] | 4 [4, 4] | 0.332 [0.324, 0.349] | 0.332 [0.324, 0.349] | 1.854 [1.363, 2.284] | 0.213 [0.190, 0.219] |
| hidden_barrier_mb_control | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 0 [0, 0] | 4 [4, 4] | 0.401 [0.378, 0.416] | 0.401 [0.378, 0.416] | 1.326 [1.165, 1.645] | 0.208 [0.202, 0.223] |
| hidden_barrier_mb_control | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | 0.026 [0.020, 0.031] | 0.074 [0.055, 0.100] | 0.886 [0.852, 0.897] | 0.070 [0.056, 0.076] |
| many_basin | least_counts | 10 | 18 [16, 19] / 21 | 0 [0, 1] | 30 [26, 34] | - | - | - | 0.009 [0.007, 0.024] |
| many_basin | plain_md | 10 | 15 [13, 17] / 21 | 1 [0, 1] | 28 [26, 34] | - | - | - | 0.051 [0.002, 0.077] |
| many_basin | trailsmd_density_obs | 10 | 21 [21, 21] / 21 | 0 [0, 0] | 11 [10, 23] | - | - | - | 0.015 [0.012, 0.016] |
| many_basin | trailsmd_density_true | 10 | 21 [21, 21] / 21 | 0 [0, 0] | 27 [20, 36] | - | - | - | 0.017 [0.011, 0.025] |
| many_basin | trailsmd_fps_true | 10 | 20 [20, 21] / 21 | 0 [0, 0] | 34 [30, 37] | - | - | - | 0.010 [0.006, 0.015] |
| many_basin | wtmetad_true_cvs | 10 | 19 [18, 19] / 21 | 4 [3, 4] | 25 [20, 32] | - | - | - | 0.034 [0.023, 0.044] |
| mechanism_switch | least_counts | 10 | 2 [2, 2] / 3 | 2 [2, 3] | 0 [0, 0] | - | - | - | 0.101 [0.040, 0.610] |
| mechanism_switch | plain_md | 10 | 1 [1, 2] / 3 | 1 [1, 2] | 0 [0, 0] | - | - | - | 0.944 [0.412, 0.947] |
| mechanism_switch | trailsmd_density_obs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.312 [0.255, 0.386] |
| mechanism_switch | trailsmd_density_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.290 [0.253, 0.326] |
| mechanism_switch | trailsmd_fps_true | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.311 [0.260, 0.329] |
| mechanism_switch | wtmetad_true_cvs | 10 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | - | - | - | 0.032 [0.022, 0.048] |
| muller_brown | least_counts | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 2] | 0.024 [0.016, 0.031] | 0.024 [0.016, 0.031] | 2.306 [1.902, 2.758] | 0.119 [0.113, 0.129] |
| muller_brown | plain_md | 20 | 1 [1, 1] / 3 | 1 [1, 1] | 1 [0, 3] | 0.024 [0.024, 0.025] | 0.024 [0.024, 0.024] | 0.618 [0.562, 0.748] | 0.959 [0.944, 0.963] |
| muller_brown | trailsmd_density_obs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 2 [1, 2] | 0.027 [0.018, 0.060] | 0.027 [0.018, 0.060] | 2.269 [1.988, 2.848] | 0.102 [0.090, 0.107] |
| muller_brown | trailsmd_density_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 2 [1, 2] | 0.030 [0.020, 0.078] | 0.030 [0.020, 0.078] | 2.338 [1.979, 2.924] | 0.100 [0.089, 0.114] |
| muller_brown | trailsmd_fps_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.020 [0.016, 0.033] | 0.020 [0.016, 0.033] | 2.217 [1.890, 2.858] | 0.140 [0.135, 0.154] |
| muller_brown | wtmetad_true_cvs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 0 [0, 0] | 0.023 [0.011, 0.037] | 0.082 [0.066, 0.089] | 0.543 [0.493, 0.565] | 0.049 [0.044, 0.056] |
| wolfe_quapp | least_counts | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.147 [0.061, 0.225] | 0.148 [0.061, 0.225] | 0.469 [0.438, 0.575] | 0.229 [0.190, 0.238] |
| wolfe_quapp | plain_md | 20 | 1 [1, 2] / 3 | 1 [1, 2] | 4 [1, 6] | 0.325 [0.325, 0.328] | 0.325 [0.325, 0.328] | 0.606 [0.464, 1.112] | 0.912 [0.009, 0.956] |
| wolfe_quapp | trailsmd_density_obs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.149 [0.095, 0.190] | 0.149 [0.096, 0.190] | 0.555 [0.525, 0.619] | 0.223 [0.179, 0.247] |
| wolfe_quapp | trailsmd_density_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.172 [0.103, 0.233] | 0.172 [0.103, 0.233] | 0.568 [0.528, 0.614] | 0.217 [0.175, 0.269] |
| wolfe_quapp | trailsmd_fps_true | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.121 [0.082, 0.181] | 0.121 [0.082, 0.181] | 0.523 [0.506, 0.540] | 0.244 [0.223, 0.271] |
| wolfe_quapp | wtmetad_true_cvs | 20 | 3 [3, 3] / 3 | 3 [3, 3] | 1 [1, 1] | 0.265 [0.196, 0.324] | 0.269 [0.211, 0.324] | 0.419 [0.398, 0.462] | 0.125 [0.101, 0.154] |

