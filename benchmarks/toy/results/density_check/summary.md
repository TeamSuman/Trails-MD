# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| double_well_1d_h6 | 1.00e+07 | 5 | fps | 2 [2, 2] / 2 | 1.00 | 0.72 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | least_counts | 2 [2, 2] / 2 | 1.00 | 0.72 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | plain_md | 2 [2, 2] / 2 | 1.00 | 0.77 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | trailsmd_density_obs | 2 [2, 2] / 2 | 1.00 | 0.70 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | trailsmd_density_true | 2 [2, 2] / 2 | 1.00 | 0.70 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | wtmetad_true_cvs | 2 [2, 2] / 2 | 1.00 | 0.43 | 0.000 |
| double_well_1d_h6 | 3.00e+05 | 5 | wtmetad_true_cvs_fair | 2 [2, 2] / 2 | 1.00 | 0.46 | 0.000 |
| golf_course_6 | 6.00e+07 | 3 | trailsmd_density_obs | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| hidden_barrier_mb | 3.00e+07 | 3 | plain_md | 2 [2, 2] / 6 | 0.17 | 0.69 | 0.000 |
| hidden_barrier_mb | 3.00e+07 | 3 | trailsmd_density_obs | 3 [3, 4] / 6 | 0.17 | 0.32 | 0.000 |
| hidden_barrier_mb | 3.00e+07 | 3 | trailsmd_density_true | 6 [6, 6] / 6 | 0.33 | 0.29 | 0.000 |
| hidden_barrier_mb | 3.00e+07 | 3 | wtmetad_true_cvs | 6 [6, 6] / 6 | 1.00 | 0.24 | 0.000 |
| hidden_barrier_mb | 6.00e+06 | 3 | wtmetad_true_cvs_fair_2seg | 6 [6, 6] / 6 | 0.72 | 0.05 | 0.000 |
| hidden_barrier_mb_control | 1.00e+07 | 5 | fps | 3 [3, 3] / 3 | 1.00 | 0.41 | 0.000 |
| hidden_barrier_mb_control | 1.00e+07 | 5 | least_counts | 3 [3, 3] / 3 | 0.60 | 0.39 | 0.000 |
| hidden_barrier_mb_control | 1.00e+07 | 5 | plain_md | 1 [1, 3] / 3 | 0.30 | 0.69 | 0.000 |
| hidden_barrier_mb_control | 1.00e+07 | 5 | trailsmd_density_obs | 3 [3, 3] / 3 | 0.60 | 0.33 | 0.000 |
| hidden_barrier_mb_control | 1.00e+07 | 5 | trailsmd_density_true | 3 [3, 3] / 3 | 0.80 | 0.13 | 0.003 |
| hidden_barrier_mb_control | 1.00e+07 | 5 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.27 | 0.000 |
| hidden_barrier_mb_control | 1.00e+06 | 5 | wtmetad_true_cvs_fair | 3 [3, 3] / 3 | 1.00 | 0.08 | 0.000 |
| muller_brown_hot | 5.00e+06 | 5 | fps | 3 [3, 3] / 3 | 1.00 | 0.39 | 0.000 |
| muller_brown_hot | 5.00e+06 | 5 | least_counts | 3 [3, 3] / 3 | 1.00 | 0.32 | 0.000 |
| muller_brown_hot | 5.00e+06 | 5 | plain_md | 3 [3, 3] / 3 | 1.00 | 0.74 | 0.000 |
| muller_brown_hot | 5.00e+06 | 5 | trailsmd_density_obs | 3 [3, 3] / 3 | 1.00 | 0.23 | 0.000 |
| muller_brown_hot | 5.00e+06 | 5 | trailsmd_density_true | 3 [3, 3] / 3 | 1.00 | 0.23 | 0.000 |
| muller_brown_hot | 5.00e+06 | 5 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.28 | 0.000 |
| muller_brown_hot | 5.00e+05 | 5 | wtmetad_true_cvs_fair | 3 [3, 3] / 3 | 1.00 | 0.18 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- double_well_1d_h6 / fps: 0:0, 1:35840
- double_well_1d_h6 / least_counts: 0:0, 1:25600
- double_well_1d_h6 / plain_md: 0:0, 1:261120
- double_well_1d_h6 / trailsmd_density_obs: 0:0, 1:20480
- double_well_1d_h6 / trailsmd_density_true: 0:0, 1:20480
- double_well_1d_h6 / wtmetad_true_cvs: 0:0, 1:107520
- double_well_1d_h6 / wtmetad_true_cvs_fair: 0:0, 1:6144
- golf_course_6 / trailsmd_density_obs: 0:inf, 1:inf, 2:inf, 3:inf
- hidden_barrier_mb / plain_md: 0:0, 1:inf, 2:inf, 3:3090272, 4:inf, 5:inf
- hidden_barrier_mb / trailsmd_density_obs: 0:0, 1:539936, 2:551424, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / trailsmd_density_true: 0:0, 1:620352, 2:608864, 3:160832, 4:448032, 5:482496
- hidden_barrier_mb / wtmetad_true_cvs: 0:0, 1:10560960, 2:10160560, 3:1680080, 4:5280480, 5:4401200
- hidden_barrier_mb / wtmetad_true_cvs_fair_2seg: 0:0, 1:448032, 2:482496, 3:45952, 4:218272, 5:264224
- hidden_barrier_mb_control / fps: 0:0, 1:211232, 2:247968
- hidden_barrier_mb_control / least_counts: 0:0, 1:101024, 2:128576
- hidden_barrier_mb_control / plain_md: 0:0, 1:inf, 2:inf
- hidden_barrier_mb_control / trailsmd_density_obs: 0:0, 1:73472, 2:101024
- hidden_barrier_mb_control / trailsmd_density_true: 0:0, 1:165312, 2:183680
- hidden_barrier_mb_control / wtmetad_true_cvs: 0:0, 1:1281728, 2:1308608
- hidden_barrier_mb_control / wtmetad_true_cvs_fair: 0:0, 1:55104, 2:78064
- muller_brown_hot / fps: 0:0, 1:64800, 2:86400
- muller_brown_hot / least_counts: 0:0, 1:43200, 2:64800
- muller_brown_hot / plain_md: 0:0, 1:208800, 2:223200
- muller_brown_hot / trailsmd_density_obs: 0:0, 1:28800, 2:50400
- muller_brown_hot / trailsmd_density_true: 0:0, 1:36000, 2:64800
- muller_brown_hot / wtmetad_true_cvs: 0:0, 1:293424, 2:306800
- muller_brown_hot / wtmetad_true_cvs_fair: 0:0, 1:12560, 2:25120
