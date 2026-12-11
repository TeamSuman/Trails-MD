# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| double_well_1d_h5 | 3.00e+06 | 3 | fv_atlas_obs | 2 [2, 2] / 2 | 1.00 | 0.77 | 0.000 |
| double_well_1d_h5 | 3.00e+06 | 3 | plain_md | 2 [2, 2] / 2 | 1.00 | 0.77 | 0.000 |
| double_well_1d_h5 | 3.00e+06 | 3 | wtmetad_true_cvs | 2 [2, 2] / 2 | 1.00 | 0.46 | 0.000 |
| hidden_barrier_mb_control | 2.00e+07 | 3 | fv_atlas_obs | 3 [2, 3] / 3 | 0.33 | 0.68 | 0.000 |
| hidden_barrier_mb_control | 2.00e+07 | 3 | plain_md | 3 [2, 3] / 3 | 0.67 | 0.69 | 0.000 |
| hidden_barrier_mb_control | 2.00e+07 | 3 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.26 | 0.000 |
| muller_brown_hot | 1.00e+07 | 3 | fv_atlas_obs | 3 [3, 3] / 3 | 1.00 | 0.74 | 0.000 |
| muller_brown_hot | 1.00e+07 | 3 | plain_md | 3 [3, 3] / 3 | 1.00 | 0.74 | 0.000 |
| muller_brown_hot | 1.00e+07 | 3 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.32 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- double_well_1d_h5 / fv_atlas_obs: 0:0, 1:102400
- double_well_1d_h5 / plain_md: 0:0, 1:97280
- double_well_1d_h5 / wtmetad_true_cvs: 0:0, 1:106496
- hidden_barrier_mb_control / fv_atlas_obs: 0:0, 1:8874120, 2:8880820
- hidden_barrier_mb_control / plain_md: 0:0, 1:16659776, 2:16714880
- hidden_barrier_mb_control / wtmetad_true_cvs: 0:0, 1:2034352, 2:2088112
- muller_brown_hot / fv_atlas_obs: 0:0, 1:192000, 2:409600
- muller_brown_hot / plain_md: 0:0, 1:540000, 2:597600
- muller_brown_hot / wtmetad_true_cvs: 0:0, 1:187264, 2:267520

## FV / atlas: rates, certification, cost

States found: median [IQR] true basins visited. Rate error: median over seeds of the per-run median |log10(k_hat/k_exact)| over edges with >= 5 events (FV: atlas rates; plain_md: oracle MLE with core lumping; `n/a`: biased methods give no unbiased rates). Coverage95: fraction of such edges whose 95 % interval contains the exact rate. Channel recall: exact channels with k*T_s >= 3 found. Certified / false-cert: fraction of runs. log10(p_claim/p_true): median [IQR] (>= 0 is conservative). Cost to certify: median steps (certified runs / runs). probe/settle: fraction of the budget.

| landscape | method | seeds | states found | rate err | coverage95 | channel recall | certified | false cert | log10(p_claim/p_true) | cost to certify | probe frac | settle frac | flags (runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| double_well_1d_h5 | fv_atlas_obs | 3 | 2 [2, 2] / 2 | 0.16 [0.12, 0.16] | 1.00 | 1.00 | 0.00 | 0.00 | 11.47 [11.28, 11.48] | - | 0.16 | 0.17 | - |
| double_well_1d_h5 | plain_md | 3 | 2 [2, 2] / 2 | 0.05 [0.03, 0.09] | 1.00 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| double_well_1d_h5 | wtmetad_true_cvs | 3 | 2 [2, 2] / 2 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | fv_atlas_obs | 3 | 3 [2, 3] / 3 | n/a | - | - | 0.00 | 0.00 | 0.26 [0.24, 6.12] | - | 0.01 | 0.02 | - |
| hidden_barrier_mb_control | plain_md | 3 | 3 [2, 3] / 3 | 0.50 [0.50, 0.50] | 0.00 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | wtmetad_true_cvs | 3 | 3 [3, 3] / 3 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| muller_brown_hot | fv_atlas_obs | 3 | 3 [3, 3] / 3 | 0.09 [0.07, 0.13] | 0.83 | 1.00 | 0.00 | 0.00 | 11.33 [11.32, 11.39] | - | 0.01 | 0.14 | - |
| muller_brown_hot | plain_md | 3 | 3 [3, 3] / 3 | 0.08 [0.08, 0.10] | 0.83 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| muller_brown_hot | wtmetad_true_cvs | 3 | 3 [3, 3] / 3 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
