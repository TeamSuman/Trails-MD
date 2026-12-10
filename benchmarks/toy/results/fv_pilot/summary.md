# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| embedded_switches | 2.00e+07 | 1 | fv_atlas_obs | 17 [17, 17] / 32 | 0.28 | 0.77 | 0.000 |
| embedded_switches | 2.00e+07 | 1 | fv_atlas_true | 21 [21, 21] / 32 | 0.35 | 0.71 | 0.000 |
| golf_course_6 | 2.00e+07 | 1 | fv_atlas_obs | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 2.00e+07 | 1 | fv_atlas_true | 0 [0, 0] / 4 | - | 0.00 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- embedded_switches / fv_atlas_obs: 0:0, 1:38400, 2:185600, 3:1836800, 4:268800, 5:2937600, 6:6305280, 7:10356480 ...
- embedded_switches / fv_atlas_true: 0:0, 1:153600, 2:450620, 3:752057, 4:323920, 5:327920, 6:4219116, 7:772460 ...
- golf_course_6 / fv_atlas_obs: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_6 / fv_atlas_true: 0:inf, 1:inf, 2:inf, 3:inf

## FV / atlas: rates, certification, cost

States found: median [IQR] true basins visited. Rate error: median over seeds of the per-run median |log10(k_hat/k_exact)| over edges with >= 5 events (FV: atlas rates; plain_md: oracle MLE with core lumping; `n/a`: biased methods give no unbiased rates). Coverage95: fraction of such edges whose 95 % interval contains the exact rate. Channel recall: exact channels with k*T_s >= 3 found. Certified / false-cert: fraction of runs. log10(p_claim/p_true): median [IQR] (>= 0 is conservative). Cost to certify: median steps (certified runs / runs). probe/settle: fraction of the budget.

| landscape | method | seeds | states found | rate err | coverage95 | channel recall | certified | false cert | log10(p_claim/p_true) | cost to certify | probe frac | settle frac | flags (runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| embedded_switches | fv_atlas_obs | 1 | 17 [17, 17] / 32 | n/a | - | 0.00 | 0.00 | 0.00 | -1.80 [-1.80, -1.80] | - | 0.00 | 0.06 | not_decorrelated:1, unsettled:1 |
| embedded_switches | fv_atlas_true | 1 | 21 [21, 21] / 32 | 0.13 [0.13, 0.13] | 1.00 | 0.56 | 0.00 | 0.00 | 0.89 [0.89, 0.89] | - | 0.13 | 0.19 | not_decorrelated:1, unsettled:1 |
| golf_course_6 | fv_atlas_obs | 1 | 0 [0, 0] / 4 | n/a | - | - | 0.00 | - | - | - | 0.00 | 0.06 | not_decorrelated:1, unsettled:1 |
| golf_course_6 | fv_atlas_true | 1 | 0 [0, 0] / 4 | n/a | - | - | 0.00 | - | - | - | 0.00 | 0.06 | not_decorrelated:1, unsettled:1 |
