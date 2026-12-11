# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| muller_brown_hot | 6.00e+07 | 3 | fv_atlas_obs | 3 [3, 3] / 3 | 1.00 | 0.66 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- muller_brown_hot / fv_atlas_obs: 0:0, 1:192000, 2:409600

## FV / atlas: rates, certification, cost

States found: median [IQR] true basins visited. Rate error: median over seeds of the per-run median |log10(k_hat/k_exact)| over edges with >= 5 events (FV: atlas rates; plain_md: oracle MLE with core lumping; `n/a`: biased methods give no unbiased rates). Coverage95: fraction of such edges whose 95 % interval contains the exact rate. Channel recall: exact channels with k*T_s >= 3 found. Certified / false-cert: fraction of runs. log10(p_claim/p_true): median [IQR] (>= 0 is conservative). Cost to certify: median steps (certified runs / runs). probe/settle: fraction of the budget.

| landscape | method | seeds | states found | rate err | coverage95 | channel recall | certified | false cert | log10(p_claim/p_true) | cost to certify | probe frac | settle frac | flags (runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| muller_brown_hot | fv_atlas_obs | 3 | 3 [3, 3] / 3 | 0.02 [0.02, 0.05] | 1.00 | 1.00 | 1.00 | 0.00 | 10.69 [10.69, 10.69] | 4.00e+07 (3/3) | 0.01 | 0.03 | - |
