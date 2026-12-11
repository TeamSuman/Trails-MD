# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| devergne_2d | 1.00e+06 | 10 | devergne_vk | 2 [2, 2] / 2 | 0.00 | 0.39 | 0.000 |
| devergne_2d | 1.00e+06 | 10 | plain_md | 1 [1, 1] / 2 | 0.00 | 0.76 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- devergne_2d / devergne_vk: 0:0, 1:110010
- devergne_2d / plain_md: 0:0, 1:inf
