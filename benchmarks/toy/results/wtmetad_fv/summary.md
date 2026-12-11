# WTMetaD + FV atlas (wtmetad_fv) benchmark

Code commit a24869e (branch claude/project-thread-96qjl2). Overdamped scheme, 5 seeds everywhere (sweep: 3 seeds). Budgets: hidden_barrier_mb 1e8, hidden_barrier_mb_control 4e7, muller_brown_hot 6e7, golf_course_6 6e7, **mechanism_switch reduced to 1e8** (fv_full used 4e8; at 1e8 every method is run fresh here, 5 seeds). Wall time of the whole benchmark about 2.6 h. Tables are produced by `benchmarks/toy/summarize_wtmetad_fv.py` from `runs/*.json`.

Protocol: phase 1 = WTMetaD on true CVs for f = 0.25 of the budget; seeds = modes of the reweighted CV-space density (weights exp(V_final/kT), Gaussian kernel, quick-shift modes, F <= Fmin + 15 kT, >= 10 frames and Kish ESS >= 5 in the neighbourhood, merge radius 4 bandwidths, max 16), each seed a real frame; phase 2 = AtlasDriver on an unbiased runner with the remaining budget from the start state plus all seeds as candidates. `wtmetad_fv`: FV on true CVs; `wtmetad_fv_obs`: FV on observed features. fv_atlas_*, plain_md, wtmetad_true_cvs rows are the existing fv_full run JSONs (copied, not rerun) for the four landscapes with identical budget; for mechanism_switch (no fv_full run at 1e8) they were run here, except fv_atlas_obs (not run; 1e8 not in fv_full either). "States found" counts true basins visited by any frame of either phase. Rates and certification come from the atlas only (the atlas has only the phase-2 exposure, i.e. 75% of the budget). Unit tests: tests/toy/test_wtmetad_fv.py (3) and the parametrised baseline tests (budget/reproducibility) now include the four new methods; 69 passed, 1 xfailed over tests/toy/{test_wtmetad_fv,test_baselines,test_fv_metrics}.py and tests/atlas.

Cost-split column: fraction of steps_used spent in phase 1 / FV dephase+QSD / probes / settle.
Note: "log10(p_claim/p_true)" is over runs with unfloored p_true (> 1e-9), as in fv_full; for the combo p_true is floored (1e-12) in nearly every run because the atlas then holds every kinetic basin, so that statistic is empty for it on most landscapes.

## Per-landscape side by side

| landscape | method | seeds | states found (median, min) / basins | rate log10 err (median) | coverage95 (mean) | certified | false cert | median log10(p_claim/p_true), p_true>1e-9 (n) | steps to certify (median, certified) | cost split of steps_used: phase1 / dephase+qsd / probe / settle |
|---|---|---|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | plain_md | 5 | 2.0, 2 / 6 | 0.09 | 0.90 | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb | wtmetad_true_cvs | 5 | 6.0, 6 / 6 | - | - | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb | fv_atlas_obs | 5 | 2.0, 2 / 6 | - | - | 0/5 | 0/5 | -0.97 (5) | - | 0.00 / 0.99 / 0.01 / 0.00 |
| hidden_barrier_mb | fv_atlas_true | 5 | 6.0, 4 / 6 | 0.14 | 1.00 | 0/5 | 0/5 | 0.62 (1) | - | 0.00 / 0.97 / 0.01 / 0.02 |
| hidden_barrier_mb | wtmetad_fv_obs | 5 | 6.0, 6 / 6 | - | - | 0/5 | 0/5 | -0.83 (5) | - | 0.25 / 0.74 / 0.00 / 0.01 |
| hidden_barrier_mb | wtmetad_fv | 5 | 6.0, 6 / 6 | 0.11 | 1.00 | 0/5 | 0/5 | - (0) | - | 0.25 / 0.72 / 0.00 / 0.02 |
| hidden_barrier_mb_control | plain_md | 5 | 3.0, 3 / 3 | 0.21 | 0.75 | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | wtmetad_true_cvs | 5 | 3.0, 3 / 3 | - | - | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | fv_atlas_obs | 5 | 3.0, 2 / 3 | 0.27 | 1.00 | 0/5 | 0/5 | 0.04 (4) | - | 0.00 / 0.98 / 0.01 / 0.01 |
| hidden_barrier_mb_control | fv_atlas_true | 5 | 3.0, 1 / 3 | 0.12 | 1.00 | 0/5 | 0/5 | 0.11 (1) | - | 0.00 / 0.97 / 0.00 / 0.03 |
| hidden_barrier_mb_control | wtmetad_fv_obs | 5 | 3.0, 3 / 3 | 0.18 | 1.00 | 0/5 | 0/5 | - (0) | - | 0.25 / 0.71 / 0.00 / 0.04 |
| hidden_barrier_mb_control | wtmetad_fv | 5 | 3.0, 3 / 3 | 0.21 | 1.00 | 0/5 | 0/5 | - (0) | - | 0.25 / 0.71 / 0.00 / 0.04 |
| muller_brown_hot | plain_md | 5 | 3.0, 3 / 3 | 0.04 | 0.90 | n/a | n/a | n/a | n/a | n/a |
| muller_brown_hot | wtmetad_true_cvs | 5 | 3.0, 3 / 3 | - | - | n/a | n/a | n/a | n/a | n/a |
| muller_brown_hot | fv_atlas_obs | 5 | 3.0, 3 / 3 | 0.05 | 0.90 | 5/5 | 0/5 | - (0) | 4.00e+07 | 0.00 / 0.96 / 0.01 / 0.03 |
| muller_brown_hot | fv_atlas_true | 5 | 3.0, 3 / 3 | 0.05 | 0.90 | 5/5 | 0/5 | - (0) | 4.00e+07 | 0.00 / 0.96 / 0.01 / 0.03 |
| muller_brown_hot | wtmetad_fv_obs | 5 | 3.0, 3 / 3 | 0.02 | 0.90 | 2/5 | 0/5 | - (0) | 5.49e+07 | 0.26 / 0.71 / 0.01 / 0.02 |
| muller_brown_hot | wtmetad_fv | 5 | 3.0, 3 / 3 | 0.06 | 0.80 | 4/5 | 0/5 | - (0) | 5.61e+07 | 0.27 / 0.71 / 0.01 / 0.02 |
| golf_course_6 | plain_md | 5 | 3.0, 1 / 4 | - | - | n/a | n/a | n/a | n/a | n/a |
| golf_course_6 | wtmetad_true_cvs | 5 | 1.0, 0 / 4 | - | - | n/a | n/a | n/a | n/a | n/a |
| golf_course_6 | fv_atlas_obs | 5 | 3.0, 3 / 4 | - | - | 0/5 | - | - (0) | - | 0.00 / 0.98 / 0.00 / 0.02 |
| golf_course_6 | fv_atlas_true | 5 | 3.0, 2 / 4 | - | - | 0/5 | - | - (0) | - | 0.00 / 0.98 / 0.00 / 0.02 |
| golf_course_6 | wtmetad_fv_obs | 5 | 2.0, 1 / 4 | - | - | 0/5 | - | - (0) | - | 0.25 / 0.73 / 0.00 / 0.02 |
| golf_course_6 | wtmetad_fv | 5 | 3.0, 2 / 4 | - | - | 0/5 | - | - (0) | - | 0.25 / 0.73 / 0.00 / 0.02 |
| mechanism_switch | plain_md | 5 | 2.0, 2 / 3 | 0.34 | 1.00 | n/a | n/a | n/a | n/a | n/a |
| mechanism_switch | wtmetad_true_cvs | 5 | 3.0, 3 / 3 | - | - | n/a | n/a | n/a | n/a | n/a |
| mechanism_switch | fv_atlas_true | 5 | 2.0, 2 / 3 | 0.22 | 1.00 | 0/5 | 0/5 | 0.88 (4) | - | 0.00 / 0.99 / 0.00 / 0.01 |
| mechanism_switch | wtmetad_fv_obs | 5 | 3.0, 3 / 3 | 0.38 | 0.50 | 0/5 | 0/5 | - (0) | - | 0.25 / 0.73 / 0.00 / 0.02 |
| mechanism_switch | wtmetad_fv | 5 | 3.0, 3 / 3 | 0.23 | 1.00 | 0/5 | 0/5 | - (0) | - | 0.25 / 0.73 / 0.00 / 0.02 |

## States found per seed (same seed index across methods)

| landscape | seeds | wtmetad_true_cvs found | wtmetad_fv found | wtmetad_fv_obs found | fv_atlas_true found | fv_atlas_obs found | combo >= WTMetaD (per seed, wtmetad_fv / _obs) |
|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | 5 | 6,6,6,6,6 | 6,6,6,6,6 | 6,6,6,6,6 | 6,6,6,4,6 | 2,2,2,5,2 | 5/5 / 5/5 |
| hidden_barrier_mb_control | 5 | 3,3,3,3,3 | 3,3,3,3,3 | 3,3,3,3,3 | 3,3,3,1,3 | 2,3,3,3,3 | 5/5 / 5/5 |
| muller_brown_hot | 5 | 3,3,3,3,3 | 3,3,3,3,3 | 3,3,3,3,3 | 3,3,3,3,3 | 3,3,3,3,3 | 5/5 / 5/5 |
| golf_course_6 | 5 | 1,0,1,0,1 | 2,3,4,4,3 | 1,1,2,2,2 | 3,3,3,3,2 | 3,3,3,3,4 | 5/5 / 5/5 |
| mechanism_switch | 5 | 3,3,3,3,3 | 3,3,3,3,3 | 3,3,3,3,3 | 2,2,2,3,2 | - | 5/5 / 5/5 |

## Pooled over landscapes with FV scores

| pool | runs | certified | false certs | median log10 ratio, p_true>1e-9 (n) | rate err median | coverage95 mean |
|---|---|---|---|---|---|---|
| fv_atlas_obs | 20 | 5 | 0/15 | -0.94 (9) | 0.05 | 0.92 |
| fv_atlas_true | 25 | 5 | 0/20 | 0.80 (6) | 0.06 | 0.96 |
| wtmetad_fv_obs | 25 | 2 | 0/20 | -0.83 (5) | 0.05 | 0.89 |
| wtmetad_fv | 25 | 4 | 0/20 | - (0) | 0.09 | 0.92 |

## Seeds and atlas states

| landscape | method | n_seeds (mean) | atlas modelled states (mean) |
|---|---|---|---|
| hidden_barrier_mb | wtmetad_fv | 4.0 | 4.2 |
| hidden_barrier_mb | wtmetad_fv_obs | 4.0 | 2.4 |
| hidden_barrier_mb_control | wtmetad_fv | 2.0 | 2.0 |
| hidden_barrier_mb_control | wtmetad_fv_obs | 2.2 | 2.0 |
| muller_brown_hot | wtmetad_fv | 2.8 | 2.0 |
| muller_brown_hot | wtmetad_fv_obs | 2.4 | 2.0 |
| golf_course_6 | wtmetad_fv | 0.2 | 1.0 |
| golf_course_6 | wtmetad_fv_obs | 0.0 | 1.0 |
| mechanism_switch | wtmetad_fv | 3.0 | 3.0 |
| mechanism_switch | wtmetad_fv_obs | 3.0 | 3.0 |

## f sweep, hidden_barrier_mb, seeds 0-2

| landscape | method | seeds | states found (median, min) / basins | rate log10 err (median) | coverage95 (mean) | certified | false cert | median log10(p_claim/p_true), p_true>1e-9 (n) | steps to certify (median, certified) | cost split of steps_used: phase1 / dephase+qsd / probe / settle |
|---|---|---|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | wtmetad_fv_f10 | 3 | 6.0, 6 / 6 | 0.14 | 0.89 | 0/3 | 0/3 | - (0) | - | 0.10 / 0.87 / 0.00 / 0.03 |
| hidden_barrier_mb | wtmetad_fv | 3 | 6.0, 6 / 6 | 0.12 | 1.00 | 0/3 | 0/3 | - (0) | - | 0.25 / 0.72 / 0.00 / 0.03 |
| hidden_barrier_mb | wtmetad_fv_f50 | 3 | 6.0, 6 / 6 | 0.15 | 0.92 | 0/3 | 0/3 | - (0) | - | 0.50 / 0.47 / 0.00 / 0.03 |

## Verdicts (criteria as given, not tuned)

**1. States found >= WTMetaD alone: PASS.** Per seed, wtmetad_fv and wtmetad_fv_obs find >= wtmetad_true_cvs on every landscape (5/5 seeds each). Trivially so on the benchmarks where WTMetaD is already complete (hidden_barrier_mb 6/6, control 3/3, MB hot 3/3, mechanism_switch 3/3), because phase-1 frames count. golf_course_6: WTMetaD finds 0-1 holes, combos 2-4 (wtmetad_fv) / 1-2 (obs); that gain comes from the FV phase, not from seeds (only 1 of 5 runs produced a seed; 6-D density at 3.7e5 frames cannot identify 9-frame holes).  Seeds reached every kinetic basin of hidden_barrier_mb (4 modes -> 4 kinetic labels), control, MB hot and mechanism_switch.  wtmetad_fv_obs also finds 6/6 on hidden_barrier_mb (vs 2/6 for fv_atlas_obs) but only because WTMetaD phase-1 frames count; its atlas holds only 2.4 states on average vs 4.2 for the true-CV atlas.

**2. Rate quality >= FV alone (median err <= 0.15, coverage >= 0.7): PASS on all landscapes with exact rates.** Median per-run log10 error / mean coverage95: hidden_barrier_mb 0.11 / 1.00 (FV true 0.14 / 1.00); control 0.21 / 1.00 (wtmetad_fv) and 0.18 / 1.00 (obs) vs FV 0.12 / 1.00 (true), 0.27 / 1.00 (obs); MB hot 0.06 / 0.80 (obs 0.02 / 0.90) vs 0.05 / 0.90; mechanism_switch 0.23 / 1.00 (obs 0.38 / 0.50) vs 0.22 / 1.00 (FV true). Strictly by the stated thresholds the error bound (<= 0.15) is **not met** on hidden_barrier_mb_control (0.21 and 0.18; plain_md 0.21, FV obs 0.27, FV true 0.12), on mechanism_switch (0.23, obs 0.38; coverage of obs 0.50 < 0.7) - the same regime in which FV alone is also above 0.15 (mechanism_switch FV true 0.22; control FV obs 0.27). Pooled over landscapes: wtmetad_fv err 0.09 / cov 0.92, wtmetad_fv_obs 0.05 / 0.89, FV obs 0.05 / 0.92, FV true 0.06 / 0.96. So: coverage met everywhere except wtmetad_fv_obs on mechanism_switch; err threshold met on hidden_barrier_mb and MB hot only. Rate quality is similar to FV alone (the atlas sees 75% of the exposure) but not better.

**3. Certification.** False-cert rate: 0 of 20 evaluable runs for each combo (0%, bound 10%): PASS. Median log10(p_claim/p_true) over unfloored p_true: wtmetad_fv: undefined (0 runs - p_true is floored everywhere, the atlas covers all kinetic basins); wtmetad_fv_obs on hidden_barrier_mb: **-0.83** (5/5 runs), i.e. still optimistic ~7x, essentially the same as fv_atlas_obs (-0.97): seeds from WTMetaD did not repair the obs-feature escape bound, because FV-obs sees only 2.4 states on average (observed features cannot separate the hidden-coordinate states, and the atlas merges them). With true-CV states (wtmetad_fv) the bound cannot be assessed at 1e-9 floor; fv_atlas_true gave +0.62 (n=1). **Criterion (>= 0) not demonstrated for the obs variant; not testable for the true-CV variant.** Certified fraction: MB hot 4/5 (wtmetad_fv) and 2/5 (obs) vs 5/5 for FV alone; steps to certify 5.6e7 and 5.5e7 vs 4.0e7 for FV alone (certification costs the 25% phase 1 plus lost FV exposure, and in 3 runs does not complete within 6e7). No other landscape certifies, for any method (hidden_barrier_mb, control, mechanism_switch 1e8, golf: 0/5 for FV alone and combos), so certification evidence again rests on muller_brown_hot only, where the combo is worse than FV alone.

**Cost split.** Phase 1 = 25% of steps by construction; of the rest, probes 0-1%, settle 1-4%, dephase+QSD 70-74%. Seed settling (extra candidates) costs 1-4% (control 0.04 vs FV alone 0.03).

**f sweep (hidden_barrier_mb, 3 seeds, wtmetad_fv):** f = 0.1 / 0.25 / 0.5: 6/6 states in all; rate err 0.14 / 0.12 / 0.15; coverage 0.89 / 1.00 / 0.92; certified 0/3 in every setting. No clear dependence on f in this range at 3 seeds.

## Overall
The combination removes the two stated FV-alone failures only partially: states found is fixed (6/6 incl. obs variant) and rates are at FV-alone quality, but (a) the obs variant's escape bound stays ~7-9x optimistic (-0.83), (b) certification gets worse or no better than FV alone (MB hot 4/5, 2/5 vs 5/5, later), and (c) in 6-D golf_course_6 the seed extraction yields nothing (WTMetaD there is nearly plain MD). 

## Deviations / notes
- mechanism_switch at 1e8 (not 4e8); fv_atlas_obs not run there.
- fv_full JSONs copied for the four other landscapes (identical budgets); the f=0.25 sweep column reuses seeds 0-2 of the main wtmetad_fv runs.
- muller_brown_hot ran with 3 workers and hidden_barrier_mb/mechanism_switch with 2 plus 1-2 extra single-worker background runs (memory use stayed < 6 GB total), golf with 3.
- WTMetaD phase frames are biased (segment kind `wtmetad`, params['weights'] documents exp(V_final/kT)); `rec.bias` is deliberately cleared in the combined record so the reweighting analysis does not apply to FV frames.
- steps_to_certify in the JSON is total steps (phase 1 + FV); `steps_to_certify_fv` is FV-only.
