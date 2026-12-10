# FV atlas benchmark results (reduced "fv_full")

Spec: docs/fv_atlas_spec.md sections 4, 6, 7. Branch claude/project-thread-96qjl2 @ a5ffcbe. Overdamped scheme, FV_BUDGET table from config. Wall time of the benchmark ~7.5 h on 4 cores (3 OOM-killed pool restarts on 15 GB RAM).

## Coverage actually run (departures from the 5-seed full protocol)

| cell | seeds run | note |
|---|---|---|
| fv_atlas_obs/true, plain_md, wtmetad_true_cvs: double_well_1d_h6, muller_brown_hot, hidden_barrier_mb, hidden_barrier_mb_control, golf_course_6 | 5 | full |
| many_basin | plain_md, wtmetad 5; fv_atlas_obs 1; fv_atlas_true 2 | FV runs take >1 h each (many probes); stopped. Certification-should-fail cell only. |
| embedded_switches | fv_atlas_true, plain_md 4; fv_atlas_obs 0; wtmetad 0; trailsmd 0 | obs dropped per pilot (below); wtmetad dropped for time |
| mechanism_switch (4e8) | fv_atlas_obs 1 only | 4e8 runs need ~6 GB RAM each and ~1000 s (run + scoring); plain_md, fv_atlas_true, wtmetad not run. Rates evidence from this landscape is 1 run. |
| trailsmd_density_obs | 2 seeds on double_well_1d_h6, hidden_barrier_mb_control only | dropped elsewhere (cost); no first-visit/rates comparison beyond these |
| trailsmd_fps_true | none | ~4e4 steps/s measured (about 240 s at 1e7), ~3 h per seed at full budgets |

## Pilots (spec 7.2, 7.3; 1 seed, 2e7, tag fv_pilot)

- embedded_switches fv_atlas_obs: 17/32 states found, atlas holds 1 state, 1/1 (100%) unsettled (not_decorrelated), 0 rate edges, certified no. fv_atlas_true: 21/32 found, 7 active + 2 unsettled (about 22%), 5 rate edges, rate err 0.13 dex. The obs atlas has not more than 32 states but is more than 30% unsettled while _true is not, so: raw high-D state definition not viable. fv_atlas_obs dropped on embedded_switches from the full run.
- golf_course_6: both obs and true found 0/4 states at 2e7, not certified (single unsettled state, not_decorrelated). No false certificate (in the 5-seed full run also 0/10 certified, 3/4 states found by FV).

## Gate verdicts

**Gate C (hidden coordinate): FAIL, drop the hidden-coordinate claim.** On hidden_barrier_mb the nonstationary flag fired in 0/5 seeds for fv_atlas_obs (needs at least 70%) and 1/5 for fv_atlas_true (a different mechanism, not the hidden coordinate). Control hidden_barrier_mb_control: 0/5 (passes the at most 10% bound), so the detector is silent but also powerless. fv_atlas_obs finds only 2/6 states and its single active state shows no flag; the hidden barrier shows up instead as a low p_claim ratio (-0.97). Details: table below.

**Gate E (certification): formally PASS, but the evidence is weak.** Pooled over landscapes with exact rates (45 runs: both FV variants): 0 false certifications (0.0%, bound 10%). Median log10(p_claim/p_true) = 10.69 over all runs, but that is dominated by p_true floored at 1e-12 and uninformative. Excluding floored p_true (15 runs): median +0.04 (obs 9 runs: -0.94; true 6 runs: +0.18), so the pooled median is nominally above 0 only barely, and fv_atlas_obs on its own is not conservative (hidden_barrier_mb gives -0.97 in all 5 seeds). Only 10 runs certified at all, all on muller_brown_hot (at 4e7 steps, 5/5 per method), where p_true is floored. So the "no false certificate" result rests on one landscape; the other certification checks are all "not certified" (correct for many_basin, golf_course_6 [known hole not triggered], hidden_barrier_mb obs/true, embedded_switches). Dont read this as validating certification beyond muller_brown_hot.

## Gate-relevant per-run tables (FV only)

| landscape | method | runs | certified | false cert (all runs) | nonstationary flagged | unsettled flagged | median log10(p_claim/p_true) | n with p_true > 1e-9 | median log10 ratio (unfloored) |
|---|---|---|---|---|---|---|---|---|---|
| double_well_1d_h6 | fv_atlas_obs | 5 | 0/5 | 0/5 | 0/5 | 0/5 | 10.81 | 0 | nan |
| double_well_1d_h6 | fv_atlas_true | 5 | 0/5 | 0/5 | 1/5 | 0/5 | 10.82 | 0 | nan |
| embedded_switches | fv_atlas_true | 4 | 0/4 | 0/4 | 4/4 | 4/4 | 0.18 | 4 | 0.18 |
| golf_course_6 | fv_atlas_obs | 5 | 0/5 | 0/- | 0/5 | 5/5 | nan | 0 | nan |
| golf_course_6 | fv_atlas_true | 5 | 0/5 | 0/- | 0/5 | 5/5 | nan | 0 | nan |
| hidden_barrier_mb | fv_atlas_obs | 5 | 0/5 | 0/5 | 0/5 | 0/5 | -0.97 | 5 | -0.97 |
| hidden_barrier_mb | fv_atlas_true | 5 | 0/5 | 0/5 | 1/5 | 4/5 | 11.06 | 1 | 0.62 |
| hidden_barrier_mb_control | fv_atlas_obs | 5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.04 | 4 | 0.04 |
| hidden_barrier_mb_control | fv_atlas_true | 5 | 0/5 | 0/5 | 0/5 | 4/5 | 11.83 | 1 | 0.11 |
| many_basin | fv_atlas_obs | 1 | 0/1 | 0/- | 0/1 | 1/1 | nan | 0 | nan |
| many_basin | fv_atlas_true | 2 | 0/2 | 0/- | 0/2 | 2/2 | nan | 0 | nan |
| mechanism_switch | fv_atlas_obs | 1 | 0/1 | 0/1 | 1/1 | 0/1 | 11.38 | 0 | nan |
| muller_brown_hot | fv_atlas_obs | 5 | 5/5 | 0/5 | 0/5 | 0/5 | 10.69 | 0 | nan |
| muller_brown_hot | fv_atlas_true | 5 | 5/5 | 0/5 | 0/5 | 0/5 | 10.69 | 0 | nan |

Pooled Gate E (runs with exact p_true):

| pool | runs | certified | false certs | false-cert rate | median log10 ratio | median log10 ratio, p_true>1e-9 only (n) |
|---|---|---|---|---|---|---|
| fv_atlas_obs | 21 | 5 | 0 | 0.000 | 10.69 | -0.94 (9) |
| both | 45 | 10 | 0 | 0.000 | 10.69 | 0.04 (15) |
| fv_atlas_true | 24 | 5 | 0 | 0.000 | 10.81 | 0.18 (6) |


## Notes
- Unsettled is flagged in 4/5 seeds for hidden_barrier_mb(_control) fv_atlas_true (so the unsettled flag does not separate hidden from control either).
- embedded_switches fv_atlas_true: nonstationary flag in 4/4 seeds, so a high-D coordinate-defined state does trip the detector there (no control for it).
- Plain-MD "oracle" rate columns below come from the bench summary (core lumping MLE); mechanism_switch is 1 FV run only.
- No code changes were made.

# Auto-generated tables (bench summary builder)


basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| double_well_1d_h6 | 1.00e+07 | 5 | fv_atlas_obs | 2 [2, 2] / 2 | 1.00 | 0.77 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | fv_atlas_true | 2 [2, 2] / 2 | 1.00 | 0.77 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | plain_md | 2 [2, 2] / 2 | 1.00 | 0.77 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 2 | trailsmd_density_obs | 2 [2, 2] / 2 | 1.00 | 0.69 | 0.000 |
| double_well_1d_h6 | 1.00e+07 | 5 | wtmetad_true_cvs | 2 [2, 2] / 2 | 1.00 | 0.43 | 0.000 |
| embedded_switches | 1.00e+08 | 4 | fv_atlas_true | 32 [32, 32] / 32 | 0.82 | 0.58 | 0.000 |
| embedded_switches | 1.00e+08 | 4 | plain_md | 32 [30, 32] / 32 | 0.68 | 0.73 | 0.000 |
| golf_course_6 | 6.00e+07 | 5 | fv_atlas_obs | 3 [3, 3] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 6.00e+07 | 5 | fv_atlas_true | 3 [3, 3] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 6.00e+07 | 5 | plain_md | 3 [2, 4] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 6.00e+07 | 5 | wtmetad_true_cvs | 1 [0, 1] / 4 | - | 0.00 | 0.000 |
| hidden_barrier_mb | 1.00e+08 | 5 | fv_atlas_obs | 2 [2, 2] / 6 | 0.07 | 0.69 | 0.000 |
| hidden_barrier_mb | 1.00e+08 | 5 | fv_atlas_true | 6 [6, 6] / 6 | 0.43 | 0.65 | 0.000 |
| hidden_barrier_mb | 1.00e+08 | 5 | plain_md | 2 [2, 4] / 6 | 0.30 | 0.69 | 0.000 |
| hidden_barrier_mb | 1.00e+08 | 5 | wtmetad_true_cvs | 6 [6, 6] / 6 | 1.00 | 0.26 | 0.000 |
| hidden_barrier_mb_control | 4.00e+07 | 5 | fv_atlas_obs | 3 [3, 3] / 3 | 0.60 | 0.69 | 0.000 |
| hidden_barrier_mb_control | 4.00e+07 | 5 | fv_atlas_true | 3 [3, 3] / 3 | 0.60 | 0.67 | 0.000 |
| hidden_barrier_mb_control | 4.00e+07 | 5 | plain_md | 3 [3, 3] / 3 | 0.90 | 0.70 | 0.000 |
| hidden_barrier_mb_control | 4.00e+07 | 2 | trailsmd_density_obs | 3 [3, 3] / 3 | 0.75 | 0.31 | 0.000 |
| hidden_barrier_mb_control | 4.00e+07 | 5 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.26 | 0.000 |
| many_basin | 6.00e+07 | 1 | fv_atlas_obs | 21 [21, 21] / 21 | - | 0.43 | 0.000 |
| many_basin | 6.00e+07 | 2 | fv_atlas_true | 20 [20, 20] / 21 | - | 0.43 | 0.000 |
| many_basin | 6.00e+07 | 5 | plain_md | 21 [21, 21] / 21 | - | 0.43 | 0.000 |
| many_basin | 6.00e+07 | 5 | wtmetad_true_cvs | 21 [21, 21] / 21 | - | 0.19 | 0.000 |
| mechanism_switch | 4.00e+08 | 1 | fv_atlas_obs | 3 [3, 3] / 3 | 0.00 | 0.61 | 0.000 |
| muller_brown_hot | 6.00e+07 | 5 | fv_atlas_obs | 3 [3, 3] / 3 | 1.00 | 0.66 | 0.000 |
| muller_brown_hot | 6.00e+07 | 5 | fv_atlas_true | 3 [3, 3] / 3 | 1.00 | 0.65 | 0.000 |
| muller_brown_hot | 6.00e+07 | 5 | plain_md | 3 [3, 3] / 3 | 1.00 | 0.74 | 0.000 |
| muller_brown_hot | 6.00e+07 | 5 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.30 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- double_well_1d_h6 / fv_atlas_obs: 0:0, 1:115200
- double_well_1d_h6 / fv_atlas_true: 0:0, 1:155540
- double_well_1d_h6 / plain_md: 0:0, 1:261120
- double_well_1d_h6 / trailsmd_density_obs: 0:0, 1:15360
- double_well_1d_h6 / wtmetad_true_cvs: 0:0, 1:107520
- embedded_switches / fv_atlas_true: 0:0, 1:44800, 2:352000, 3:947200, 4:323920, 5:2640251, 6:4900940, 7:2394492 ...
- embedded_switches / plain_md: 0:0, 1:86400, 2:172800, 3:1526400, 4:1526400, 5:1612800, 6:5731200, 7:5616000 ...
- golf_course_6 / fv_atlas_obs: 0:31360000, 1:58444800, 2:28800000, 3:22048000
- golf_course_6 / fv_atlas_true: 0:21254570, 1:38374400, 2:29926400, 3:45282870
- golf_course_6 / plain_md: 0:14278080, 1:inf, 2:27835584, 3:24846528
- golf_course_6 / wtmetad_true_cvs: 0:inf, 1:inf, 2:inf, 3:inf
- hidden_barrier_mb / fv_atlas_obs: 0:0, 1:inf, 2:inf, 3:2576640, 4:inf, 5:inf
- hidden_barrier_mb / fv_atlas_true: 0:0, 1:52272868, 2:51888712, 3:1183581, 4:28533637, 5:28566837
- hidden_barrier_mb / plain_md: 0:0, 1:inf, 2:inf, 3:3090272, 4:inf, 5:inf
- hidden_barrier_mb / wtmetad_true_cvs: 0:0, 1:25340176, 2:21867616, 3:4541040, 4:13872128, 5:14139248
- hidden_barrier_mb_control / fv_atlas_obs: 0:0, 1:20379910, 2:18604540
- hidden_barrier_mb_control / fv_atlas_true: 0:0, 1:8039587, 2:7030021
- hidden_barrier_mb_control / plain_md: 0:0, 1:16659776, 2:16714880
- hidden_barrier_mb_control / trailsmd_density_obs: 0:0, 1:91840, 2:110208
- hidden_barrier_mb_control / wtmetad_true_cvs: 0:0, 1:3739424, 2:3846496
- many_basin / fv_atlas_obs: 0:0, 1:230400, 2:96000, 3:691200, 4:710400, 5:16616850, 6:128000, 7:3177670 ...
- many_basin / fv_atlas_true: 0:0, 1:396800, 2:83200, 3:192000, 4:230400, 5:49401897, 6:57600, 7:947200 ...
- many_basin / plain_md: 0:0, 1:489600, 2:96000, 3:249600, 4:441600, 5:37017600, 6:134400, 7:921600 ...
- many_basin / wtmetad_true_cvs: 0:0, 1:641280, 2:320640, 3:1442880, 4:160320, 5:19680960, 6:480960, 7:8965120 ...
- mechanism_switch / fv_atlas_obs: 0:0, 1:24192951, 2:99436848
- muller_brown_hot / fv_atlas_obs: 0:0, 1:192000, 2:409600
- muller_brown_hot / fv_atlas_true: 0:0, 1:1316445, 2:1284441
- muller_brown_hot / plain_md: 0:0, 1:208800, 2:223200
- muller_brown_hot / wtmetad_true_cvs: 0:0, 1:640640, 2:320320

## FV / atlas: rates, certification, cost

States found: median [IQR] true basins visited. Rate error: median over seeds of the per-run median |log10(k_hat/k_exact)| over edges with >= 5 events (FV: atlas rates; plain_md: oracle MLE with core lumping; `n/a`: biased methods give no unbiased rates). Coverage95: fraction of such edges whose 95 % interval contains the exact rate. Channel recall: exact channels with k*T_s >= 3 found. Certified / false-cert: fraction of runs. log10(p_claim/p_true): median [IQR] (>= 0 is conservative). Cost to certify: median steps (certified runs / runs). probe/settle: fraction of the budget.

| landscape | method | seeds | states found | rate err | coverage95 | channel recall | certified | false cert | log10(p_claim/p_true) | cost to certify | probe frac | settle frac | flags (runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| double_well_1d_h6 | fv_atlas_obs | 5 | 2 [2, 2] / 2 | 0.07 [0.04, 0.07] | 1.00 | 1.00 | 0.00 | 0.00 | 10.81 [10.81, 10.81] | - | 0.02 | 0.04 | - |
| double_well_1d_h6 | fv_atlas_true | 5 | 2 [2, 2] / 2 | 0.05 [0.05, 0.07] | 1.00 | 1.00 | 0.00 | 0.00 | 10.82 [10.82, 10.82] | - | 0.03 | 0.03 | nonstationary:1 |
| double_well_1d_h6 | plain_md | 5 | 2 [2, 2] / 2 | 0.06 [0.04, 0.08] | 1.00 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| double_well_1d_h6 | trailsmd_density_obs | 2 | 2 [2, 2] / 2 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| double_well_1d_h6 | wtmetad_true_cvs | 5 | 2 [2, 2] / 2 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| embedded_switches | fv_atlas_true | 4 | 32 [32, 32] / 32 | 0.12 [0.10, 0.13] | 0.90 | 0.76 | 0.00 | 0.00 | 0.18 [-0.26, 0.28] | - | 0.05 | 0.15 | nonstationary:4, not_decorrelated:4, unsettled:4 |
| embedded_switches | plain_md | 4 | 32 [30, 32] / 32 | 0.44 [0.43, 0.45] | 0.16 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| golf_course_6 | fv_atlas_obs | 5 | 3 [3, 3] / 4 | n/a | - | - | 0.00 | - | - | - | 0.00 | 0.02 | not_decorrelated:5, unsettled:5 |
| golf_course_6 | fv_atlas_true | 5 | 3 [3, 3] / 4 | n/a | - | - | 0.00 | - | - | - | 0.00 | 0.02 | not_decorrelated:5, unsettled:5 |
| golf_course_6 | plain_md | 5 | 3 [2, 4] / 4 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| golf_course_6 | wtmetad_true_cvs | 5 | 1 [0, 1] / 4 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb | fv_atlas_obs | 5 | 2 [2, 2] / 6 | n/a | - | 0.00 | 0.00 | 0.00 | -0.97 [-0.97, -0.97] | - | 0.01 | 0.00 | - |
| hidden_barrier_mb | fv_atlas_true | 5 | 6 [6, 6] / 6 | 0.14 [0.06, 0.16] | 1.00 | 1.00 | 0.00 | 0.00 | 11.06 [11.04, 11.07] | - | 0.01 | 0.02 | nonstationary:1, unsettled:4 |
| hidden_barrier_mb | plain_md | 5 | 2 [2, 4] / 6 | 0.09 [0.04, 0.10] | 0.90 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb | wtmetad_true_cvs | 5 | 6 [6, 6] / 6 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | fv_atlas_obs | 5 | 3 [3, 3] / 3 | 0.27 [0.27, 0.27] | 1.00 | 1.00 | 0.00 | 0.00 | 0.04 [0.04, 0.05] | - | 0.01 | 0.01 | - |
| hidden_barrier_mb_control | fv_atlas_true | 5 | 3 [3, 3] / 3 | 0.12 [0.08, 0.17] | 1.00 | 1.00 | 0.00 | 0.00 | 11.83 [11.83, 11.85] | - | 0.00 | 0.03 | unsettled:4 |
| hidden_barrier_mb_control | plain_md | 5 | 3 [3, 3] / 3 | 0.21 [0.21, 0.22] | 0.75 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | trailsmd_density_obs | 2 | 3 [3, 3] / 3 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| hidden_barrier_mb_control | wtmetad_true_cvs | 5 | 3 [3, 3] / 3 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| many_basin | fv_atlas_obs | 1 | 21 [21, 21] / 21 | n/a | - | - | 0.00 | - | - | - | 0.01 | 0.02 | not_decorrelated:1, unsettled:1 |
| many_basin | fv_atlas_true | 2 | 20 [20, 20] / 21 | n/a | - | - | 0.00 | - | - | - | 0.02 | 0.02 | not_decorrelated:2, unsettled:2 |
| many_basin | plain_md | 5 | 21 [21, 21] / 21 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| many_basin | wtmetad_true_cvs | 5 | 21 [21, 21] / 21 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| mechanism_switch | fv_atlas_obs | 1 | 3 [3, 3] / 3 | 0.03 [0.03, 0.03] | 1.00 | 1.00 | 0.00 | 0.00 | 11.38 [11.38, 11.38] | - | 0.00 | 0.00 | nonstationary:1 |
| muller_brown_hot | fv_atlas_obs | 5 | 3 [3, 3] / 3 | 0.05 [0.02, 0.05] | 0.90 | 1.00 | 1.00 | 0.00 | 10.69 [10.69, 10.69] | 4.00e+07 (5/5) | 0.01 | 0.03 | - |
| muller_brown_hot | fv_atlas_true | 5 | 3 [3, 3] / 3 | 0.05 [0.05, 0.05] | 0.90 | 1.00 | 1.00 | 0.00 | 10.69 [10.69, 10.69] | 4.00e+07 (5/5) | 0.01 | 0.03 | - |
| muller_brown_hot | plain_md | 5 | 3 [3, 3] / 3 | 0.04 [0.03, 0.07] | 0.90 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| muller_brown_hot | wtmetad_true_cvs | 5 | 3 [3, 3] / 3 | n/a | - | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
