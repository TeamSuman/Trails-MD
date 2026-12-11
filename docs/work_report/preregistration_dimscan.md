# Pre-registration: dimension-scan discovery benchmark (slowfast family + Stage A re-run)

Written 2026-12-11, before any scan run. Status: **benchmark built and unit-tested; not run at scale.** PLUMED arms are untested in the build container (no PLUMED there) and must pass their gated tests on skynet before any stage is launched. Code: `benchmarks/toy/dimscan_run.py`, `benchmarks/toy/dimscan_summary.py`, `trails_md/toy/landscapes/slowfast.py`, `trails_md/toy/baselines/{pbmetad,opes_explore_tica,dimscan}.py`, `trails_md/toy/harness/pathway.py`, `benchmarks/toy/hpc/baryon_dimscan.sbatch`.

## 1. Question

Earlier "bad-CV wins" of the Trails-MD spawners over WTMetaD came from information asymmetry (the spawners saw all coordinates, WTMetaD a subset); WTMetaD on all coordinates beat the spawners 2.6-8.6x wherever it could run (work report 4g, claims 16-17). The remaining lead is `many_basin` (5-D): density spawner 21/21 basins in all seeds vs WTMetaD-all 20, 20, 21, 9/9 seed pairs faster to 20 basins, single WTMetaD config, 3 seeds (claim 18).

Hypothesis H1: there is a dimension range D (number of observed coordinates, of which only d_s matter) in which count-based unbiased respawning (Trails-MD density / FPS spawners on all D coordinates, no CV) reaches all slow metastable states faster than every no-knowledge bias method (WTMetaD on all coordinates, PBMetaD on all coordinates, OPES-explore on a blind PCA or TICA CV), and faster than plain MD. H0: bias methods stay within a factor 2 of the best spawner at every D, or the spawners are indistinguishable from plain MD at large D.

## 2. Landscape family

`slowfast_d{d_s}_D{D}_{mode}` (`make_landscape`; seed 0 fixes the random rotation), d_s = 2 primary (d_s = 3 optional, not piloted), D in {2, 3, 4, 5, 6, 8, 12, 20, 50}, kT = 1.

* d_s gated slow double wells: `V_s = sum_j h_j (s_j^2 - 1)^2`, h_1 = 8 kT; for j >= 2 `h_j` goes from 14 kT (well j-1 not flipped) to 8 kT (flipped) through a sigmoid in s_{j-1}. Sequential mechanism: 00 -> 10 -> 11 is cheap (two 8 kT steps); flipping well 2 first costs ~14 kT. 2^d_s product basins, hypercube edges, exact saddles (Newton on the slow free energy) and exact rates on the d_s-dimensional grid (`truth.rates.rate_truth`).
* D - d_s fast harmonic coordinates; all D coordinates rotated by one Haar-random orthogonal matrix (latent coordinates = observed coordinates; `observe` returns them all; `true_cvs` = the slow coordinates, reference only).
* Modes: (a) fast sigma 0.08 < slow basin sigma 0.125; (b) fast sigma 0.5 > slow (PCA of start-basin data leads with fast, uninformative directions: tested); (c) fast stiffness depends on the slow state (entropic coupling; marginal free energy `F(s) = V_s(s) - (lam kT/2) n(s)`, lam = 1.5, exact).
* Dynamics: overdamped, D0 = 10, dt = 1e-4, segment 1000 steps. Plain MD is D-independent (fast coordinates decouple) except in mode c.

## 3. Arms (all no-knowledge unless stated; all see the D rotated coordinates)

| arm | implementation | sweep |
|---|---|---|
| plain MD | `plain_md` (32 walkers) | - |
| WTMetaD-all | `wtmetad_cv_all_bf*_h*`: 16 walkers, shared bias, pace = segment, sigma = 5 % of each coordinate range; grid bias for D <= 4, **exact hills for D > 4** (cost per step grows with hills x D; grid impossible) | (bias factor, height kT) in {10, 30} x {1, 2} |
| PBMetaD-all | `pbmetad_bf*_h*`: **PLUMED PBMETAD** (authors' code) via `plumed_bridge`, one walker, PACE 500, grids; imported lazily. In-house numpy fallback `pbmetad_np_*` (labelled "NOT PLUMED"; local tests and cross-check) | same 4 |
| OPES-explore PCA | `opes_pca`: PLUMED OPES_METAD_EXPLORE on top-2 PCA of the first 10 % of the budget (unbiased, start basin, charged to the budget), BARRIER 10 kT, PACE 500 | not swept |
| OPES-explore TICA | `opes_tica`: same with top-2 TICA (lag 10 frames) | not swept |
| spawners | `trailsmd_density_gen`, `trailsmd_fps_gen` (real Trails-MD spawners; for more than 5 coordinates the lab projects on 3 PCA components refit every 5 rounds), `least_counts_gen` | not swept; best of the three chosen on tuning seeds |
| reference only | `wtmetad_cv_true_*`: WTMetaD on the true slow CVs | same 4 |

Stage A adds, for the old bad-CV cells, same-information spawners (`trailsmd_{density,fps}_{partial,pca_start}`: spawners that see only the coordinates / 2-D PCA CV the bad-CV WTMetaD uses) next to `wtmetad_cv_{partial,pca_start}`; PCA is fitted on the first (unbiased) segment.

Known protocol asymmetries (reported, not corrected): PLUMED arms are single-walker, WTMetaD and the spawners use 16-32 walkers; hill sigma is 5 % of the coordinate range and is **not** swept for any bias arm (a sigma sweep could help WTMetaD/PBMetaD at large D, so a spawner win here is conditional on that); OPES BARRIER and PACE are fixed.

## 4. Protocol and endpoints

* Stage A: `hidden_barrier_mb` (5e6 steps), `mechanism_switch` (6e6), `many_basin` (1e6) (the current badcv budgets), 10 seeds, all arms: 84 arms x 10 seeds = 840 runs.
* Stage B: 9 D x 3 modes (d_s = 2), budget 3e6 steps per run, 18 arms x 10 seeds = 4860 runs (`--ds 3` adds 4320 runs at 1e7 steps, optional).
* Seeds 0-4: **tuning** (best sweep configuration and best of the three spawners chosen by KM time to all basins, ties by basins found). Seeds 5-9: **evaluation**; every reported number and every win/kill test uses them (n = 5 per arm). All-10-seed numbers are a sensitivity column only.
* **Primary endpoint**: time to all 2^d_s slow basins (Kaplan-Meier median over seeds, right-censored at the budget, inf if not reached), with 95 % percentile-bootstrap CI over seeds (2000 resamples). Speed ratio of arm X to the best spawner: KM(X)/KM(spawner), CI by independent bootstrap of both arms.
* **Win** (per mode, reported as the set of D where it holds): best spawner at least 2x faster than **every** no-knowledge bias arm (WTMetaD-all, PBMetaD-all, OPES-explore PCA, OPES-explore TICA; each best-of-sweep on held-out seeds), point ratio >= 2 and CI lower bound > 1, **and** at least 3x faster than plain MD (point >= 3, CI lower bound > 1).
* **Kill**: PBMetaD or OPES-explore within 2x of the best spawner at every D (any of them, in a mode); or the spawners at plain-MD level for D >= 8 in mode (b) (plain/spawner ratio CI includes 1 at every D >= 8).
* Secondary: pathway endpoints from `trails_md/toy/harness/pathway.py` (ancestry-stitched edge recall; fraction of true saddles crossed inside one unbiased segment, 0 for biased methods; stitched-path barrier error vs the exact saddle free energy in kT, at saved-frame resolution) and wall clock per run (a method that wins on steps but loses on wall clock is reported as such). WTMetaD-true is reference only and enters no test.
* No multiplicity correction across the 27 cells; a "win range" is a descriptive statement, not 27 independent tests. All conclusions are toy-landscape statements; nothing here supports a molecular claim.

## 5. Budget rule and deviation

The task rule was a budget of 10x the pilot reference. Pilot (5 seeds, D = 2, WTMetaD on the true slow CVs, bf10_h1): KM time to all basins about 3.5e4 (range 3.5e4-5.6e4), so 10x is 3.5e5-5.6e5, shorter than the time even the spawners need at D = 2 (density: 7.1e5, 8.7e5, 1.0e6, 1.4e6, 1.4e6 in mode a; 4.9e5-1.2e6 in mode b), which would censor every spawner. Plain MD finds all four basins in 1/5 seeds within 3e6 (mode b) and 0/5 (mode a). The Stage B budget is therefore **3e6** (about 2-3x the slowest pilot spawner time, about 85x the reference). d_s = 3: 1e7, scaled and not piloted.

## 6. Local pilots and core-hour estimates

Local pilot, 1 seed, budget 1e6, 4 concurrent processes, wall seconds per run (`slowfast_d2_D{D}_a`; PLUMED arms not measurable here):

| arm | D = 2 | D = 6 | D = 20 |
|---|---|---|---|
| plain MD | 1.5 | 2.3 | 2.7 |
| WTMetaD true CVs (reference) | 10.9 | 7.0 | 12.7 |
| WTMetaD-all | 11.1 (grid) | 40.9 (exact) | 90.8 (exact, 1008 hills) |
| PBMetaD numpy | 95.9 | 98.4 | 107.4 |
| density / fps / least-counts | 1.9 / 1.9 / 1.8 | 3.3 / 2.3 / 2.2 | 3.7 / 3.0 / 2.7 |

At 3e6, plain MD, the spawners and grid WTMetaD scale linearly (measured: density 4.3 s, WTMetaD true 25 s at D = 2); exact-hill WTMetaD-all scales with hills x steps (about 9x from 1e6 to 3e6 in its hill-dominated part; D = 50 estimated 1500 s). PLUMED arms are **assumed** at 150 s (PBMETAD) and 200 s (OPES) per 1e6 steps (low 100 / 100, high 300 / 600): the numpy PBMetaD run, whose per-step cost is dominated by the same single-walker Python loop, takes 100 s per 1e6 steps.

| stage | runs | core-hours (low / central / high) | wall on 64 cores (central) |
|---|---|---|---|
| A | 840 | 39 / 52 / 99 | about 0.8 h |
| B (d_s = 2) | 4860 | 271 / 361 / 676 | about 5.6 h |
| total | 5700 | 310 / 413 / 775 | about 6.5 h |

The first action on the cluster is the pilot stage (`--stage pilot`, 30 runs, 1 seed) with PLUMED, to replace the PLUMED per-step assumption; the stage estimates above must be revised then and the Param Rudra / Baryon submission rules of the project followed (no job above the node-day guard without PI approval).

## 7. Gates before any stage run

1. `pytest tests/toy -q` on the cluster environment with PLUMED: the three `test_plumed_arms_run` cases must pass (they are skipped in the build container).
2. `--stage pilot` completes; PBMETAD and OPES input lines checked in the PLUMED logs (`plumed.log` in the temporary working directories) for warnings.
3. PI review of this document, then Stage A, then Stage B; stop for review after each.

## 8. What would change the plan

If PLUMED PBMETAD at D = 50 is too slow (more than 3x the central estimate), reduce its seeds to the evaluation seeds only and fix its sweep to the configuration chosen at D = 6. If every bias arm is within 2x of the spawner at D <= 6 and spawners are at plain-MD level for D >= 8, the kill criterion is met and the spawner line stops at this benchmark.
