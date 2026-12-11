# Work report: adaptive-sampling toy benchmark of Trails-MD ideas (density spawner, FV atlas, WTMetaD+FV)

Status: living document. **Do not edit `WORK_REPORT.md` by hand**: it is rendered by `python docs/work_report/make_figures.py` from
`WORK_REPORT.template.md` (prose) plus `tables/*.md` and `figures/*.png`, which are regenerated from the result JSONs in
`benchmarks/toy/results/*/runs/`. Every table cell is read from those JSONs. Numbers typed inside prose are copied from the
tables next to them (check against the table when in doubt).
Branch `claude/project-thread-96qjl2`. Toy lab: `trails_md/toy/` (spec: `trails_md/toy/SPEC.md`; FV atlas spec: `docs/fv_atlas_spec.md`).

Reading guide: "steps" = integrated walker steps over all walkers, the budget currency of every method (probe and settle
costs are charged to FV; WTMetaD's bias evaluation is not charged). "Found" = a stored frame lies in a true basin, labelled
from the **latent** coordinates by `land.basin_of` (never from the observation map). KM = Kaplan-Meier estimate per basin over seeds,
runs that never found a basin are right-censored at their budget; the budget of every group is therefore reported.

## 1. Aims and SOTA context

Aim: decide which of our ideas beat state-of-the-art enhanced sampling in a **defined** context, on landscapes where the truth is exact,
before spending molecular compute. Candidate ideas: (i) Trails-MD density/FPS spawners as a no-CV exploration method;
(ii) a Fleming-Viot (FV) state atlas that yields calibrated inter-state rates and a "nothing else is reachable" certificate at plain-MD cost
and N-fold wall-clock parallelism; (iii) the combination WTMetaD (find states) then FV (rates/certificate).

Reference methods and what we did / did not benchmark (**all literature statements below are from the authors' knowledge, not a systematic
search; they must be re-verified before any submission**):

| method | role here | status in this report |
|---|---|---|
| WTMetaD on **true** CVs (Barducci-Bussi-Parrinello 2008) | SOTA control for state discovery and FES; told the right coordinates | benchmarked (`wtmetad_true_cvs`, bias factor 10, sigma = 5 % of the CV range, w0 = kT, hills capped at 300 so pace = budget/300 (see 4a caveat), 16 walkers, **not tuned**) |
| Kolmogorov bias + OPES-explore (Devergne, Kostic, Pontil, Parrinello, PNAS 2026) | SOTA for CV-free-ish state/path exploration | **not benchmarked** (no authors' code run); only cited for differentiation |
| iMapD (Chiavazzo et al. 2017), AdaptiveBandit (Perez et al. 2020) | state/path discovery without rates | **not benchmarked** |
| infrequent metadynamics (Tiwary-Parrinello 2013), OPES flooding | SOTA for **rates** from biased runs | **not benchmarked**; this is the comparison any rate claim needs (roadmap) |
| ParRep / generalised ParRep / TAMMBER (Voter 1998; Binder-Lelievre-Simpson 2015; Swinburne-Perez 2018) | the FV/QSD machinery we build on | implemented (our code), not independent code |
| count-based / least-counts adaptive sampling, FPS, weighted ensemble | non-biasing adaptive sampling | `least_counts`, `fps`, density spawner benchmarked in the toy lab; WE not benchmarked |

## 2. Toy landscape zoo and exact truth

Truth comes from `trails_md/toy/truth`: finite-volume generator on a grid for d <= 3 (committor, MFPT, TPT basin rates, exact Dirichlet
eigenpairs), composition for the separable embedded switches; no truth rates for golf course and many_basin (flat plateau / no saddles).
Time step and units: overdamped Langevin, steps = `land.dt`-sized; residence in steps = 1/(-K_ii)/dt.

{{table:zoo}}

Design-intent barrier heights are in `SPEC.md`/`fv_atlas_spec.md` section 0 (e.g. DW 6 kT, MB A->C 10.6 kT, hidden z 8 kT, golf wells 10 kT deep, 0.04 wide).

## 3. Methods (brief)

- `plain_md`: independent walkers (count in run JSON params), no bias; also the source of "oracle" rates (MLE with core lumping, uses the true basin labels).
- `wtmetad_true_cvs`: shared-bias WTMetaD on `true_cvs` (the hidden z of `hidden_barrier_mb` is visible to it).
- Trails-MD spawners (real `trails_md.spawners.density.DensitySpawner` / `FPSSpawner`, "explore" mode, 32 walkers, fresh velocities,
  no bias): `trailsmd_density_obs` (CV space = observed features; PCA to 3 comps if > 5 dims), `trailsmd_density_true` (true CVs),
  `trailsmd_fps_true`. Grid resolution by dimension: 1:60, 2:30x30, 3:20^3, 4:10^4, 5:6^5.
- `least_counts`, `fps`, `pathgennie_escape`: phase-0 baselines (observed features; PathGennie-style escape swarm).
- FV atlas (`trails_md/atlas`, spec `fv_atlas_spec.md`): settles states, runs Fleming-Viot populations per state to sample the QSD, estimates exit
  rates with Gamma posteriors, commitment probes, and an atlas-level bound p_claim on leaving the known atlas within a horizon; "certified"
  when p_claim is small enough. `fv_atlas_obs`: states defined on observed features; `fv_atlas_true`: on true CVs.
- `wtmetad_fv`(`_obs`): 25 % of the budget WTMetaD (true CVs), seeds = modes of the reweighted CV density, then the FV atlas with the remaining 75 %.

## 4. Results

### 4a. Discovery at equal budget

**Equal-budget protocol.** `density_check` (this report's new run, 5 seeds, 3 for hidden_barrier_mb and golf_course_6): density spawner (obs and, where run,
true CVs), plus `wtmetad_true_cvs` and `plain_md` re-run **at the same budget** per landscape. Reason for re-running WTMetaD: in this harness the hill
pace is `max(seg_steps, budget/300)`, so WTMetaD deposits ~300 hills over the whole budget **whatever the budget is**; its time-to-find therefore depends
on the budget chosen (table `wtmetad_budget` below: control: 5.1e5 steps at budget 2.5e6 vs 3.9e6 at 4e7). Comparing density at a small budget with WTMetaD
KM times taken from a 4e7-step run (as in `fv_full`) overstates WTMetaD's slowness. The earlier 2-seed comparison suffered from that; the table below does not.
Neither method is tuned (WTMetaD: fixed sigma/w0/bias factor/hills; density: default `DensitySpawner` explore settings). For golf_course_6 the budget (6e7) equals
that of `fv_full`, so the 5 `fv_full` WTMetaD/plain-MD seeds are the equal-budget controls.

{{table:discovery_equal_budget}}

![discovery](figures/fig4a_discovery_km.png)

In the KM tables `inf` = KM median not reached within the budget (more than half of the runs censored); in the per-seed list `never` = that run did not find a basin.

Full KM table (every method, every source directory, including FV methods run at their own budgets; for budgets that differ across rows, KM handles the
censoring but time-to-find of WTMetaD changes with budget, see the caveat above):

{{table:discovery}}

WTMetaD budget sensitivity in this harness (KM median of the last basin to be found):

{{table:wtmetad_budget}}

**Verdict on the density spawner vs WTMetaD(true CVs) at equal steps** (numbers from the two tables above; KM median of the last basin to be found):

| landscape (budget) | density obs | density true | WTMetaD true CVs | plain MD | verdict |
|---|---|---|---|---|---|
| double_well_1d_h6 (1e7) | 2.05e4 | 2.05e4 | 1.08e5 | 2.61e5 | density faster, ~5x vs WTMetaD; all 5/5 find all |
| hidden_barrier_mb_control (1e7) | 1.01e5 | 1.84e5 | 1.31e6 | not reached (found all 2/5) | density faster, 7-13x; all 5/5 vs WTMetaD 5/5 |
| muller_brown_hot (5e6) | 5.04e4 | 6.48e4 | 3.07e5 | 2.23e5 | density faster, 5-6x; all 5/5 |
| hidden_barrier_mb (3e7, 3 seeds) | 3/6 basins only (never the other 3) | 6.20e5 | 1.06e7 | 2/6 | true-CV density ~17x faster; **obs density cannot see the hidden z: 0/3 runs find all 6** |
| golf_course_6 (6e7, 3 seeds; WTMetaD/plain from `fv_full`, same budget) | 0.33 of 4 basins (1 basin in 1 of 3 seeds) | not run | 0.6 of 4 (5 seeds) | 2.8 of 4 | **density does not beat WTMetaD or plain MD** (worse than plain MD) |

What this supports: on low-dimensional CV spaces (1-3 coordinates, the CV known or observed directly) the Trails-MD density spawner finds all basins 5-17x
earlier than untuned WTMetaD on the true CVs at the same number of integrated steps, in every one of 5 (3 for hidden_barrier_mb) seeds, and 4-13x earlier than plain MD where plain MD finds them (plain MD finds all basins in only 2/5 control runs and 0/3 hidden_barrier_mb runs). In per-seed terms the ranges barely overlap (see per-seed list; e.g. control: density 5.5e4-1.2e5 vs WTMetaD 1.0e6-2.4e6).
What it does not support: "beats metadynamics" in general. (a) 6-D golf_course_6: no advantage (our untested guess: the 3-component PCA histogram grid cannot localise 0.04-wide wells); (b) a hidden slow coordinate defeats the
observed-feature variant (3/6 basins, as plain MD does), the true-CV variant needs the coordinate; (c) WTMetaD is untuned and
pace-limited (about 300 hills per run): a tuned or faster-depositing WTMetaD, OPES-explore, or the Kolmogorov bias of Devergne et al. could close or reverse the gap, and none was run; (d) the gain is in time-to-first-visit
only, not FES or rates (4b): spawner frames are non-equilibrium. Computational efficiency: all comparisons are in integrated steps (= force evaluations); the spawner adds per-round histogram/selection cost on stored frames,
WTMetaD adds hill-sum cost per step; **wall time was not compared** (runs shared an oversubscribed 4-core machine). "More states in the same budget": yes on the landscapes above
only where WTMetaD is slow to cross barriers (it already finds all basins within the budget on every landscape except golf, so the benefit shows as time-to-find, not as basins found at the end).

**Are the density-found basins genuine?** Labels are the true latent basins (`land.basin_of` on latent coordinates), so a found basin is a true basin by construction, not an artefact of the
observation map. Extra check (`benchmarks/toy/density_distinctness.py`, one re-run per landscape, bit-identical to the benchmark run: same first-visit steps): in `hidden_barrier_mb_control` (density obs, seed 0) each found
basin holds 2.3e3-7.0e3 scored frames from as many distinct segments, 6.5-20 % of the budget, lowest sampled energy within 0.01 kT of the true minimum, and a frame within 0.014 (latent units)
of the true minimum; the same in `hidden_barrier_mb` for the 3 basins found (7.8e3-1.4e4 frames, 9-17 % of the budget), while basins 3-5 (same (x, y), other z) are never visited by the obs variant.
So the obs variant finds real, well-populated basins but **cannot distinguish basins that differ only in a coordinate it does not observe**; the "other basins" it finds on `hidden_barrier_mb_control` are the true
MB basins, since there z is irrelevant. Not done: the check was run on 2 runs only; dwell time per visit could not be resolved (scored frames are thinned), and the 1-D/2-D landscapes were not re-run.

{{table:distinctness}}


Phase-0 discovery (earlier small-budget runs, 10-20 seeds): median basins found at budget (appendix table `phase0`).

### 4b. Reweighting / FES quality from Trails-MD frames

Post-hoc reweighting of the frames in true-CV space: RiteWeight weights for the unbiased methods, final-bias weights for WTMetaD, then crude MSM
(k-means microstates, lag 1 frame, spectral lumping). Run `trailsmd_true_cv` (10-20 seeds, phase-0 budgets). FES RMSE only for d <= 3.

![reweighting](figures/fig4b_reweighting.png)

{{table:reweighting}}

RiteWeight fix effect (before: `trailsmd_true_cv`, after: `trailsmd_true_cv_rwfix`; produced by `benchmarks/toy/compare_rwfix.py`):

{{table:rwfix}}

Discussion: reweighted WTMetaD gives a much better FES (about 0.5 kT RMSE vs about 2.2 kT for spawner frames on `muller_brown`, see table), as expected since its bias
is exactly reweightable; spawner frames are non-equilibrium and RiteWeight with a crude MSM does not recover a Boltzmann FES (ESS fractions around 0.1). The
RiteWeight fix changes nothing measurable in this toy test (differences are within IQR). Populations (popTV) are comparable on the easy landscapes. This is a
negative result for "Trails-MD frames give a good FES"; it is not a paper claim.

### 4c. FV rates vs exact

Exact rates: TPT rate matrix K of the grid generator (kinetic cores). Left: oracle **plain-MD** per-edge MLE (core lumping, events n >= 5, exact Poisson 95 % CI)
vs exact. Right: per-run median |log10(k_hat/k_exact)| for FV atlas, plain-MD oracle and combos (the JSONs hold only this per-run score for FV, not per-edge
estimates, so a per-edge FV parity plot with CIs is **not** possible from the stored results; it needs a rerun that stores `fv_edge_table`).

![rates](figures/fig4c_rates_parity.png)

{{table:rates}}

Plain-MD oracle parity, coverage of the exact rate by the Poisson CI, per landscape:

{{table:rates_parity_cov}}

Discussion: on the landscapes where plain MD sees many events (DW h6, muller_brown_hot) FV and plain-MD oracle rates have the same accuracy
(median error about 0.05 dex, coverage 0.9-1.0); FV adds the exit-rate machinery but no accuracy gain over a long plain-MD run **at equal total steps**
(FV's benefit would be wall-clock parallelism, which these step-counted tables cannot show). Error exceeds the 0.15 dex gate on `hidden_barrier_mb_control`
(FV obs 0.27, FV true 0.12, plain MD 0.21) and `mechanism_switch` (FV true 0.22). The plain-MD oracle is badly biased on `embedded_switches`
(lumped cores are not exact there), so that row is not a clean accuracy reference.

### 4d. Certification calibration

![cert](figures/fig4d_certification.png)

{{table:certification}}

Discussion: only `muller_brown_hot` certifies (FV obs/true 5/5 at median 4.0e7 steps; combos 4/5 and 2/5 at 5.6e7 and 5.5e7), and there p_true is floored at
1e-12 so the calibration statistic p_claim/p_true is uninformative (p_claim near 0.05, true escape probability negligible: conservative but we cannot say how
conservative). On the landscapes where p_true is not floored the claim is not always conservative: `fv_atlas_obs` on `hidden_barrier_mb` is optimistic by
~10x (log10 ratio -0.97, 5/5 runs) and the combination with observed features does not repair that (-0.83). No false certificate in 0 of the evaluable runs
(see gate E table for the pooled count), but this is a statement about one landscape plus runs that correctly refused. Certification is **not validated** beyond
`muller_brown_hot`.

### 4e. Gates

{{table:gates}}

### 4f. Combined protocol vs each alone

![combined](figures/fig4f_combined.png)

{{table:combined}}

f sweep (hidden_barrier_mb, 3 seeds, WTMetaD fraction f = 0.1/0.25/0.5):

{{table:f_sweep}}

Discussion: the combination finds every basin that WTMetaD alone finds (its phase-1 frames count) and, on `golf_course_6`, more (FV phase), but
(i) it does not beat plain MD there (plain MD finds as many), (ii) rates are at FV-alone quality, not better, (iii) certification is worse than FV alone on
`muller_brown_hot` (4/5 and 2/5 vs 5/5, later), and (iv) the obs-feature escape bound stays optimistic on `hidden_barrier_mb`. No clear dependence on f in 0.1-0.5 (3 seeds).

## 5. Claims ledger

Status: supported / not supported / untested. Novelty column: **from the authors' knowledge, not a systematic literature search; verify before use**.

| # | candidate claim | status | evidence | novelty vs SOTA (check from memory, verify) |
|---|---|---|---|---|
| 1 | Density spawner finds all basins at 5-17x fewer steps than untuned WTMetaD (true CVs) on 1-3-CV toys at equal steps | **supported, narrow**: DW h6, MB hot, control, hidden_barrier_mb (true-CV variant); 5 seeds (3 on hidden_barrier_mb); both untuned | `density_check`, tables `discovery_equal_budget`, `discovery` | low-moderate. Count/density-based and FPS-style adaptive sampling are established (e.g. Doerr-De Fabritiis adaptive sampling, least-counts); WTMetaD is not a discovery-optimised baseline. Publishable only against OPES-explore / Kolmogorov bias / AdaptiveBandit / iMapD and beyond 3 dimensions: **untested** |
| 2 | "Beats metadynamics on toy potentials" | **not supported** as a general statement (golf_course_6: no; hidden z with observed features: no; WTMetaD untuned) | rows of 4a | - |
| 3 | Beats WTMetaD on golf_course_6 (any of our methods) | **not supported / not ours**: plain MD matches or exceeds (plain MD 2.8/4 vs WTMetaD 0.6/4; density 0.33/4; FV 3.2/4 not better than plain 2.8/4 beyond noise at 5 seeds) | `fv_full`, `density_check` | WTMetaD failing on flat plateaus is expected (no CV picks the wells) |
| 4 | Density spawner is cheaper per found basin in compute | **untested** (steps only; wall time not measured) | - | - |
| 5 | FV discovery as fast as WTMetaD | **not supported**: control 8.0e6 (true) / 2.0e7 (obs) vs WTMetaD 3.9e6 at the `fv_full` budget; hidden_barrier_mb obs 2/6 states; on MB hot and DW comparable to plain MD (not better) | `discovery` table | FV on plain dynamics cannot beat plain MD in steps (spec section 0) |
| 6 | FV atlas rates have calibrated CIs at plain-MD cost | **supported** on DW h6 / MB hot / hidden_barrier_mb (median 0.05-0.14 dex, coverage 0.9-1.0), **not** on control (0.12-0.27 dex) or mechanism_switch (0.22 dex); no better than plain-MD oracle at equal steps; wall-clock parallel gain unmeasured; per-edge FV values not stored | tables `rates`, `rates_parity_cov` | ParRep/generalised ParRep (Voter; Le Bris et al.; Binder-Lelievre-Simpson), TAMMBER (Swinburne-Perez) are the basis: **not new as a rate estimator**. Any novelty would be the atlas integration (states discovered on the fly + posterior + escape bound), unvalidated vs iMetaD/OPES flooding (**untested**) |
| 7 | Certified "no further exit within T_h" bound | **weak**: certifies only on muller_brown_hot (p_true floored), 0 false certs in 50 evaluable runs; obs variant optimistic ~10x on hidden_barrier_mb; unvalidated elsewhere | tables `certification`, `gates` | closest: TAMMBER unseen-rate / escape statistics; whether a certified atlas bound is new is unverified |
| 8 | Hidden slow coordinate detection | **not supported** (gate C: 0/5 obs, 1/5 true vs required 70 %; control 0/5) | `gates` | - |
| 9 | WTMetaD + FV combination beats each alone | **not supported**: states >= WTMetaD (phase-1 frames count), rates equal to FV alone, certification worse (MB hot 4/5, 2/5 vs 5/5), obs bound still optimistic | 4f | - |
| 10 | Trails-MD spawner frames give a good FES after RiteWeight | **not supported**: FES RMSE ~2.2 kT vs ~0.5 kT for reweighted WTMetaD on muller_brown | 4b | reweighted WTMetaD FES is standard |
| 11 | RiteWeight fix improves estimates | **not supported** on toys (differences within IQR); keep as correctness fix | `rwfix` | engineering |
| 12 | Observed-feature density works with high-D noisy features | **not supported**: embedded_switches (300 features) density obs 5/32 states vs density true 15/32 vs plain MD 6/32 (phase-0 budget) | `phase0` | - |
| 13 | FV/atlas rates vs infrequent metadynamics / OPES flooding | **untested** (not benchmarked) | - | decisive comparison for any rate claim |
| 14 | Harness caveat: WTMetaD time-to-find depends on budget through hill pace | **observed** (control: 5.1e5 at 2.5e6 budget vs 3.9e6 at 4e7) | `wtmetad_budget` | methodological, not a claim |

Engineering, not paper claims: Trails-MD bug fixes recorded in `CHANGELOG.md` ([Unreleased]): `history_window` now applies to every spawner's pool (FPS/LOF/Voronoi/MSM/WE
indexed different frames); RiteWeight stationary distribution restricted to the largest strongly connected set of clusters with outgoing starts; WE no longer
runs the spawner on `initial_trajectory` (froze `basis_cv`/weights/flux; WE checkpoints before the fix must be restarted). 1.2.0 fixes (checkpoint chain/durability)
are likewise engineering.

## 6. Limitations and open questions

- Toy dimension: the density-spawner result concerns CV spaces of dimension <= 3 (and a 4-D, `mechanism_switch`, case); in 6-D (`golf_course_6`) there is no advantage.
  Whether it carries over to molecules (frames, features, learned CVs) is untested.
- Fairness: WTMetaD is told the true CVs but is **untuned** (fixed sigma, bias factor, hill budget) and its time-to-find depends on the budget through the hill pace;
  the density spawner is also untuned. A tuned WTMetaD/OPES-explore/Kolmogorov-bias comparison with the authors' code is not done and is required before any "beats SOTA" wording.
- Budget currency is integrated steps; wall time, memory and per-step overhead (spawner histogramming, hill evaluation, FV population management) are not compared.
  FV's potential benefit (N-fold wall-clock parallelism) is not measured.
- Seeds: 3-5 per cell in the new runs; KM medians with 5 seeds are coarse, no confidence intervals on KM medians were computed.
- Rates: FV per-edge estimates are not stored; the parity plot is plain-MD oracle only. The plain-MD oracle uses true labels (not a fair "method").
- Certification: calibrated only on `muller_brown_hot` (p_true floored). Hidden-coordinate detection failed (gate C). `mechanism_switch` has 1 FV-obs run at 4e8.
- Gate D (OpenMM FV rate parity) has only unit tests, no benchmark.
- Truth: grids at n = 40 (3-D) have discretisation error; basins labelled `hidden_barrier_mb` 6 (4 kinetic basins).
- Distinctness check of density-found basins (4a) rests on latent labels; see the discussion there for what was and was not checked.

## 7. Roadmap (with costs; none run yet)

1. **Rate benchmark vs infrequent metadynamics / OPES flooding** with the authors' implementations (PLUMED) on `double_well_1d_h6`, `muller_brown_hot`, `hidden_barrier_mb(_control)`
   (and `mechanism_switch` if budget allows): same steps, report |log10 k_hat/k_exact|, CI coverage, and cost to a given error; toy runs of this size are 1e7-1e8 steps each,
   about 0.5-5 core-hours per cell on the toy engine (estimate from run times in the results), a few core-days overall. This is the gate for any "FV rates" claim.
2. **Density-spawner follow-up** (only the part of 4a that survives): (a) tune WTMetaD (sigma, bias factor, hill pace) and add OPES-explore / Kolmogorov bias on the same landscapes;
   (b) dimension scan 1-6 D on a family where the number of wells and barrier are fixed (find the dimension where the advantage disappears, expected between 3 and 6);
   (c) 10-20 seeds with bootstrap CIs; (d) noise/observation-map study (`embedded_switches`-type features). Toy cost: several core-days; no cluster needed.
3. **Tier-2 molecules** (alanine dipeptide, then a small metamorphic fold switch) only after 1 and 2: GROMACS/OpenMM runs, cluster node-days (stays under the 5 node-day guard
   per job). PI review gate at the end of the toy phase.
4. Store per-edge FV rate tables (`fv_edge_table`) in the benchmark JSONs and rerun the FV cells that matter for the parity figure (about the cost of the existing `fv_full`, hours on 4 cores per landscape).
5. Re-verify the novelty column of the claims ledger with a literature search before drafting.

## Appendix A. Phase-0 baselines (plain, WTMetaD, FPS, least-counts, PathGennie escape; trailsmd spawners)

{{table:phase0}}
