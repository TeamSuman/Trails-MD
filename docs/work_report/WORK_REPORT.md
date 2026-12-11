# Work report: adaptive-sampling toy benchmark of Trails-MD ideas (density spawner, FV atlas, WTMetaD+FV)

Status: living document. **Do not edit `WORK_REPORT.md` by hand**: it is rendered by `python docs/work_report/make_figures.py` from
`WORK_REPORT.template.md` (prose) plus `tables/*.md` and `figures/*.png`, which are regenerated from the result JSONs in
`benchmarks/toy/results/*/runs/`. Every table cell is read from those JSONs. Numbers typed inside prose are copied from the
tables next to them (check against the table when in doubt).
Branch `claude/project-thread-96qjl2`. Toy lab: `trails_md/toy/` (spec: `trails_md/toy/SPEC.md`; FV atlas spec: `docs/fv_atlas_spec.md`).

**Revised 2026-12-11 after an adversarial review (see "Review log" and "Referee checklist" at the end). Headline correction: the
`wtmetad_true_cvs` baseline of this harness sets its hill pace to budget/300, so it deposits almost no bias before discovery and every WTMetaD
time-to-find number measured with it scales with the budget. All such rows are struck through and flagged below; the claim "density beats WTMetaD" is
withdrawn (claim 1, "not supported (baseline artefact)").**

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
| WTMetaD on **true** CVs (Barducci-Bussi-Parrinello 2008) | SOTA control for state discovery and FES; told the right coordinates | benchmarked in two forms: `wtmetad_true_cvs` (hills capped at 300, pace = budget/300: **budget-scaled, invalid for time-to-find**, see 4a) and `wtmetad_true_cvs_fair` (pace = `seg_steps`, budget independent; `_2seg`: pace = 2 x `seg_steps`); bias factor 10, sigma = 5 % of the CV range, w0 = kT, 16 walkers, **not tuned** |
| Kolmogorov bias + OPES-explore (Devergne, Kostic, Pontil, Parrinello, PNAS 2026) | SOTA for CV-free-ish state/path exploration | **not benchmarked** (no authors' code run); only cited for differentiation |
| iMapD (Chiavazzo et al. 2017), AdaptiveBandit (Perez et al. 2020) | state/path discovery without rates | **not benchmarked** |
| infrequent metadynamics (Tiwary-Parrinello 2013), OPES flooding | SOTA for **rates** from biased runs | **not benchmarked**; this is the comparison any rate claim needs (roadmap item 3) |
| ParRep / generalised ParRep / TAMMBER (Voter 1998; Binder-Lelievre-Simpson 2015; Swinburne-Perez 2018) | the FV/QSD machinery we build on | implemented (our code), not independent code |
| count-based / least-counts adaptive sampling, FPS, weighted ensemble | non-biasing adaptive sampling | `least_counts`, `fps`, density spawner benchmarked at the 4a budgets (`least_counts`/`fps` observed features, new in this revision); WE not benchmarked |

## 2. Toy landscape zoo and exact truth

Truth comes from `trails_md/toy/truth`: finite-volume generator on a grid for d <= 3 (committor, MFPT, TPT basin rates, exact Dirichlet
eigenpairs), composition for the separable embedded switches; no truth rates for golf course and many_basin (flat plateau / no saddles).
Time step and units: overdamped Langevin, steps = `land.dt`-sized; residence in steps = 1/(-K_ii)/dt.

| landscape | latent dim | obs / true-CV dim | basins (labels) | kT | exact start-basin mean residence (steps) | what it stresses |
|---|---|---|---|---|---|---|
| `double_well_1d_h6` | 1 | 1 / 1 | 2 | 1 | 1.60e+05 | 1-D rate sanity, barrier 6 kT |
| `muller_brown` | 2 | 2 / 2 | 3 | 1 | 1.23e+07 | classic 2-D, A->C 10.6 kT, C->B 0.9 kT |
| `muller_brown_hot` | 2 | 2 / 2 | 3 | 1.5 | 5.64e+05 | MB at kT=1.5; rates reachable by plain MD |
| `wolfe_quapp` | 2 | 2 / 2 | 3 | 0.55 | - | 2-D, asymmetric |
| `hidden_barrier_mb` | 3 | 2 / 3 | 6 | 1 | 2.43e+06 | slow hidden z (8 kT) gates MB saddle; observe sees (x,y) only |
| `hidden_barrier_mb_control` | 3 | 2 / 3 | 3 | 1 | 1.22e+07 | same, z irrelevant (false-positive control) |
| `mechanism_switch` | 4 | 4 / 4 | 3 | 1 | 2.91e+07 | sequential, multiplicatively coupled barriers (4-D) |
| `golf_course_6` | 6 | 6 / 6 | 4 | 1 | - | flat 6-D plateau, 4 tiny deep wells (entropic) |
| `golf_course_10` | 10 | 10 / 10 | 4 | 1 | - | same in 10-D |
| `entropic_maze` | 2 | 2 / 2 | 4 | 1 | - | corridors, entropic bottleneck |
| `many_basin` | 5 | 5 / 5 | 21 | 1 | - | 5-D, 21 minima, 3 bumps; certification must fail |
| `curved_valley` | 2 | 2 / 2 | 2 | 1 | - | banana valley |
| `anisotropic_mb` | 2 | 2 / 2 | 3 | 1 | - | MB with position-dependent anisotropic D(x) |
| `embedded_switches` | 15 | 300 / 5 | 32 | 1 | 6.44e+04 | 5 switches in 15-D latent, 300 observed features, 32 basins |

Design-intent barrier heights are in `SPEC.md`/`fv_atlas_spec.md` section 0 (e.g. DW 6 kT, MB A->C 10.6 kT, hidden z 8 kT, golf wells 10 kT deep, 0.04 wide).

## 3. Methods (brief)

- `plain_md`: independent walkers (count in run JSON params), no bias; also the source of "oracle" rates (MLE with core lumping, uses the true basin labels).
- `wtmetad_true_cvs`: shared-bias WTMetaD on `true_cvs` (the hidden z of `hidden_barrier_mb` is visible to it); pace = max(seg_steps, budget/300) (**budget-scaled, flawed baseline**).
- `wtmetad_true_cvs_fair` / `wtmetad_true_cvs_fair_2seg`: the same with a budget-independent pace of 1 x / 2 x `seg_steps` per walker round (hill cap lifted); `bench --methods wtmetad_true_cvs_fair`. Cost grows quadratically with the number of hills, which is why its budgets are small (4a).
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

**What was wrong (2026-12-11 review).** `wtmetad_true_cvs` sets the hill pace to `max(seg_steps, budget/300)`, i.e. about 300 hills over the whole run **whatever the budget is**.
At a budget of 1e7 on `double_well_1d_h6` the first hill is deposited after ~3e4 steps and the second basin is usually found **before any hill exists** (0 hills deposited
before discovery), so the "WTMetaD" time-to-find of that baseline is plain-MD-like and grows with the budget (table `wtmetad_budget`). Every WTMetaD time-to-find number
in the earlier version of this report (including the "density 5-17x faster than WTMetaD" verdict) is therefore **invalid** and is struck through / flagged in all tables below.

**Fix.** `wtmetad_true_cvs_fair` (registered in `trails_md/toy/baselines`, run through `bench`, tag `density_check`): one deposition round per `seg_steps` steps per walker (pace independent of budget;
`wtmetad_true_cvs_fair_2seg`: every 2 x `seg_steps`, used for `hidden_barrier_mb`), hill cap lifted, everything else the same as before (bias factor 10, sigma 5 %, w0 = kT, 16 walkers).
Seeds: 5 (3 on `hidden_barrier_mb`), the same seed indices as the density runs. Because the cost of fair WTMetaD is quadratic in the number of hills, its budgets are small and were chosen
as >= 10x the slowest KM median (budget margin in table `wtmetad_fair`): DW h6 3e5, MB hot 5e5, control 1e6, hidden_barrier_mb 6e6 (all runs found all basins). The discovery relatives
`least_counts` and `fps` (observed features, default settings) were run at the density_check budgets of DW h6 (1e7), MB hot (5e6) and control (1e7), 5 seeds. For unbiased methods the first-visit time does not
depend on the budget beyond censoring, and the table lists each method's budget. Neither WTMetaD nor the density spawner is tuned. For golf_course_6 the budget (6e7) equals that of `fv_full`,
so the `fv_full` plain-MD / old-WTMetaD seeds are the equal-budget controls; no fair WTMetaD was run there.

Time-to-find of the last basin (KM median over seeds; per-method budgets and the number of runs finding all basins in brackets):

| landscape (KM median of last basin, steps) | `trailsmd_density_obs` | `trailsmd_density_true` | `wtmetad_true_cvs_fair` | `wtmetad_true_cvs_fair_2seg` | `least_counts` | `fps` | `plain_md` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** |
|---|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | 20480 (5/5 all; B=1e+07) | 20480 (5/5 all; B=1e+07) | 6144 (5/5 all; B=3e+05) | - | 25600 (5/5 all; B=1e+07) | 35840 (5/5 all; B=1e+07) | 2.61e+05 (5/5 all; B=1e+07) | 1.08e+05 (5/5 all; B=1e+07) |
| `hidden_barrier_mb_control` | 1.01e+05 (5/5 all; B=1e+07) | 1.84e+05 (5/5 all; B=1e+07) | 78064 (5/5 all; B=1e+06) | - | 1.29e+05 (5/5 all; B=1e+07) | 2.48e+05 (5/5 all; B=1e+07) | inf (2/5 all; B=1e+07) | 1.31e+06 (5/5 all; B=1e+07) |
| `muller_brown_hot` | 50400 (5/5 all; B=5e+06) | 64800 (5/5 all; B=5e+06) | 25120 (5/5 all; B=5e+05) | - | 64800 (5/5 all; B=5e+06) | 86400 (5/5 all; B=5e+06) | 2.23e+05 (5/5 all; B=5e+06) | 3.07e+05 (5/5 all; B=5e+06) |
| `hidden_barrier_mb` | inf (0/3 all; B=3e+07) | 6.20e+05 (3/3 all; B=3e+07) | - | 4.82e+05 (3/3 all; B=6e+06) | - | - | inf (0/3 all; B=3e+07) | 1.06e+07 (3/3 all; B=3e+07) |

Per-seed values, wall times (shared 4-core machine), and the complete KM table:

| landscape | method | source dir | seeds | budget | runs that found ALL basins | KM median first visit of last basin | per-seed step of last first-visit (sorted; never = not found) |
|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | `trailsmd_density_obs` | density_check | 5 | 1e+07 | 5 / 5 | 20480 | 15360, 20480, 20480, 25600, 30720 |
| `double_well_1d_h6` | `trailsmd_density_true` | density_check | 5 | 1e+07 | 5 / 5 | 20480 | 20480, 20480, 20480, 25600, 35840 |
| `double_well_1d_h6` | `wtmetad_true_cvs_fair` | density_check | 5 | 3e+05 | 5 / 5 | 6144 | 6144, 6144, 6144, 7168, 8704 |
| `double_well_1d_h6` | `least_counts` | density_check | 5 | 1e+07 | 5 / 5 | 25600 | 20480, 25600, 25600, 25600, 30720 |
| `double_well_1d_h6` | `fps` | density_check | 5 | 1e+07 | 5 / 5 | 35840 | 25600, 30720, 35840, 46080, 61440 |
| `double_well_1d_h6` | `plain_md` | density_check | 5 | 1e+07 | 5 / 5 | 2.61e+05 | 92160, 1.64e+05, 2.61e+05, 3.84e+05, 8.60e+05 |
| `double_well_1d_h6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 1e+07 | 5 / 5 | 1.08e+05 | 26880, 1.08e+05, 1.08e+05, 1.88e+05, 3.23e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | density_check | 5 | 1e+07 | 5 / 5 | 1.01e+05 | 55104, 73472, 1.01e+05, 1.10e+05, 1.19e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | density_check | 5 | 1e+07 | 5 / 5 | 1.84e+05 | 1.47e+05, 1.74e+05, 1.84e+05, 1.93e+05, 2.39e+05 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs_fair` | density_check | 5 | 1e+06 | 5 / 5 | 78064 | 67424, 68880, 78064, 81200, 96432 |
| `hidden_barrier_mb_control` | `least_counts` | density_check | 5 | 1e+07 | 5 / 5 | 1.29e+05 | 1.10e+05, 1.10e+05, 1.29e+05, 1.74e+05, 2.02e+05 |
| `hidden_barrier_mb_control` | `fps` | density_check | 5 | 1e+07 | 5 / 5 | 2.48e+05 | 1.47e+05, 2.02e+05, 2.48e+05, 2.57e+05, 3.31e+05 |
| `hidden_barrier_mb_control` | `plain_md` | density_check | 5 | 1e+07 | 2 / 5 | inf | 1.42e+06, 7.43e+06, never, never, never |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 1e+07 | 5 / 5 | 1.31e+06 | 1.04e+06, 1.31e+06, 1.39e+06, 1.50e+06, 2.38e+06 |
| `muller_brown_hot` | `trailsmd_density_obs` | density_check | 5 | 5e+06 | 5 / 5 | 50400 | 43200, 50400, 50400, 64800, 72000 |
| `muller_brown_hot` | `trailsmd_density_true` | density_check | 5 | 5e+06 | 5 / 5 | 64800 | 50400, 57600, 64800, 64800, 64800 |
| `muller_brown_hot` | `wtmetad_true_cvs_fair` | density_check | 5 | 5e+05 | 5 / 5 | 25120 | 19760, 19760, 25120, 28800, 37760 |
| `muller_brown_hot` | `least_counts` | density_check | 5 | 5e+06 | 5 / 5 | 64800 | 57600, 64800, 64800, 93600, 93600 |
| `muller_brown_hot` | `fps` | density_check | 5 | 5e+06 | 5 / 5 | 86400 | 72000, 79200, 86400, 93600, 1.08e+05 |
| `muller_brown_hot` | `plain_md` | density_check | 5 | 5e+06 | 5 / 5 | 2.23e+05 | 72000, 1.73e+05, 2.23e+05, 5.98e+05, 1.68e+06 |
| `muller_brown_hot` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 5e+06 | 5 / 5 | 3.07e+05 | 66880, 2.67e+05, 3.07e+05, 3.34e+05, 4.41e+05 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | density_check | 3 | 3e+07 | 0 / 3 | inf | never, never, never |
| `hidden_barrier_mb` | `trailsmd_density_true` | density_check | 3 | 3e+07 | 3 / 3 | 6.20e+05 | 5.74e+05, 6.20e+05, 6.55e+05 |
| `hidden_barrier_mb` | `wtmetad_true_cvs_fair_2seg` | density_check | 3 | 6e+06 | 3 / 3 | 4.82e+05 | 4.71e+05, 4.82e+05, 5.63e+05 |
| `hidden_barrier_mb` | `plain_md` | density_check | 3 | 3e+07 | 0 / 3 | inf | never, never, never |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 3 | 3e+07 | 3 / 3 | 1.06e+07 | 1.03e+07, 1.06e+07, 1.27e+07 |
| `golf_course_6` | `trailsmd_density_obs` | density_check | 3 | 6e+07 | 0 / 3 | inf | never, never, never |
| `golf_course_6` | `plain_md` | fv_full | 5 | 6e+07 | 2 / 5 | inf | 3.05e+07, 3.85e+07, never, never, never |
| `golf_course_6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | fv_full | 5 | 6e+07 | 0 / 5 | inf | never, never, never, never, never |

![discovery](figures/fig4a_discovery_km.png)

In the KM tables `inf` = KM median not reached within the budget (more than half of the runs censored); in the per-seed list `never` = that run did not find a basin.

Full KM table (every method, every source directory, including FV methods run at their own budgets; the struck-through budget-scaled WTMetaD rows are not valid time-to-find numbers):

| landscape | method | source dir | seeds | budget (censoring) | basins found median / total | mean found | KM median first visit of LAST basin (max over basins) | KM median per basin (first 8) |
|---|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 1.08e+05 | 0, 1.08e+05 |
| `double_well_1d_h6` | `wtmetad_true_cvs_fair` | density_check | 5 | 3.0e+05 | 2 / 2 | 2.00 | 6144 | 0, 6144 |
| `double_well_1d_h6` | `least_counts` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 25600 | 0, 25600 |
| `double_well_1d_h6` | `fps` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 35840 | 0, 35840 |
| `double_well_1d_h6` | `plain_md` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 2.61e+05 | 0, 2.61e+05 |
| `double_well_1d_h6` | `fv_atlas_obs` | fv_full | 5 | 1.0e+07 | 2 / 2 | 2.00 | 1.15e+05 | 0, 1.15e+05 |
| `double_well_1d_h6` | `fv_atlas_true` | fv_full | 5 | 1.0e+07 | 2 / 2 | 2.00 | 1.56e+05 | 0, 1.56e+05 |
| `double_well_1d_h6` | `trailsmd_density_obs` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 20480 | 0, 20480 |
| `double_well_1d_h6` | `trailsmd_density_obs` | fv_full | 2 | 1.0e+07 | 2 / 2 | 2.00 | 15360 | 0, 15360 |
| `double_well_1d_h6` | `trailsmd_density_true` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 20480 | 0, 20480 |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.31e+06 | 0, 1.28e+06, 1.31e+06 |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | fv_full | 5 | 4.0e+07 | 3 / 3 | 3.00 | 3.85e+06 | 0, 3.74e+06, 3.85e+06 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs_fair` | density_check | 5 | 1.0e+06 | 3 / 3 | 3.00 | 78064 | 0, 55104, 78064 |
| `hidden_barrier_mb_control` | `least_counts` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.29e+05 | 0, 1.01e+05, 1.29e+05 |
| `hidden_barrier_mb_control` | `fps` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 2.48e+05 | 0, 2.11e+05, 2.48e+05 |
| `hidden_barrier_mb_control` | `plain_md` | density_check | 5 | 1.0e+07 | 1 / 3 | 1.80 | inf | 0, inf, inf |
| `hidden_barrier_mb_control` | `plain_md` | fv_full | 5 | 4.0e+07 | 3 / 3 | 3.00 | 1.67e+07 | 0, 1.67e+07, 1.67e+07 |
| `hidden_barrier_mb_control` | `fv_atlas_obs` | fv_full | 5 | 4.0e+07 | 3 / 3 | 2.80 | 2.04e+07 | 0, 2.04e+07, 1.86e+07 |
| `hidden_barrier_mb_control` | `fv_atlas_true` | fv_full | 5 | 4.0e+07 | 3 / 3 | 2.60 | 8.04e+06 | 0, 8.04e+06, 7.03e+06 |
| `hidden_barrier_mb_control` | `wtmetad_fv` | wtmetad_fv | 5 | 4.0e+07 | 3 / 3 | 3.00 | 1.57e+06 | 0, 1.57e+06, 1.07e+06 |
| `hidden_barrier_mb_control` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 4.0e+07 | 3 / 3 | 3.00 | 1.28e+06 | 0, 1.21e+06, 1.28e+06 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.01e+05 | 0, 73472, 1.01e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | fv_full | 2 | 4.0e+07 | 3 / 3 | 3.00 | 1.10e+05 | 0, 91840, 1.10e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.84e+05 | 0, 1.65e+05, 1.84e+05 |
| `muller_brown_hot` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 3.07e+05 | 0, 2.93e+05, 3.07e+05 |
| `muller_brown_hot` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 6.41e+05 | 0, 6.41e+05, 3.20e+05 |
| `muller_brown_hot` | `wtmetad_true_cvs_fair` | density_check | 5 | 5.0e+05 | 3 / 3 | 3.00 | 25120 | 0, 12560, 25120 |
| `muller_brown_hot` | `least_counts` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 64800 | 0, 43200, 64800 |
| `muller_brown_hot` | `fps` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 86400 | 0, 64800, 86400 |
| `muller_brown_hot` | `plain_md` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 2.23e+05 | 0, 2.09e+05, 2.23e+05 |
| `muller_brown_hot` | `plain_md` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 2.23e+05 | 0, 2.09e+05, 2.23e+05 |
| `muller_brown_hot` | `fv_atlas_obs` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 4.10e+05 | 0, 1.92e+05, 4.10e+05 |
| `muller_brown_hot` | `fv_atlas_true` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 1.32e+06 | 0, 1.32e+06, 1.28e+06 |
| `muller_brown_hot` | `wtmetad_fv` | wtmetad_fv | 5 | 6.0e+07 | 3 / 3 | 3.00 | 8.86e+05 | 0, 6.21e+05, 8.86e+05 |
| `muller_brown_hot` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 6.0e+07 | 3 / 3 | 3.00 | 8.93e+05 | 0, 8.87e+05, 8.93e+05 |
| `muller_brown_hot` | `trailsmd_density_obs` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 50400 | 0, 28800, 50400 |
| `muller_brown_hot` | `trailsmd_density_true` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 64800 | 0, 36000, 64800 |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 3 | 3.0e+07 | 6 / 6 | 6.00 | 1.06e+07 | 0, 1.06e+07, 1.02e+07, 1.68e+06, 5.28e+06, 4.40e+06 |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | fv_full | 5 | 1.0e+08 | 6 / 6 | 6.00 | 2.53e+07 | 0, 2.53e+07, 2.19e+07, 4.54e+06, 1.39e+07, 1.41e+07 |
| `hidden_barrier_mb` | `wtmetad_true_cvs_fair_2seg` | density_check | 3 | 6.0e+06 | 6 / 6 | 6.00 | 4.82e+05 | 0, 4.48e+05, 4.82e+05, 45952, 2.18e+05, 2.64e+05 |
| `hidden_barrier_mb` | `plain_md` | density_check | 3 | 3.0e+07 | 2 / 6 | 2.33 | inf | 0, inf, inf, 3.09e+06, inf, inf |
| `hidden_barrier_mb` | `plain_md` | fv_full | 5 | 1.0e+08 | 2 / 6 | 2.80 | inf | 0, inf, inf, 3.09e+06, inf, inf |
| `hidden_barrier_mb` | `fv_atlas_obs` | fv_full | 5 | 1.0e+08 | 2 / 6 | 2.60 | inf | 0, inf, inf, 2.58e+06, inf, inf |
| `hidden_barrier_mb` | `fv_atlas_true` | fv_full | 5 | 1.0e+08 | 6 / 6 | 5.60 | 5.23e+07 | 0, 5.23e+07, 5.19e+07, 1.18e+06, 2.85e+07, 2.86e+07 |
| `hidden_barrier_mb` | `wtmetad_fv` | wtmetad_fv | 5 | 1.0e+08 | 6 / 6 | 6.00 | 1.11e+07 | 0, 1.09e+07, 1.11e+07, 1.54e+06, 5.28e+06, 5.33e+06 |
| `hidden_barrier_mb` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 1.0e+08 | 6 / 6 | 6.00 | 1.22e+07 | 0, 1.22e+07, 1.02e+07, 1.54e+06, 5.04e+06, 4.41e+06 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | density_check | 3 | 3.0e+07 | 3 / 6 | 3.67 | inf | 0, 5.40e+05, 5.51e+05, inf, inf, inf |
| `hidden_barrier_mb` | `trailsmd_density_true` | density_check | 3 | 3.0e+07 | 6 / 6 | 6.00 | 6.20e+05 | 0, 6.20e+05, 6.09e+05, 1.61e+05, 4.48e+05, 4.82e+05 |
| `golf_course_6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | fv_full | 5 | 6.0e+07 | 1 / 4 | 0.60 | inf | inf, inf, inf, inf |
| `golf_course_6` | `plain_md` | fv_full | 5 | 6.0e+07 | 3 / 4 | 2.80 | inf | 1.43e+07, inf, 2.78e+07, 2.48e+07 |
| `golf_course_6` | `fv_atlas_obs` | fv_full | 5 | 6.0e+07 | 3 / 4 | 3.20 | 5.84e+07 | 3.14e+07, 5.84e+07, 2.88e+07, 2.20e+07 |
| `golf_course_6` | `fv_atlas_true` | fv_full | 5 | 6.0e+07 | 3 / 4 | 2.80 | 4.53e+07 | 2.13e+07, 3.84e+07, 2.99e+07, 4.53e+07 |
| `golf_course_6` | `wtmetad_fv` | wtmetad_fv | 5 | 6.0e+07 | 3 / 4 | 3.20 | 5.06e+07 | 3.58e+07, 5.06e+07, 1.98e+07, 4.87e+07 |
| `golf_course_6` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 6.0e+07 | 2 / 4 | 1.60 | inf | 2.01e+07, inf, inf, inf |
| `golf_course_6` | `trailsmd_density_obs` | density_check | 3 | 6.0e+07 | 0 / 4 | 0.33 | inf | inf, inf, inf, inf |

Budget sensitivity of the old baseline (KM median of the last basin to be found; the dependence on the budget is the defect) and the fair baseline:

| landscape | source | seeds | budget | max_hills (budget-scaled pace = budget/max_hills) | KM median first visit of last basin (INVALID as a time-to-find: scales with budget) | mean found |
|---|---|---|---|---|---|---|
| `hidden_barrier_mb_control` | phase0_baselines | 20 | 2.5e+06 | 300 | 5.14e+05 | 3.00 / 3 |
| `hidden_barrier_mb_control` | density_check | 5 | 1.0e+07 | 300 | 1.31e+06 | 3.00 / 3 |
| `hidden_barrier_mb_control` | fv_full | 5 | 4.0e+07 | 300 | 3.85e+06 | 3.00 / 3 |
| `hidden_barrier_mb` | phase0_baselines | 20 | 2.5e+06 | 300 | 2.21e+06 | 5.70 / 6 |
| `hidden_barrier_mb` | density_check | 3 | 3.0e+07 | 300 | 1.06e+07 | 6.00 / 6 |
| `hidden_barrier_mb` | fv_full | 5 | 1.0e+08 | 300 | 2.53e+07 | 6.00 / 6 |
| `double_well_1d_h6` | density_check | 5 | 1.0e+07 | 300 | 1.08e+05 | 2.00 / 2 |
| `double_well_1d_h6` | fv_full | 5 | 1.0e+07 | 300 | 1.08e+05 | 2.00 / 2 |
| `muller_brown_hot` | density_check | 5 | 5.0e+06 | 300 | 3.07e+05 | 3.00 / 3 |
| `muller_brown_hot` | fv_full | 5 | 6.0e+07 | 300 | 6.41e+05 | 3.00 / 3 |

| landscape | method | seeds | budget | max_hills (lifted) | KM median first visit of last basin | mean found | budget margin |
|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | `wtmetad_true_cvs_fair` | 5 | 3.0e+05 | 1e+09 | 6144 | 2.00 / 2 | budget / slowest-median = 49x |
| `muller_brown_hot` | `wtmetad_true_cvs_fair` | 5 | 5.0e+05 | 1e+09 | 25120 | 3.00 / 3 | budget / slowest-median = 20x |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs_fair` | 5 | 1.0e+06 | 1e+09 | 78064 | 3.00 / 3 | budget / slowest-median = 13x |
| `hidden_barrier_mb` | `wtmetad_true_cvs_fair_2seg` | 3 | 6.0e+06 | 1e+09 | 4.82e+05 | 6.00 / 6 | budget / slowest-median = 12x |

**Revised verdict.** Fair WTMetaD (true CVs) finds the last basin **1.3-3.3x faster** than the density spawner in every cell: DW h6 6.1e3 vs 2.05e4 (3.3x, both variants); MB hot 2.51e4 vs 5.04e4 / 6.48e4 (2.0x / 2.6x);
control 7.81e4 vs 1.01e5 / 1.84e5 (1.3x / 2.4x); hidden_barrier_mb (pace 2 x seg, 3 seeds) 4.82e5 vs 6.20e5 for the true-CV density variant (1.3x; the obs variant never finds all 6 basins). In per-seed terms the ranges overlap on control
and hidden_barrier_mb, so with 3-5 seeds the 1.3x cells are not resolved. The earlier "density 5-17x faster than WTMetaD" came from the budget-scaled baseline (last-basin medians 1.08e5 / 1.31e6 / 3.07e5 / 1.06e7 at budgets 1e7 / 1e7 / 5e6 / 3e7). The
other adaptive samplers, `least_counts` and `fps` on observed features, are in the same range as the density spawner (DW h6 2.56e4 / 3.58e4; MB hot 6.48e4 / 8.64e4; control 1.29e5 / 2.48e5 vs density 2.05e4 / 5.04e4-6.48e4 / 1.01e5-1.84e5), i.e. the density spawner
is not distinguishable from a plain least-counts spawner here. Plain MD is 3.4x (MB hot, density true) to 13x (DW h6) slower than the density spawner where it finds all basins at all.

What this supports: on the low-dimensional landscapes WTMetaD with a budget-independent pace, told the true CVs, discovers basins faster than the Trails-MD density spawner at the same number of steps
(the ordering of the old report is reversed); the density spawner is faster than plain MD where plain MD finds the basins at all. The advantage over plain MD (3.4x on MB hot with `density_true`,
up to 13x on DW h6; plain MD does not find all basins in 3/5 control runs and 3/3 hidden_barrier_mb runs) is not novel. The density spawner's remaining specific
property is that its **obs** variant needs no CVs: it works on observed features where the right CVs are visible, and fails (3/6 basins) when a slow coordinate is hidden. No claim vs WTMetaD survives.
(a) 6-D golf_course_6: no advantage over plain MD (our untested guess: the 3-component PCA histogram grid cannot localise 0.04-wide wells); (b) WTMetaD fair is untuned and so is the spawner; tuned versions,
OPES-explore or the Kolmogorov bias were not run; (c) discovery time is not FES or rates (4b).

**Wall time (new; claim 4).** `wall_run` from the run JSONs, shared machine:

| landscape | density variant | density median wall_run (s) | WTMetaD (budget-scaled, 300 hills) wall_run (s) | plain MD wall_run (s) | density / WTMetaD wall |
|---|---|---|---|---|---|
| `double_well_1d_h6` | `trailsmd_density_obs` | 325 | 31.5 | 2.8 | 10x |
| `double_well_1d_h6` | `trailsmd_density_true` | 189 | 31.5 | 2.8 | 6x |
| `muller_brown_hot` | `trailsmd_density_obs` | 83 | 67.5 | 13.3 | 1x |
| `muller_brown_hot` | `trailsmd_density_true` | 105 | 67.5 | 13.3 | 2x |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | 254 | 149.0 | 22.1 | 2x |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | 423 | 149.0 | 22.1 | 3x |

| landscape | method | seeds | budget | median wall_run (s) | s per 1e6 budget steps |
|---|---|---|---|---|---|
| `double_well_1d_h6` | `trailsmd_density_obs` | 5 | 1e+07 | 324.9 | 32.49 |
| `double_well_1d_h6` | `trailsmd_density_true` | 5 | 1e+07 | 189.0 | 18.90 |
| `double_well_1d_h6` | `wtmetad_true_cvs_fair` | 5 | 3e+05 | 1.4 | 4.70 |
| `double_well_1d_h6` | `least_counts` | 5 | 1e+07 | 7.3 | 0.73 |
| `double_well_1d_h6` | `fps` | 5 | 1e+07 | 13.0 | 1.30 |
| `double_well_1d_h6` | `plain_md` | 5 | 1e+07 | 2.8 | 0.28 |
| `double_well_1d_h6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 1e+07 | 31.5 | 3.15 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | 5 | 1e+07 | 253.9 | 25.39 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | 5 | 1e+07 | 422.8 | 42.28 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs_fair` | 5 | 1e+06 | 66.4 | 66.40 |
| `hidden_barrier_mb_control` | `least_counts` | 5 | 1e+07 | 19.4 | 1.94 |
| `hidden_barrier_mb_control` | `fps` | 5 | 1e+07 | 19.5 | 1.95 |
| `hidden_barrier_mb_control` | `plain_md` | 5 | 1e+07 | 22.1 | 2.21 |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 1e+07 | 149.0 | 14.90 |
| `muller_brown_hot` | `trailsmd_density_obs` | 5 | 5e+06 | 82.9 | 16.59 |
| `muller_brown_hot` | `trailsmd_density_true` | 5 | 5e+06 | 105.2 | 21.04 |
| `muller_brown_hot` | `wtmetad_true_cvs_fair` | 5 | 5e+05 | 17.4 | 34.82 |
| `muller_brown_hot` | `least_counts` | 5 | 5e+06 | 8.7 | 1.74 |
| `muller_brown_hot` | `fps` | 5 | 5e+06 | 8.9 | 1.78 |
| `muller_brown_hot` | `plain_md` | 5 | 5e+06 | 13.3 | 2.66 |
| `muller_brown_hot` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 5e+06 | 67.5 | 13.49 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | 3 | 3e+07 | 1372.0 | 45.73 |
| `hidden_barrier_mb` | `trailsmd_density_true` | 3 | 3e+07 | 586.9 | 19.56 |
| `hidden_barrier_mb` | `wtmetad_true_cvs_fair_2seg` | 3 | 6e+06 | 856.2 | 142.70 |
| `hidden_barrier_mb` | `plain_md` | 3 | 3e+07 | 68.2 | 2.27 |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 3 | 3e+07 | 274.0 | 9.13 |
| `golf_course_6` | `trailsmd_density_obs` | 3 | 6e+07 | 2305.8 | 38.43 |
| `golf_course_6` | `plain_md` | 5 | 6e+07 | 79.8 | 1.33 |
| `golf_course_6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 6e+07 | 441.6 | 7.36 |

The density spawner pays per-round histogram/selection cost: at 1e7 steps on DW h6 it needs 189-325 s against 2.8 s for plain MD (about 67-115x) and 31.5 s for the budget-scaled WTMetaD (6-10x);
fair WTMetaD needs 1.4 s for its 3e5-step run (hill cost grows quadratically with hills, so this does not extrapolate linearly to 1e7). The review's figure of "70-100x slower than WTMetaD on DW at 1e7" matches the
density-vs-**plain-MD** ratio, not the ratio to the stored WTMetaD run (6-10x); we did not run fair WTMetaD at 1e7 (the cost scales with the square of the number of hills). Either way the density spawner is **not** cheaper in compute.

**Are the density-found basins genuine?** Labels are the true latent basins (`land.basin_of` on latent coordinates), so a found basin is a true basin by construction, not an artefact of the
observation map. Extra check (`benchmarks/toy/density_distinctness.py`, one re-run per landscape, bit-identical to the benchmark run: same first-visit steps): in `hidden_barrier_mb_control` (density obs, seed 0) each found
basin holds 2.3e3-7.0e3 scored frames from as many distinct segments, 6.5-20 % of the budget, lowest sampled energy within 0.01 kT of the true minimum, and a frame within 0.014 (latent units)
of the true minimum; the same in `hidden_barrier_mb` for the 3 basins found (7.8e3-1.4e4 frames, 9-17 % of the budget), while basins 3-5 (same (x, y), other z) are never visited by the obs variant.
So the obs variant finds real, well-populated basins but **cannot distinguish basins that differ only in a coordinate it does not observe**; the "other basins" it finds on `hidden_barrier_mb_control` are the true
MB basins, since there z is irrelevant. Not done: the check was run on 2 runs only; dwell time per visit could not be resolved (scored frames are thinned), and the 1-D/2-D landscapes were not re-run.

| landscape | run | true basin label | first visit (step) | scored frames in basin | distinct segments visiting | budget share | lowest V - V_min in basin (kT) | closest approach to true minimum (latent units) |
|---|---|---|---|---|---|---|---|---|
| `hidden_barrier_mb_control` | `trailsmd_density_obs` s0 | 0 | 0.00e+00 | 6953 | 6882 | 0.197 | 0.00 | 0.000 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` s0 | 1 | 1.01e+05 | 2294 | 2272 | 0.065 | 0.00 | 0.010 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` s0 | 2 | 1.19e+05 | 5832 | 5817 | 0.167 | 0.01 | 0.014 |
| `hidden_barrier_mb` | `trailsmd_density_obs` s0 | 0 | 0.00e+00 | 14172 | 14096 | 0.169 | 0.00 | 0.000 |
| `hidden_barrier_mb` | `trailsmd_density_obs` s0 | 1 | 6.09e+05 | 7788 | 7773 | 0.093 | 0.00 | 0.010 |
| `hidden_barrier_mb` | `trailsmd_density_obs` s0 | 2 | 6.20e+05 | 13063 | 13046 | 0.156 | 0.00 | 0.007 |
| `hidden_barrier_mb` | `trailsmd_density_obs` s0 | 3 | not found | 0 | 0 | 0 | - | - |
| `hidden_barrier_mb` | `trailsmd_density_obs` s0 | 4 | not found | 0 | 0 | 0 | - | - |
| `hidden_barrier_mb` | `trailsmd_density_obs` s0 | 5 | not found | 0 | 0 | 0 | - | - |


Phase-0 discovery (earlier small-budget runs, 10-20 seeds): median basins found at budget (appendix table `phase0`).

### 4b. Reweighting / FES quality from Trails-MD frames

Post-hoc reweighting of the frames in true-CV space: RiteWeight weights for the unbiased methods, final-bias weights for WTMetaD, then crude MSM
(k-means microstates, lag 1 frame, spectral lumping). Run `trailsmd_true_cv` (10-20 seeds, phase-0 budgets). FES RMSE only for d <= 3.

![reweighting](figures/fig4b_reweighting.png)

| landscape | method | seeds | basins found | weights | FES RMSE (kT) | popTV frames | macro recovered | macro spurious | ESS frac |
|---|---|---|---|---|---|---|---|---|---|
| `muller_brown` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 3 / 3 | wtmetad_final_bias | 0.543 [0.493, 0.565] | 0.023 [0.011, 0.037] | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.049 [0.044, 0.056] |
| `muller_brown` | `trailsmd_density_true` | 20 | 3 / 3 | riteweight | 2.338 [1.979, 2.924] | 0.030 [0.020, 0.078] | 3.000 [3.000, 3.000] | 1.500 [1.000, 2.000] | 0.100 [0.089, 0.114] |
| `muller_brown` | `trailsmd_fps_true` | 20 | 3 / 3 | riteweight | 2.217 [1.890, 2.858] | 0.020 [0.016, 0.033] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.250] | 0.140 [0.135, 0.154] |
| `muller_brown` | `trailsmd_density_obs` | 20 | 3 / 3 | riteweight | 2.269 [1.988, 2.848] | 0.027 [0.018, 0.060] | 3.000 [3.000, 3.000] | 1.500 [1.000, 2.000] | 0.102 [0.090, 0.107] |
| `muller_brown` | `plain_md` | 20 | 1 / 3 | riteweight | 0.618 [0.562, 0.748] | 0.024 [0.024, 0.025] | 1.000 [1.000, 1.000] | 1.000 [0.000, 3.250] | 0.959 [0.944, 0.963] |
| `muller_brown` | `least_counts` | 20 | 3 / 3 | riteweight | 2.306 [1.902, 2.758] | 0.024 [0.016, 0.031] | 3.000 [3.000, 3.000] | 1.000 [1.000, 2.000] | 0.119 [0.113, 0.129] |
| `wolfe_quapp` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 3 / 3 | wtmetad_final_bias | 0.419 [0.398, 0.462] | 0.265 [0.196, 0.324] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.250] | 0.125 [0.101, 0.154] |
| `wolfe_quapp` | `trailsmd_density_true` | 20 | 3 / 3 | riteweight | 0.568 [0.528, 0.614] | 0.172 [0.103, 0.233] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.217 [0.175, 0.269] |
| `wolfe_quapp` | `trailsmd_fps_true` | 20 | 3 / 3 | riteweight | 0.523 [0.506, 0.540] | 0.121 [0.082, 0.181] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.244 [0.223, 0.271] |
| `wolfe_quapp` | `trailsmd_density_obs` | 20 | 3 / 3 | riteweight | 0.555 [0.525, 0.619] | 0.149 [0.095, 0.190] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.223 [0.179, 0.247] |
| `wolfe_quapp` | `plain_md` | 20 | 1 / 3 | riteweight | 0.606 [0.464, 1.112] | 0.325 [0.325, 0.328] | 1.000 [1.000, 2.000] | 4.000 [1.000, 6.250] | 0.912 [0.009, 0.956] |
| `wolfe_quapp` | `least_counts` | 20 | 3 / 3 | riteweight | 0.469 [0.438, 0.575] | 0.147 [0.061, 0.225] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.229 [0.190, 0.238] |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 6 / 6 | wtmetad_final_bias | 2.120 [1.274, 2.534] | 0.203 [0.129, 0.236] | 6.000 [4.500, 6.000] | 0.000 [0.000, 0.000] | 0.072 [0.058, 0.079] |
| `hidden_barrier_mb` | `trailsmd_density_true` | 10 | 6 / 6 | riteweight | 2.248 [1.874, 2.780] | 0.167 [0.131, 0.191] | 6.000 [6.000, 6.000] | 6.000 [3.250, 6.000] | 0.114 [0.088, 0.137] |
| `hidden_barrier_mb` | `trailsmd_fps_true` | 10 | 6 / 6 | riteweight | 1.965 [1.417, 2.277] | 0.230 [0.179, 0.301] | 6.000 [6.000, 6.000] | 5.500 [2.250, 7.750] | 0.114 [0.066, 0.162] |
| `hidden_barrier_mb` | `trailsmd_density_obs` | 10 | 3 / 6 | riteweight | 1.774 [1.311, 2.374] | 0.606 [0.606, 0.618] | 3.000 [3.000, 3.000] | 2.000 [1.000, 2.750] | 0.189 [0.145, 0.213] |
| `hidden_barrier_mb` | `plain_md` | 10 | 2 / 6 | riteweight | 1.008 [0.860, 2.733] | 0.484 [0.271, 0.621] | 1.000 [1.000, 2.000] | 0.000 [0.000, 1.000] | 0.518 [0.014, 0.954] |
| `hidden_barrier_mb` | `least_counts` | 10 | 3 / 6 | riteweight | 1.500 [1.268, 2.151] | 0.606 [0.606, 0.624] | 3.000 [3.000, 3.000] | 2.000 [1.250, 2.750] | 0.170 [0.155, 0.192] |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 3 / 3 | wtmetad_final_bias | 0.892 [0.862, 0.929] | 0.026 [0.020, 0.031] | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.750] | 0.070 [0.056, 0.076] |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | 10 | 3 / 3 | riteweight | 1.926 [1.446, 2.422] | 0.024 [0.016, 0.029] | 3.000 [3.000, 3.000] | 4.000 [3.000, 6.000] | 0.105 [0.097, 0.114] |
| `hidden_barrier_mb_control` | `trailsmd_fps_true` | 10 | 3 / 3 | riteweight | 1.624 [1.422, 1.952] | 0.022 [0.020, 0.049] | 3.000 [3.000, 3.000] | 6.000 [3.750, 8.750] | 0.097 [0.093, 0.098] |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | 10 | 3 / 3 | riteweight | 1.875 [1.630, 2.448] | 0.022 [0.016, 0.047] | 3.000 [3.000, 3.000] | 3.000 [1.250, 6.000] | 0.092 [0.083, 0.125] |
| `hidden_barrier_mb_control` | `plain_md` | 10 | 1 / 3 | riteweight | 0.987 [0.961, 1.060] | 0.022 [0.022, 0.024] | 1.000 [1.000, 1.000] | 1.000 [0.250, 2.500] | 0.941 [0.940, 0.945] |
| `hidden_barrier_mb_control` | `least_counts` | 10 | 3 / 3 | riteweight | 2.583 [2.121, 3.023] | 0.096 [0.026, 0.225] | 3.000 [3.000, 3.000] | 4.500 [2.000, 9.000] | 0.132 [0.019, 0.159] |
| `mechanism_switch` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 3 / 3 | wtmetad_final_bias | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.032 [0.022, 0.048] |
| `mechanism_switch` | `trailsmd_density_true` | 10 | 3 / 3 | riteweight | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.290 [0.253, 0.326] |
| `mechanism_switch` | `trailsmd_fps_true` | 10 | 3 / 3 | riteweight | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.311 [0.260, 0.329] |
| `mechanism_switch` | `trailsmd_density_obs` | 10 | 3 / 3 | riteweight | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.312 [0.255, 0.386] |
| `mechanism_switch` | `plain_md` | 10 | 1 / 3 | riteweight | - | - | 1.000 [1.000, 1.750] | 0.000 [0.000, 0.000] | 0.944 [0.412, 0.947] |
| `mechanism_switch` | `least_counts` | 10 | 2 / 3 | riteweight | - | - | 2.000 [2.000, 2.750] | 0.000 [0.000, 0.000] | 0.101 [0.040, 0.610] |
| `many_basin` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 19 / 21 | wtmetad_final_bias | - | - | 4.000 [3.000, 4.000] | 25.000 [20.250, 32.000] | 0.034 [0.023, 0.044] |
| `many_basin` | `trailsmd_density_true` | 10 | 21 / 21 | riteweight | - | - | 0.000 [0.000, 0.000] | 27.000 [20.250, 35.500] | 0.017 [0.011, 0.025] |
| `many_basin` | `trailsmd_fps_true` | 10 | 20 / 21 | riteweight | - | - | 0.000 [0.000, 0.000] | 33.500 [30.500, 36.750] | 0.010 [0.006, 0.015] |
| `many_basin` | `trailsmd_density_obs` | 10 | 21 / 21 | riteweight | - | - | 0.000 [0.000, 0.000] | 11.000 [10.250, 23.250] | 0.015 [0.012, 0.016] |
| `many_basin` | `plain_md` | 10 | 15 / 21 | riteweight | - | - | 1.000 [0.000, 1.000] | 28.000 [26.250, 33.500] | 0.051 [0.002, 0.077] |
| `many_basin` | `least_counts` | 10 | 18 / 21 | riteweight | - | - | 0.000 [0.000, 0.750] | 30.500 [26.500, 34.500] | 0.009 [0.007, 0.024] |
| `embedded_switches` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 14 / 32 | wtmetad_final_bias | - | 0.820 [0.776, 0.832] | 13.500 [12.000, 15.000] | 0.000 [0.000, 0.000] | 0.090 [0.079, 0.107] |
| `embedded_switches` | `trailsmd_density_true` | 20 | 15 / 32 | riteweight | - | 0.877 [0.804, 0.913] | 14.000 [12.750, 16.250] | 0.000 [0.000, 0.000] | 0.047 [0.022, 0.086] |
| `embedded_switches` | `trailsmd_fps_true` | 20 | 19 / 32 | riteweight | - | 0.889 [0.860, 0.924] | 19.000 [16.750, 20.250] | 0.000 [0.000, 1.000] | 0.003 [0.001, 0.013] |
| `embedded_switches` | `trailsmd_density_obs` | 20 | 5 / 32 | riteweight | - | 0.914 [0.875, 0.937] | 4.000 [4.000, 5.000] | 0.000 [0.000, 0.250] | 0.002 [0.000, 0.005] |
| `embedded_switches` | `plain_md` | 20 | 6 / 32 | riteweight | - | 0.937 [0.906, 0.969] | 5.000 [4.000, 6.000] | 0.000 [0.000, 1.000] | 0.023 [0.008, 0.041] |
| `embedded_switches` | `least_counts` | 20 | 6 / 32 | riteweight | - | 0.875 [0.859, 0.909] | 4.000 [4.000, 5.250] | 0.000 [0.000, 0.000] | 0.010 [0.002, 0.054] |

RiteWeight fix effect (before: `trailsmd_true_cv`, after: `trailsmd_true_cv_rwfix`; produced by `benchmarks/toy/compare_rwfix.py`):

| landscape | method | metric | before | after |
|---|---|---|---|---|
| muller_brown | trailsmd_density_true | FES RMSE | 2.216 [1.910,2.526] | 2.219 [1.851,2.538] |
| muller_brown | trailsmd_density_true | popTV | 0.024 [0.020,0.056] | 0.024 [0.019,0.054] |
| muller_brown | trailsmd_density_true | ESS | 0.099 [0.090,0.108] | 0.098 [0.090,0.107] |
| muller_brown | trailsmd_fps_true | FES RMSE | 2.152 [1.628,2.683] | 2.145 [1.632,2.677] |
| muller_brown | trailsmd_fps_true | popTV | 0.021 [0.018,0.033] | 0.022 [0.018,0.033] |
| muller_brown | trailsmd_fps_true | ESS | 0.141 [0.135,0.156] | 0.141 [0.135,0.156] |
| muller_brown | wtmetad_true_cvs | FES RMSE | 0.525 [0.496,0.549] | 0.525 [0.496,0.549] |
| muller_brown | wtmetad_true_cvs | popTV | 0.020 [0.011,0.037] | 0.020 [0.011,0.037] |
| muller_brown | wtmetad_true_cvs | ESS | 0.051 [0.046,0.057] | 0.051 [0.046,0.057] |
| wolfe_quapp | trailsmd_density_true | FES RMSE | 0.541 [0.519,0.559] | 0.539 [0.519,0.558] |
| wolfe_quapp | trailsmd_density_true | popTV | 0.181 [0.133,0.218] | 0.182 [0.125,0.236] |
| wolfe_quapp | trailsmd_density_true | ESS | 0.202 [0.177,0.249] | 0.204 [0.177,0.248] |
| wolfe_quapp | trailsmd_fps_true | FES RMSE | 0.509 [0.474,0.523] | 0.514 [0.475,0.534] |
| wolfe_quapp | trailsmd_fps_true | popTV | 0.113 [0.062,0.166] | 0.115 [0.064,0.169] |
| wolfe_quapp | trailsmd_fps_true | ESS | 0.262 [0.232,0.272] | 0.260 [0.230,0.272] |
| wolfe_quapp | wtmetad_true_cvs | FES RMSE | 0.403 [0.397,0.439] | 0.403 [0.397,0.439] |
| wolfe_quapp | wtmetad_true_cvs | popTV | 0.257 [0.210,0.299] | 0.257 [0.210,0.299] |
| wolfe_quapp | wtmetad_true_cvs | ESS | 0.131 [0.111,0.160] | 0.131 [0.111,0.160] |
| hidden_barrier_mb | trailsmd_density_true | FES RMSE | 2.248 [1.874,2.780] | 2.253 [1.761,2.776] |
| hidden_barrier_mb | trailsmd_density_true | popTV | 0.167 [0.131,0.191] | 0.164 [0.132,0.189] |
| hidden_barrier_mb | trailsmd_density_true | ESS | 0.114 [0.088,0.137] | 0.113 [0.088,0.137] |
| hidden_barrier_mb | trailsmd_fps_true | FES RMSE | 1.965 [1.417,2.277] | 1.956 [1.418,2.244] |
| hidden_barrier_mb | trailsmd_fps_true | popTV | 0.230 [0.179,0.301] | 0.227 [0.172,0.290] |
| hidden_barrier_mb | trailsmd_fps_true | ESS | 0.114 [0.066,0.162] | 0.114 [0.064,0.161] |
| hidden_barrier_mb | wtmetad_true_cvs | FES RMSE | 2.120 [1.274,2.534] | 2.120 [1.274,2.534] |
| hidden_barrier_mb | wtmetad_true_cvs | popTV | 0.203 [0.129,0.236] | 0.203 [0.129,0.236] |
| hidden_barrier_mb | wtmetad_true_cvs | ESS | 0.072 [0.058,0.079] | 0.072 [0.058,0.079] |

Discussion: reweighted WTMetaD gives a much better FES (about 0.5 kT RMSE vs about 2.2 kT for spawner frames on `muller_brown`, see table), as expected since its bias
is exactly reweightable; spawner frames are non-equilibrium and RiteWeight with a crude MSM does not recover a Boltzmann FES (ESS fractions around 0.1). The
RiteWeight fix changes nothing measurable in this toy test (differences are within IQR). Populations (popTV) are comparable on the easy landscapes. This is a
negative result for "Trails-MD frames give a good FES"; it is not a paper claim.

### 4c. FV rates vs exact

Exact rates: TPT rate matrix K of the grid generator (kinetic cores). Left: oracle **plain-MD** per-edge MLE (core lumping, events n >= 5, exact Poisson 95 % CI)
vs exact. Right: per-run median |log10(k_hat/k_exact)| for FV atlas, plain-MD oracle and combos. The existing JSONs hold only this per-run score for FV, not per-edge
estimates, so a per-edge FV parity plot with CIs is **not** possible from them. Since this revision `fv_scores` stores `fv_edge_table` (every exact edge with
status `estimated` / `low_count` / `no_estimate`) and `no_rate_estimate` in each new FV run JSON (unit-tested); the stored runs have not been re-run.
A run that produced no rate estimate (no edge with >= 5 events) is a **failure**, not missing data: the `rates` table counts them and reports the median with
them as +inf.

![rates](figures/fig4c_rates_parity.png)

| landscape | method | runs scored / runs | runs with NO rate estimate (counted as failures) | median per-run |log10 err| (scored runs) | median counting no-estimate runs as +inf | mean coverage95 (scored runs) | runs with coverage >= 0.9 / scored |
|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | `plain_md` | 5 / 5 | 0 | 0.057 | 0.057 | 1.00 | 5/5 |
| `double_well_1d_h6` | `fv_atlas_obs` | 5 / 5 | 0 | 0.070 | 0.070 | 1.00 | 5/5 |
| `double_well_1d_h6` | `fv_atlas_true` | 5 / 5 | 0 | 0.050 | 0.050 | 1.00 | 5/5 |
| `muller_brown_hot` | `plain_md` | 5 / 5 | 0 | 0.045 | 0.045 | 0.90 | 4/5 |
| `muller_brown_hot` | `fv_atlas_obs` | 5 / 5 | 0 | 0.052 | 0.052 | 0.90 | 4/5 |
| `muller_brown_hot` | `fv_atlas_true` | 5 / 5 | 0 | 0.050 | 0.050 | 0.90 | 4/5 |
| `muller_brown_hot` | `wtmetad_fv` | 5 / 5 | 0 | 0.058 | 0.058 | 0.80 | 3/5 |
| `muller_brown_hot` | `wtmetad_fv_obs` | 5 / 5 | 0 | 0.024 | 0.024 | 0.90 | 4/5 |
| `hidden_barrier_mb_control` | `plain_md` | 2 / 5 | 3 | 0.214 | inf | 0.75 | 1/2 |
| `hidden_barrier_mb_control` | `fv_atlas_obs` | 1 / 5 | 4 | 0.271 | inf | 1.00 | 1/1 |
| `hidden_barrier_mb_control` | `fv_atlas_true` | 2 / 5 | 3 | 0.123 | inf | 1.00 | 2/2 |
| `hidden_barrier_mb_control` | `wtmetad_fv` | 1 / 5 | 4 | 0.214 | inf | 1.00 | 1/1 |
| `hidden_barrier_mb_control` | `wtmetad_fv_obs` | 3 / 5 | 2 | 0.177 | 0.214 | 1.00 | 3/3 |
| `hidden_barrier_mb` | `plain_md` | 5 / 5 | 0 | 0.091 | 0.091 | 0.90 | 4/5 |
| `hidden_barrier_mb` | `fv_atlas_true` | 5 / 5 | 0 | 0.141 | 0.141 | 1.00 | 5/5 |
| `hidden_barrier_mb` | `wtmetad_fv` | 5 / 5 | 0 | 0.109 | 0.109 | 1.00 | 5/5 |
| `mechanism_switch` | `plain_md` | 1 / 5 | 4 | 0.340 | inf | 1.00 | 1/1 |
| `mechanism_switch` | `fv_atlas_obs` | 1 / 1 | 0 | 0.025 | 0.025 | 1.00 | 1/1 |
| `mechanism_switch` | `fv_atlas_true` | 1 / 5 | 4 | 0.221 | inf | 1.00 | 1/1 |
| `mechanism_switch` | `wtmetad_fv` | 1 / 5 | 4 | 0.231 | inf | 1.00 | 1/1 |
| `mechanism_switch` | `wtmetad_fv_obs` | 1 / 5 | 4 | 0.385 | inf | 0.50 | 0/1 |
| `embedded_switches` | `plain_md` | 4 / 4 | 0 | 0.440 | 0.440 | 0.16 | 0/4 |
| `embedded_switches` | `fv_atlas_true` | 4 / 4 | 0 | 0.118 | 0.118 | 0.90 | 2/4 |

Plain-MD oracle parity, coverage of the exact rate by the Poisson CI, per landscape:

| landscape | edge-seeds (n>=5) | exact k inside Poisson 95% CI | coverage, Clopper-Pearson 95% CI | median log10(k_hat/k_exact) | plain-MD transitions per run (min-max; not a rare-event regime if >> 10) |
|---|---|---|---|---|---|
| `double_well_1d_h6` | 10 | 10/10 | [0.69, 1.00] | +0.001 | 44-69 |
| `muller_brown_hot` | 10 | 9/10 | [0.55, 1.00] | +0.041 | 160-215 |
| `hidden_barrier_mb_control` | 4 | 3/4 | [0.19, 0.99] | +0.217 | 1-14 |
| `hidden_barrier_mb` | 9 | 8/9 | [0.52, 1.00] | +0.036 | 31-42 |
| `embedded_switches` | 255 | 47/255 | [0.14, 0.24] | +0.427 | 4133-4334 |
| `mechanism_switch` | 1 | 1/1 | [0.03, 1.00] | +0.340 | 1-10 |

Coverage caveat: coverage fractions are small-sample proportions; the Clopper-Pearson 95 % interval is given next to each (e.g. 9/10 covered has CP interval
[0.55, 1.00]), so "coverage 0.9-1.0" is compatible with true coverage near 0.55. The plain-MD oracle is **not** in a rare-event regime here: it sees many
transitions per run (last column), so it is an accuracy ceiling at equal steps rather than a hard competitor for a rare-event method.

Discussion: on the landscapes where plain MD sees many events (DW h6, muller_brown_hot) FV and plain-MD oracle rates have the same accuracy
(median error about 0.05 dex, coverage 0.9-1.0, with the CP caveat above); FV adds the exit-rate machinery but no accuracy gain over a long plain-MD run **at equal total steps**
(FV's benefit would be wall-clock parallelism, which these step-counted tables cannot show). Error exceeds the 0.15 dex gate on `hidden_barrier_mb_control`
(FV obs 0.27, FV true 0.12, plain MD 0.21) and `mechanism_switch` (FV true 0.22), **and those medians are over the few runs that produced any estimate**: on `hidden_barrier_mb_control` only 1/5 (FV obs), 2/5 (FV true, plain MD) runs have a rate estimate and on `mechanism_switch` 1/5 (FV true, plain MD); the other runs are failures (column "runs with NO rate estimate"; with them counted as +inf the median is inf). On `embedded_switches` the plain-MD oracle's Poisson interval covers the exact rate for only 47/255 edge-seeds. The plain-MD oracle is biased on `embedded_switches` (about +0.43 dex median log10(k_hat/k_exact), table above); the explanation we had
(lumped cores are not exact there) is a **hypothesis that was not tested**, so the discrepancy is **unresolved** (it could equally be a truth or labelling issue) and that
row is not a clean accuracy reference.

### 4d. Certification calibration

![cert](figures/fig4d_certification.png)

| landscape | method | runs | budget | certified | false cert | median log10(p_claim/p_true), p_true>1e-9 | median steps to certify (certified runs) |
|---|---|---|---|---|---|---|---|
| `muller_brown_hot` | `fv_atlas_obs` | 5 | 6e+07 | 5/5 | 0/5 | - (n=0) | 4.00e+07 |
| `muller_brown_hot` | `fv_atlas_true` | 5 | 6e+07 | 5/5 | 0/5 | - (n=0) | 4.00e+07 |
| `muller_brown_hot` | `wtmetad_fv` | 5 | 6e+07 | 4/5 | 0/5 | - (n=0) | 5.61e+07 |
| `muller_brown_hot` | `wtmetad_fv_obs` | 5 | 6e+07 | 2/5 | 0/5 | - (n=0) | 5.49e+07 |
| `hidden_barrier_mb` | `fv_atlas_obs` | 5 | 1e+08 | 0/5 | 0/5 | -0.97 (n=5) | - |
| `hidden_barrier_mb` | `fv_atlas_true` | 5 | 1e+08 | 0/5 | 0/5 | +0.62 (n=1) | - |
| `hidden_barrier_mb` | `wtmetad_fv` | 5 | 1e+08 | 0/5 | 0/5 | - (n=0) | - |
| `hidden_barrier_mb` | `wtmetad_fv_obs` | 5 | 1e+08 | 0/5 | 0/5 | -0.83 (n=5) | - |
| `hidden_barrier_mb_control` | `fv_atlas_obs` | 5 | 4e+07 | 0/5 | 0/5 | +0.04 (n=4) | - |
| `hidden_barrier_mb_control` | `fv_atlas_true` | 5 | 4e+07 | 0/5 | 0/5 | +0.11 (n=1) | - |
| `hidden_barrier_mb_control` | `wtmetad_fv` | 5 | 4e+07 | 0/5 | 0/5 | - (n=0) | - |
| `hidden_barrier_mb_control` | `wtmetad_fv_obs` | 5 | 4e+07 | 0/5 | 0/5 | - (n=0) | - |
| `double_well_1d_h6` | `fv_atlas_obs` | 5 | 1e+07 | 0/5 | 0/5 | - (n=0) | - |
| `double_well_1d_h6` | `fv_atlas_true` | 5 | 1e+07 | 0/5 | 0/5 | - (n=0) | - |
| `golf_course_6` | `fv_atlas_obs` | 5 | 6e+07 | 0/5 | 0/5 | - (n=0) | - |
| `golf_course_6` | `fv_atlas_true` | 5 | 6e+07 | 0/5 | 0/5 | - (n=0) | - |
| `golf_course_6` | `wtmetad_fv` | 5 | 6e+07 | 0/5 | 0/5 | - (n=0) | - |
| `golf_course_6` | `wtmetad_fv_obs` | 5 | 6e+07 | 0/5 | 0/5 | - (n=0) | - |
| `mechanism_switch` | `fv_atlas_obs` | 1 | 4e+08 | 0/1 | 0/1 | - (n=0) | - |
| `mechanism_switch` | `fv_atlas_true` | 5 | 1e+08 | 0/5 | 0/5 | +0.88 (n=4) | - |
| `mechanism_switch` | `wtmetad_fv` | 5 | 1e+08 | 0/5 | 0/5 | - (n=0) | - |
| `mechanism_switch` | `wtmetad_fv_obs` | 5 | 1e+08 | 0/5 | 0/5 | - (n=0) | - |
| `many_basin` | `fv_atlas_obs` | 1 | 6e+07 | 0/1 | 0/1 | - (n=0) | - |
| `many_basin` | `fv_atlas_true` | 2 | 6e+07 | 0/2 | 0/2 | - (n=0) | - |
| `embedded_switches` | `fv_atlas_true` | 4 | 1e+08 | 0/4 | 0/4 | +0.18 (n=4) | - |

Discussion: only `muller_brown_hot` certifies (FV obs/true 5/5 at median 4.0e7 steps; combos 4/5 and 2/5 at 5.6e7 and 5.5e7), and there p_true is floored at
1e-12 so the calibration statistic p_claim/p_true is uninformative (p_claim near 0.05, true escape probability negligible: conservative but we cannot say how
conservative). On the landscapes where p_true is not floored the claim is not always conservative: `fv_atlas_obs` on `hidden_barrier_mb` is optimistic by
~10x (log10 ratio -0.97, 5/5 runs) and the combination with observed features does not repair that (-0.83). There are 0 false certificates among the 50 distinct evaluable runs (gate E, 4e), but that count is uninformative: every certified run
had a **complete** atlas (all kinetic basins found), so a false certificate (certifying an incomplete atlas) was impossible in those runs; the incomplete-atlas
runs are the informative ones and there the obs variant is optimistic (see 4e). Certification is **not validated** beyond `muller_brown_hot`.

### 4e. Gates

| gate | criterion (spec section 6) | measured | verdict | evidence |
|---|---|---|---|---|
| A1 | FV lambda within 15% of exact Dirichlet lambda1 (DW, two Omega); Del Moral vs kill estimators within 5% | unit tests only, no result JSON (numbers: table gates_unit below) | unit tests pass (commit 99a8a99; 1 seed each) | git log 99a8a99 |
| A2 | committed k on DW h=5 within 30% of exact basin_rates | unit test only, no result JSON (numbers: table gates_unit below) | unit test passes (commit e52ed76; 1 seed) | git log e52ed76 |
| B | muller_brown_hot, 3 seeds @6e7: all basins, |log10 err| <= 0.15, coverage >= 0.7, certified, invariance | found [3, 3, 3]/3; err median 0.020 (max 0.072); coverage 1.00; certified 3/3; c_omega invariance PASS (min 0.83) | PASS | fv_gateB_6e7, fv_invariance_quick |
| C | hidden_barrier_mb flagged in >= 70% seeds, control <= 10% | nonstationary flag, hidden_barrier_mb: obs 0/5, true 1/5; control: obs 0/5, true 0/5 | FAIL (hidden-coordinate claim dropped) | fv_full |
| E | false-cert <= 10% pooled; median log10(p_claim/p_true) >= 0 | 0/50 false certs over 50 DISTINCT runs (after removing byte-identical copies: 80 raw rows in fv_full+wtmetad_fv, 30 duplicates dropped; the earlier 0/50 was already deduplicated). 10 runs certified, all on ['muller_brown_hot']; ALL certified runs had complete atlases (True), so a false certificate was impossible by construction. Informative subset (incomplete atlases with p_true > 1e-9): 19 runs, 6 optimistic, median log10(p_claim/p_true) +0.05; obs variant (n=9) -0.94. Pooled (n=19) +0.05; obs only (n=9) -0.94 | formally passes, but fails on the informative subset (incomplete atlases: obs variant -0.97 dex, 10x optimistic in 5/5 on hidden_barrier_mb) | fv_full, wtmetad_fv |
| D | OpenMM FV rate within 2 sigma of toy, D within 5% | unit test only (slow-marked); no FV-on-OpenMM benchmark in results/ | FAILS when re-run on 2026-12-11 (lambda_OpenMM -22.6 % from exact vs 20 % tolerance; see gates_unit) | git log 8ae9af2 |

**Gate E, corrected.** Distinct runs: `wtmetad_fv/runs` contains 80 byte-identical copies of `fv_full` runs (126 vs 151 files, 80 shared names, all 80 identical).
`make_figures.py` already deduplicated by (landscape, method, seed, budget), so the pooled count is 50 distinct runs, not more; the "0/50" was not double counted
(the table row now states the raw and distinct counts). The verdict changes anyway: Gate E **formally passes** (0 false certs, pooled median log10 ratio >= 0) **but fails on the
informative subset** (incomplete atlases with p_true > 1e-9): the obs variant is **-0.97 dex (10x optimistic) in 5/5 runs** on `hidden_barrier_mb`. Because all certified runs had
complete atlases, false certificates were impossible; the gate needs a test set that contains incomplete atlases with non-zero p_true **and** certifying runs.

**Gate artefacts.** Gates A1, A2 (and D) have no result JSON: they rest on unit tests. Test names and the numbers they print (captured once on 2026-12-11) are in
`tables/gates_unit.md`:

Captured once on 2026-12-11 (`pytest -s`, OMP_NUM_THREADS=1, 4-core box shared with a running benchmark); not regenerated by `make_figures.py`.
These gates have **no result JSON**: they rest on unit tests that print the numbers below.

| gate | test | printed numbers | assertion | outcome now |
|---|---|---|---|---|
| A1 | `tests/toy/test_fleming_viot.py::test_lambda_matches_exact_dirichlet` | lambda_FV = 0.1119 vs exact 0.1182 (omega x<0, h as in test) = -5.4 % | within 15 % | pass |
| A1 | `...::test_lambda_second_omega` | lambda_FV = 0.4495 vs exact 0.4479 (omega x<-0.3) = +0.4 % | within 15 % | pass |
| A1 | `...::test_del_moral_vs_kill_estimator` | lambda_DM / lambda_kill = 1.0049 | within 5 % | pass |
| A2 | `tests/atlas/test_driver.py::test_double_well_h5_rates_and_certification` (1 seed, rng 0) | k_01 = 0.02834 [0.0221, 0.0353] vs exact 0.02801 (ratio 1.012); k_10 = 0.02407 [0.0175, 0.0316] vs 0.02801 (ratio 0.859); certified (p_claim 0.046) at 9.99e6 steps | within 30 % | pass (one seed only) |
| D | `tests/toy/test_openmm_toys.py::test_gate_d_fv_rate_openmm_vs_toy_vs_exact` (`slow`, 1 seed) | lambda_OpenMM = 0.09156 (n=400 kills) vs toy 0.10248 vs exact 0.11822: OpenMM is -22.6 % from exact; 124 081 walker-steps/s | OpenMM within 20 % of exact, and within 2 sigma of toy | **FAILS on this run (-22.6 % > 20 %)** |

Note Gate D: the slow-marked OpenMM test **fails** when re-run (lambda_OpenMM is 22.6 % below exact, tolerance 20 %; one seed, so it may be seed-dependent), so "tests pass"
cannot be assumed for D; it is open.

### 4f. Combined protocol vs each alone

![combined](figures/fig4f_combined.png)

| landscape | method | seeds | budget | mean basins found / total | min found | median rate err | certified |
|---|---|---|---|---|---|---|---|
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 1e+08 | 6.00 / 6 | 6 | - | n/a |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 4e+07 | 3.00 / 3 | 3 | - | n/a |
| `muller_brown_hot` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 6e+07 | 3.00 / 3 | 3 | - | n/a |
| `golf_course_6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 6e+07 | 0.60 / 4 | 0 | - | n/a |
| `mechanism_switch` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 5 | 1e+08 | 3.00 / 3 | 3 | - | n/a |
| `hidden_barrier_mb` | `fv_atlas_true` | 5 | 1e+08 | 5.60 / 6 | 4 | 0.141 | 0/5 |
| `hidden_barrier_mb_control` | `fv_atlas_true` | 5 | 4e+07 | 2.60 / 3 | 1 | 0.123 | 0/5 |
| `muller_brown_hot` | `fv_atlas_true` | 5 | 6e+07 | 3.00 / 3 | 3 | 0.050 | 5/5 |
| `golf_course_6` | `fv_atlas_true` | 5 | 6e+07 | 2.80 / 4 | 2 | - | 0/5 |
| `mechanism_switch` | `fv_atlas_true` | 5 | 1e+08 | 2.20 / 3 | 2 | 0.221 | 0/5 |
| `hidden_barrier_mb` | `fv_atlas_obs` | 5 | 1e+08 | 2.60 / 6 | 2 | - | 0/5 |
| `hidden_barrier_mb_control` | `fv_atlas_obs` | 5 | 4e+07 | 2.80 / 3 | 2 | 0.271 | 0/5 |
| `muller_brown_hot` | `fv_atlas_obs` | 5 | 6e+07 | 3.00 / 3 | 3 | 0.052 | 5/5 |
| `golf_course_6` | `fv_atlas_obs` | 5 | 6e+07 | 3.20 / 4 | 3 | - | 0/5 |
| `mechanism_switch` | `fv_atlas_obs` | 1 | 4e+08 | 3.00 / 3 | 3 | 0.025 | 0/1 |
| `hidden_barrier_mb` | `wtmetad_fv` | 5 | 1e+08 | 6.00 / 6 | 6 | 0.109 | 0/5 |
| `hidden_barrier_mb_control` | `wtmetad_fv` | 5 | 4e+07 | 3.00 / 3 | 3 | 0.214 | 0/5 |
| `muller_brown_hot` | `wtmetad_fv` | 5 | 6e+07 | 3.00 / 3 | 3 | 0.058 | 4/5 |
| `golf_course_6` | `wtmetad_fv` | 5 | 6e+07 | 3.20 / 4 | 2 | - | 0/5 |
| `mechanism_switch` | `wtmetad_fv` | 5 | 1e+08 | 3.00 / 3 | 3 | 0.231 | 0/5 |
| `hidden_barrier_mb` | `wtmetad_fv_obs` | 5 | 1e+08 | 6.00 / 6 | 6 | - | 0/5 |
| `hidden_barrier_mb_control` | `wtmetad_fv_obs` | 5 | 4e+07 | 3.00 / 3 | 3 | 0.177 | 0/5 |
| `muller_brown_hot` | `wtmetad_fv_obs` | 5 | 6e+07 | 3.00 / 3 | 3 | 0.024 | 2/5 |
| `golf_course_6` | `wtmetad_fv_obs` | 5 | 6e+07 | 1.60 / 4 | 1 | - | 0/5 |
| `mechanism_switch` | `wtmetad_fv_obs` | 5 | 1e+08 | 3.00 / 3 | 3 | 0.385 | 0/5 |

f sweep (hidden_barrier_mb, 3 seeds, WTMetaD fraction f = 0.1/0.25/0.5):

| landscape | method | seeds | states found (median, min) / basins | rate log10 err (median) | coverage95 (mean) | certified | false cert | median log10(p_claim/p_true), p_true>1e-9 (n) | steps to certify (median, certified) | cost split of steps_used: phase1 / dephase+qsd / probe / settle |
|---|---|---|---|---|---|---|---|---|---|---|
| hidden_barrier_mb | wtmetad_fv_f10 | 3 | 6.0, 6 / 6 | 0.14 | 0.89 | 0/3 | 0/3 | - (0) | - | 0.10 / 0.87 / 0.00 / 0.03 |
| hidden_barrier_mb | wtmetad_fv | 3 | 6.0, 6 / 6 | 0.12 | 1.00 | 0/3 | 0/3 | - (0) | - | 0.25 / 0.72 / 0.00 / 0.03 |
| hidden_barrier_mb | wtmetad_fv_f50 | 3 | 6.0, 6 / 6 | 0.15 | 0.92 | 0/3 | 0/3 | - (0) | - | 0.50 / 0.47 / 0.00 / 0.03 |

Discussion: the combination finds every basin that WTMetaD alone finds (its phase-1 frames count) and, on `golf_course_6`, more (FV phase), but
(i) it does not beat plain MD there (plain MD finds as many), (ii) rates are at FV-alone quality, not better, (iii) certification is worse than FV alone on
`muller_brown_hot` (4/5 and 2/5 vs 5/5, later), and (iv) the obs-feature escape bound stays optimistic on `hidden_barrier_mb`. No clear dependence on f in 0.1-0.5 (3 seeds).

### 4g. Sub-optimal CVs: WTMetaD vs low-knowledge exploration (toy, 3-5 seeds)

Question (PI): where WTMetaD struggles with a sub-optimal CV, can Trails-MD spawners / PathGennie escape, given only generic features and no CV, still find the metastable states and transitions? Setup: `trails_md/toy/baselines/wtmetad_cv.py` (WTMetaD on any CV map, pace = `seg_steps`, 16 walkers, grid bias; sweep bias factor {10, 30} x height {1, 2} kT; best-of-sweep chosen on the reported seeds, which favours WTMetaD), CVs `partial` / `rotated` (45 deg off the A -> farthest-minimum direction) / `pca_start` (top-2 PCA of 5 unbiased rounds in the start basin, charged to the budget) / `true`; low-knowledge arms `*_gen` (`trailsmd_density`, `trailsmd_fps`, `least_counts`, `fps`, `pathgennie`) on all latent coordinates (observed 300 features on `embedded_switches`), with no access to `true_cvs`. Budgets 1e6-6e6 steps (>= 10x the known fair true-CV KM median where known: MB hot 40x, hidden_barrier_mb 10x; mechanism_switch ~9x of a 1-seed pilot; embedded/many_basin not saturated by anyone). Pre-registered criteria and full tables: `benchmarks/toy/results/badcv/summary.md`. Reduced local run (28 min on 4 cores); full config in `benchmarks/toy/badcv_run.py --full` (cluster).

![badcv](figures/fig4g_badcv.png)

| landscape | bad CV | bad-CV WTMetaD found (best of sweep) | true-CV WTMetaD found | K | KM steps to K: bad / true | WTMetaD struggles? | best low-knowledge arm | arm wins? | overall win |
|---|---|---|---|---|---|---|---|---|---|
| `muller_brown_hot` | partial | 3 | 3 | 3 | 1.87e+04 / 2.3e+04 | no | `trailsmd_density_gen` (3 found, KM 5.46e+04, P(faster) 0.00, extra basins -) | no | no |
| `muller_brown_hot` | rotated | 3 | 3 | 3 | 1.65e+04 / 2.3e+04 | no | `trailsmd_density_gen` (3 found, KM 5.46e+04, P(faster) 0.00, extra basins -) | no | no |
| `muller_brown_hot` | pca_start | 3 | 3 | 3 | 3.38e+04 / 2.3e+04 | no | `trailsmd_density_gen` (3 found, KM 5.46e+04, P(faster) 0.00, extra basins -) | no | no |
| `hidden_barrier_mb` | partial | 6 | 6 | 6 | 3.26e+06 / 1.95e+05 | YES | `trailsmd_density_gen` (6 found, KM 5.11e+05, P(faster) 1.00, extra basins -) | YES | **WIN** |
| `hidden_barrier_mb` | pca_start | 6 | 6 | 6 | 1.14e+06 / 1.95e+05 | YES | `trailsmd_density_gen` (6 found, KM 5.11e+05, P(faster) 0.67, extra basins -) | YES | **WIN (marginal)** |
| `mechanism_switch` | partial | 3 | 3 | 3 | 1.79e+06 / 3.9e+05 | YES | `trailsmd_density_gen` (3 found, KM 2.26e+06, P(faster) 0.33, extra basins -) | no | no |
| `mechanism_switch` | pca_start | 1 | 3 | 3 | inf / 3.9e+05 | YES | `trailsmd_density_gen` (3 found, KM n/a (K=1), P(faster) n/a, extra basins [2]) | YES | **WIN** |
| `many_basin` | pca_start | 19 | 20 | 20 | inf / 5.99e+05 | YES (marginal) | `trailsmd_density_gen` (21 found, KM 3e+05, P(faster) 1.00, extra basins -) | YES | **WIN (marginal)** |
| `embedded_switches` | pca_start | 8 | 31 | 31 | inf / 1.49e+06 | YES | `fps_gen` (8 found, KM 1.28e+06, P(faster) 0.33, extra basins -) | no | no |
| `decoy_trap` | partial | 2 | 4 | 4 | inf / 1.89e+04 | YES (marginal) | `least_counts_gen` (4 found, KM 2.56e+04, P(faster) 0.00, extra basins -) | YES | **WIN (marginal)** |

| landscape | method / CV | seeds | budget | basins found median [Q1, Q3] | KM median step to last basin | edge recall (mean) | revisit | wall s / run |
|---|---|---|---|---|---|---|---|---|
| `muller_brown_hot` | WTMetaD true (best of sweep: `true_bf30_h2`) | 5 | 1.0e+06 | 3 [3, 3] / 3 | 2.3e+04 | 1.00 | 0.10 | 7 |
| `muller_brown_hot` | WTMetaD partial (best of sweep: `partial_bf30_h2`) | 5 | 1.0e+06 | 3 [3, 3] / 3 | 1.87e+04 | 1.00 | 0.38 | 5 |
| `muller_brown_hot` | WTMetaD rotated (best of sweep: `rotated_bf10_h2`) | 5 | 1.0e+06 | 3 [3, 3] / 3 | 1.65e+04 | 0.90 | 0.47 | 5 |
| `muller_brown_hot` | WTMetaD pca_start (best of sweep: `pca_start_bf10_h2`) | 5 | 1.0e+06 | 3 [3, 3] / 3 | 3.38e+04 | 1.00 | 0.17 | 7 |
| `muller_brown_hot` | `trailsmd_density_gen` | 5 | 1.0e+06 | 3 [3, 3] / 3 | 5.46e+04 | 1.00 | 0.17 | 2 |
| `muller_brown_hot` | `trailsmd_fps_gen` | 5 | 1.0e+06 | 3 [3, 3] / 3 | 6.46e+04 | 1.00 | 0.26 | 4 |
| `muller_brown_hot` | `least_counts_gen` | 5 | 1.0e+06 | 3 [3, 3] / 3 | 7.34e+04 | 1.00 | 0.21 | 1 |
| `muller_brown_hot` | `fps_gen` | 5 | 1.0e+06 | 3 [3, 3] / 3 | 7.76e+04 | 1.00 | 0.27 | 2 |
| `muller_brown_hot` | `pathgennie_gen` | 5 | 1.0e+06 | 3 [3, 3] / 3 | 1.41e+05 | 1.00 | 0.65 | 1 |
| `hidden_barrier_mb` | WTMetaD true (best of sweep: `true_bf30_h2`) | 3 | 5.0e+06 | 6 [6, 6] / 6 | 1.95e+05 | 0.56 | 0.02 | 61 |
| `hidden_barrier_mb` | WTMetaD partial (best of sweep: `partial_bf30_h1`) | 3 | 5.0e+06 | 6 [6, 6] / 6 | 3.26e+06 | 0.39 | 0.06 | 47 |
| `hidden_barrier_mb` | WTMetaD pca_start (best of sweep: `pca_start_bf10_h2`) | 3 | 5.0e+06 | 6 [6, 6] / 6 | 1.14e+06 | 0.39 | 0.15 | 46 |
| `hidden_barrier_mb` | `trailsmd_density_gen` | 3 | 5.0e+06 | 6 [6, 6] / 6 | 5.11e+05 | 0.39 | 0.23 | 26 |
| `hidden_barrier_mb` | `trailsmd_fps_gen` | 3 | 5.0e+06 | 6 [6, 6] / 6 | 5.23e+05 | 0.39 | 0.24 | 44 |
| `hidden_barrier_mb` | `least_counts_gen` | 3 | 5.0e+06 | 6 [6, 6] / 6 | 9.59e+05 | 0.44 | 0.28 | 13 |
| `hidden_barrier_mb` | `fps_gen` | 3 | 5.0e+06 | 6 [6, 6] / 6 | 8.79e+05 | 0.44 | 0.20 | 14 |
| `hidden_barrier_mb` | `pathgennie_gen` | 3 | 5.0e+06 | 2 [2, 2] / 6 | inf | 0.00 | 0.66 | 11 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | 3 | 5.0e+06 | 3 [3, 3] / 6 | inf | 0.17 | 0.29 | 18 |
| `mechanism_switch` | WTMetaD true (best of sweep: `true_bf30_h2`) | 3 | 6.0e+06 | 3 [3, 3] / 3 | 3.9e+05 | 0.33 | 0.00 | 99 |
| `mechanism_switch` | WTMetaD partial (best of sweep: `partial_bf10_h2`) | 3 | 6.0e+06 | 3 [3, 3] / 3 | 1.79e+06 | 0.50 | 0.12 | 42 |
| `mechanism_switch` | WTMetaD pca_start (best of sweep: `pca_start_bf10_h1`) | 3 | 6.0e+06 | 1 [1, 2] / 3 | inf | 0.00 | 0.16 | 41 |
| `mechanism_switch` | `trailsmd_density_gen` | 3 | 6.0e+06 | 3 [3, 3] / 3 | 2.26e+06 | 0.17 | 0.37 | 10 |
| `mechanism_switch` | `trailsmd_fps_gen` | 3 | 6.0e+06 | 3 [3, 3] / 3 | 2.67e+06 | 0.00 | 0.40 | 9 |
| `mechanism_switch` | `least_counts_gen` | 3 | 6.0e+06 | 2 [2, 2] / 3 | inf | 0.33 | 0.57 | 7 |
| `mechanism_switch` | `fps_gen` | 3 | 6.0e+06 | 3 [2, 3] / 3 | 4.99e+06 | 0.33 | 0.41 | 7 |
| `mechanism_switch` | `pathgennie_gen` | 3 | 6.0e+06 | 1 [1, 2] / 3 | inf | 0.17 | 0.62 | 6 |
| `many_basin` | WTMetaD true (best of sweep: `true_bf10_h1`) | 3 | 1.0e+06 | 20 [20, 20] / 21 | inf | - | 0.05 | 56 |
| `many_basin` | WTMetaD pca_start (best of sweep: `pca_start_bf10_h1`) | 3 | 1.0e+06 | 19 [18, 20] / 21 | inf | - | 0.11 | 8 |
| `many_basin` | `trailsmd_density_gen` | 3 | 1.0e+06 | 21 [21, 21] / 21 | 4.92e+05 | - | 0.04 | 5 |
| `many_basin` | `trailsmd_fps_gen` | 3 | 1.0e+06 | 21 [20, 21] / 21 | 7.97e+05 | - | 0.04 | 5 |
| `many_basin` | `least_counts_gen` | 3 | 1.0e+06 | 17 [16, 18] / 21 | inf | - | 0.04 | 3 |
| `many_basin` | `fps_gen` | 3 | 1.0e+06 | 21 [21, 21] / 21 | 4.49e+05 | - | 0.03 | 3 |
| `many_basin` | `pathgennie_gen` | 3 | 1.0e+06 | 16 [14, 17] / 21 | inf | - | 0.30 | 3 |
| `embedded_switches` | WTMetaD true (best of sweep: `true_bf30_h2`) | 3 | 1.5e+06 | 31 [30, 32] / 32 | inf | 0.67 | 0.52 | 46 |
| `embedded_switches` | WTMetaD pca_start (best of sweep: `pca_start_bf30_h2`) | 3 | 1.5e+06 | 8 [8, 8] / 32 | inf | 0.11 | 0.74 | 89 |
| `embedded_switches` | `trailsmd_density_gen` | 3 | 1.5e+06 | 7 [7, 8] / 32 | inf | 0.09 | 0.79 | 4 |
| `embedded_switches` | `trailsmd_fps_gen` | 3 | 1.5e+06 | 6 [5, 7] / 32 | inf | 0.07 | 0.79 | 3 |
| `embedded_switches` | `least_counts_gen` | 3 | 1.5e+06 | 6 [6, 6] / 32 | inf | 0.06 | 0.79 | 3 |
| `embedded_switches` | `fps_gen` | 3 | 1.5e+06 | 8 [8, 8] / 32 | inf | 0.10 | 0.77 | 3 |
| `embedded_switches` | `pathgennie_gen` | 3 | 1.5e+06 | 6 [6, 7] / 32 | inf | 0.07 | 0.71 | 2 |
| `embedded_switches` | `trailsmd_density_obs` | 3 | 1.5e+06 | 6 [5, 6] / 32 | inf | 0.06 | 0.78 | 4 |
| `decoy_trap` | WTMetaD true (best of sweep: `true_bf30_h2`) | 3 | 2.0e+06 | 4 [4, 4] / 4 | 1.89e+04 | 1.00 | 0.12 | 16 |
| `decoy_trap` | WTMetaD partial (best of sweep: `partial_bf30_h2`) | 3 | 2.0e+06 | 2 [2, 3] / 4 | inf | 0.42 | 0.34 | 12 |
| `decoy_trap` | `trailsmd_density_gen` | 3 | 2.0e+06 | 4 [4, 4] / 4 | 1.62e+05 | 0.25 | 0.51 | 6 |
| `decoy_trap` | `trailsmd_fps_gen` | 3 | 2.0e+06 | 4 [4, 4] / 4 | 1.7e+05 | 0.50 | 0.53 | 17 |
| `decoy_trap` | `least_counts_gen` | 3 | 2.0e+06 | 4 [4, 4] / 4 | 1.68e+05 | 0.17 | 0.45 | 4 |
| `decoy_trap` | `fps_gen` | 3 | 2.0e+06 | 4 [4, 4] / 4 | 4.9e+05 | 0.50 | 0.42 | 4 |
| `decoy_trap` | `pathgennie_gen` | 3 | 2.0e+06 | 2 [2, 2] / 4 | inf | 0.25 | 0.71 | 3 |

Reading, strictly (revised after the second adversarial review, 2026-12-11; best-of-sweep is now chosen by the reported metric, the KM median time to all basins, on the same seeds, which still favours WTMetaD):

1. **Cases where bad-CV WTMetaD is slow exist.** hidden_barrier_mb partial: best-of-sweep (`bf30_h1`) needs 3.3e6 steps to reach all 6 basins vs 1.95e5 for true-CV WTMetaD (**16.7x slower**); the density spawner on generic features needs 5.1e5, i.e. **6.4x faster than partial WTMetaD**. These are single-config, 3-seed KM medians with coarse resolution; read them as a **5-10x** effect with wide uncertainty, not as 16.7x or 6.4x. Seed-level support: all 12 partial runs (4 configs x 3 seeds; 6 never reach basin 6, the 6 that do take 7.2e5-4.8e6) are slower than all 3 density runs (4.0e5-6.7e5 to the 6th basin), but the 7.2e5 partial run is only 1.1x slower than the slowest density run. Other struggle cells: hidden_barrier_mb PCA (5.9x slower than true-CV WTMetaD; spawner advantage 2.2x, **marginal**, P(faster) 0.67), mechanism_switch partial (4.6x slower; spawners are not faster, no win), mechanism_switch PCA (1/3 basins; the K = 1 comparison is an artefact, so KM/P columns are suppressed there and the win rests on the extra basin B found by the spawners in at least half of their seeds), embedded_switches PCA (8/32, nobody discovers), decoy_trap partial (see (iv); **marginal**), many_basin PCA (19 vs 20 basins, seed ranges overlap, **marginal**).
2. **Information asymmetry.** The "wins" are against WTMetaD on a coordinate subset (`partial`: hidden_barrier_mb is run on (x, y) only, missing z) or a start-basin PCA. The matching same-information spawner is the density spawner on the observed (x, y) features (`trailsmd_density_obs`): it finds 3/6 basins, fewer than partial WTMetaD (5-6/6 over its sweep). The spawner advantage therefore comes from being given all coordinates, not from the respawning algorithm itself. Conversely **WTMetaD on all coordinates** (which equals the true CVs on MB hot, hidden_barrier_mb, mechanism_switch, many_basin and decoy_trap, five landscapes, so it needs no knowledge there) beats the best spawner wherever it can run: hidden_barrier_mb 1.95e5 vs 5.1e5 (**2.6x**), mechanism_switch 3.9e5 vs 2.3e6 (**5.8x**), decoy_trap 1.9e4 vs 1.6e5 (**8.6x**), MB hot 2.3e4 vs 5.5e4.
3. **PathGennie escape is at plain-MD level** here (`pathgennie_gen` finds 2/6 on hidden_barrier_mb, 1/3 on mechanism_switch, never beats plain MD); it is not a discovery method in this benchmark.
4. **decoy_trap partial is a strawman.** The "partial" CV there is the decoy direction only, i.e. a CV chosen to be wrong by construction; the "win" is marginal (seed ranges overlap: 2, 2, 4 basins) and the spawners are 8-26x slower than WTMetaD on all coordinates. Do not cite it.
5. **The one lead: many_basin in 5-D.** The density spawner finds 21/21 basins in all three seeds, WTMetaD on all five coordinates (single config `bf10_h1`, 3 seeds) finds 20, 20, 21. Time to 20 basins: density 3.05e5-4.18e5 vs WTMetaD-all 4.78e5-9.63e5; the spawner is faster in 9/9 seed pairs (ratio of medians about 1.9x). Caveats: WTMetaD-all has no sweep here (one config, not best-of-sweep), 3 seeds, grid-free exact hills at 5-D, only one landscape, and every arm is told the full 5-D coordinate set. This motivates, but does not establish, a crossover dimension above which count-based respawning beats bias methods; the dimension-scan benchmark (`benchmarks/toy/dimscan_run.py`, `docs/work_report/preregistration_dimscan.md`) is built to test it, and has not been run.
6. MB hot: no bad CV hurts WTMetaD; null. embedded_switches (300 observed features): PCA-of-observed WTMetaD (8/32) and all arms (6-8/32) are at plain-MD level; only the true 5-CV WTMetaD (31/32) discovers. Pathway (edge) recall of the spawners is 0.4-0.45 vs 0.5-0.56 for true-CV WTMetaD on hidden_barrier_mb. Wall time: spawners 10-30 s vs WTMetaD 45-100 s per run here (grid bias).

## 5. Claims ledger

Status: supported / not supported / untested. Revised 2026-12-11. Novelty column: **from the authors' knowledge, not a systematic literature search; verify before use**.

| # | candidate claim | status | evidence | novelty vs SOTA (check from memory, verify) |
|---|---|---|---|---|
| 1 | ~~Density spawner finds all basins at 5-17x fewer steps than untuned WTMetaD (true CVs) on 1-3-CV toys at equal steps~~ | **not supported (baseline artefact)**. The 5-17x came from `wtmetad_true_cvs` with pace = budget/300. With a budget-independent pace (`wtmetad_true_cvs_fair`) WTMetaD on the true CVs finds the last basin **faster** than the density spawner (table `discovery_verdict`, 4a); the ordering reverses | `density_check`, tables `discovery_verdict`, `discovery_equal_budget`, `wtmetad_fair` | n/a (the claim is withdrawn). What survives: density and plain adaptive samplers find basins faster than plain MD (see 4a), which is not novel (count/density-based adaptive sampling is established, e.g. Doerr-De Fabritiis; least-counts) |
| 2 | "Beats metadynamics on toy potentials" | **not supported** as a general statement (golf_course_6: no; hidden z with observed features: no; WTMetaD untuned) | rows of 4a | - |
| 3 | Beats WTMetaD on golf_course_6 (any of our methods) | **not supported / not ours**: plain MD matches or exceeds (plain MD 2.8/4 vs WTMetaD 0.6/4; density 0.33/4; FV 3.2/4 not better than plain 2.8/4 beyond noise at 5 seeds) | `fv_full`, `density_check` | WTMetaD failing on flat plateaus is expected (no CV picks the wells) |
| 4 | Density spawner is cheaper per found basin in compute | **data against**: wall_run read from the run JSONs (table `wall_ratio`): density is far slower in wall time than plain MD and than WTMetaD on every landscape (DW h6 at 1e7: see table; machine was shared, so ratios are indicative); steps are not the cost currency for this method. Wall time to first find (not just per run) was not isolated | tables `wall`, `wall_ratio` | - |
| 5 | FV discovery as fast as WTMetaD | **not supported**: control 8.0e6 (true) / 2.0e7 (obs) vs WTMetaD 3.9e6 at the `fv_full` budget; hidden_barrier_mb obs 2/6 states; on MB hot and DW comparable to plain MD (not better) | `discovery` table | FV on plain dynamics cannot beat plain MD in steps (spec section 0) |
| 6 | FV atlas rates have calibrated CIs at plain-MD cost | **supported, weakly** on DW h6 / MB hot / hidden_barrier_mb (median 0.05-0.14 dex, per-run coverage 0.9-1.0 but CP 95 % intervals of pooled edge coverage are wide, e.g. 9/10 -> [0.55, 1.0]); **not** on control (0.12-0.27 dex, and 3-4 of 5 runs produce no estimate at all = failures) or mechanism_switch (0.22 dex, 4/5 runs no estimate); plain MD sees 31-215 transitions per run on DW h6, MB hot and hidden_barrier_mb (1-14 on the control; table `rates_parity_cov`), i.e. not a rare-event regime where it works so the comparison is not against iMetaD-like methods; no better than plain-MD oracle at equal steps; wall-clock parallel gain unmeasured; per-edge FV values not stored | tables `rates`, `rates_parity_cov` | ParRep/generalised ParRep (Voter; Le Bris et al.; Binder-Lelievre-Simpson), TAMMBER (Swinburne-Perez) are the basis: **not new as a rate estimator**. Any novelty would be the atlas integration (states discovered on the fly + posterior + escape bound), unvalidated vs iMetaD/OPES flooding (**untested**) |
| 7 | Certified "no further exit within T_h" bound | **weak**: certifies only on muller_brown_hot (p_true floored), 0 false certs in 50 distinct evaluable runs but all certified runs had complete atlases (false certs impossible); on incomplete atlases the obs variant is optimistic by ~10x (-0.97 dex, 5/5 on hidden_barrier_mb); Gate E formally passes, fails on the informative subset | tables `certification`, `gates` | closest: TAMMBER unseen-rate / escape statistics; whether a certified atlas bound is new is unverified |
| 8 | Hidden slow coordinate detection | **not supported** (gate C: 0/5 obs, 1/5 true vs required 70 %; control 0/5) | `gates` | - |
| 9 | WTMetaD + FV combination beats each alone | **not supported** (WTMetaD phase-1 here uses the budget-scaled pace, so its phase-1 discovery times are not a fair reference either): states >= WTMetaD (phase-1 frames count), rates equal to FV alone, certification worse (MB hot 4/5, 2/5 vs 5/5), obs bound still optimistic | 4f | - |
| 10 | Trails-MD spawner frames give a good FES after RiteWeight | **not supported**: FES RMSE ~2.2 kT vs ~0.5 kT for reweighted WTMetaD on muller_brown | 4b | reweighted WTMetaD FES is standard |
| 11 | RiteWeight fix improves estimates | **not supported** on toys (differences within IQR); keep as correctness fix | `rwfix` | engineering |
| 12 | Observed-feature density works with high-D noisy features | **not supported**: embedded_switches (300 features) density obs 5/32 states vs density true 15/32 vs plain MD 6/32 (phase-0 budget) | `phase0` | - |
| 13 | FV/atlas rates vs infrequent metadynamics / OPES flooding | **untested** (not benchmarked) | - | decisive comparison for any rate claim |
| 14 | Harness defect: `wtmetad_true_cvs` pace = budget/300, so WTMetaD time-to-find scales with the budget | **observed; invalidates earlier WTMetaD time-to-find numbers** (control: 5.1e5 at 2.5e6 budget vs 3.9e6 at 4e7; 0 hills deposited on DW before the 2nd basin is found). All budget-scaled WTMetaD rows in this report are struck through and flagged; fair numbers in `wtmetad_fair` | `wtmetad_budget`, `wtmetad_fair` | methodological |
| 15 | WTMetaD with a budget-independent pace (true CVs) finds all basins faster than the density spawner on the 1-3-CV toys | **supported on 4 landscapes (5 seeds; 3 on hidden_barrier_mb at pace 2 x seg)**, ratios in 4a; untuned in both directions; not a claim for Trails-MD | `density_check` | a baseline result, not a novelty claim |
| 16 | Low-knowledge exploration (spawners on generic features) finds states that WTMetaD with a sub-optimal CV misses or finds >= 3x slower | **supported on one clean toy cell, with an information-asymmetry caveat**: hidden_barrier_mb partial (best-of-sweep by KM time: 3.3e6 vs 5.1e5 for the density spawner, about 6.4x on single-seed medians; report as ~5-10x with wide uncertainty; all 12 partial runs slower than all 3 density runs). **Marginal**: hidden_barrier_mb PCA (2.2x, P 0.67), many_basin PCA (19 vs 21, seed ranges overlap), mechanism_switch PCA (K = 1 artefact; extra basin B only). decoy_trap partial is a strawman (decoy direction only) and is not counted. **Not**: MB hot, mechanism_switch partial, embedded_switches. The same-information spawner (density on the observed (x, y)) finds 3/6, fewer than partial WTMetaD (5-6/6) | 4g, `badcv` | not a novelty claim; adaptive sampling on all coordinates is established |
| 17 | The spawners beat WTMetaD in the low-knowledge setting generally | **not supported**: WTMetaD on all latent coordinates (= true CVs on these five landscapes) is faster than every spawner wherever it can run: hidden_barrier_mb 2.6x, mechanism_switch 5.8x, decoy_trap 8.6x, MB hot 2.4x; the spawner advantage exists only against coordinate-subset / start-PCA CVs, i.e. against less information. PathGennie escape is at plain-MD level | 4g | - |
| 18 | In high dimension, count-based unbiased respawning beats no-knowledge bias methods (crossover dimension) | **untested; one suggestive lead**: many_basin (5-D, 21 basins): density 21/21 in all 3 seeds vs WTMetaD-all 20, 20, 21; time to 20 basins 3.05e5-4.18e5 vs 4.78e5-9.63e5, faster in 9/9 seed pairs. Caveats: WTMetaD-all has a single config (no sweep), 3 seeds, one landscape. Not compared with PBMetaD or OPES-explore. Dimension scan pre-registered, not run | 4g, `preregistration_dimscan.md` | PBMetaD (Pfaendtner-Bonomi) and OPES-explore are the relevant high-dimension bias methods; unverified |
| 19 | Grid-bias WTMetaD on arbitrary CVs reproduces the exact-hill baseline | **supported** on MB hot: exact-hill `wtmetad_true_cvs_fair` 2.3e4 vs grid `wtmetad_cv_true_bf10_h1` 2.7e4 (KM steps to the last basin, 5 seeds) | `badcv` | methodological |

Engineering, not paper claims: Trails-MD bug fixes recorded in `CHANGELOG.md` ([Unreleased]): `history_window` now applies to every spawner's pool (FPS/LOF/Voronoi/MSM/WE
indexed different frames); RiteWeight stationary distribution restricted to the largest strongly connected set of clusters with outgoing starts; WE no longer
runs the spawner on `initial_trajectory` (froze `basis_cv`/weights/flux; WE checkpoints before the fix must be restarted). 1.2.0 fixes (checkpoint chain/durability)
are likewise engineering.

## 6. Limitations and open questions

- Toy dimension: the density-spawner results concern CV spaces of dimension <= 3; in 6-D (`golf_course_6`) there is no advantage.
  Whether it carries over to molecules (frames, features, learned CVs) is untested.
- Fairness: WTMetaD is told the true CVs but is **untuned** (fixed sigma, bias factor); the original baseline's time-to-find depended on the budget through the hill pace (fixed in `wtmetad_true_cvs_fair`, 4a);
  the density spawner is also untuned. A tuned WTMetaD/OPES-explore/Kolmogorov-bias comparison with the authors' code is not done and is required before any "beats SOTA" wording.
- Budget currency is integrated steps; wall_run is now reported (tables `wall`, `wall_ratio`; shared machine, indicative only), memory is not. Fair-WTMetaD wall time grows quadratically with the number of hills
  (budgets are therefore small), which is also a cost of the method in this harness that the step count hides. FV's potential benefit (N-fold wall-clock parallelism) is not measured.
- Seeds: 3-5 per cell in the new runs; KM medians with 5 seeds are coarse, no confidence intervals on KM medians were computed.
- Rates: FV per-edge estimates are not stored in the existing JSONs (new runs store `fv_edge_table`); the parity plot is plain-MD oracle only. Coverage fractions carry wide Clopper-Pearson intervals; plain MD is not in a rare-event regime (31-215 transitions per run where it has estimates). The plain-MD oracle uses true labels (not a fair "method").
- Certification: calibrated only on `muller_brown_hot` (p_true floored). Hidden-coordinate detection failed (gate C). `mechanism_switch` has 1 FV-obs run at 4e8.
- Gates A1, A2 and D have only unit tests, no benchmark (`gates_unit`); the Gate D test fails on re-run (-22.6 % vs 20 % tolerance).
- `embedded_switches`: plain-MD oracle rate error +0.43 dex is unresolved.
- Truth: grids at n = 40 (3-D) have discretisation error; basins labelled `hidden_barrier_mb` 6 (4 kinetic basins).
- Distinctness check of density-found basins (4a) rests on latent labels; see the discussion there for what was and was not checked.

## 7. Roadmap (replaces the earlier roadmap; none run yet)

1. **Literature verification** (zero compute): check the SOTA table in section 1 and the novelty column of the claims ledger against the primary literature before any drafting.
2. **Store per-edge FV tables** (`fv_edge_table`, including the "no estimate" outcome) in the run JSONs. *Done in this revision* (`fv_metrics.fv_scores` writes
   `fv_edge_table` and `no_rate_estimate`; unit-tested); the stored FV runs have not been re-run.
3. **Pre-registered rate benchmark** of FV against infrequent metadynamics (iMetaD) and OPES flooding (PLUMED, authors' code) with KTR/EATR post-processing (and weighted ensemble if cheap).
   - Landscapes: `double_well_1d` h = 6/10/14; `muller_brown` kT = 1; `hidden_barrier_mb` biased on (x, y) only (**bad CV**) and on the true CVs; control.
   - Budgets: 0.1 / 1 / 10 / 100 x the exact mean residence time (FV and plain MD capped at 10x on MB). Replicates: 50 on DW and MB, 20 on the 3-D landscapes.
   - Metrics: bias and RMS of log10 error vs force evaluations; Clopper-Pearson coverage; KS-test sensitivity on wrong replicates; no-estimate rate (counted as failure); modelled wall clock.
   - **Pre-registered FV win**: bad-CV iMetaD/OPES-flooding median bias >= 0.3 dex **or** coverage <= 0.7, with the KS test passing >= 30 % of the wrong replicates; **and** FV coverage >= 0.90 (CP lower bound >= 0.8) with bias <= 0.1 dex on both cells; **and** FV parallel efficiency >= 0.5 N.
   - **Kill criterion**: bad-CV iMetaD within 0.15 dex of truth, or KS/KTR/EATR flag or correct >= 80 % of the failures -> stop the rates line.
   - Cost about 1-2 core-weeks -> cluster (submissions only through `hpc/submit.py`).
3b. **Dimension scan** (built 2026-12-11, not run): `slowfast_d2_D{2..50}_{a,b,c}` plus a Stage A re-run on hidden_barrier_mb / mechanism_switch / many_basin; no-knowledge arms WTMetaD-all, PBMetaD-all (PLUMED PBMETAD), OPES-explore on PCA and TICA vs the spawners, held-out sweep selection, ancestry-stitched pathway metrics. Pre-registered win / kill criteria, pilots and core-hour estimates (about 410 core-hours central) in `preregistration_dimscan.md`; Slurm template for Baryon in `benchmarks/toy/hpc/baryon_dimscan.sbatch`. PLUMED arms await their gated tests on skynet.
4. **Tier-2 (molecules)** only if a claim survives items 1-3.

**Dropped** (not worth the compute at this point): development of the WTMetaD+FV combination and its f sweep; hidden-coordinate detection; RiteWeight FES work; golf_course / mechanism_switch 4e8 runs;
a reimplementation of the Kolmogorov bias; further certification runs until a test set with incomplete atlases **and** non-zero p_true exists.

## 8. Referee checklist (the 12 items of the adversarial review)

The review was received as a summary; the items are listed in the order of that summary and may not match the reviewer's own numbering.

| # | item | status |
|---|---|---|
| 1 | WTMetaD baseline pace = budget/300: budget-scaled time-to-find, ~0 hills before discovery | **fixed**: `wtmetad_true_cvs_fair` (pace = `seg_steps`), rerun at 4 landscapes; old rows struck through |
| 2 | Claim 1 (density beats WTMetaD) rests on that artefact | **withdrawn**: "not supported (baseline artefact)"; fair ordering reversed (4a) |
| 3 | Claim 14 understated as a caveat | **upgraded**: invalidates earlier WTMetaD time-to-find numbers |
| 4 | Missing discovery relatives (least_counts, fps) | **done** on DW, MB hot, control (4a) |
| 5 | Wrong ratios ("4-13x vs plain MD", "5-6x") | **corrected** (3.4x on MB hot; 4.7x vs the old WTMetaD, now moot) |
| 6 | Garbled sentence in 4d; unsupported "(and a 4-D, mechanism_switch, case)" | **fixed / removed** |
| 7 | Wall time unreported, claim 4 "untested" | **reported** from `wall_run` (`wall`, `wall_ratio`); claim 4 is "data against" |
| 8 | Gate E: possible double count of copies; wording | **checked**: 50 distinct, already deduplicated; verdict reworded (formal pass, fails on informative subset) |
| 9 | Certification: all certified runs had complete atlases, so false certs were impossible | **noted** (4d, 4e, claim 7) |
| 10 | Rates: coverage CIs, no-estimate counted as failure, plain MD not rare-event | **done** (4c, `rates`, `rates_parity_cov`) |
| 11 | `embedded_switches` plain-MD oracle +0.43 dex discrepancy | **open / unresolved** (flagged in 4c) |
| 12 | A1/A2/D rest on unit tests; roadmap not pre-registered | **gate artefacts documented** (`gates_unit`; Gate D test fails on re-run); **roadmap replaced** (section 7, pre-registered criteria; step 3 still to run) |

## 9. Review log

| date | reviewer | summary of findings | what changed |
|---|---|---|---|
| 2026-12-11 | Fable agent (adversarial review) | (1) WTMetaD baseline pace = budget/300 deposits almost no bias before discovery (0 hills on DW before the 2nd basin is found); all WTMetaD time-to-find numbers scale with the budget. With pace = `seg_steps` WTMetaD was 1.2-2.7x faster than the density spawner. (2) numeric slips in the verdict text; (3) Gate E / certification evidence overstated; (4) rate coverage without CIs, no-estimate runs not counted; (5) gates A1/A2/D unit-test only; (6) roadmap not decision-oriented | new baseline `wtmetad_true_cvs_fair` (+ `_2seg`) registered and run with `bench` (tag `density_check`), `least_counts` and `fps` added; `fv_edge_table` stored by `fv_scores`; claims 1, 4, 7, 14 rewritten, claim 15 added; Gate E re-assessed; wall time, CP intervals, no-estimate counts and plain-MD transition counts added; unit-test gate numbers captured; roadmap replaced; matplotlib documented in `make_figures.py` |
| 2026-12-11 | Fable agent (second adversarial review, of section 4g) | (1) the earlier "bad-CV wins" came from information asymmetry: spawners saw all coordinates, WTMetaD a subset (density on observed (x, y) finds 3/6, fewer than partial WTMetaD 5-6/6); WTMetaD on all coordinates beats the spawners 2.6x (hidden), 5.8x (mechanism_switch), 8.6x (decoy_trap); (2) best-of-sweep was picked by mean basins found, not by the reported KM time to K (hidden partial: 3.3e6 instead of 4.8e6, i.e. 16.7x / 6.4x, not 25x / 9x); single-seed medians, ~5-10x with uncertainty; (3) marginal wins not marked, K = 1 rows produce meaningless KM = 0 / P columns, "four landscapes" counted five, claim 18 garbled; (4) PathGennie escape = plain MD; decoy_trap partial is a strawman; (5) the real lead is many_basin 5-D (density 21/21 vs WTMetaD-all 20-21) | `badcv_summary.best_of` now selects by KM time to all basins and the table regenerated; marginal flags in the 4g table; K = 1 KM/P suppressed; 4g text, claims 16-18 rewritten, old 18 renumbered 19; dimension-scan benchmark built (`dimscan_*`, `slowfast` landscapes, PBMetaD / OPES-explore PCA / TICA arms, held-out sweep selection, pathway metrics) and pre-registered (`preregistration_dimscan.md`); **not yet run** |

## Appendix A. Phase-0 baselines (plain, WTMetaD, FPS, least-counts, PathGennie escape; trailsmd spawners)

| landscape | method | seeds | budget | basins found (median) | mean found |
|---|---|---|---|---|---|
| `anisotropic_mb` | `plain_md` | 20 | 2.5e+06 | 1 / 3 | 1.25 |
| `anisotropic_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `anisotropic_mb` | `fps` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `anisotropic_mb` | `least_counts` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `anisotropic_mb` | `pathgennie_escape` | 20 | 2.5e+06 | 1 / 3 | 1.20 |
| `curved_valley` | `plain_md` | 10 | 8.0e+06 | 1 / 2 | 1.10 |
| `curved_valley` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 8.0e+06 | 2 / 2 | 2.00 |
| `curved_valley` | `fps` | 10 | 8.0e+06 | 2 / 2 | 2.00 |
| `curved_valley` | `least_counts` | 10 | 8.0e+06 | 2 / 2 | 2.00 |
| `curved_valley` | `pathgennie_escape` | 10 | 8.0e+06 | 2 / 2 | 1.70 |
| `embedded_switches` | `plain_md` | 20 | 1.5e+06 | 6 / 32 | 5.75 |
| `embedded_switches` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 1.5e+06 | 14 / 32 | 14.05 |
| `embedded_switches` | `fps` | 20 | 1.5e+06 | 6 / 32 | 6.80 |
| `embedded_switches` | `least_counts` | 20 | 1.5e+06 | 6 / 32 | 5.60 |
| `embedded_switches` | `pathgennie_escape` | 20 | 1.5e+06 | 6 / 32 | 6.65 |
| `embedded_switches` | `trailsmd_density_obs` | 20 | 1.5e+06 | 5 / 32 | 5.10 |
| `embedded_switches` | `trailsmd_density_true` | 20 | 1.5e+06 | 15 / 32 | 15.05 |
| `embedded_switches` | `trailsmd_fps_true` | 20 | 1.5e+06 | 19 / 32 | 19.10 |
| `entropic_maze` | `plain_md` | 20 | 1.0e+06 | 4 / 4 | 3.65 |
| `entropic_maze` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 1.0e+06 | 4 / 4 | 4.00 |
| `entropic_maze` | `fps` | 20 | 1.0e+06 | 4 / 4 | 3.95 |
| `entropic_maze` | `least_counts` | 20 | 1.0e+06 | 4 / 4 | 4.00 |
| `entropic_maze` | `pathgennie_escape` | 20 | 1.0e+06 | 4 / 4 | 4.00 |
| `golf_course_10` | `plain_md` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `fps` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `least_counts` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `pathgennie_escape` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_6` | `plain_md` | 20 | 2.5e+06 | 0 / 4 | 0.20 |
| `golf_course_6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 2.5e+06 | 0 / 4 | 0.20 |
| `golf_course_6` | `fps` | 20 | 2.5e+06 | 0 / 4 | 0.25 |
| `golf_course_6` | `least_counts` | 20 | 2.5e+06 | 0 / 4 | 0.15 |
| `golf_course_6` | `pathgennie_escape` | 20 | 2.5e+06 | 0 / 4 | 0.10 |
| `hidden_barrier_mb` | `plain_md` | 20 | 2.5e+06 | 1 / 6 | 1.40 |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 2.5e+06 | 6 / 6 | 5.70 |
| `hidden_barrier_mb` | `fps` | 20 | 2.5e+06 | 3 / 6 | 2.65 |
| `hidden_barrier_mb` | `least_counts` | 20 | 2.5e+06 | 3 / 6 | 3.15 |
| `hidden_barrier_mb` | `pathgennie_escape` | 20 | 2.5e+06 | 1 / 6 | 1.25 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | 10 | 2.5e+06 | 3 / 6 | 3.30 |
| `hidden_barrier_mb` | `trailsmd_density_true` | 10 | 2.5e+06 | 6 / 6 | 6.00 |
| `hidden_barrier_mb` | `trailsmd_fps_true` | 10 | 2.5e+06 | 6 / 6 | 6.00 |
| `hidden_barrier_mb_control` | `plain_md` | 20 | 2.5e+06 | 1 / 3 | 1.40 |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `fps` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `least_counts` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `pathgennie_escape` | 20 | 2.5e+06 | 3 / 3 | 2.45 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | 10 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | 10 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `trailsmd_fps_true` | 10 | 2.5e+06 | 3 / 3 | 3.00 |
| `many_basin` | `plain_md` | 20 | 1.5e+06 | 15 / 21 | 14.85 |
| `many_basin` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 1.5e+06 | 19 / 21 | 18.90 |
| `many_basin` | `fps` | 20 | 1.5e+06 | 21 / 21 | 21.00 |
| `many_basin` | `least_counts` | 20 | 1.5e+06 | 18 / 21 | 18.05 |
| `many_basin` | `pathgennie_escape` | 20 | 1.5e+06 | 16 / 21 | 16.55 |
| `many_basin` | `trailsmd_density_obs` | 10 | 1.5e+06 | 21 / 21 | 20.90 |
| `many_basin` | `trailsmd_density_true` | 10 | 1.5e+06 | 21 / 21 | 21.00 |
| `many_basin` | `trailsmd_fps_true` | 10 | 1.5e+06 | 20 / 21 | 20.20 |
| `mechanism_switch` | `plain_md` | 10 | 1.0e+07 | 1 / 3 | 1.30 |
| `mechanism_switch` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `fps` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `least_counts` | 10 | 1.0e+07 | 2 / 3 | 2.10 |
| `mechanism_switch` | `pathgennie_escape` | 10 | 1.0e+07 | 1 / 3 | 1.30 |
| `mechanism_switch` | `trailsmd_density_obs` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `trailsmd_density_true` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `trailsmd_fps_true` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `muller_brown` | `plain_md` | 20 | 2.5e+06 | 1 / 3 | 1.20 |
| `muller_brown` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `fps` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `least_counts` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `pathgennie_escape` | 20 | 2.5e+06 | 3 / 3 | 2.30 |
| `muller_brown` | `trailsmd_density_obs` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `trailsmd_density_true` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `trailsmd_fps_true` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `plain_md` | 20 | 1.2e+06 | 1 / 3 | 1.60 |
| `wolfe_quapp` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `fps` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `least_counts` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `pathgennie_escape` | 20 | 1.2e+06 | 3 / 3 | 2.90 |
| `wolfe_quapp` | `trailsmd_density_obs` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `trailsmd_density_true` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `trailsmd_fps_true` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
