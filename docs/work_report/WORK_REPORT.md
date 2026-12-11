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

| landscape | method | source dir | seeds | budget | runs that found ALL basins | per-seed step of last first-visit (sorted; never = not found) |
|---|---|---|---|---|---|---|
| `double_well_1d_h6` | `trailsmd_density_obs` | density_check | 5 | 1e+07 | 5 / 5 | 15360, 20480, 20480, 25600, 30720 |
| `double_well_1d_h6` | `trailsmd_density_true` | density_check | 5 | 1e+07 | 5 / 5 | 20480, 20480, 20480, 25600, 35840 |
| `double_well_1d_h6` | `wtmetad_true_cvs` | density_check | 5 | 1e+07 | 5 / 5 | 26880, 1.08e+05, 1.08e+05, 1.88e+05, 3.23e+05 |
| `double_well_1d_h6` | `plain_md` | density_check | 5 | 1e+07 | 5 / 5 | 92160, 1.64e+05, 2.61e+05, 3.84e+05, 8.60e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | density_check | 5 | 1e+07 | 5 / 5 | 55104, 73472, 1.01e+05, 1.10e+05, 1.19e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | density_check | 5 | 1e+07 | 5 / 5 | 1.47e+05, 1.74e+05, 1.84e+05, 1.93e+05, 2.39e+05 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs` | density_check | 5 | 1e+07 | 5 / 5 | 1.04e+06, 1.31e+06, 1.39e+06, 1.50e+06, 2.38e+06 |
| `hidden_barrier_mb_control` | `plain_md` | density_check | 5 | 1e+07 | 2 / 5 | 1.42e+06, 7.43e+06, never, never, never |
| `muller_brown_hot` | `trailsmd_density_obs` | density_check | 5 | 5e+06 | 5 / 5 | 43200, 50400, 50400, 64800, 72000 |
| `muller_brown_hot` | `trailsmd_density_true` | density_check | 5 | 5e+06 | 5 / 5 | 50400, 57600, 64800, 64800, 64800 |
| `muller_brown_hot` | `wtmetad_true_cvs` | density_check | 5 | 5e+06 | 5 / 5 | 66880, 2.67e+05, 3.07e+05, 3.34e+05, 4.41e+05 |
| `muller_brown_hot` | `plain_md` | density_check | 5 | 5e+06 | 5 / 5 | 72000, 1.73e+05, 2.23e+05, 5.98e+05, 1.68e+06 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | density_check | 3 | 3e+07 | 0 / 3 | never, never, never |
| `hidden_barrier_mb` | `trailsmd_density_true` | density_check | 3 | 3e+07 | 3 / 3 | 5.74e+05, 6.20e+05, 6.55e+05 |
| `hidden_barrier_mb` | `wtmetad_true_cvs` | density_check | 3 | 3e+07 | 3 / 3 | 1.03e+07, 1.06e+07, 1.27e+07 |
| `hidden_barrier_mb` | `plain_md` | density_check | 3 | 3e+07 | 0 / 3 | never, never, never |
| `golf_course_6` | `trailsmd_density_obs` | density_check | 3 | 6e+07 | 0 / 3 | never, never, never |
| `golf_course_6` | `wtmetad_true_cvs` | fv_full | 5 | 6e+07 | 0 / 5 | never, never, never, never, never |
| `golf_course_6` | `plain_md` | fv_full | 5 | 6e+07 | 2 / 5 | 3.05e+07, 3.85e+07, never, never, never |

![discovery](figures/fig4a_discovery_km.png)

In the KM tables `inf` = KM median not reached within the budget (more than half of the runs censored); in the per-seed list `never` = that run did not find a basin.

Full KM table (every method, every source directory, including FV methods run at their own budgets; for budgets that differ across rows, KM handles the
censoring but time-to-find of WTMetaD changes with budget, see the caveat above):

| landscape | method | source dir | seeds | budget (censoring) | basins found median / total | mean found | KM median first visit of LAST basin (max over basins) | KM median per basin (first 8) |
|---|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | `wtmetad_true_cvs` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 1.08e+05 | 0, 1.08e+05 |
| `double_well_1d_h6` | `plain_md` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 2.61e+05 | 0, 2.61e+05 |
| `double_well_1d_h6` | `fv_atlas_obs` | fv_full | 5 | 1.0e+07 | 2 / 2 | 2.00 | 1.15e+05 | 0, 1.15e+05 |
| `double_well_1d_h6` | `fv_atlas_true` | fv_full | 5 | 1.0e+07 | 2 / 2 | 2.00 | 1.56e+05 | 0, 1.56e+05 |
| `double_well_1d_h6` | `trailsmd_density_obs` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 20480 | 0, 20480 |
| `double_well_1d_h6` | `trailsmd_density_obs` | fv_full | 2 | 1.0e+07 | 2 / 2 | 2.00 | 15360 | 0, 15360 |
| `double_well_1d_h6` | `trailsmd_density_true` | density_check | 5 | 1.0e+07 | 2 / 2 | 2.00 | 20480 | 0, 20480 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.31e+06 | 0, 1.28e+06, 1.31e+06 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs` | fv_full | 5 | 4.0e+07 | 3 / 3 | 3.00 | 3.85e+06 | 0, 3.74e+06, 3.85e+06 |
| `hidden_barrier_mb_control` | `plain_md` | density_check | 5 | 1.0e+07 | 1 / 3 | 1.80 | inf | 0, inf, inf |
| `hidden_barrier_mb_control` | `plain_md` | fv_full | 5 | 4.0e+07 | 3 / 3 | 3.00 | 1.67e+07 | 0, 1.67e+07, 1.67e+07 |
| `hidden_barrier_mb_control` | `fv_atlas_obs` | fv_full | 5 | 4.0e+07 | 3 / 3 | 2.80 | 2.04e+07 | 0, 2.04e+07, 1.86e+07 |
| `hidden_barrier_mb_control` | `fv_atlas_true` | fv_full | 5 | 4.0e+07 | 3 / 3 | 2.60 | 8.04e+06 | 0, 8.04e+06, 7.03e+06 |
| `hidden_barrier_mb_control` | `wtmetad_fv` | wtmetad_fv | 5 | 4.0e+07 | 3 / 3 | 3.00 | 1.57e+06 | 0, 1.57e+06, 1.07e+06 |
| `hidden_barrier_mb_control` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 4.0e+07 | 3 / 3 | 3.00 | 1.28e+06 | 0, 1.21e+06, 1.28e+06 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.01e+05 | 0, 73472, 1.01e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | fv_full | 2 | 4.0e+07 | 3 / 3 | 3.00 | 1.10e+05 | 0, 91840, 1.10e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | density_check | 5 | 1.0e+07 | 3 / 3 | 3.00 | 1.84e+05 | 0, 1.65e+05, 1.84e+05 |
| `muller_brown_hot` | `wtmetad_true_cvs` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 3.07e+05 | 0, 2.93e+05, 3.07e+05 |
| `muller_brown_hot` | `wtmetad_true_cvs` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 6.41e+05 | 0, 6.41e+05, 3.20e+05 |
| `muller_brown_hot` | `plain_md` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 2.23e+05 | 0, 2.09e+05, 2.23e+05 |
| `muller_brown_hot` | `plain_md` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 2.23e+05 | 0, 2.09e+05, 2.23e+05 |
| `muller_brown_hot` | `fv_atlas_obs` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 4.10e+05 | 0, 1.92e+05, 4.10e+05 |
| `muller_brown_hot` | `fv_atlas_true` | fv_full | 5 | 6.0e+07 | 3 / 3 | 3.00 | 1.32e+06 | 0, 1.32e+06, 1.28e+06 |
| `muller_brown_hot` | `wtmetad_fv` | wtmetad_fv | 5 | 6.0e+07 | 3 / 3 | 3.00 | 8.86e+05 | 0, 6.21e+05, 8.86e+05 |
| `muller_brown_hot` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 6.0e+07 | 3 / 3 | 3.00 | 8.93e+05 | 0, 8.87e+05, 8.93e+05 |
| `muller_brown_hot` | `trailsmd_density_obs` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 50400 | 0, 28800, 50400 |
| `muller_brown_hot` | `trailsmd_density_true` | density_check | 5 | 5.0e+06 | 3 / 3 | 3.00 | 64800 | 0, 36000, 64800 |
| `hidden_barrier_mb` | `wtmetad_true_cvs` | density_check | 3 | 3.0e+07 | 6 / 6 | 6.00 | 1.06e+07 | 0, 1.06e+07, 1.02e+07, 1.68e+06, 5.28e+06, 4.40e+06 |
| `hidden_barrier_mb` | `wtmetad_true_cvs` | fv_full | 5 | 1.0e+08 | 6 / 6 | 6.00 | 2.53e+07 | 0, 2.53e+07, 2.19e+07, 4.54e+06, 1.39e+07, 1.41e+07 |
| `hidden_barrier_mb` | `plain_md` | density_check | 3 | 3.0e+07 | 2 / 6 | 2.33 | inf | 0, inf, inf, 3.09e+06, inf, inf |
| `hidden_barrier_mb` | `plain_md` | fv_full | 5 | 1.0e+08 | 2 / 6 | 2.80 | inf | 0, inf, inf, 3.09e+06, inf, inf |
| `hidden_barrier_mb` | `fv_atlas_obs` | fv_full | 5 | 1.0e+08 | 2 / 6 | 2.60 | inf | 0, inf, inf, 2.58e+06, inf, inf |
| `hidden_barrier_mb` | `fv_atlas_true` | fv_full | 5 | 1.0e+08 | 6 / 6 | 5.60 | 5.23e+07 | 0, 5.23e+07, 5.19e+07, 1.18e+06, 2.85e+07, 2.86e+07 |
| `hidden_barrier_mb` | `wtmetad_fv` | wtmetad_fv | 5 | 1.0e+08 | 6 / 6 | 6.00 | 1.11e+07 | 0, 1.09e+07, 1.11e+07, 1.54e+06, 5.28e+06, 5.33e+06 |
| `hidden_barrier_mb` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 1.0e+08 | 6 / 6 | 6.00 | 1.22e+07 | 0, 1.22e+07, 1.02e+07, 1.54e+06, 5.04e+06, 4.41e+06 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | density_check | 3 | 3.0e+07 | 3 / 6 | 3.67 | inf | 0, 5.40e+05, 5.51e+05, inf, inf, inf |
| `hidden_barrier_mb` | `trailsmd_density_true` | density_check | 3 | 3.0e+07 | 6 / 6 | 6.00 | 6.20e+05 | 0, 6.20e+05, 6.09e+05, 1.61e+05, 4.48e+05, 4.82e+05 |
| `golf_course_6` | `wtmetad_true_cvs` | fv_full | 5 | 6.0e+07 | 1 / 4 | 0.60 | inf | inf, inf, inf, inf |
| `golf_course_6` | `plain_md` | fv_full | 5 | 6.0e+07 | 3 / 4 | 2.80 | inf | 1.43e+07, inf, 2.78e+07, 2.48e+07 |
| `golf_course_6` | `fv_atlas_obs` | fv_full | 5 | 6.0e+07 | 3 / 4 | 3.20 | 5.84e+07 | 3.14e+07, 5.84e+07, 2.88e+07, 2.20e+07 |
| `golf_course_6` | `fv_atlas_true` | fv_full | 5 | 6.0e+07 | 3 / 4 | 2.80 | 4.53e+07 | 2.13e+07, 3.84e+07, 2.99e+07, 4.53e+07 |
| `golf_course_6` | `wtmetad_fv` | wtmetad_fv | 5 | 6.0e+07 | 3 / 4 | 3.20 | 5.06e+07 | 3.58e+07, 5.06e+07, 1.98e+07, 4.87e+07 |
| `golf_course_6` | `wtmetad_fv_obs` | wtmetad_fv | 5 | 6.0e+07 | 2 / 4 | 1.60 | inf | 2.01e+07, inf, inf, inf |
| `golf_course_6` | `trailsmd_density_obs` | density_check | 3 | 6.0e+07 | 0 / 4 | 0.33 | inf | inf, inf, inf, inf |

WTMetaD budget sensitivity in this harness (KM median of the last basin to be found):

| landscape | source | seeds | budget | max_hills | KM median first visit of last basin | mean found |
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
| `muller_brown` | `wtmetad_true_cvs` | 20 | 3 / 3 | wtmetad_final_bias | 0.543 [0.493, 0.565] | 0.023 [0.011, 0.037] | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.049 [0.044, 0.056] |
| `muller_brown` | `trailsmd_density_true` | 20 | 3 / 3 | riteweight | 2.338 [1.979, 2.924] | 0.030 [0.020, 0.078] | 3.000 [3.000, 3.000] | 1.500 [1.000, 2.000] | 0.100 [0.089, 0.114] |
| `muller_brown` | `trailsmd_fps_true` | 20 | 3 / 3 | riteweight | 2.217 [1.890, 2.858] | 0.020 [0.016, 0.033] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.250] | 0.140 [0.135, 0.154] |
| `muller_brown` | `trailsmd_density_obs` | 20 | 3 / 3 | riteweight | 2.269 [1.988, 2.848] | 0.027 [0.018, 0.060] | 3.000 [3.000, 3.000] | 1.500 [1.000, 2.000] | 0.102 [0.090, 0.107] |
| `muller_brown` | `plain_md` | 20 | 1 / 3 | riteweight | 0.618 [0.562, 0.748] | 0.024 [0.024, 0.025] | 1.000 [1.000, 1.000] | 1.000 [0.000, 3.250] | 0.959 [0.944, 0.963] |
| `muller_brown` | `least_counts` | 20 | 3 / 3 | riteweight | 2.306 [1.902, 2.758] | 0.024 [0.016, 0.031] | 3.000 [3.000, 3.000] | 1.000 [1.000, 2.000] | 0.119 [0.113, 0.129] |
| `wolfe_quapp` | `wtmetad_true_cvs` | 20 | 3 / 3 | wtmetad_final_bias | 0.419 [0.398, 0.462] | 0.265 [0.196, 0.324] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.250] | 0.125 [0.101, 0.154] |
| `wolfe_quapp` | `trailsmd_density_true` | 20 | 3 / 3 | riteweight | 0.568 [0.528, 0.614] | 0.172 [0.103, 0.233] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.217 [0.175, 0.269] |
| `wolfe_quapp` | `trailsmd_fps_true` | 20 | 3 / 3 | riteweight | 0.523 [0.506, 0.540] | 0.121 [0.082, 0.181] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.244 [0.223, 0.271] |
| `wolfe_quapp` | `trailsmd_density_obs` | 20 | 3 / 3 | riteweight | 0.555 [0.525, 0.619] | 0.149 [0.095, 0.190] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.223 [0.179, 0.247] |
| `wolfe_quapp` | `plain_md` | 20 | 1 / 3 | riteweight | 0.606 [0.464, 1.112] | 0.325 [0.325, 0.328] | 1.000 [1.000, 2.000] | 4.000 [1.000, 6.250] | 0.912 [0.009, 0.956] |
| `wolfe_quapp` | `least_counts` | 20 | 3 / 3 | riteweight | 0.469 [0.438, 0.575] | 0.147 [0.061, 0.225] | 3.000 [3.000, 3.000] | 1.000 [1.000, 1.000] | 0.229 [0.190, 0.238] |
| `hidden_barrier_mb` | `wtmetad_true_cvs` | 10 | 6 / 6 | wtmetad_final_bias | 2.120 [1.274, 2.534] | 0.203 [0.129, 0.236] | 6.000 [4.500, 6.000] | 0.000 [0.000, 0.000] | 0.072 [0.058, 0.079] |
| `hidden_barrier_mb` | `trailsmd_density_true` | 10 | 6 / 6 | riteweight | 2.248 [1.874, 2.780] | 0.167 [0.131, 0.191] | 6.000 [6.000, 6.000] | 6.000 [3.250, 6.000] | 0.114 [0.088, 0.137] |
| `hidden_barrier_mb` | `trailsmd_fps_true` | 10 | 6 / 6 | riteweight | 1.965 [1.417, 2.277] | 0.230 [0.179, 0.301] | 6.000 [6.000, 6.000] | 5.500 [2.250, 7.750] | 0.114 [0.066, 0.162] |
| `hidden_barrier_mb` | `trailsmd_density_obs` | 10 | 3 / 6 | riteweight | 1.774 [1.311, 2.374] | 0.606 [0.606, 0.618] | 3.000 [3.000, 3.000] | 2.000 [1.000, 2.750] | 0.189 [0.145, 0.213] |
| `hidden_barrier_mb` | `plain_md` | 10 | 2 / 6 | riteweight | 1.008 [0.860, 2.733] | 0.484 [0.271, 0.621] | 1.000 [1.000, 2.000] | 0.000 [0.000, 1.000] | 0.518 [0.014, 0.954] |
| `hidden_barrier_mb` | `least_counts` | 10 | 3 / 6 | riteweight | 1.500 [1.268, 2.151] | 0.606 [0.606, 0.624] | 3.000 [3.000, 3.000] | 2.000 [1.250, 2.750] | 0.170 [0.155, 0.192] |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs` | 10 | 3 / 3 | wtmetad_final_bias | 0.892 [0.862, 0.929] | 0.026 [0.020, 0.031] | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.750] | 0.070 [0.056, 0.076] |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | 10 | 3 / 3 | riteweight | 1.926 [1.446, 2.422] | 0.024 [0.016, 0.029] | 3.000 [3.000, 3.000] | 4.000 [3.000, 6.000] | 0.105 [0.097, 0.114] |
| `hidden_barrier_mb_control` | `trailsmd_fps_true` | 10 | 3 / 3 | riteweight | 1.624 [1.422, 1.952] | 0.022 [0.020, 0.049] | 3.000 [3.000, 3.000] | 6.000 [3.750, 8.750] | 0.097 [0.093, 0.098] |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | 10 | 3 / 3 | riteweight | 1.875 [1.630, 2.448] | 0.022 [0.016, 0.047] | 3.000 [3.000, 3.000] | 3.000 [1.250, 6.000] | 0.092 [0.083, 0.125] |
| `hidden_barrier_mb_control` | `plain_md` | 10 | 1 / 3 | riteweight | 0.987 [0.961, 1.060] | 0.022 [0.022, 0.024] | 1.000 [1.000, 1.000] | 1.000 [0.250, 2.500] | 0.941 [0.940, 0.945] |
| `hidden_barrier_mb_control` | `least_counts` | 10 | 3 / 3 | riteweight | 2.583 [2.121, 3.023] | 0.096 [0.026, 0.225] | 3.000 [3.000, 3.000] | 4.500 [2.000, 9.000] | 0.132 [0.019, 0.159] |
| `mechanism_switch` | `wtmetad_true_cvs` | 10 | 3 / 3 | wtmetad_final_bias | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.032 [0.022, 0.048] |
| `mechanism_switch` | `trailsmd_density_true` | 10 | 3 / 3 | riteweight | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.290 [0.253, 0.326] |
| `mechanism_switch` | `trailsmd_fps_true` | 10 | 3 / 3 | riteweight | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.311 [0.260, 0.329] |
| `mechanism_switch` | `trailsmd_density_obs` | 10 | 3 / 3 | riteweight | - | - | 3.000 [3.000, 3.000] | 0.000 [0.000, 0.000] | 0.312 [0.255, 0.386] |
| `mechanism_switch` | `plain_md` | 10 | 1 / 3 | riteweight | - | - | 1.000 [1.000, 1.750] | 0.000 [0.000, 0.000] | 0.944 [0.412, 0.947] |
| `mechanism_switch` | `least_counts` | 10 | 2 / 3 | riteweight | - | - | 2.000 [2.000, 2.750] | 0.000 [0.000, 0.000] | 0.101 [0.040, 0.610] |
| `many_basin` | `wtmetad_true_cvs` | 10 | 19 / 21 | wtmetad_final_bias | - | - | 4.000 [3.000, 4.000] | 25.000 [20.250, 32.000] | 0.034 [0.023, 0.044] |
| `many_basin` | `trailsmd_density_true` | 10 | 21 / 21 | riteweight | - | - | 0.000 [0.000, 0.000] | 27.000 [20.250, 35.500] | 0.017 [0.011, 0.025] |
| `many_basin` | `trailsmd_fps_true` | 10 | 20 / 21 | riteweight | - | - | 0.000 [0.000, 0.000] | 33.500 [30.500, 36.750] | 0.010 [0.006, 0.015] |
| `many_basin` | `trailsmd_density_obs` | 10 | 21 / 21 | riteweight | - | - | 0.000 [0.000, 0.000] | 11.000 [10.250, 23.250] | 0.015 [0.012, 0.016] |
| `many_basin` | `plain_md` | 10 | 15 / 21 | riteweight | - | - | 1.000 [0.000, 1.000] | 28.000 [26.250, 33.500] | 0.051 [0.002, 0.077] |
| `many_basin` | `least_counts` | 10 | 18 / 21 | riteweight | - | - | 0.000 [0.000, 0.750] | 30.500 [26.500, 34.500] | 0.009 [0.007, 0.024] |
| `embedded_switches` | `wtmetad_true_cvs` | 20 | 14 / 32 | wtmetad_final_bias | - | 0.820 [0.776, 0.832] | 13.500 [12.000, 15.000] | 0.000 [0.000, 0.000] | 0.090 [0.079, 0.107] |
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
vs exact. Right: per-run median |log10(k_hat/k_exact)| for FV atlas, plain-MD oracle and combos (the JSONs hold only this per-run score for FV, not per-edge
estimates, so a per-edge FV parity plot with CIs is **not** possible from the stored results; it needs a rerun that stores `fv_edge_table`).

![rates](figures/fig4c_rates_parity.png)

| landscape | method | runs with rate score | median per-run |log10 err| | mean coverage95 |
|---|---|---|---|---|
| `double_well_1d_h6` | `plain_md` | 5 | 0.057 | 1.00 |
| `double_well_1d_h6` | `fv_atlas_obs` | 5 | 0.070 | 1.00 |
| `double_well_1d_h6` | `fv_atlas_true` | 5 | 0.050 | 1.00 |
| `muller_brown_hot` | `plain_md` | 5 | 0.045 | 0.90 |
| `muller_brown_hot` | `fv_atlas_obs` | 5 | 0.052 | 0.90 |
| `muller_brown_hot` | `fv_atlas_true` | 5 | 0.050 | 0.90 |
| `muller_brown_hot` | `wtmetad_fv` | 5 | 0.058 | 0.80 |
| `muller_brown_hot` | `wtmetad_fv_obs` | 5 | 0.024 | 0.90 |
| `hidden_barrier_mb_control` | `plain_md` | 2 | 0.214 | 0.75 |
| `hidden_barrier_mb_control` | `fv_atlas_obs` | 1 | 0.271 | 1.00 |
| `hidden_barrier_mb_control` | `fv_atlas_true` | 2 | 0.123 | 1.00 |
| `hidden_barrier_mb_control` | `wtmetad_fv` | 1 | 0.214 | 1.00 |
| `hidden_barrier_mb_control` | `wtmetad_fv_obs` | 3 | 0.177 | 1.00 |
| `hidden_barrier_mb` | `plain_md` | 5 | 0.091 | 0.90 |
| `hidden_barrier_mb` | `fv_atlas_true` | 5 | 0.141 | 1.00 |
| `hidden_barrier_mb` | `wtmetad_fv` | 5 | 0.109 | 1.00 |
| `mechanism_switch` | `plain_md` | 1 | 0.340 | 1.00 |
| `mechanism_switch` | `fv_atlas_obs` | 1 | 0.025 | 1.00 |
| `mechanism_switch` | `fv_atlas_true` | 1 | 0.221 | 1.00 |
| `mechanism_switch` | `wtmetad_fv` | 1 | 0.231 | 1.00 |
| `mechanism_switch` | `wtmetad_fv_obs` | 1 | 0.385 | 0.50 |
| `embedded_switches` | `plain_md` | 4 | 0.440 | 0.16 |
| `embedded_switches` | `fv_atlas_true` | 4 | 0.118 | 0.90 |

Plain-MD oracle parity, coverage of the exact rate by the Poisson CI, per landscape:

| landscape | edge-seeds (n>=5) | exact k inside Poisson 95% CI | median log10(k_hat/k_exact) |
|---|---|---|---|
| `double_well_1d_h6` | 10 | 10/10 | +0.001 |
| `muller_brown_hot` | 10 | 9/10 | +0.041 |
| `hidden_barrier_mb_control` | 4 | 3/4 | +0.217 |
| `hidden_barrier_mb` | 9 | 8/9 | +0.036 |
| `embedded_switches` | 255 | 47/255 | +0.427 |
| `mechanism_switch` | 1 | 1/1 | +0.340 |

Discussion: on the landscapes where plain MD sees many events (DW h6, muller_brown_hot) FV and plain-MD oracle rates have the same accuracy
(median error about 0.05 dex, coverage 0.9-1.0); FV adds the exit-rate machinery but no accuracy gain over a long plain-MD run **at equal total steps**
(FV's benefit would be wall-clock parallelism, which these step-counted tables cannot show). Error exceeds the 0.15 dex gate on `hidden_barrier_mb_control`
(FV obs 0.27, FV true 0.12, plain MD 0.21) and `mechanism_switch` (FV true 0.22). The plain-MD oracle is badly biased on `embedded_switches`
(lumped cores are not exact there), so that row is not a clean accuracy reference.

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
~10x (log10 ratio -0.97, 5/5 runs) and the combination with observed features does not repair that (-0.83). No false certificate in 0 of the evaluable runs
(see gate E table for the pooled count), but this is a statement about one landscape plus runs that correctly refused. Certification is **not validated** beyond
`muller_brown_hot`.

### 4e. Gates

| gate | criterion (spec section 6) | measured | verdict | evidence |
|---|---|---|---|---|
| A1 | FV lambda within 15% of exact Dirichlet lambda1 (DW, two Omega); Del Moral vs kill estimators within 5% | unit test (tests/atlas); no result JSON | PASS (commit 99a8a99) | git log 99a8a99 |
| A2 | committed k on DW h=5 within 30% of exact basin_rates | unit test; no result JSON | PASS (commit e52ed76) | git log e52ed76 |
| B | muller_brown_hot, 3 seeds @6e7: all basins, |log10 err| <= 0.15, coverage >= 0.7, certified, invariance | found [3, 3, 3]/3; err median 0.020 (max 0.072); coverage 1.00; certified 3/3; c_omega invariance PASS (min 0.83) | PASS | fv_gateB_6e7, fv_invariance_quick |
| C | hidden_barrier_mb flagged in >= 70% seeds, control <= 10% | nonstationary flag, hidden_barrier_mb: obs 0/5, true 1/5; control: obs 0/5, true 0/5 | FAIL (hidden-coordinate claim dropped) | fv_full |
| E | false-cert <= 10% pooled; median log10(p_claim/p_true) >= 0 | 0/50 false certs; 10 runs certified, all on ['muller_brown_hot']; median log10 ratio (p_true > 1e-9, n=19) +0.05; obs only (n=9) -0.94 | PASS formally; evidence weak (one landscape; obs variant not conservative) | fv_full, wtmetad_fv |
| D | OpenMM FV rate within 2 sigma of toy, D within 5% | parity tests in 8ae9af2 only; no FV-on-OpenMM benchmark in results/ | not benchmarked (tests only) | git log 8ae9af2 |

### 4f. Combined protocol vs each alone

![combined](figures/fig4f_combined.png)

| landscape | method | seeds | budget | mean basins found / total | min found | median rate err | certified |
|---|---|---|---|---|---|---|---|
| `hidden_barrier_mb` | `wtmetad_true_cvs` | 5 | 1e+08 | 6.00 / 6 | 6 | - | n/a |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs` | 5 | 4e+07 | 3.00 / 3 | 3 | - | n/a |
| `muller_brown_hot` | `wtmetad_true_cvs` | 5 | 6e+07 | 3.00 / 3 | 3 | - | n/a |
| `golf_course_6` | `wtmetad_true_cvs` | 5 | 6e+07 | 0.60 / 4 | 0 | - | n/a |
| `mechanism_switch` | `wtmetad_true_cvs` | 5 | 1e+08 | 3.00 / 3 | 3 | - | n/a |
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

| landscape | method | seeds | budget | basins found (median) | mean found |
|---|---|---|---|---|---|
| `anisotropic_mb` | `plain_md` | 20 | 2.5e+06 | 1 / 3 | 1.25 |
| `anisotropic_mb` | `wtmetad_true_cvs` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `anisotropic_mb` | `fps` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `anisotropic_mb` | `least_counts` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `anisotropic_mb` | `pathgennie_escape` | 20 | 2.5e+06 | 1 / 3 | 1.20 |
| `curved_valley` | `plain_md` | 10 | 8.0e+06 | 1 / 2 | 1.10 |
| `curved_valley` | `wtmetad_true_cvs` | 10 | 8.0e+06 | 2 / 2 | 2.00 |
| `curved_valley` | `fps` | 10 | 8.0e+06 | 2 / 2 | 2.00 |
| `curved_valley` | `least_counts` | 10 | 8.0e+06 | 2 / 2 | 2.00 |
| `curved_valley` | `pathgennie_escape` | 10 | 8.0e+06 | 2 / 2 | 1.70 |
| `embedded_switches` | `plain_md` | 20 | 1.5e+06 | 6 / 32 | 5.75 |
| `embedded_switches` | `wtmetad_true_cvs` | 20 | 1.5e+06 | 14 / 32 | 14.05 |
| `embedded_switches` | `fps` | 20 | 1.5e+06 | 6 / 32 | 6.80 |
| `embedded_switches` | `least_counts` | 20 | 1.5e+06 | 6 / 32 | 5.60 |
| `embedded_switches` | `pathgennie_escape` | 20 | 1.5e+06 | 6 / 32 | 6.65 |
| `embedded_switches` | `trailsmd_density_obs` | 20 | 1.5e+06 | 5 / 32 | 5.10 |
| `embedded_switches` | `trailsmd_density_true` | 20 | 1.5e+06 | 15 / 32 | 15.05 |
| `embedded_switches` | `trailsmd_fps_true` | 20 | 1.5e+06 | 19 / 32 | 19.10 |
| `entropic_maze` | `plain_md` | 20 | 1.0e+06 | 4 / 4 | 3.65 |
| `entropic_maze` | `wtmetad_true_cvs` | 20 | 1.0e+06 | 4 / 4 | 4.00 |
| `entropic_maze` | `fps` | 20 | 1.0e+06 | 4 / 4 | 3.95 |
| `entropic_maze` | `least_counts` | 20 | 1.0e+06 | 4 / 4 | 4.00 |
| `entropic_maze` | `pathgennie_escape` | 20 | 1.0e+06 | 4 / 4 | 4.00 |
| `golf_course_10` | `plain_md` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `wtmetad_true_cvs` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `fps` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `least_counts` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_10` | `pathgennie_escape` | 10 | 2.5e+06 | 0 / 4 | 0.00 |
| `golf_course_6` | `plain_md` | 20 | 2.5e+06 | 0 / 4 | 0.20 |
| `golf_course_6` | `wtmetad_true_cvs` | 20 | 2.5e+06 | 0 / 4 | 0.20 |
| `golf_course_6` | `fps` | 20 | 2.5e+06 | 0 / 4 | 0.25 |
| `golf_course_6` | `least_counts` | 20 | 2.5e+06 | 0 / 4 | 0.15 |
| `golf_course_6` | `pathgennie_escape` | 20 | 2.5e+06 | 0 / 4 | 0.10 |
| `hidden_barrier_mb` | `plain_md` | 20 | 2.5e+06 | 1 / 6 | 1.40 |
| `hidden_barrier_mb` | `wtmetad_true_cvs` | 20 | 2.5e+06 | 6 / 6 | 5.70 |
| `hidden_barrier_mb` | `fps` | 20 | 2.5e+06 | 3 / 6 | 2.65 |
| `hidden_barrier_mb` | `least_counts` | 20 | 2.5e+06 | 3 / 6 | 3.15 |
| `hidden_barrier_mb` | `pathgennie_escape` | 20 | 2.5e+06 | 1 / 6 | 1.25 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | 10 | 2.5e+06 | 3 / 6 | 3.30 |
| `hidden_barrier_mb` | `trailsmd_density_true` | 10 | 2.5e+06 | 6 / 6 | 6.00 |
| `hidden_barrier_mb` | `trailsmd_fps_true` | 10 | 2.5e+06 | 6 / 6 | 6.00 |
| `hidden_barrier_mb_control` | `plain_md` | 20 | 2.5e+06 | 1 / 3 | 1.40 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `fps` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `least_counts` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `pathgennie_escape` | 20 | 2.5e+06 | 3 / 3 | 2.45 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | 10 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | 10 | 2.5e+06 | 3 / 3 | 3.00 |
| `hidden_barrier_mb_control` | `trailsmd_fps_true` | 10 | 2.5e+06 | 3 / 3 | 3.00 |
| `many_basin` | `plain_md` | 20 | 1.5e+06 | 15 / 21 | 14.85 |
| `many_basin` | `wtmetad_true_cvs` | 20 | 1.5e+06 | 19 / 21 | 18.90 |
| `many_basin` | `fps` | 20 | 1.5e+06 | 21 / 21 | 21.00 |
| `many_basin` | `least_counts` | 20 | 1.5e+06 | 18 / 21 | 18.05 |
| `many_basin` | `pathgennie_escape` | 20 | 1.5e+06 | 16 / 21 | 16.55 |
| `many_basin` | `trailsmd_density_obs` | 10 | 1.5e+06 | 21 / 21 | 20.90 |
| `many_basin` | `trailsmd_density_true` | 10 | 1.5e+06 | 21 / 21 | 21.00 |
| `many_basin` | `trailsmd_fps_true` | 10 | 1.5e+06 | 20 / 21 | 20.20 |
| `mechanism_switch` | `plain_md` | 10 | 1.0e+07 | 1 / 3 | 1.30 |
| `mechanism_switch` | `wtmetad_true_cvs` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `fps` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `least_counts` | 10 | 1.0e+07 | 2 / 3 | 2.10 |
| `mechanism_switch` | `pathgennie_escape` | 10 | 1.0e+07 | 1 / 3 | 1.30 |
| `mechanism_switch` | `trailsmd_density_obs` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `trailsmd_density_true` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `mechanism_switch` | `trailsmd_fps_true` | 10 | 1.0e+07 | 3 / 3 | 3.00 |
| `muller_brown` | `plain_md` | 20 | 2.5e+06 | 1 / 3 | 1.20 |
| `muller_brown` | `wtmetad_true_cvs` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `fps` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `least_counts` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `pathgennie_escape` | 20 | 2.5e+06 | 3 / 3 | 2.30 |
| `muller_brown` | `trailsmd_density_obs` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `trailsmd_density_true` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `muller_brown` | `trailsmd_fps_true` | 20 | 2.5e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `plain_md` | 20 | 1.2e+06 | 1 / 3 | 1.60 |
| `wolfe_quapp` | `wtmetad_true_cvs` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `fps` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `least_counts` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `pathgennie_escape` | 20 | 1.2e+06 | 3 / 3 | 2.90 |
| `wolfe_quapp` | `trailsmd_density_obs` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `trailsmd_density_true` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
| `wolfe_quapp` | `trailsmd_fps_true` | 20 | 1.2e+06 | 3 / 3 | 3.00 |
