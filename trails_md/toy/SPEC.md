# trails_md.toy -- Phase 0 specification (formerly swarmlab)

Pure NumPy/SciPy lab for testing enhanced-sampling ideas on toy landscapes with
exact ground truth, before anything is ported to Trails-MD. Plan:
https://claude.ai/artifact/X37EtfQK3qRf5HGyyPNwLX (sections "Landscape zoo and
metrics" and "Work plan", Phase 1 = this spec).

Rules for every module
- Python >= 3.10, numpy + scipy only (pytest for tests). No torch, no MD engines.
- Vectorised over walkers: never loop over walkers in Python inside a time step.
- Every random draw goes through an explicit `numpy.random.Generator` argument.
- Tests in `tests/toy/`, run with `PYTHONPATH=. pytest -q tests/toy`
  from the repo root. The full suite must finish in < 3 minutes on 4 CPUs.
- (Historical: written when the lab lived in `swarmlab/`; it now lives in `trails_md/toy/`.).
- The interface is `trails_md/toy/landscapes/base.py`; do not change it without
  saying why in your final report.

## A. Landscapes (`trails_md/toy/landscapes/`) and dynamics (`trails_md/toy/dynamics/`)

Landscapes (each a `Landscape` subclass; choose kT so the main barriers are
8–12 kT unless stated; each must implement energy, gradient, basin_of, truth,
start_state; minima/saddles of d<=3 landscapes may be filled by the truth
solvers in part B — import `trails_md.toy.truth` lazily if you need them, or
hard-code values you verify by Newton refinement in a test):

1. `MullerBrown` (2-D) and `WolfeQuapp` (2-D). Same forms as
   `trails_md/toy/potentials.py` on branch origin/pr/committor-validation.
2. `HiddenBarrierMB` (3-D): MB in (x, y) plus a double well in z (barrier
   ~8 kT). A Gaussian wall (height >= 15 kT) sits on MB's saddle between
   basins A and the intermediate C unless z is in its "open" well: wall height
   multiplied by a smooth sigmoid of z. `observe` returns (x, y) only;
   `true_cvs` returns (x, y, z); truth.slow_coordinates = [2].
   Also `HiddenBarrierMBControl`: same but z is a single harmonic well and no
   wall (negative control; slow_coordinates = []).
3. `MechanismSwitch` (4-D): A -> I needs a transition in (x1, x2); I -> B needs
   one in (x3, x4), and the (x3, x4) barrier is low only when (x1, x2) is in I
   (multiplicative coupling). Three basins A, I, B. observe = all 4.
4. `GolfCourse(d=6)` and `GolfCourse(d=10)`: soft quartic walls confining a
   unit box, flat inside, with 4 small deep Gaussian wells (depth ~10 kT,
   width ~0.04) at fixed random positions (seeded). Start in the box centre.
   Basins = the 4 wells (label by distance < 2*width) plus label -1 elsewhere.
5. `EntropicMaze` (2-D): smooth walls (sum of tanh or Gaussian ridges) forming
   corridors with 2 dead ends and one narrow bottleneck before the goal
   chamber; energy differences small (<= 2 kT) so barriers are entropic.
6. `ManyBasin(d=5, n_wells=24, seed)`: sum of negative Gaussians (depths 6–14
   kT, widths varied) on a weak confining quartic, plus 3 high Gaussian bumps
   (+40 kT) placed on direct lines between some wells, so walkers should go
   around rather than over them. Minima found by multistart local
   minimisation (scipy L-BFGS) in the constructor or lazily; basin_of by
   gradient descent (vectorised, fixed number of steps) to the nearest
   minimum. Saddles/edges: None.
7. `CurvedValley` (2-D): two basins joined by a narrow curved (banana) valley.
8. `AnisotropicMB` (2-D): MB with a position-dependent, anisotropic D(x)
   (e.g. eigenvalues varying 5x across the surface, rotated principal axes);
   implement `diffusion` and an exact `div_diffusion` (test it by finite
   differences).
9. `EmbeddedSwitches` (latent 5-D, observed 300 features): 4 independent local
   double wells (barriers 4, 6, 8, 10 kT) + 1 global double well (8 kT) in the
   latent space; observe = fixed seeded nonlinear map to 300 features
   (sigmoidal noisy copies, plus 20 features from 10 slow but irrelevant
   free-diffusion coordinates in a box — add those 10 coordinates to the
   latent state, so dim = 15) as in the handoff doc §11.3. 32 basins = 2^5;
   basin_of from the signs of the 5 switch coordinates; edges = single flips.

Dynamics (`trails_md/toy/dynamics/`):
- `overdamped_step(land, x, dt, rng, extra_force=None)` — Euler–Maruyama, Ito,
  with drift -beta D grad V + div D, noise sqrt(2 dt) * chol(D(x)). When the
  landscape has constant diffusion, use the cheap path.
- `baoab_step(land, x, v, dt, gamma, mass, rng, extra_force=None)` —
  underdamped Langevin (Leimkuhler–Matthews BAOAB), friction gamma.
- `run(land, x0, n_steps, dt, rng, scheme="overdamped"|"baoab", v0=None,
  stride=1, gamma=..., mass=1.0, extra_force=None)` -> `Segment` dataclass with
  `x` (n_walkers, n_frames, d), `v_final`, `n_steps` (per walker). Frame 0 is
  x0. `extra_force(x) -> (n, d)` lets bias methods add forces.
- `ToyEngine(land, scheme, dt, gamma=None)` mirroring PathGennie's Engine
  protocol but batched: `run_swarm(x0s, v0s|None, n_steps, rng, stride,
  randomize_velocities=True)` returns a Segment; for BAOAB, fresh
  Maxwell–Boltzmann velocities when randomize_velocities. Count every
  integrated step in `engine.steps_used` (the budget currency).

Tests: gradient vs finite differences for every landscape at 50 random points
(rtol 1e-5); div_diffusion vs finite differences; Boltzmann check: long
overdamped and BAOAB runs on a 1-D double well (make a tiny `DoubleWell1D`
landscape for tests) reproduce the exact marginal (histogram, total variation
< 0.03); BAOAB velocity variance = kT/m within 2 %; reproducibility with a
fixed seed.

## B. Exact ground truth (`trails_md/toy/truth/`)

For d <= 3 by a grid generator; for separable high-D landscapes by
composition. Functions take a Landscape and return arrays on the grid.

- `GridGenerator(land, n_per_dim, bounds=None)`: sparse generator L of a
  nearest-neighbour Markov jump process that satisfies detailed balance with
  exp(-V/kT) and converges to the Fokker–Planck generator with the
  landscape's D(x) (use the symmetric form: rate i->j = (D_ij_edge / h^2) *
  exp(-(V_j - V_i) / 2kT), D on the edge = arithmetic mean of the diagonal
  component along that axis; off-diagonal D may be ignored for the grid —
  document this; AnisotropicMB should then use a D that is diagonal in x, y
  for exactness of the reference). Reflecting boundaries.
- `stationary(gen)`, `committor(gen, A_mask, B_mask)`,
  `mfpt(gen, target_mask)`, `basin_partition(gen)` (steepest-descent
  watershed on the grid, merging basins whose barrier to a neighbour is < 1
  kT), `minima_and_saddles(land, gen)` (grid candidates refined by Newton on
  the analytic gradient with a finite-difference Hessian; classify by Hessian
  index; label saddle `connects` by following ± the unstable eigenvector by
  gradient descent), `basin_rates(gen, partition)` (rate matrix between
  basins from the exact MFPT / committor flux, i.e. transition-path-theory
  rates), `exit_eigenpair(gen, basin_mask)`: principal Dirichlet eigenvalue
  lambda1 and eigenfunction u1 of the generator restricted to the basin
  (killed on exit), plus the exit-point distribution over the basin boundary
  (flux of the quasi-stationary distribution), and the exit probability per
  neighbouring basin.
- Composition for separable landscapes (`EmbeddedSwitches`): truth from 1-D
  pieces (rates of independent switches; basins as products).

Tests against closed forms: free diffusion on an interval (committor linear;
MFPT = L^2/(2D) for reflecting/absorbing ends; Dirichlet lambda1 =
D pi^2 / L^2 for both ends absorbing); harmonic well stationary density;
1-D double well rate vs Kramers (agree within 10 % at barrier 10 kT);
grid-convergence test (committor at the MB saddle changes < 0.02 between two
resolutions); stationary distribution reproduces Boltzmann exactly.

## C. Harness, metrics, baselines (`trails_md/toy/harness/`, `trails_md/toy/baselines/`)

- `Record`: append-only log of segments: for each segment its walker id,
  parent (segment id, frame index), start step in the global budget, frames
  (latent x, kept for scoring only) and observed features. Methods only ever
  see observed features.
- Budget: total integrated steps across all walkers (`engine.steps_used`);
  every method (including probe/certification costs later) is charged.
- Metrics (in `trails_md/toy/harness/metrics.py`), from a Record + Landscape:
  first-visit step per true basin; number of basins found at budget;
  Kaplan–Meier estimator over seeds with right-censoring; edge recall
  (observed transitions between basin labels within a segment, or across
  parent->child at the same frame, vs truth.edges); revisit fraction = share
  of budget spent in basins discovered more than 20 % of the budget earlier;
  fraction of effort with energy_above_min > cap (default 30 kT);
  connected-lineage check between two basins.
- Baselines (each a function `run_<name>(land, budget_steps, rng, **params)`
  returning a Record):
  `plain_md` (N independent walkers), `least_counts` (grid in observed
  features, respawn from least-visited cells), `fps` (farthest-point
  respawn), `pathgennie_escape` (swarm of N tau1 trials from the anchor,
  softmax on distance from start in observed features, continue tau2; restart
  from a new anchor when stuck — mirror PathGennie's `EscapeMetric`), and
  `wtmetad_true_cvs` (well-tempered metadynamics with Gaussians on
  `true_cvs`, bias factor 10, bias as `extra_force`; reference method).
  Use overdamped dynamics by default; every baseline must also run with BAOAB.
- `trails_md/toy/bench.py`: CLI `python -m trails_md.toy.bench --landscapes ... --methods
  ... --seeds 20 --budget ...` writing one JSON per (landscape, method, seed)
  and a summary table (median first-visit per basin, basins at budget, edge
  recall, revisit, above-cap) to `benchmarks/toy/results/`. Parallel over seeds
  with multiprocessing.
