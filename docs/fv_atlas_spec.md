# Spec: Fleming–Viot swarm, lineage weights, state atlas with certified exits, toy + PathGennie-OpenMM runners (Trails-MD)

Written by an Opus planning agent on 10 Dec 2026 for the coding agent. Repos: /home/claude/Trails-MD (branch claude/project-thread-96qjl2, base 43478d0), /home/claude/PathGennie (main 827ffd5; feature branch claude/project-thread-96qjl2 to be created).

## 0. What will and will not work (measured)

| landscape | exact mean residence of start basin (steps) | current bench budget | plain MD basins found |
|---|---|---|---|
| DoubleWell1D h=6 | 1.6e5 | – | – |
| muller_brown kT=1 | 1.2e7 (A) | 2.5e6 | 1/3 |
| muller_brown kT=1.5 | 5.6e5 (A), 7.3e4 | – | – |
| hidden_barrier_mb (3D grid n=40: 4 kinetic basins) | 4.4e6 / 2.4e6 / 3.5e6 / 4.3e5 | 2.5e6 | 1/6 |
| mechanism_switch (reduced (u,p) grid) | 2.9e7 (A), 2.4e6 (I), 3.7e6 (B) | 1e7 | 1/3 |

ToyEngine: 0.5–7 M walker-steps/s/core (N=64–512). hidden_barrier_mb 3D truth grid ≈ 2 min.

1. FV/ParRep is parallel in time: speed-up is wall-clock across N replicas, not fewer force evaluations. On states-found-per-force-eval it will lose to WTMetaD-on-true-CVs and FPS on barriers ≥ 8 kT. Defensible claims only: calibrated rates with error bars, calibrated "done" certificates, both at plain-MD cost with N-fold wall-clock parallelism.
2. Current bench budgets are 10–50x too small for unbiased rate methods; FV runs and their comparison baselines use a separate larger budget table (§4).
3. Certification needs per-state exposure ≥ ln(1/δ)/k_min. On many_basin (wells to 14 kT) and the 10 kT switch of embedded_switches it should correctly report "not certified". Calibration judged on runs that certify plus conservatism of claimed escape probability on all runs.

Differentiation: Devergne–Kostic–Pontil–Parrinello PNAS 2026 and iMapD/AdaptiveBandit find states/paths but give no rates with uncertainty and no completeness statement. Ours gives per state: QSD exit statistics (Binder–Lelièvre–Simpson 2015 generalized ParRep/FV), harmonic-free per-edge rates with Gamma posteriors, TAMMBER-style (Swinburne–Perez 2018) unseen-rate posterior, atlas-level bound on probability of leaving the known atlas within horizon T_h.

Pitfalls as requirements: all rate/Kramers checks overdamped; under BAOAB branching copies velocities. FV genealogy is NOT an estimator of φ₁ or committors: lineage is provenance only; FV weights are empirical-QSD weights (say so in docstrings). Decorrelation time estimated (Gelman–Rubin over FV walkers), never assumed. Roux-2021-style invariance: rates must not change with sync interval, burn-in (τ_dec vs 2τ_dec), Ω size c_Ω, check_every.

Decision: separate atlas driver outside TrailsMD.run_iteration (core loop = fixed-length segments, disk write + featurize per iteration, one global swarm, spawner returns indices only; FV atlas needs variable-length run_until, synchronous commit probes, several persistent per-state populations, cross-state budget allocation). Single-state discrete-time FV does fit the WE-like contract, so spawners/fleming_viot.py holds the FV kernel plus an optional core adapter (task 11).

## 1. Setup (task 0)
- Trails-MD stays on claude/project-thread-96qjl2.
- PathGennie: `git checkout -b claude/project-thread-96qjl2 main`.
- `pip install openmm`; `pip install -e /home/claude/PathGennie --no-deps`.
- openmm/pathgennie imported lazily only inside runner and openmm_toys modules; tests/toy/test_import_light.py must still pass; toy baselines import FV/atlas lazily in run_fv_atlas.
- Tests: `PYTHONPATH=. pytest -q tests/toy tests/atlas`; @pytest.mark.slow tests each < 30 s; OpenMM tests importorskip("openmm"), importorskip("pathgennie").

## 2. Files and data structures

### 2.1 Lineage weights (task 1)
trails_md/paths.py FrameRef: append `weight: float | None = None`, `weight_kind: str | None = None` ("we","fv_qsd","fv_dephase","fv_probe","settle",None). to_dict emits both; from_dict uses .get. `build_frame_records(..., walker_weights=None, weight_kind=None)`: every frame of walker w gets walker_weights[w].

trails_md/core.py run_iteration: before spawner.sample, `w = getattr(self.spawner, "weights", None)`; if not None and len matches live walkers after _live_walker_indices filtering (index by those), pass walker_weights=w, weight_kind="we"; else None. No other core change.

trails_md/toy/harness/record.py SegRec: append `weight: float = 1.0`, `kind: str = "md"` ("settle"|"fv_dephase"|"fv_qsd"|"fv_probe"|"md"), `state: int = -1`, `end_event: str = ""` ("exit"|"budget"|"stop"|""). Record.add_swarm(..., weights=None, kinds=None, states=None, end_events=None). Record.stacked() also returns stat_w (per-frame statistical weight) and kind; existing key `w` keeps its budget meaning.

FV weight semantics: at each sync each alive walker has weight 1/N_alive in the empirical QSD of Ω; probe frames 0; settle frames 1/N; branched child's segment parent = (survivor seg id, survivor frame at branch time).

Tests (tests/test_paths_weights.py, tests/toy/test_harness.py): roundtrip with weight; old dict loads with weight None; build_frame_records with [0.25,0.75] gives matching per-frame weights; SegRec created positionally by old code still works.

### 2.2 Exact rate references (task 2): trails_md/toy/truth/rates.py
```python
@dataclass
class RateTruth:
    K: np.ndarray        # (Kn,Kn) core-to-core rate matrix (basin_rates convention), 1/time
    label_of: Callable[[np.ndarray], np.ndarray]  # latent (n,d) -> kinetic basin label
    start: int
    pop: np.ndarray
    name: str
def rate_truth(land, cache_dir: Path | None = None) -> RateTruth | None
def p_escape_true(rt, discovered: set[int], T_h: float, start=None) -> float
    # 1 - sum_{j in D} [expm(K[D,D]*T_h)]_{start,j}; K[D,D] keeps full diagonals (leak to undiscovered)
```
Dispatch: double_well_1d → GridGenerator(land,800); muller_brown(+hot) → grid 150; hidden_barrier_mb and _control → 3D grid n=40 (~2 min), cache K/labels/pop npz under benchmarks/toy/cache/<name>.npz; mechanism_switch → reduced 2D landscape in (u,p)=((x1+x2)/√2,(x3+x4)/√2), v=q=0 (exact: v,q decoupled harmonics, orthonormal rotation, isotropic D), grid 200, bounds [-2,2]², label_of x→(u,p)→gen.locate→partition label; embedded_switches → ProductTruth([DoubleWell1D(h=h_i)...], n_per_dim=400, coords=[(0,),...,(4,)]), label_of=pt.label_of (z omitted); golf_course_*, many_basin → None.

Tests: DW h=6 K equals basin_rates; mechanism_switch truth has 3 kinetic basins and label_of of 3 truth().minima gives 3 distinct labels; embedded_switches flip rate of switch 0 equals 1D DW(h=4) rate (rtol 1e-6); p_escape_true with D=all basins = 0.

### 2.3 Swarm runners (task 3)
trails_md/runners/base.py:
```python
@dataclass
class RunUntilResult:
    handles: list; steps: np.ndarray; stopped: np.ndarray
    feats: np.ndarray   # (n,m) features at returned state (exit point if stopped)
    seg_ids: list[int]
class BudgetExhausted(RuntimeError): ...
class SwarmRunner(Protocol):
    dt: float; kT: float; steps_used: int; budget: int; record: Record
    def new_walkers(self, latent_or_coords, n) -> list
    def clone(self, h)                       # copies positions AND velocities
    def features(self, hs) -> np.ndarray     # (n,m) features the method may see
    def latent(self, hs) -> np.ndarray       # (n,d) scoring only
    def run_until(self, hs, max_steps, stop_fn, rng, check_every=10, record_stride=None,
                  parents=None, kind="md", state=-1, weights=None) -> RunUntilResult
    def release(self, hs) -> None
```
stop_fn: (n_active,m) features → bool array. Budget charged exactly for steps integrated (active walkers only). If remaining budget < n_active×check_every, raise BudgetExhausted after recording what ran.

trails_md/toy/dynamics/engine.py add
`run_until(self, x0s, v0s, max_steps, rng, stop_fn, check_every=10, stride=None, feature_fn=None) -> (x_final, v_final|None, steps, stopped, frames, frame_steps)`: chunks of check_every over the active subset only via `run_swarm(x_act, v_act, check_every, rng, stride=check_every, randomize_velocities=False)`; after each chunk evaluate stop_fn(feature_fn(x_act)); stopped walkers freeze; stop at max_steps; steps_used increments only via run_swarm.

trails_md/runners/toy.py: `ToySwarmRunner(land, budget, rng, feature="observed"|"true", scheme="overdamped", dt=None, gamma=None, record=None)`. Handles = int ids into dict id→(x,v). Features = land.observe or land.true_cvs. new_walkers draws MB velocities for BAOAB. run_until writes one SegRec per walker, frames every record_stride (default 10×check_every) plus final frame, with kind/state/weight/end_event.

Tests (tests/toy/test_runners.py): DW h=4, stop feats[:,0]>0, N=64, max 20000, check_every 10, seed 0: stopped walkers have final x>0; steps multiple of 10; non-stopped steps==20000; steps_used==steps.sum(). BAOAB: clone copies v exactly; consecutive run_until calls continue v. Budget 1000 with 64×100 steps → BudgetExhausted, steps_used ≤ 1000.

### 2.4 State domain (task 4): trails_md/atlas/state.py
```python
@dataclass
class StateDomain:
    mu; P (m,k top-k PCA dirs); lam (k,) floored; sres2 (mean sq residual, floored; 0 if k==m)
    r2 (Omega: d2<=r2); r2_core (default r2/4)
    def d2(self, F)   # sum z_i^2/lam_i + ||res||^2/sres2
    def contains(self, F); def in_core(self, F); to_dict/from_dict
def fit_state_domain(F, c_omega=2.0, k_max=5, q=0.99, var_floor_rel=1e-3) -> StateDomain
    # k=min(k_max,m); lam floored at var_floor_rel*mean(lam); r2 = c_omega*quantile_q(d2(F))
```
Residual term catches exits along directions outside top-k (essential for 300-D features). Tests (tests/atlas/test_state.py): 5000 Gaussian samples m=3: mean d2 of fresh samples 3±0.15; c_Ω=1,q=0.99 → fraction outside 0.010±0.004. m=300 rank-5 signal + isotropic noise 0.01: 10σ_res displacement orthogonal to P → contains False. to_dict/from_dict exact.

### 2.5 FV kernel (task 4): trails_md/spawners/fleming_viot.py
```python
@dataclass
class FVPopulation:
    state_id; handles (N slots); seg_refs list[(seg id, frame)]
    phase="dephase"  # -> "qsd"
    t_dephase=0.0; t_qsd=0.0 (exposure T_s, alive walker-time); n_kill_qsd=0
    log_survival=0.0  # sum over QSD syncs of log(N_alive_end/N)
    t_sync_qsd=0.0    # physical time in QSD syncs (per walker)
    batch_kills: list[int]; batch_T: list[float]  # per batch of B=10 syncs
    gr_buf: list[np.ndarray]; tau_dec=None; flags: set[str]
@dataclass
class KillInfo: slot; handle; feats; steps_into_sync; seg_ref; phase
def fv_sync(pop, runner, domain, rng, sync_steps=100, check_every=10) -> list[KillInfo]
    # run_until(all slots, sync_steps, stop=~domain.contains); exposure += steps*dt per walker (killed: pre-exit steps only);
    # killed slots refilled by runner.clone(uniform survivor at END of sync); child parent = survivor's last frame;
    # all N killed: restore previous snapshot, flag "all_killed", halve sync_steps. killed fraction > 0.1: flag "coarse_sync",
    # halve sync_steps (floor check_every). Killed handles returned (not released) -> driver turns them into probes.
def gelman_rubin(buf) -> np.ndarray   # (W,N,n_obs) -> R-hat per observable
def fv_observables(domain, F) -> np.ndarray   # (N,3): d2, z_1, z_2
def lambda_estimates(pop, dt) -> dict  # lam = n_kill_qsd/t_qsd with Gamma CI; lam_dm = -log_survival/t_sync_qsd; dispersion
class FlemingViotSpawner(Spawner)  # task 11 optional
```
Decorrelation (BLS 2015): push fv_observables every sync; once W=20 snapshots, enter QSD when R̂<1.1 for all observables at 2 consecutive syncs; tau_dec = t_elapsed. Dephase kills recorded phase "dephase", used for discovery, excluded from rates. Cap dephase_max_syncs=300 → flag not_decorrelated, switch anyway.

Tests (tests/toy/test_fleming_viot.py), overdamped DW1D dt=5e-4 seed 0, Ω by hand via stub HalfLine(b) contains=x<b:
1. h=4, Ω={x<0}, N=100, sync 100, check_every 1, until n_kill_qsd≥400: lam within 15% of exit_eigenpair(GridGenerator(land,800), x<0).lam1 (exact 0.1182).
2. lam_dm/lam ∈ [0.95,1.05].
3. Ω={x<-0.3}, check_every 1: within 15% of exact lam1 for that mask.
4. Lineage: every branched segment's parent exists; its frame 0 equals parent frame's x; alive weights sum to 1±1e-12 each sync.
5. gelman_rubin 4 iid N(0,1) chains W=200 → R̂<1.05; chains offset ±2 → R̂>1.5.

### 2.6 Atlas (task 5): trails_md/atlas/
rates.py:
```python
def gamma_post(n, T, a0=0.5, cl=0.95) -> (mean, lo, hi)   # Gamma(n+a0, T)
def unseen_rate_ub(n1, T, delta=0.05) -> float   # Gamma(n1+1, 1/T).ppf(1-delta); inf if T==0
def dispersion_inflation(batch_kills, batch_T) -> float   # max(1, var/mean); CI half-widths * sqrt
def stationarity_pvalue(n_early, T_early, n_late, T_late) -> float  # conditional binomial, two-sided
```
n1 = destination channels seen exactly once in QSD phase (Good–Turing); n1=0 gives ln(1/δ)/T.

atlas.py:
```python
@dataclass
class ExitEvent: id; state; phase ("settle"|"dephase"|"qsd"); t_exposure; feats; seg_ref;
                 outcome="pending" ("return"|"arrive"|"timeout"); dest=None; probe_steps=0
@dataclass
class StateRecord: id; status ("candidate"|"active"|"unsettled"|"merged"); seed_feats; seed_handle; seed_ref;
                   domain=None; pop=None; rep_x=None (latent medoid, SCORING ONLY); merged_into=None; flags
class Atlas:
    __init__(T_h, eps=0.05, delta=0.05)
    add_candidate(seed_feats, seed_handle, seed_ref, from_event=None) -> int
    activate(sid, domain, pop, rep_x); mark_unsettled(sid); merge(src, dst)
    record_exit(ev); resolve(event_id, outcome, dest)
    counts(sid) -> dict   # QSD committed exits by resolved dest
    edge_rates(sid) -> dict[dest,(mean,lo,hi)]   # n_ij/T_s, Gamma posterior, dispersion-inflated
    generator(kind="ub") -> (Q, ids)  # active states + 1 sink; sink = exits to unresolved candidates + unseen_rate_ub; T_s==0 -> inf
    p_escape() -> float   # expm(Q*T_h) from start; inf -> 1e6/T_h
    occupation() -> np.ndarray   # ∫_0^T_h p_s(t)dt
    allocation_scores(dT) -> dict  # o_s*[ub(n1,T_s)-ub(n1,T_s+dT)]; candidates o_parent*inf
    next_target() -> int
    certified() -> (bool, float)  # p_escape<eps AND every state with o_s>eps/10 active, qsd phase, no flag in
                                  # {unsettled, not_decorrelated, nonstationary, omega_dependent}
    to_json() -> dict
```
Tests: gamma_post(100,50) mean 2.01, CI contains 2.0, rel half-width ∈[0.17,0.23]; unseen_rate_ub(0,10,0.05)=0.29957±1e-4; stationarity: 200 equal-rate trials p<0.01 in ≤4%, halved late rate at ~200 counts p<0.01; one state no exits T_s=100 T_h=10 δ=0.05: p_escape = 1-exp(-0.02996×10) ±1e-6; two-state hand-built Q matches; certification flips True at hand-computed T_s.

### 2.7 Driver (task 6): trails_md/atlas/driver.py
```python
@dataclass
class FVConfig:
    n_walkers=64; sync_steps=100; check_every=10; c_omega=2.0; k_max=5; q=0.99
    settle_min_syncs=10; settle_max_syncs=200; split_sep=6.0
    gr_window=20; gr_tol=1.1; dephase_max_syncs=300; round_syncs=200
    commit_min_steps=2000; commit_tau_mult=2.0
    low_commit_frac=0.01; low_commit_min_exits=200; max_enlarge=2
    omega_check=False; T_h; eps=0.05; delta=0.05
class AtlasDriver:
    __init__(runner, cfg, rng); run(seed_latent) -> Atlas  # catches BudgetExhausted, always returns atlas
    _settle(cand); _fv_round(sid); _probe(kills, sid)
```
Algorithm: add_candidate(start); loop until certified: target=next_target(); candidate → _settle else _fv_round; check certified after each round; stop on certification or BudgetExhausted.

_settle: clone seed into N; unbiased syncs (stop never), kind "settle"; observables = top-3 PC scores of pooled last-W frames (refit each check); settled when R̂<gr_tol at 2 consecutive checks AND mean drift between window halves < 0.5 (diag-whitened). Split: 2-means on whitened endpoint features; centroid separation > split_sep pooled within-cluster std for 3 consecutive checks → minority medoid becomes new candidate (ExitEvent phase "settle"), minority re-branched from majority. Not settled by settle_max_syncs → flag unsettled, still fit domain, uncertifiable. Fit StateDomain on last-W frames. Merge if domain.mu in core of an active t or t.mu in new core → merge, re-resolve events. Else activate with new FVPopulation (phase dephase).

_fv_round: round_syncs × fv_sync with GR dephase→qsd; probe each kill synchronously; batch counts every B=10 syncs; diagnostics at end.

_probe: killed handle continues (velocities if BAOAB), kind fv_probe, weight 0; run_until(max(commit_min_steps, commit_tau_mult*tau_dec/dt)); stop = in core of s or of any other active state → return / arrive(t) / timeout. Timeout: endpoint in Ω of active t → arrive(t); else within whitened distance sqrt(r2_core of s) of pending candidate seed → attach; else add_candidate(endpoint). Release probe handle.

Failure detection (flags, end of each round): F1 unsettled; F2 low_commit (≥200 QSD exits and committed fraction < 0.01 → refit c_Ω×2, restart dephase, ≤ max_enlarge times, then keep flag); F3 omega_dependent (omega_check only: committed rate at c_Ω vs 0.5c_Ω differs > 2σ); F4 nonstationary (kill rate first vs second half of QSD exposure, p<0.01; hidden slow coordinate signature; same test on committed exits with burn-in τ_dec vs 2τ_dec = Roux-type check); F5 coarse_sync/all_killed.

Rates reported: k_ij = n_ij/T_s (QSD phase, committed to resolved j), Gamma(n+0.5,T) widened by dispersion_inflation. λ̂(Ω) and commit fraction diagnostics only.

Driver tests (tests/atlas/test_driver.py, slow):
1. DW h=5, toy runner overdamped N=64, budget 3e7, T_h=1/k_exact, seed 0: exactly 2 active states (rep_x labels {0,1}); k_01 and k_10 within 30% of basin_rates; certified before budget ends. Common factor ~2 off → commit definition wrong; fix first.
2. Triple-well 1D (in test file) barriers 4 kT (A-B) and 12 kT (B-C), budget 5e6: C not found, certified False, p_escape claim ≥ p_escape_true.
3. Hidden-coordinate 2D toy V = h(y)(x²-1)² + 6(y²-1)², h(y)=4+4·sigmoid(-4y), observe x only, budget 4e7: start state flagged nonstationary; control with constant h not flagged. If F4 doesn't fire after ≥300 QSD kills, drop the claim (Gate C).

### 2.8 OpenMM path
PathGennie branch claude/project-thread-96qjl2, pathgennie/backends/openmm/engine.py:
```python
def run_until(self, handle, max_steps, stop_fn, *, check_every=10, randomize_velocities=False,
              seed, device=None, save_subframes=False, subframe_stride=None)
    -> (new_handle, steps_run, stopped, subframes Å|None)
    # same Context-pool/seeding as run_segment; integrator.step(min(check_every, remaining)); getState positions -> Å
    # -> stop_fn -> bool; returned State at the stop check (pos+vel). Apply pending global parameters before stepping.
def set_global_parameters(self, **params) -> None
    # stored under lock; run_segment/run_until call ctx.setParameter before stepping; forces must exist before pool build.
```
Document as optional methods in pathgennie/core/engine.py (comment block); don't change runtime-checked Protocol. Tests tests/test_openmm_run_until.py (importorskip openmm), harmonic CustomExternalForce 1 particle CPU: stop on x>thr → stopped, steps%check_every==0, coords satisfy stop; unreachable → steps==max_steps; set_global_parameters(k=0) changes energy after a run; two clone_anchor copies different seeds on 2-worker pool → different coords after 200 steps. Integrator seed must be 0 (random per Context) or reproducible with distinct seeds; identical streams make FV degenerate. Commit; push only if asked.

Trails-MD trails_md/toy/openmm_toys.py (lazy openmm):
```python
def build_toy_simulation(land, dt=None, platform="Reference", integrator="brownian", k_pad=1000.0) -> (Simulation, coords_A -> latent)
def energy_expression(land) -> str   # DoubleWell1D, MullerBrown (+box_wall); HiddenBarrierMB stretch
```
1 particle CustomExternalForce; latent dims → x,y,z; padded dims k_pad·pad²; box_wall via step()/max() as landscapes/_util.box_wall. Units nm, kJ/mol (T = land.kT/0.008314462618 K), ps. BrownianIntegrator(T, γ=kT/(m·D0), dt), m=1 amu → D=D0 (verify empirically). Seed 0.

trails_md/runners/pathgennie_openmm.py: PathGennieSwarmRunner(land, budget, rng, feature="observed", n_workers=4, platform="CPU", record=None): OpenMMEngine(sim, temperature=T, n_workers); clone=engine.clone_anchor; run_until fans out engine.run_until over ThreadPoolExecutor; stop_fn wrapped coords Å→latent→features; seeds rng.integers(2**31-1); steps_used under lock; same toy Record.

Tests (tests/toy/test_openmm_toys.py): energy/force vs numpy at 50 points (Reference, rtol 1e-6, Å/nm care) for DW(h=4) and MullerBrown; MSD over 100 steps in flat landscape = 2·D0·t per dim within 5% (2000 segments); DW h=3 long-run marginal TV<0.05; Gate D: FV λ̂ on DW h=4, Ω={x<0}, N=16, check_every 10, ≥150 QSD kills within 20% of exact and within 2σ of toy runner at same check_every (slow, ~30 s). OpenMM path is for parity only (too slow for the full grid).

### 2.9 Optional core adapter (task 11)
FlemingViotSpawner(Spawner): uses_history=False; state_center, state_radius (Euclidean ball in projection space; config fv_state_center, fv_state_radius); sample: contiguous walker blocks (like WE, live_walker_indices); first frame outside ball per walker; survivors → own endpoint; killed → uniform survivor endpoint; set selected_parents, weights 1/N, append (n_kills, alive_frames) to self.ledger; state_dict includes ledger. Register "fleming_viot". Unit test 4 walkers × 5 frames, walker 2 exits at frame 3. Not benchmarked.

## 3. Toy baseline and metrics (task 7)
trails_md/toy/baselines/fv_atlas.py: `run_fv_atlas(land, budget_steps, rng, feature="observed", scheme="overdamped", n_walkers=64, keep_obs=False, seed=None, T_h=None, **cfg) -> Record` (rec.extra = atlas.to_json()). Register fv_atlas_obs, fv_atlas_true. Add `extra: dict` to Record.

trails_md/toy/harness/fv_metrics.py:
- md_rate_estimate(rec, rt, core_frac_kT=None): oracle plain-MD MLE with core (milestoning) lumping; k_ab = n_ab/T_a.
- fv_scores(rec, land, rt, T_h, eps): states found via metrics.summarize (n_found, first_visit, edge_recall); n_states_active, n_unsettled, n_duplicates, flag counts; rate_log10_err (median |log10(k̂/K)| over edges with n_ij≥5), rate_coverage95, total escape vs Σ_b K[a,b]; exit-channel recall over {b: K[a,b]·T_s ≥ 3}; cost: steps_used, probe_frac, settle_frac, steps_to_certify; certification: certified, p_claim, p_true=p_escape_true(discovered labels), false_cert = certified and p_true>eps, log10(p_claim/p_true) (p_true floored 1e-12).
bench.py: add out["fv"] when atlas present; out["md_rates"] for non-FV records with rt; summary "FV/atlas" table (states found median [IQR]; rate err FV and oracle MD, n/a for WTMetaD/FPS/density; coverage95; channel recall; certified fraction; false-cert fraction; median log10(p_claim/p_true); cost to certify). Flags --fv-budgets, --fv-quick.

## 4. Benchmark protocol
New LANDSCAPES entries double_well_1d_h5, double_well_1d_h6, muller_brown_hot (kT=1.5), excluded from default "all". T_h ≈ ln2/(start-basin exit rate) from exact truth (design only; algorithm never sees truth).

| landscape | FV_BUDGET | seeds | rates | role |
|---|---|---|---|---|
| double_well_1d_h6 | 1e7 | 20 | yes | estimator sanity |
| muller_brown_hot | 2e7 | 20 | yes | OpenMM parity, Gate B |
| hidden_barrier_mb | 1e8 | 20 | yes | hidden z: expect F4 |
| hidden_barrier_mb_control | 4e7 | 20 | yes | F4 false-positive control |
| mechanism_switch | 4e8 | 20 | yes | sequential mechanism |
| golf_course_6 | 6e7 | 20 | no | entropic, expected hard |
| many_basin | 6e7 | 20 | no | certification should (correctly) fail |
| embedded_switches | 1e8 | 20 | yes | 300-D features, expected hard |

Methods (same budgets): fv_atlas_obs, fv_atlas_true, plain_md (+oracle MD rates), wtmetad_true_cvs (SOTA control), trailsmd_density_obs, trailsmd_fps_true. Cost ≈ 1e11 walker-steps ≈ 7 h on 4 cores; medium (--seeds 5) ≈ 2 h. Quick (--fv-quick, <10 min): double_well_1d_h5 @3e6, muller_brown_hot @1e7, hidden_barrier_mb_control @2e7; 3 seeds; fv_atlas_obs, plain_md, wtmetad_true_cvs.

Invariance sweep benchmarks/toy/fv_invariance.py (double_well_1d_h6, muller_brown_hot, mechanism_switch; 5 seeds): sync_steps {50,200}, check_every {1,10}, c_omega {1,2,4}, burn-in τ_dec vs 2τ_dec; pass = k̂ within 2σ of default in ≥80% of (edge,seed). Overdamped only; one BAOAB smoke (muller_brown_hot, 2 seeds). Results under benchmarks/toy/results/fv_{quick,full,invariance}/ + summary.md.

## 5. Order and commit points
0 setup (no commit) · 1 lineage weights · 2 truth/rates.py · 3 runners + ToyEngine.run_until · 4 state.py + FV kernel → Gate A1 · 5 atlas rates/atlas · 6 driver → Gates A2, C(cheap) · 7 fv_atlas baseline, fv_metrics, bench, quick run → Gate B · 8 PathGennie run_until + set_global_parameters (commit in PathGennie) · 9 openmm_toys + PathGennie runner → Gate D · 10 invariance + full bench → Gate E · 11 optional core adapter.

## 6. Gates
- A1: FV λ̂ within 15% of exact Dirichlet λ1 on DW (two Ω); Del Moral vs kill estimators within 5%. Fail → fix, don't proceed.
- A2: committed k on DW h=5 within 30% of basin_rates both directions. Unfixable → drop rates claim, report and stop.
- B: muller_brown_hot 3 seeds: both basins found, median |log10 err| ≤ 0.15, coverage95 ≥ 0.7, certified, c_Ω invariance within 2σ. Fail → stop.
- C: hidden-coordinate toy flagged; full bench hidden_barrier_mb flagged ≥70% seeds, control ≤10%. Fail → drop hidden-coordinate claim.
- D: OpenMM FV rate within 2σ of toy, D within 5%. Fail → block protein work.
- E: false-certification ≤ 10% pooled; median log10(p_claim/p_true) ≥ 0. Fail → drop certification claim.

## 7. Likely failures and cheap probes
1. Discovery cost vs WTMetaD: inherent loss; don't tune for it.
2. embedded_switches via 300 features: 1 seed at 2e7, compare obs vs true; >32 states or >30% unsettled in obs only → raw high-D state definition not viable without learned CV; don't patch here.
3. golf_course_6: Ω may contain wells; expect settle split/GR failure → not certified; if it certifies "1 state" it's a false certificate, record as known hole.
4. hidden_barrier_mb: GR passes too early; F4 may lack power; Gate C decides.
5. Probe cost: if probe_frac + settle_frac > 0.5 in quick run, redesign commit rule before full bench.
6. Certification reachability: "not certified" correct on many_basin/h=10 switch provided p_claim ≥ p_true.
7. OpenMM RNG: identical seeds degenerate FV; covered by divergence test.
8. Small N: N<32 whole-population kills; default 64.
