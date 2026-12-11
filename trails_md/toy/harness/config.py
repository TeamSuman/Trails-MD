"""Per-landscape harness defaults: time step, segment length and benchmark budgets."""

from __future__ import annotations

import numpy as np

#: fallback when a landscape has no ``dt`` attribute
FALLBACK_DT = 1e-4


def default_dt(land) -> float:
    """Overdamped time step: the landscape's ``dt`` attribute (added in part C) if set."""
    dt = getattr(land, "dt", None)
    return float(dt) if dt else FALLBACK_DT


def default_seg_steps(land, dt: float | None = None) -> int:
    """Segment length (steps): free diffusion over ~10 % of the mean box width,
    sqrt(2 D0 t) = 0.1 W, clipped to [100, 5000]."""
    if getattr(land, "seg_steps", None):  # landscape-specified segment length (slowfast family)
        return int(land.seg_steps)
    dt = default_dt(land) if dt is None else dt
    W = float(np.mean(land.bounds[1] - land.bounds[0]))
    steps = int(round(0.5 * (0.1 * W) ** 2 / (land.D0 * dt)))
    return int(min(5000, max(100, steps)))


#: Benchmark budgets (integrated walker-steps) per landscape for ``trails_md.toy.bench`` (filled from a
#: plain-MD pilot, see results/phase0_baselines/README in the report). ``--quick`` uses QUICK_BUDGET.
BENCH_BUDGET: dict[str, int] = {
    "muller_brown": 2_500_000,
    "wolfe_quapp": 1_200_000,
    "hidden_barrier_mb": 2_500_000,
    "hidden_barrier_mb_control": 2_500_000,
    "mechanism_switch": 10_000_000,
    "golf_course_6": 2_500_000,
    "golf_course_10": 2_500_000,
    "entropic_maze": 1_000_000,
    "many_basin": 1_500_000,
    "curved_valley": 8_000_000,
    "anisotropic_mb": 2_500_000,
    "embedded_switches": 1_500_000,
    "barrier_ladder": 2_500_000,
    "decoy_trap": 2_500_000,
    "devergne_2d": 2_000_000,
}
#: landscapes whose benchmark is run with fewer seeds to fit the wall-time limit
BENCH_SEEDS_OVERRIDE = {"mechanism_switch": 10, "golf_course_10": 10, "curved_valley": 10}
QUICK_BUDGET = 60_000
#: frames scored per record in benchmarks (coarsens time resolution of basin labelling; see metrics.Scored)
BENCH_MAX_FRAMES = 6000

#: FV/atlas benchmark budgets (walker-steps): unbiased rate methods need 10-50x the baseline budgets
#: (docs/fv_atlas_spec.md section 4). ``bench --fv-budgets`` uses this table for every listed landscape.
FV_BUDGET: dict[str, int] = {
    "double_well_1d_h6": 10_000_000,
    "muller_brown_hot": 60_000_000,  # certification needs ~4e7 (Gate B runs)
    "hidden_barrier_mb": 100_000_000,
    "hidden_barrier_mb_control": 40_000_000,
    "mechanism_switch": 400_000_000,
    "golf_course_6": 60_000_000,
    "many_basin": 60_000_000,
    "embedded_switches": 100_000_000,
}
FV_METHODS = ["fv_atlas_obs", "fv_atlas_true", "plain_md", "wtmetad_true_cvs", "trailsmd_density_obs", "trailsmd_fps_true"]
#: ``bench --fv-quick`` (< 10 min on 4 cores): landscape -> budget, 3 seeds, 3 methods
FV_QUICK_BUDGET: dict[str, int] = {
    "double_well_1d_h5": 3_000_000,
    "muller_brown_hot": 10_000_000,
    "hidden_barrier_mb_control": 20_000_000,
}
FV_QUICK_METHODS = ["fv_atlas_obs", "plain_md", "wtmetad_true_cvs"]
