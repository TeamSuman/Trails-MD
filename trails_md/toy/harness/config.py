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
