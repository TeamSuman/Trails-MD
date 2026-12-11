"""FV-atlas baseline: Fleming-Viot swarm per metastable state + exit probes + certified state atlas.

The atlas driver (trails_md/atlas/driver.py) runs on a ``ToySwarmRunner``. ``T_h`` (the horizon of the
atlas-level escape bound) is a *design* choice made here from the exact start-basin exit rate
(``ln2 / k_exit``); the algorithm itself never sees the truth. For landscapes without rate truth a
fallback of ``budget * dt / 100`` is used."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "toy" / "cache"


def design_horizon(land, budget_steps: int, dt: float) -> float:
    from trails_md.toy.truth.rates import rate_truth

    rt = rate_truth(land, cache_dir=CACHE_DIR)
    if rt is not None:
        k = -float(rt.K[rt.start, rt.start])
        if k > 0:
            return float(np.log(2.0) / k)
    return float(budget_steps) * dt / 100.0


def run_fv_atlas(land, budget_steps, rng, feature="observed", scheme="overdamped", n_walkers=64, keep_obs=False,
                 seed=None, T_h=None, method="fv_atlas", **cfg):
    from trails_md.atlas.driver import AtlasDriver, FVConfig
    from trails_md.runners.toy import ToySwarmRunner
    from trails_md.toy.harness import Record, config

    budget_steps = int(budget_steps)
    dt = config.default_dt(land)
    if T_h is None:
        T_h = design_horizon(land, budget_steps, dt)
    rec = Record(getattr(land, "name", ""), method, seed, budget_steps,
                 dict(n_walkers=n_walkers, feature=feature, T_h=float(T_h), dt=dt, **cfg))
    runner = ToySwarmRunner(land, budget_steps, rng, feature=feature, scheme=scheme, record=rec, keep_obs=keep_obs)
    fvc = FVConfig(n_walkers=n_walkers, T_h=float(T_h), **cfg)
    drv = AtlasDriver(runner, fvc, rng)
    atlas = drv.run(land.start_state())
    rec.steps_used = runner.steps_used
    rec.extra = atlas.to_json()
    rec.extra["steps_to_certify"] = drv.steps_to_certify
    rec.extra["n_rounds"] = drv.n_rounds
    return rec
