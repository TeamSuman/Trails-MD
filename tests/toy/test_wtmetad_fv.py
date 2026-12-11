"""wtmetad_fv: seed extraction, combined-run budget accounting, AtlasDriver extra_seeds."""

import numpy as np

from trails_md.atlas.driver import AtlasDriver, FVConfig
from trails_md.runners.toy import ToySwarmRunner
from trails_md.toy.baselines import BASELINES
from trails_md.toy.baselines.wtmetad import run_wtmetad_true_cvs
from trails_md.toy.baselines.wtmetad_fv import extract_seeds
from trails_md.toy.harness import config, fv_metrics, metrics
from trails_md.toy.landscapes import DoubleWell1D


def _dw5():
    land = DoubleWell1D(h=5)
    land.name = "double_well_1d_h5"
    return land


def test_extract_seeds_finds_both_basins():
    land = _dw5()
    rec = run_wtmetad_true_cvs(land, 400_000, np.random.default_rng(1), n_walkers=8)
    for s in rec.segments:
        s.kind = "wtmetad"
    S = extract_seeds(rec, land, rec.bias)
    x = S["x"][:, 0]
    assert (x < 0).any() and (x > 0).any(), x
    # seeds are real frames of the record
    allx = np.concatenate([s.x for s in rec.segments])[:, 0]
    assert all(np.isclose(allx, v).any() for v in x)
    assert len(x) <= 16 and np.all(np.diff(S["F"]) >= 0)


def test_extra_seeds_added_as_candidates():
    land = _dw5()
    rng = np.random.default_rng(0)
    runner = ToySwarmRunner(land, 20_000, rng)
    drv = AtlasDriver(runner, FVConfig(T_h=1.0), rng)
    drv.run(land.start_state(), extra_seeds=np.array([[-1.0], [1.0]]))  # tiny budget: only the settling starts
    assert len(drv.atlas.states) >= 3
    st = [s.seed_feats[0] for s in drv.atlas.states.values()][:3]
    assert np.isclose(st[1], -1.0) and np.isclose(st[2], 1.0)
    assert runner.steps_used <= 20_000


def test_combined_run_respects_budget_and_scores():
    land = _dw5()
    budget = 600_000
    rec = BASELINES["wtmetad_fv"](land, budget, np.random.default_rng(2), keep_obs=False, seed=2, f=0.25)
    assert rec.steps_used <= budget and rec.steps_used > budget - 640
    assert rec.params["steps_phase1"] == int(0.25 * budget)
    kinds = {s.kind for s in rec.segments}
    assert "wtmetad" in kinds and kinds - {"wtmetad"}
    st = rec.stacked()
    assert st["w"].sum() == rec.steps_used
    assert max(s.budget_times.max() for s in rec.segments) <= budget
    assert rec.extra["n_seeds"] >= 1 and "states" in rec.extra
    summ = metrics.summarize(rec, land, budget=budget)
    assert summ["n_found"] == 2
    sc = fv_metrics.fv_scores(rec, land, None, summ=summ)
    assert 0.0 < sc["phase1_frac"] < 0.3
    assert sc["certified"] in (True, False)  # certifies or not, no crash
