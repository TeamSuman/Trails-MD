import numpy as np
import pytest

from trails_md.runners.base import BudgetExhausted
from trails_md.runners.toy import ToySwarmRunner
from trails_md.toy.dynamics import ToyEngine
from trails_md.toy.landscapes import DoubleWell1D


def test_run_until_stops_and_accounts():
    land = DoubleWell1D(h=4)
    rng = np.random.default_rng(0)
    r = ToySwarmRunner(land, 10**8, rng)
    hs = r.new_walkers(np.array([-1.0]), 64)
    res = r.run_until(hs, 20000, lambda f: f[:, 0] > 0, rng, check_every=10)
    x = r.latent(res.handles)[:, 0]
    assert res.stopped.any() and (~res.stopped).any()
    assert (x[res.stopped] > 0).all()
    assert (res.steps % 10 == 0).all()
    assert (res.steps[~res.stopped] == 20000).all()
    assert r.steps_used == res.steps.sum()
    assert res.feats.shape == (64, 1) and len(res.seg_ids) == 64
    seg = r.record.segments[res.seg_ids[0]]
    assert seg.frame_steps[0] == 0 and seg.frame_steps[-1] == res.steps[0]
    assert seg.end_event == ("exit" if res.stopped[0] else "")


def test_baoab_clone_and_velocity_continuation():
    land = DoubleWell1D(h=4)
    rng = np.random.default_rng(1)
    r = ToySwarmRunner(land, 10**7, rng, scheme="baoab", dt=2e-3)
    hs = r.new_walkers(np.array([-1.0]), 4)
    c = [r.clone(h) for h in hs]
    assert np.array_equal(r.velocities(c), r.velocities(hs))
    assert np.abs(r.velocities(hs)).sum() > 0
    r.run_until(hs, 50, lambda f: np.zeros(len(f), bool), rng)
    v1 = r.velocities(hs).copy()
    # a fresh engine continuation from the stored state reproduces the second call (v not redrawn)
    x1 = r.latent(hs).copy()
    ref = ToyEngine(land, scheme="baoab", dt=2e-3)
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    r.run_until(hs, 20, lambda f: np.zeros(len(f), bool), rng_a, check_every=20)
    seg = ref.run_swarm(x1, v1, 20, rng_b, randomize_velocities=False)
    assert np.allclose(r.latent(hs), seg.x[:, -1])
    assert np.allclose(r.velocities(hs), seg.v_final)


def test_budget_exhausted():
    land = DoubleWell1D(h=4)
    rng = np.random.default_rng(0)
    r = ToySwarmRunner(land, 1000, rng)
    hs = r.new_walkers(np.array([-1.0]), 64)
    with pytest.raises(BudgetExhausted):
        r.run_until(hs, 100, lambda f: np.zeros(len(f), bool), rng, check_every=10)
    assert r.steps_used <= 1000
    assert r.record.steps_used == r.steps_used and len(r.record) == 64
    assert r.record.segments[0].end_event == "budget"
