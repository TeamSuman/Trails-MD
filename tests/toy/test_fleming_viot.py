import numpy as np
import pytest

from trails_md.runners.toy import ToySwarmRunner
from trails_md.spawners.fleming_viot import (FVPopulation, fv_sync, gelman_rubin, lambda_estimates)
from trails_md.toy.landscapes import DoubleWell1D
from trails_md.toy.truth import GridGenerator, exit_eigenpair


class HalfLine:
    def __init__(self, b):
        self.b = b

    def contains(self, F):
        return np.asarray(F)[:, 0] < self.b


def exact_lam(land, b):
    gen = GridGenerator(land, 800)
    return exit_eigenpair(gen, gen.mask(lambda p: p[:, 0] < b)).lam1


def run_fv(b, seed=0, N=100, check_every=1, n_kill=400, sync_steps=100, h=4.0):
    land = DoubleWell1D(h=h)
    rng = np.random.default_rng(seed)
    runner = ToySwarmRunner(land, 10**10, rng)
    hs = runner.new_walkers(np.array([-1.0]), N)
    pop = FVPopulation(0, hs, [None] * N)
    dom = HalfLine(b)
    syncs = []
    while pop.n_kill_qsd < n_kill:
        fv_sync(pop, runner, dom, rng, sync_steps=sync_steps, check_every=check_every)
        syncs.append(pop.n_syncs)
        assert pop.n_syncs < 200000
    return land, runner, pop


@pytest.fixture(scope="module")
def fv0():
    return run_fv(0.0)


def test_lambda_matches_exact_dirichlet(fv0):  # Gate A1
    land, runner, pop = fv0
    est = lambda_estimates(pop, runner.dt)
    ex = exact_lam(land, 0.0)
    print("A1 omega x<0: lam", est["lam"], "exact", ex, "tau_dec", pop.tau_dec, "flags", pop.flags)
    assert est["lam"] == pytest.approx(ex, rel=0.15)


def test_del_moral_vs_kill_estimator(fv0):
    _, runner, pop = fv0
    est = lambda_estimates(pop, runner.dt)
    print("A1 lam_dm/lam", est["lam_dm"] / est["lam"])
    assert 0.95 <= est["lam_dm"] / est["lam"] <= 1.05


def test_lambda_second_omega():
    land, runner, pop = run_fv(-0.3)
    est = lambda_estimates(pop, runner.dt)
    ex = exact_lam(land, -0.3)
    print("A1 omega x<-0.3: lam", est["lam"], "exact", ex)
    assert est["lam"] == pytest.approx(ex, rel=0.15)


@pytest.mark.slow
def test_lineage_and_weights():
    land = DoubleWell1D(h=4)
    rng = np.random.default_rng(3)
    runner = ToySwarmRunner(land, 10**9, rng)
    N = 32
    pop = FVPopulation(0, runner.new_walkers(np.array([-1.0]), N), [None] * N)
    dom = HalfLine(-0.3)
    for _ in range(300):
        fv_sync(pop, runner, dom, rng, sync_steps=100, check_every=1)
        last = runner.record.segments[-N:]
        assert sum(s.weight for s in last) == pytest.approx(1.0, abs=1e-12)
    segs = runner.record.segments
    n_branch = 0
    for s in segs:
        if s.parent < 0:
            continue
        assert 0 <= s.parent < s.id
        par = segs[s.parent]
        assert 0 <= s.parent_frame < len(par.frame_steps)
        assert np.array_equal(s.x[0], par.x[s.parent_frame])
        if s.parent_frame == len(par.frame_steps) - 1 and (par.id, s.walker) is not None:
            n_branch += 1
    assert n_branch > 0
    # a parent segment gives children only at its last frame; at least one segment has >1 child (branching)
    from collections import Counter
    assert max(Counter(s.parent for s in segs if s.parent >= 0).values()) >= 2


def test_gelman_rubin():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=(200, 4, 1))
    assert gelman_rubin(iid)[0] < 1.05
    off = iid + np.array([-2.0, -2.0, 2.0, 2.0])[None, :, None]
    assert gelman_rubin(off)[0] > 1.5
