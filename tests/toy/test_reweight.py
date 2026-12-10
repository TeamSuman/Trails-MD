"""Reweighting / crude MSM post-analysis (trails_md.toy.harness.reweight)."""

import numpy as np

from trails_md.toy.baselines import run_wtmetad_true_cvs
from trails_md.toy.harness import Sim, reweight
from trails_md.toy.landscapes import MullerBrown
from trails_md.toy.landscapes.base import Landscape, Minimum, Truth
from trails_md.toy.truth import GridGenerator


class DoubleWell2D(Landscape):
    """V = h (x^2-1)^2 + 0.5 y^2 + tilt x (kT = 1); basin = sign(x)."""
    name = "dw2d"
    dim = 2
    dt = 5e-4

    def __init__(self, h=3.0, tilt=0.6, dim=2):
        self.h, self.tilt, self.dim = h, tilt, dim
        self.bounds = np.array([[-2.0, -2.0][:dim], [2.0, 2.0][:dim]])

    def energy(self, x):
        x = np.atleast_2d(x)
        e = self.h * (x[:, 0] ** 2 - 1) ** 2 + self.tilt * x[:, 0]
        return e + (0.5 * x[:, 1] ** 2 if self.dim == 2 else 0.0)

    def gradient(self, x):
        x = np.atleast_2d(x)
        g = np.zeros_like(x)
        g[:, 0] = 4 * self.h * x[:, 0] * (x[:, 0] ** 2 - 1) + self.tilt
        if self.dim == 2:
            g[:, 1] = x[:, 1]
        return g

    def basin_of(self, x):
        return (np.atleast_2d(x)[:, 0] > 0).astype(int)

    def truth(self):
        return Truth(minima=[Minimum(0, np.array([-1.0, 0.0][:self.dim]), 0.0), Minimum(1, np.array([1.0, 0.0][:self.dim]), 0.0)])

    def start_state(self):
        return np.array([-1.0, 0.0][:self.dim])


def _mis_distributed_record(land, n_seg_batches=40, frac_a=0.97, seed=0):
    rng = np.random.default_rng(seed)
    sim = Sim(land, 10**9, rng, seg_steps=400, stride=40)
    for _ in range(n_seg_batches):
        n = 100
        a = rng.random(n) < frac_a
        x0 = np.zeros((n, land.dim))
        x0[:, 0] = np.where(a, -1.0, 1.0) + 0.3 * rng.normal(size=n)
        sim.swarm(x0, 400)
    return sim.record


def _exact_pops(land):
    gen = GridGenerator(land, 200 if land.dim == 1 else 80)
    lab = land.basin_of(gen.points)
    return np.array([gen.pi[lab == 0].sum(), gen.pi[lab == 1].sum()])


def test_riteweight_recovers_double_well_populations():
    for dim in (1, 2):
        land = DoubleWell2D(dim=dim)
        rec = _mis_distributed_record(land)
        pd = reweight.pair_data(rec, land, max_pairs=20000, rng=np.random.default_rng(1))
        lab = land.basin_of(pd["x0"])
        exact = _exact_pops(land)
        naive = np.bincount(lab, minlength=2) / len(lab)
        assert abs(naive[0] - exact[0]) > 0.15  # the data really are mis-distributed
        w, _ = reweight.rw_weights(pd["x0"], pd["x1"], np.random.default_rng(2), n_iterations=300, average_last=150)
        p = np.bincount(lab, weights=w, minlength=2) / w.sum()
        assert abs(p[0] - exact[0]) < 0.05, (dim, p, exact)


def test_msm_lumping_recovers_two_states():
    land = DoubleWell2D(h=5.0, tilt=0.0)
    rec = _mis_distributed_record(land, frac_a=0.5)
    pd = reweight.pair_data(rec, land, max_pairs=15000, rng=np.random.default_rng(1))
    msm = reweight.build_msm(pd["x0"], pd["x1"], np.ones(len(pd["x0"])), np.random.default_rng(3), n_micro=60)
    assert msm["m"] == 2
    lab = land.basin_of(pd["x0"])
    macro = msm["macro"][msm["a0"]]
    n_rec, n_spur, _ = reweight.score_macrostates(macro, lab, np.ones(len(lab)), 2)
    assert (n_rec, n_spur) == (2, 0)


def test_wtmetad_reweighting_recovers_mb_populations():
    land = MullerBrown()
    rec = run_wtmetad_true_cvs(land, 1_000_000, np.random.default_rng(4), keep_obs=False)
    pd = reweight.pair_data(rec, land, max_pairs=20000, rng=np.random.default_rng(1), burn_frac=0.25)
    w = reweight.wt_weights(rec, land, pd["x0"])
    p = reweight._pop_from(land.basin_of(pd["x0"]).astype(int), w, 3)
    exact = reweight.exact_populations(land)
    assert 0.5 * np.abs(p - exact).sum() < 0.1, (p, exact)
