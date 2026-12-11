"""OpenMM toy systems + PathGennie swarm runner: parity with the numpy toys (Gate D)."""

import time

import numpy as np
import pytest

pytest.importorskip("openmm")
pytest.importorskip("pathgennie.backends.openmm.engine")
import openmm  # noqa: E402
from openmm import unit  # noqa: E402

from trails_md.runners.pathgennie_openmm import PathGennieSwarmRunner  # noqa: E402
from trails_md.runners.toy import ToySwarmRunner  # noqa: E402
from trails_md.spawners.fleming_viot import FVPopulation, fv_sync, lambda_estimates  # noqa: E402
from trails_md.toy.landscapes import DoubleWell1D, MullerBrown  # noqa: E402
from trails_md.toy.landscapes.base import Landscape  # noqa: E402
from trails_md.toy.openmm_toys import build_toy_simulation, temperature_K  # noqa: E402
from trails_md.toy.truth import GridGenerator, exit_eigenpair  # noqa: E402


@pytest.mark.parametrize("land", [DoubleWell1D(h=4), MullerBrown()], ids=["dw4", "mb"])
def test_energy_force_parity_reference(land):
    sim, to_latent = build_toy_simulation(land, platform="Reference")
    rng = np.random.default_rng(1)
    lo, hi = land.bounds
    pts = lo + (hi - lo) * rng.random((50, land.dim))
    pts[:5] = lo + (hi - lo) * (1.3 * rng.random((5, land.dim)) - 0.15)  # a few outside the box (wall)
    for p in pts:
        q = np.zeros((1, 3))
        q[0, : land.dim] = p
        sim.context.setPositions(q * unit.nanometer)
        st = sim.context.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)[0]
        assert e == pytest.approx(float(land.energy(p[None])[0]), rel=1e-6, abs=1e-9)
        np.testing.assert_allclose(f[: land.dim], -land.gradient(p[None])[0], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(to_latent(q * 10.0), p, atol=1e-12)  # Angstrom -> nm


class Flat(Landscape):
    name, dim, kT, D0, dt = "flat", 3, 1.0, 0.7, 5e-4
    bounds = np.array([[-1.0] * 3, [1.0] * 3])
    omm_expression = "0*x"

    def energy(self, x):
        return np.zeros(np.atleast_2d(x).shape[0])

    def gradient(self, x):
        return np.zeros_like(np.atleast_2d(x), dtype=float)


def test_msd_diffusion_matches_D0():
    land = Flat()
    r = PathGennieSwarmRunner(land, 10**9, np.random.default_rng(0), n_workers=1)
    hs = r.new_walkers(np.zeros(3), 8000)  # 3 dims x 8000 segments: sigma(D) ~ 1.6% per dim
    x0 = r.latent(hs)
    res = r.run_until(hs, 100, lambda F: np.zeros(len(F), bool), check_every=100)
    assert (res.steps == 100).all() and r.steps_used == 8000 * 100
    d = r.latent(hs) - x0
    D_dim = (d**2).mean(axis=0) / (2 * 100 * r.dt)
    print("D measured per dim", D_dim, "D0", land.D0)
    assert D_dim == pytest.approx(land.D0, rel=0.05)


def test_dw3_marginal_tv():
    land = DoubleWell1D(h=3.0)
    rng = np.random.default_rng(2)
    r = PathGennieSwarmRunner(land, 10**9, rng, n_workers=1)
    hs = r.new_walkers(np.array([-1.0]), 64)
    samples = []
    for t in range(1500):
        r.run_until(hs, 100, lambda F: np.zeros(len(F), bool), check_every=100)
        if t >= 100:
            samples.append(r.latent(hs)[:, 0])
    x = np.concatenate(samples)
    edges = np.linspace(-2.0, 2.0, 21)
    hist = np.histogram(np.clip(x, -2 + 1e-9, 2 - 1e-9), edges)[0] / x.size
    xc = 0.5 * (edges[1:] + edges[:-1])
    p = np.exp(-land.energy(xc[:, None]) / land.kT)
    # exact bin masses by fine quadrature
    xf = np.linspace(-2, 2, 4001)
    pf = np.exp(-land.energy(xf[:, None]) / land.kT)
    exact = np.array([pf[(xf >= a) & (xf < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
    exact /= exact.sum()
    tv = 0.5 * np.abs(hist - exact).sum()
    print("TV", tv)
    assert tv < 0.05


class HalfLine:
    def __init__(self, b):
        self.b = b

    def contains(self, F):
        return np.asarray(F)[:, 0] < self.b


def _run_fv(runner, rng, n_kill=400, N=16, check_every=10, sync_steps=100):
    hs = runner.new_walkers(np.array([-1.0]), N)
    pop = FVPopulation(0, hs, [None] * N)
    dom = HalfLine(0.0)
    while pop.n_kill_qsd < n_kill:
        fv_sync(pop, runner, dom, rng, sync_steps=sync_steps, check_every=check_every)
        assert pop.n_syncs < 400000
    return pop


@pytest.mark.slow
def test_gate_d_fv_rate_openmm_vs_toy_vs_exact():
    land = DoubleWell1D(h=4)
    gen = GridGenerator(land, 800)
    lam_exact = exit_eigenpair(gen, gen.mask(lambda p: p[:, 0] < 0.0)).lam1
    rng = np.random.default_rng(11)
    omm = PathGennieSwarmRunner(land, 10**12, rng, n_workers=1)
    t0 = time.time()
    pop_o = _run_fv(omm, rng)
    wall = time.time() - t0
    toy_rng = np.random.default_rng(12)
    toy = ToySwarmRunner(land, 10**12, toy_rng)
    pop_t = _run_fv(toy, toy_rng)
    eo, et = lambda_estimates(pop_o, omm.dt), lambda_estimates(pop_t, toy.dt)
    so, st = eo["lam"] / np.sqrt(eo["n_kill"]), et["lam"] / np.sqrt(et["n_kill"])
    print(f"GATE D lam_omm={eo['lam']:.5g} (n={eo['n_kill']}) lam_toy={et['lam']:.5g} (n={et['n_kill']}) "
          f"exact={lam_exact:.5g}; walker-steps/s={omm.steps_used / wall:.0f}")
    assert eo["n_kill"] >= 150
    assert eo["lam"] == pytest.approx(lam_exact, rel=0.20)
    assert abs(eo["lam"] - et["lam"]) < 2 * np.hypot(so, st)


def test_budget_exhausted_and_steps_accounting():
    from trails_md.runners.base import BudgetExhausted

    land = DoubleWell1D(h=4)
    r = PathGennieSwarmRunner(land, 1000, np.random.default_rng(0), n_workers=2)
    hs = r.new_walkers(np.array([-1.0]), 64)
    with pytest.raises(BudgetExhausted):
        r.run_until(hs, 100, lambda F: np.zeros(len(F), bool), check_every=10)
    assert r.steps_used <= 1000
    assert r.steps_used == sum(s.frame_steps[-1] for s in r.record.segments)
