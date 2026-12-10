import numpy as np
import pytest

from trails_md.toy.dynamics import Segment, ToyEngine, baoab_step, overdamped_step, run
from trails_md.toy.landscapes import AnisotropicMB, DoubleWell1D, Landscape, MullerBrown


def _exact_hist(land, edges):
    xs = np.linspace(edges[0], edges[-1], 20001)
    w = np.exp(-land.energy(xs[:, None]) / land.kT)
    cdf = np.cumsum(w)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return np.diff(np.interp(edges, xs, cdf))


def _tv(samples, land, bins=40, lim=2.5):
    edges = np.linspace(-lim, lim, bins + 1)
    h, _ = np.histogram(samples, edges)
    p_emp = h / h.sum()
    return 0.5 * np.abs(p_emp - _exact_hist(land, edges) / _exact_hist(land, edges).sum()).sum()


def _start_both_wells(n):
    return np.where(np.arange(n)[:, None] % 2 == 0, -1.0, 1.0)


def test_overdamped_boltzmann_double_well():
    land = DoubleWell1D(h=3.0)
    rng = np.random.default_rng(1)
    seg = run(land, _start_both_wells(4000), 60000, 1e-3, rng, scheme="overdamped", stride=2000)
    assert isinstance(seg, Segment) and seg.v_final is None and seg.n_steps == 60000
    late = seg.x[:, 8:, 0].ravel()  # t >= 16
    assert _tv(late, land) < 0.03
    # both wells populated as the exact marginal says (symmetric)
    assert abs((late < 0).mean() - 0.5) < 0.03


def test_baoab_boltzmann_double_well():
    land = DoubleWell1D(h=3.0)
    rng = np.random.default_rng(2)
    seg = run(land, _start_both_wells(4000), 12000, 0.01, rng, scheme="baoab", gamma=2.0, mass=1.0, stride=400)
    assert seg.v_final.shape == (4000, 1)
    late = seg.x[:, 10:, 0].ravel()  # t >= 40
    assert _tv(late, land) < 0.03
    assert abs((late < 0).mean() - 0.5) < 0.03


def test_baoab_velocity_variance():
    land = DoubleWell1D(h=3.0, kT=1.5)
    n, m = 40000, 2.0
    rng = np.random.default_rng(3)
    seg = run(land, np.zeros((n, 1)), 300, 0.01, rng, scheme="baoab", gamma=5.0, mass=m)
    assert np.var(seg.v_final) == pytest.approx(land.kT / m, rel=0.02)
    assert abs(np.mean(seg.v_final)) < 0.02
    # same through explicit single steps at equilibrium positions
    land2 = DoubleWell1D(h=3.0, kT=1.5)
    x = np.full((n, 1), 1.0)
    v = rng.standard_normal((n, 1)) * np.sqrt(land2.kT / m)
    for _ in range(300):
        x, v = baoab_step(land2, x, v, 0.01, 5.0, m, rng)
    assert np.var(v) == pytest.approx(land2.kT / m, rel=0.02)


class _VarD1D(Landscape):
    """Harmonic well (kT = 1, N(0,1) marginal) with D(x) = 1 + 0.5 tanh(x): needs the div D drift."""

    dim = 1
    kT = 1.0
    bounds = np.array([[-4.0], [4.0]])

    def energy(self, x):
        return 0.5 * np.atleast_2d(x)[:, 0] ** 2

    def gradient(self, x):
        return np.atleast_2d(x).copy()

    def diffusion(self, x):
        x = np.atleast_2d(x)
        return (1.0 + 0.5 * np.tanh(x[:, 0]))[:, None, None].copy()

    def div_diffusion(self, x):
        x = np.atleast_2d(x)
        return (0.5 / np.cosh(x[:, 0]) ** 2)[:, None]


def test_overdamped_position_dependent_diffusion_samples_boltzmann():
    land = _VarD1D()
    rng = np.random.default_rng(4)
    seg = run(land, np.zeros((4000, 1)), 6000, 2e-3, rng, scheme="overdamped", stride=500)
    late = seg.x[:, 6:, 0].ravel()  # t >= 6
    assert _tv(late, land, bins=30, lim=3.5) < 0.03
    assert np.var(late) == pytest.approx(1.0, abs=0.05)
    assert abs(late.mean()) < 0.03
    # without the div D drift the density would be ~ exp(-V)/D, mean ~ -0.5: the term matters
    land2 = _VarD1D()
    land2.div_diffusion = lambda x: np.zeros((np.atleast_2d(x).shape[0], 1))
    seg2 = run(land2, np.zeros((4000, 1)), 6000, 2e-3, np.random.default_rng(4), scheme="overdamped", stride=500)
    assert seg2.x[:, 6:, 0].mean() < -0.2


def test_constant_diffusion_fast_path_matches_general_path():
    land = DoubleWell1D(h=3.0, D0=0.7)

    class Gen(DoubleWell1D):
        def diffusion(self, x):
            x = np.atleast_2d(x)
            return np.broadcast_to(self.D0 * np.eye(1), (x.shape[0], 1, 1)).copy()

    gen = Gen(h=3.0, D0=0.7)
    assert land.has_constant_diffusion and not gen.has_constant_diffusion
    x = np.linspace(-1.5, 1.5, 11)[:, None]
    a = overdamped_step(land, x, 1e-3, np.random.default_rng(5))
    b = overdamped_step(gen, x, 1e-3, np.random.default_rng(5))
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("scheme", ["overdamped", "baoab"])
def test_reproducibility_and_frames(scheme):
    land = MullerBrown()
    x0 = np.tile(land.start_state(), (5, 1))
    kw = dict(scheme=scheme, stride=7, gamma=1.0)
    s1 = run(land, x0, 100, 1e-4, np.random.default_rng(11), **kw)
    s2 = run(land, x0, 100, 1e-4, np.random.default_rng(11), **kw)
    s3 = run(land, x0, 100, 1e-4, np.random.default_rng(12), **kw)
    np.testing.assert_array_equal(s1.x, s2.x)
    assert not np.array_equal(s1.x, s3.x)
    assert s1.x.shape == (5, len(range(0, 101, 7)) + 1, 2)  # 0,7,...,98 plus the final step 100
    np.testing.assert_array_equal(s1.x[:, 0], x0)
    assert s1.frame_steps[-1] == 100 and s1.n_steps == 100
    if scheme == "baoab":
        np.testing.assert_array_equal(s1.v_final, s2.v_final)
        assert s1.v_final.shape == (5, 2)
    # a single walker given as (d,) is accepted and walkers are independent draws
    assert not np.allclose(s1.x[0, -1], s1.x[1, -1])


def test_extra_force_is_applied():
    land = DoubleWell1D(h=3.0)
    rng = np.random.default_rng(6)
    f = lambda x: np.full_like(x, 5.0)
    seg0 = run(land, np.full((2000, 1), 1.0), 400, 1e-3, rng, scheme="overdamped")
    rng = np.random.default_rng(6)
    seg1 = run(land, np.full((2000, 1), 1.0), 400, 1e-3, rng, scheme="overdamped", extra_force=f)
    # constant force 5 pushes the mean right (drift beta D F dt per step plus well curvature)
    assert seg1.x[:, -1, 0].mean() - seg0.x[:, -1, 0].mean() > 0.05
    # BAOAB too
    rng = np.random.default_rng(7)
    sb = run(land, np.full((2000, 1), 1.0), 400, 5e-3, rng, scheme="baoab", gamma=2.0, extra_force=f)
    rng = np.random.default_rng(7)
    sb0 = run(land, np.full((2000, 1), 1.0), 400, 5e-3, rng, scheme="baoab", gamma=2.0)
    assert sb.x[:, -1, 0].mean() - sb0.x[:, -1, 0].mean() > 0.1


def test_anisotropic_overdamped_runs_and_is_finite():
    land = AnisotropicMB()
    rng = np.random.default_rng(8)
    x0 = np.tile(land.start_state(), (20, 1))
    seg = run(land, x0, 200, 1e-4, rng, scheme="overdamped", stride=50)
    assert np.all(np.isfinite(seg.x)) and seg.x.shape == (20, 5, 2)


def test_toy_engine_budget_and_velocities():
    land = DoubleWell1D(h=3.0)
    eng = ToyEngine(land, "baoab", dt=1e-3, gamma=1e-6)
    assert eng.steps_used == 0
    rng = np.random.default_rng(9)
    x0 = np.zeros((6, 1))
    seg = eng.run_swarm(x0, None, 50, rng, stride=10)
    assert eng.steps_used == 6 * 50 and seg.x.shape == (6, 6, 1)
    # randomize_velocities=False honours v0s: x(dt) ~ x0 + v0 dt (almost no friction, flat start)
    v0 = np.full((6, 1), 3.0)
    seg2 = eng.run_swarm(x0, v0, 1, rng, randomize_velocities=False)
    np.testing.assert_allclose(seg2.x[:, 1, 0], 3.0 * 1e-3, atol=2e-4)
    assert eng.steps_used == 6 * 50 + 6
    seg3 = eng.run_swarm(x0, v0, 1, rng, randomize_velocities=True)
    assert np.ptp(seg3.x[:, 1, 0]) > 1e-4  # fresh MB velocities differ between walkers
    od = ToyEngine(land, "overdamped", dt=1e-3)
    od.run_swarm(x0, None, 10, rng)
    od.run_swarm(x0, None, 5, rng)
    assert od.steps_used == 90
    with pytest.raises(ValueError):
        od.run_swarm(x0, None, 1, None)
    assert ToyEngine(MullerBrown(), "baoab", dt=1e-4).gamma == pytest.approx(1.0)
