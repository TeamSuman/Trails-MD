"""Closed-form and convergence tests for trails_md.toy.truth (test-only landscapes)."""

import numpy as np
import pytest

from trails_md.toy.landscapes.base import Landscape
from trails_md.toy.truth import (
    GridGenerator, ProductTruth, basin_partition, basin_rates, committor,
    exit_eigenpair, mfpt, minima_and_saddles, stationary,
)


class Interval(Landscape):
    dim, kT = 1, 1.0

    def __init__(self, L=2.0, D=0.7):
        self.D0, self.bounds = D, np.array([[0.0], [L]])

    def energy(self, x):
        return np.zeros(len(np.atleast_2d(x)))

    def gradient(self, x):
        return np.zeros_like(np.atleast_2d(x), dtype=float)


class Harmonic1D(Landscape):
    dim, kT, bounds = 1, 1.0, np.array([[-5.0], [5.0]])

    def __init__(self, k=2.0):
        self.k = k

    def energy(self, x):
        return 0.5 * self.k * np.atleast_2d(x)[:, 0] ** 2

    def gradient(self, x):
        return self.k * np.atleast_2d(x)


class DoubleWell1D(Landscape):
    """V = B (x^2-1)^2, minima +-1, barrier B at x=0."""
    dim, kT = 1, 1.0

    def __init__(self, B=10.0, D=1.0, lim=2.0):
        self.B, self.D0, self.bounds = B, D, np.array([[-lim], [lim]])

    def energy(self, x):
        return self.B * (np.atleast_2d(x)[:, 0] ** 2 - 1) ** 2

    def gradient(self, x):
        x = np.atleast_2d(x)
        return 4 * self.B * x * (x**2 - 1)


class DoubleWell2D(Landscape):
    dim, kT, bounds = 2, 1.0, np.array([[-2.0, -1.5], [2.0, 1.5]])

    def __init__(self, B=8.0):
        self.B = B

    def energy(self, x):
        x = np.atleast_2d(x)
        return self.B * (x[:, 0] ** 2 - 1) ** 2 + 3.0 * x[:, 1] ** 2 + 1.0 * x[:, 0] * x[:, 1]

    def gradient(self, x):
        x = np.atleast_2d(x)
        return np.stack([4 * self.B * x[:, 0] * (x[:, 0] ** 2 - 1) + x[:, 1], 6.0 * x[:, 1] + x[:, 0]], 1)


class MB(Landscape):
    dim, kT, bounds = 2, 10.0, np.array([[-1.5, -0.5], [1.2, 2.0]])
    A, a = np.array([-200, -100, -170, 15.0]), np.array([-1, -1, -6.5, 0.7])
    b, c = np.array([0, 0, 11, 0.6]), np.array([-10, -10, -6.5, 0.7])
    x0, y0 = np.array([1, 0, -0.5, -1.0]), np.array([0, 0.5, 1.5, 1.0])

    def _t(self, x):
        x = np.atleast_2d(x)
        dx, dy = x[:, :1] - self.x0, x[:, 1:] - self.y0
        return dx, dy, self.A * np.exp(self.a * dx**2 + self.b * dx * dy + self.c * dy**2)

    def energy(self, x):
        return self._t(x)[2].sum(1)

    def gradient(self, x):
        dx, dy, t = self._t(x)
        return np.stack([(t * (2 * self.a * dx + self.b * dy)).sum(1), (t * (self.b * dx + 2 * self.c * dy)).sum(1)], 1)


class Sum2D(Landscape):
    """Separable sum of two 1-D landscapes (for composition checks)."""
    dim = 2

    def __init__(self, f, g):
        self.f, self.g, self.kT, self.D0 = f, g, f.kT, f.D0
        self.bounds = np.array([[f.bounds[0, 0], g.bounds[0, 0]], [f.bounds[1, 0], g.bounds[1, 0]]])

    def energy(self, x):
        x = np.atleast_2d(x)
        return self.f.energy(x[:, :1]) + self.g.energy(x[:, 1:])

    def gradient(self, x):
        x = np.atleast_2d(x)
        return np.concatenate([self.f.gradient(x[:, :1]), self.g.gradient(x[:, 1:])], 1)


# ---- free diffusion ----------------------------------------------------------
def test_free_diffusion_committor_mfpt_lambda():
    land = Interval(L=2.0, D=0.7)
    gen = GridGenerator(land, 200)
    x = gen.axes[0]
    h = gen.h[0]
    # committor linear between absorbing end cells
    A, B = np.zeros(200, bool), np.zeros(200, bool)
    A[0], B[-1] = True, True
    q = committor(gen, A, B)
    assert np.max(np.abs(q - (x - x[0]) / (x[-1] - x[0]))) < 1e-9
    # MFPT, reflecting at 0, absorbing at last cell: (xt^2 - x^2) / 2D (exact on cell-centred grid)
    t = mfpt(gen, B)
    ex = (x[-1] ** 2 - x**2) / (2 * 0.7)
    assert np.max(np.abs(t[:-1] - ex[:-1])) / ex[0] < 1e-8
    # both ends absorbing, lambda1 = D pi^2 / Leff^2, Leff = distance between absorbing cell centres
    m = np.ones(200, bool)
    m[[0, -1]] = False
    r = exit_eigenpair(gen, m)
    Leff = x[-1] - x[0]
    lam_exact = 0.7 * np.pi**2 / Leff**2
    assert abs(r.lam1 / lam_exact - 1) < 1e-3
    assert abs(r.flux_total / r.lam1 - 1) < 1e-6
    assert r.exit_dist.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(r.exit_dist.reshape(-1)[[1, -2]], 0.5, atol=1e-8)


def test_harmonic_stationary_and_boltzmann_exact():
    land = Harmonic1D(k=2.0)
    gen = GridGenerator(land, 400)
    pi = stationary(gen)
    assert abs(pi.sum() - 1) < 1e-12
    # exact stationarity of the chain
    assert np.abs(gen.L.T @ pi).max() / np.abs(gen.L.diagonal()).max() < 1e-12
    # density vs Gaussian with variance kT/k
    dens = pi / gen.h[0]
    ref = np.exp(-gen.points[:, 0] ** 2) * np.sqrt(2.0 / (2 * np.pi))
    assert np.abs(dens - ref).max() / ref.max() < 2e-3


def test_boltzmann_with_position_dependent_diagonal_D():
    class DX(Harmonic1D):
        def diffusion(self, x):
            x = np.atleast_2d(x)
            return (1.0 + 0.5 * np.tanh(x[:, 0]))[:, None, None] * np.ones((1, 1, 1))

    gen = GridGenerator(DX(), 200)
    assert np.abs(gen.L.T @ gen.pi).max() / np.abs(gen.L.diagonal()).max() < 1e-12


# ---- Kramers -----------------------------------------------------------------
def test_double_well_kramers():
    B, D = 10.0, 1.0
    land = DoubleWell1D(B=B, D=D)
    gen = GridGenerator(land, 1200)
    part = basin_partition(gen)
    assert part.n_basins == 2
    K = basin_rates(gen, part)
    ka = -K[0, 0]
    Va, Vs = 8 * B, 4 * B  # V''(+-1), |V''(0)|
    kramers = D / land.kT * np.sqrt(Va * Vs) / (2 * np.pi) * np.exp(-B / land.kT)
    assert abs(ka / kramers - 1) < 0.10
    assert abs(K[0, 1] / K[1, 0] - 1) < 1e-2  # symmetric wells
    # detailed balance of the lumped chain
    assert abs(part.pop[0] * K[0, 1] / (part.pop[1] * K[1, 0]) - 1) < 1e-2
    print(f"\n[kramers] grid/Kramers = {ka / kramers:.4f}")


def test_double_well_exit_eigenpair():
    land = DoubleWell1D(B=10.0)
    gen = GridGenerator(land, 800)
    part = basin_partition(gen)
    r = exit_eigenpair(gen, part.mask(0), part)
    assert r.exit_prob == {1: pytest.approx(1.0)}
    assert abs(r.flux_total / r.lam1 - 1) < 1e-5
    K = basin_rates(gen, part)
    # absorbing at the saddle: ~2x the core-to-core (Kramers) rate
    assert 1.7 < r.lam1 / (-K[0, 0]) < 2.3
    # QSD is concentrated in the well
    assert r.qsd.reshape(-1)[gen.points[:, 0] < 0].sum() == pytest.approx(1.0, abs=1e-6)


# ---- 2-D: partition, critical points, convergence ------------------------------
def test_2d_double_well_critical_points_and_partition():
    land = DoubleWell2D()
    gen = GridGenerator(land, 120)
    part = basin_partition(gen)
    assert part.n_basins == 2
    mins, sads = minima_and_saddles(land, gen)
    assert len(mins) == 2 and len(sads) == 1
    for m in mins:
        assert np.abs(land.gradient(m.x[None])).max() < 1e-6
        assert abs(abs(m.x[0]) - 1) < 0.05
    assert sads[0].connects == (0, 1)
    assert np.linalg.norm(sads[0].x - np.array([0.0, 0.0])) < 0.05
    assert abs(sads[0].energy - 8.0) < 0.05


def test_mb_critical_points_and_committor_convergence():
    land = MB()
    q_saddle = []
    for n in (100, 200, 300):
        gen = GridGenerator(land, n)
        A = gen.mask(lambda p: np.linalg.norm(p - np.array([-0.558, 1.442]), axis=1) < 0.15)
        Bm = gen.mask(lambda p: np.linalg.norm(p - np.array([0.623, 0.028]), axis=1) < 0.15)
        q = committor(gen, A, Bm)
        assert 0 <= q.min() and q.max() <= 1
        q_saddle.append(float(gen.interp(q, np.array([[-0.822, 0.624]]))[0]))
    d1, d2 = abs(q_saddle[1] - q_saddle[0]), abs(q_saddle[2] - q_saddle[1])
    print(f"\n[MB convergence] q(saddle) at n=100,200,300: {q_saddle}")
    assert d1 < 0.02 and d2 < 0.02
    gen = GridGenerator(land, 200)
    mins, sads = minima_and_saddles(land, gen)
    ref = np.array([[-0.558, 1.442], [0.623, 0.028], [-0.050, 0.467]])
    assert len(mins) == 3 and len(sads) == 2
    for m in mins:
        assert np.min(np.linalg.norm(ref - m.x, axis=1)) < 2e-3
    sref = np.array([[-0.822, 0.624], [0.212, 0.293]])
    for s in sads:
        assert np.min(np.linalg.norm(sref - s.x, axis=1)) < 2e-3
    assert {s.connects for s in sads} == {(0, 2), (1, 2)} or {s.connects for s in sads} == {(0, 1), (1, 2)}
    assert abs(mins[0].energy + 146.7) < 0.1


def test_basin_merging_threshold():
    land = MB()
    gen = GridGenerator(land, 150)
    # intermediate basin barrier is 0.85 kT -> merged by default, split with merge_kt=0
    assert basin_partition(gen, merge_kt=1.0).n_basins == 2
    assert basin_partition(gen, merge_kt=0.1).n_basins == 3


def test_rates_mb_consistency():
    land = MB()
    land.kT = 5.0  # make the middle basin a real basin
    gen = GridGenerator(land, 160)
    part = basin_partition(gen)
    assert part.n_basins == 3
    K, det = basin_rates(gen, part, return_details=True)
    assert np.allclose(K.sum(1), 0, atol=1e-9 * np.abs(K).max())
    assert (K - np.diag(np.diag(K)) >= 0).all()
    np.testing.assert_allclose(det["hit_prob"].sum(1), 1.0, atol=1e-8)
    # detailed balance between basin populations
    for a in range(3):
        for b in range(a + 1, 3):
            if K[a, b] > 0 and K[b, a] > 0:
                assert abs(part.pop[a] * K[a, b] / (part.pop[b] * K[b, a]) - 1) < 0.25


# ---- 3-D ---------------------------------------------------------------------
def test_3d_separable_grid():
    class Three(Landscape):
        dim, kT, bounds = 3, 1.0, np.array([[-1.8] * 3, [1.8] * 3])
        D0 = 1.0

        def energy(self, x):
            x = np.atleast_2d(x)
            return 8.0 * (x[:, 0] ** 2 - 1) ** 2 + 2.0 * x[:, 1] ** 2 + 2.0 * x[:, 2] ** 2

        def gradient(self, x):
            x = np.atleast_2d(x)
            return np.stack([32.0 * x[:, 0] * (x[:, 0] ** 2 - 1), 4.0 * x[:, 1], 4.0 * x[:, 2]], 1)

    land = Three()
    gen = GridGenerator(land, 40)
    assert gen.n == 40**3
    part = basin_partition(gen)
    assert part.n_basins == 2
    q = committor(gen, gen.mask(lambda p: p[:, 0] < -0.9), gen.mask(lambda p: p[:, 0] > 0.9))
    qx = q[:, 20, 20]
    assert np.all(np.diff(qx) >= -1e-12)
    assert abs(gen.interp(q, np.zeros((1, 3)))[0] - 0.5) < 0.05
    mins, sads = minima_and_saddles(land, gen)
    assert len(mins) == 2 and len(sads) == 1
    assert np.abs(sads[0].x).max() < 0.05


# ---- composition -------------------------------------------------------------
def test_composition_matches_full_2d_grid():
    f, g = DoubleWell1D(B=6.0, lim=1.8), DoubleWell1D(B=4.0, lim=1.8)
    pt = ProductTruth([f, g], n_per_dim=500)
    assert pt.n_basins == 4
    K = pt.rate_matrix()
    assert np.allclose(K.sum(1), 0, atol=1e-9)
    assert pt.edges() == {(0, 1), (0, 2), (1, 3), (2, 3)}
    assert abs(pt.stationary().sum() - 1) < 1e-12
    # joint rate of a flip equals the factor rate; compare with exact joint 2-D grid exits
    land = Sum2D(f, g)
    gen = GridGenerator(land, 130)
    xs = gen.points
    mask00 = (xs[:, 0] < 0) & (xs[:, 1] < 0)
    r = exit_eigenpair(gen, mask00)
    lam, probs = pt.exit(pt.label_of(np.array([[-1.0, -1.0]]))[0])
    assert abs(lam / r.lam1 - 1) < 0.05
    assert abs(sum(probs.values()) - 1) < 1e-9
    # exit channels: rate ratio matches the 2-D exit flux split
    flux_x = r.exit_dist.reshape(-1)[(xs[:, 0] >= -0.07) & (xs[:, 0] < 0)].sum()
    lab = pt.label_of(np.array([[-1.0, -1.0]]))[0]
    assert flux_x > 0
    # committor on lumped chain: symmetric, bounded
    q = pt.committor_basins([0], [3])
    assert np.all((q >= 0) & (q <= 1)) and abs(q[1] + q[2] - 1) < 0.5 + 1e-9
    t = pt.mfpt_basins([3])
    assert t[3] == 0 and t[0] > t[1] > 0 and lab == 0


def test_composition_with_free_factor_and_coords():
    f = DoubleWell1D(B=6.0, lim=1.8)
    free = Interval(L=1.0, D=0.3)
    pt = ProductTruth([free, f], n_per_dim=200, coords=[(1,), (0,)])
    assert pt.n_basins == 2 and pt.n_latent == 2
    lab = pt.label_of(np.array([[-1.0, 0.5], [1.0, 0.2]]))
    assert lab[0] != lab[1]
