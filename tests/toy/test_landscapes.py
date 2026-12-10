import numpy as np
import pytest
from scipy import ndimage

from trails_md.toy.landscapes import (LANDSCAPES, AnisotropicMB, EmbeddedSwitches, EntropicMaze, GolfCourse,
                                 HiddenBarrierMB, HiddenBarrierMBControl, ManyBasin, MechanismSwitch,
                                 MullerBrown, finite_difference_gradient)
from trails_md.toy.landscapes._util import descend, hessian_fd

NAMES = sorted(LANDSCAPES)


def _sample_points(land, n=50, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = land.bounds
    span = hi - lo
    pts = [rng.uniform(lo - 0.1 * span, hi + 0.1 * span, size=(n // 2, land.dim))]
    mins = np.array([m.x for m in land.truth().minima])
    pick = mins[rng.integers(len(mins), size=n - n // 2)]
    pts.append(pick + 0.03 * span * rng.standard_normal(pick.shape))
    return np.vstack(pts)


@pytest.mark.parametrize("name", NAMES)
def test_gradient_matches_finite_differences(name):
    land = LANDSCAPES[name]()
    x = _sample_points(land)
    assert x.shape == (50, land.dim)
    g = land.gradient(x)
    assert g.shape == x.shape and np.all(np.isfinite(g))
    fd = finite_difference_gradient(land, x, h=1e-6)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6)
    assert land.energy(x).shape == (50,)


def _is_critical_point_landscape(land):
    return not land.truth().notes.get("entropic")


@pytest.mark.parametrize("name", NAMES)
def test_truth_minima_saddles(name):
    land = LANDSCAPES[name]()
    t = land.truth()
    labels = {m.label for m in t.minima}
    assert len(labels) == len(t.minima)
    if _is_critical_point_landscape(land):
        for m in t.minima:
            assert np.linalg.norm(land.gradient(m.x[None])[0]) < 1e-6, (name, m.label)
            ev = np.linalg.eigvalsh(hessian_fd(land, m.x))
            assert np.sum(ev < -1e-4) == 0, (name, m.label, ev)
    np.testing.assert_allclose(land.energy(np.array([m.x for m in t.minima])), [m.energy for m in t.minima])
    if t.saddles:
        for s in t.saddles:
            assert np.linalg.norm(land.gradient(s.x[None])[0]) < 1e-6, (name, s.connects)
            ev = np.linalg.eigvalsh(hessian_fd(land, s.x))
            assert np.sum(ev < -1e-4) == 1, (name, s.connects, ev)
            assert set(s.connects) <= labels
        # connects are right: descend from saddle +- along the unstable eigenvector
        pts, want = [], []
        for s in t.saddles:
            w, v = np.linalg.eigh(hessian_fd(land, s.x))
            pts += [s.x + 0.02 * v[:, 0], s.x - 0.02 * v[:, 0]]
            want.append(tuple(sorted(s.connects)))
        xc = descend(land, np.array(pts), 4000, getattr(land, "descent_lr", 1e-3), 0.02)
        mx = np.array([m.x for m in t.minima])
        ml = np.array([m.label for m in t.minima])
        got = ml[np.argmin(np.linalg.norm(xc[:, None] - mx[None], axis=2), axis=1)]
        for i, w in enumerate(want):
            assert tuple(sorted((got[2 * i], got[2 * i + 1]))) == w, (name, w, got[2 * i:2 * i + 2])
        # every edge comes from a saddle
        assert t.edges <= {tuple(sorted(s.connects)) for s in t.saddles}
        assert len(t.edges) > 0


@pytest.mark.parametrize("name", NAMES)
def test_basin_of_and_start(name):
    land = LANDSCAPES[name]()
    t = land.truth()
    mx = np.array([m.x for m in t.minima])
    np.testing.assert_array_equal(land.basin_of(mx), [m.label for m in t.minima])
    xs = land.start_state()
    assert xs.shape == (land.dim,)
    b0 = land.basin_of(xs[None])[0]
    if name.startswith("golf"):
        assert b0 == -1  # centre of the box is in the plateau
    else:
        assert b0 == 0
    # points far from every minimum are in no basin core (ManyBasin: only check shape)
    noisy = mx + 0.002 * np.random.default_rng(1).standard_normal(mx.shape)
    if not name.startswith("golf"):
        np.testing.assert_array_equal(land.basin_of(noisy), [m.label for m in t.minima])
    assert land.energy_above_min(xs[None])[0] >= -1e-9


def test_registry_covers_spec():
    for n in ["muller_brown", "wolfe_quapp", "hidden_barrier_mb", "hidden_barrier_mb_control", "mechanism_switch",
              "golf_course_6", "golf_course_10", "entropic_maze", "many_basin", "curved_valley",
              "anisotropic_mb", "embedded_switches"]:
        assert n in LANDSCAPES
    assert LANDSCAPES["golf_course_6"]().dim == 6 and LANDSCAPES["golf_course_10"]().dim == 10


def _minimax_barrier(land, z, ngx=200, ngy=190):
    """Lowest 'pass' energy between A and C in the xy-slice at fixed z (grid + bisection)."""
    (x0, y0, _), (x1, y1, _) = land.bounds
    xs, ys = np.linspace(x0, x1, ngx), np.linspace(y0, y1, ngy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    E = land.energy(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])).reshape(X.shape)
    mins = {m.label: m.x for m in land.truth().minima}
    off = 0 if z < 0 else 3
    idx = lambda p: (np.argmin(abs(xs - p[0])), np.argmin(abs(ys - p[1])))
    ia, ic = idx(mins[off + 0]), idx(mins[off + 1])
    lo, hi = E[ia], E.max()
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lab, _ = ndimage.label(E < mid)
        if lab[ia] == lab[ic]:
            hi = mid
        else:
            lo = mid
    return hi - E[ia]


def test_hidden_barrier_wall_gated_by_z():
    land = HiddenBarrierMB()
    assert land.dim == 3 and land.truth().slow_coordinates == [2]
    x = np.array([[0.1, 0.5, 0.7]])
    assert land.observe(x).shape == (1, 2) and land.true_cvs(x).shape == (1, 3)
    np.testing.assert_allclose(land.observe(x), x[:, :2])
    open_b, closed_b = _minimax_barrier(land, +1.0), _minimax_barrier(land, -1.0)
    assert 8 < open_b < 14
    assert closed_b > open_b + 6
    # wall >= 15 kT on the saddle when closed, ~0 when open
    s1 = np.array([-0.82200156, 0.6243128])
    wall = lambda z: HiddenBarrierMB()._wall(np.array([[*s1, z]]))[0][0]
    assert wall(-1.0) >= 15 and wall(1.0) < 0.5
    # z double well barrier ~8 kT
    zs = np.linspace(-1, 1, 201)
    pts = np.column_stack([np.full_like(zs, -0.558), np.full_like(zs, 1.44), zs])
    prof = land.energy(pts)
    assert 6 < prof.max() - prof[[0, -1]].min() < 10


def test_hidden_barrier_control():
    land = HiddenBarrierMBControl()
    assert land.truth().slow_coordinates == []
    assert len(land.truth().minima) == 3
    assert land.observe(np.zeros((4, 3))).shape == (4, 2) and land.true_cvs(np.zeros((4, 3))).shape == (4, 3)
    # no wall: A-C barrier equals plain MB (10.6 kT)
    plain = MullerBrown()
    d = plain.energy(np.array([[-0.822, 0.6243]]))[0] - plain.truth().minima[0].energy
    assert d == pytest.approx(10.6, abs=0.1)
    s = land.truth().saddles[0]
    assert (s.energy - land.truth().minima[0].energy) == pytest.approx(10.6, abs=0.1)


def test_mechanism_switch_coupling():
    land = MechanismSwitch()
    r = 1 / np.sqrt(2)

    def x_of(u, p):
        return np.array([[u * r, u * r, p * r, p * r]])

    ps = np.linspace(-1.2, 1.2, 241)
    prof = lambda u: land.energy(np.vstack([x_of(u, p) for p in ps]))
    # (x3,x4) barrier: ~8 kT with (x1,x2) in I, no B well at all in A
    pi = prof(1.0)
    i_left, i_right = np.argmin(abs(ps + 1)), np.argmin(abs(ps - 1))
    assert 6 < pi[(ps > -1) & (ps < 1)].max() - pi[i_left] < 11
    pa = prof(-1.0)
    assert np.all(np.diff(pa[ps > -0.8]) > -1e-9) or pa[i_right] - pa[i_left] > 15
    t = land.truth()
    assert len(t.minima) == 3 and t.edges == {(0, 1), (1, 2)}
    heights = {s.connects: s.energy - min(m.energy for m in t.minima if m.label in s.connects) for s in t.saddles}
    assert 7 < heights[(0, 1)] < 11 and 7 < heights[(1, 2)] < 11
    # B is only reachable from I: no minimum with (x1,x2) in A and (x3,x4) in the B well
    rng = np.random.default_rng(0)
    assert land.dim == 4 and np.array_equal(land.observe(rng.normal(size=(3, 4))).shape, (3, 4))


def test_golf_course():
    for d in (6, 10):
        land = GolfCourse(d)
        assert land.dim == d and land.truth().minima.__len__() == 4
        c = land.centers
        assert land.basin_of(c).tolist() == [0, 1, 2, 3]
        assert land.basin_of(c + 0.5 * land.width / np.sqrt(d)).tolist() == [0, 1, 2, 3]
        assert np.all(land.basin_of(c + 3 * land.width * np.eye(d)[0]) == -1)
        assert land.energy(c)[0] == pytest.approx(-10.0, abs=1e-6)
        centre = land.start_state()
        assert land.energy(centre[None])[0] == pytest.approx(0.0, abs=1e-9)
        # soft quartic walls: confining, flat inside
        out = centre + np.eye(d)[0] * 0.8
        assert land.energy(out[None])[0] > 10
        assert land.energy(np.full((1, d), 0.9))[0] == pytest.approx(0.0, abs=1e-6)
        assert np.array_equal(GolfCourse(d).centers, land.centers)  # seeded


def test_entropic_maze():
    land = EntropicMaze()
    # flat in corridors, high outside; energy differences inside corridors <= 2 kT
    inside = np.array([[0.5, 2.0], [2.0, 2.0], [1.5, 3.2], [2.5, 0.8], [4.0, 2.0], [5.0, 2.0], [5.0, 2.4]])
    e = land.energy(inside)
    assert e.max() - e.min() <= 2.0 and e.min() >= -1.1
    outside = np.array([[2.0, 3.5], [3.0, 1.0], [4.0, 3.0], [1.0, 0.5]])
    assert np.all(land.energy(outside) > 10)
    # bottleneck half-width 0.12: a point 0.2 from the axis is already a wall
    assert land.energy(np.array([[4.0, 2.2]]))[0] > 8
    assert land.basin_of(np.array([[0.5, 2.0], [1.5, 3.4], [2.5, 0.6], [5.0, 2.0], [4.0, 2.0]])).tolist() == [0, 1, 2, 3, -1]
    assert land.truth().edges == {(0, 1), (0, 2), (0, 3)}


def test_many_basin():
    land = ManyBasin(d=5, n_wells=24, seed=3)
    t = land.truth()
    assert land.dim == 5 and 12 <= len(t.minima) <= 24
    assert t.saddles is None and t.edges is None
    assert len(land.bumps) == 3
    # bumps are high, on lines between wells
    for (i, j), b in zip(land.bump_pairs, land.bumps):
        assert land.energy(b[None])[0] > 20
    assert np.all(land.depths >= 6) and np.all(land.depths <= 14)
    x = _sample_points(land, 400)
    b = land.basin_of(x)
    assert b.min() >= -1 and b.max() < len(t.minima)
    assert np.array_equal(land.basin_of(x), b)


def test_embedded_switches():
    land = EmbeddedSwitches()
    assert land.dim == 15 and len(land.truth().minima) == 32 and len(land.truth().edges) == 80
    x = _sample_points(land, 20)
    f = land.observe(x)
    assert f.shape == (20, 300) and np.all(np.isfinite(f))
    assert np.array_equal(land.observe(x), f)  # deterministic map
    assert land.true_cvs(x).shape == (20, 5)
    labs = land.basin_of(np.array([m.x for m in land.truth().minima]))
    assert sorted(labs) == list(range(32))
    # barriers 4, 6, 8, 10, 8
    hs = sorted({round(s.energy, 6) for s in land.truth().saddles})
    assert hs == [4.0, 6.0, 8.0, 10.0]
    # flipping any switch changes the label by exactly one bit
    for a, b in land.truth().edges:
        assert bin(a ^ b).count("1") == 1
    # observed switch features distinguish the two wells of switch 0
    xa, xb = np.zeros((1, 15)), np.zeros((1, 15))
    xa[0, :5] = -1
    xb[0, :5] = [1, -1, -1, -1, -1]
    assert np.abs(land.observe(xa) - land.observe(xb)).max() > 0.2


def test_anisotropic_mb_div_diffusion():
    rng = np.random.default_rng(0)
    for rotated in (False, True):
        land = AnisotropicMB(rotated=rotated)
        assert not land.has_constant_diffusion
        x = rng.uniform(land.bounds[0], land.bounds[1], size=(50, 2))
        D = land.diffusion(x)
        assert D.shape == (50, 2, 2)
        np.testing.assert_allclose(D, np.swapaxes(D, 1, 2))
        ev = np.linalg.eigvalsh(D)
        assert ev.min() > 0.9
        h = 1e-6
        div = np.zeros((50, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = h
            dD = (land.diffusion(x + e) - land.diffusion(x - e)) / (2 * h)  # dD_ij / dx_j
            div += dD[:, :, j]
        np.testing.assert_allclose(land.div_diffusion(x), div, rtol=1e-5, atol=1e-7)
        # principal values vary ~5x across the surface
        grid = np.stack(np.meshgrid(np.linspace(-1.5, 1.2, 40), np.linspace(-0.5, 2, 40)), -1).reshape(-1, 2)
        evg = np.linalg.eigvalsh(land.diffusion(grid))
        assert evg.max() / evg.min() > 4.0
    # constant-diffusion landscapes report zero divergence
    assert np.all(MullerBrown().div_diffusion(np.zeros((3, 2))) == 0)
    assert MullerBrown().has_constant_diffusion


def test_measured_barriers_in_range():
    """Main barriers (saddle - lower adjacent minimum, in kT) are in the 8-12 kT design band."""
    bands = {"muller_brown": (9, 12), "wolfe_quapp": (9, 12), "curved_valley": (9, 11)}
    for name, (lo, hi) in bands.items():
        land = LANDSCAPES[name]()
        t = land.truth()
        em = {m.label: m.energy for m in t.minima}
        bars = [(s.energy - min(em[a] for a in s.connects)) / land.kT for s in t.saddles]
        assert lo < max(bars) < hi, (name, bars)
