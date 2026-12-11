import numpy as np
import pytest

from trails_md.toy.landscapes import SLOWFAST_LANDSCAPES, SlowFast, finite_difference_gradient, make_landscape


def test_registry_names():
    assert len(SLOWFAST_LANDSCAPES) == 51  # d_s = 2: 9 D x 3 modes; d_s = 3: 8 D x 3 modes
    for D in (2, 3, 4, 5, 6, 8, 12, 20, 50):
        for mode in "abc":
            assert f"slowfast_d2_D{D}_{mode}" in SLOWFAST_LANDSCAPES
    assert make_landscape("slowfast_d2_D12_b").dim == 12
    assert make_landscape("slowfast_d3_D6_c@deepest").dim == 6


@pytest.mark.parametrize("ds,D,mode", [(2, 2, "a"), (2, 5, "a"), (2, 8, "b"), (3, 6, "c"), (2, 12, "c"), (3, 3, "b")])
def test_truth_basins_and_labels(ds, D, mode):
    land = SlowFast(ds, D, mode, seed=3)
    t = land.truth()
    assert len(t.minima) == 2**ds
    lab = land.basin_of(np.array([m.x for m in t.minima]))
    assert list(lab) == [m.label for m in t.minima] == list(range(2**ds))
    assert land.basin_of(land.start_state()[None])[0] == 0
    assert len(t.edges) == ds * 2 ** (ds - 1) and len(t.saddles) == len(t.edges)
    assert all(bin(a ^ b).count("1") == 1 for a, b in t.edges)
    # transition region is unlabelled
    y = np.zeros(D)
    y[:ds] = -1
    y[0] = 0.0
    assert land.basin_of(land.to_x(y))[0] == -1
    # saddles are first-order critical points of the slow free energy, barriers >= 8 kT
    for s in t.saddles:
        assert np.linalg.norm(land.gradient(s.x[None])) < 1e-6 or mode == "c"
        assert s.energy > 6.0
    for m in t.minima:
        assert np.linalg.norm(land.slow_gradient(land.to_slow(m.x[None]))) < 1e-8


@pytest.mark.parametrize("mode", "abc")
@pytest.mark.parametrize("ds,D", [(2, 2), (2, 7), (3, 9)])
def test_gradient_matches_finite_difference(ds, D, mode):
    land = SlowFast(ds, D, mode, seed=1)
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.uniform(-1.6, 1.6, (6, ds)), 0.2 * rng.standard_normal((6, D - ds))], 1)
    x = land.to_x(y)
    g, gf = land.gradient(x), finite_difference_gradient(land, x, h=1e-6)
    assert np.abs(g - gf).max() < 1e-5 * max(1.0, np.abs(g).max())
    gs = land.slow_gradient(y[:, :ds])
    h = 1e-6
    fd = np.stack([(land.slow_free_energy(y[:, :ds] + h * e) - land.slow_free_energy(y[:, :ds] - h * e)) / (2 * h) for e in np.eye(ds)], 1)
    assert np.abs(gs - fd).max() < 1e-5 * max(1.0, np.abs(gs).max())


def test_rotation_orthonormal_and_seeded():
    a, b, c = SlowFast(2, 20, "a", seed=5), SlowFast(2, 20, "a", seed=5), SlowFast(2, 20, "a", seed=6)
    assert np.allclose(a.R @ a.R.T, np.eye(20), atol=1e-12)
    assert np.array_equal(a.R, b.R) and not np.allclose(a.R, c.R)
    # observed features are exactly the (rotated) latent coordinates; energy is rotation covariant
    y = np.random.default_rng(0).standard_normal((4, 20)) * 0.3
    assert np.allclose(a.observe(a.to_x(y)), a.to_x(y))
    assert np.allclose(a.true_cvs(a.to_x(y)), y[:, :2])


def test_modes_equilibrium_fast_width():
    # the stationary law of the fast coordinates at the start minimum is N(0, 1/k(s)): check energy at one sigma
    for mode, sig in (("a", 0.08), ("b", 0.5)):
        land = SlowFast(2, 6, mode, seed=0)
        y = np.zeros((1, 6))
        y[0, :2] = -1
        y[0, 2] = sig
        assert abs(land.energy(land.to_x(y))[0] - 0.5) < 1e-9
    land = SlowFast(2, 6, "c", seed=0)  # wider in the flipped basin (entropic coupling)
    assert land._kf(np.array([[1.0, 1.0]]))[0] < land._kf(np.array([[-1.0, -1.0]]))[0]


def _start_pca(land, n=6000, seed=0):
    from trails_md.toy.baselines.wtmetad_cv import fit_pca

    rng = np.random.default_rng(seed)
    # exact start-basin sample: slow Gaussian approx (sigma 0.125 at h = 8) + fast Gaussian
    s_sig = 1.0 / np.sqrt(8 * land.h_lo)
    f_sig = land.sigma_f
    y = np.concatenate([-1 + s_sig * rng.standard_normal((n, land.ds)), f_sig * rng.standard_normal((n, land.m))], 1)
    X = land.to_x(y)
    mu, W, ev = fit_pca(lambda z: z, X, k=2)
    slow_overlap = np.linalg.norm(land.R[:, :land.ds].T @ W[:, 0])
    return slow_overlap, ev


def test_mode_b_pca_top_component_is_fast():
    ov_b, ev_b = _start_pca(SlowFast(2, 12, "b", seed=2))
    ov_a, ev_a = _start_pca(SlowFast(2, 12, "a", seed=2))
    assert ov_b < 0.35  # leading PC lies in the fast subspace
    assert ov_a > 0.9  # in mode (a) the slow directions dominate
    assert ev_b[0] > 0.2 and ev_a[0] < 0.03


def test_dynamics_find_first_flip_and_rate_truth_edges():
    from trails_md.toy.baselines import run_plain_md
    from trails_md.toy.harness import metrics
    from trails_md.toy.truth.rates import rate_truth

    land = SlowFast(2, 4, "a", seed=0)
    rec = run_plain_md(land, 500_000, np.random.default_rng(1), keep_obs=False)
    assert metrics.n_found(rec, land) >= 2
    rt = rate_truth(land)
    mp = [int(rt.label_of(m.x[None])[0]) for m in land.truth().minima]
    K = rt.K
    edge = [K[mp[a], mp[b]] for a, b in land.truth().edges]
    diag = [K[mp[a], mp[b]] for a in range(4) for b in range(4) if a != b and (a, b) not in land.truth().edges and (b, a) not in land.truth().edges]
    assert min(edge) > 5 * max(diag)
