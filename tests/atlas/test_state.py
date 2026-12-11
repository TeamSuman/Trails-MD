import numpy as np

from trails_md.atlas.state import StateDomain, fit_state_domain


def test_d2_mean_and_outside_fraction():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    cov = A @ A.T + np.eye(3)
    L = np.linalg.cholesky(cov)
    train = rng.normal(size=(5000, 3)) @ L.T + np.array([1.0, -2.0, 0.5])
    fresh = rng.normal(size=(20000, 3)) @ L.T + np.array([1.0, -2.0, 0.5])
    dom = fit_state_domain(train, c_omega=1.0, q=0.99)
    assert abs(dom.d2(fresh).mean() - 3.0) < 0.15
    frac = 1.0 - dom.contains(fresh).mean()
    assert abs(frac - 0.010) < 0.004
    assert dom.r2_core == dom.r2 / 4


def test_residual_catches_orthogonal_exit_in_300d():
    rng = np.random.default_rng(1)
    m = 300
    basis = np.linalg.qr(rng.normal(size=(m, m)))[0]
    sig = basis[:, :5] @ (rng.normal(size=(5, 4000)) * np.array([[3.0], [2.5], [2.0], [1.5], [1.0]]))
    F = sig.T + 0.01 * rng.normal(size=(4000, m))
    dom = fit_state_domain(F)  # c_omega = 2, k_max = 5
    assert dom.P.shape == (m, 5) and dom.sres2 > 0
    assert dom.contains(F).mean() > 0.98
    sres = np.sqrt(dom.sres2)
    # unit direction orthogonal to P
    u = rng.normal(size=m)
    u -= dom.P @ (dom.P.T @ u)
    u /= np.linalg.norm(u)
    far = dom.mu + 10.0 * sres * u
    assert not dom.contains(far[None])[0]
    near = dom.mu + 0.5 * sres * u
    assert dom.contains(near[None])[0]


def test_roundtrip_exact():
    rng = np.random.default_rng(2)
    dom = fit_state_domain(rng.normal(size=(500, 8)), k_max=3)
    again = StateDomain.from_dict(dom.to_dict())
    for f in ("mu", "P", "lam"):
        assert np.array_equal(getattr(dom, f), getattr(again, f))
    assert (dom.sres2, dom.r2, dom.r2_core) == (again.sres2, again.r2, again.r2_core)
    x = rng.normal(size=(10, 8))
    assert np.array_equal(dom.d2(x), again.d2(x))
