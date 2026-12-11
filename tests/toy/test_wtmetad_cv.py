"""WTMetaD on arbitrary CV maps (sub-optimal-CV benchmark): CV/Jacobian on linear maps, grid vs exact bias, registration,
no oracle access for the low-knowledge arms."""

import numpy as np
import pytest

from trails_md.toy.baselines import BASELINES
from trails_md.toy.baselines import wtmetad_cv as W
from trails_md.toy.baselines.generic import GenericView
from trails_md.toy.landscapes import EmbeddedSwitches, HiddenBarrierMB, MechanismSwitch, MullerBrownHot


def test_linear_cv_and_gradient():
    J = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]])
    cv = W.LinearCV(J, b=[0.5, -0.5])
    x = np.array([[1.0, 1.0, 1.0], [0.0, 2.0, -1.0]])
    assert np.allclose(cv(x), x @ J.T + [0.5, -0.5])
    fd = W.FDCV(lambda z: z @ J.T + [0.5, -0.5], 3, 2).jac(x)
    assert np.allclose(cv.jac(x), fd, atol=1e-6)


def test_bias_force_is_minus_gradient_of_potential():
    land = MullerBrownHot()
    cv = W.make_cv("rotated", land)
    for mode in ("exact",):  # grid mode is checked against exact mode in test_grid_matches_exact_bias
        b = W.CVBias(land, cv, mode=mode)
        rng = np.random.default_rng(0)
        for _ in range(12):
            b.deposit(land.start_state() + 0.1 * rng.normal(size=(16, 2)))
        x = land.start_state() + 0.1 * rng.normal(size=(20, 2))
        h = 1e-5
        g = np.stack([(b.potential_x(x + e) - b.potential_x(x - e)) / (2 * h) for e in np.eye(2) * h], 1)
        assert np.abs(-g - b.force(x)).max() < 1e-5 * max(1.0, np.abs(g).max())


def test_grid_matches_exact_bias():
    land = MechanismSwitch()
    cv = W.make_cv("partial", land)
    bg, be = W.CVBias(land, cv, mode="grid"), W.CVBias(land, cv, mode="exact")
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = land.start_state() + 0.15 * rng.normal(size=(16, 4))
        bg.deposit(x)
        be.deposit(x)
    x = land.start_state() + 0.15 * rng.normal(size=(100, 4))
    assert np.abs(bg.potential_x(x) - be.potential_x(x)).max() < 0.03 * be.potential_x(x).max()
    assert np.abs(bg.force(x) - be.force(x)).max() < 0.1 * np.abs(be.force(x)).max()


def test_cv_kinds():
    mb = MullerBrownHot()
    p = W.make_cv("partial", mb)
    assert p.J.shape == (1, 2) and np.allclose(p.J, [[1, 0]])
    r = W.make_cv("rotated", mb)
    assert np.isclose(np.linalg.norm(r.J), 1.0) and abs(r.theta_cv_deg - r.theta_path_deg - 45.0) < 1e-9
    hb = HiddenBarrierMB()
    assert W.make_cv("partial", hb).J.shape == (2, 3)
    assert W.make_cv("partial", MechanismSwitch()).J.shape == (2, 4)
    assert W.make_cv("true", MechanismSwitch()).J.shape == (4, 4)
    rng = np.random.default_rng(0)
    X = hb.start_state() + rng.normal(size=(400, 3)) * [0.1, 0.05, 0.02]
    pc = W.make_cv("pca_start", hb, X)
    assert pc.J.shape == (2, 3) and np.allclose(pc.J @ pc.J.T, np.eye(2), atol=1e-8)  # orthonormal loadings
    assert pc.pca_evals[0] >= pc.pca_evals[1]
    assert np.allclose(pc(X).mean(0), 0, atol=1e-8)  # centred on the start-basin sample
    es = EmbeddedSwitches()  # latent dim 15 -> PCA on the observed features (nonlinear -> FD Jacobian)
    Xe = es.start_state() + rng.normal(size=(300, 15)) * 0.1
    pe = W.make_cv("pca_start", es, Xe)
    assert isinstance(pe, W.FDCV) and pe.k == 2 and pe(Xe[:3]).shape == (3, 2) and pe.jac(Xe[:3]).shape == (3, 2, 15)


def test_registered_and_runs():
    names = [f"wtmetad_cv_{k}_bf{b}_h{h}" for k in W.KINDS for b in (10, 30) for h in (1, 2)]
    assert all(n in BASELINES for n in names)
    for n in ("trailsmd_density_gen", "trailsmd_fps_gen", "least_counts_gen", "fps_gen", "pathgennie_gen"):
        assert n in BASELINES
    land = MullerBrownHot()
    rec = BASELINES["wtmetad_cv_partial_bf30_h2"](land, 30_000, np.random.default_rng(0), keep_obs=False)
    assert rec.steps_used == 30_000 and rec.params["bias_factor"] == 30.0 and rec.params["w0"] == 2.0
    assert rec.params["n_hills"] > 0
    rec = BASELINES["wtmetad_cv_pca_start_bf10_h1"](land, 40_000, np.random.default_rng(0), keep_obs=False)
    assert rec.params["cv_name"].startswith("pca") and rec.params["n_hills"] > 0


def test_low_knowledge_arms_have_no_oracle():
    hb = HiddenBarrierMB()
    v = GenericView(hb)
    assert v.observe(np.zeros((2, 3))).shape == (2, 3)  # all latent coordinates, incl. the hidden z
    with pytest.raises(RuntimeError):
        v.true_cvs(np.zeros((1, 3)))
    es = GenericView(EmbeddedSwitches())
    assert es.observe(np.zeros((1, 15))).shape == (1, 300)  # high-dimensional -> observed features
    rec = BASELINES["trailsmd_density_gen"](hb, 20_000, np.random.default_rng(0), keep_obs=False)
    assert rec.steps_used == 20_000 and rec.params["features"] == "latent"
