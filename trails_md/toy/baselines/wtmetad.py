"""Well-tempered metadynamics on the landscape's ``true_cvs`` (reference method; it is told the
right coordinates). One shared bias, Gaussians deposited from every walker every ``pace`` steps,
bias factor ``bias_factor`` (default 10); the bias enters the dynamics as ``extra_force``.

The number of hills is capped (``max_hills``, default 300) by choosing ``pace`` from the budget, so
the per-step cost stays bounded."""

from __future__ import annotations

import numpy as np

from .common import make_sim


def cv_jacobian(land, rng=None, tol=1e-6):
    """Constant Jacobian d true_cvs / d x (k, d), verified at two points. WTMetaD here supports CVs
    that are linear in x (coordinate subsets / identity), which holds for every landscape."""
    rng = rng or np.random.default_rng(0)
    lo, hi = land.bounds
    Js = []
    for p in (land.start_state(), lo + (hi - lo) * rng.random(land.dim)):
        cols = []
        for i in range(land.dim):
            e = np.zeros(land.dim)
            e[i] = 1e-5
            cols.append((land.true_cvs((p + e)[None]) - land.true_cvs((p - e)[None]))[0] / 2e-5)
        Js.append(np.stack(cols, 1))
    if not np.allclose(Js[0], Js[1], atol=tol):
        raise NotImplementedError("true_cvs is not linear in x; WTMetaD needs a constant Jacobian")
    return Js[0]


class WTMetaDBias:
    """Sum of Gaussians in CV space with well-tempered heights."""

    def __init__(self, land, sigma_frac: float = 0.05, w0: float = 1.0, bias_factor: float = 10.0):
        self.land = land
        self.J = cv_jacobian(land)  # (k, d)
        width = np.abs(self.J) @ (land.bounds[1] - land.bounds[0])
        self.sigma = np.maximum(sigma_frac * width, 1e-6)
        self.w0 = w0 * land.kT
        self.gamma_b = bias_factor
        self.centers = np.zeros((0, self.J.shape[0]))
        self.heights = np.zeros(0)

    def potential(self, s):  # s: (n, k) CV values
        if len(self.heights) == 0:
            return np.zeros(len(s))
        z = (s[:, None, :] - self.centers[None]) / self.sigma
        return np.exp(-0.5 * np.einsum("nkj,nkj->nk", z, z)) @ self.heights

    def grad_cv(self, s):
        if len(self.heights) == 0:
            return np.zeros_like(s)
        z = (s[:, None, :] - self.centers[None]) / self.sigma
        g = np.exp(-0.5 * np.einsum("nkj,nkj->nk", z, z)) * self.heights  # (n, K)
        return -np.einsum("nk,nkj->nj", g, z) / self.sigma

    def force(self, x):  # (n, d) -> (n, d); force = - d V_bias / d x
        s = self.land.true_cvs(x)
        return -self.grad_cv(s) @ self.J

    def potential_x(self, x):
        return self.potential(self.land.true_cvs(x))

    def deposit(self, x):
        s = self.land.true_cvs(x)
        h = self.w0 * np.exp(-self.potential(s) / (self.land.kT * (self.gamma_b - 1.0)))
        self.centers = np.vstack([self.centers, s])
        self.heights = np.concatenate([self.heights, h])


def run_wtmetad_true_cvs(land, budget_steps, rng, n_walkers: int = 16, bias_factor: float = 10.0, w0: float = 1.0,
                         sigma_frac: float = 0.05, max_hills: int = 300, pace=None, scheme: str = "overdamped",
                         dt=None, gamma=None, seg_steps=None, stride=None, keep_obs=True, seed=None):
    bias = WTMetaDBias(land, sigma_frac, w0, bias_factor)
    sim = make_sim(land, budget_steps, rng, "wtmetad_true_cvs", seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, bias_factor=bias_factor, w0=w0, sigma_frac=sigma_frac,
                               max_hills=max_hills), extra_force=bias.force)
    pace = int(pace or max(sim.seg_steps, int(np.ceil(budget_steps / max_hills))))
    sim.stride = max(1, min(sim.stride, pace))
    x = np.tile(land.start_state(), (n_walkers, 1))
    parents, v = None, None
    walkers = np.arange(n_walkers)
    while sim.remaining > 0:
        res = sim.swarm(x, pace, parents=parents, v0s=v, randomize_velocities=v is None, walkers=walkers)
        x, v, parents = res.x[:, -1], res.v_final, res.last_refs()
        walkers = walkers[:res.n]
        bias.deposit(x)
    sim.record.bias = bias
    return sim.record


def run_wtmetad_true_cvs_fair(land, budget_steps, rng, pace_factor: float = 1.0, **kw):
    """Budget-independent WTMetaD: one deposition round every ``pace_factor * seg_steps`` steps per walker
    (``run_wtmetad_true_cvs`` instead sets pace = budget/max_hills, which delays the bias for large budgets).
    ``max_hills`` is lifted so the hill cap does not re-introduce a budget dependence. Everything else is the
    default of ``run_wtmetad_true_cvs``."""
    from trails_md.toy.harness import config

    dt = kw.get("dt")
    seg = int(kw.get("seg_steps") or config.default_seg_steps(land, dt))
    kw.setdefault("max_hills", int(1e9))
    return run_wtmetad_true_cvs(land, budget_steps, rng, pace=max(1, int(round(pace_factor * seg))), **kw)
