"""Well-tempered metadynamics on an ARBITRARY collective-variable map ``cv_fn: latent x -> s`` (sub-optimal CV
benchmark; compare ``wtmetad.py`` which is hard-wired to ``land.true_cvs``).

Same protocol as ``run_wtmetad_true_cvs_fair``: 16 walkers, one shared bias, every walker deposits one Gaussian
every ``pace = pace_factor * seg_steps`` steps, sigma = ``sigma_frac`` (5 %) of the CV range, height
``w0 * kT`` damped by exp(-V/(kT (gamma-1))). Extra knobs for the sweep: ``bias_factor`` (gamma) and ``w0``
(initial height in kT).

Force: F = -dV_bias/ds . ds/dx. ``ds/dx`` is the constant matrix ``J`` for a linear map (``LinearCV``; analytic) or a
central finite-difference Jacobian for a general ``cv_fn`` (``FDCV``).

Two bias representations (identical physics up to interpolation error):
* ``exact``: explicit sum over all deposited Gaussians (cost per step ~ number of hills; used for k > 4 CVs).
* ``grid``: the bias on a regular k-dimensional grid (k <= 4; spacing sigma/2.5, <= sigma/2 for k >= 3), multilinear
  interpolation of the potential and the exact gradient of the interpolant; Gaussians are added into a window of
  +-4 sigma at deposition. Cost per step is independent of the number of hills (as in PLUMED grids).

CV constructors (``make_cv``): ``true`` (``land.true_cvs``), ``partial`` (coordinate subset a practitioner would
pick), ``rotated`` (1-D projection 45 degrees off the A -> farthest-minimum displacement), ``all`` (identity on every latent coordinate: the no-knowledge choice; for k > 4 coordinates the exact-hill
representation is used, whose cost per step grows with the number of hills x k, see the dimension-scan notes), ``pca_start`` (top-2 PCA of a
short plain-MD run in the start basin; fitted online in the first ``pre_rounds`` rounds, which are charged to the
budget and carry no bias).
"""

from __future__ import annotations

import numpy as np

from .common import make_sim

# --------------------------------------------------------------------------------------------- CV maps


class LinearCV:
    """s = (feat(x) - mu) @ A with feat linear in x -> s = x @ J.T + b; J constant (k, d)."""

    def __init__(self, J, b=None, name="linear"):
        self.J = np.atleast_2d(np.asarray(J, float))
        self.k, self.d = self.J.shape
        self.b = np.zeros(self.k) if b is None else np.asarray(b, float)
        self.name = name

    def __call__(self, x):
        return np.atleast_2d(x) @ self.J.T + self.b

    def jac(self, x):  # (n, k, d)
        return np.broadcast_to(self.J, (len(np.atleast_2d(x)), self.k, self.d))

    def range(self, land):
        lo, hi = land.bounds
        c, h = (lo + hi) / 2, (hi - lo) / 2
        mid = self.J @ c + self.b
        half = np.abs(self.J) @ h
        return mid - half, mid + half


class FDCV:
    """General smooth map with a central finite-difference Jacobian (2 d + 1 evaluations per call of ``jac``)."""

    def __init__(self, fn, d, k, eps=1e-5, name="fd"):
        self.fn, self.d, self.k, self.eps, self.name = fn, d, k, eps, name

    def __call__(self, x):
        return np.atleast_2d(self.fn(np.atleast_2d(x)))

    def jac(self, x):
        x = np.atleast_2d(x)
        n, d = x.shape
        e = np.eye(d) * self.eps
        xp = (x[:, None, :] + e[None]).reshape(-1, d)
        xm = (x[:, None, :] - e[None]).reshape(-1, d)
        diff = (self(xp) - self(xm)).reshape(n, d, self.k) / (2 * self.eps)
        return np.transpose(diff, (0, 2, 1))  # (n, k, d)

    def range(self, land, n=20000, seed=0):
        lo, hi = land.bounds
        pts = lo + (hi - lo) * np.random.default_rng(seed).random((n, land.dim))
        s = self(pts)
        return s.min(0), s.max(0)


def _finite_check(cv, land, rng=None, tol=1e-4):
    """Largest |analytic - finite-difference| of the Jacobian at a few points (used in tests)."""
    rng = rng or np.random.default_rng(0)
    lo, hi = land.bounds
    pts = lo + (hi - lo) * rng.random((5, land.dim))
    fd = FDCV(lambda z: cv(z), land.dim, cv.k).jac(pts)
    return float(np.abs(np.asarray(cv.jac(pts)) - fd).max())


# ------------------------------------------------------------------------------------------- bias


class CVBias:
    def __init__(self, land, cv, sigma_frac=0.05, w0=1.0, bias_factor=10.0, mode="auto"):
        self.land, self.cv = land, cv
        lo, hi = cv.range(land)
        rng_ = np.maximum(hi - lo, 1e-9)
        self.sigma = np.maximum(sigma_frac * rng_, 1e-9)
        self.w0 = w0 * land.kT
        self.gamma_b = bias_factor
        self.k = cv.k
        self.mode = ("grid" if self.k <= 4 else "exact") if mode == "auto" else mode
        if self.mode == "grid":
            self.lo = lo - 0.1 * rng_ - 4 * self.sigma
            self.hi = hi + 0.1 * rng_ + 4 * self.sigma
            div = 2.5 if self.k <= 2 else 2.0
            self.h = self.sigma / div
            self.n = np.ceil((self.hi - self.lo) / self.h).astype(int) + 1
            if np.prod(self.n.astype(float)) > 6e7:
                raise MemoryError(f"bias grid too large: {self.n}")
            self.V = np.zeros(tuple(self.n), dtype=np.float32)
            self.G = np.zeros(tuple(self.n) + (self.k,), dtype=np.float32)  # dV/ds_j on the grid (last axis j)
            self.win = int(np.ceil(4 * div))  # +-4 sigma in cells
        else:
            self.centers = np.zeros((0, self.k))
            self.heights = np.zeros(0)
        self.n_hills = 0

    # -- exact
    def _exact_pot(self, s):
        if len(self.heights) == 0:
            return np.zeros(len(s))
        z = (s[:, None, :] - self.centers[None]) / self.sigma
        return np.exp(-0.5 * np.einsum("nkj,nkj->nk", z, z)) @ self.heights

    def _exact_grad(self, s):
        if len(self.heights) == 0:
            return np.zeros_like(s)
        z = (s[:, None, :] - self.centers[None]) / self.sigma
        g = np.exp(-0.5 * np.einsum("nkj,nkj->nk", z, z)) * self.heights
        return -np.einsum("nk,nkj->nj", g, z) / self.sigma

    # -- grid
    def _locate(self, s):
        u = (np.clip(s, self.lo, self.hi - 1e-9 * self.h) - self.lo) / self.h
        i0 = np.minimum(np.floor(u).astype(int), self.n - 2)
        return i0, u - i0  # (n,k) base index, fractional offset

    def _grid_pot_grad(self, s, want_grad=True):
        """Multilinear interpolation of the potential grid and of the analytic-gradient grids."""
        i0, f = self._locate(s)
        n, k = s.shape
        pot = np.zeros(n)
        grad = np.zeros((n, k))
        for corner in range(1 << k):
            bits = np.array([(corner >> j) & 1 for j in range(k)])
            w = np.prod(np.where(bits[None] == 1, f, 1 - f), axis=1)
            idx = tuple((i0 + bits[None]).T)
            if want_grad:
                grad += self.G[idx] * w[:, None]
            else:
                pot += self.V[idx].astype(float) * w
        return pot, grad

    def potential(self, s):
        return self._exact_pot(s) if self.mode == "exact" else self._grid_pot_grad(s, False)[0]

    def grad_cv(self, s):
        return self._exact_grad(s) if self.mode == "exact" else self._grid_pot_grad(s)[1]

    def force(self, x):  # (n, d) -> (n, d)
        x = np.atleast_2d(x)
        s = self.cv(x)
        g = self.grad_cv(s)  # (n, k)
        return -np.einsum("nk,nkd->nd", g, np.asarray(self.cv.jac(x)))

    def potential_x(self, x):
        return self.potential(self.cv(x))

    def deposit(self, x):
        s = self.cv(x)
        h = self.w0 * np.exp(-self.potential(s) / (self.land.kT * (self.gamma_b - 1.0)))
        self.n_hills += len(s)
        if self.mode == "exact":
            self.centers = np.vstack([self.centers, s])
            self.heights = np.concatenate([self.heights, h])
            return
        for c, hh in zip(s, h):
            c = np.clip(c, self.lo, self.hi)
            ic = np.rint((c - self.lo) / self.h).astype(int)
            sl, g1 = [], []
            for j in range(self.k):
                a, b = max(ic[j] - self.win, 0), min(ic[j] + self.win + 1, self.n[j])
                sl.append(slice(a, b))
                pos = self.lo[j] + np.arange(a, b) * self.h[j]
                g1.append(np.exp(-0.5 * ((pos - c[j]) / self.sigma[j]) ** 2))
            blk = g1[0]
            for g in g1[1:]:
                blk = np.multiply.outer(blk, g)
            blk = hh * blk
            self.V[tuple(sl)] += blk.astype(np.float32)
            for j in range(self.k):  # dV/ds_j = -blk * (s_j - c_j) / sigma_j^2
                posj = self.lo[j] + np.arange(sl[j].start, sl[j].stop) * self.h[j]
                shape = [1] * self.k
                shape[j] = len(posj)
                self.G[tuple(sl) + (j,)] += (-blk * ((posj - c[j]) / self.sigma[j] ** 2).reshape(shape)).astype(np.float32)


# ------------------------------------------------------------------------------------ CV factories


def _rot_cv(land, angle_deg=45.0):
    """1-D projection onto the unit vector rotated by ``angle_deg`` (counter-clockwise) from the direction
    start minimum -> farthest minimum in the first two latent coordinates. (Uses the landscape's minima only to
    DEFINE the deliberately off-path CV, never inside the sampler.)"""
    mins = land.truth().minima
    x0 = land.start_state()
    far = max(mins, key=lambda m: np.linalg.norm(m.x[:2] - x0[:2]))
    d = far.x[:2] - x0[:2]
    th = np.arctan2(d[1], d[0]) + np.deg2rad(angle_deg)
    J = np.zeros((1, land.dim))
    J[0, :2] = [np.cos(th), np.sin(th)]
    cv = LinearCV(J, name=f"rotated{angle_deg:+.0f}")
    cv.theta_path_deg = float(np.rad2deg(np.arctan2(d[1], d[0])))
    cv.theta_cv_deg = float(np.rad2deg(th))
    return cv


def partial_cv(land):
    """Coordinate subset a practitioner would pick that misses the hidden / second-mechanism direction."""
    name = land.name
    J = np.eye(land.dim)
    if name.startswith("hidden_barrier_mb"):
        sel = [0, 1]  # (x, y) only; misses z
    elif name == "mechanism_switch":
        sel = [0, 1]  # first mechanism (x1, x2) only; misses (x3, x4)
    elif name.startswith("muller_brown"):
        sel = [0]  # x only
    elif name == "decoy_trap":
        sel = [0]  # the decoy direction only
    else:
        raise ValueError(f"no 'partial' CV defined for {name}")
    return LinearCV(J[sel], name="partial" + "".join(map(str, sel)))


def fit_pca(feat_fn, X, k=2):
    """Top-k PCA (no whitening) of feat_fn(X). Returns (mu, W (m, k))."""
    F = np.atleast_2d(feat_fn(X))
    mu = F.mean(0)
    c = np.cov((F - mu).T.astype(np.float64)) if len(F) > 2 else np.eye(F.shape[1])
    w, v = np.linalg.eigh(np.atleast_2d(c))
    return mu, v[:, ::-1][:, :k], w[::-1][:k]


def pca_cv(land, X, k=2, use_observed=None):
    """PCA CV from latent frames X of a short plain-MD run (from the start basin). Features are the latent coordinates,
    or the observed features when ``use_observed`` (default: when latent dim > 6, as for embedded_switches)."""
    if use_observed is None:
        use_observed = land.dim > 6
    if not use_observed:
        mu, W, ev = fit_pca(lambda z: z, X, k)
        cv = LinearCV(W.T, b=-mu @ W, name=f"pca{k}_latent")
    else:
        mu, W, ev = fit_pca(land.observe, X, k)
        cv = FDCV(lambda z: (land.observe(z) - mu) @ W, land.dim, k, eps=1e-4, name=f"pca{k}_obs")
    cv.pca_evals = [float(e) for e in ev]
    return cv


def make_cv(kind, land, X_pre=None):
    if kind == "true":
        J = np.stack([(land.true_cvs((land.start_state() + e)[None]) - land.true_cvs((land.start_state() - e)[None]))[0]
                      / (2e-5) for e in np.eye(land.dim) * 1e-5], 1)
        return LinearCV(J, name="true")
    if kind == "all":  # no-knowledge choice: every latent coordinate (identity map), for D > 4 exact hills (grid impossible)
        return LinearCV(np.eye(land.dim), name="all")
    if kind == "partial":
        return partial_cv(land)
    if kind == "rotated":
        return _rot_cv(land)
    if kind == "pca_start":
        return pca_cv(land, X_pre)
    raise ValueError(kind)


# --------------------------------------------------------------------------------------- the sampler


def run_wtmetad_cv(land, budget_steps, rng, cv: str = "true", n_walkers: int = 16, bias_factor: float = 10.0,
                   w0: float = 1.0, sigma_frac: float = 0.05, pace_factor: float = 1.0, pre_rounds: int = 5,
                   mode: str = "auto", scheme: str = "overdamped", dt=None, gamma=None, seg_steps=None, stride=None,
                   keep_obs=True, seed=None, method=None):
    from trails_md.toy.harness import config

    seg = int(seg_steps or config.default_seg_steps(land, dt))
    pace = max(1, int(round(pace_factor * seg)))
    method = method or f"wtmetad_cv_{cv}"
    sim = make_sim(land, budget_steps, rng, method, seed, scheme, dt, gamma, stride, seg_steps, keep_obs,
                   params=dict(n_walkers=n_walkers, bias_factor=bias_factor, w0=w0, sigma_frac=sigma_frac,
                               pace_factor=pace_factor, cv=cv, pre_rounds=pre_rounds if cv == "pca_start" else 0))
    state = {"bias": None}

    def force(x):
        b = state["bias"]
        return np.zeros_like(x) if b is None else b.force(x)

    sim.engine.extra_force = force
    sim.stride = max(1, min(sim.stride, pace))
    x = np.tile(land.start_state(), (n_walkers, 1))
    parents, v = None, None
    walkers = np.arange(n_walkers)
    pre_x = []
    rounds = 0
    if cv != "pca_start":
        state["bias"] = CVBias(land, make_cv(cv, land), sigma_frac, w0, bias_factor, mode)
    while sim.remaining > 0:
        res = sim.swarm(x, pace, parents=parents, v0s=v, randomize_velocities=v is None, walkers=walkers)
        x, v, parents = res.x[:, -1], res.v_final, res.last_refs()
        walkers = walkers[:res.n]
        rounds += 1
        if state["bias"] is None:  # pca_start pre-phase: unbiased plain MD in the start basin
            pre_x.append(res.x.reshape(-1, res.x.shape[-1]))
            if rounds >= pre_rounds:
                cvm = make_cv("pca_start", land, np.vstack(pre_x))
                state["bias"] = CVBias(land, cvm, sigma_frac, w0, bias_factor, mode)
                sim.record.params["cv_name"] = cvm.name
                sim.record.params["pca_evals"] = cvm.pca_evals
            continue
        state["bias"].deposit(x)
    b = state["bias"]
    sim.record.params.setdefault("cv_name", b.cv.name if b is not None else "none")
    if b is not None:
        sim.record.params["n_hills"] = b.n_hills
        sim.record.params["bias_mode"] = b.mode
        if hasattr(b.cv, "theta_cv_deg"):
            sim.record.params["theta_path_deg"] = b.cv.theta_path_deg
            sim.record.params["theta_cv_deg"] = b.cv.theta_cv_deg
    sim.record.bias = b
    return sim.record


KINDS = ("true", "partial", "rotated", "pca_start", "all")
SWEEP = [(10.0, 1.0), (10.0, 2.0), (30.0, 1.0), (30.0, 2.0)]  # (bias_factor, height in kT)


def method_name(kind, bf, h):
    return f"wtmetad_cv_{kind}_bf{int(bf)}_h{int(h)}"


def registry():
    """name -> callable for every (cv kind, bias factor, height) combination."""
    from functools import partial

    out = {}
    for kind in KINDS:
        for bf, h in SWEEP:
            nm = method_name(kind, bf, h)
            out[nm] = partial(run_wtmetad_cv, cv=kind, bias_factor=bf, w0=h, method=nm)
    return out
