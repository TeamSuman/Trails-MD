"""Post-hoc reweighting, reweighted FES and a crude MSM, applied to a ``Record``.

Weights
  * unbiased methods (plain_md, least_counts, fps, trailsmd_*): RiteWeight (``trails_md.analysis.riteweight``,
    used directly; defaults here: 50 clusters, 200 iterations averaged over the last 100, learning_rate 0.5 --
    the undamped update (1.0) oscillated and collapsed the weights onto a few clusters on exploration data) on frame pairs (frame k, frame k+1) taken ONLY inside a segment (never across a respawn
    or a segment boundary). The weight of a pair is attached to its start frame.
  * WTMetaD (record carries ``rec.bias``): standard static final-bias reweighting, w = exp(V_final(s)/kT),
    discarding the first ``burn`` (25 %) of the budget as bias build-up. The time-dependent offset c(t) is NOT
    used (hill deposition times are not stored); with a slowly converging well-tempered bias this is the
    usual "final bias" approximation and it is slightly wrong for early frames, which the burn-in removes.

Feature spaces ("true": ``land.true_cvs``, "obs": ``land.observe``; observed features with more than
``max_obs_dim`` dimensions are projected on their leading PCs for clustering/RiteWeight/k-means).
For each space: reweighted FES (histogram, d <= 3 only is scored against the exact FES), crude MSM
(k-means microstates, symmetrised weighted count matrix at lag = 1 saved frame, within segments, reversible
estimate by construction), spectral lumping (number of macrostates = largest absolute eigenvalue gap
lambda_m - lambda_{m+1}, m <= 40, then weighted k-means in the span of the first m right eigenvectors).

Scores against exact truth: see ``analyze``.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from trails_md.toy.harness.record import Record


# ---------------------------------------------------------------- data


def pair_data(rec: Record, land, max_pairs: int = 20000, rng=None, burn_frac: float = 0.0):
    """Frame pairs within segments. Returns dict(x0, x1 latent; t budget time of the start frame)."""
    rng = rng or np.random.default_rng(0)
    X0, X1, T = [], [], []
    for s in rec.segments:
        F = len(s.frame_steps)
        if F < 2:
            continue
        X0.append(s.x[:-1])
        X1.append(s.x[1:])
        T.append(s.budget_times[:-1])
    x0, x1, t = np.concatenate(X0), np.concatenate(X1), np.concatenate(T).astype(float)
    keep = t >= burn_frac * (rec.budget or t.max())
    x0, x1, t = x0[keep], x1[keep], t[keep]
    if len(x0) > max_pairs:
        sel = np.sort(rng.choice(len(x0), max_pairs, replace=False))
        x0, x1, t = x0[sel], x1[sel], t[sel]
    return dict(x0=x0, x1=x1, t=t)


class _Feat:
    """Feature map to a clustering space: raw if <= max_dim columns, else leading PCs (fit on the pairs)."""

    def __init__(self, fn, sample, max_dim):
        self.fn = fn
        z = np.atleast_2d(fn(sample)).astype(float)
        self.W = self.mu = None
        if z.shape[1] > max_dim:
            self.mu = z.mean(0)
            w, v = np.linalg.eigh(np.cov((z - self.mu).T))
            self.W = v[:, ::-1][:, :max_dim]

    def __call__(self, x):
        z = np.atleast_2d(self.fn(x)).astype(float)
        return z if self.W is None else (z - self.mu) @ self.W


# ---------------------------------------------------------------- weights


def rw_weights(f0, f1, rng, n_clusters=50, n_iterations=200, average_last=100, learning_rate=0.5):
    from trails_md.analysis.riteweight import riteweight

    res = riteweight(f0, f1, n_clusters=n_clusters, n_iterations=n_iterations, average_last=average_last,
                     learning_rate=learning_rate, seed=int(rng.integers(2**31 - 1)))
    return res.weights * len(f0), res  # mean weight 1


def wt_weights(rec, land, x0):
    b = rec.bias
    v = b.potential_x(x0)
    w = np.exp((v - v.max()) / land.kT)
    return w / w.mean()


# ---------------------------------------------------------------- MSM


def wkmeans(X, w, k, rng, n_init=8, n_iter=60):
    """Weighted k-means (k-means++ init, Lloyd). Returns labels."""
    n = len(X)
    k = min(k, n)
    if k <= 1:
        return np.zeros(n, int)
    w = np.asarray(w, float)
    w = w / w.sum()
    best, best_lab = np.inf, None
    for _ in range(n_init):
        c = [X[rng.choice(n, p=w)]]
        d2 = ((X - c[0]) ** 2).sum(1)
        for _j in range(1, k):
            p = w * d2
            if p.sum() <= 0:
                c.append(X[rng.integers(n)])
            else:
                c.append(X[rng.choice(n, p=p / p.sum())])
            d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
        C = np.array(c)
        for _i in range(n_iter):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            Cn = C.copy()
            for j in range(k):
                m = lab == j
                if w[m].sum() > 0:
                    Cn[j] = (w[m, None] * X[m]).sum(0) / w[m].sum()
            if np.allclose(Cn, C):
                break
            C = Cn
        lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        inertia = (w * ((X - C[lab]) ** 2).sum(1)).sum()
        if inertia < best:
            best, best_lab = inertia, lab
    return best_lab


def build_msm(z0, z1, w, rng, n_micro=100, kmax=40, fit_cap=20000):
    """Crude MSM on pair features. Returns dict(micro0, micro1 (per pair), pi, evals, m, macro (per micro))."""
    z = np.vstack([z0, z1])
    fit = z if len(z) <= fit_cap else z[rng.choice(len(z), fit_cap, replace=False)]
    k = int(min(n_micro, len(np.unique(fit.round(9), axis=0))))
    cen, _ = kmeans2(fit, k, minit="++", seed=int(rng.integers(2**31 - 1)), missing="warn")
    tree = cKDTree(cen)
    a0 = tree.query(z0)[1]
    a1 = tree.query(z1)[1]
    used = np.unique(np.concatenate([a0, a1]))
    remap = -np.ones(len(cen), int)
    remap[used] = np.arange(len(used))
    a0, a1 = remap[a0], remap[a1]
    n = len(used)
    C = np.zeros((n, n))
    np.add.at(C, (a0, a1), w)
    C = 0.5 * (C + C.T)  # reversible (symmetrised-count) estimate
    D = C.sum(1)
    pi = D / D.sum()
    S = C / np.sqrt(np.outer(D, D))
    ev, V = np.linalg.eigh(S)
    o = np.argsort(-ev)
    ev, V = ev[o], V[:, o]
    K = int(min(kmax, n - 1))
    gaps = ev[:K] - ev[1:K + 1]
    m = int(np.argmax(gaps)) + 1
    psi = V[:, :m] / np.sqrt(D)[:, None]  # right eigenvectors of T
    psi = psi / np.sqrt((pi[:, None] * psi**2).sum(0))  # pi-orthonormal
    macro = wkmeans(psi, pi, m, rng) if m > 1 else np.zeros(n, int)
    return dict(a0=a0, a1=a1, pi=pi, evals=ev[:min(10, n)], m=m, macro=macro, n_micro=n, centers=cen[used])


# ---------------------------------------------------------------- truth


def exact_populations(land, n_grid=None):
    """Exact basin populations (labels 0..n_basins-1 then 'other'), or None if no exact reference."""
    nb = len(land.truth().minima)
    if land.dim <= 3:
        from trails_md.toy.truth import GridGenerator

        key = getattr(land, "_rw_pop", None)
        if key is None:
            n = n_grid or {1: 400, 2: 120, 3: 36}[land.dim]
            gen = GridGenerator(land, n)
            lab = land.basin_of(gen.points).astype(int)
            lab = np.where((lab >= 0) & (lab < nb), lab, nb)
            land._rw_pop = key = np.bincount(lab, weights=gen.pi, minlength=nb + 1)
        return key
    if land.name == "embedded_switches":  # five symmetric double wells: every sign pattern has probability 1/32
        return np.concatenate([np.full(nb, 1.0 / nb), [0.0]])
    return None


def _pop_from(labels, w, nb):
    lab = np.where((labels >= 0) & (labels < nb), labels, nb)
    p = np.bincount(lab, weights=w, minlength=nb + 1)
    return p / p.sum()


def exact_fes_grid(land, fn, nbins, kT):
    """Exact histogram F(s) = -kT ln P(s) of the CV map ``fn`` on a grid (via the d<=3 GridGenerator)."""
    from trails_md.toy.truth import GridGenerator

    n = {1: 400, 2: 120, 3: 36}[land.dim]
    gen = GridGenerator(land, n)
    s = np.atleast_2d(fn(gen.points))
    lo, hi = s.min(0), s.max(0)
    return gen, s, lo, hi


def fes_rmse(land, fn, x, w, nb=None, cut=10.0):
    """RMSE (kT) of the reweighted FES over bins sampled by the run with exact F < cut kT (after
    subtracting the mean offset over those bins). CV dim must be <= 3 and land.dim <= 3. Returns
    (rmse, n_bins) or (nan, 0)."""
    cached = getattr(land, "_rw_fes", {})
    land._rw_fes = cached
    dim = np.atleast_2d(fn(x[:1])).shape[1]
    nb = nb or {1: 40, 2: 30, 3: 16}[dim]
    key = (id(fn.__func__) if hasattr(fn, "__func__") else id(fn), dim, nb)
    if key not in cached:
        gen, s, lo, hi = exact_fes_grid(land, fn, nb, land.kT)
        pad = 1e-9 + 1e-6 * (hi - lo)
        edges = [np.linspace(lo[k] - pad[k], hi[k] + pad[k], nb + 1) for k in range(dim)]
        P, _ = np.histogramdd(s, bins=edges, weights=gen.pi)
        cached[key] = (edges, P)
    edges, P = cached[key]
    s = np.atleast_2d(fn(x))
    Q, _ = np.histogramdd(s, bins=edges, weights=w)
    Q = Q / Q.sum()
    Fe = -land.kT * np.log(np.where(P > 0, P, np.nan))
    Fe -= np.nanmin(Fe)
    ok = (Q > 0) & np.isfinite(Fe) & (Fe < cut)
    if ok.sum() < 3:
        return float("nan"), int(ok.sum())
    Fm = -land.kT * np.log(Q[ok])
    d = Fm - Fe[ok]
    d = d - d.mean()
    return float(np.sqrt(np.mean(d**2))), int(ok.sum())


# ---------------------------------------------------------------- scoring one feature space


def score_macrostates(macro_frame, labels, w, nb, purity=0.7):
    """Match each macrostate to the basin carrying >= purity of its weighted frames. Returns
    (n_recovered_distinct_basins, n_spurious = n_macro - n_recovered, n_macro)."""
    ms = np.unique(macro_frame)
    matched = set()
    for m_ in ms:
        sel = macro_frame == m_
        lab = labels[sel]
        ww = w[sel]
        tot = ww.sum()
        if tot <= 0:
            continue
        for b in range(nb):
            if ww[lab == b].sum() >= purity * tot:
                matched.add(b)
                break
    return len(matched), len(ms) - len(matched), len(ms)


def analyze_space(rec, land, pd, fn, weights_kind, rng, tag, max_obs_dim=8, n_micro=100, rw_kw=None):
    nb = len(land.truth().minima)
    feat = _Feat(fn, pd["x0"], max_obs_dim if tag == "obs" else 64)
    f0, f1 = feat(pd["x0"]), feat(pd["x1"])
    out = {}
    if weights_kind == "wt":
        w = wt_weights(rec, land, pd["x0"])
        out["rw_converged"] = None
    else:
        w, res = rw_weights(f0, f1, rng, **(rw_kw or {}))
        out["rw_converged"] = bool(res.converged)
        out["rw_final_drift"] = float(np.mean(res.weight_drift[-20:]))
    out["ess_frac"] = float(w.sum() ** 2 / (w**2).sum() / len(w))
    labels = land.basin_of(pd["x0"]).astype(int)
    exact = exact_populations(land)
    # reweighted frame populations
    p_w = _pop_from(labels, w, nb)
    out["pop_err_frames"] = None if exact is None else float(0.5 * np.abs(p_w - exact).sum())
    # FES
    if land.dim <= 3 and f0.shape[1] <= 3 and (tag == "true" or f0.shape[1] <= 3):
        r, nbins = fes_rmse(land, fn, pd["x0"], w)
        out["fes_rmse"], out["fes_bins"] = (None if np.isnan(r) else r), nbins
    else:
        out["fes_rmse"], out["fes_bins"] = None, 0
    # MSM
    msm = build_msm(f0, f1, w, rng, n_micro=n_micro)
    macro_f = msm["macro"][msm["a0"]]
    rec_n, spur, n_macro = score_macrostates(macro_f, labels, w, nb)
    out.update(macro_n=n_macro, macro_recovered=rec_n, macro_spurious=spur, n_micro=msm["n_micro"],
               evals=[float(e) for e in msm["evals"][:6]])
    # MSM stationary basin populations: pi_i * weighted label fractions of microstate i
    nm = msm["n_micro"]
    L = np.where((labels >= 0) & (labels < nb), labels, nb)
    H = np.zeros((nm, nb + 1))
    np.add.at(H, (msm["a0"], L), w)
    H = H / np.maximum(H.sum(1, keepdims=True), 1e-300)
    p_m = msm["pi"] @ H
    p_m = p_m / p_m.sum()
    out["pop_err_msm"] = None if exact is None else float(0.5 * np.abs(p_m - exact).sum())
    out["n_basins_pop_gt1pct"] = int((p_w[:nb] > 0.01).sum())
    return out


def analyze(rec: Record, land, seed=0, max_pairs=20000, max_obs_dim=8, n_micro=100, rw_kw=None, burn=0.25):
    """Run the whole post-hoc analysis. Returns nested dict {"true": {...}, "obs": {...}, "weights": kind}."""
    rng = np.random.default_rng(seed)
    wt = getattr(rec, "bias", None) is not None
    pd = pair_data(rec, land, max_pairs=max_pairs, rng=rng, burn_frac=burn if wt else 0.0)
    kind = "wt" if wt else "rw"
    res = {"weights": "wtmetad_final_bias" if wt else "riteweight", "n_pairs": int(len(pd["x0"]))}
    res["true"] = analyze_space(rec, land, pd, land.true_cvs, kind, rng, "true", max_obs_dim, n_micro, rw_kw)
    same = land.observe(pd["x0"][:50]).shape[1] == land.true_cvs(pd["x0"][:50]).shape[1] and np.allclose(
        land.observe(pd["x0"][:200]), land.true_cvs(pd["x0"][:200]))
    if same:
        res["obs"] = dict(res["true"], same_as_true=True)
    else:
        res["obs"] = analyze_space(rec, land, pd, land.observe, kind, rng, "obs", max_obs_dim, n_micro, rw_kw)
    return res
