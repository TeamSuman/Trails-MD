"""State domains for Fleming-Viot / ParRep: a whitened ellipsoid in feature space.

A domain is the set ``{F : d2(F) <= r2}`` with ``d2`` the Mahalanobis distance in the top-k PCA
subspace of samples drawn from the state plus a residual term ``||res||^2 / sres2`` that catches
exits along directions outside the top-k (essential for ~300-D features). ``r2_core`` (default
``r2/4``) defines the core used for commit/arrival tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StateDomain:
    mu: np.ndarray  # (m,)
    P: np.ndarray  # (m, k) top-k principal directions (orthonormal columns)
    lam: np.ndarray  # (k,) variances along P, floored
    sres2: float  # mean squared residual norm outside span(P), floored; 0 if k == m
    r2: float  # Omega: d2 <= r2
    r2_core: float | None = None  # defaults to r2 / 4

    def __post_init__(self):
        self.mu = np.asarray(self.mu, dtype=float)
        self.P = np.asarray(self.P, dtype=float)
        self.lam = np.asarray(self.lam, dtype=float)
        if self.r2_core is None:
            self.r2_core = self.r2 / 4.0

    def scores(self, F):
        """PC scores z = (F - mu) P, shape (n, k)."""
        return (np.atleast_2d(np.asarray(F, dtype=float)) - self.mu) @ self.P

    def d2(self, F) -> np.ndarray:
        """sum_i z_i^2 / lam_i + ||res||^2 / sres2 (the residual term is dropped when sres2 == 0)."""
        Fc = np.atleast_2d(np.asarray(F, dtype=float)) - self.mu
        z = Fc @ self.P
        d = (z**2 / self.lam).sum(axis=1)
        if self.sres2 > 0:
            res2 = np.maximum((Fc**2).sum(axis=1) - (z**2).sum(axis=1), 0.0)
            d = d + res2 / self.sres2
        return d

    def contains(self, F) -> np.ndarray:
        return self.d2(F) <= self.r2

    def in_core(self, F) -> np.ndarray:
        return self.d2(F) <= self.r2_core

    def to_dict(self) -> dict:
        return {"mu": self.mu.tolist(), "P": self.P.tolist(), "lam": self.lam.tolist(),
                "sres2": float(self.sres2), "r2": float(self.r2), "r2_core": float(self.r2_core)}

    @classmethod
    def from_dict(cls, d: dict) -> StateDomain:
        return cls(mu=np.asarray(d["mu"]), P=np.asarray(d["P"]), lam=np.asarray(d["lam"]),
                   sres2=float(d["sres2"]), r2=float(d["r2"]), r2_core=float(d["r2_core"]))


def fit_state_domain(F, c_omega: float = 2.0, k_max: int = 5, q: float = 0.99,
                     var_floor_rel: float = 1e-3) -> StateDomain:
    """Fit a domain to samples ``F`` (n, m) of the state: ``r2 = c_omega * quantile_q(d2(F))``."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    n, m = F.shape
    mu = F.mean(axis=0)
    Fc = F - mu
    k = min(int(k_max), m)
    C = (Fc.T @ Fc) / n
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    P = vecs[:, :k]
    lam = np.maximum(vals[:k], var_floor_rel * max(float(vals[:k].mean()), 1e-300))
    lam = np.maximum(lam, 1e-300)
    if k >= m:
        sres2 = 0.0
    else:
        z = Fc @ P
        res2 = np.maximum((Fc**2).sum(axis=1) - (z**2).sum(axis=1), 0.0)
        sres2 = max(float(res2.mean()), var_floor_rel * float(lam.mean()))
    dom = StateDomain(mu, P, lam, sres2, r2=1.0)
    dom.r2 = float(c_omega * np.quantile(dom.d2(F), q))
    dom.r2_core = dom.r2 / 4.0
    return dom
