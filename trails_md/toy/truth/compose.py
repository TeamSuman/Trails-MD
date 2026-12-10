"""Truth for separable landscapes by composition of 1-D / 2-D factors.

API (duck-typed; used by ``EmbeddedSwitches``). ``ProductTruth(factors, n_per_dim,
merge_kt=1.0, coords=None)``:

* ``factors``: sequence of independent factors. Each factor is a ``Landscape``
  (or anything exposing ``dim`` in {1, 2}, ``kT``, ``bounds``, ``energy``,
  ``gradient``, optional ``diffusion``/``D0``). The joint energy is the sum of
  factor energies, so the joint process is the product of independent processes
  (all factors must share kT and time units).
* ``coords``: optional list; ``coords[k]`` = tuple of the global latent indices
  that factor k acts on (default: consecutive blocks in factor order). Free
  diffusion in a box is just a factor with one basin.
* ``n_per_dim``: int, or one int/tuple per factor.

A joint basin is a tuple of per-factor basin labels (from each factor's grid
watershed, ordered by ascending energy). Its flat label is the C-order
ravel of that tuple (factor 0 most significant); ``shape`` gives the radices.

Methods: ``rate_matrix()`` (Kronecker-sum generator between joint basins),
``stationary()``, ``edges()`` (joint basins differing in exactly one factor with
non-zero rate), ``label_of(x)`` (joint label for latent points x, shape (n, D)),
``exit(label)`` -> (lam1, {neighbour label: prob}) for the joint basin (Dirichlet
eigenvalues add over factors; the exit channel is chosen with probability
proportional to lam_k * p_k), ``mfpt_basins(targets)`` and
``committor_basins(A, B)`` on the lumped basin chain.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .grid import GridGenerator, basin_partition, basin_rates, exit_eigenpair


class ProductTruth:
    def __init__(self, factors, n_per_dim, merge_kt=1.0, coords=None):
        self.factors = list(factors)
        nf = len(self.factors)
        if coords is None:
            coords, o = [], 0
            for f in self.factors:
                coords.append(tuple(range(o, o + f.dim)))
                o += f.dim
        self.coords = [tuple(c) for c in coords]
        self.n_latent = 1 + max(max(c) for c in self.coords)
        npd = list(n_per_dim) if hasattr(n_per_dim, "__len__") and not np.isscalar(n_per_dim) else [n_per_dim] * nf
        self.gens = [GridGenerator(f, npd[k]) for k, f in enumerate(self.factors)]
        self.parts = [basin_partition(g, merge_kt) for g in self.gens]
        self.shape = tuple(p.n_basins for p in self.parts)
        self.n_basins = int(np.prod(self.shape))
        self._K = [basin_rates(g, p) for g, p in zip(self.gens, self.parts)]
        self._exit_cache = {}

    def unravel(self, label):
        return np.unravel_index(label, self.shape)

    def ravel(self, states):
        return int(np.ravel_multi_index(tuple(states), self.shape))

    def rate_matrix(self, sparse=False):
        mats = []
        for k, Kk in enumerate(self._K):
            left = sp.identity(int(np.prod(self.shape[:k])), format="csr")
            right = sp.identity(int(np.prod(self.shape[k + 1:])), format="csr")
            mats.append(sp.kron(sp.kron(left, sp.csr_matrix(Kk)), right))
        K = sum(mats).tocsr()
        return K if sparse else K.toarray()

    def stationary(self):
        p = np.ones(1)
        for part in self.parts:
            p = np.kron(p, part.pop)
        return p

    def edges(self):
        out = set()
        K = self.rate_matrix(sparse=True).tocoo()
        for a, b, v in zip(K.row, K.col, K.data):
            if a < b and v > 0:
                out.add((int(a), int(b)))
            elif a > b and v > 0:
                out.add((int(b), int(a)))
        return out

    def label_of(self, x):
        x = np.atleast_2d(x)
        st = []
        for g, p, c in zip(self.gens, self.parts, self.coords):
            st.append(p.labels.reshape(-1)[g.locate(x[:, list(c)])])
        return np.ravel_multi_index(tuple(st), self.shape)

    def _factor_exit(self, k, s):
        if (k, s) not in self._exit_cache:
            r = exit_eigenpair(self.gens[k], self.parts[k].mask(s), self.parts[k])
            self._exit_cache[(k, s)] = r
        return self._exit_cache[(k, s)]

    def exit(self, label):
        st = self.unravel(label)
        lams, probs = [], {}
        for k, s in enumerate(st):
            if self.parts[k].n_basins == 1 or not np.isfinite(self.parts[k].saddle[s].min()):
                lams.append(0.0)
                continue
            r = self._factor_exit(k, s)
            lams.append(r.lam1)
            for b, pb in r.exit_prob.items():
                new = list(st)
                new[k] = b
                probs[self.ravel(new)] = r.lam1 * pb
        lam = float(sum(lams))
        return lam, {b: v / lam for b, v in probs.items()} if lam > 0 else {}

    def mfpt_basins(self, targets):
        """Mean first-passage time (from each joint basin) to any basin in ``targets``."""
        K = self.rate_matrix()
        T = np.zeros(self.n_basins, bool)
        T[list(targets)] = True
        I = np.flatnonzero(~T)
        t = np.zeros(self.n_basins)
        t[I] = np.linalg.solve(-K[np.ix_(I, I)], np.ones(I.size))
        return t

    def committor_basins(self, A, B):
        K = self.rate_matrix()
        a = np.zeros(self.n_basins, bool)
        b = np.zeros(self.n_basins, bool)
        a[list(A)], b[list(B)] = True, True
        I = np.flatnonzero(~(a | b))
        q = np.zeros(self.n_basins)
        q[b] = 1.0
        q[I] = np.linalg.solve(-K[np.ix_(I, I)], K[np.ix_(I, np.flatnonzero(b))].sum(axis=1))
        return q
