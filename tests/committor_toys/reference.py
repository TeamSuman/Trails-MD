"""Grid-exact reference committor for overdamped Langevin on a 2-D potential.

Discretizes the diffusion as a detailed-balance nearest-neighbour Markov chain
on a regular grid and solves the committor boundary-value problem on that chain
exactly (sparse direct solve). The hop weight along axis ``a`` is
``exp(-(V_j - V_i) / (2 kT)) / h_a**2``: the ``1/h**2`` makes the chain the
finite-difference generator ``kT Laplacian - grad V . grad`` on a grid whose
spacings ``hx`` and ``hy`` differ (non-square bounds or ``n_grid``). Without it
the chain is only correct for ``hx == hy``.
"""

from __future__ import annotations

import numpy as np


def grid_committor(potential, bounds, n_grid, kT: float, source, target):
    """Return ``(q, (xs, ys))`` with ``q[ix, iy]`` the committor at node
    ``(xs[ix], ys[iy])``; reflecting at the domain edges, absorbing on the
    source (q=0) and target (q=1) boxes.

    ``n_grid`` is the node count per axis: an int, or ``(nx, ny)``.
    """
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve

    nx, ny = (n_grid, n_grid) if np.isscalar(n_grid) else (int(n_grid[0]), int(n_grid[1]))
    xs = np.linspace(bounds[0][0], bounds[0][1], nx)
    ys = np.linspace(bounds[1][0], bounds[1][1], ny)
    inv_h2 = (1.0 / (xs[1] - xs[0]) ** 2, 1.0 / (ys[1] - ys[0]) ** 2)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = potential.energy(np.column_stack([X.ravel(), Y.ravel()])).reshape(nx, ny)

    def inside(box):
        return (
            (X >= box[0][0]) & (X <= box[0][1]) & (Y >= box[1][0]) & (Y <= box[1][1])
        )

    in_source, in_target = inside(source), inside(target)
    interior = ~(in_source | in_target)
    cells = list(zip(*np.nonzero(interior), strict=True))
    ids = {c: k for k, c in enumerate(cells)}
    A = lil_matrix((len(cells), len(cells)))
    rhs = np.zeros(len(cells))

    for (ix, iy), k in ids.items():
        total = 0.0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < nx and 0 <= jy < ny):
                continue  # reflecting edge: no hop
            # Clip the log-weight so steep repulsive walls cannot overflow exp().
            w = np.exp(np.clip(-(V[jx, jy] - V[ix, iy]) / (2.0 * kT), -60.0, 60.0))
            w *= inv_h2[0] if dx else inv_h2[1]
            total += w
            if in_target[jx, jy]:
                rhs[k] += w
            elif not in_source[jx, jy]:
                A[k, ids[(jx, jy)]] -= w
        A[k, k] += total
    q_int = spsolve(A.tocsr(), rhs)

    q = np.empty((nx, ny))
    q[in_source] = 0.0
    q[in_target] = 1.0
    for c, k in ids.items():
        q[c] = q_int[k]
    return np.clip(q, 0.0, 1.0), (xs, ys)
