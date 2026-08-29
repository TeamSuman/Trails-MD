"""Grid-exact reference committor for overdamped Langevin on a 2-D potential.

Discretizes the diffusion as a detailed-balance nearest-neighbour Markov chain
on a regular grid -- hop weight ``exp(-(V_j - V_i) / (2 kT))`` -- and solves the
committor boundary-value problem on that chain exactly (sparse direct solve).
As the grid refines this converges to the PDE committor of the generator
``kT Laplacian - grad V . grad``; the chain form is used because it is an
M-matrix by construction (monotone, well conditioned) at any resolution.
"""

from __future__ import annotations

import numpy as np


def _in_box(x: float, y: float, box) -> bool:
    return box[0][0] <= x <= box[0][1] and box[1][0] <= y <= box[1][1]


def grid_committor(
    potential,
    bounds,
    n_grid: int,
    kT: float,
    source,
    target,
):
    """Return ``(q, (xs, ys))`` with ``q[ix, iy]`` the committor at grid node
    ``(xs[ix], ys[iy])``; reflecting at the domain edges, absorbing on the
    source (q=0) and target (q=1) boxes.
    """
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve

    xs = np.linspace(bounds[0][0], bounds[0][1], n_grid)
    ys = np.linspace(bounds[1][0], bounds[1][1], n_grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = potential.energy(np.column_stack([X.ravel(), Y.ravel()])).reshape(n_grid, n_grid)

    def node(ix, iy):
        return ix * n_grid + iy

    in_source = np.zeros((n_grid, n_grid), dtype=bool)
    in_target = np.zeros((n_grid, n_grid), dtype=bool)
    for ix in range(n_grid):
        for iy in range(n_grid):
            in_source[ix, iy] = _in_box(xs[ix], ys[iy], source)
            in_target[ix, iy] = _in_box(xs[ix], ys[iy], target)

    interior = ~(in_source | in_target)
    interior_ids = {node(ix, iy): k for k, (ix, iy) in enumerate(zip(*np.nonzero(interior), strict=False))}
    n_int = len(interior_ids)
    A = lil_matrix((n_int, n_int))
    rhs = np.zeros(n_int)

    neighbours = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for (ix, iy), k in zip(zip(*np.nonzero(interior), strict=False), range(n_int), strict=False):
        total = 0.0
        for dx, dy in neighbours:
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < n_grid and 0 <= jy < n_grid):
                continue  # reflecting edge: no hop
            # Clip the log-weight: a hop up a near-infinite wall has rate ~0 and
            # a hop down it saturates; without the clip exp() overflows on steep
            # repulsive walls and the linear system degenerates to singular.
            w = np.exp(np.clip(-(V[jx, jy] - V[ix, iy]) / (2.0 * kT), -60.0, 60.0))
            total += w
            if in_target[jx, jy]:
                rhs[k] += w  # q = 1 there
            elif in_source[jx, jy]:
                pass  # q = 0 there
            else:
                A[k, interior_ids[node(jx, jy)]] -= w
        A[k, k] += total
    q_int = spsolve(A.tocsr(), rhs)

    q = np.empty((n_grid, n_grid))
    q[in_source] = 0.0
    q[in_target] = 1.0
    for (ix, iy), k in zip(zip(*np.nonzero(interior), strict=False), range(n_int), strict=False):
        q[ix, iy] = q_int[k]
    return np.clip(q, 0.0, 1.0), (xs, ys)
