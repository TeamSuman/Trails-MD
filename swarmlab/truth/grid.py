"""Grid generator and exact reference solvers (d = 1, 2, 3).

The grid is *cell-centred*: ``n`` cells per axis tile ``bounds`` exactly, nodes sit
at the cell centres and reflecting boundaries are the outer cell faces (second-order
accurate, uniform node volumes, so ``pi_i ∝ exp(-V_i/kT)`` is the exact stationary
vector of the chain). Nodes are flattened in C order (axis 0 slowest); every
"field" returned is shaped ``gen.shape``; masks may be given flat or grid-shaped.

Limitations: only the diagonal of D(x) is used (off-diagonal terms are ignored);
log rate differences are clipped at +-50 (|dV| > 100 kT per cell edge), which only
matters on vertical walls where pi is negligible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu

_CLIP = 50.0


def _flat(mask, n):
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.size != n:
        raise ValueError("mask size does not match grid")
    return m


class GridGenerator:
    """Sparse generator L of the detailed-balance nearest-neighbour jump process.

    Rate i->j along axis a: ``(D_aa_edge / h_a^2) * exp(-(V_j - V_i) / 2kT)`` with
    ``D_aa_edge`` the mean of the two nodes' diagonal entries. ``L[i, j]`` is the
    rate i->j, rows sum to zero, so ``(L f)_i = sum_j L_ij (f_j - f_i)``.
    """

    def __init__(self, land, n_per_dim, bounds=None):
        d = int(land.dim)
        if d not in (1, 2, 3):
            raise ValueError("GridGenerator supports d = 1, 2, 3")
        n = (int(n_per_dim),) * d if np.isscalar(n_per_dim) else tuple(int(k) for k in n_per_dim)
        if len(n) != d:
            raise ValueError("n_per_dim length must equal land.dim")
        b = np.asarray(land.bounds if bounds is None else bounds, dtype=float)
        self.land, self.dim, self.shape, self.kT = land, d, n, float(land.kT)
        self.bounds = b
        self.h = (b[1] - b[0]) / np.asarray(n, dtype=float)
        self.axes = [b[0, k] + self.h[k] * (np.arange(n[k]) + 0.5) for k in range(d)]
        mesh = np.meshgrid(*self.axes, indexing="ij")
        self.points = np.stack([m.ravel() for m in mesh], axis=1)
        self.n = N = self.points.shape[0]
        self.V = np.asarray(land.energy(self.points), dtype=float).reshape(N)
        if land.has_constant_diffusion:
            Dd = np.full((N, d), float(land.D0))
        else:
            Dd = np.einsum("nii->ni", np.asarray(land.diffusion(self.points), dtype=float))

        idx = np.arange(N).reshape(n)
        los, his, cs, axs = [], [], [], []
        for a in range(d):
            lo = np.take(idx, np.arange(n[a] - 1), axis=a).ravel()
            hi = np.take(idx, np.arange(1, n[a]), axis=a).ravel()
            los.append(lo)
            his.append(hi)
            cs.append(0.5 * (Dd[lo, a] + Dd[hi, a]) / self.h[a] ** 2)
            axs.append(np.full(lo.size, a))
        self.edge_lo, self.edge_hi = np.concatenate(los), np.concatenate(his)
        self.edge_c, self.edge_axis = np.concatenate(cs), np.concatenate(axs)
        x = np.clip((self.V[self.edge_hi] - self.V[self.edge_lo]) / (2 * self.kT), -_CLIP, _CLIP)
        up, dn = self.edge_c * np.exp(-x), self.edge_c * np.exp(x)
        off = sp.coo_matrix(
            (np.concatenate([up, dn]),
             (np.concatenate([self.edge_lo, self.edge_hi]), np.concatenate([self.edge_hi, self.edge_lo]))),
            shape=(N, N),
        ).tocsr()
        self.L = (off - sp.diags(np.asarray(off.sum(axis=1)).ravel())).tocsr()
        w = -(self.V - self.V.min()) / self.kT
        pi = np.exp(w)
        self.pi = pi / pi.sum()

    # ---- helpers -----------------------------------------------------------
    def grid(self, field):
        return np.asarray(field).reshape(self.shape)

    def mask(self, fn):
        """Boolean grid mask from ``fn(points (N,d)) -> (N,)``."""
        return self.grid(np.asarray(fn(self.points), dtype=bool))

    def locate(self, x):
        """Flat index of the cell containing each row of x (clipped to the grid)."""
        x = np.atleast_2d(x)
        i = np.floor((x - self.bounds[0]) / self.h).astype(int)
        i = np.clip(i, 0, np.asarray(self.shape) - 1)
        return np.ravel_multi_index(tuple(i.T), self.shape)

    def interp(self, field, x):
        """Multilinear interpolation of a grid field at points x (n, d)."""
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator(self.axes, self.grid(field), bounds_error=False, fill_value=None)
        return f(np.atleast_2d(x))

    def symmetrized(self):
        """Symmetric matrix S = Pi^{1/2} L Pi^{-1/2} (off-diagonal = edge conductance)."""
        diag = self.L.diagonal()
        off = self.L - sp.diags(diag)
        return (off.multiply(off.T).sqrt() + sp.diags(diag)).tocsr()


def stationary(gen):
    """Exact stationary distribution (Boltzmann on the grid), shaped gen.shape."""
    return gen.grid(gen.pi)


def committor(gen, A_mask, B_mask):
    """P(hit B before A); q=0 on A, q=1 on B. Exact sparse solve on the chain."""
    A, B = _flat(A_mask, gen.n), _flat(B_mask, gen.n)
    if (A & B).any():
        raise ValueError("A and B overlap")
    I = np.flatnonzero(~(A | B))
    q = np.zeros(gen.n)
    q[B] = 1.0
    if I.size:
        LI = gen.L[I]
        rhs = -np.asarray(LI[:, np.flatnonzero(B)].sum(axis=1)).ravel()
        q[I] = splu(LI[:, I].tocsc()).solve(rhs)
    return gen.grid(np.clip(q, 0.0, 1.0))


def mfpt(gen, target_mask):
    """Mean first-passage time to the target set (0 on target), shaped gen.shape."""
    T = _flat(target_mask, gen.n)
    I = np.flatnonzero(~T)
    t = np.zeros(gen.n)
    if I.size:
        t[I] = splu((-gen.L[I][:, I]).tocsc()).solve(np.ones(I.size))
    return gen.grid(t)


# ---- basin partition ---------------------------------------------------------
@dataclass
class Partition:
    labels: np.ndarray  # grid-shaped int labels 0..K-1, ordered by minimum energy
    min_index: np.ndarray  # (K,) flat node of each basin's grid minimum
    min_energy: np.ndarray  # (K,) V at that node
    saddle: np.ndarray  # (K, K) lowest connecting edge energy (inf if not adjacent)
    saddle_node: np.ndarray  # (K, K) flat node (higher end of the lowest edge), -1 if none
    pop: np.ndarray  # (K,) equilibrium probability of each basin
    shape: tuple = field(default=())

    @property
    def n_basins(self):
        return self.min_index.size

    def mask(self, k):
        return self.labels == k


def _pair_saddles(gen, lab):
    """Lowest connecting edge for each pair of differing labels: {(a,b): (energy, node)}."""
    la, lb = lab[gen.edge_lo], lab[gen.edge_hi]
    diff = la != lb
    if not diff.any():
        return {}
    a, b = np.minimum(la, lb)[diff], np.maximum(la, lb)[diff]
    hi_is_hi = gen.V[gen.edge_hi] >= gen.V[gen.edge_lo]
    node = np.where(hi_is_hi, gen.edge_hi, gen.edge_lo)[diff]
    s = gen.V[node]
    order = np.lexsort((s, b, a))
    a, b, s, node = a[order], b[order], s[order], node[order]
    first = np.ones(a.size, dtype=bool)
    first[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    return {(int(i), int(j)): (float(e), int(nd)) for i, j, e, nd in zip(a[first], b[first], s[first], node[first])}


def basin_partition(gen, merge_kt=1.0):
    """Steepest-descent watershed; basins whose barrier to a neighbour is below
    ``merge_kt`` kT (measured from the shallower minimum) are merged. Labels are
    ordered by ascending minimum energy. Ties (plateaus) break by node index."""
    N, d = gen.n, gen.dim
    order = np.argsort(gen.V, kind="stable")
    rank = np.empty(N, dtype=np.int64)
    rank[order] = np.arange(N)
    R = rank.reshape(gen.shape)
    best = R.copy()
    Rp = np.pad(R, 1, constant_values=N + 1)
    for a in range(d):
        for s in (-1, 1):
            sl = [slice(1, 1 + n) for n in gen.shape]
            sl[a] = slice(1 + s, 1 + s + gen.shape[a])
            best = np.minimum(best, Rp[tuple(sl)])
    nxt = order[best.ravel()]
    while True:
        n2 = nxt[nxt]
        if np.array_equal(n2, nxt):
            break
        nxt = n2
    roots, raw = np.unique(nxt, return_inverse=True)
    raw = raw.reshape(-1)
    emin = gen.V[roots]
    parent = list(range(roots.size))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    comp_e = emin.copy()
    for (ra, rb), (s, _) in sorted(_pair_saddles(gen, raw).items(), key=lambda kv: kv[1][0]):
        ca, cb = find(ra), find(rb)
        if ca == cb:
            continue
        if s - max(comp_e[ca], comp_e[cb]) < merge_kt * gen.kT:
            lo_c, hi_c = (ca, cb) if comp_e[ca] <= comp_e[cb] else (cb, ca)
            parent[hi_c] = lo_c
    comp = np.array([find(i) for i in range(roots.size)])
    uc = np.unique(comp)
    # representative minimum of each merged basin = lowest root energy
    rep = np.array([roots[comp == c][np.argmin(emin[comp == c])] for c in uc])
    o = np.argsort(gen.V[rep], kind="stable")
    uc, rep = uc[o], rep[o]
    new_of_comp = {int(c): k for k, c in enumerate(uc)}
    lab = np.array([new_of_comp[int(c)] for c in comp])[raw]
    K = uc.size
    sad = np.full((K, K), np.inf)
    sn = np.full((K, K), -1, dtype=np.int64)
    for (a, b), (e, nd) in _pair_saddles(gen, lab).items():
        sad[a, b] = sad[b, a] = e
        sn[a, b] = sn[b, a] = nd
    pop = np.bincount(lab, weights=gen.pi, minlength=K)
    return Partition(gen.grid(lab), rep, gen.V[rep], sad, sn, pop, gen.shape)


# ---- rates -------------------------------------------------------------------
def _cores(gen, part, core_frac):
    flat = part.labels.reshape(-1)
    cores = []
    for a in range(part.n_basins):
        top = part.saddle[a].min()
        thr = part.min_energy[a] + core_frac * (top - part.min_energy[a]) if np.isfinite(top) else np.inf
        cores.append((flat == a) & (gen.V <= thr + 1e-12))
    return cores


def basin_rates(gen, part, core_frac=0.5, return_details=False):
    """Rate matrix K[a, b] (a != b; diagonal = -row sum) between basins.

    Transition-path-theory style: basin a's *core* is the part of the basin below
    ``min + core_frac * (lowest saddle - min)``. Starting from the equilibrium
    distribution on core(a), solve the exact first-passage problem to the union of
    the other basins' cores: tau_a = mean exit time, p_ab = probability that core b
    is hit first, and ``K[a, b] = p_ab / tau_a``. Using cores (not the full
    basins) removes dividing-surface recrossing, so for a double well K equals
    1/MFPT = the Kramers-type rate rather than the 2x larger TST rate.
    """
    Kn = part.n_basins
    cores = _cores(gen, part, core_frac)
    K = np.zeros((Kn, Kn))
    tau = np.full(Kn, np.inf)
    P = np.zeros((Kn, Kn))
    for a in range(Kn):
        others = [b for b in range(Kn) if b != a and np.isfinite(part.saddle[b].min())]
        if not others or not np.isfinite(part.saddle[a].min()):
            continue
        S = np.any([cores[b] for b in others], axis=0)
        I = np.flatnonzero(~S)
        w = np.where(cores[a], gen.pi, 0.0)[I]
        w = w / w.sum()
        lu = splu((-gen.L[I][:, I]).tocsc())
        LI = gen.L[I]
        tau[a] = w @ lu.solve(np.ones(I.size))
        for b in others:
            P[a, b] = w @ lu.solve(np.asarray(LI[:, np.flatnonzero(cores[b])].sum(axis=1)).ravel())
        P[a] /= P[a].sum()  # exact in theory; removes solver round-off
        K[a] = P[a] / tau[a]
        K[a, a] = -K[a].sum()
    if return_details:
        return K, {"tau": tau, "hit_prob": P, "cores": cores}
    return K


# ---- Dirichlet exit problem --------------------------------------------------
@dataclass
class ExitResult:
    lam1: float  # principal Dirichlet eigenvalue of -L restricted to the basin
    u1: np.ndarray  # right eigenfunction (L u = -lam u), grid-shaped, max = 1, 0 outside
    qsd: np.ndarray  # quasi-stationary distribution (left eigenvector), sums to 1
    exit_dist: np.ndarray  # grid-shaped, sums to 1: QSD flux leaving each boundary node
    exit_prob: dict  # neighbouring basin label -> probability of exiting into it
    flux_total: float  # sum of QSD exit fluxes (== lam1 up to solver tolerance)


def exit_eigenpair(gen, basin_mask, partition=None):
    """Principal Dirichlet eigenpair of the generator on the basin (killed on exit).

    Solved on the symmetrised operator with shift-invert near zero. ``exit_prob``
    needs ``partition`` (labels of the nodes the flux lands on)."""
    m = _flat(basin_mask, gen.n)
    I = np.flatnonzero(m)
    S = gen.symmetrized()[I][:, I]
    if I.size < 3:
        vals, vecs = np.linalg.eigh(-S.toarray())
        lam, phi = vals[0], vecs[:, 0]
    else:
        vals, vecs = eigsh(-S.tocsc(), k=1, sigma=0.0, which="LM")
        lam, phi = vals[0], vecs[:, 0]
    phi = np.abs(phi) if (phi > 0).all() or (phi < 0).all() else phi * np.sign(phi[np.argmax(np.abs(phi))])
    dv = gen.V[I] - gen.V.min()
    with np.errstate(over="ignore", invalid="ignore"):
        u = np.where(phi > 0, phi * np.exp(np.minimum(dv / (2 * gen.kT), 700.0)), 0.0)
    qs = phi * np.exp(-dv / (2 * gen.kT))
    qs = qs / qs.sum()
    u = u / u.max()
    u_full, q_full = np.zeros(gen.n), np.zeros(gen.n)
    u_full[I], q_full[I] = u, qs
    O = np.flatnonzero(~m)
    coo = gen.L[I][:, O].tocoo()
    flux = qs[coo.row] * coo.data
    ex = np.zeros(gen.n)
    np.add.at(ex, I[coo.row], flux)
    tot = float(flux.sum())
    prob = {}
    if partition is not None and tot > 0:
        lab = partition.labels.reshape(-1)[O[coo.col]]
        for k in np.unique(lab):
            prob[int(k)] = float(flux[lab == k].sum() / tot)
    return ExitResult(float(lam), gen.grid(u_full), gen.grid(q_full),
                      gen.grid(ex / tot if tot > 0 else ex), prob, tot)
