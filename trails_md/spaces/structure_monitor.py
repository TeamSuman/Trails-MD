"""Per-iteration structural sanity monitor of the simulated molecule.

For every new frame of an iteration the monitor computes, on the heavy atoms of the
monitored molecule (default: the protein) made whole by chaining them in index order
(:func:`trails_md.spaces.features.make_whole_chain`):

- ``min_image_A``: the smallest distance between the molecule and any of its own
  periodic images (:func:`min_image_distance`). Below the non-bonded cut-off the
  molecule interacts directly with its image (an artefact of a box too small for the
  conformation reached);
- ``rg_A``: the radius of gyration (unweighted, heavy atoms);
- ``max_ca_gap_A``: the largest distance between consecutive C-alpha atoms (index
  order), which exposes a chain broken by the storage or by the dynamics.

Any reduced cell is handled exactly: rectangular, GROMACS rhombic dodecahedron and
truncated octahedron, or a general triclinic cell. No MDAnalysis neighbour search is
used (its default ``nsgrid`` and ``pkdtree`` methods miss pairs in triclinic boxes in
MDAnalysis 2.10, Task 7e); pair distances are plain Euclidean distances between
explicitly translated copies.

The monitor only reads frames: it never changes features, spawning or any random
stream unless ``exclude_image_contact_from_spawning`` is set.
"""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from trails_md.spaces.features import (
    WHOLE_LINK_FRACTION,
    WholeMoleculeError,
    _box_geometry,
    _usable_box,
    make_whole_chain,
)

#: Atoms monitored when ``structure_monitor_selection`` is not set: the protein,
#: hydrogens removed by name (see :func:`heavy_atoms`).
DEFAULT_MONITOR_SELECTION = "protein"

#: Per-frame ``min_image_A`` values are exact below this many cut-offs (and at least
#: this far, see :func:`report_cap_A`); larger values are stored as the cap itself.
#: The iteration minimum ``min_image_A_min`` is always exact.
REPORT_CAP_CUTOFFS = 2.0
#: Report cap when no cut-off is known (A).
REPORT_CAP_NO_CUTOFF_A = 20.0

# (box bytes, quantised reach) -> (vectors, lengths). NVT boxes repeat every frame.
_LATTICE_CACHE: dict[tuple[bytes, float], tuple[np.ndarray, np.ndarray]] = {}
# Below this many candidate pairs the slab distances are a dense matrix; above, a k-d tree.
_DENSE_PAIRS = 200_000
# First slab depth beyond the lower bound (A); doubled until the search is exact.
_SLAB_START_A = 2.0
# Slack (A) on lower bounds and slab edges, far above float32 rounding of
# coordinates of a few hundred A: slabs only grow, so results stay exact.
_SLACK_A = 1e-3


def report_cap_A(cutoff_A: float | None) -> float:
    """Cap above which per-frame ``min_image_A`` values are not resolved (A)."""
    if cutoff_A is None:
        return REPORT_CAP_NO_CUTOFF_A
    return max(REPORT_CAP_CUTOFFS * float(cutoff_A), float(cutoff_A) + 1.0)


# --------------------------------------------------------------------------- lattice
def lattice_vectors(dimensions, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Every non-zero lattice vector of the cell no longer than ``reach``, one per +/- pair.

    Returns ``(vectors (k, 3), lengths (k,))`` sorted by length. The enumeration is
    complete for any cell: a lattice vector ``L = n @ M`` (rows of ``M`` the box
    vectors) has ``n_k = L . r_k`` with ``r_k`` the k-th reciprocal vector,
    ``|r_k| = 1 / h_k`` (``h_k`` the distance between the cell faces spanned by the
    other two box vectors), so ``|n_k| <= |L| / h_k <= reach / h_k``. Only one of
    ``L`` and ``-L`` is kept (the first non-zero index positive): the distance from
    a molecule to its image through ``L`` equals that through ``-L``.
    """
    box = _usable_box(dimensions)
    if box is None:
        raise ValueError(f"no periodic box: {dimensions!r}")
    # Quantise the reach upward: a longer reach only adds vectors (still complete).
    reach_q = float(math.ceil(max(float(reach), 0.0)))
    key = (box.tobytes(), reach_q)
    hit = _LATTICE_CACHE.get(key)
    if hit is not None:
        return hit
    matrix, inv, _ = _box_geometry(box)
    heights = 1.0 / np.linalg.norm(inv, axis=0)
    nmax = np.floor(reach_q / heights + 1e-9).astype(int)
    axes = [np.arange(-k, k + 1) for k in nmax]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    # One of each +/- pair: first non-zero index positive.
    first = np.where(grid[:, 0] != 0, grid[:, 0], np.where(grid[:, 1] != 0, grid[:, 1], grid[:, 2]))
    grid = grid[first > 0]
    vectors = grid @ matrix
    lengths = np.linalg.norm(vectors, axis=1)
    keep = lengths <= reach_q + 1e-9
    order = np.argsort(lengths[keep], kind="stable")
    hit = (vectors[keep][order], lengths[keep][order])
    if len(_LATTICE_CACHE) > 1024:
        _LATTICE_CACHE.clear()
    _LATTICE_CACHE[key] = hit
    return hit


def shortest_lattice_vector(dimensions) -> float:
    """Length of the shortest non-zero lattice vector: the box's minimum image distance (A)."""
    box = _usable_box(dimensions)
    if box is None:
        return math.inf
    matrix, _, _ = _box_geometry(box)
    _, lengths = lattice_vectors(box, float(np.linalg.norm(matrix, axis=1).min()))
    return float(lengths[0])


# ----------------------------------------------------------------- image distance
def _min_pair_distance(a: np.ndarray, b: np.ndarray, tau: float) -> float:
    """Smallest distance between rows of ``a`` and ``b`` if it is below ``tau``, else inf."""
    if len(a) == 0 or len(b) == 0:
        return math.inf
    if len(a) * len(b) <= _DENSE_PAIRS:
        from scipy.spatial.distance import cdist

        m = float(cdist(a, b).min())
        return m if m < tau else math.inf
    from scipy.spatial import cKDTree

    small, large = (a, b) if len(a) <= len(b) else (b, a)
    d, _ = cKDTree(large).query(small, k=1, distance_upper_bound=tau)
    m = float(np.min(d))
    return m if m < tau else math.inf


def _min_image_core(
    x: np.ndarray,
    proj: np.ndarray,
    vectors: np.ndarray,
    lengths: np.ndarray,
    best: float,
    pmin: np.ndarray | None = None,
    pmax: np.ndarray | None = None,
) -> float:
    """``min(true image distance, best)`` given the projections ``proj = unit(vectors) @ x.T``.

    ``proj``: (k, n), one row per lattice vector; ``pmin``/``pmax`` its row extremes
    (computed if not given).

    ``vectors`` must hold every lattice vector (one per +/- pair) that can give a
    distance below ``best``. For the image through ``L`` (unit ``u``, ``p = x . u``),
    ``|x_i - x_j - L| >= |p_i - p_j - |L|| >= |L| - (max p - min p)``, which is the
    lower bound used to order and prune the vectors. A pair closer than ``tau`` has
    ``p_i > min p + |L| - tau`` and ``p_j < max p - |L| + tau``: only those two slabs
    are compared, and ``tau`` grows from just above the bound until either a pair
    below ``tau`` is found (then it is the exact minimum for ``L``) or ``tau`` reaches
    ``best`` (then nothing through ``L`` beats ``best``).
    """
    if len(vectors) == 0:
        return best
    if pmax is None or pmin is None:
        pmax = proj.max(axis=1)
        pmin = proj.min(axis=1)
    lower = lengths - (pmax - pmin) - _SLACK_A
    for k in np.argsort(lower, kind="stable"):
        lb = float(lower[k])
        if lb >= best:
            break
        p = proj[k]
        length = float(lengths[k])
        tau = min(best, max(lb, 0.0) + _SLAB_START_A)
        while True:
            top = x[p > pmin[k] + length - tau - _SLACK_A]
            bottom = x[p < pmax[k] - length + tau + _SLACK_A] + vectors[k]
            m = _min_pair_distance(top, bottom, tau)
            if m < tau:
                best = m
                break
            if tau >= best:
                break
            tau = min(best, max(lb, 0.0) + 2.0 * (tau - max(lb, 0.0)))
    return best


def min_image_distance(positions: np.ndarray, dimensions: np.ndarray, cap: float = math.inf) -> float:
    """Minimum distance (A) between ``positions`` and all their periodic images.

    ``min over i, j and every non-zero lattice vector L of |x_i - (x_j + L)|``; the
    positions must be WHOLE (one molecule, e.g. from
    :func:`~trails_md.spaces.features.make_whole_chain`): a molecule split across the
    boundary has bonded atoms one lattice vector apart, i.e. a distance of a bond
    length to its "image". Exact for any cell (rectangular, GROMACS dodecahedron or
    octahedron, general triclinic): every lattice vector that could matter is
    enumerated (:func:`lattice_vectors`), not only the 26 neighbours of a reduced
    cell, which are enough only while the molecule is small compared with the cell.

    ``cap``: return ``min(true distance, cap)`` exactly, resolving nothing above
    ``cap`` (much cheaper when the molecule is far from its images). No periodic
    box (None, zero or non-finite dimensions): ``inf``.
    """
    box = _usable_box(dimensions)
    if box is None:
        return math.inf
    x = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    best = min(float(cap), shortest_lattice_vector(box))  # i == j gives the shortest vector
    if len(x) < 2:
        return best
    radius = float(np.linalg.norm(x - x.mean(axis=0), axis=1).max())
    # |x_i - x_j - L| >= |L| - 2 radius: longer vectors cannot beat ``best``.
    vectors, lengths = lattice_vectors(box, 2.0 * radius + best)
    if len(vectors) == 0:
        return best
    proj = (vectors / lengths[:, None]) @ x.T
    return _min_image_core(x, proj, vectors, lengths, best)


def heavy_diameter(positions: np.ndarray) -> float:
    """Largest pair distance (A) of ``positions`` (convex-hull vertices, then all pairs)."""
    from scipy.spatial.distance import pdist

    x = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(x) < 2:
        return 0.0
    pts = x
    if len(x) > 4:
        try:
            from scipy.spatial import ConvexHull

            pts = x[ConvexHull(x).vertices]
        except Exception:  # noqa: BLE001 - flat or collinear input: all points
            pts = x
    return float(pdist(pts).max())


# ------------------------------------------------------------------ atoms, cut-off
_HYDROGEN_NAME = re.compile(r"^\d*H")


def heavy_atoms(atomgroup):
    """``atomgroup`` without hydrogens, judged by element if known, else by name.

    Masses are not used: hydrogen mass repartitioning (4 fs steps) gives hydrogens
    3 u in the run input, and force-field atom types (``HC``, ``HA``) do not match
    ``type H``. Atom names of hydrogens start with ``H`` (or a digit and ``H``).
    """
    try:
        elements = [str(e).strip().upper() for e in atomgroup.elements]
    except Exception:  # noqa: BLE001 - no element attribute
        elements = None
    if elements is not None and all(elements):
        keep = [e != "H" for e in elements]
    else:
        keep = [not _HYDROGEN_NAME.match(str(n).strip().upper()) for n in atomgroup.names]
    return atomgroup[np.asarray(keep, dtype=bool)] if len(atomgroup) else atomgroup


_MDP_LINE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=\s*([^;]*)")


#: rcoulomb and rvdw when an mdp sets neither (GROMACS 2019-2024 mdp defaults, nm).
GROMACS_DEFAULT_CUTOFF_NM = 1.0


def mdp_cutoff_keys(path: str | Path) -> list[str]:
    """The ``rcoulomb`` / ``rvdw`` keys an mdp sets (as written), whatever their value."""
    keys: list[str] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = _MDP_LINE.match(line)
        if m and m.group(1).replace("-", "_").lower() in ("rcoulomb", "rvdw"):
            keys.append(m.group(1))
    return keys


def mdp_cutoff_nm(path: str | Path) -> float | None:
    """Largest of ``rcoulomb`` and ``rvdw`` in a GROMACS mdp (template), in nm, or None.

    Keys are matched with ``-`` and ``_`` equivalent and case-insensitively; a value
    that is not a number (e.g. a ``{placeholder}`` of an mdp template) is ignored.
    """
    values: list[float] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = _MDP_LINE.match(line)
        if not m:
            continue
        key = m.group(1).replace("-", "_").lower()
        if key in ("rcoulomb", "rvdw"):
            try:
                values.append(float(m.group(2).split()[0]))
            except (ValueError, IndexError):
                continue
    return max(values) if values else None


# --------------------------------------------------------------------------- monitor
class StructureMonitor:
    """Per-frame ``min_image_A``, ``rg_A`` and ``max_ca_gap_A`` of one molecule.

    ``indices``: atom indices (into the full system, index order) of the monitored
    heavy atoms; ``ca``: positions within ``indices`` of the C-alpha atoms.
    ``cutoff_A``: the non-bonded cut-off (A) that defines an image contact, or None
    (then contacts are not judged and ``frac_image_contact`` is None).

    Frames are fed with :meth:`observe` (an MDAnalysis timestep, e.g. from the
    feature extractor's own frame loop, so frames are not read twice) or
    :meth:`add_frame`; :meth:`summary` returns the per-frame arrays and the
    iteration's ``min_image_A_min`` (exact) and ``frac_image_contact``.
    """

    def __init__(
        self,
        indices,
        ca=None,
        link_fraction: float = WHOLE_LINK_FRACTION,
        cutoff_A: float | None = None,
        selection: str = DEFAULT_MONITOR_SELECTION,
    ):
        self.indices = np.asarray(indices, dtype=np.intp)
        self.ca = np.asarray([] if ca is None else ca, dtype=np.intp)
        self.link_fraction = float(link_fraction)
        self.cutoff_A = None if cutoff_A is None else float(cutoff_A)
        self.cap_A = report_cap_A(self.cutoff_A)
        self.selection = selection
        self._cells: dict = {}
        self._cells32: dict = {}
        self._lattices: dict = {}
        self.reset()

    @classmethod
    def from_universe(
        cls,
        universe,
        selection: str | None = None,
        fallback_selection: str | None = None,
        **kwargs: Any,
    ) -> "StructureMonitor":
        """Monitor of ``selection`` (default: heavy atoms of the protein).

        An explicit ``selection`` is used as given. Without one, the protein's heavy
        atoms; if the system has no protein, the heavy atoms of
        ``fallback_selection`` (the feature selection). Raises ValueError if the
        selection is empty.
        """
        if selection:
            ag = universe.select_atoms(selection)
            used = selection
        else:
            ag = heavy_atoms(universe.select_atoms(DEFAULT_MONITOR_SELECTION))
            used = f"{DEFAULT_MONITOR_SELECTION} (heavy atoms)"
            if len(ag) == 0 and fallback_selection:
                ag = heavy_atoms(universe.select_atoms(fallback_selection))
                used = f"{fallback_selection} (heavy atoms)"
        if len(ag) == 0:
            raise ValueError(f"structure monitor selection {used!r} matches no atoms")
        names = np.asarray([str(n).strip().upper() for n in ag.names])
        return cls(ag.indices, np.flatnonzero(names == "CA"), selection=used, **kwargs)

    # ------------------------------------------------------------------ per frame
    def whole(self, positions: np.ndarray, dimensions) -> np.ndarray:
        """Monitored atoms made whole (float64); WholeMoleculeError if impossible.

        :func:`~trails_md.spaces.features.make_whole_chain`, with its error message
        naming the offending link (used for the start structure). Frames use
        :meth:`_whole_fast`, which accepts and rejects exactly the same frames.
        """
        return make_whole_chain(
            positions, dimensions, link_fraction=self.link_fraction
        ).astype(np.float64)

    def _cell(self, dimensions):
        """Cached (matrix, inverse, squared link bound, shortest lattice vector, key) or None."""
        if dimensions is None:
            return None
        raw = np.asarray(dimensions, dtype=np.float64)[:6]
        key = raw.tobytes()
        hit = self._cells.get(key, False)
        if hit is not False:
            return hit
        box = _usable_box(raw)
        try:
            geometry = None if box is None else _box_geometry(box)
        except WholeMoleculeError:  # degenerate cell: treated as no periodic box
            geometry = None
        if geometry is None:
            hit = None
        else:
            matrix, inv, h_min = geometry
            bound = self.link_fraction * h_min
            hit = (matrix, inv, bound * bound, shortest_lattice_vector(box), box)
        if len(self._cells) > 256:
            self._cells.clear()
        self._cells[key] = hit
        return hit

    def _cell32(self, cell):
        """float32 transposed (matrix, inverse) of ``cell`` for the batched path, cached."""
        key = cell[4].tobytes()
        hit = self._cells32.get(key)
        if hit is None:
            hit = (cell[0].T.astype(np.float32), cell[1].T.astype(np.float32))
            if len(self._cells32) > 256:
                self._cells32.clear()
            self._cells32[key] = hit
        return hit

    def _whole_fast(self, x: np.ndarray, cell) -> np.ndarray | None:
        """``x`` made whole by chaining (None if a link breaks the bound); same frames as
        :func:`make_whole_chain` accepts.

        Each stored link ``v`` is reduced by rounding its fractional coordinates. If
        its minimum image ``w`` is shorter than half the shortest cell height h, then
        ``|frac_k(w)| <= |w| / h_k < 1/2``, so rounding returns exactly ``w``; and a
        rounded vector no longer than the bound (<= h/2) is the unique minimum
        image. So a frame is accepted iff every minimum-image link is within the
        bound, as in ``make_whole_chain``, and atoms move by integer lattice vectors.
        """
        if cell is None or len(x) < 2:
            return x
        matrix, inv, bound2, _, _ = cell
        links = x[1:] - x[:-1]
        n = np.rint(links @ inv)
        w = links - n @ matrix
        if np.einsum("ij,ij->i", w, w).max() > bound2:
            return None
        out = x.copy()
        out[1:] -= np.cumsum(n, axis=0) @ matrix
        return out

    def _lattice(self, cell, reach: float):
        """(vectors, lengths, unit vectors) of :func:`lattice_vectors`, cached."""
        key = (cell[4].tobytes(), math.ceil(reach))
        hit = self._lattices.get(key)
        if hit is None:
            vectors, lengths = lattice_vectors(cell[4], reach)
            hit = (vectors, lengths, (vectors / lengths[:, None]) if len(vectors) else vectors)
            if len(self._lattices) > 1024:
                self._lattices.clear()
            self._lattices[key] = hit
        return hit

    def _stats(self, positions: np.ndarray, dimensions, cap: float):
        """(min image distance capped at ``cap``, Rg, max C-alpha gap); None if not whole."""
        x = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        cell = self._cell(dimensions)
        x = self._whole_fast(x, cell)
        if x is None:
            return None
        d = x - x.mean(axis=0)
        sq = np.einsum("ij,ij->i", d, d)
        rg = float(np.sqrt(sq.mean()))
        if len(self.ca) >= 2:
            dc = np.diff(x[self.ca], axis=0)
            gap = float(np.sqrt(np.einsum("ij,ij->i", dc, dc).max()))
        else:
            gap = math.nan
        if cell is None:
            return math.inf, rg, gap
        best = min(float(cap), cell[3])  # i == j gives the shortest lattice vector
        if len(x) >= 2:
            vectors, lengths, units = self._lattice(cell, 2.0 * float(np.sqrt(sq.max())) + best)
            if len(vectors):
                best = _min_image_core(x, units @ x.T, vectors, lengths, best)
        return best, rg, gap

    def frame_stats(self, positions: np.ndarray, dimensions, cap: float | None = None) -> dict:
        """Statistics of one frame of the monitored atoms (``positions``: (n, 3), A).

        ``min_image_A`` is exact below ``cap`` (default: exact, no cap) and equals
        ``cap`` otherwise; ``inf`` without a periodic box. A frame that cannot be
        made whole gives NaN for every value.
        """
        out = self._stats(positions, dimensions, math.inf if cap is None else cap)
        if out is None:
            return {"min_image_A": math.nan, "rg_A": math.nan, "max_ca_gap_A": math.nan}
        return {"min_image_A": out[0], "rg_A": out[1], "max_ca_gap_A": out[2]}

    # -------------------------------------------------------------- per iteration
    #: Frames buffered before they are processed together (vectorised).
    CHUNK = 64

    def reset(self) -> None:
        """Forget the frames seen so far (start of an iteration)."""
        self._min_image: list[float] = []
        self._rg: list[float] = []
        self._gap: list[float] = []
        self._buffer: list[tuple[np.ndarray, Any]] = []
        self._run_min = math.inf
        self._n_not_whole = 0
        self.expected: int | None = None
        #: The exception that stopped this iteration's recording (None if none).
        #: Set by :meth:`observe` / :meth:`add_frame`, which never raise: the
        #: monitor runs inside the feature extractor's frame loops.
        self.failed: BaseException | None = None
        #: Wall time spent processing frames since the last reset (s).
        self.seconds = 0.0

    def begin(self, expected_frames: int | None = None) -> None:
        """Start an iteration; at most ``expected_frames`` frames are recorded."""
        self.reset()
        self.expected = expected_frames

    @property
    def n_frames(self) -> int:
        return len(self._min_image) + len(self._buffer)

    @property
    def complete(self) -> bool:
        return self.expected is not None and self.n_frames == self.expected

    def observe(self, ts) -> None:
        """Feed one MDAnalysis timestep (full system). Safe to call from any frame loop.

        Frame 0 of a new pass over the same trajectories restarts an unfinished
        recording; once ``expected`` frames are recorded, further passes (another
        candidate feature type reading the same frames) are ignored.
        """
        if self.failed is not None:
            return
        try:
            if self.expected is not None and self.n_frames >= self.expected:
                return
            if getattr(ts, "frame", None) == 0 and self.n_frames:
                self.begin(self.expected)
            self.add_frame(ts.positions[self.indices], ts.dimensions)
        except Exception as exc:  # noqa: BLE001 - never stop the feature extraction
            self._fail(exc)

    def add_frame(self, positions: np.ndarray, dimensions) -> None:
        """Record one frame of the monitored atoms (``positions``: (n, 3), A).

        Frames are buffered and processed :attr:`CHUNK` at a time; :meth:`summary`
        processes the rest. Never raises: an exception (e.g. a MemoryError in the
        pair distances) marks this iteration's recording failed (:attr:`failed`)
        and later frames are ignored until the next :meth:`begin`.
        """
        if self.failed is not None:
            return
        start = time.perf_counter()
        try:
            box = None if dimensions is None else np.array(dimensions, dtype=np.float64)[:6]
            self._buffer.append((np.array(positions, dtype=np.float32), box))
            if len(self._buffer) >= self.CHUNK:
                self._flush()
        except Exception as exc:  # noqa: BLE001 - never stop the feature extraction
            self._fail(exc)
        finally:
            self.seconds += time.perf_counter() - start

    def _fail(self, exc: BaseException) -> None:
        self.failed = exc
        self._buffer = []

    def _flush(self) -> None:
        """Process the buffered frames, in runs of identical boxes."""
        buffered, self._buffer = self._buffer, []
        i = 0
        while i < len(buffered):
            key = None if buffered[i][1] is None else buffered[i][1].tobytes()
            j = i + 1
            while j < len(buffered) and (
                (None if buffered[j][1] is None else buffered[j][1].tobytes()) == key
            ):
                j += 1
            self._process(np.stack([f[0] for f in buffered[i:j]]), buffered[i][1])
            i = j

    def _process(self, frames: np.ndarray, dimensions) -> None:
        """Frames (F, n, 3) sharing one box: whole-making, Rg, gaps, image distances.

        Arithmetic in float32, the precision of the frames themselves (XTC stores
        0.001 nm); pair distances are evaluated by scipy in float64.

        Whole-making as :meth:`_whole_fast`, for all frames at once. Image distances:
        the lower bounds of every frame are computed together and the frames are
        resolved in increasing order of their bound, so the running minimum drops
        early and most frames need no pair distances at all. Every frame is resolved
        exactly below ``max(cap_A, running minimum)``: its own value is exact below
        the cap, and the iteration minimum is exact.
        """
        n_frames, n_atoms = frames.shape[:2]
        cell = self._cell(dimensions)
        out_mi = np.full(n_frames, math.nan)
        out_rg = np.full(n_frames, math.nan)
        out_gap = np.full(n_frames, math.nan)
        # (F, 3, n): every reduction below runs over the contiguous last axis.
        xt = np.ascontiguousarray(frames.transpose(0, 2, 1), dtype=np.float32)
        ok = np.ones(n_frames, dtype=bool)
        if cell is not None and n_atoms >= 2:
            _, _, bound2, _, _ = cell
            mt32, it32 = self._cell32(cell)
            links = xt[:, :, 1:] - xt[:, :, :-1]
            nint = np.rint(it32 @ links)  # fractional coordinates of each link, rounded
            w = links - mt32 @ nint
            ok = (w * w).sum(axis=1).max(axis=1) <= bound2
            if nint.any():
                xt[:, :, 1:] -= mt32 @ np.cumsum(nint, axis=2)
        centre = xt.mean(axis=2, dtype=np.float64)  # (F, 3)
        sq_mean = (xt * xt).sum(axis=1).mean(axis=1, dtype=np.float64)
        out_rg[ok] = np.sqrt(np.maximum(sq_mean - (centre * centre).sum(axis=1), 0.0))[ok]
        if len(self.ca) >= 2:
            dc = np.diff(xt[:, :, self.ca], axis=2)
            out_gap[ok] = np.sqrt((dc * dc).sum(axis=1).max(axis=1))[ok]
        self._n_not_whole += int(np.count_nonzero(~ok))
        if cell is None:
            out_mi[ok] = math.inf
        elif ok.any():
            shortest = cell[3]
            # Lattice vectors for the largest cap any frame of this chunk can need
            # (the running minimum only decreases): complete for every frame.
            reach_cap = min(max(self.cap_A, self._run_min), shortest)
            # Any pair distance is at most the bounding-box diagonal.
            diag = np.sqrt(((xt.max(axis=2) - xt.min(axis=2)).astype(np.float64) ** 2).sum(axis=1))
            vectors, lengths, units = self._lattice(cell, float(diag[ok].max()) + reach_cap)
            if len(vectors) and n_atoms >= 2:
                proj = units.astype(np.float32) @ xt  # (F, K, n)
                pmax = proj.max(axis=2)
                pmin = proj.min(axis=2)
                lower = (lengths - (pmax - pmin)).min(axis=1) - _SLACK_A
            else:
                proj, lower = None, np.full(n_frames, math.inf)
            for f in np.argsort(np.where(ok, lower, np.inf), kind="stable"):
                if not ok[f]:
                    continue
                best = min(max(self.cap_A, self._run_min), shortest)
                if lower[f] < best:
                    best = _min_image_core(
                        xt[f].T, proj[f], vectors, lengths, best, pmin[f], pmax[f]
                    )
                self._run_min = min(self._run_min, best)
                out_mi[f] = min(best, self.cap_A)
        self._min_image.extend(out_mi.tolist())
        self._rg.extend(out_rg.tolist())
        self._gap.extend(out_gap.tolist())

    def summary(self, duplicate=None) -> dict[str, Any]:
        """Per-frame arrays and the iteration's aggregates.

        ``min_image_A`` (per frame) is exact below ``cap_A`` and ``cap_A`` above it;
        ``min_image_A_min`` is the exact minimum over the frames (None if no frame
        had a periodic box and could be made whole); ``contact`` flags each frame
        closer to its image than the cut-off.

        ``frac_image_contact`` = contact frames / judged frames, both counted over
        the *judged* frames only (``n_judged``): frames that could be made whole
        (a not-whole frame has NaN values and is neither a contact nor judged) and
        that are not flagged in ``duplicate`` (a boolean per frame: e.g. a
        segment's frame 0 that repeats the frame it restarted from, see the core).
        None without a cut-off or without any judged frame. Raises the recording's
        exception if :attr:`failed` is set.
        """
        if self.failed is not None:
            raise RuntimeError(
                f"recording failed: {type(self.failed).__name__}: {self.failed}"
            ) from self.failed
        start = time.perf_counter()
        self._flush()
        self.seconds += time.perf_counter() - start
        mi = np.asarray(self._min_image, dtype=np.float64)
        finite = mi[np.isfinite(mi)]
        run_min = self._run_min if np.isfinite(self._run_min) else None
        judged = ~np.isnan(mi)
        if duplicate is not None:
            duplicate = np.asarray(duplicate, dtype=bool)
            if duplicate.shape != mi.shape:
                raise ValueError(
                    f"duplicate mask has {duplicate.shape[0]} entries for {len(mi)} frames"
                )
            judged &= ~duplicate
        n_judged = int(np.count_nonzero(judged))
        if self.cutoff_A is None or len(mi) == 0:
            frac = None
            contact = np.zeros(len(mi), dtype=bool)
        else:
            contact = np.isfinite(mi) & (mi < self.cutoff_A)
            frac = float(np.count_nonzero(contact & judged)) / n_judged if n_judged else None
        return {
            "min_image_A": mi.astype(np.float32),
            "rg_A": np.asarray(self._rg, dtype=np.float32),
            "max_ca_gap_A": np.asarray(self._gap, dtype=np.float32),
            "contact": contact,
            "cap_A": self.cap_A,
            "cutoff_A": self.cutoff_A,
            "min_image_A_min": run_min if len(finite) else None,
            "frac_image_contact": frac,
            "n_judged": n_judged,
            "judged": judged,
            "n_frames": int(len(mi)),
            "n_not_whole": int(self._n_not_whole),
        }


def box_adequacy(
    positions: np.ndarray, dimensions, cutoff_A: float | None
) -> dict[str, float | None]:
    """Start-up box check of whole ``positions``: image distance vs span + cut-off.

    ``box_min_image_A``: the shortest lattice vector (the distance between a point
    and its nearest image); ``span_A``: the largest heavy-atom pair distance;
    ``start_min_image_A``: the molecule's own distance to its images now. The box is
    adequate for conformations up to the present span while
    ``box_min_image_A >= span_A + cutoff_A``.
    """
    box_min = shortest_lattice_vector(dimensions)
    span = heavy_diameter(positions)
    start = min_image_distance(positions, dimensions)
    adequate = None
    if math.isfinite(box_min):
        need = span + (cutoff_A or 0.0)
        adequate = box_min >= need
    return {
        "box_min_image_A": box_min,
        "span_A": span,
        "start_min_image_A": start,
        "cutoff_A": cutoff_A,
        "adequate": adequate,
    }


def log_box_adequacy(result: dict[str, Any], source: str, selection: str) -> None:
    """INFO line with the numbers; WARNING when the box is too small for the span."""
    box_min, span, cutoff = result["box_min_image_A"], result["span_A"], result["cutoff_A"]
    if not math.isfinite(box_min):
        logging.info("Structure monitor: %s has no periodic box; image distances not judged.", source)
        return
    cut = "unknown" if cutoff is None else f"{cutoff:.2f} A"
    logging.info(
        "Structure monitor (%s): box minimum image distance %.2f A, start span %.2f A, "
        "start distance to own image %.2f A, cut-off %s.",
        selection,
        box_min,
        span,
        result["start_min_image_A"],
        cut,
    )
    if result["adequate"] is False:
        logging.warning(
            "Box adequacy: the minimum image distance of the box of %s (%.2f A) is "
            "smaller than the start structure's span (%.2f A) plus the cut-off (%s): "
            "conformations as extended as the start one can interact with their own "
            "periodic image. Use a larger box (e.g. gmx editconf -d) if the run may "
            "reach such extents.",
            source,
            box_min,
            span,
            cut,
        )
    elif cutoff is None:
        logging.warning(
            "Box adequacy of %s judged without a cut-off (image_contact_cutoff_nm is "
            "not set and the engine has no mdp to read it from): box minimum image "
            "distance %.2f A vs start span %.2f A.",
            source,
            box_min,
            span,
        )
