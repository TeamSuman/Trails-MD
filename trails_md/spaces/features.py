
import logging
import os

import MDAnalysis as mda  # type: ignore
import numpy as np
from MDAnalysis.coordinates.TRR import TRRReader  # type: ignore
from MDAnalysis.coordinates.XTC import XTCReader  # type: ignore
from MDAnalysis.lib.distances import distance_array, minimize_vectors  # type: ignore
from MDAnalysis.lib.mdamath import triclinic_vectors  # type: ignore

# Re-exported for convenience; the implementation lives in utils.math so it is
# importable without MDAnalysis.
from trails_md.utils.math import encode_angles_sincos  # noqa: F401

#: ``adaptive_feature_pbc`` values. ``whole``: the selection is made whole per frame
#: (:func:`make_whole_chain`) before distances, fits and Rg/RMSD are computed.
#: ``legacy``: the pre-fix behaviour, bit-for-bit (minimum-image pairwise distances,
#: RMSD fit and Rg on the raw, possibly split frame); only for reproducing old runs.
FEATURE_PBC_MODES = ("whole", "legacy")

#: A consecutive pair of chained atoms must be closer than this fraction of the
#: shortest box height (see :func:`make_whole_chain`). Default of the config key
#: ``adaptive_feature_pbc_link_fraction``.
WHOLE_LINK_FRACTION = 0.25

#: The config key that sets the bound; named in every whole-making error.
LINK_FRACTION_KEY = "adaptive_feature_pbc_link_fraction"


def validate_link_fraction(value) -> float:
    """``value`` as a float in ``(0, 0.5]`` or ValueError (a bool or non-number is refused)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{LINK_FRACTION_KEY} must be a number in (0, 0.5]; got {value!r}")
    value = float(value)
    if not 0.0 < value <= 0.5:  # also False for NaN
        raise ValueError(f"{LINK_FRACTION_KEY} must be in (0, 0.5]; got {value!r}")
    return value


class WholeMoleculeError(ValueError):
    """A frame violates the whole-making assumption of :func:`make_whole_chain`.

    Raised instead of returning features that could be silently wrong. It is a
    data error, not an incompatible feature type, so callers must not skip it.
    """


def _usable_box(dimensions) -> np.ndarray | None:
    """``dimensions`` as float64 ``[a, b, c, alpha, beta, gamma]``, or None if no box."""
    if dimensions is None:
        return None
    box = np.asarray(dimensions, dtype=np.float64)
    if box.shape[0] < 6 or not np.all(np.isfinite(box[:6])) or np.any(box[:3] <= 0.0):
        return None
    return box[:6]


def _box_heights(matrix: np.ndarray) -> np.ndarray:
    """Distances between opposite faces of the cell spanned by the rows of ``matrix``.

    Every non-zero lattice vector is at least as long as the smallest height, so a
    vector shorter than half of it is its own unique minimum image (also triclinic).
    The columns of ``inv(matrix)`` are the reciprocal vectors, of length 1/height.
    """
    return 1.0 / np.linalg.norm(np.linalg.inv(matrix), axis=0)


_BOX_CACHE: dict[bytes, tuple[np.ndarray, np.ndarray, float]] = {}


def _box_geometry(box: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(cell matrix, its inverse, shortest height) for ``box``; cached (NVT boxes repeat)."""
    key = box.tobytes()
    hit = _BOX_CACHE.get(key)
    if hit is not None:
        return hit
    matrix = triclinic_vectors(box).astype(np.float64)
    if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) <= 1e-9:
        raise WholeMoleculeError(f"degenerate periodic box {box.tolist()}")
    inv = np.linalg.inv(matrix)
    hit = (matrix, inv, float(_box_heights(matrix).min()))
    if len(_BOX_CACHE) > 4096:
        _BOX_CACHE.clear()
    _BOX_CACHE[key] = hit
    return hit


def make_whole_chain(
    positions: np.ndarray,
    dimensions,
    link_fraction: float = WHOLE_LINK_FRACTION,
    context: str = "",
    atoms=None,
) -> np.ndarray:
    """Make a group of atoms whole across periodic boundaries by walking a chain.

    The atoms are chained in the order given (for an MDAnalysis selection: atom
    index order). Atom 0 keeps its position; atom ``i`` is moved by the lattice
    vector that puts it at the minimum image of the link ``x[i] - x[i-1]`` from the
    already-placed atom ``i-1``. Shifts are integer lattice vectors, so an atom that
    needs no shift keeps its coordinates bit-for-bit. Orthorhombic and triclinic
    boxes are supported. No topology bonds (and no .tpr) are needed.

    Assumption (checked on every frame): every pair of CONSECUTIVE atoms in the
    chain is closer than a quarter (``link_fraction``) of the shortest box height
    (for an orthorhombic box, the shortest edge). Under it the minimum-image link
    is the true link, so the result is the true molecule. If any minimum-image link
    is longer than that bound, :class:`WholeMoleculeError` is raised rather than
    returning possibly wrong coordinates. A true link longer than half the shortest
    height can alias to a short periodic image; the quarter bound catches every such
    link unless it lies within a quarter height of a non-zero lattice vector (true
    length >= 3/4 of the shortest height), which cannot be told apart from a short
    link on a single frame. Typical protein selections (e.g. every 2nd C-alpha,
    links <= 7.6 A, or all protein atoms in index order) satisfy the bound by a
    wide margin in any box that holds the solvated protein; a selection spanning
    separate molecules or chains with distant consecutive atoms does not.

    The height is the distance between opposite cell faces, not an edge length. In
    a GROMACS rhombic dodecahedron of image distance D (``editconf -bt
    dodecahedron``, box ``[D, D, D, 60, 60, 90]``) the shortest height is
    ``D / sqrt(2)``, so the default bound is ``0.25 x D / sqrt(2)`` (19.6 A for
    D = 111.08 A), not ``0.25 x D``; in a truncated octahedron it is
    ``0.25 x D x sqrt(2/3)``.

    The bound is configurable (``adaptive_feature_pbc_link_fraction``, 0 < f <= 0.5,
    default 0.25). A larger value accepts sparser selections (links up to f x height)
    and detects true links between 1/4 and 3/4 of a height that a smaller bound
    would have to refuse, but it leaves a wider band of long true links that alias
    to a short image undetected: the safe use is the largest value for which the
    selection's real consecutive links (check them on the start structure) fit.

    ``dimensions`` None, zero or non-finite (no periodic box) returns ``positions``
    unchanged: such coordinates are not periodic. ``atoms`` (optional MDAnalysis
    AtomGroup of the same atoms) is only used to name the offending atoms in the
    error message.

    Returns float32 positions, shape ``(n, 3)``.
    """
    pos32 = np.asarray(positions, dtype=np.float32)
    box = _usable_box(dimensions)
    if box is None or pos32.shape[0] < 2:
        return pos32.copy()

    matrix, inv, h_min = _box_geometry(box)
    bound = float(link_fraction) * h_min

    x = pos32.astype(np.float64)
    links = np.diff(x, axis=0)
    mic = minimize_vectors(links, box)
    mic_len = np.linalg.norm(mic, axis=1)
    worst = int(np.argmax(mic_len))
    if mic_len[worst] > bound:
        names = f"{worst} and {worst + 1}"
        if atoms is not None:
            try:
                names = " and ".join(
                    f"{atoms[i].resname}{atoms[i].resid}:{atoms[i].name} (index {atoms[i].index})"
                    for i in (worst, worst + 1)
                )
            except Exception:  # noqa: BLE001 - message decoration only
                pass
        raise WholeMoleculeError(
            f"cannot make the selection whole{context}: consecutive selected atoms "
            f"{names} (selection positions {worst} and {worst + 1}) are "
            f"{mic_len[worst]:.2f} A apart (minimum image), more than the bound "
            f"{link_fraction:g} x the shortest box height = {bound:.2f} A "
            f"(box {np.round(box, 3).tolist()}). Chain whole-making assumes "
            "consecutive selected atoms are close. Either select atoms whose "
            f"consecutive links are shorter (one molecule, sequence order), or, if "
            f"the real links are this long, raise {LINK_FRACTION_KEY} (at most 0.5; "
            "larger values leave more aliasing undetected, see its documentation), "
            "or set adaptive_feature_pbc: legacy to reproduce old minimum-image "
            "features."
        )

    shift_frac = (mic - links) @ inv
    shift_int = np.rint(shift_frac)
    if np.abs(shift_frac - shift_int).max() > 1e-3:  # minimize_vectors contract
        raise WholeMoleculeError(
            f"minimum-image shift is not a lattice vector{context} (box {box.tolist()})"
        )
    cumulative = np.cumsum(shift_int, axis=0)
    moved = np.flatnonzero(np.any(cumulative != 0.0, axis=1)) + 1
    out = pos32.copy()
    if moved.size:
        out[moved] = (x[moved] + cumulative[moved - 1] @ matrix).astype(np.float32)
    return out


def _whole_transformation(
    atomgroup, link_fraction: float = WHOLE_LINK_FRACTION, label: str = ""
):
    """On-the-fly MDAnalysis transformation making ``atomgroup`` whole per frame."""
    indices = atomgroup.indices.copy()

    def transform(ts):
        ts.positions[indices] = make_whole_chain(
            ts.positions[indices],
            ts.dimensions,
            link_fraction=link_fraction,
            context=f" (frame {ts.frame}{' of ' + label if label else ''})",
            atoms=atomgroup,
        )
        return ts

    return transform


# MDAnalysis' XDR (XTC/TRR) readers keep frame offsets in a hidden
# ``.<name>_offsets.npz`` beside the trajectory and take a ``.<name>_offsets.lock``
# (filelock) twice on every open, even when the npz is current (MDAnalysis 2.10
# ``coordinates/XDR.py``, ``XDRBaseReader._load_offsets``). ``refresh_offsets=True``
# skips the lock but still writes the npz (``_read_offsets(store=True)``); there is
# no switch to keep offsets in memory only. ``Universe(..., format=<Reader class>)``
# is the documented way to use a custom reader (``Universe.load_new``: "Can also
# pass a subclass of ProtoReader"; ``core._get_readers.get_reader_for`` returns a
# class unchanged), so these subclasses compute the offsets in memory, exactly as
# MDAnalysis does when the trajectory's directory is not writable, and write
# nothing beside the source. They define no ``format`` of their own, so they are
# not registered and MDAnalysis' own XTC/TRR readers are unchanged.


class _InMemoryOffsetsXTCReader(XTCReader):
    """XTCReader that never writes ``.offsets.npz``/``.offsets.lock`` files."""

    def _load_offsets(self):
        self._read_offsets(store=False)


class _InMemoryOffsetsTRRReader(TRRReader):
    """TRRReader that never writes ``.offsets.npz``/``.offsets.lock`` files."""

    def _load_offsets(self):
        self._read_offsets(store=False)


_IN_MEMORY_OFFSET_READERS = {
    ".xtc": _InMemoryOffsetsXTCReader,
    ".trr": _InMemoryOffsetsTRRReader,
}


def _in_memory_offsets_reader(path) -> type | None:
    """The offset-file-free reader for an XTC/TRR path, else None."""
    return _IN_MEMORY_OFFSET_READERS.get(os.path.splitext(str(path))[1].lower())


def xdr_frame_count(path) -> int | None:
    """Frame count of an XTC/TRR file without MDAnalysis' offset files, else None.

    Opens the file through the reader's own XDR file class (``XTCReader._file``),
    whose length is computed by scanning the frame headers in memory: no
    ``.offsets.npz`` is read or written and no lock file is taken.

    Like opening an ``XTCReader`` (which 1.1 did here), the first two frames are
    decoded, so a damaged start of file raises ``OSError`` instead of reporting a
    length: the header scan alone counts a truncated first frame as one frame.
    """
    reader = _in_memory_offsets_reader(path)
    if reader is None:
        return None
    with reader._file(str(path)) as fh:
        n = int(len(fh))
        for _ in range(min(n, 2)):
            fh.read()
        return n


def _load_universe(topology: str, trajectories: list[str] | str, **kwargs) -> mda.Universe:
    """Helper to load an MDAnalysis Universe, automatically passing format="TRJ" for Amber ASCII trajectories.

    XTC/TRR trajectories are read with offsets kept in memory (see
    :class:`_InMemoryOffsetsXTCReader`): no offset or lock file is written beside
    them. A caller's explicit ``format`` is left alone.
    """
    first_traj = None
    if isinstance(trajectories, list):
        if len(trajectories) > 0:
            first_traj = trajectories[0]
    else:
        first_traj = trajectories

    if first_traj and str(first_traj).endswith((".crd", ".mdcrd", ".trj")):
        kwargs.setdefault("format", "TRJ")
    if "format" not in kwargs:
        if isinstance(trajectories, list):
            # ChainReader takes (filename, format) pairs per member.
            trajectories = [
                (t, reader) if (reader := _in_memory_offsets_reader(t)) else t
                for t in trajectories
            ]
        elif (reader := _in_memory_offsets_reader(trajectories)) is not None:
            kwargs["format"] = reader
    return mda.Universe(topology, trajectories, **kwargs)


class FeatureExtractor:
    """Extracts features from MD trajectories for dimensionality reduction."""

    def __init__(
        self,
        topology: str,
        selection: str | None = None,
        pbc: str = "whole",
        link_fraction: float = WHOLE_LINK_FRACTION,
        length_cache: dict[str, tuple[int, int, float]] | None = None,
        frame_observer=None,
    ):
        """``pbc``: ``whole`` (default) or ``legacy``; see :data:`FEATURE_PBC_MODES`.

        ``frame_observer``: optional callable given every raw timestep (full system,
        as read, before any whole-making or fit) of the frame loops of the
        distance, fitted-coordinate, Rg and AIB9 extractors, so a monitor
        (:class:`~trails_md.spaces.structure_monitor.StructureMonitor`) sees the
        frames without reading them again. It must not modify the timestep.

        ``length_cache``: path -> (frames, size, mtime), shared and updated in place.
        The core passes one dict for the whole run (and checkpoints it), so a
        trajectory's length is read once per run, not once per iteration; see
        :meth:`_trajectory_length`. None: a private, empty cache.

        ``link_fraction``: the whole-making link bound as a fraction of the shortest
        box height (config key ``adaptive_feature_pbc_link_fraction``).

        It governs the pairwise distances, the fitted coordinates and Rg/RMSD. The
        AIB9 dihedrals are unaffected (each bond vector is a minimum image of a
        ~1.5 A bond, which is exact), as is the restart path, which hands the raw
        full-system frame and its box to a periodic MD engine.
        """
        if pbc not in FEATURE_PBC_MODES:
            raise ValueError(f"pbc must be one of {FEATURE_PBC_MODES}; got {pbc!r}")
        self.topology = topology
        self.selection = selection if selection else "protein and not (type H)"
        self.pbc = pbc
        self.link_fraction = validate_link_fraction(link_fraction)
        self.frame_observer = frame_observer
        # path -> (frames, size, mtime); see _trajectory_length.
        self._traj_lengths: dict[str, tuple[int, int, float]] = (
            length_cache if length_cache is not None else {}
        )

    def load_start_structure(self, fallback_structure=None):
        """(Universe, source) of the start structure, or (None, reasons).

        The topology's own coordinates, or, if it carries none, the topology with
        ``fallback_structure`` as its coordinates.
        """
        reasons = []
        candidates = [None] + ([fallback_structure] if fallback_structure else [])
        for structure in candidates:
            try:
                u = mda.Universe(self.topology) if structure is None else mda.Universe(
                    self.topology, str(structure)
                )
                u.atoms.positions  # noqa: B018 - raises if the file holds no coordinates
                return u, (self.topology if structure is None else str(structure))
            except Exception as exc:  # noqa: BLE001
                where = self.topology if structure is None else f"{self.topology} + {structure}"
                reasons.append(f"{where}: {type(exc).__name__}: {exc}")
        return None, reasons

    def check_start_structure(self, selections, fallback_structure=None) -> None:
        """Run the whole-making check on the start structure, before any MD.

        Chains each selection in ``selections`` on the topology's coordinates (or, if
        the topology carries none, on ``fallback_structure``) with the configured
        link bound; raises :class:`WholeMoleculeError` (naming the largest link, the
        bound, the two atoms and the config key) for a selection that cannot be
        chained. A structure that cannot be read, or holds no coordinates, is not
        checked and a WARNING names what was tried (the first trajectory frames are
        still checked as they are read). No-op for ``pbc="legacy"``.
        """
        if self.pbc != "whole":
            return
        u, reasons = self.load_start_structure(fallback_structure)
        if u is None:
            logging.warning(
                "Whole-molecule start-up check NOT run: no readable start structure "
                "with coordinates (%s). Selections %s are first checked on the frames "
                "of iteration 0.",
                "; ".join(reasons) or "nothing to read",
                list(selections),
            )
            return
        for selection in selections:
            ag = u.select_atoms(selection)
            make_whole_chain(
                ag.positions,
                u.dimensions,
                link_fraction=self.link_fraction,
                context=f" (start structure, selection {selection!r})",
                atoms=ag,
            )

    def extract_pairwise_distances(self, trajectories: list[str]) -> np.ndarray:
        """Pairwise distances of the selected atoms, ``triu(k=1)`` order, per frame.

        ``pbc="whole"``: the selection is made whole per frame
        (:func:`make_whole_chain`, which raises :class:`WholeMoleculeError` if a
        frame violates its assumption) and distances are taken WITHOUT a box, i.e.
        the true intramolecular distances, also for a molecule longer than half a
        box edge or split across the boundary. ``pbc="legacy"``: minimum-image
        distances on the raw frame (pre-fix behaviour, bit-for-bit), which fold every
        pair separated by more than half a box edge onto a periodic copy.
        """
        # Check if the topology and trajectories exist
        try:
            u = _load_universe(self.topology, trajectories)
        except Exception as e:
            raise ValueError(f"Failed to load universe with top={self.topology}, trajs={trajectories}: {e}") from e

        ag = u.select_atoms(self.selection)
        num_pairs = ag.n_atoms * (ag.n_atoms - 1) // 2

        try:
            dist_list = np.zeros((u.trajectory.n_frames, num_pairs), dtype=np.float32)
            observe = self.frame_observer
            if self.pbc == "legacy":
                for j, _ts in enumerate(u.trajectory):
                    if observe is not None:
                        observe(_ts)
                    r = distance_array(ag, ag, box=u.dimensions, backend="OpenMP")
                    r = r[np.triu_indices(r.shape[0], k=1)]
                    dist_list[j] = r
            else:
                triu = np.triu_indices(ag.n_atoms, k=1)
                for j, ts in enumerate(u.trajectory):
                    if observe is not None:
                        observe(ts)
                    pos = _whole_or_raise(ag, ts, u, j, self.link_fraction)
                    # serial: faster than OpenMP for ~100 atoms; same per-pair arithmetic
                    r = distance_array(pos, pos, box=None, backend="serial")
                    dist_list[j] = r[triu]
        finally:
            u.trajectory.close()

        return dist_list

    def extract_fitted_coords(self, trajectories: list[str]) -> np.ndarray:
        """Calculate flattened Cartesian coordinates after RMSD fitting to the reference topology."""
        from MDAnalysis.analysis import align

        try:
            # ref universe for the single frame topology
            ref = mda.Universe(self.topology)
            u = _load_universe(self.topology, trajectories)
        except Exception as e:
            raise ValueError(f"Failed to load universe for fitted coords extraction: {e}") from e

        ag = u.select_atoms(self.selection)
        num_features = ag.n_atoms * 3
        whole = self.pbc == "whole"
        if whole:
            # The reference must be the true molecule too (its PDB may carry a box).
            ref_ag = ref.select_atoms(self.selection)
            ref_ag.positions = make_whole_chain(
                ref_ag.positions,
                ref.dimensions,
                link_fraction=self.link_fraction,
                context=f" (reference {self.topology})",
                atoms=ref_ag,
            )

        try:
            coord_list = np.zeros((u.trajectory.n_frames, num_features), dtype=np.float32)
            for j, ts in enumerate(u.trajectory):
                if self.frame_observer is not None:
                    self.frame_observer(ts)
                if whole:
                    # A molecule split across the box would be fitted as a broken body.
                    ag.positions = _whole_or_raise(ag, ts, u, j, self.link_fraction)
                # Align the current frame in memory to the reference structure
                align.alignto(u, ref, select=self.selection)
                # Store the flattened coordinates of the selection
                coord_list[j] = ag.positions.flatten()
        finally:
            u.trajectory.close()

        return coord_list

    def extract_aib9_phi_psi(self, trajectories: list[str]) -> np.ndarray:
        """Extract the 18 AIB9 phi/psi dihedral angles used in the DDPM paper.

        Returns radians ordered as:
        phi1, psi1, phi2, psi2, ..., phi9, psi9.
        The capped N/C terminal atoms are used for phi1 and psi9.
        """
        from MDAnalysis.lib.distances import calc_dihedrals

        try:
            u = _load_universe(self.topology, trajectories)
        except Exception as e:
            raise ValueError(f"Failed to load universe for AIB9 phi/psi extraction: {e}") from e

        residues = list(u.select_atoms("resname AIB").residues)
        if len(residues) != 9:
            raise ValueError(f"AIB9 phi/psi extraction expected 9 AIB residues, found {len(residues)}.")

        def atom(residue, name: str):
            atoms = residue.atoms.select_atoms(f"name {name}")
            if atoms.n_atoms != 1:
                raise ValueError(
                    f"Residue {residue.resid} {residue.resname} atom {name!r} "
                    f"matched {atoms.n_atoms} atoms."
                )
            return atoms

        phi_atoms = []
        psi_atoms = []
        for index, residue in enumerate(residues):
            previous_c = atom(residue, "CY") if index == 0 else atom(residues[index - 1], "C")
            next_n = atom(residue, "NT") if index == len(residues) - 1 else atom(residues[index + 1], "N")
            n = atom(residue, "N")
            ca = atom(residue, "CA")
            c = atom(residue, "C")
            phi_atoms.append((previous_c, n, ca, c))
            psi_atoms.append((n, ca, c, next_n))

        try:
            values = np.zeros((u.trajectory.n_frames, 18), dtype=np.float32)
            for frame_index, ts in enumerate(u.trajectory):
                if self.frame_observer is not None:
                    self.frame_observer(ts)
                row = []
                for phi_group, psi_group in zip(phi_atoms, psi_atoms, strict=False):
                    phi = calc_dihedrals(
                        phi_group[0].positions,
                        phi_group[1].positions,
                        phi_group[2].positions,
                        phi_group[3].positions,
                        box=ts.dimensions,
                    )[0]
                    psi = calc_dihedrals(
                        psi_group[0].positions,
                        psi_group[1].positions,
                        psi_group[2].positions,
                        psi_group[3].positions,
                        box=ts.dimensions,
                    )[0]
                    row.extend([phi, psi])
                values[frame_index] = row
        finally:
            u.trajectory.close()

        return values

    def extract_rg_rmsd(self, trajectories: list[str], reference_pdb: str) -> np.ndarray:
        """Calculate Radius of Gyration and RMSD (to reference) for physical fixed-space projection."""
        from MDAnalysis.analysis import rms  # type: ignore

        try:
            u = _load_universe(self.topology, trajectories)
            ref = _load_universe(self.topology, reference_pdb)
        except Exception as e:
            raise ValueError(f"Failed to load universe for Rg/RMSD: {e}") from e

        protein = u.select_atoms("protein")
        if self.pbc == "whole":
            # Rg and the RMSD fit need the true molecule. On-the-fly transformations
            # apply on every frame read, including the reads rms.RMSD does itself
            # (it re-reads the reference frame, discarding in-memory edits).
            u.trajectory.add_transformations(
                _whole_transformation(protein, self.link_fraction, label=", ".join(map(str, trajectories)))
            )
            ref.trajectory.add_transformations(
                _whole_transformation(
                    ref.select_atoms("protein"),
                    self.link_fraction,
                    label=f"reference {reference_pdb}",
                )
            )

        try:
            # Calculate Rg
            rg_values = np.zeros(u.trajectory.n_frames, dtype=np.float32)
            for j, _ts in enumerate(u.trajectory):
                if self.frame_observer is not None:
                    self.frame_observer(_ts)
                rg_values[j] = protein.radius_of_gyration()

            # Calculate RMSD
            # Default to CA backbone for stable RMSD
            R = rms.RMSD(u, ref, select="protein", groupselections=["name CA"])
            R.run()
            # R.results.rmsd has shape (n_frames, 3+) where index 2 is the selection RMSD
            rmsd_values = R.results.rmsd[:, 2]
        finally:
            u.trajectory.close()
            ref.trajectory.close()

        # Combine into (n_frames, 2) shape: [Rg, RMSD]
        return np.column_stack((rg_values, rmsd_values))

    def _trajectory_length(self, path: str) -> int:
        """Frame count of a written trajectory, cached by (size, mtime).

        Mapping a global spawn index to (trajectory, frame) needs each pooled
        trajectory's length. Re-reading it from disk on every spawn step opens every
        history file: O(files) opens per iteration, O(N^2) over a run (~300 s per
        iteration at ~9000 files in the AdK pilot). The cache is the run's
        (``length_cache``), so a length is read once per run.

        An entry is used only while the file's size and mtime equal the recorded
        ones (one ``stat``, no open); otherwise the file is read again. That covers
        a file rewritten after it was cached: a re-run iteration after a resume,
        compaction to a smaller selection, a restored checkpoint whose files have
        since changed. The stat is taken before the read, so a file that changes
        during the read is re-read next time. Lustre keeps mtime to the second, so a
        rewrite within the same second to the same byte size would go unnoticed;
        an XTC with a different frame count practically always differs in size.
        """
        key = str(path)
        st = os.stat(key)
        size, mtime = int(st.st_size), float(st.st_mtime)
        cached = self._traj_lengths.get(key)
        if cached is not None and cached[1] == size and cached[2] == mtime:
            return int(cached[0])
        length = xdr_frame_count(key)
        if length is None:
            u_temp = _load_universe(self.topology, key)
            length = int(u_temp.trajectory.n_frames)
            u_temp.trajectory.close()
        self._traj_lengths[key] = (int(length), size, mtime)
        return int(length)

    def extract_positions_by_indices(self, trajectories: list[str], indices: list[int]) -> list:
        """Return full-system OpenMM positions for selected global frame indices."""
        from openmm.unit import nanometer  # type: ignore

        # Map global indices to their original order to return them correctly
        sorted_requests = sorted(list(enumerate(indices)), key=lambda x: x[1])
        states_dict = {}

        current_global_frame = 0
        traj_idx = 0
        u = None

        try:
            for original_order, target_index in sorted_requests:
                if target_index < 0:
                    raise IndexError(f"Spawn frame index {target_index} cannot be negative.")

                while True:
                    if traj_idx >= len(trajectories):
                        raise IndexError(f"Spawn frame index {target_index} is outside trajectory range.")

                    # Cached for the run (by size and mtime): re-reading every
                    # pooled length here is what made the cost quadratic.
                    traj_length = self._trajectory_length(trajectories[traj_idx])

                    if target_index < current_global_frame + traj_length:
                        # Load topology ONLY for the target trajectory
                        if u is None or getattr(u, "_current_traj_idx", -1) != traj_idx:
                            is_crd = str(trajectories[traj_idx]).endswith((".crd", ".mdcrd", ".trj"))
                            if u is None:
                                u = _load_universe(self.topology, trajectories[traj_idx])
                            else:
                                u.load_new(
                                    trajectories[traj_idx],
                                    format="TRJ"
                                    if is_crd
                                    else _in_memory_offsets_reader(trajectories[traj_idx]),
                                )
                            u._current_traj_idx = traj_idx

                        local_index = target_index - current_global_frame
                        ts = u.trajectory[local_index]
                        positions_nm = u.atoms.positions.copy() * 0.1
                        states_dict[original_order] = {
                            "positions": positions_nm * nanometer,
                            "box_vectors": _box_vectors_from_dimensions(ts.dimensions),
                        }
                        break
                    else:
                        current_global_frame += traj_length
                        traj_idx += 1

        finally:
            if u is not None:
                u.trajectory.close()

        # Reconstruct the results in the original order requested
        return [states_dict[i] for i in range(len(indices))]


def _whole_or_raise(
    ag, ts, u, j: int, link_fraction: float = WHOLE_LINK_FRACTION
) -> np.ndarray:
    """``ag`` made whole on the current frame; errors name the frame and file."""
    try:
        return make_whole_chain(
            ag.positions, ts.dimensions, link_fraction=link_fraction, atoms=ag
        )
    except WholeMoleculeError as exc:
        try:
            filename = u.trajectory.filename
        except Exception:  # noqa: BLE001 - message decoration only
            filename = None
        where = f"frame {j}" + (f" of {filename}" if filename else "")
        raise WholeMoleculeError(f"{exc} [{where}]") from exc


def _box_vectors_from_dimensions(dimensions):
    """Convert MDAnalysis unit-cell dimensions to OpenMM box vectors."""
    from math import cos, radians, sin, sqrt

    from openmm import Vec3  # type: ignore
    from openmm.unit import nanometer  # type: ignore

    if dimensions is None or len(dimensions) < 6 or np.any(np.asarray(dimensions[:3]) <= 0):
        return None

    lx, ly, lz, alpha, beta, gamma = (float(value) for value in dimensions[:6])
    lx *= 0.1
    ly *= 0.1
    lz *= 0.1
    if all(abs(angle - 90.0) < 1e-3 for angle in (alpha, beta, gamma)):
        return (
            Vec3(lx, 0.0, 0.0) * nanometer,
            Vec3(0.0, ly, 0.0) * nanometer,
            Vec3(0.0, 0.0, lz) * nanometer,
        )

    alpha = radians(alpha)
    beta = radians(beta)
    gamma = radians(gamma)

    ax, ay, az = lx, 0.0, 0.0
    bx, by, bz = ly * cos(gamma), ly * sin(gamma), 0.0
    cx = lz * cos(beta)
    cy = lz * (cos(alpha) - cos(beta) * cos(gamma)) / max(sin(gamma), 1e-12)
    cz = sqrt(max(lz * lz - cx * cx - cy * cy, 0.0))
    return (
        Vec3(ax, ay, az) * nanometer,
        Vec3(bx, by, bz) * nanometer,
        Vec3(cx, cy, cz) * nanometer,
    )
