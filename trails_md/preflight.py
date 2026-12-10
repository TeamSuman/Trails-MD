"""Start-up sanity checks on simulation inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# 1 u / A^3 = 1.66053906660 g/cm^3
_AMU_PER_A3_TO_G_CM3 = 1.66053906660


def _universe(path: Path):
    import MDAnalysis as mda

    return mda.Universe(str(path))


def _box_dimensions(coordinates: Path) -> np.ndarray:
    dims = _universe(Path(coordinates)).dimensions
    if dims is None or not np.all(np.asarray(dims)[:3] > 0):
        raise ValueError(f"{coordinates} carries no simulation box; cannot compute density.")
    return np.asarray(dims, dtype=float)


def box_vectors_nm(coordinates: Path) -> list[list[float]]:
    """Box vectors of ``coordinates`` in nm (triclinic-aware), for logging."""
    from MDAnalysis.lib.mdamath import triclinic_vectors

    return (triclinic_vectors(_box_dimensions(coordinates)) / 10.0).round(4).tolist()


def density_g_cm3(topology: Path, coordinates: Path) -> float:
    """Mass density (g/cm^3): topology masses over the coordinate file's box volume.

    ``topology`` supplies the masses (a GROMACS ``.tpr`` carries them);
    ``coordinates`` supplies the box (``.gro`` etc.). Triclinic boxes use the
    true cell volume.
    """
    from MDAnalysis.exceptions import NoDataError
    from MDAnalysis.lib.mdamath import box_volume

    topology, coordinates = Path(topology), Path(coordinates)
    for p in (topology, coordinates):
        if not p.is_file():
            raise ValueError(f"density check input not found: {p}")
    top = _universe(topology)
    try:
        masses = np.asarray(top.atoms.masses, dtype=float)
    except (NoDataError, AttributeError) as exc:
        raise ValueError(f"{topology} carries no atom masses.") from exc
    if masses.size == 0 or not np.all(np.isfinite(masses)) or masses.sum() <= 0:
        raise ValueError(f"{topology} has no usable atom masses.")
    dims = _box_dimensions(coordinates)
    n_coord = _universe(coordinates).atoms.n_atoms
    if n_coord != masses.size:
        raise ValueError(
            f"atom count mismatch: topology {topology} has {masses.size}, "
            f"coordinates {coordinates} has {n_coord}."
        )
    return float(masses.sum() / box_volume(dims) * _AMU_PER_A3_TO_G_CM3)
