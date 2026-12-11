"""Landscape zoo for the swarm lab (see trails_md/toy/SPEC.md part A)."""

from .anisotropic_mb import AnisotropicMB
from .barrier_ladder import BarrierLadder
from .base import Landscape, Minimum, Saddle, Truth, finite_difference_gradient
from .curved_valley import CurvedValley
from .decoy_trap import DecoyTrap
from .devergne_2d import Devergne2D
from .double_well_1d import DoubleWell1D
from .embedded_switches import EmbeddedSwitches
from .entropic_maze import EntropicMaze
from .golf_course import GolfCourse
from .hidden_barrier_mb import HiddenBarrierMB
from .hidden_barrier_mb_control import HiddenBarrierMBControl
from .slowfast import SlowFast
from .many_basin import ManyBasin
from .slowfast import SlowFast
from .mechanism_switch import MechanismSwitch
from .mullerbrown import MullerBrown, MullerBrownHot
from .wolfequapp import WolfeQuapp

def _dw(h):
    def make():
        land = DoubleWell1D(h=h)
        land.name = f"double_well_1d_h{h}"
        return land
    return make


#: name -> zero-argument factory
LANDSCAPES = {
    "muller_brown": MullerBrown,
    "wolfe_quapp": WolfeQuapp,
    "hidden_barrier_mb": HiddenBarrierMB,
    "hidden_barrier_mb_control": HiddenBarrierMBControl,
    "mechanism_switch": MechanismSwitch,
    "golf_course_6": lambda: GolfCourse(d=6),
    "golf_course_10": lambda: GolfCourse(d=10),
    "entropic_maze": EntropicMaze,
    "many_basin": lambda: ManyBasin(d=5, n_wells=24, seed=0),
    "curved_valley": CurvedValley,
    "anisotropic_mb": AnisotropicMB,
    "embedded_switches": EmbeddedSwitches,
    "barrier_ladder": BarrierLadder,
    "decoy_trap": DecoyTrap,
    "double_well_1d": DoubleWell1D,
    "devergne_2d": Devergne2D,
    # FV/atlas benchmark landscapes (excluded from the default bench "all")
    "double_well_1d_h5": _dw(5),
    "double_well_1d_h6": _dw(6),
    "muller_brown_hot": MullerBrownHot,
}
#: dimension-scan family ``slowfast_d{d_s}_D{D}_{mode}`` (kept out of LANDSCAPES so the per-landscape generic tests and bench "all" skip it)
SLOWFAST_DIMS = (2, 3, 4, 5, 6, 8, 12, 20, 50)
SLOWFAST_LANDSCAPES = {
    f"slowfast_d{ds}_D{D}_{mode}": (lambda ds=ds, D=D, mode=mode: SlowFast(ds, D, mode, seed=0))
    for ds in (2, 3) for D in SLOWFAST_DIMS if D >= ds for mode in "abc"
}
#: landscapes only used by the FV/atlas benchmark (and test fixtures): not part of bench "all"
FV_ONLY = ("barrier_ladder", "decoy_trap", "double_well_1d", "double_well_1d_h5", "double_well_1d_h6", "muller_brown_hot")



def make_landscape(name: str):
    """Build a landscape by registry name. ``"<name>@deepest"`` starts walkers in the basin with the
    lowest free energy (or energy, if free energies are not known) instead of the default start."""
    base, _, start = name.partition("@")
    land = (LANDSCAPES.get(base) or SLOWFAST_LANDSCAPES[base])()
    if start == "deepest":
        mins = land.truth().minima
        key = (lambda m: m.free_energy) if all(m.free_energy is not None for m in mins) else (lambda m: m.energy)
        x0 = min(mins, key=key).x.copy()
        land.start_state = lambda: x0.copy()  # instance attribute shadows the method
        land.name = f"{land.name}@deepest"
    elif start:
        raise KeyError(f"unknown start option {start!r} in {name!r}")
    return land


__all__ = ["make_landscape", "SlowFast", "SLOWFAST_LANDSCAPES", 
    "Landscape", "Minimum", "Saddle", "Truth", "finite_difference_gradient", "LANDSCAPES",
    "MullerBrown", "MullerBrownHot", "FV_ONLY", "WolfeQuapp", "HiddenBarrierMB", "HiddenBarrierMBControl", "MechanismSwitch",
    "GolfCourse", "EntropicMaze", "ManyBasin", "CurvedValley", "AnisotropicMB", "EmbeddedSwitches",
    "DoubleWell1D", "BarrierLadder", "DecoyTrap", "Devergne2D",
]
