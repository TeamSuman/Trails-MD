"""Landscape zoo for the swarm lab (see trails_md/toy/SPEC.md part A)."""

from .anisotropic_mb import AnisotropicMB
from .barrier_ladder import BarrierLadder
from .base import Landscape, Minimum, Saddle, Truth, finite_difference_gradient
from .curved_valley import CurvedValley
from .decoy_trap import DecoyTrap
from .double_well_1d import DoubleWell1D
from .embedded_switches import EmbeddedSwitches
from .entropic_maze import EntropicMaze
from .golf_course import GolfCourse
from .hidden_barrier_mb import HiddenBarrierMB
from .hidden_barrier_mb_control import HiddenBarrierMBControl
from .many_basin import ManyBasin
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
    "double_well_1d": DoubleWell1D,
    # ported from claude/project-thread-d9c8zr @ ec6dc89 (blind-exploration stress landscapes)
    "barrier_ladder": BarrierLadder,
    "decoy_trap": DecoyTrap,
    # FV/atlas benchmark landscapes (excluded from the default bench "all")
    "double_well_1d_h5": _dw(5),
    "double_well_1d_h6": _dw(6),
    "muller_brown_hot": MullerBrownHot,
}
#: landscapes only used by the FV/atlas benchmark (and test fixtures): not part of bench "all"
FV_ONLY = ("barrier_ladder", "decoy_trap", "double_well_1d", "double_well_1d_h5", "double_well_1d_h6", "muller_brown_hot")

__all__ = [
    "Landscape", "Minimum", "Saddle", "Truth", "finite_difference_gradient", "LANDSCAPES",
    "MullerBrown", "MullerBrownHot", "FV_ONLY", "WolfeQuapp", "HiddenBarrierMB", "HiddenBarrierMBControl", "MechanismSwitch",
    "GolfCourse", "EntropicMaze", "ManyBasin", "CurvedValley", "AnisotropicMB", "EmbeddedSwitches",
    "DoubleWell1D",
]
