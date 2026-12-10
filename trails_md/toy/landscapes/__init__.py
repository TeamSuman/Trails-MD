"""Landscape zoo for the swarm lab (see trails_md/toy/SPEC.md part A)."""

from .anisotropic_mb import AnisotropicMB
from .base import Landscape, Minimum, Saddle, Truth, finite_difference_gradient
from .curved_valley import CurvedValley
from .double_well_1d import DoubleWell1D
from .embedded_switches import EmbeddedSwitches
from .entropic_maze import EntropicMaze
from .golf_course import GolfCourse
from .hidden_barrier_mb import HiddenBarrierMB
from .hidden_barrier_mb_control import HiddenBarrierMBControl
from .many_basin import ManyBasin
from .mechanism_switch import MechanismSwitch
from .mullerbrown import MullerBrown
from .wolfequapp import WolfeQuapp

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
}

__all__ = [
    "Landscape", "Minimum", "Saddle", "Truth", "finite_difference_gradient", "LANDSCAPES",
    "MullerBrown", "WolfeQuapp", "HiddenBarrierMB", "HiddenBarrierMBControl", "MechanismSwitch",
    "GolfCourse", "EntropicMaze", "ManyBasin", "CurvedValley", "AnisotropicMB", "EmbeddedSwitches",
    "DoubleWell1D",
]
