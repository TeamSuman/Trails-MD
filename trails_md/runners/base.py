"""Swarm-runner protocol used by the FV/atlas driver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class RunUntilResult:
    handles: list  # walker handles at the returned state (authoritative; may differ from the input)
    steps: np.ndarray  # integrated steps per walker in this call
    stopped: np.ndarray  # bool: stop_fn fired
    feats: np.ndarray  # (n, m) features at the returned state (exit point if stopped)
    seg_ids: list[int]  # Record segment id per walker


class BudgetExhausted(RuntimeError):
    """The step budget cannot cover another chunk of the active walkers."""


class SwarmRunner(Protocol):
    dt: float
    kT: float
    steps_used: int
    budget: int
    record: object

    def new_walkers(self, latent_or_coords, n) -> list: ...

    def clone(self, h): ...  # copies positions AND velocities

    def features(self, hs) -> np.ndarray: ...  # (n, m) features the method may see

    def latent(self, hs) -> np.ndarray: ...  # (n, d) -- scoring only

    def run_until(self, hs, max_steps, stop_fn, rng, check_every=10, record_stride=None,
                  parents=None, kind="md", state=-1, weights=None) -> RunUntilResult: ...

    def release(self, hs) -> None: ...
