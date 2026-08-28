"""PathGennie baseline for the toy committor benchmarks.

Runs the *actual* PathGennie algorithm -- ``PathGennieDriver`` with its softmax
selection, tau1 swarm / tau2 commit and target-mode progress metric, imported
from the PathGennie checkout -- against the same
:class:`~trails_md.toy.langevin.OverdampedLangevin` dynamics the Trails-MD
committor campaigns use, so the two policies differ in nothing but policy.

Accounting is deliberately generous to PathGennie:

* a hit is booked the moment ANY sampled frame (stride-resolution, the same
  stride the committor campaign checks) enters the target box, not when the
  driver's own endpoint convergence check fires;
* subframe replays (used only to extract the discovered path for channel
  classification) cost no budget;
* after convergence the run restarts from the source with fresh seeds, so a
  fixed budget yields as many independent pathway attempts as it can afford.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PATHGENNIE_DIR = Path(__file__).resolve().parents[2] / "PathGennie"
if str(PATHGENNIE_DIR) not in sys.path:
    sys.path.insert(0, str(PATHGENNIE_DIR))

from pathgennie.core.driver import PathGennieDriver  # noqa: E402
from pathgennie.core.progress import TargetMetric  # noqa: E402
from trails_md.msm.committor import in_box  # noqa: E402
from trails_md.toy.langevin import OverdampedLangevin  # noqa: E402


def _xy(coords) -> np.ndarray:
    return np.asarray(coords, dtype=float).reshape(-1, 3)[0, :2]


class LangevinEngineAdapter:
    """PathGennie ``Engine`` over the shared overdamped Langevin propagator."""

    def __init__(self, potential, *, dt, kT, gamma=1.0, stride, target_box):
        self.dyn = OverdampedLangevin(potential, dt=dt, kT=kT, gamma=gamma)
        self.stride = int(stride)
        self.target = np.asarray(target_box, dtype=float)
        self.total_steps = 0
        self.first_hit_steps: int | None = None
        self._cache: dict[int, np.ndarray] = {}
        self._next = 0

    # -- handle management (mirrors pathgennie.core.toy.ToyLangevinEngine) ----
    def _store(self, pos: np.ndarray) -> int:
        handle = self._next
        self._next += 1
        self._cache[handle] = np.asarray(pos, dtype=float).copy()
        return handle

    def create_state(self, position) -> int:
        return self._store(np.asarray(position, dtype=float)[:2])

    def clone_anchor(self, handle: int) -> int:
        return self._store(self._cache[handle])

    def create_handle(self, coords) -> int:
        return self._store(_xy(coords))

    def get_coords(self, handle: int) -> np.ndarray:
        pos = self._cache[handle]
        return np.array([[pos[0], pos[1], 0.0]], dtype=float)

    def release(self, handle: int) -> None:
        self._cache.pop(handle, None)

    def run_segment(
        self,
        handle: int,
        n_steps: int,
        *,
        randomize_velocities: bool = True,
        seed: int = 0,
        device=None,
        save_subframes: bool = False,
        subframe_stride: int = 1,
    ):
        traj = self.dyn.run(self._cache[handle], n_steps, seed=seed)
        result = self._store(traj[-1])
        if save_subframes:
            # Replay instrumentation only: no budget, no hit detection (the
            # replayed segment already ran and was already checked).
            sub = traj[subframe_stride::subframe_stride]
            # (n, 1, 3): pad the 2-D positions with a zero z, one "atom" each.
            return result, np.pad(sub[:, None, :], ((0, 0), (0, 0), (0, 1)))
        self.total_steps += int(n_steps)
        if self.first_hit_steps is None:
            frames = traj[self.stride :: self.stride]
            arrivals = np.flatnonzero(in_box(frames, self.target))
            if arrivals.size:
                self.first_hit_steps = (
                    self.total_steps - int(n_steps) + (int(arrivals[0]) + 1) * self.stride
                )
        return result


def run_pathgennie(
    potential,
    source_box,
    target_box,
    *,
    budget_steps: int,
    tau1: int,
    tau2: int,
    max_trial: int,
    sigma: float,
    dt: float,
    kT: float,
    stride: int,
    seed: int,
    collect_paths: bool = False,
    stop_on_hit: bool = True,
) -> dict:
    """Run PathGennie (with post-convergence restarts) under a step budget."""
    source = np.asarray(source_box, dtype=float)
    target = np.asarray(target_box, dtype=float)
    adapter = LangevinEngineAdapter(
        potential, dt=dt, kT=kT, stride=stride, target_box=target
    )
    target_cv = target.mean(axis=1)
    progress = TargetMetric(_xy, target_cv)

    def converged(coords) -> bool:
        return bool(in_box(_xy(coords)[None, :], target)[0])

    rng = np.random.default_rng(seed)
    centre = source.mean(axis=1)
    span = (source[:, 1] - source[:, 0]) / 8.0

    paths: list[np.ndarray] = []
    restarts = 0
    steps_per_cycle = max_trial * tau1 + tau2
    while True:
        remaining = budget_steps - adapter.total_steps
        max_cycle = remaining // steps_per_cycle
        if max_cycle < 1:
            break
        if stop_on_hit and adapter.first_hit_steps is not None:
            break
        driver = PathGennieDriver(
            adapter,
            progress,
            converged,
            sigma=sigma,
            seed=int(rng.integers(1, 2**31 - 1)),
            verbosity=0,
            save_subframes=collect_paths,
            subframe_stride=stride,
        )
        start = adapter.create_state(centre + span * rng.standard_normal(2))
        traj, metrics = driver.run(
            start, tau1=tau1, tau2=tau2, max_trial=max_trial,
            max_cycle=int(max_cycle), save_freq=1,
        )
        restarts += 1
        if len(traj) and converged(traj[-1]):
            if collect_paths:
                paths.append(np.asarray(traj)[:, 0, :2])
        else:
            break  # budget exhausted without converging; no more restarts fit
        if stop_on_hit:
            break
    return {
        "first_hit_steps": adapter.first_hit_steps,
        "total_steps": adapter.total_steps,
        "paths": paths,
        "runs": restarts,
    }
