"""In-memory committor-guided adaptive campaign on a toy 2-D landscape.

Drives the production :class:`~trails_md.spawners.committor.CommittorSpawner`
with overdamped Langevin walkers -- the same adaptive loop as
``TrailsMDCore.run_iteration`` (segments -> pooled candidate frames -> spawner
-> next starts) without MD engines or file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trails_md.msm.committor import CommittorResult
from trails_md.spawners.committor import CommittorSpawner

from .langevin import OverdampedLangevin


@dataclass
class CampaignResult:
    segments: list[np.ndarray]  # stride-sampled (m, 2) walker segments, launch order
    total_steps: int  # MD steps simulated over the whole campaign
    committor: CommittorResult | None  # last per-iteration estimate


def run_committor_campaign(
    potential,
    source,
    target,
    *,
    n_walkers: int = 10,
    segment_steps: int = 200,
    stride: int = 5,
    n_iterations: int = 50,
    dt: float = 0.002,
    kT: float = 1.0,
    gamma: float = 1.0,
    seed: int = 0,
    committor_cells: int = 60,
    committor_lag: int = 1,
    posterior_samples: int = 20,
) -> CampaignResult:
    source_arr = np.asarray(source, dtype=float)
    dyn = OverdampedLangevin(potential, dt=dt, kT=kT, gamma=gamma)
    rng = np.random.default_rng(seed)
    spawner = CommittorSpawner(
        committor_source=source,
        committor_target=target,
        committor_cells=committor_cells,
        committor_lag=committor_lag,
        committor_posterior_samples=posterior_samples,
        probabilistic=True,
        seed=seed,
    )

    # Iteration-0 walkers start jittered around the source-box centre.
    centre = source_arr.mean(axis=1)
    span = (source_arr[:, 1] - source_arr[:, 0]) / 8.0
    starts = [centre + span * rng.standard_normal(2) for _ in range(n_walkers)]

    segments: list[np.ndarray] = []
    frames: list[np.ndarray] = []  # every stored frame, in launch order
    history: dict[int, dict] = {}
    for iteration in range(n_iterations):
        batch = dyn.run_batch(
            np.asarray(starts), segment_steps, seed=int(rng.integers(1, 2**31 - 1))
        )
        current = [batch[stride::stride, w].copy() for w in range(len(starts))]
        segments.extend(current)
        points = np.vstack(current)
        if iteration == n_iterations - 1:
            break
        spawner.cv_trajectories = list(segments)
        indices = spawner.sample(points, n_walkers, history=history)
        history[iteration] = {"projection": points}
        frames.append(points)
        pool = np.vstack(frames)
        # Spawner indices address [history frames..., current frames...]; the
        # current iteration was appended to ``frames`` after sampling, so the
        # same ordering applies here.
        starts = [pool[i].copy() for i in indices]

    return CampaignResult(
        segments=segments,
        total_steps=len(segments) * segment_steps,
        committor=spawner.last_result,
    )
