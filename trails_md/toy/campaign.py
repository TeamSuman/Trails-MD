"""In-memory committor-guided adaptive campaign on a toy 2-D landscape.

Drives the production :class:`~trails_md.spawners.committor.CommittorSpawner`
with overdamped Langevin walkers -- the same adaptive loop as
``TrailsMDCore.run_iteration`` (segments -> pooled candidate frames -> spawner
-> next starts) without MD engines or file I/O, so the SBAM Phase 1 validation
and the PathGennie head-to-head benchmarks exercise the real spawning policy.

Every spawned segment records the global index of the frame it was launched
from, so a connected A->B pathway can be reconstructed the moment any walker
enters the target box (``lineage_path``) -- the toy analogue of Trails-MD's
frame-lineage records.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trails_md.msm.committor import CommittorResult, in_box
from trails_md.spawners.committor import CommittorSpawner

from .langevin import OverdampedLangevin


@dataclass(frozen=True)
class FirstHit:
    """First arrival of any (lineage-connected) walker frame in the target box."""

    segment: int  # index into CampaignResult.segments
    frame: int  # global frame index of the arrival frame
    total_steps: int  # MD steps simulated campaign-wide when it happened


@dataclass
class CampaignResult:
    segments: list[np.ndarray]  # stride-sampled (m, 2) walker segments, launch order
    seg_starts: list[np.ndarray]  # launch position of each segment
    parents: list[int | None]  # global frame index each segment started from
    frame_seg: np.ndarray  # global frame index -> segment index
    frame_local: np.ndarray  # global frame index -> row within its segment
    hits: list[FirstHit]  # every segment's first target entry, in time order
    total_steps: int  # MD steps simulated over the whole campaign
    committor: CommittorResult | None  # last per-iteration estimate

    @property
    def first_hit(self) -> FirstHit | None:
        return self.hits[0] if self.hits else None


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
    stop_on_hit: bool = True,
    committor_cells: int = 60,
    committor_lag: int = 1,
    w_transition: float = 1.0,
    w_uncertainty: float = 1.0,
    w_novelty: float = 1.0,
    prior_counts: float = 0.5,
    posterior_samples: int = 20,
    trap_penalty: float = 0.0,
    w_geometry: float = 0.0,
    w_frontier: float = 0.0,
    counting: str = "lag",
) -> CampaignResult:
    source_arr = np.asarray(source, dtype=float)
    dyn = OverdampedLangevin(potential, dt=dt, kT=kT, gamma=gamma)
    rng = np.random.default_rng(seed)

    spawner = CommittorSpawner(
        committor_source=source,
        committor_target=target,
        committor_cells=committor_cells,
        committor_lag=committor_lag,
        committor_w_transition=w_transition,
        committor_w_uncertainty=w_uncertainty,
        committor_w_novelty=w_novelty,
        committor_posterior_samples=posterior_samples,
        committor_prior_counts=prior_counts,
        committor_trap_penalty=trap_penalty,
        committor_w_geometry=w_geometry,
        committor_w_frontier=w_frontier,
        committor_counting=counting,
        probabilistic=True,
        seed=seed,
    )

    # Iteration-0 walkers start jittered around the source-box centre.
    centre = source_arr.mean(axis=1)
    span = (source_arr[:, 1] - source_arr[:, 0]) / 8.0
    starts = [centre + span * rng.standard_normal(2) for _ in range(n_walkers)]

    segments: list[np.ndarray] = []
    seg_starts: list[np.ndarray] = []
    parents: list[int | None] = [None] * n_walkers
    frame_seg: list[int] = []
    frame_local: list[int] = []
    history: dict[int, dict] = {}
    hits: list[FirstHit] = []
    total_steps = 0
    next_frame = 0

    for iteration in range(n_iterations):
        # One vectorized batch per iteration: identical physics per walker,
        # one force evaluation per step for the whole swarm.
        iter_seed = int(rng.integers(1, 2**31 - 1))
        batch = dyn.run_batch(np.asarray(starts), segment_steps, seed=iter_seed)
        current_rows = []
        for w in range(len(starts)):
            seg = batch[stride::stride, w].copy()  # frames at t = stride, ...
            s_idx = len(segments)
            segments.append(seg)
            seg_starts.append(np.asarray(starts[w], dtype=float).copy())
            total_steps += segment_steps
            for local in range(len(seg)):
                frame_seg.append(s_idx)
                frame_local.append(local)
            current_rows.append(seg)
            arrivals = np.flatnonzero(in_box(seg, target))
            if arrivals.size:
                local = int(arrivals[0])
                hits.append(
                    FirstHit(
                        segment=s_idx,
                        frame=next_frame + sum(len(r) for r in current_rows[:-1]) + local,
                        total_steps=total_steps - segment_steps + (local + 1) * stride,
                    )
                )
        points = np.vstack(current_rows)

        if stop_on_hit and hits:
            break
        if iteration == n_iterations - 1:
            break  # no spawn needed after the final iteration

        spawner.cv_trajectories = list(segments)
        indices = spawner.sample(points, n_walkers, history=history)

        history[iteration] = {"projection": points}
        next_frame += len(points)
        starts = []
        new_parents = []
        all_frames = np.vstack([history[i]["projection"] for i in sorted(history)])
        for idx in indices:
            starts.append(all_frames[idx].copy())
            new_parents.append(int(idx))
        parents.extend(new_parents)

    return CampaignResult(
        segments=segments,
        seg_starts=seg_starts,
        parents=parents,
        frame_seg=np.asarray(frame_seg, dtype=int),
        frame_local=np.asarray(frame_local, dtype=int),
        hits=hits,
        total_steps=total_steps,
        committor=spawner.last_result,
    )


def lineage_path(result: CampaignResult, hit: FirstHit) -> np.ndarray:
    """Concatenated (n, 2) coordinates of the connected path ending at ``hit``.

    Walks the parent chain from the arrival frame back to an iteration-0
    launch (which started inside the source basin), keeping, in each ancestor
    segment, the frames up to the one its child was spawned from.
    """
    pieces: list[np.ndarray] = []
    seg = hit.segment
    local = int(result.frame_local[hit.frame])
    while True:
        piece = result.segments[seg][: local + 1]
        pieces.append(np.vstack([result.seg_starts[seg][None, :], piece]))
        parent = result.parents[seg]
        if parent is None:
            break
        seg = int(result.frame_seg[parent])
        local = int(result.frame_local[parent])
    return np.vstack(pieces[::-1])
