"""Shared helpers for baselines."""

from __future__ import annotations

import numpy as np

from trails_md.toy.harness import Sim


def make_sim(land, budget, rng, method, seed=None, scheme="overdamped", dt=None, gamma=None, stride=None,
             seg_steps=None, keep_obs=True, params=None, extra_force=None) -> Sim:
    return Sim(land, budget, rng, method=method, seed=seed, scheme=scheme, dt=dt, gamma=gamma, stride=stride,
               seg_steps=seg_steps, keep_obs=keep_obs, params=params, extra_force=extra_force)


class FrameStore:
    """Growing store of (observed features, (segment id, frame index)) reference points that a
    method may respawn from. At most ``per_seg`` frames of each segment are kept (evenly spaced,
    excluding frame 0) and, if ``cap`` is set, a uniformly random subset of ``cap`` is retained."""

    def __init__(self, rng, per_seg: int = 5, cap: int | None = None):
        self.rng, self.per_seg, self.cap = rng, per_seg, cap
        self.obs = np.zeros((0, 0), dtype=np.float32)
        self.refs: list[tuple[int, int]] = []

    def add(self, res, extra_first: bool = False):
        F = res.obs.shape[1]
        idx = np.unique(np.linspace(1 if F > 1 else 0, F - 1, min(self.per_seg, max(F - 1, 1))).astype(int))
        o = res.obs[:, idx].reshape(-1, res.obs.shape[2]).astype(np.float32)
        refs = [(res.seg_ids[w], int(f)) for w in range(res.n) for f in idx]
        self.obs = o if len(self.refs) == 0 else np.vstack([self.obs, o])
        self.refs.extend(refs)
        if self.cap is not None and len(self.refs) > self.cap:
            keep = np.sort(self.rng.choice(len(self.refs), self.cap, replace=False))
            self.obs = self.obs[keep]
            self.refs = [self.refs[i] for i in keep]
        return len(refs)

    def __len__(self):
        return len(self.refs)
