"""Committor diagnostics: held-out Bellman residual and calibration against
direct rollouts.

The tabular solve is exact *in-sample* by construction, so its in-sample
residual says nothing; both diagnostics here consume data the fit never saw.

* :func:`heldout_bellman_residual` -- how self-consistent the learned q is on
  independent transitions: the count-weighted RMS of
  ``q(cell) - E[q(stopped endpoint)]`` over held-out bursts.
* :func:`calibrate` -- the gold-standard check: run long independent rollouts
  to absorption from selected cell centers and compare the empirical hitting
  fraction with the learned q.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from trails_md.msm.committor import CommittorResult, TabularCommittor


def heldout_bellman_residual(
    estimator: TabularCommittor,
    result: CommittorResult,
    trajs: list[np.ndarray],
    source,
    target,
) -> float:
    """Count-weighted RMS Bellman residual of ``result.q`` on held-out ``trajs``.

    Transitions into cells whose committor is undetermined (NaN) are dropped
    from the row before comparing -- they carry no usable target value.
    """
    dim = np.asarray(result.centers).shape[1]
    if estimator._is_soft(dim):
        # Same (soft Galerkin) form the estimate solves; the hard-count form
        # below would report the cell-lumping bias even for an exact q.
        return estimator.galerkin_residual(trajs, source, target, result)
    counts, _ = estimator.count_transitions(trajs, source, target)
    n = len(result.centers)
    q_ext = np.concatenate([result.q, [0.0, 1.0]])  # source col -> 0, target -> 1
    usable_cols = np.isfinite(q_ext)

    sq_sum = 0.0
    weight_sum = 0.0
    for i in range(n):
        if not np.isfinite(result.q[i]):
            continue
        row = counts[i] * usable_cols
        total = row.sum()
        if total == 0:
            continue
        expected = float(row @ np.where(usable_cols, q_ext, 0.0) / total)
        sq_sum += total * (result.q[i] - expected) ** 2
        weight_sum += total
    if weight_sum == 0:
        return float("nan")
    return float(np.sqrt(sq_sum / weight_sum))


def calibrate(
    result: CommittorResult,
    rollout_fn: Callable[..., int],
    cells: list[int],
    n_rollouts: int = 200,
    seed: int = 0,
) -> dict[int, tuple[float, float]]:
    """Compare learned per-cell committors against direct rollouts.

    ``rollout_fn(x0, seed)`` must run independent unbiased dynamics from ``x0``
    until absorption and return 1 if the target was hit first, else 0. Returns
    ``{cell: (q_predicted, q_empirical)}``.
    """
    report: dict[int, tuple[float, float]] = {}
    for k, cell in enumerate(cells):
        center = np.asarray(result.centers[int(cell)], dtype=float)
        x0 = float(center[0]) if center.size == 1 else center
        hits = sum(
            rollout_fn(x0, seed=seed + k * n_rollouts + j) for j in range(n_rollouts)
        )
        report[int(cell)] = (float(result.q[int(cell)]), hits / n_rollouts)
    return report
