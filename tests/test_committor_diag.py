"""Tests for the committor diagnostics: prior-count variance floor, held-out
Bellman residual, and committor calibration against direct rollouts."""

from __future__ import annotations

import numpy as np

from tests.test_tabular_committor import (
    LATTICE_CENTERS,
    SOURCE_BOX,
    TARGET_BOX,
    random_walk_trajectories,
)


def rollout_to_absorption(x0: float, seed: int, n_sites: int = 20) -> int:
    """Run the same random walk until it is absorbed; 1 if target first."""
    rng = np.random.default_rng(seed)
    x = int(round(x0))
    while 0 < x < n_sites:
        x += int(rng.choice([-1, 1]))
    return int(x == n_sites)


class TestPriorCounts:
    def test_single_outcome_rows_get_a_variance_floor(self):
        """One observed transition to A must not read as certainty q=0.
        prior_counts spreads Dirichlet mass over both boundary outcomes in the
        posterior (the point estimate is untouched)."""
        from trails_md.msm.committor import TabularCommittor

        traj = np.asarray([10.0, 0.0]).reshape(-1, 1)  # one transition, to A

        certain = TabularCommittor(
            lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=40, seed=0
        ).fit([traj], source=SOURCE_BOX, target=TARGET_BOX)
        floored = TabularCommittor(
            lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=40, seed=0,
            prior_counts=0.5,
        ).fit([traj], source=SOURCE_BOX, target=TARGET_BOX)

        assert certain.q_var[10] == 0.0
        assert floored.q_var[10] > 0.01
        assert floored.q[10] == 0.0  # point estimate unchanged

    def test_prior_washes_out_with_data(self):
        from trails_md.msm.committor import TabularCommittor

        def var_at_10(n_repeats):
            traj = np.asarray([10.0, 0.0] * n_repeats).reshape(-1, 1)
            # interleave so every start frame is at site 10
            traj = np.asarray([v for _ in range(n_repeats) for v in (10.0, 0.0)]).reshape(-1, 1)
            tc = TabularCommittor(
                lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=60,
                seed=0, prior_counts=0.5,
            )
            return tc.fit([traj], source=SOURCE_BOX, target=TARGET_BOX).q_var[10]

        assert var_at_10(40) < var_at_10(1) / 5.0


class TestBellmanResidual:
    def test_residual_shrinks_with_training_data(self):
        from trails_md.analysis.committor_diag import heldout_bellman_residual
        from trails_md.msm.committor import TabularCommittor

        heldout = random_walk_trajectories(n_trajs=150, n_steps=60, seed=100)

        def fit(n):
            tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS, seed=0,
                                  posterior_samples=0)
            trajs = random_walk_trajectories(n_trajs=n, n_steps=60, seed=7)
            return tc, tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)

        # n=10 is deliberately NOT used: a fit that solves almost no cells
        # evades the residual (it is only defined over solved cells), so the
        # comparison starts from a model with meaningful coverage.
        tc_small, res_small = fit(50)
        tc_big, res_big = fit(600)
        r_small = heldout_bellman_residual(
            tc_small, res_small, heldout, source=SOURCE_BOX, target=TARGET_BOX
        )
        r_big = heldout_bellman_residual(
            tc_big, res_big, heldout, source=SOURCE_BOX, target=TARGET_BOX
        )
        assert r_big >= 0.0
        assert r_big < r_small

    def test_residual_near_zero_for_exact_committor(self):
        from trails_md.analysis.committor_diag import heldout_bellman_residual
        from trails_md.msm.committor import TabularCommittor

        tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS, seed=0,
                              posterior_samples=0)
        result = tc.fit(
            random_walk_trajectories(n_trajs=400, n_steps=80, seed=8),
            source=SOURCE_BOX, target=TARGET_BOX,
        )
        # Overwrite with the analytic committor: the residual on independent
        # held-out data must then be small (it measures model error, not noise).
        result.q[:] = np.arange(21) / 20.0
        heldout = random_walk_trajectories(n_trajs=300, n_steps=60, seed=101)
        r = heldout_bellman_residual(
            tc, result, heldout, source=SOURCE_BOX, target=TARGET_BOX
        )
        assert r < 0.02


class TestCalibration:
    def test_learned_committor_matches_direct_rollouts(self):
        from trails_md.analysis.committor_diag import calibrate
        from trails_md.msm.committor import TabularCommittor

        tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS, seed=0,
                              posterior_samples=0)
        result = tc.fit(
            random_walk_trajectories(n_trajs=500, n_steps=80, seed=9),
            source=SOURCE_BOX, target=TARGET_BOX,
        )
        cells = [3, 7, 10, 13, 17]
        report = calibrate(
            result,
            rollout_fn=rollout_to_absorption,
            cells=cells,
            n_rollouts=400,
            seed=0,
        )
        assert set(report.keys()) == set(cells)
        for cell, (q_pred, q_emp) in report.items():
            assert abs(q_pred - q_emp) < 0.08, (
                f"cell {cell}: predicted {q_pred:.3f} vs empirical {q_emp:.3f}"
            )
