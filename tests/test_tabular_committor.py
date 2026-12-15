"""Tests for the tabular committor estimator and the committor spawner.

Validation strategy: the tabular committor on a discretized space must
reproduce analytically known committors before any adaptive machinery is
trusted. The symmetric random walk is the canonical exact case: absorbing at
0 and N, the committor is q(i) = i/N for every interior lattice site.
"""

from __future__ import annotations

import numpy as np
import pytest


def random_walk_trajectories(
    n_trajs: int,
    n_steps: int,
    n_sites: int = 20,
    seed: int = 0,
) -> list[np.ndarray]:
    """Symmetric +-1 random walks on the integer lattice 0..n_sites.

    Walks are *not* stopped at the boundary sites here; the estimator is
    responsible for absorbing them. Positions are returned as (T, 1) float
    arrays, matching the shape of a Trails-MD CV trajectory.
    """
    rng = np.random.default_rng(seed)
    trajs = []
    for _ in range(n_trajs):
        x = int(rng.integers(1, n_sites))
        positions = [x]
        for _ in range(n_steps):
            x += int(rng.choice([-1, 1]))
            x = max(0, min(n_sites, x))  # reflect at the edges
            positions.append(x)
        trajs.append(np.asarray(positions, dtype=float).reshape(-1, 1))
    return trajs


LATTICE_CENTERS = np.arange(21, dtype=float).reshape(-1, 1)
SOURCE_BOX = [[-0.5, 0.5]]  # site 0
TARGET_BOX = [[19.5, 20.5]]  # site 20


class TestTabularCommittorRandomWalk:
    def test_committor_is_linear_on_symmetric_random_walk(self):
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=400, n_steps=80, seed=1)
        tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS, seed=0)
        result = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)

        expected = np.arange(21, dtype=float) / 20.0
        interior = slice(1, 20)
        assert result.q.shape == (21,)
        errors = np.abs(result.q[interior] - expected[interior])
        assert np.nanmax(errors) < 0.06, (
            f"max |q - i/N| = {np.nanmax(errors):.4f}; "
            "tabular committor should match the analytic random-walk committor"
        )


class TestMidBurstAbsorption:
    def test_transition_absorbs_at_target_entered_mid_burst(self):
        """A burst that enters B and leaves again before the lag horizon must
        count as absorbed at B, not as an interior transition to its endpoint:
        inspecting only the window endpoint under-counts basin entries."""
        from trails_md.msm.committor import TabularCommittor

        # From site 10 the walk touches site 20 (target) at t+1, then returns.
        traj = np.asarray([10.0, 20.0, 10.0, 10.0]).reshape(-1, 1)
        tc = TabularCommittor(lag=3, cluster_centers=LATTICE_CENTERS, posterior_samples=0)
        result = tc.fit([traj], source=SOURCE_BOX, target=TARGET_BOX)

        assert result.n_transitions == 1  # t=1 starts in B; t=2 truncated
        assert result.q[10] == 1.0

    def test_transition_absorbs_at_source_entered_mid_burst(self):
        from trails_md.msm.committor import TabularCommittor

        traj = np.asarray([10.0, 0.0, 10.0, 10.0]).reshape(-1, 1)
        tc = TabularCommittor(lag=3, cluster_centers=LATTICE_CENTERS, posterior_samples=0)
        result = tc.fit([traj], source=SOURCE_BOX, target=TARGET_BOX)

        assert result.n_transitions == 1
        assert result.q[10] == 0.0


class TestSolvability:
    def test_cells_that_cannot_reach_either_boundary_are_nan(self):
        """A closed communicating class never reaching A or B has an undefined
        committor (infinite stopped time); it must come back NaN, not a number."""
        from trails_md.msm.committor import TabularCommittor

        # Cells 5 and 6 exchange but never reach a boundary; 10 reaches B.
        isolated = np.asarray([5.0, 6.0, 5.0, 6.0, 5.0]).reshape(-1, 1)
        productive = np.asarray([10.0, 20.0]).reshape(-1, 1)
        tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=0)
        result = tc.fit([isolated, productive], source=SOURCE_BOX, target=TARGET_BOX)

        assert np.isnan(result.q[5]) and np.isnan(result.q[6])
        assert result.q[10] == 1.0
        assert result.solved[10] and not result.solved[5]

    def test_committor_values_stay_within_unit_interval(self):
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=50, n_steps=40, seed=3)
        tc = TabularCommittor(lag=2, cluster_centers=LATTICE_CENTERS, seed=0)
        result = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)

        finite = np.isfinite(result.q)
        assert finite.any()
        assert np.all(result.q[finite] >= 0.0) and np.all(result.q[finite] <= 1.0)


class TestPosteriorUncertainty:
    def test_variance_shrinks_as_data_grows(self):
        from trails_md.msm.committor import TabularCommittor

        def mean_interior_var(n_trajs, seed):
            trajs = random_walk_trajectories(n_trajs=n_trajs, n_steps=60, seed=seed)
            tc = TabularCommittor(
                lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=30, seed=0
            )
            result = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
            interior = result.q_var[1:20]
            return float(np.nanmean(interior))

        sparse_var = mean_interior_var(15, seed=5)
        dense_var = mean_interior_var(400, seed=6)
        assert np.isfinite(sparse_var) and np.isfinite(dense_var)
        assert dense_var < sparse_var / 3.0, (
            f"posterior variance should shrink with data: {sparse_var=} {dense_var=}"
        )


def _spawner(**overrides):
    from trails_md.spawners.committor import CommittorSpawner

    kwargs = dict(
        committor_source=SOURCE_BOX,
        committor_target=TARGET_BOX,
        committor_cells=21,
        committor_lag=1,
        seed=0,
    )
    kwargs.update(overrides)
    return CommittorSpawner(**kwargs)


class TestCommittorSpawner:
    def test_requires_source_and_target_boxes(self):
        from trails_md.spawners.committor import CommittorSpawner

        with pytest.raises(ValueError, match="committor_source"):
            CommittorSpawner(committor_source=None, committor_target=TARGET_BOX)
        with pytest.raises(ValueError, match="committor_target"):
            CommittorSpawner(committor_source=SOURCE_BOX, committor_target=None)

    def test_selects_frames_biased_toward_transition_region(self):
        trajs = random_walk_trajectories(n_trajs=200, n_steps=60, seed=2)
        points = np.vstack(trajs)
        spawner = _spawner(committor_w_novelty=0.0, committor_w_uncertainty=0.0)
        spawner.cv_trajectories = trajs

        indices = spawner.sample(points, top_n=10, history=None)

        assert len(indices) == 10
        assert all(isinstance(i, int) and 0 <= i < len(points) for i in indices)
        selected_dist = np.abs(points[indices, 0] - 10.0).mean()
        overall_dist = np.abs(points[:, 0] - 10.0).mean()
        assert selected_dist < overall_dist, (
            "with the transition term dominant, spawns should concentrate "
            f"near q=1/2 (mid-lattice): {selected_dist=:.2f} {overall_dist=:.2f}"
        )

    def test_never_selects_frames_inside_source_or_target(self):
        trajs = random_walk_trajectories(n_trajs=150, n_steps=60, seed=4)
        points = np.vstack(trajs)
        spawner = _spawner()
        spawner.cv_trajectories = trajs

        indices = spawner.sample(points, top_n=20, history=None)

        selected = points[indices]
        assert not np.any((selected[:, 0] >= -0.5) & (selected[:, 0] <= 0.5))
        assert not np.any((selected[:, 0] >= 19.5) & (selected[:, 0] <= 20.5))

    def test_registered_with_spawner_factory(self):
        from trails_md.spawners.base import SpawnerFactory
        from trails_md.spawners.committor import CommittorSpawner  # noqa: F401

        spawner = SpawnerFactory.get(
            "committor",
            committor_source=SOURCE_BOX,
            committor_target=TARGET_BOX,
            n_bins=[30, 30],  # unrelated kwargs must be tolerated, as for all spawners
            seed=7,
        )
        assert isinstance(spawner, CommittorSpawner)

    def test_prior_counts_reaches_the_estimator(self):
        """committor_prior_counts must thread through to TabularCommittor: a
        single-outcome row then has nonzero posterior variance in last_result."""
        traj = np.asarray([10.0, 0.0]).reshape(-1, 1)
        points = traj.copy()

        spawner = _spawner(committor_prior_counts=0.5, committor_posterior_samples=40)
        spawner.cv_trajectories = [traj]
        spawner.sample(points, top_n=2, history=None)
        assert spawner.last_result.q_var[spawner.last_result.q == 0.0].max() > 0.01

        spawner = _spawner(committor_prior_counts=0.0, committor_posterior_samples=40)
        spawner.cv_trajectories = [traj]
        spawner.sample(points, top_n=2, history=None)
        assert np.nanmax(spawner.last_result.q_var) == 0.0

    def test_registration_happens_via_package_import(self, monkeypatch):
        """core.py only imports the spawners package; the committor spawner must
        register itself from the package __init__, not require an explicit
        submodule import."""
        import importlib
        import sys

        for name in [m for m in sys.modules if m.startswith("trails_md.spawners")]:
            monkeypatch.delitem(sys.modules, name)
        spawners = importlib.import_module("trails_md.spawners")
        spawner = spawners.SpawnerFactory.get(
            "committor",
            committor_source=SOURCE_BOX,
            committor_target=TARGET_BOX,
        )
        assert type(spawner).__name__ == "CommittorSpawner"


def _base_config(**spawning_overrides):
    from trails_md.config import TrailsMDConfig

    spawning = dict(spawn_scheme="committor", walker=4, step=1000, stride=100)
    spawning.update(spawning_overrides)
    return TrailsMDConfig(
        system={"conf_file": "s.pdb", "top_file": "s.pdb"},
        engine={"md_engine": "openmm"},
        spawning=spawning,
        n_bins=[30, 30],
        min_values=[-3.14, -3.14],
        max_values=[3.14, 3.14],
        outdir="runs/test",
    )


class TestCommittorConfigValidation:
    def test_committor_scheme_requires_both_boxes(self):
        with pytest.raises(Exception, match="committor_source"):
            _base_config(committor_target=[[1.0, 2.0], [1.0, 2.0]])
        with pytest.raises(Exception, match="committor_target"):
            _base_config(committor_source=[[1.0, 2.0], [1.0, 2.0]])

    def test_boxes_must_bound_every_sampling_dimension(self):
        with pytest.raises(Exception, match="dimension"):
            _base_config(
                committor_source=[[0.0, 1.0]],  # 1-D box in a 2-D space
                committor_target=[[1.0, 2.0], [1.0, 2.0]],
            )

    def test_box_bounds_must_be_ordered(self):
        with pytest.raises(Exception, match="low, high"):
            _base_config(
                committor_source=[[2.0, 1.0], [1.0, 2.0]],  # low > high
                committor_target=[[1.0, 2.0], [1.0, 2.0]],
            )

    def test_valid_committor_config_accepted(self):
        config = _base_config(
            committor_source=[[-3.0, -2.0], [-3.0, -2.0]],
            committor_target=[[2.0, 3.0], [2.0, 3.0]],
        )
        assert config.spawning.spawn_scheme == "committor"
        assert config.spawning.committor_cells == 100  # default


class TestCoreCommittorWiring:
    """The core loop must hand the spawner per-walker CV trajectories:
    transition counting needs walker boundaries, which the pooled point cloud
    cannot provide (concatenating walkers would inject spurious transitions)."""

    def _dummy_core(self, history):
        import types

        core_mod = pytest.importorskip("trails_md.core")
        dummy = types.SimpleNamespace(history=history)
        dummy._history_window = lambda: None
        dummy._segment_projection_by_walker = types.MethodType(
            core_mod.TrailsMDCore._segment_projection_by_walker, dummy
        )
        dummy._committor_trajectories = types.MethodType(
            core_mod.TrailsMDCore._committor_trajectories, dummy
        )
        return dummy

    @staticmethod
    def _records(iteration, n_walkers, n_frames):
        return [
            {"iteration": iteration, "walker": w, "frame": f}
            for w in range(n_walkers)
            for f in range(n_frames)
        ]

    def test_segments_history_and_current_iteration_by_walker(self):
        past = np.arange(8, dtype=float).reshape(-1, 1)  # 2 walkers x 4 frames
        history = {
            0: {"projection": past, "frames": self._records(0, 2, 4)},
        }
        current = np.arange(100, 106, dtype=float).reshape(-1, 1)  # 2 x 3
        dummy = self._dummy_core(history)

        trajs = dummy._committor_trajectories(current, self._records(1, 2, 3))

        assert len(trajs) == 4  # 2 history walkers + 2 current walkers
        np.testing.assert_array_equal(trajs[0].ravel(), [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(trajs[2].ravel(), [100.0, 101.0, 102.0])

    def test_dimension_mismatched_history_is_excluded(self):
        # e.g. a 2-D physical-CV injection alongside a 1-D current projection
        history = {
            0: {
                "projection": np.zeros((4, 2)),
                "frames": self._records(0, 1, 4),
            },
        }
        current = np.arange(4, dtype=float).reshape(-1, 1)
        dummy = self._dummy_core(history)

        trajs = dummy._committor_trajectories(current, self._records(1, 1, 4))

        assert len(trajs) == 1  # only the current walker; 2-D history dropped
        assert trajs[0].shape == (4, 1)


def _wiggle_traj(center, amplitude, n, rng, dim=1):
    """A trajectory that wiggles around `center` and never reaches a boundary."""
    return np.asarray(center, dtype=float) + amplitude * rng.standard_normal((n, dim))


class TestEscapeFraction:
    def test_dwelling_cell_low_escape_mobile_cell_high(self):
        """escape_fraction[i] = probability a lag-step leaves cell i -- the
        direct confinement statistic, immune to drift variation across a
        cell."""
        from trails_md.msm.committor import TabularCommittor

        rng = np.random.default_rng(0)
        dwell = [_wiggle_traj([5.0], 0.02, 30, rng) for _ in range(4)]
        mobile = []
        for _ in range(4):  # random walk hopping between sites 12..18
            x = 15.0
            xs = [x]
            for _ in range(29):
                x = min(18.0, max(12.0, x + rng.choice([-1.0, 1.0])))
                xs.append(x)
            mobile.append(np.asarray(xs).reshape(-1, 1))

        tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS,
                              posterior_samples=0)
        result = tc.fit(dwell + mobile, source=SOURCE_BOX, target=TARGET_BOX)
        assert result.escape_fraction[5] < 0.05
        assert result.escape_fraction[15] > 0.5
        assert np.isnan(result.escape_fraction[9])  # never counted


class TestPeriodicCVs:
    """Dihedral-like CVs: cell assignment and transition counting must
    respect periodicity. Without it, two frames either side of the +-pi cut
    are treated as maximally distant -- basins split, spurious teleports."""

    RING = np.linspace(-np.pi, np.pi, 20, endpoint=False).reshape(-1, 1)

    def test_assignment_wraps_across_the_cut(self):
        from trails_md.msm.committor import TabularCommittor

        tc = TabularCommittor(
            cluster_centers=self.RING, periodic=[2 * np.pi], posterior_samples=0
        )
        # +3.13 rad sits 0.015 rad from the -pi center across the cut, but
        # 0.30 rad from the nearest same-side center (+2.83).
        near_cut = np.asarray([[3.13]])
        assert tc.assign(near_cut)[0] == 0  # wraps to the -pi center
        raw = TabularCommittor(cluster_centers=self.RING, posterior_samples=0)
        assert raw.assign(near_cut)[0] == 19  # unwrapped: stuck on the + side

    def test_periodic_length_mismatch_is_rejected(self):
        """One period entry per CV dimension, enforced at fit time -- a short
        list must not silently leave the remaining dimensions unwrapped."""
        from trails_md.msm.committor import TabularCommittor

        trajs = [np.zeros((5, 2))]
        tc = TabularCommittor(
            n_cells=4, periodic=[2 * np.pi], posterior_samples=0
        )
        with pytest.raises(ValueError, match="periodic"):
            tc.fit(trajs, source=[[5.0, 6.0], [5.0, 6.0]],
                   target=[[-6.0, -5.0], [-6.0, -5.0]])

    def test_ring_committor_with_cut_crossing_walkers(self):
        """Ring random walk, A at angle -pi/2, B at +pi/2. Both arcs carry
        flux; the back arc passes through the +-pi cut. The committor at the
        cut is 0.5 by symmetry -- resolvable only if transitions across the
        cut are counted as neighbours."""
        from trails_md.msm.committor import TabularCommittor

        rng = np.random.default_rng(0)
        step = 2 * np.pi / 20
        trajs = []
        for _ in range(400):
            theta = rng.uniform(-np.pi, np.pi)
            ts = [theta]
            for _ in range(60):
                theta += step * rng.choice([-1.0, 1.0])
                theta = (theta + np.pi) % (2 * np.pi) - np.pi  # principal range
                ts.append(theta)
            trajs.append(np.asarray(ts).reshape(-1, 1))

        source = [[-np.pi / 2 - 0.16, -np.pi / 2 + 0.16]]
        target = [[np.pi / 2 - 0.16, np.pi / 2 + 0.16]]
        tc = TabularCommittor(
            lag=1, cluster_centers=self.RING, periodic=[2 * np.pi],
            posterior_samples=0, seed=0,
        )
        result = tc.fit(trajs, source=source, target=target)
        cut_cell = tc.assign(np.asarray([[np.pi - 1e-6]]))[0]
        zero_cell = tc.assign(np.asarray([[0.0]]))[0]
        assert abs(result.q[cut_cell] - 0.5) < 0.1, (
            f"q at the cut = {result.q[cut_cell]:.3f}; should be ~0.5 by symmetry"
        )
        assert abs(result.q[zero_cell] - 0.5) < 0.1


class TestFirstExitCounting:
    """counting="first_exit": each frame contributes one transition to the
    first DIFFERENT cell (or boundary) its trajectory subsequently enters --
    the embedded-jump-chain estimator. Lag-free."""

    def test_random_walk_committor_is_linear(self):
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=400, n_steps=80, seed=1)
        tc = TabularCommittor(
            counting="first_exit", cluster_centers=LATTICE_CENTERS, seed=0,
            posterior_samples=0,
        )
        result = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        expected = np.arange(21, dtype=float) / 20.0
        errors = np.abs(result.q[1:20] - expected[1:20])
        assert np.nanmax(errors) < 0.06

    def test_absorbs_at_boundary_entered_before_any_cell_change(self):
        from trails_md.msm.committor import TabularCommittor

        # From site 10 the walk dwells (10, 10), then jumps into B territory.
        traj = np.asarray([10.0, 10.0, 20.0]).reshape(-1, 1)
        tc = TabularCommittor(
            counting="first_exit", cluster_centers=LATTICE_CENTERS,
            posterior_samples=0,
        )
        result = tc.fit([traj], source=SOURCE_BOX, target=TARGET_BOX)
        # Both dwell frames exit into B; the B frame itself starts nothing.
        assert result.n_transitions == 2
        assert result.q[10] == 1.0

    def test_censored_tail_contributes_no_transition(self):
        from trails_md.msm.committor import TabularCommittor

        traj = np.asarray([10.0, 10.0, 10.0]).reshape(-1, 1)  # never exits
        tc = TabularCommittor(
            counting="first_exit", cluster_centers=LATTICE_CENTERS,
            posterior_samples=0,
        )
        result = tc.fit([traj], source=SOURCE_BOX, target=TARGET_BOX)
        assert result.n_transitions == 0
        assert np.isnan(result.q[10])

    def test_unknown_counting_mode_rejected(self):
        from trails_md.msm.committor import TabularCommittor

        with pytest.raises(ValueError, match="counting"):
            TabularCommittor(counting="sliding")


COARSE_CENTERS = np.array([[2.0], [6.0], [10.0], [14.0], [18.0]])


class TestIsocommittorRefinement:
    """Front-straddling cells carry an O(cell * |grad q|) bias no amount of
    counts can fix; refinement splits exactly those cells and re-solves."""

    @staticmethod
    def _double_well_chain(n_sites=20, barrier=3.0, width=3.0):
        """Metropolis birth-death chain over 0..n_sites with a Gaussian
        barrier at the centre: the committor is a sharp sigmoid (a LOCALIZED
        front -- the regime refinement exists for), and it is exactly solvable
        via the classic product formula."""
        sites = np.arange(n_sites + 1, dtype=float)
        V = barrier * np.exp(-(((sites - n_sites / 2) / width) ** 2))

        def rate(i, j):  # proposal 1/2, Metropolis acceptance
            return 0.5 * min(1.0, np.exp(-(V[j] - V[i])))

        # Exact committor, absorbing at 0 and n_sites.
        rho = np.cumprod([rate(k, k - 1) / rate(k, k + 1)
                          for k in range(1, n_sites)])
        rho = np.concatenate([[1.0], rho])
        q_exact = np.concatenate([[0.0], np.cumsum(rho) / rho.sum()])
        return V, rate, q_exact

    def test_refinement_halves_the_front_straddle_error(self):
        from trails_md.msm.committor import TabularCommittor

        n_sites = 20
        V, rate, q_exact = self._double_well_chain(n_sites)
        rng = np.random.default_rng(1)
        trajs = []
        for _ in range(600):
            x = int(rng.integers(1, n_sites))
            xs = [float(x)]
            for _ in range(120):
                step = int(rng.choice([-1, 1]))
                nxt = min(n_sites, max(0, x + step))
                if rng.random() < min(1.0, np.exp(-(V[nxt] - V[x]))):
                    x = nxt
                xs.append(float(x))
            # One-sided sub-lattice jitter: exact lattice frames sit exactly
            # midway between adjacent cell centers, so assignments hinge on
            # nearest-neighbour tie-breaking -- and KMeans centroids move at
            # the ULP level depending on which OpenMP/BLAS runtime happens to
            # be loaded (importing torch elsewhere in the suite is enough),
            # flipping those ties and the downstream counts. The jitter is
            # far above ULP noise and far below the lattice spacing, so every
            # assignment is decided by geometry, not by float reduction order.
            xs = np.asarray(xs).reshape(-1, 1)
            trajs.append(xs + rng.uniform(1e-7, 1e-6, size=xs.shape))

        def cell_errs(result):
            expected = np.interp(result.centers[:, 0], np.arange(n_sites + 1), q_exact)
            return np.abs(result.q - expected)

        def front_err(result):
            # Error of the front-straddling cell: the one whose center sits
            # nearest the barrier top. That is the cell refinement exists to
            # fix -- its O(cell * |grad q|) bias. Off-front cells keep a
            # centroid-vs-cell-average mismatch that refinement (correctly)
            # never touches, so the max over ALL cells does not halve; the
            # front error does, by a wide margin.
            i = np.abs(result.centers[:, 0] - n_sites / 2).argmin()
            return cell_errs(result)[i]

        coarse = TabularCommittor(
            lag=1, cluster_centers=COARSE_CENTERS.copy(), posterior_samples=0,
            seed=0,  # refinement cures HARD-cell bias (the default)
        ).fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        tc = TabularCommittor(
            lag=1, cluster_centers=COARSE_CENTERS.copy(), posterior_samples=0,
            seed=0, refine_rounds=3,
        )
        refined = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)

        assert len(refined.q) > len(coarse.q)  # front cells were split
        assert len(tc.centers) == len(refined.q)
        assert front_err(refined) < 0.5 * front_err(coarse), (
            f"refined front {front_err(refined):.3f} vs coarse {front_err(coarse):.3f}"
        )
        # Refinement must not make the discretization worse anywhere overall.
        ok_r, ok_c = np.isfinite(refined.q), np.isfinite(coarse.q)
        assert cell_errs(refined)[ok_r].max() < cell_errs(coarse)[ok_c].max()

    def test_zero_rounds_changes_nothing(self):
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=200, n_steps=60, seed=2)
        base = TabularCommittor(
            lag=1, cluster_centers=COARSE_CENTERS.copy(), posterior_samples=0,
            seed=0,
        ).fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        zero = TabularCommittor(
            lag=1, cluster_centers=COARSE_CENTERS.copy(), posterior_samples=0,
            seed=0, refine_rounds=0,
        ).fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        np.testing.assert_array_equal(base.q, zero.q)
        np.testing.assert_array_equal(base.centers, zero.centers)

    def test_underfunded_cells_are_not_split(self):
        """A transition cell whose counts cannot fund two children stays whole
        -- refinement must not trade a known bias for fresh noise."""
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=6, n_steps=30, seed=3)
        tc = TabularCommittor(
            lag=1, cluster_centers=COARSE_CENTERS.copy(), posterior_samples=0,
            seed=0, refine_rounds=3, refine_min_counts=10_000,
        )
        refined = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        assert len(refined.q) == len(COARSE_CENTERS)

    def test_total_cells_are_capped(self):
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=500, n_steps=80, seed=4)
        tc = TabularCommittor(
            lag=1, cluster_centers=COARSE_CENTERS.copy(), posterior_samples=0,
            seed=0, refine_rounds=10, refine_min_counts=2,
        )
        refined = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        assert len(refined.q) <= 4 * len(COARSE_CENTERS)


def _double_well_segments(n_walkers=800, n_frames=101, beta=3.0, dt=0.01, seed=2):
    """Fixed-length overdamped Langevin segments in V = (x^2 - 1)^2 (1-D).

    Segments are NOT stopped at the basins: the estimator does the absorbing.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.3, 1.3, n_walkers)
    out = [x.copy()]
    for _ in range(n_frames - 1):
        x = x - 4.0 * x * (x**2 - 1.0) * dt + np.sqrt(2.0 * dt / beta) * rng.normal(size=n_walkers)
        out.append(x.copy())
    return [col.reshape(-1, 1) for col in np.array(out).T]


def _double_well_exact(x, a=-1.0, b=1.0, beta=3.0):
    """Exact committor q(x) = int_a^x e^{beta V} / int_a^b e^{beta V}."""
    g = np.linspace(a, b, 20001)
    w = np.exp(beta * (g**2 - 1.0) ** 2)
    c = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2)])
    return np.interp(x, g, c / c[-1])


def _stopped_at_first_hit(segments, source, target):
    """Cut each segment at its first frame inside either basin (lag-1 data)."""
    from trails_md.msm.committor import in_box

    out = []
    for seg in segments:
        hit = np.flatnonzero(in_box(seg, source) | in_box(seg, target))
        out.append(seg[: hit[0] + 1] if hit.size else seg)
    return out


class TestCoarseCellBias:
    """Hard nearest-centre cells treat q as constant inside a cell. On a
    5-cell double well, with the usual adaptive-sampling data (segments that
    end when a basin is reached), that squashes q towards 0.5:
    0.16 / 0.28 / 0.50 / 0.74 / 0.85 against exact 0.01 / 0.10 / 0.50 / 0.90 /
    0.99. Soft memberships (a partition-of-unity Galerkin projection of the same
    Bellman equation) recover the exact committor with the same cells."""

    CENTERS = np.array([-0.8, -0.4, 0.0, 0.4, 0.8]).reshape(-1, 1)
    A, B = [[-1.6, -1.0]], [[1.0, 1.6]]

    def _fit(self, **kw):
        from trails_md.msm.committor import TabularCommittor

        data = _stopped_at_first_hit(
            _double_well_segments(n_walkers=3000), self.A, self.B
        )
        tc = TabularCommittor(
            lag=1, cluster_centers=self.CENTERS.copy(), posterior_samples=0, **kw
        )
        r = tc.fit(data, source=self.A, target=self.B)
        return r, _double_well_exact(self.CENTERS[:, 0])

    def test_five_cell_double_well_matches_exact_committor(self):
        r, exact = self._fit(membership_k=2)
        assert np.abs(r.q - exact).max() < 0.06, (np.round(r.q, 3), np.round(exact, 3))

    def test_hard_cells_are_measurably_biased(self):
        """Documents WHY soft is offered: hard cells (the default) are biased on coarse grids."""
        r, exact = self._fit(membership_k=1)
        assert np.abs(r.q - exact).max() > 0.12

    def test_fine_hard_cells_converge(self):
        from trails_md.msm.committor import TabularCommittor

        centers = np.linspace(-0.95, 0.95, 20).reshape(-1, 1)
        data = _stopped_at_first_hit(_double_well_segments(n_walkers=3000), self.A, self.B)
        r = TabularCommittor(
            lag=1, cluster_centers=centers, posterior_samples=0, membership_k=1
        ).fit(data, source=self.A, target=self.B)
        ok = np.isfinite(r.q)
        assert np.abs(r.q[ok] - _double_well_exact(centers[ok, 0])).max() < 0.06


class TestTruncatedWindowsAreUnbiased:
    """With lag > 1, a window running past the end of a segment used to be
    kept only if it had absorbed: survivorship bias towards absorption. All
    such windows are now dropped, which selects on the start frame alone."""

    @pytest.mark.parametrize("membership_k", [1, 2])
    def test_short_segments_long_lag_random_walk(self, membership_k):
        from trails_md.msm.committor import TabularCommittor

        trajs = random_walk_trajectories(n_trajs=8000, n_steps=16, seed=11)
        tc = TabularCommittor(
            lag=12, cluster_centers=LATTICE_CENTERS, posterior_samples=0,
            membership_k=membership_k,
        )
        r = tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        expected = np.arange(21) / 20.0
        ok = np.isfinite(r.q)
        err = np.abs(r.q[ok] - expected[ok])[1:-1]
        assert err.max() < 0.04, np.round(r.q, 3)  # old: 0.071

    def test_a_window_crossing_the_segment_end_is_dropped_even_if_absorbing(self):
        from trails_md.msm.committor import TabularCommittor

        traj = np.asarray([10.0, 10.0, 20.0]).reshape(-1, 1)  # lag 3 > 2 steps
        tc = TabularCommittor(
            lag=3, cluster_centers=LATTICE_CENTERS, posterior_samples=0, membership_k=1
        )
        counts, _ = tc.count_transitions([traj], SOURCE_BOX, TARGET_BOX)
        assert counts.sum() == 0


class TestUnresolvedLeakage:
    """Mass landing in a cell whose q is undetermined is unresolved, not
    'reached A'. The old solve dropped it from the numerator only, so every
    leak silently counted as an arrival in A."""

    @staticmethod
    def _walks_stopped_at_15(n=1500, seed=5):
        rng = np.random.default_rng(seed)
        trajs = []
        for _ in range(n):
            x = int(rng.integers(1, 15))
            xs = [x]
            for _ in range(60):
                x = max(0, x + int(rng.choice([-1, 1])))
                xs.append(x)
                if x >= 15 or x == 0:
                    break
            trajs.append(np.asarray(xs, dtype=float).reshape(-1, 1))
        return trajs

    @pytest.mark.parametrize("membership_k", [1, 2])
    def test_swapping_source_and_target_gives_complementary_committors(self, membership_k):
        from trails_md.msm.committor import TabularCommittor

        trajs = self._walks_stopped_at_15()

        def fit(src, tgt):
            tc = TabularCommittor(
                lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=0,
                membership_k=membership_k,
            )
            return tc.fit(trajs, source=src, target=tgt)

        fwd = fit(SOURCE_BOX, TARGET_BOX)
        rev = fit(TARGET_BOX, SOURCE_BOX)
        # Site 15 is only ever a landing frame (segments stop there): undetermined.
        assert not fwd.solved[15] and np.isnan(fwd.q[15])
        both = fwd.solved & rev.solved
        assert both[1:15].all()
        np.testing.assert_allclose(fwd.q[both] + rev.q[both], 1.0, atol=1e-9)
        # The cells next to the unresolved one report their leakage.
        assert fwd.leak_fraction[14] > 0.1
        assert fwd.leak_fraction[5] == 0.0

    def test_unresolved_cells_do_not_pull_q_towards_the_source(self):
        """Only A is ever reached, through resolved cells; q(target) must be
        0 for the right reason and q' must be exactly 1, not diluted by leaks."""
        from trails_md.msm.committor import TabularCommittor

        trajs = self._walks_stopped_at_15()
        tc = TabularCommittor(
            lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=0, membership_k=1
        )
        rev = tc.fit(trajs, source=TARGET_BOX, target=SOURCE_BOX)
        assert np.allclose(rev.q[1:15], 1.0)


class TestSpawnerSweepFixes:
    def test_empty_trajectories_fall_back_to_exploration(self):
        """The first spawn (from a possibly steered initial trajectory) has no
        unbiased dynamics: it must not estimate from nothing, nor pick basin frames."""
        spawner = _spawner()
        spawner.cv_trajectories = []
        points = np.arange(21, dtype=float).reshape(-1, 1)
        picks = spawner.sample(points, top_n=30, history=None)
        assert len(picks) == 30
        assert all(1 <= points[i, 0] <= 19 for i in picks)
        assert spawner.last_result is None

    def test_transition_halflife_decays_the_front_term(self):
        spawner = _spawner(committor_transition_halflife=2.0)
        spawner._n_calls = 1
        assert spawner._transition_weight() == pytest.approx(1.0)
        spawner._n_calls = 3
        assert spawner._transition_weight() == pytest.approx(0.5)
        assert _spawner()._transition_weight() == 1.0  # default: no decay

    def test_centres_refit_when_history_window_turns_over(self):
        """With a history window the pooled frame count plateaus, so the
        'data doubled' rule alone froze the centres on the first window."""
        trajs = random_walk_trajectories(n_trajs=10, n_steps=30, seed=1)
        points = np.vstack(trajs)

        def run(window):
            spawner = _spawner(committor_cells=6, history_window=window)
            spawner.cv_trajectories = trajs
            fits = []
            for _ in range(6):
                spawner.sample(points, top_n=2, history=None)
                fits.append(spawner._calls_at_fit)
            return fits

        assert run(None) == [1, 1, 1, 1, 1, 1]  # unchanged: refit on doubling only
        assert run(2) == [1, 1, 3, 3, 5, 5]

    def test_initial_trajectory_is_not_counted_as_dynamics(self):
        import types

        core_mod = pytest.importorskip("trails_md.core")
        steered = np.arange(8, dtype=float).reshape(-1, 1)
        history = {
            -1: {"projection": steered, "spawning_scheme": "initial",
                 "frames": TestCoreCommittorWiring._records(-1, 1, 8)},
        }
        dummy = types.SimpleNamespace(history=history)
        dummy._history_window = lambda: None
        dummy._segment_projection_by_walker = types.MethodType(
            core_mod.TrailsMDCore._segment_projection_by_walker, dummy
        )
        current = np.arange(100, 104, dtype=float).reshape(-1, 1)
        trajs = core_mod.TrailsMDCore._committor_trajectories(
            dummy, current, TestCoreCommittorWiring._records(0, 1, 4)
        )
        assert len(trajs) == 1 and trajs[0][0, 0] == 100.0


class TestCommittorConfigSweep:
    def test_overlapping_boxes_rejected(self):
        with pytest.raises(Exception, match="overlap"):
            _base_config(
                committor_source=[[0.0, 2.0], [0.0, 2.0]],
                committor_target=[[1.0, 3.0], [1.0, 3.0]],
            )

    def test_lag_must_fit_in_a_segment(self):
        kw = dict(
            committor_source=[[-3.0, -2.0], [-3.0, -2.0]],
            committor_target=[[2.0, 3.0], [2.0, 3.0]],
        )
        _base_config(step=1000, stride=100, committor_lag=9, **kw)
        with pytest.raises(Exception, match="frames per segment"):
            _base_config(step=1000, stride=100, committor_lag=10, **kw)
        # first_exit counting does not use the lag, so the check must not fire
        _base_config(step=1000, stride=100, committor_lag=10, committor_counting="first_exit", **kw)

    def test_boxes_disjoint_in_one_dimension_are_accepted(self):
        _base_config(
            committor_source=[[0.0, 1.0], [0.0, 2.0]],
            committor_target=[[2.0, 3.0], [0.0, 2.0]],
        )

    def test_learned_cv_space_rejected(self):
        from trails_md.config import TrailsMDConfig

        with pytest.raises(Exception, match="space_mode: fixed"):
            TrailsMDConfig(
                system={"conf_file": "s.pdb", "top_file": "s.pdb"},
                engine={"md_engine": "openmm"},
                spawning=dict(
                    spawn_scheme="committor", walker=4, step=1000, stride=100,
                    committor_source=[[-3.0, -2.0], [-3.0, -2.0]],
                    committor_target=[[2.0, 3.0], [2.0, 3.0]],
                ),
                space_mode="tica",
                n_bins=[30, 30],
                min_values=[-3.14, -3.14],
                max_values=[3.14, 3.14],
            )

    def test_new_knobs_default_to_unchanged_behaviour(self):
        config = _base_config(
            committor_source=[[-3.0, -2.0], [-3.0, -2.0]],
            committor_target=[[2.0, 3.0], [2.0, 3.0]],
        )
        assert config.spawning.committor_membership_k == 1
        assert config.spawning.committor_transition_halflife is None


class TestSoftSparseGuards:
    """Soft memberships must not claim confident answers from sparse data."""

    A, B = [[-1.6, -1.0]], [[1.0, 1.6]]

    def test_default_is_hard(self):
        from trails_md.msm.committor import TabularCommittor

        assert TabularCommittor().membership_k == 1
        assert TabularCommittor(membership_k=None).membership_k == 1

    def test_soft_cells_below_min_effective_count_are_unsolvable(self):
        from trails_md.msm.committor import TabularCommittor

        centers = np.array([-0.8, -0.4, 0.0, 0.4, 0.8]).reshape(-1, 1)
        # A handful of short segments: far too little mass per cell.
        trajs = [np.array([[-0.2], [0.2], [1.2]]), np.array([[0.1], [-0.5], [-1.2]])]
        r = TabularCommittor(
            lag=1, cluster_centers=centers, membership_k=2, posterior_samples=0,
            min_effective_count=5.0,
        ).fit(trajs, source=self.A, target=self.B)
        assert np.isnan(r.q).all()
        r0 = TabularCommittor(
            lag=1, cluster_centers=centers, membership_k=2, posterior_samples=0,
            min_effective_count=0.0,
        ).fit(trajs, source=self.A, target=self.B)
        assert np.isfinite(r0.q).any()

    def test_solvable_is_consistent_with_kept_windows(self):
        from trails_md.msm.committor import TabularCommittor

        data = _stopped_at_first_hit(
            _double_well_segments(n_walkers=40), self.A, self.B
        )
        tc = TabularCommittor(
            lag=1, cluster_centers=np.linspace(-0.9, 0.9, 12).reshape(-1, 1),
            membership_k=3, posterior_samples=0, min_effective_count=3.0,
        )
        tc.fit(data, source=self.A, target=self.B)
        trans = tc._soft_transitions(data, self.A, self.B)
        keep, solvable = tc._soft_resolved(trans)
        # Fixed point: no kept window touches an unsolvable cell.
        assert not ((~solvable[trans["si"]]) & (trans["sw"] > 0))[keep].any()
        assert not (
            ((~solvable[trans["li"]]) & (trans["lw"] > 0)).any(axis=1)
            & (trans["out"] < 0) & keep
        ).any()

    def test_one_sided_soft_cell_has_nonzero_spread_with_prior(self):
        from trails_md.msm.committor import TabularCommittor

        centers = np.array([[-0.5], [0.5]])
        # Every walker from the right cell goes straight to B, many times.
        trajs = [np.array([[0.5], [1.2]]) for _ in range(30)]
        trajs += [np.array([[-0.5], [0.5], [1.2]]) for _ in range(30)]
        kw = dict(lag=1, cluster_centers=centers, membership_k=2,
                  posterior_samples=60, seed=0)
        with_prior = TabularCommittor(prior_counts=0.5, **kw).fit(
            trajs, source=self.A, target=self.B)
        no_prior = TabularCommittor(prior_counts=0.0, **kw).fit(
            trajs, source=self.A, target=self.B)
        i = int(np.argmax(with_prior.centers[:, 0]))
        assert with_prior.q_var[i] > 0
        assert with_prior.q_var[i] > no_prior.q_var[i]


class TestCommittorSpawnerState:
    def test_call_counter_survives_state_round_trip(self):
        from trails_md.spawners.committor import CommittorSpawner

        kw = dict(committor_source=[[-2.0, -1.0]], committor_target=[[1.0, 2.0]],
                  committor_transition_halflife=4.0, seed=0)
        sp = CommittorSpawner(**kw)
        sp._n_calls, sp._calls_at_fit = 7, 5
        other = CommittorSpawner(**kw)
        other.load_state_dict(sp.state_dict())
        assert (other._n_calls, other._calls_at_fit) == (7, 5)
        assert other._transition_weight() == pytest.approx(sp._transition_weight())
        other.load_state_dict({})  # old checkpoint without the keys: no crash
