"""Tests for the tabular (Phase 0) committor estimator and spawner.

Validation strategy per SBAM section 40: the tabular committor on a discretized
space must reproduce analytically known committors before any adaptive machinery
is trusted. The symmetric random walk is the canonical exact case: absorbing at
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
        count as absorbed at B, not as an interior transition to its endpoint
        (SBAM section 6: inspecting only the endpoint is not sufficient)."""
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


class TestLocalMoments:
    """Per-cell local dynamics moments (SBAM section 14, moment form only):
    drift b_h = mean displacement over the lag, Sigma_h = displacement
    covariance -- computed from the SAME stored trajectories as the counts,
    with no perturbation primitive."""

    def test_drift_points_down_the_gradient_in_a_harmonic_well(self):
        from trails_md.msm.committor import TabularCommittor

        # Overdamped harmonic well centred at 10: x_{t+1} = x_t - k(x_t-10) + noise
        rng = np.random.default_rng(0)
        trajs = []
        for _ in range(80):
            x = rng.uniform(4.0, 16.0)
            xs = [x]
            for _ in range(60):
                x = x - 0.2 * (x - 10.0) + 0.4 * rng.standard_normal()
                xs.append(x)
            trajs.append(np.asarray(xs).reshape(-1, 1))

        tc = TabularCommittor(lag=1, cluster_centers=LATTICE_CENTERS, posterior_samples=0)
        tc.fit(trajs, source=SOURCE_BOX, target=TARGET_BOX)
        moments = tc.local_moments(trajs)

        assert moments.drift.shape == (21, 1)
        assert moments.covariance.shape == (21, 1, 1)
        # Left of the well centre the drift is positive, right of it negative.
        assert moments.drift[6, 0] > 0.1
        assert moments.drift[14, 0] < -0.1
        # Near the centre it vanishes.
        assert abs(moments.drift[10, 0]) < 0.1
        # Mobility is finite and positive where sampled.
        assert moments.mobility[10] > 0.1
        assert np.isnan(moments.drift[0, 0])  # never started in the source cell

    def test_anisotropy_detects_a_corridor(self):
        from trails_md.msm.committor import TabularCommittor

        rng = np.random.default_rng(1)
        # 2-D: cell around (0,0). Corridor data moves freely in x, pinned in y;
        # blob data moves isotropically.
        def make(sig_x, sig_y):
            trajs = []
            for _ in range(40):
                p = np.zeros(2)
                ps = [p.copy()]
                for _ in range(30):
                    p = p + [sig_x * rng.standard_normal(), sig_y * rng.standard_normal()]
                    p[1] *= 0.5  # pin y
                    ps.append(p.copy())
                trajs.append(np.asarray(ps))
            return trajs

        centers = np.zeros((1, 2))
        tc = TabularCommittor(lag=1, cluster_centers=centers, posterior_samples=0)
        corridor = tc.local_moments(make(0.5, 0.05))
        blob = tc.local_moments(make(0.3, 0.3))
        assert corridor.anisotropy[0] > 3.0
        assert blob.anisotropy[0] < 2.0


def _wiggle_traj(center, amplitude, n, rng, dim=1):
    """A trajectory that wiggles around `center` and never reaches a boundary."""
    return np.asarray(center, dtype=float) + amplitude * rng.standard_normal((n, dim))


class TestEscapeFraction:
    def test_dwelling_cell_low_escape_mobile_cell_high(self):
        """escape_fraction[i] = probability a lag-step leaves cell i -- the
        direct confinement statistic (mobility conflates drift variance)."""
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


class TestGeometryInSpawnScore:
    def test_low_mobility_cell_scores_below_mobile_cell(self):
        """Two equally-visited, equally-unknown cells: the one whose local
        dynamics barely move should attract fewer restarts -- its frames are
        redundant (SBAM section 33 trap logic, moment form)."""
        rng = np.random.default_rng(0)
        trapped = [_wiggle_traj([5.0], 0.02, 30, rng) for _ in range(6)]
        mobile = [_wiggle_traj([15.0], 0.45, 30, rng) for _ in range(6)]
        trajs = trapped + mobile
        points = np.vstack(trajs)

        def scores(trap):
            s = _spawner(committor_trap_penalty=trap, committor_w_geometry=0.0)
            s.cluster_centers = LATTICE_CENTERS  # pin cells to lattice sites
            s.cv_trajectories = trajs
            s.sample(points, top_n=4, history=None)
            return s.last_scores

        on = scores(0.8)
        off = scores(0.0)
        assert on[15] > on[5] * 1.2
        # Without the penalty the two cells differ only by slight visit spill.
        assert off[15] < off[5] * 1.05 and off[5] < off[15] * 1.05

    def test_corridor_cell_outscores_blob_cell_when_committor_is_silent(self):
        """Among undetermined-q cells with equal mobility, anisotropic local
        dynamics (a corridor) should attract exploration over isotropic ones."""
        from trails_md.spawners.committor import CommittorSpawner

        rng = np.random.default_rng(1)

        def make(center, sx, sy, n_trajs=6):
            return [
                np.asarray(center) + np.column_stack(
                    [sx * rng.standard_normal(25), sy * rng.standard_normal(25)]
                )
                for _ in range(n_trajs)
            ]

        # Equal total mobility sqrt(sx^2+sy^2) ~ 0.5 for both cells.
        corridor = make([0.0, 0.0], 0.4999, 0.01)
        blob = make([3.0, 0.0], 0.3536, 0.3536)
        trajs = corridor + blob
        points = np.vstack(trajs)
        centers = np.array([[0.0, 0.0], [3.0, 0.0]])
        boxes = dict(
            committor_source=[[50.0, 51.0], [50.0, 51.0]],
            committor_target=[[-51.0, -50.0], [-51.0, -50.0]],
        )

        def scores(w_geometry):
            s = CommittorSpawner(
                committor_cells=2, committor_lag=1, seed=0,
                committor_w_geometry=w_geometry, committor_trap_penalty=0.0,
                **boxes,
            )
            # Pin the discretization so cell 0 = corridor, cell 1 = blob.
            s.cluster_centers = centers
            s.cv_trajectories = trajs
            s.sample(points, top_n=2, history=None)
            return s.last_scores

    # geometry on: corridor beats blob; off: tie
        on = scores(1.0)
        off = scores(0.0)
        assert on[0] > on[1] + 0.05
        # Off: only slight visit spill between the two cells separates them.
        assert abs(off[0] - off[1]) < 5e-3


class TestPeriodicCVs:
    """Dihedral-like CVs: cell assignment, transition counting, and moments
    must respect periodicity. Without it, two frames either side of the +-pi
    cut are treated as maximally distant -- basins split, spurious teleports."""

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

    def test_moments_wrap_displacements(self):
        from trails_md.msm.committor import TabularCommittor

        # A walker hopping +0.1 rad per frame across the cut: raw displacement
        # would read -2pi + 0.1; wrapped it is +0.1.
        theta = np.arange(3.0, 3.6, 0.1)
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        traj = theta.reshape(-1, 1)
        tc = TabularCommittor(
            lag=1, cluster_centers=self.RING, periodic=[2 * np.pi],
            posterior_samples=0,
        )
        moments = tc.local_moments([traj] * 3)
        finite = np.isfinite(moments.drift[:, 0])
        assert finite.any()
        assert np.all(np.abs(moments.drift[finite, 0] - 0.1) < 1e-6)


class TestFirstExitCounting:
    """counting="first_exit": each frame contributes one transition to the
    first DIFFERENT cell (or boundary) its trajectory subsequently enters --
    the embedded-jump-chain estimator of the parallel design. Lag-free."""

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


class TestFrontierBonus:
    def test_frontier_cells_outscore_interior_cells(self):
        """A frontier cell (solved with an unsolved neighbour, or vice versa)
        should outscore both a deep-interior solved cell and a deep-unknown
        cell, all else equal; with the bonus disabled the ordering vanishes."""
        rng = np.random.default_rng(0)
        # Sites 1..8: random walk absorbed at site 0 (source) -> solved, q=0.
        solved_trajs = []
        for _ in range(60):
            x = float(rng.integers(2, 8))
            xs = [x]
            for _ in range(40):
                x = max(0.0, min(8.0, x + rng.choice([-1.0, 1.0])))
                xs.append(x)
            solved_trajs.append(np.asarray(xs).reshape(-1, 1))
        # Sites 12..18: local wiggles, never exiting -> undetermined q.
        unknown_trajs = [
            _wiggle_traj([c], 0.45, 30, rng) for c in (12.0, 14.0, 16.0, 18.0)
            for _ in range(10)
        ]
        trajs = solved_trajs + unknown_trajs
        points = np.vstack(trajs)

        def scores(w_frontier):
            s = _spawner(
                committor_w_frontier=w_frontier,
                committor_trap_penalty=0.0,
                committor_w_geometry=0.0,
                committor_w_uncertainty=0.0,
                committor_w_novelty=0.0,
            )
            s.cluster_centers = LATTICE_CENTERS
            s.cv_trajectories = trajs
            s.sample(points, top_n=4, history=None)
            return s.last_scores

        on = scores(1.0)
        # Cell 8 is solved with unknown space beyond it; interior cell 4 is
        # surrounded by solved cells; cell 14 is deep in the unknown region.
        assert on[8] > on[4] + 0.5
        assert on[8] > on[14] + 0.5
        off = scores(0.0)
        assert abs(off[8] - off[4]) < 1e-9
