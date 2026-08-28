"""Tests for the toy 2-D landscapes, Langevin propagator, and exact reference
committor used to validate the tabular committor estimator (SBAM Phase 1).
"""

from __future__ import annotations

import numpy as np


class TestMullerBrown:
    def test_energy_at_global_minimum(self):
        from trails_md.toy.potentials import MullerBrown

        pot = MullerBrown()  # energy_scale=0.1 default
        # Global minimum of the raw MB surface is -146.6995 at (-0.5582, 1.4417).
        e = pot.energy(np.array([[-0.558224, 1.441726]]))
        assert e.shape == (1,)
        assert abs(e[0] - (-14.66995)) < 1e-3

    def test_analytic_gradient_matches_numerical(self):
        from trails_md.toy.potentials import MullerBrown

        pot = MullerBrown()
        rng = np.random.default_rng(0)
        pts = rng.uniform([-1.5, -0.5], [1.2, 2.0], size=(50, 2))
        h = 1e-6
        for d in range(2):
            plus, minus = pts.copy(), pts.copy()
            plus[:, d] += h
            minus[:, d] -= h
            numeric = (pot.energy(plus) - pot.energy(minus)) / (2 * h)
            np.testing.assert_allclose(pot.gradient(pts)[:, d], numeric, atol=1e-4)

    def test_gradient_vanishes_at_minima(self):
        from trails_md.toy.potentials import MullerBrown

        pot = MullerBrown()
        for name in ("A", "B"):
            g = pot.gradient(pot.minima[name].reshape(1, 2))
            assert np.linalg.norm(g) < 0.05, f"gradient at minimum {name}: {g}"


class TestWolfeQuapp:
    def test_energy_matches_standard_form(self):
        from trails_md.toy.potentials import WolfeQuapp

        pot = WolfeQuapp()
        x, y = 0.7, -1.1
        expected = x**4 + y**4 - 2 * x**2 - 4 * y**2 + x * y + 0.3 * x + 0.1 * y
        assert abs(pot.energy(np.array([[x, y]]))[0] - expected) < 1e-12

    def test_analytic_gradient_matches_numerical(self):
        from trails_md.toy.potentials import WolfeQuapp

        pot = WolfeQuapp()
        rng = np.random.default_rng(1)
        pts = rng.uniform(-2.0, 2.0, size=(50, 2))
        h = 1e-6
        for d in range(2):
            plus, minus = pts.copy(), pts.copy()
            plus[:, d] += h
            minus[:, d] -= h
            numeric = (pot.energy(plus) - pot.energy(minus)) / (2 * h)
            np.testing.assert_allclose(pot.gradient(pts)[:, d], numeric, atol=1e-4)

    def test_two_minima_on_opposite_sides(self):
        from trails_md.toy.potentials import WolfeQuapp

        pot = WolfeQuapp()
        a, b = pot.minima["A"], pot.minima["B"]
        assert np.linalg.norm(pot.gradient(a.reshape(1, 2))) < 0.01
        assert np.linalg.norm(pot.gradient(b.reshape(1, 2))) < 0.01
        assert a[1] * b[1] < 0  # the two wells sit at opposite y


class TestLangevin:
    def test_deterministic_drift_descends_gradient(self):
        from trails_md.toy.langevin import OverdampedLangevin
        from trails_md.toy.potentials import WolfeQuapp

        dyn = OverdampedLangevin(WolfeQuapp(), dt=0.002, kT=0.0)  # noise off
        start = np.array([-1.0, 1.0])
        traj = dyn.run(start, n_steps=2000, seed=0)
        assert traj.shape == (2001, 2)
        # Pure gradient descent from (-1, 1) lands in well A.
        np.testing.assert_allclose(traj[-1], WolfeQuapp.minima["A"], atol=1e-2)

    def test_boltzmann_sampling_in_harmonic_well(self):
        """On V = 0.5 k |z|^2 the stationary variance is kT/k per coordinate --
        the propagator's noise amplitude and drift must agree on units."""
        from trails_md.toy.langevin import OverdampedLangevin

        class Harmonic:
            k = 4.0

            def gradient(self, xy):
                return self.k * np.atleast_2d(xy)

        kT = 0.7
        dyn = OverdampedLangevin(Harmonic(), dt=0.001, kT=kT)
        traj = dyn.run(np.zeros(2), n_steps=200_000, seed=3)
        var = traj[1000:].var(axis=0)
        np.testing.assert_allclose(var, kT / Harmonic.k, rtol=0.08)

    def test_batch_run_shape_and_reproducibility(self):
        from trails_md.toy.langevin import OverdampedLangevin
        from trails_md.toy.potentials import WolfeQuapp

        dyn = OverdampedLangevin(WolfeQuapp(), dt=0.002, kT=1.0)
        starts = np.array([[-1.0, 1.0], [0.5, -0.5], [1.0, 1.0]])
        b1 = dyn.run_batch(starts, n_steps=50, seed=5)
        b2 = dyn.run_batch(starts, n_steps=50, seed=5)
        assert b1.shape == (51, 3, 2)
        np.testing.assert_array_equal(b1, b2)

    def test_batch_matches_serial_without_noise(self):
        from trails_md.toy.langevin import OverdampedLangevin
        from trails_md.toy.potentials import WolfeQuapp

        dyn = OverdampedLangevin(WolfeQuapp(), dt=0.002, kT=0.0)
        starts = np.array([[-1.0, 1.0], [0.8, -0.2]])
        batch = dyn.run_batch(starts, n_steps=300, seed=0)
        for w, s in enumerate(starts):
            serial = dyn.run(s, n_steps=300, seed=0)
            np.testing.assert_allclose(batch[:, w], serial, atol=1e-12)

    def test_seeded_runs_reproduce(self):
        from trails_md.toy.langevin import OverdampedLangevin
        from trails_md.toy.potentials import MullerBrown

        dyn = OverdampedLangevin(MullerBrown(), dt=1e-4, kT=1.0)
        t1 = dyn.run(MullerBrown.minima["A"], n_steps=100, seed=11)
        t2 = dyn.run(MullerBrown.minima["A"], n_steps=100, seed=11)
        np.testing.assert_array_equal(t1, t2)


class TestReferenceCommittor:
    def test_flat_potential_committor_is_linear(self):
        """Free diffusion between two absorbing walls: q(x) is linear in x --
        the discretized generator must reproduce it."""
        from trails_md.toy.reference import grid_committor

        class Flat:
            def energy(self, xy):
                return np.zeros(len(np.atleast_2d(xy)))

        q, (xs, ys) = grid_committor(
            Flat(),
            bounds=[[0.0, 1.0], [0.0, 1.0]],
            n_grid=41,
            kT=1.0,
            source=[[0.0, 0.025], [0.0, 1.0]],  # left wall
            target=[[0.975, 1.0], [0.0, 1.0]],  # right wall
        )
        assert q.shape == (41, 41)
        mid = q[:, 20]  # committor along x at fixed y
        # Absorption happens at the box edges (x=0.025 and x=0.975), so the
        # exact committor ramps linearly between those, clipped inside the boxes.
        expected = np.clip((xs - 0.025) / (0.975 - 0.025), 0.0, 1.0)
        np.testing.assert_allclose(mid, expected, atol=0.02)

    def test_boundary_conditions_on_wolfe_quapp(self):
        from trails_md.toy.potentials import WolfeQuapp
        from trails_md.toy.reference import grid_committor

        pot = WolfeQuapp()
        a, b = pot.minima["A"], pot.minima["B"]
        source = [[a[0] - 0.3, a[0] + 0.3], [a[1] - 0.3, a[1] + 0.3]]
        target = [[b[0] - 0.3, b[0] + 0.3], [b[1] - 0.3, b[1] + 0.3]]
        q, (xs, ys) = grid_committor(
            pot, bounds=[[-2.2, 2.2], [-2.2, 2.2]], n_grid=81, kT=1.0,
            source=source, target=target,
        )
        ia = (np.abs(xs - a[0]).argmin(), np.abs(ys - a[1]).argmin())
        ib = (np.abs(xs - b[0]).argmin(), np.abs(ys - b[1]).argmin())
        assert q[ia] == 0.0
        assert q[ib] == 1.0
        interior = np.isfinite(q)
        assert (q[interior] >= 0).all() and (q[interior] <= 1).all()
        # Deep inside either well but outside the box, q hugs the boundary value.
        near_a = (np.abs(xs - (a[0] - 0.4)).argmin(), np.abs(ys - a[1]).argmin())
        assert q[near_a] < 0.05


    def test_survives_extreme_potential_walls(self):
        """A domain that includes steep repulsive walls (Muller-Brown far off
        the channel) must not overflow exp() into a singular system."""
        import warnings

        from trails_md.toy.potentials import MullerBrown
        from trails_md.toy.reference import grid_committor

        A, B = MullerBrown.minima["A"], MullerBrown.minima["B"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # overflow / singular warnings fail
            q, _ = grid_committor(
                MullerBrown(), bounds=[[-2.4, 1.8], [-1.2, 2.8]], n_grid=61,
                kT=2.0,
                source=[[A[0] - 0.25, A[0] + 0.25], [A[1] - 0.25, A[1] + 0.25]],
                target=[[B[0] - 0.2, B[0] + 0.2], [B[1] - 0.2, B[1] + 0.2]],
            )
        assert np.isfinite(q).all()
        assert (q >= 0).all() and (q <= 1).all()


WQ_SOURCE = [[-1.55, -0.8], [1.1, 1.85]]   # box around well A (-1.17, 1.48)
WQ_TARGET = [[0.75, 1.5], [-1.86, -1.1]]   # box around well B (1.12, -1.49)


class TestCommittorCampaign:
    def test_campaign_contract_and_reproducibility(self):
        from trails_md.toy.campaign import run_committor_campaign
        from trails_md.toy.potentials import WolfeQuapp

        kwargs = dict(
            potential=WolfeQuapp(),
            source=WQ_SOURCE,
            target=WQ_TARGET,
            n_walkers=4,
            segment_steps=100,
            stride=5,
            n_iterations=3,
            dt=0.002,
            kT=1.0,
            seed=42,
            stop_on_hit=False,
            committor_cells=25,
        )
        r1 = run_committor_campaign(**kwargs)
        r2 = run_committor_campaign(**kwargs)

        assert len(r1.segments) == 4 * 3
        assert len(r1.parents) == len(r1.segments)
        assert all(p is None for p in r1.parents[:4])  # iteration-0 walkers
        assert all(p is not None for p in r1.parents[4:])
        assert r1.total_steps == 4 * 3 * 100
        for s1, s2 in zip(r1.segments, r2.segments, strict=False):
            np.testing.assert_array_equal(s1, s2)

    def test_first_hit_reconstructs_connected_path(self):
        from trails_md.toy.campaign import lineage_path, run_committor_campaign
        from trails_md.toy.potentials import WolfeQuapp

        # Hot enough that B is reached quickly.
        result = run_committor_campaign(
            potential=WolfeQuapp(),
            source=WQ_SOURCE,
            target=WQ_TARGET,
            n_walkers=8,
            segment_steps=150,
            stride=5,
            n_iterations=60,
            dt=0.004,
            kT=1.6,
            seed=3,
            stop_on_hit=True,
            committor_cells=40,
        )
        assert result.first_hit is not None
        path = lineage_path(result, result.first_hit)
        # The connected path must begin at an iteration-0 start (inside the
        # source basin) and end at the frame that entered the target box.
        assert path.shape[1] == 2
        sx, sy = path[0]
        assert WQ_SOURCE[0][0] <= sx <= WQ_SOURCE[0][1]
        assert WQ_SOURCE[1][0] <= sy <= WQ_SOURCE[1][1]
        ex, ey = path[-1]
        assert WQ_TARGET[0][0] <= ex <= WQ_TARGET[0][1]
        assert WQ_TARGET[1][0] <= ey <= WQ_TARGET[1][1]
        assert result.first_hit.total_steps <= result.total_steps


class TestPhase1ValidationGates:
    """SBAM Phase 1 acceptance gates: the tabular committor fitted from a real
    adaptive campaign's data must match the grid-exact committor on the
    well-sampled cells (>= 20 transitions): median |dq| < 0.05 and 90th
    percentile < 0.1. The per-cell MAX is deliberately NOT gated: one or two
    cells always straddle the steep committor front, where the cell-constant
    approximation carries an irreducible O(cell * |grad q|) bias (SBAM
    section 40.4) whose size depends on tessellation luck -- observed max is
    ~0.08-0.14 across policy variants while median/p90 stay at 0.01-0.05.
    Front refinement (Phase 2) is the cure, not more counts (the worst cell
    here has >100 counts and posterior std ~0.03). A regression in the
    estimator, spawner, or dynamics shows up as a gate failure."""

    def _gate(self, potential, source, target, campaign_kwargs, ref_bounds, kT):
        from scipy.interpolate import RegularGridInterpolator

        from trails_md.msm.committor import TabularCommittor
        from trails_md.toy.campaign import run_committor_campaign
        from trails_md.toy.reference import grid_committor

        result = run_committor_campaign(
            potential=potential, source=source, target=target,
            stop_on_hit=False, **campaign_kwargs,
        )
        qref, (xs, ys) = grid_committor(
            potential, bounds=ref_bounds, n_grid=141, kT=kT,
            source=source, target=target,
        )
        interp = RegularGridInterpolator(
            (xs, ys), qref, bounds_error=False, fill_value=np.nan
        )
        tc = TabularCommittor(n_cells=120, lag=4, posterior_samples=0, seed=0)
        fit = tc.fit(result.segments, source=source, target=target)
        counts, _ = tc.count_transitions(result.segments, source, target)
        good = np.isfinite(fit.q) & (counts.sum(axis=1) >= 20)
        assert good.sum() >= 50, "campaign covered too few cells to validate"
        ref = interp(fit.centers[good])
        ok = np.isfinite(ref)
        dq = np.abs(fit.q[good][ok] - ref[ok])
        assert np.median(dq) < 0.05, f"median |dq| = {np.median(dq):.3f}"
        assert np.percentile(dq, 90) < 0.1, f"p90 |dq| = {np.percentile(dq, 90):.3f}"

    def test_wolfe_quapp_gate(self):
        from trails_md.toy.potentials import WolfeQuapp

        self._gate(
            WolfeQuapp(), WQ_SOURCE, WQ_TARGET,
            dict(n_walkers=12, segment_steps=250, stride=5, n_iterations=60,
                 dt=0.002, kT=1.0, seed=1, committor_cells=80),
            ref_bounds=[[-2.2, 2.2], [-2.2, 2.2]], kT=1.0,
        )

    def test_muller_brown_gate(self):
        from trails_md.toy.potentials import MullerBrown

        A, B = MullerBrown.minima["A"], MullerBrown.minima["B"]
        self._gate(
            MullerBrown(),
            [[A[0] - 0.25, A[0] + 0.25], [A[1] - 0.25, A[1] + 0.25]],
            [[B[0] - 0.2, B[0] + 0.2], [B[1] - 0.2, B[1] + 0.2]],
            dict(n_walkers=12, segment_steps=400, stride=5, n_iterations=60,
                 dt=0.001, kT=2.0, seed=1, committor_cells=80),
            ref_bounds=[[-2.6, 1.9], [-1.4, 3.0]], kT=2.0,
        )


class TestAllHits:
    def test_every_arrival_recorded_for_diversity_analysis(self):
        from trails_md.toy.campaign import run_committor_campaign
        from trails_md.toy.potentials import WolfeQuapp

        result = run_committor_campaign(
            potential=WolfeQuapp(), source=WQ_SOURCE, target=WQ_TARGET,
            n_walkers=8, segment_steps=150, stride=5, n_iterations=40,
            dt=0.004, kT=1.6, seed=3, stop_on_hit=False, committor_cells=40,
        )
        assert len(result.hits) >= 2  # hot run keeps arriving after the first
        assert result.hits[0] == result.first_hit
        steps = [h.total_steps for h in result.hits]
        assert steps == sorted(steps)
        segs = [h.segment for h in result.hits]
        assert len(set(segs)) == len(segs)  # at most one hit per segment


class TestEntropicCorridor:
    def test_flat_inside_channel_and_pockets(self):
        from trails_md.toy.potentials import EntropicCorridor

        pot = EntropicCorridor()
        inside = np.array([
            [0.5, 0.0], [3.0, 0.2], [5.9, -0.1],  # channel
            [3.0, 1.0],  # upper pocket interior
            [4.5, -1.0],  # lower pocket interior
        ])
        np.testing.assert_allclose(pot.energy(inside), 0.0, atol=1e-12)

    def test_walls_rise_outside(self):
        from trails_md.toy.potentials import EntropicCorridor

        pot = EntropicCorridor()
        outside = np.array([[0.5, 1.0], [3.0, 2.6], [5.7, -0.7], [-1.0, 0.0]])
        assert (pot.energy(outside) > 0.5).all()

    def test_gradient_restores_into_the_region(self):
        from trails_md.toy.langevin import OverdampedLangevin
        from trails_md.toy.potentials import EntropicCorridor

        pot = EntropicCorridor()
        dyn = OverdampedLangevin(pot, dt=0.002, kT=0.0)  # pure descent
        end = dyn.run(np.array([2.0, 1.8]), n_steps=3000, seed=0)[-1]
        assert pot.energy(end.reshape(1, 2))[0] < 1e-3


class TestDeadEndWells:
    def test_three_minima_and_trap_depth(self):
        from trails_md.toy.potentials import DeadEndWells

        pot = DeadEndWells()
        a, b, d = pot.minima["A"], pot.minima["B"], pot.minima["D"]
        for m in (a, b, d):
            assert np.linalg.norm(pot.gradient(m.reshape(1, 2))) < 0.2
        # The dead end is much deeper than the reactive wells.
        assert pot.energy(d.reshape(1, 2))[0] < pot.energy(a.reshape(1, 2))[0] - 3.0

    def test_analytic_gradient_matches_numerical(self):
        from trails_md.toy.potentials import DeadEndWells

        pot = DeadEndWells()
        rng = np.random.default_rng(2)
        pts = rng.uniform(-2.8, 2.8, size=(60, 2))
        h = 1e-6
        for dim in range(2):
            plus, minus = pts.copy(), pts.copy()
            plus[:, dim] += h
            minus[:, dim] -= h
            numeric = (pot.energy(plus) - pot.energy(minus)) / (2 * h)
            np.testing.assert_allclose(pot.gradient(pts)[:, dim], numeric, atol=1e-4)

    def test_trap_confines_at_kT_1(self):
        """A walker started in D must still be in D after a full segment --
        the whole point of the trap (escape barrier ~10 kT)."""
        from trails_md.toy.langevin import OverdampedLangevin
        from trails_md.toy.potentials import DeadEndWells

        pot = DeadEndWells()
        dyn = OverdampedLangevin(pot, dt=0.002, kT=1.0)
        d = pot.minima["D"]
        for seed in range(5):
            end = dyn.run(d, n_steps=2000, seed=seed)[-1]
            assert np.linalg.norm(end - d) < 0.6, f"escaped the trap (seed {seed})"


CORRIDOR_SOURCE = [[0.0, 0.7], [-0.45, 0.45]]
CORRIDOR_TARGET = [[5.3, 6.0], [-0.45, 0.45]]
DEADEND_SOURCE = [[-2.5, -1.45], [-0.5, 0.5]]
DEADEND_TARGET = [[1.45, 2.5], [-0.5, 0.5]]


class TestGeometrySignals:
    """Mechanism checks for the geometry-derived spawn signals on realistic
    campaign dynamics.

    Outcome of the mechanism study (recorded here so the reasoning is not
    lost): the displacement-covariance ANISOTROPY does NOT discriminate
    channel from pocket cells at k-means resolution -- their distributions
    fully overlap (channel 1.1-1.9, pocket 1.0-1.8 across lags 2-24) because
    pocket cells near walls and necks are anisotropic too. That term is
    therefore experimental and defaults off. The ESCAPE FRACTION, by
    contrast, separates a dead-end trap from the reactive path by ~25x and is
    what the trap penalty consumes."""

    def test_dead_end_core_has_near_zero_escape_fraction(self):
        from trails_md.msm.committor import TabularCommittor
        from trails_md.toy.campaign import run_committor_campaign
        from trails_md.toy.potentials import DeadEndWells

        res = run_committor_campaign(
            potential=DeadEndWells(), source=DEADEND_SOURCE,
            target=DEADEND_TARGET, n_walkers=10, segment_steps=300, stride=5,
            n_iterations=25, dt=0.002, kT=1.0, seed=0, stop_on_hit=False,
            committor_cells=50,
        )
        tc = TabularCommittor(n_cells=50, lag=2, posterior_samples=0, seed=0)
        result = tc.fit(res.segments, source=DEADEND_SOURCE, target=DEADEND_TARGET)
        centers = tc.centers
        esc = result.escape_fraction
        core = int(np.argmin(((centers - [0.0, -0.9]) ** 2).sum(axis=1)))
        path = (np.abs(centers[:, 1]) < 0.4) & np.isfinite(esc)
        assert path.sum() >= 5
        assert esc[core] < 0.2 * np.median(esc[path]), (
            f"trap core escape {esc[core]:.3f} vs path median "
            f"{np.median(esc[path]):.3f}"
        )
