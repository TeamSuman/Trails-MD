"""Toy 2-D landscapes, Langevin propagator, grid-exact reference committor, and
accuracy gates for the tabular committor fitted from an adaptive campaign.
"""

from __future__ import annotations

import numpy as np


class TestMullerBrown:
    def test_energy_at_global_minimum(self):
        from trails_md.committor_toys.potentials import MullerBrown

        e = MullerBrown().energy(np.array([[-0.558224, 1.441726]]))
        assert e.shape == (1,)
        assert abs(e[0] - (-14.66995)) < 1e-3  # raw -146.6995, scaled by 0.1

    def test_analytic_gradient_matches_numerical(self):
        from trails_md.committor_toys.potentials import MullerBrown

        pot = MullerBrown()
        pts = np.random.default_rng(0).uniform([-1.5, -0.5], [1.2, 2.0], size=(50, 2))
        h = 1e-6
        for d in range(2):
            plus, minus = pts.copy(), pts.copy()
            plus[:, d] += h
            minus[:, d] -= h
            numeric = (pot.energy(plus) - pot.energy(minus)) / (2 * h)
            np.testing.assert_allclose(pot.gradient(pts)[:, d], numeric, atol=1e-4)

    def test_gradient_vanishes_at_minima(self):
        from trails_md.committor_toys.potentials import MullerBrown

        pot = MullerBrown()
        for name in ("A", "B"):
            assert np.linalg.norm(pot.gradient(pot.minima[name].reshape(1, 2))) < 0.05


class TestWolfeQuapp:
    def test_energy_matches_standard_form(self):
        from trails_md.committor_toys.potentials import WolfeQuapp

        x, y = 0.7, -1.1
        expected = x**4 + y**4 - 2 * x**2 - 4 * y**2 + x * y + 0.3 * x + 0.1 * y
        assert abs(WolfeQuapp().energy(np.array([[x, y]]))[0] - expected) < 1e-12

    def test_analytic_gradient_matches_numerical(self):
        from trails_md.committor_toys.potentials import WolfeQuapp

        pot = WolfeQuapp()
        pts = np.random.default_rng(1).uniform(-2.0, 2.0, size=(50, 2))
        h = 1e-6
        for d in range(2):
            plus, minus = pts.copy(), pts.copy()
            plus[:, d] += h
            minus[:, d] -= h
            numeric = (pot.energy(plus) - pot.energy(minus)) / (2 * h)
            np.testing.assert_allclose(pot.gradient(pts)[:, d], numeric, atol=1e-4)

    def test_two_minima_on_opposite_sides(self):
        from trails_md.committor_toys.potentials import WolfeQuapp

        pot = WolfeQuapp()
        a, b = pot.minima["A"], pot.minima["B"]
        assert np.linalg.norm(pot.gradient(a.reshape(1, 2))) < 0.01
        assert np.linalg.norm(pot.gradient(b.reshape(1, 2))) < 0.01
        assert a[1] * b[1] < 0


class TestLangevin:
    def test_deterministic_drift_descends_gradient(self):
        from trails_md.committor_toys.langevin import OverdampedLangevin
        from trails_md.committor_toys.potentials import WolfeQuapp

        dyn = OverdampedLangevin(WolfeQuapp(), dt=0.002, kT=0.0)  # noise off
        traj = dyn.run(np.array([-1.0, 1.0]), n_steps=2000, seed=0)
        assert traj.shape == (2001, 2)
        np.testing.assert_allclose(traj[-1], WolfeQuapp.minima["A"], atol=1e-2)

    def test_boltzmann_sampling_in_harmonic_well(self):
        """Stationary variance kT/k per coordinate: noise and drift must agree."""
        from trails_md.committor_toys.langevin import OverdampedLangevin

        class Harmonic:
            def gradient(self, xy):
                return 4.0 * np.atleast_2d(xy)

        dyn = OverdampedLangevin(Harmonic(), dt=0.001, kT=0.7)
        traj = dyn.run(np.zeros(2), n_steps=200_000, seed=3)
        np.testing.assert_allclose(traj[1000:].var(axis=0), 0.7 / 4.0, rtol=0.08)

    def test_batch_is_reproducible_and_matches_serial_without_noise(self):
        from trails_md.committor_toys.langevin import OverdampedLangevin
        from trails_md.committor_toys.potentials import WolfeQuapp

        starts = np.array([[-1.0, 1.0], [0.8, -0.2]])
        noisy = OverdampedLangevin(WolfeQuapp(), dt=0.002, kT=1.0)
        b1 = noisy.run_batch(starts, n_steps=50, seed=5)
        assert b1.shape == (51, 2, 2)
        np.testing.assert_array_equal(b1, noisy.run_batch(starts, n_steps=50, seed=5))

        quiet = OverdampedLangevin(WolfeQuapp(), dt=0.002, kT=0.0)
        batch = quiet.run_batch(starts, n_steps=300, seed=0)
        for w, s in enumerate(starts):
            np.testing.assert_allclose(batch[:, w], quiet.run(s, 300, seed=0), atol=1e-12)


class TestReferenceCommittor:
    def test_flat_potential_committor_is_linear(self):
        from trails_md.committor_toys.reference import grid_committor

        class Flat:
            def energy(self, xy):
                return np.zeros(len(np.atleast_2d(xy)))

        q, (xs, _) = grid_committor(
            Flat(), bounds=[[0.0, 1.0], [0.0, 1.0]], n_grid=41, kT=1.0,
            source=[[0.0, 0.025], [0.0, 1.0]], target=[[0.975, 1.0], [0.0, 1.0]],
        )
        expected = np.clip((xs - 0.025) / (0.975 - 0.025), 0.0, 1.0)
        np.testing.assert_allclose(q[:, 20], expected, atol=0.02)

    def test_boundary_conditions_on_wolfe_quapp(self):
        from trails_md.committor_toys.potentials import WolfeQuapp
        from trails_md.committor_toys.reference import grid_committor

        pot = WolfeQuapp()
        a, b = pot.minima["A"], pot.minima["B"]
        source = [[a[0] - 0.3, a[0] + 0.3], [a[1] - 0.3, a[1] + 0.3]]
        target = [[b[0] - 0.3, b[0] + 0.3], [b[1] - 0.3, b[1] + 0.3]]
        q, (xs, ys) = grid_committor(
            pot, bounds=[[-2.2, 2.2], [-2.2, 2.2]], n_grid=81, kT=1.0,
            source=source, target=target,
        )
        assert q[np.abs(xs - a[0]).argmin(), np.abs(ys - a[1]).argmin()] == 0.0
        assert q[np.abs(xs - b[0]).argmin(), np.abs(ys - b[1]).argmin()] == 1.0
        assert (q >= 0).all() and (q <= 1).all()
        assert q[np.abs(xs - (a[0] - 0.4)).argmin(), np.abs(ys - a[1]).argmin()] < 0.05

    def test_survives_extreme_potential_walls(self):
        import warnings

        from trails_md.committor_toys.potentials import MullerBrown
        from trails_md.committor_toys.reference import grid_committor

        A, B = MullerBrown.minima["A"], MullerBrown.minima["B"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            q, _ = grid_committor(
                MullerBrown(), bounds=[[-2.4, 1.8], [-1.2, 2.8]], n_grid=61, kT=2.0,
                source=[[A[0] - 0.25, A[0] + 0.25], [A[1] - 0.25, A[1] + 0.25]],
                target=[[B[0] - 0.2, B[0] + 0.2], [B[1] - 0.2, B[1] + 0.2]],
            )
        assert np.isfinite(q).all() and (q >= 0).all() and (q <= 1).all()

    def test_non_square_grid_agrees_with_square_grid(self):
        """hx != hy: the hop weights must carry 1/h^2 per axis. The (81, 161)
        grid shares every second-row node with the square 161 x 161 grid, so
        both discretize the same PDE and must agree (without the 1/h^2 factor
        they differ by up to ~0.06)."""
        from trails_md.committor_toys.potentials import WolfeQuapp
        from trails_md.committor_toys.reference import grid_committor

        pot = WolfeQuapp()
        kw = dict(
            bounds=[[-2.2, 2.2], [-2.2, 2.2]], kT=1.0,
            source=[[-1.55, -0.8], [1.1, 1.85]], target=[[0.75, 1.5], [-1.86, -1.1]],
        )
        square, _ = grid_committor(pot, n_grid=161, **kw)
        wide, _ = grid_committor(pot, n_grid=(81, 161), **kw)
        assert wide.shape == (81, 161)
        assert np.abs(wide - square[::2, :]).max() < 0.02


WQ_SOURCE = [[-1.55, -0.8], [1.1, 1.85]]   # box around well A (-1.17, 1.48)
WQ_TARGET = [[0.75, 1.5], [-1.86, -1.1]]   # box around well B (1.12, -1.49)


class TestCommittorCampaign:
    def test_campaign_contract_and_reproducibility(self):
        from trails_md.committor_toys.campaign import run_committor_campaign
        from trails_md.committor_toys.potentials import WolfeQuapp

        kwargs = dict(
            potential=WolfeQuapp(), source=WQ_SOURCE, target=WQ_TARGET,
            n_walkers=4, segment_steps=100, stride=5, n_iterations=3,
            dt=0.002, kT=1.0, seed=42, committor_cells=25,
        )
        r1 = run_committor_campaign(**kwargs)
        r2 = run_committor_campaign(**kwargs)
        assert len(r1.segments) == 4 * 3
        assert r1.total_steps == 4 * 3 * 100
        for s1, s2 in zip(r1.segments, r2.segments, strict=True):
            np.testing.assert_array_equal(s1, s2)


class TestAccuracyGates:
    """The tabular committor fitted from a real adaptive campaign (production
    spawner, Langevin walkers) must match the grid-exact committor on the
    well-sampled cells (>= 20 counted transitions):

    * everywhere: median |dq| < 0.05, 90th percentile < 0.10;
    * in the transition band 0.2 < q_ref < 0.8, where a cell-constant
      discretization is biased if anywhere: |mean signed dq| < 0.05 and
      median |dq| < 0.07. The overall gates are dominated by the many cells
      near 0 or 1 and cannot see a front bias.

    Everything is seeded (campaign, k-means, spawner). The thresholds sit at
    several times the spread seen across seeds and thread counts, so a BLAS or
    OpenMP difference moves the numbers well inside them; they are not
    reproduced exactly. The per-cell max is deliberately not gated.
    """

    def _gate(self, potential, source, target, campaign_kwargs, ref_bounds, kT, min_front):
        from scipy.interpolate import RegularGridInterpolator

        from trails_md.committor_toys.campaign import run_committor_campaign
        from trails_md.committor_toys.reference import grid_committor
        from trails_md.msm.committor import TabularCommittor

        result = run_committor_campaign(
            potential=potential, source=source, target=target, **campaign_kwargs
        )
        qref, (xs, ys) = grid_committor(
            potential, bounds=ref_bounds, n_grid=141, kT=kT, source=source, target=target
        )
        interp = RegularGridInterpolator((xs, ys), qref, bounds_error=False, fill_value=np.nan)
        tc = TabularCommittor(n_cells=120, lag=4, posterior_samples=0, seed=0)
        fit = tc.fit(result.segments, source=source, target=target)
        counts, _ = tc.count_transitions(result.segments, source, target)
        good = np.isfinite(fit.q) & (counts.sum(axis=1) >= 20)
        assert good.sum() >= 50, "campaign covered too few cells to validate"
        ref = interp(fit.centers[good])
        ok = np.isfinite(ref)
        dq = fit.q[good][ok] - ref[ok]
        assert np.median(np.abs(dq)) < 0.05, f"median |dq| = {np.median(np.abs(dq)):.3f}"
        assert np.percentile(np.abs(dq), 90) < 0.1

        front = (ref[ok] > 0.2) & (ref[ok] < 0.8)
        assert front.sum() >= min_front, f"only {front.sum()} well-sampled front cells"
        assert abs(dq[front].mean()) < 0.05, f"front bias {dq[front].mean():+.3f}"
        assert np.median(np.abs(dq[front])) < 0.07

    def test_wolfe_quapp_gate(self):
        from trails_md.committor_toys.potentials import WolfeQuapp

        self._gate(
            WolfeQuapp(), WQ_SOURCE, WQ_TARGET,
            dict(n_walkers=12, segment_steps=250, stride=5, n_iterations=60,
                 dt=0.002, kT=1.0, seed=1, committor_cells=80),
            ref_bounds=[[-2.2, 2.2], [-2.2, 2.2]], kT=1.0, min_front=8,
        )

    def test_muller_brown_gate(self):
        from trails_md.committor_toys.potentials import MullerBrown

        A, B = MullerBrown.minima["A"], MullerBrown.minima["B"]
        self._gate(
            MullerBrown(),
            [[A[0] - 0.25, A[0] + 0.25], [A[1] - 0.25, A[1] + 0.25]],
            [[B[0] - 0.2, B[0] + 0.2], [B[1] - 0.2, B[1] + 0.2]],
            dict(n_walkers=12, segment_steps=400, stride=5, n_iterations=60,
                 dt=0.001, kT=2.0, seed=1, committor_cells=80),
            ref_bounds=[[-2.6, 1.9], [-1.4, 3.0]], kT=2.0, min_front=8,
        )
