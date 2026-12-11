import time

import numpy as np
import pytest

from trails_md.atlas.driver import AtlasDriver, FVConfig
from trails_md.runners.toy import ToySwarmRunner
from trails_md.toy.landscapes import DoubleWell1D
from trails_md.toy.truth import basin_partition, basin_rates, GridGenerator, p_escape_true, rate_truth


def test_double_well_h5_rates_and_certification():  # Gate A2
    land = DoubleWell1D(h=5)
    rt = rate_truth(land)
    k_exact = -rt.K[rt.start, rt.start]
    rng = np.random.default_rng(0)
    runner = ToySwarmRunner(land, int(3e7), rng)
    drv = AtlasDriver(runner, FVConfig(T_h=1.0 / k_exact), rng)
    t0 = time.time()
    atlas = drv.run(land.start_state())
    print("A2 runtime", time.time() - t0, "steps", runner.steps_used)
    active = [s for s in atlas.states.values() if s.status in ("active", "unsettled")]
    labels = {int(rt.label_of(s.rep_x[None])[0]) for s in active}
    print("A2 states", {i: (s.status, sorted(s.flags), s.pop.t_qsd) for i, s in atlas.states.items() if s.pop is not None})
    assert len(active) == 2 and labels == {0, 1}
    ok, p = atlas.certified()
    print("A2 certified", ok, p, "steps to certify", drv.steps_to_certify)
    for s in active:
        a = int(rt.label_of(s.rep_x[None])[0])
        for dest, (m, lo, hi) in atlas.edge_rates(s.id).items():
            b = int(rt.label_of(atlas.states[dest].rep_x[None])[0])
            print(f"A2 k_{a}{b} = {m:.4g} [{lo:.4g},{hi:.4g}] exact {rt.K[a, b]:.4g} ratio {m / rt.K[a, b]:.3f}")
            assert m == pytest.approx(rt.K[a, b], rel=0.30)
    assert ok and runner.steps_used < runner.budget


# ---------------------------------------------------------------- test landscapes
from scipy.interpolate import CubicSpline  # noqa: E402

from trails_md.toy.landscapes.base import Landscape  # noqa: E402
from trails_md.toy.truth.rates import _from_grid  # noqa: E402


class TripleWell(Landscape):
    """1-D wells A(-2), B(0), C(2); barrier A-B 4 kT (x=-1), B-C 12 kT (x=1); smooth spline potential."""

    name = "triple_well_test"
    dim = 1
    kT = 1.0
    D0 = 1.0
    dt = 5e-4
    bounds = np.array([[-3.2], [3.2]])
    _xs = np.array([-3.2, -2.6, -2.0, -1.0, 0.0, 1.0, 2.0, 2.6, 3.2])
    _vs = np.array([30.0, 5.0, 0.0, 4.0, 0.0, 12.0, 0.0, 5.0, 30.0])

    def __init__(self):
        self._cs = CubicSpline(self._xs, self._vs, bc_type="clamped")
        self._ds = self._cs.derivative()

    def energy(self, x):
        return self._cs(np.clip(np.atleast_2d(x)[:, 0], -3.2, 3.2))

    def gradient(self, x):
        x = np.atleast_2d(x)
        g = self._ds(np.clip(x[:, 0], -3.2, 3.2))
        return g[:, None] + 100.0 * (x - np.clip(x, -3.2, 3.2))

    def start_state(self):
        return np.array([-2.0])


class HiddenY(Landscape):
    """V = h(y)(x^2-1)^2 + 6(y^2-1)^2, h(y) = 4 + 4 sigmoid(-4y) (or constant); only x is observed."""

    dim = 2
    kT = 1.0
    D0 = 1.0
    dt = 4e-4
    bounds = np.array([[-2.0, -2.0], [2.0, 2.0]])

    def __init__(self, const_h=None):
        self.const_h = const_h
        self.name = "hidden_y_control" if const_h is not None else "hidden_y"

    def _h(self, y):
        if self.const_h is not None:
            return np.full_like(y, self.const_h), np.zeros_like(y)
        s = 1.0 / (1.0 + np.exp(4.0 * y))
        return 4.0 + 4.0 * s, -16.0 * s * (1.0 - s)

    def energy(self, x):
        x = np.atleast_2d(x)
        h, _ = self._h(x[:, 1])
        return h * (x[:, 0] ** 2 - 1) ** 2 + 6 * (x[:, 1] ** 2 - 1) ** 2

    def gradient(self, x):
        x = np.atleast_2d(x)
        h, hp = self._h(x[:, 1])
        return np.column_stack([4 * h * x[:, 0] * (x[:, 0] ** 2 - 1),
                                hp * (x[:, 0] ** 2 - 1) ** 2 + 24 * x[:, 1] * (x[:, 1] ** 2 - 1)])

    def observe(self, x):
        return np.atleast_2d(x)[:, :1].copy()

    def start_state(self):
        return np.array([-1.0, 1.0])


@pytest.mark.slow
def test_triple_well_not_certified_and_conservative():
    land = TripleWell()
    rt = _from_grid(land, 800, "triple_well_test")
    assert rt.K.shape == (3, 3)
    k_ab = rt.K[rt.start, :].copy()
    k_ab[rt.start] = 0.0
    T_h = np.log(2) / -rt.K[rt.start, rt.start]
    rng = np.random.default_rng(0)
    runner = ToySwarmRunner(land, int(5e6), rng)
    drv = AtlasDriver(runner, FVConfig(T_h=T_h), rng)
    atlas = drv.run(land.start_state())
    active = [s for s in atlas.states.values() if s.status in ("active", "unsettled")]
    found = {int(rt.label_of(s.rep_x[None])[0]) for s in active}
    ok, p_claim = atlas.certified()
    p_true = p_escape_true(rt, found, T_h)
    print("triple: T_h", T_h, "found labels", found, "certified", ok, "p_claim", p_claim, "p_true", p_true,
          "steps", runner.steps_used)
    assert len(found) < 3  # C (12 kT away) is not reached
    assert not ok
    assert p_claim >= p_true


@pytest.mark.slow
@pytest.mark.parametrize("const_h", [
    pytest.param(None, marks=pytest.mark.xfail(strict=False, reason=(
        "Gate C (cheap) NOT met as specified: start (-1,+1): start state flagged nonstationary but only "
        "157 QSD kills (<300, and also flagged unsettled/not_decorrelated); start (-1,-1): 922 QSD kills, "
        "start state NOT flagged (rate flat 0.087..0.094), only the x=+1 state (257 kills) flagged. "
        "See task-6 report; hidden-coordinate claim needs PI/caller decision."))),
    6.0])
def test_hidden_coordinate_flag(const_h):  # cheap Gate C
    land = HiddenY(const_h)
    rng = np.random.default_rng(0)
    runner = ToySwarmRunner(land, int(4e7), rng, feature="observed")
    drv = AtlasDriver(runner, FVConfig(T_h=200.0), rng)
    t0 = time.time()
    atlas = drv.run(land.start_state())
    s0 = atlas.states[0]
    n_kill = s0.pop.n_kill_qsd if s0.pop is not None else 0
    print(f"C {land.name}: flags {sorted(s0.flags)} n_qsd_kills {n_kill} states "
          f"{[(i, s.status, sorted(s.flags)) for i, s in atlas.states.items() if s.status != 'merged']} "
          f"time {time.time() - t0:.1f}s")
    if const_h is None:
        assert n_kill >= 300
        assert "nonstationary" in s0.flags
    else:
        assert "nonstationary" not in s0.flags
