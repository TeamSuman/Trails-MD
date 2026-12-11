"""Baselines at --quick scale on muller_brown: budget exactness, BAOAB, WTMetaD force."""

import numpy as np
import pytest

from trails_md.toy.baselines import BASELINES, WTMetaDBias
from trails_md.toy.harness import metrics
from trails_md.toy.landscapes import EmbeddedSwitches, HiddenBarrierMB, MullerBrown

BUDGET = 40_003  # deliberately not divisible by walker counts / segment lengths


def _spent_ok(name, rec, budget):
    """Budget exactness. The FV atlas runs whole check chunks of all active walkers, so it may leave up
    to n_walkers * check_every = 640 steps unspent (BudgetExhausted semantics of the swarm runner)."""
    if name.startswith("fv_atlas") or name.startswith("wtmetad_fv"):
        return budget - 640 < rec.steps_used <= budget
    return rec.steps_used == budget


@pytest.mark.parametrize("name", list(BASELINES))
@pytest.mark.parametrize("scheme", ["overdamped", "baoab"])
def test_baseline_respects_budget(name, scheme):
    land = MullerBrown()
    rec = BASELINES[name](land, BUDGET, np.random.default_rng(3), scheme=scheme)
    assert _spent_ok(name, rec, BUDGET)
    st = rec.stacked()
    assert st["w"].sum() == rec.steps_used  # every integrated step is attributed to exactly one frame
    assert max(s.budget_times.max() for s in rec.segments) <= BUDGET
    s = metrics.summarize(rec, land)
    assert s["n_found"] >= 1 and 0 <= s["revisit"] <= 1 and 0 <= s["above_cap"] <= 1
    # parent links reference existing frames
    for seg in rec.segments:
        if seg.parent >= 0:
            assert seg.parent < seg.id and seg.parent_frame < len(rec.segments[seg.parent].frame_steps)
            assert np.allclose(rec.segments[seg.parent].x[seg.parent_frame], seg.x[0])


@pytest.mark.parametrize("name", list(BASELINES))
def test_baseline_reproducible(name):
    land = MullerBrown()
    a = BASELINES[name](land, 8_000, np.random.default_rng(5))
    b = BASELINES[name](land, 8_000, np.random.default_rng(5))
    assert np.array_equal(a.stacked()["x"], b.stacked()["x"])


def test_baselines_on_high_dim_observed_features():
    land = EmbeddedSwitches()
    for name, f in BASELINES.items():
        try:
            rec = f(land, 12_000, np.random.default_rng(0), keep_obs=False)
        except ValueError as e:  # arms defined only for landscapes with a hand-picked partial CV
            assert "no 'partial' CV" in str(e), (name, e)
            continue
        assert _spent_ok(name, rec, 12_000)
        assert rec.segments[0].obs is None


def test_least_counts_and_fps_move_away_from_start():
    land = MullerBrown()
    for name in ("least_counts", "fps"):
        rec = BASELINES[name](land, 20_000, np.random.default_rng(0))
        starts = np.array([s.x[0] for s in rec.segments])
        assert len(np.unique(starts.round(6), axis=0)) > 5  # respawn actually diversifies starts


@pytest.mark.parametrize("land", [MullerBrown(), HiddenBarrierMB()])
def test_wtmetad_force_matches_finite_difference(land):
    rng = np.random.default_rng(0)
    bias = WTMetaDBias(land)
    lo, hi = land.bounds
    for _ in range(3):  # several deposition rounds so heights are well-tempered
        bias.deposit(lo + (hi - lo) * rng.random((6, land.dim)))
    x = lo + (hi - lo) * rng.random((20, land.dim))
    # put some test points near hill centres where the force is non-negligible
    x[:10] = bias.centers[:10] @ np.linalg.pinv(bias.J).T + 0.3 * bias.sigma.max() * rng.standard_normal((10, land.dim))
    h = 1e-6
    fd = np.zeros_like(x)
    for i in range(land.dim):
        e = np.zeros(land.dim)
        e[i] = h
        fd[:, i] = -(bias.potential_x(x + e) - bias.potential_x(x - e)) / (2 * h)
    f = bias.force(x)
    assert np.abs(f).max() > 1e-3
    assert np.allclose(f, fd, rtol=1e-5, atol=1e-7)
    # well-tempered heights shrink where bias is already high
    assert bias.heights[-1] < bias.heights[0] or bias.heights.min() < bias.w0


def test_wtmetad_heights_follow_well_tempering_rule():
    land = MullerBrown()
    bias = WTMetaDBias(land, w0=1.0, bias_factor=10.0)
    s = land.start_state()[None]
    bias.deposit(s)
    assert bias.heights[0] == pytest.approx(1.0)
    v = bias.potential_x(s)[0]
    bias.deposit(s)
    assert bias.heights[1] == pytest.approx(np.exp(-v / 9.0))


def test_bench_quick_cli(tmp_path):
    import json

    from trails_md.toy import bench

    rc = bench.main(["--quick", "--landscapes", "muller_brown", "--methods", "plain_md", "fps", "--workers", "2",
                     "--out", str(tmp_path)])
    assert rc == 0
    runs = sorted((tmp_path / "quick" / "runs").glob("*.json"))
    assert len(runs) == 4  # 2 methods x 2 seeds
    r = json.loads(runs[0].read_text())
    assert r["steps_used"] == r["budget"] and len(r["first_visit"]) == 3
    assert (tmp_path / "quick" / "summary.csv").exists() and "plain_md" in (tmp_path / "quick" / "summary.md").read_text()
    # second invocation reuses the JSONs
    assert bench.main(["--quick", "--landscapes", "muller_brown", "--methods", "plain_md", "fps",
                       "--out", str(tmp_path)]) == 0


def test_wtmetad_fair_pace_is_budget_independent():
    from trails_md.toy.harness import config
    from trails_md.toy.landscapes import LANDSCAPES

    land = LANDSCAPES["double_well_1d_h6"]()
    seg = config.default_seg_steps(land)
    n = {}
    for B in (20 * seg * 16, 40 * seg * 16):
        rec = BASELINES["wtmetad_true_cvs_fair"](land, B, np.random.default_rng(0), keep_obs=False, seed=0)
        n[B] = len(rec.bias.heights)
    b1, b2 = sorted(n)
    assert n[b2] == 2 * n[b1] and n[b1] >= 10  # hills scale with budget (fixed pace), unlike budget/300
    assert "wtmetad_true_cvs_fair_2seg" in BASELINES
