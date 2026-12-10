import numpy as np
import pytest
from scipy import stats
from scipy.linalg import expm

from trails_md.atlas.atlas import Atlas, ExitEvent
from trails_md.atlas.rates import dispersion_inflation, gamma_post, stationarity_pvalue, unseen_rate_ub
from trails_md.spawners.fleming_viot import FVPopulation


def test_gamma_post():
    m, lo, hi = gamma_post(100, 50)
    assert m == pytest.approx(2.01)
    assert lo < 2.0 < hi
    assert 0.17 <= (hi - lo) / 2 / m <= 0.23


def test_unseen_ub():
    assert unseen_rate_ub(0, 10, 0.05) == pytest.approx(0.29957, abs=1e-4)
    assert unseen_rate_ub(0, 0.0) == np.inf
    assert unseen_rate_ub(3, 10) > unseen_rate_ub(0, 10)


def test_dispersion():
    assert dispersion_inflation([5, 5, 5, 5], [1, 1, 1, 1]) == 1.0
    assert dispersion_inflation([0, 20, 0, 20], [1, 1, 1, 1]) > 5


def test_stationarity_pvalue():
    rng = np.random.default_rng(0)
    ps = []
    for _ in range(400):
        n = rng.poisson(200.0)  # total 200 events at equal rate, early/late exposure equal
        early = rng.binomial(n, 0.5)
        ps.append(stationarity_pvalue(early, 1.0, n - early, 1.0))
    assert np.mean(np.array(ps) < 0.01) <= 0.04
    # late rate halved: expected counts 200 early / 100 late at equal exposure
    assert stationarity_pvalue(200, 10.0, 100, 10.0) < 0.01


def pop(T, phase="qsd", flags=()):
    p = FVPopulation(0, [], [])
    p.phase, p.t_qsd, p.flags = phase, T, set(flags)
    return p


def ev(state, dest, phase="qsd"):
    return ExitEvent(-1, state, phase, 0.0, np.zeros(1), (0, 0), "arrive", dest)


def single(T_s, T_h=10.0, **kw):
    a = Atlas(T_h, **kw)
    s = a.add_candidate(np.zeros(1))
    a.activate(s, None, pop(T_s))
    return a


def test_single_state_no_exits_escape_bound():
    a = single(100.0, 10.0, delta=0.05)
    assert a.p_escape() == pytest.approx(1 - np.exp(-0.02996 * 10), abs=5e-5)  # spec's 4-digit rounding of ln(20)/100
    assert a.p_escape() == pytest.approx(1 - np.exp(-np.log(20) / 100 * 10), abs=1e-12)


def test_certification_flips_at_hand_computed_T():
    T_h, eps = 10.0, 0.05
    T_star = np.log(20) * T_h / -np.log(1 - eps)  # 584.0
    assert not single(T_star * 0.99, T_h, eps=eps).certified()[0]
    assert single(T_star * 1.01, T_h, eps=eps).certified()[0]
    # a flag or a pre-QSD phase blocks it
    a = single(T_star * 2, T_h, eps=eps)
    a.states[0].pop.flags.add("nonstationary")
    assert not a.certified()[0]
    b = Atlas(T_h, eps=eps)
    b.add_candidate(np.zeros(1))
    b.activate(0, None, pop(T_star * 2, phase="dephase"))
    assert not b.certified()[0]


def test_two_state_generator_by_hand():
    a = Atlas(5.0)
    s0, s1 = a.add_candidate(np.zeros(1)), a.add_candidate(np.ones(1))
    a.activate(s0, None, pop(100.0))
    a.activate(s1, None, pop(50.0))
    for _ in range(10):
        a.record_exit(ev(s0, s1))
    for _ in range(5):
        a.record_exit(ev(s1, s0))
    a.record_exit(ev(s0, s1, phase="dephase"))  # dephase exits never count
    Q, ids = a.generator("ub")
    k01, k10 = (10 + 0.5) / 100, (5 + 0.5) / 50
    u0, u1 = unseen_rate_ub(0, 100.0), unseen_rate_ub(0, 50.0)
    ref = np.array([[-(k01 + u0), k01, u0], [k10, -(k10 + u1), u1], [0, 0, 0]])
    assert ids == [0, 1]
    assert np.allclose(Q, ref)
    P = expm(ref * 5.0)
    assert a.p_escape() == pytest.approx(P[0, 2])
    assert a.occupation().sum() <= 5.0 + 1e-9
    assert a.edge_rates(s0)[s1][0] == pytest.approx(k01)
    qm, _ = a.generator("mean")
    assert qm[0, 2] == 0.0


def test_candidates_leak_and_merge():
    a = Atlas(5.0)
    s0 = a.add_candidate(np.zeros(1))
    a.activate(s0, None, pop(100.0))
    e = a.record_exit(ev(s0, None))
    c = a.add_candidate(np.ones(1), from_event=e)
    Q, ids = a.generator("mean")
    assert ids == [0] and Q[0, 1] == pytest.approx(1.5 / 100)  # candidate channel -> sink
    assert a.next_target() == c  # candidates are settled first
    d = a.add_candidate(np.ones(1) * 2)
    a.merge(c, s0)
    assert a.counts(s0) == {}  # event now points back at its own state
    assert a.states[c].status == "merged" and a.root(c) == s0
    assert a.to_json()["states"]["0"]["status"] == "active"
