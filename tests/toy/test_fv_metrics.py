import numpy as np
import pytest

from trails_md.toy.baselines import BASELINES
from trails_md.toy.harness import Record, config
from trails_md.toy.harness.fv_metrics import fv_edge_table, fv_scores, md_rate_estimate
from trails_md.toy.landscapes import DoubleWell1D
from trails_md.toy.truth.rates import rate_truth


def _synthetic(certified, states_found=(0, 1), err=1.1):
    land = DoubleWell1D(h=5)
    rt = rate_truth(land)
    rec = Record("dw", "fv_atlas_obs", 0, 1000)
    x = np.full((1, 2, 1), -1.0)
    for kind, steps in (("settle", 100), ("fv_probe", 50), ("fv_qsd", 850)):
        rec.add_swarm(x, np.array([0, steps]), 0, kinds=kind)
    rec.steps_used = 1000
    K = rt.K
    ci = lambda m: [m, 0.8 * m, 1.25 * m]  # noqa: E731
    st = {}
    for i in states_found:
        j = 1 - i
        st[str(i)] = dict(status="active", merged_into=None, flags=["nonstationary"] if i == 1 else [],
                          rep_x=[-1.0 if i == 0 else 1.0], domain=None,
                          pop=dict(phase="qsd", t_qsd=100.0, flags=[]),
                          edges={str(j): ci(err * K[i, j])} if j in states_found else {},
                          counts={str(j): 20} if j in states_found else {})
    rec.extra = dict(T_h=1.0, eps=0.05, delta=0.05, start=0, p_escape=0.01, certified=certified, states=st,
                     n_events=3, steps_to_certify=900 if certified else None)
    return land, rt, rec


def test_fv_scores_synthetic_record():
    land, rt, rec = _synthetic(True)
    s = fv_scores(rec, land, rt)
    assert s["probe_frac"] == pytest.approx(0.05) and s["settle_frac"] == pytest.approx(0.1)
    assert s["n_states_active"] == 2 and s["n_duplicates"] == 0 and s["n_labels_found"] == 2
    assert s["flag_counts"] == {"nonstationary": 1}
    assert s["n_rate_edges"] == 2 and s["rate_log10_err"] == pytest.approx(np.log10(1.1))
    assert s["rate_coverage95"] == 1.0 and s["certified"] and not s["false_cert"]
    assert s["p_true"] == pytest.approx(0.0, abs=1e-12) and s["log10_p_ratio"] == pytest.approx(np.log10(0.01 / 1e-12))
    assert s["steps_to_certify"] == 900
    # a 2x rate error is outside the 80-125 % interval
    _, _, rec2 = _synthetic(True, err=2.0)
    s2 = fv_scores(rec2, land, rt)
    assert s2["rate_log10_err"] == pytest.approx(np.log10(2.0)) and s2["rate_coverage95"] == 0.0


def test_fv_scores_false_certificate_and_missing_state():
    land, rt, rec = _synthetic(True, states_found=(0,))
    s = fv_scores(rec, land, rt, T_h=50.0)
    assert s["n_labels_found"] == 1 and s["n_rate_edges"] == 0 and s["rate_log10_err"] is None
    assert s["p_true"] > 0.05 and s["false_cert"] is True  # certified while the other basin is unknown
    assert s["log10_p_ratio"] < 0
    assert fv_edge_table(rec.extra, rt) == {}
    _, _, rec_nc = _synthetic(False, states_found=(0,))
    assert fv_scores(rec_nc, land, rt, T_h=50.0)["false_cert"] is False


def test_fv_scores_without_rate_truth():
    land, rt, rec = _synthetic(False)
    s = fv_scores(rec, land, None)
    assert s["rate_log10_err"] is None and s["false_cert"] is None and s["probe_frac"] == pytest.approx(0.05)


@pytest.mark.slow
def test_md_rate_estimate_double_well():
    land = DoubleWell1D(h=4)
    rt = rate_truth(land)
    rec = BASELINES["plain_md"](land, 3_000_000, np.random.default_rng(0), keep_obs=False, seed=0)
    est = md_rate_estimate(rec, rt, dt=config.default_dt(land))
    k = np.array(est["khat"])
    assert est["n_transitions"] > 50 and est["n_edges"] == 2
    for a, b in ((0, 1), (1, 0)):
        assert k[a, b] == pytest.approx(rt.K[a, b], rel=0.3)
    assert est["rate_log10_err"] < 0.12 and est["rate_coverage95"] == 1.0


def test_fv_scores_stores_edge_table_with_no_estimate():
    land, rt, rec = _synthetic(True)
    out = fv_scores(rec, land, rt)
    tab = {(e["a"], e["b"]): e for e in out["fv_edge_table"]}
    assert tab[(0, 1)]["status"] == "estimated" and tab[(0, 1)]["covered"] is True
    assert out["no_rate_estimate"] is False
    land, rt, rec = _synthetic(True, states_found=(0,))
    out = fv_scores(rec, land, rt)
    assert [e["status"] for e in out["fv_edge_table"]] == ["no_estimate"]
    assert out["no_rate_estimate"] is True and out["rate_log10_err"] is None
