import numpy as np
import pytest

from trails_md.toy.landscapes import DoubleWell1D, EmbeddedSwitches, ManyBasin, MechanismSwitch
from trails_md.toy.truth import GridGenerator, basin_partition, basin_rates, p_escape_true, rate_truth


def test_dw_h6_equals_basin_rates():
    land = DoubleWell1D(h=6)
    rt = rate_truth(land)
    gen = GridGenerator(land, 800)
    K = basin_rates(gen, basin_partition(gen))
    assert np.allclose(rt.K, K)
    assert rt.start == int(rt.label_of(np.array([[-1.0]]))[0])
    lab = rt.label_of(np.array([[-1.0], [1.0]]))
    assert lab[0] != lab[1]


def test_mechanism_switch_three_basins():
    land = MechanismSwitch()
    rt = rate_truth(land)
    assert rt.K.shape == (3, 3)
    labs = rt.label_of(np.array([m.x for m in land.truth().minima]))
    assert len(set(labs.tolist())) == 3
    assert rt.start == labs[0]
    assert np.allclose(rt.K.sum(1), 0.0, atol=1e-9)
    assert (rt.K - np.diag(np.diag(rt.K)) >= -1e-12).all()


def test_embedded_switch0_equals_1d_dw():
    land = EmbeddedSwitches()
    rt = rate_truth(land)
    assert rt.K.shape == (32, 32)
    gen = GridGenerator(DoubleWell1D(h=4), 400)
    K1 = basin_rates(gen, basin_partition(gen))
    # factor 0 is the most significant digit: label 0 -> 16 flips switch 0
    assert rt.K[0, 16] == pytest.approx(K1[0, 1], rel=1e-6)
    assert rt.K[16, 0] == pytest.approx(K1[1, 0], rel=1e-6)
    assert rt.label_of(np.atleast_2d(land.start_state()))[0] == rt.start


def test_none_for_unsupported():
    assert rate_truth(ManyBasin(d=5, n_wells=24, seed=0)) is None


def test_p_escape_true():
    rt = rate_truth(DoubleWell1D(h=4))
    assert p_escape_true(rt, {0, 1}, 10.0) == pytest.approx(0.0, abs=1e-9)
    p = p_escape_true(rt, {rt.start}, 1.0 / (-rt.K[rt.start, rt.start]))
    assert p == pytest.approx(1 - np.exp(-1), rel=1e-6)
    assert p_escape_true(rt, {1 - rt.start}, 1.0) == 1.0


def test_fv_landscapes_have_rate_truth_and_are_not_in_bench_all():
    from trails_md.toy.bench import _landscape_names
    from trails_md.toy.landscapes import LANDSCAPES

    for n in ("double_well_1d_h5", "double_well_1d_h6", "muller_brown_hot"):
        assert n in LANDSCAPES and n not in _landscape_names()
    for n, h in (("double_well_1d_h5", 5), ("double_well_1d_h6", 6)):
        land = LANDSCAPES[n]()
        rt = rate_truth(land)
        assert land.name == n and rt.K.shape == (2, 2)
        assert rt.K[0, 1] == pytest.approx(rate_truth(DoubleWell1D(h=h)).K[0, 1], rel=1e-9)
        assert rt.core_of(np.array([[-1.0], [0.0], [1.0]])).tolist() == [0, -1, 1]
    hot = LANDSCAPES["muller_brown_hot"]()
    rt = rate_truth(hot)
    assert hot.kT == 1.5 and rt.K.shape == (2, 2) and rt.K[0, 1] == pytest.approx(0.0118, rel=0.02)
