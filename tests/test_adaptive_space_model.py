"""Warm-start refits of the deep adaptive-space models."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from trails_md.config import AdaptiveModelConfig  # noqa: E402
from trails_md.spaces.model import AdaptiveSpaceModel  # noqa: E402
from trails_md.spaces.registry import is_available  # noqa: E402

DEEP = ["vampnet", "deep-tica", "tvae", "spib"]


def _data(seed=0, n_seg=2, n=300, d=6):
    rng = np.random.default_rng(seed)
    segs = []
    for _ in range(n_seg):
        x = np.cumsum(rng.standard_normal((n, d)), axis=0)
        segs.append(x)
    return np.vstack(segs), [n] * n_seg


def _model(mode, warm):
    return AdaptiveSpaceModel(
        space_mode=mode,
        lagtime=2,
        latent_dim=2,
        epochs=10,
        batch_size=128,
        encoder_hidden_dims=[8, 8],
        decoder_hidden_dims=[8, 8],
        deep_tica_hidden_dims=[8, 8],
        spib_n_states=3,
        spib_refine_rounds=1,
        seed=1,
        warm_start=warm,
    )


@pytest.mark.parametrize("mode", DEEP)
def test_warm_start_keeps_weights(mode):
    if not is_available(mode):
        pytest.skip(f"{mode} backend not installed")
    x, lengths = _data()
    for warm in (True, False):
        m = _model(mode, warm)
        m.fit(x, lengths)
        before = np.asarray(m.project(x), dtype=float)
        m.epochs = 0
        m.fit(x, lengths)
        after = np.asarray(m.project(x), dtype=float)
        if warm:
            # deep-tica: the network weights are kept bit for bit, but mlcolvar
            # re-estimates its closed-form TICA head on the validation split at
            # every fit (float-summation noise ~1e-5); a cold refit moves ~0.1-1.
            np.testing.assert_allclose(after, before, rtol=0, atol=1e-4,
                                       err_msg=f"{mode}: warm start re-initialised")
        else:
            assert not np.allclose(after, before, atol=1e-3), (
                f"{mode}: cold refit kept the old weights")


def test_warm_start_state_net_kept():
    x, lengths = _data()
    m = _model("vampnet", True)
    m.vampnet_state_head = True
    m.fit(x, lengths)
    before = m.state_probabilities(x)
    m.epochs = 0
    m.fit(x, lengths)
    np.testing.assert_allclose(m.state_probabilities(x), before, atol=1e-6)


def test_warm_start_refuses_changed_input_size_by_starting_fresh():
    x, lengths = _data(d=6)
    m = _model("vampnet", True)
    m.fit(x, lengths)
    x2, lengths2 = _data(d=5)
    m.fit(x2, lengths2)          # cannot reuse a 6-input network: fresh one, no error
    assert m.project(x2).shape == (len(x2), 2)
    assert m.last_fit_info.get("warm_started") is False


def test_warm_start_config_default_off():
    assert AdaptiveModelConfig().warm_start is False
    assert AdaptiveModelConfig(warm_start=True).warm_start is True
    assert AdaptiveSpaceModel(space_mode="vampnet").warm_start is False


@pytest.mark.parametrize("mode", DEEP)
def test_warm_start_refuses_changed_input_identity(mode):
    """Same width, different features (feature selection or feature type changed):
    the old weights must not be reused."""
    if not is_available(mode):
        pytest.skip(f"{mode} backend not installed")
    x, lengths = _data()
    m = _model(mode, True)
    m.fit(x, lengths, input_key=("distances", (0, 1, 2, 3, 4, 5)))
    before = np.asarray(m.project(x), dtype=float)
    m.epochs = 0
    m.fit(x, lengths, input_key=("distances", (0, 1, 2, 3, 4, 6)))     # other columns, same width
    assert m.last_fit_info.get("warm_started") is False
    assert not np.allclose(np.asarray(m.project(x), dtype=float), before, atol=1e-3)
    m.fit(x, lengths, input_key=("dihedrals", (0, 1, 2, 3, 4, 6)))     # other feature type
    assert m.last_fit_info.get("warm_started") is False
    # unchanged key: warm start proceeds
    m.fit(x, lengths, input_key=("dihedrals", (0, 1, 2, 3, 4, 6)))
    assert m.last_fit_info.get("warm_started") is True


def test_core_input_key_tracks_selection_and_type():
    from types import SimpleNamespace

    from trails_md.core import TrailsMDCore

    ns = SimpleNamespace(config=SimpleNamespace(adaptive_feature_type="distances"),
                         selected_feature_type=None, feature_selection_indices=None)
    k0 = TrailsMDCore._adaptive_input_key(ns)
    ns.feature_selection_indices = [0, 2, 5]
    k1 = TrailsMDCore._adaptive_input_key(ns)
    ns.selected_feature_type = "dihedrals"
    k2 = TrailsMDCore._adaptive_input_key(ns)
    assert len({k0, k1, k2}) == 3
    assert k1 == ("distances", (0, 2, 5))
    hash(k2)


def test_core_passes_input_key_to_every_fit():
    """core.py passes input_key to every fit (1.2.0: the model records it and
    refuses to project other inputs; before, only with warm start). The keys
    reaching fit are checked behaviourally in test_warm_start_core.py and
    test_loop_correctness.py."""
    import inspect

    from trails_md import core

    src = inspect.getsource(core.TrailsMDCore)
    assert "input_key=self._adaptive_input_key()," in src
    assert '{"input_key": self._adaptive_input_key()}' not in src
