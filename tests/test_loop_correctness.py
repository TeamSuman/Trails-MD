"""Correctness of the adaptive loop (1.2.0 items 2.1, 2.2, 2.6, 2.7, 2.15).

* 2.1  A change of the VAMP-2-selected feature *type* refits in the same
       iteration, clears ``feature_memory`` and never lets a model project inputs
       it was not trained on (the projection compares input keys and raises).
* 2.15 With feature-type selection on, a frame-count mismatch raises the
       informative error, not ``_split``'s generic one; zero-length segments pass
       through every fit and ``_cv_vamp_score``.
* 2.2  SPIB refinement with ``spib_refine_fix`` stops in the round whose label
       churn falls below ``spib_refine_tol``, without a further training.
* 2.6  The warm-start signature includes ``vampnet_n_states`` and the dropout
       rate; a changed input key starts the MaxEnt state network fresh.
* 2.7  A history entry whose frame records are missing or do not match its rows
       is dropped with a WARNING, never sliced by ``step//stride``.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip("deeptime")
torch = pytest.importorskip("torch")

from tests.test_segment_lengths import (  # noqa: E402
    GMX_FRAMES,
    STEP,
    STRIDE,
    _fake_gromacs_runner,
    _write_topology,
)

# Ragged walkers (item 4.2): real per-walker counts, not 3 x step//stride + 1.
RAGGED = [GMX_FRAMES, 13, 17]

from trails_md.spaces.model import AdaptiveSpaceModel  # noqa: E402

_FILTERS = (
    "ignore:Reader has no dt information:UserWarning",
    "ignore:builtin type .* has no __module__:DeprecationWarning",
    "ignore:numpy.ndarray size changed:RuntimeWarning",
    "ignore:Monitoring the progress:UserWarning",
    "ignore:The `srun` command is available",
)


def _with_filters(fn):
    for flt in _FILTERS:
        fn = pytest.mark.filterwarnings(flt)(fn)
    return fn


def _core_config(tmp_path, topology, **extra):
    cfg = {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density", "walker": 3, "step": STEP, "stride": STRIDE},
        "space_mode": "tica",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
        "outdir": str(tmp_path / "run"),
    }
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    return cfg


def _topology(tmp_path):
    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    return topology


def _random_walk(lengths, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    blocks = [
        np.cumsum(rng.normal(scale=0.1, size=(n, n_features)), axis=0) for n in lengths
    ]
    if not blocks:
        return np.zeros((0, n_features), dtype=np.float32)
    return np.vstack(blocks).astype(np.float32)


# --------------------------------------------------------------------------- #
# 2.1  Feature-type switch
# --------------------------------------------------------------------------- #

# 5 C-alpha atoms: distances -> 10 columns, fitted_coords -> 15 columns.
TYPE_SCRIPT = ["distances", "fitted_coords", "fitted_coords", "distances"]


@_with_filters
def test_feature_type_switch_forces_refit_and_clears_memory(tmp_path, monkeypatch, caplog):
    import trails_md.core as core_mod
    import trails_md.spaces.feature_selection as fs_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    cfg = _core_config(
        tmp_path,
        topology,
        # Only iteration 0 is a scheduled refit: every later refit is forced.
        retrain_freq=100,
        feature_selection={
            "enabled": True,
            "method": "all",
            "lagtime": 2,
            "cadence": 1,
            "candidate_feature_types": ["distances", "fitted_coords"],
        },
    )
    core = TrailsMDCore(cfg)

    script = iter(TYPE_SCRIPT)

    def scripted_rank(candidates, lagtime, dim=None):
        best = next(script)
        return [(best, 1.0)] + [(n, 0.0) for n in candidates if n != best]

    monkeypatch.setattr(fs_mod, "rank_candidates", scripted_rank)

    fits = []  # (iteration, input_key, width, rows)
    real_fit = AdaptiveSpaceModel.fit

    def spy_fit(self, features, segment_lengths, **kw):
        fits.append((core.iteration, kw.get("input_key"), features.shape[1], len(features)))
        return real_fit(self, features, segment_lengths, **kw)

    monkeypatch.setattr(AdaptiveSpaceModel, "fit", spy_fit)
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, RAGGED, [True, True, True]),
    )

    rows = sum(RAGGED)
    walkers = [None, None, None]
    snapshots = []
    with caplog.at_level(logging.INFO):
        for _ in TYPE_SCRIPT:
            walkers = core.run_iteration(walkers)["walkers"]
            snapshots.append(
                {
                    "memory": [f.shape for f in core.feature_memory],
                    "lengths": [list(x) for x in core.feature_segment_lengths],
                    "projected": {
                        it: core.history[it].get("projection") is not None
                        for it in sorted(core.history)
                    },
                }
            )

    # Refits: scheduled at 0, forced at each type change (1 and 3), none at 2.
    assert [f[0] for f in fits] == [0, 1, 3]
    assert [f[1][0] for f in fits] == ["distances", "fitted_coords", "distances"]
    assert [f[2] for f in fits] == [10, 15, 10]
    # Memory was cleared at each switch: each forced fit saw this iteration only.
    assert [f[3] for f in fits] == [rows, rows, rows]
    assert snapshots[1]["memory"] == [(rows, 15)]
    assert snapshots[1]["lengths"] == [RAGGED]
    assert snapshots[2]["memory"] == [(rows, 15), (rows, 15)]
    assert snapshots[3]["memory"] == [(rows, 10)]
    # History in the other feature type leaves the spawning pool; switching back
    # re-projects the entries of the type the new map was trained on.
    assert snapshots[1]["projected"] == {0: False, 1: True}
    assert snapshots[2]["projected"] == {0: False, 1: True, 2: True}
    assert snapshots[3]["projected"] == {0: True, 1: False, 2: False, 3: True}
    for it in (0, 3):
        proj = np.asarray(core.history[it]["projection"])
        assert proj.shape == (rows, 2) and np.all(np.isfinite(proj))
    messages = [r.getMessage() for r in caplog.records]
    assert any("feature type changed" in m and "refit" in m for m in messages)
    assert any(
        r.levelno == logging.WARNING and "feature type" in r.getMessage()
        and "spawning" in r.getMessage()
        for r in caplog.records
    )


@_with_filters
def test_feature_type_switch_survives_resume(tmp_path, monkeypatch):
    """A restore rebuilds the memory from the selected type's entries only, and the
    restored map projects (no mixed-type vstack, no key mismatch)."""
    import trails_md.core as core_mod
    import trails_md.spaces.feature_selection as fs_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    cfg = _core_config(
        tmp_path,
        topology,
        retrain_freq=100,
        checkpoint_freq=1,
        feature_selection={
            "enabled": True,
            "method": "all",
            "lagtime": 2,
            "cadence": 1,
            "candidate_feature_types": ["distances", "fitted_coords"],
        },
    )
    script = iter(["distances", "fitted_coords", "fitted_coords"])

    def scripted_rank(candidates, lagtime, dim=None):
        best = next(script)
        return [(best, 1.0)] + [(n, 0.0) for n in candidates if n != best]

    monkeypatch.setattr(fs_mod, "rank_candidates", scripted_rank)
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, RAGGED, [True, True, True]),
    )
    core = TrailsMDCore(cfg)
    walkers = [None, None, None]
    for _ in range(2):
        walkers = core.run_iteration(walkers)["walkers"]
    rows = sum(RAGGED)

    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    assert resumed.selected_feature_type == "fitted_coords"
    assert [f.shape for f in resumed.feature_memory] == [(rows, 15)]
    assert resumed.history[0]["projection"] is None
    assert np.asarray(resumed.history[1]["projection"]).shape == (rows, 2)
    monkeypatch.setattr(
        TrailsMDCore, "resume_walkers", lambda self: [None] * self.config.spawning.walker
    )
    resumed.run_iteration(resumed.resume_walkers())  # fitted_coords again: no refit
    assert [f.shape for f in resumed.feature_memory] == [(rows, 15), (rows, 15)]


@_with_filters
def test_projection_refuses_mismatched_input_key(tmp_path, monkeypatch):
    # Model level: same width, different inputs.
    lengths = [21, 20, 21]
    X = _random_walk(lengths)
    model = AdaptiveSpaceModel("tica", lagtime=2, latent_dim=2)
    key = ("distances", (0, 1, 2, 3))
    model.fit(X, lengths, input_key=key)
    assert np.asarray(model.project(X, input_key=key)).shape == (len(X), 2)
    assert np.asarray(model.project(X)).shape == (len(X), 2)  # key-less caller
    other = ("fitted_coords", (0, 1, 2, 3))
    with pytest.raises(ValueError, match="fitted_coords") as err:
        model.project(X, input_key=other)
    assert "distances" in str(err.value)
    # Different width with the same key is refused too.
    with pytest.raises(ValueError, match="input"):
        model.project(X[:, :3], input_key=key)

    # Core level: the selected columns change without a refit (never done by the
    # loop itself); the projection must refuse instead of mapping wrong inputs.
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore
    from trails_md.spaces.feature_selection import FeatureSelection

    topology = _topology(tmp_path)
    core = TrailsMDCore(
        _core_config(
            tmp_path,
            topology,
            retrain_freq=100,
            feature_selection={"enabled": True, "lagtime": 2, "cadence": 1},
        )
    )
    monkeypatch.setattr(
        core.feature_selector,
        "select",
        lambda trajs: FeatureSelection(columns=[0, 1, 2, 3], score=1.0, method="greedy_vamp"),
    )
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, GMX_FRAMES, [True, True, True]),
    )
    walkers = core.run_iteration([None, None, None])["walkers"]
    core.feature_selection_indices = [4, 5, 6, 7]
    with pytest.raises(ValueError, match=r"\(4, 5, 6, 7\)") as err:
        core.run_iteration(walkers)
    assert "(0, 1, 2, 3)" in str(err.value)


# --------------------------------------------------------------------------- #
# 2.15  Informative mismatch error; zero-length segments
# --------------------------------------------------------------------------- #


@_with_filters
def test_mismatch_error_is_informative_with_feature_type_selection(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    core = TrailsMDCore(
        _core_config(
            tmp_path,
            topology,
            feature_selection={
                "enabled": True,
                "lagtime": 2,
                "cadence": 1,
                "candidate_feature_types": ["distances", "fitted_coords"],
            },
        )
    )
    real_extract = TrailsMDCore._extract_feature_type

    def short_extract(self, extractor, trajectories, ftype):
        return real_extract(self, extractor, trajectories, ftype)[:-1]

    monkeypatch.setattr(TrailsMDCore, "_extract_feature_type", short_extract)
    monkeypatch.setattr(
        core_mod,
        "run_iteration_parallel",
        _fake_gromacs_runner(topology, GMX_FRAMES, [True, True, True]),
    )
    with pytest.raises(ValueError, match=r"Iteration 0: trajectories hold 63 frames") as err:
        core.run_iteration([None, None, None])
    assert "62 feature rows" in str(err.value)


ALL_MODES = ["pca", "tica", "random", "tvae", "deep-tica", "vampnet", "spib"]


@_with_filters
@pytest.mark.parametrize("lengths", [[21, 0, 20, 21, 0], [0, 21, 20, 21]], ids=["mid_end", "lead"])
@pytest.mark.parametrize("kind", ALL_MODES)
def test_zero_length_segment_in_fit(kind, lengths, tmp_path):
    if kind == "deep-tica":
        pytest.importorskip("mlcolvar")
    X = _random_walk(lengths)
    model = AdaptiveSpaceModel(
        kind,
        lagtime=2,
        latent_dim=2,
        epochs=2,
        encoder_hidden_dims=[8],
        decoder_hidden_dims=[8],
        deep_tica_hidden_dims=[8],
        spib_n_states=2,
        spib_refine_rounds=1,
    )
    model.fit(X, lengths)
    proj = np.asarray(model.project(X))
    assert proj.shape == (len(X), 2) and np.all(np.isfinite(proj))

    info = model.fit_diagnostics(X, lengths)
    assert info["score_name"] != "NA"
    if kind in ("pca", "tica"):
        # Held-out split on the frame-carrying segments; an empty side would make
        # the score meaningless (or fail).
        assert info["score_heldout"] is not None and np.isfinite(info["score_heldout"])

    # _cv_vamp_score: the loop's scoring of the current map on per-walker segments.
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    core = TrailsMDCore(_core_config(tmp_path, topology, space_mode=kind))
    core.space_model = model
    score = core._cv_vamp_score(X, lengths)
    assert score is not None and np.isfinite(score)


# --------------------------------------------------------------------------- #
# 2.2  SPIB refinement tolerance
# --------------------------------------------------------------------------- #


def _spib_round2_data(seed=0):
    """Three k-means clusters, two predictable states.

    Basin B trajectories stay in B. Basin A trajectories hop i.i.d. between A
    (80 %) and a satellite A' (20 %), so the future state is A whatever the frame:
    round 1 relabels every A' frame as A (churn ~0.1, 3 -> 2 states) and round 2
    finds the labelling self-consistent (churn ~0).
    """
    rng = np.random.default_rng(seed)
    trajs = []
    for i in range(16):
        n = 60
        if i % 2:
            centre = np.tile([4.0, 0.0], (n, 1))
        else:
            sat = rng.random(n) < 0.2
            centre = np.where(sat[:, None], [-4.0, 4.0], [-4.0, 0.0])
        x = centre + 0.3 * rng.standard_normal((n, 2))
        pad = 0.05 * rng.standard_normal((n, 2))
        trajs.append(np.hstack([x, pad]).astype(np.float32))
    return trajs


def _count_trainings(monkeypatch):
    import trails_md.spaces.spib as spib_mod

    count = []
    real = spib_mod.SPIBPredictor

    class Counting(real):
        def __init__(self, *a, **k):
            count.append(1)
            super().__init__(*a, **k)

    monkeypatch.setattr(spib_mod, "SPIBPredictor", Counting)
    return count


def _spib_model(**kw):
    return AdaptiveSpaceModel(
        "spib",
        lagtime=1,
        latent_dim=2,
        epochs=40,
        learning_rate=1e-2,
        batch_size=256,
        encoder_hidden_dims=[16],
        dropout_rate=0.0,
        spib_n_states=3,
        spib_refine_rounds=5,
        seed=0,
        **kw,
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_spib_refinement_stops_at_tolerance(monkeypatch):
    trajs = _spib_round2_data()
    lengths = [len(t) for t in trajs]
    X = np.vstack(trajs)

    count = _count_trainings(monkeypatch)
    model = _spib_model(spib_refine_fix=True)
    model.fit(X, lengths)
    info = model.spib_info
    churn = info["label_changes"]
    # The data genuinely converges in round 2 ...
    assert churn[0] > 0.05, churn
    assert churn[1] < 0.01, churn
    assert info["n_states_final"] == 2
    # ... and refinement stops there: initial training + round 1 only.
    assert info["refine_rounds_run"] == 2
    assert len(count) == 2, f"{len(count)} trainings, churn {churn}"

    # The tolerance is configurable: a loose one stops in round 1.
    count.clear()
    loose = _spib_model(spib_refine_fix=True, spib_refine_tol=0.5)
    loose.fit(X, lengths)
    assert loose.spib_info["refine_rounds_run"] == 1 and len(count) == 1

    # Default (fix off): the 1.1 stop rule, one more training after convergence.
    count.clear()
    old = _spib_model()
    old.fit(X, lengths)
    assert old.spib_info["label_changes"] == pytest.approx(churn)
    assert old.spib_info["refine_rounds_run"] == 2 and len(count) == 3


# --------------------------------------------------------------------------- #
# 2.6  Warm-start signature
# --------------------------------------------------------------------------- #


def _vampnet_state_model(**kw):
    return AdaptiveSpaceModel(
        "vampnet",
        lagtime=2,
        latent_dim=2,
        epochs=2,
        encoder_hidden_dims=[8],
        vampnet_n_states=3,
        vampnet_state_head=True,
        warm_start=True,
        **kw,
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_warm_start_signature_includes_n_states_and_dropout():
    lengths = [21, 20, 21]
    X = _random_walk(lengths)
    key = ("distances", None)

    model = _vampnet_state_model()
    model.fit(X, lengths, input_key=key)
    model.fit(X, lengths, input_key=key)
    assert model.last_fit_info["warm_started"] is True  # constant key: warm

    # A different number of states cannot continue the old softmax network.
    model.vampnet_n_states = 4
    model.fit(X, lengths, input_key=key)
    assert model.last_fit_info["warm_started"] is False
    assert model.state_probabilities(X).shape == (len(X), 4)

    # Dropout is part of the architecture (spib builds it into the encoder).
    spib = AdaptiveSpaceModel(
        "spib", lagtime=2, latent_dim=2, epochs=2, encoder_hidden_dims=[8],
        spib_n_states=2, spib_refine_rounds=0, warm_start=True, dropout_rate=0.1,
    )
    spib.fit(X, lengths, input_key=key)
    spib.fit(X, lengths, input_key=key)
    assert spib.last_fit_info["warm_started"] is True
    spib.dropout_rate = 0.3
    spib.fit(X, lengths, input_key=key)
    assert spib.last_fit_info["warm_started"] is False
    dropouts = [m.p for m in spib.fitted.modules() if isinstance(m, torch.nn.Dropout)]
    assert dropouts and all(p == pytest.approx(0.3) for p in dropouts)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_maxent_state_net_key_change_prevents_warm_start():
    lengths = [21, 20, 21]
    X = _random_walk(lengths)
    model = _vampnet_state_model()
    model.fit(X, lengths, input_key=("distances", (0, 1, 2, 3)))
    first = model.state_net
    model.fit(X, lengths, input_key=("distances", (4, 5, 6, 7)))  # same width
    assert model.last_fit_info["warm_started"] is False
    assert model.state_net is not first, "state net continued across an input change"
    second = model.state_net
    model.fit(X, lengths, input_key=("distances", (4, 5, 6, 7)))
    assert model.last_fit_info["warm_started"] is True
    assert model.state_net is second, "constant key: the state net must continue"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_warm_signature_from_1_1_checkpoint_still_warm_starts():
    """A model pickled by 1.1 stored the 7-field signature; its first 1.2 refit
    with unchanged inputs must still continue (the network's own n_states and
    dropout are the ones pickled with it)."""
    lengths = [21, 20, 21]
    X = _random_walk(lengths)
    key = ("distances", None)
    model = _vampnet_state_model()
    model.fit(X, lengths, input_key=key)
    model._warm_signature = tuple(model._warm_signature)[:7]
    model.fit(X, lengths, input_key=key)
    assert model.last_fit_info["warm_started"] is True
    # A 1.1 signature naming other inputs still does not.
    model._warm_signature = (
        model._warm_signature[0], model._warm_signature[1], ("phi_psi", None),
        *model._warm_signature[3:7],
    )
    model.fit(X, lengths, input_key=key)
    assert model.last_fit_info["warm_started"] is False


# --------------------------------------------------------------------------- #
# 2.7  Legacy / mismatched frame records
# --------------------------------------------------------------------------- #


def _records(iteration, lengths):
    return [
        {"iteration": iteration, "walker": w, "frame": f}
        for w, n in enumerate(lengths)
        for f in range(n)
    ]


@_with_filters
def test_legacy_record_dropped_with_warning(tmp_path, caplog):
    from trails_md.core import TrailsMDCore

    topology = _topology(tmp_path)
    core = TrailsMDCore(_core_config(tmp_path, topology))
    lens = [GMX_FRAMES, GMX_FRAMES, GMX_FRAMES]
    rows = sum(lens)
    rng = np.random.default_rng(0)

    def entry(it, frames):
        return {
            "projection": rng.normal(size=(rows, 2)),
            "features": rng.normal(size=(rows, 10)),
            "frames": frames,
        }

    core.history = {
        0: entry(0, _records(0, lens)),  # current format
        1: entry(1, None),  # legacy: no records
        2: entry(2, _records(2, lens)[:-1]),  # mismatched count
        3: entry(3, _records(3, lens)),
    }
    with caplog.at_level(logging.WARNING):
        trajs = core._collect_msm_trajectories()
        core._restore_feature_memory_from_history()

    # Only the two well-recorded entries contribute, walker by walker.
    assert [len(t) for t in trajs] == [GMX_FRAMES] * 6
    assert len(core.feature_memory) == 2
    assert core.feature_segment_lengths == [lens, lens]
    np.testing.assert_array_equal(core.feature_memory[1], core.history[3]["features"])
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    for it in (1, 2):
        assert any(
            f"iteration {it}" in m and "frame records" in m and "dropped" in m for m in warned
        ), warned
