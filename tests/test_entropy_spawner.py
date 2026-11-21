"""``spawn_scheme: entropy`` (MaxEnt VAMPNet, Kleiman & Shukla, JCTC 2023).

Seeds are the frames of highest Shannon entropy of the VAMPNet soft state
assignment, over the full history, without a grid. The existing VAMPNet lobe of
TRAILS-MD outputs a continuous ``latent_dim`` coordinate (deeptime ``MLP``, no
softmax), so the state probabilities come from a separate softmax network of
``vampnet_n_states`` outputs, trained only when the entropy spawner is in use;
the 2-D lobe of the ``vampnet`` arm is trained exactly as before.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip("deeptime")
pytest.importorskip("torch")

from tests.test_phase2_resume import _config, _runner, _use_runner  # noqa: E402
from tests.test_segment_lengths import _write_topology  # noqa: E402
from trails_md.spawners.entropy import (  # noqa: E402
    EntropySpawner,
    select_max_entropy,
    shannon_entropy,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]


@pytest.fixture
def topology(tmp_path):
    path = tmp_path / "top.pdb"
    _write_topology(path)
    return path


def test_entropy_spawner_picks_highest_entropy():
    probs = np.array([[1.0, 0.0], [0.5, 0.5], [0.9, 0.1]])
    spawner = EntropySpawner()
    spawner.state_probabilities = probs
    assert spawner.sample(np.zeros((3, 2)), 1) == [1]
    assert select_max_entropy(probs, 2).tolist() == [1, 2]
    h = shannon_entropy(probs)
    np.testing.assert_allclose(h[1], np.log(2))
    assert 0 <= h[0] < 1e-9  # clipped at 1e-12, natural log


def test_entropy_spawner_requires_vampnet(tmp_path):
    from trails_md.config import TrailsMDConfig

    base = {
        "system": {"conf_file": "a.pdb", "top_file": "a.pdb"},
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "entropy"},
        "outdir": str(tmp_path / "x"),
    }
    with pytest.raises(ValidationError, match="entropy"):
        TrailsMDConfig(**{**base, "space_mode": "tica"})
    cfg = TrailsMDConfig(**{**base, "space_mode": "vampnet"})
    assert cfg.adaptive_model.vampnet_n_states == 8
    with pytest.raises(ValidationError):
        TrailsMDConfig(
            **{**base, "space_mode": "vampnet", "adaptive_model": {"vampnet_n_states": 1}}
        )


def test_entropy_spawner_without_replacement_and_fallback():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=50)
    picks = select_max_entropy(probs, 10)
    assert len(set(picks.tolist())) == 10  # without replacement
    h = shannon_entropy(probs)
    assert set(picks.tolist()) == set(np.argsort(-h)[:10].tolist())
    # Fewer frames than walkers: every frame used, then reused in entropy order.
    few = select_max_entropy(probs[:3], 7)
    order = np.argsort(-shannon_entropy(probs[:3]), kind="stable")
    assert few.tolist() == np.resize(order, 7).tolist()


def test_entropy_spawner_refuses_misaligned_probabilities():
    spawner = EntropySpawner()
    spawner.state_probabilities = np.full((4, 2), 0.5)
    with pytest.raises(ValueError, match="aligned"):
        spawner.sample(np.zeros((3, 2)), 1)
    spawner.state_probabilities = None
    with pytest.raises(ValueError, match="state_probabilities"):
        spawner.sample(np.zeros((3, 2)), 1)


def _vampnet_data():
    rng = np.random.default_rng(11)
    t = np.linspace(0, 6, 60)
    segs = []
    for k in range(3):
        x = np.cumsum(rng.normal(0, 0.3, (60, 1)), axis=0)
        segs.append(np.hstack([x, np.sin(t + k)[:, None], rng.normal(0, 0.1, (60, 4))]))
    return np.vstack(segs).astype(np.float32)


def _vampnet_model(**extra):
    from trails_md.spaces.model import AdaptiveSpaceModel

    return AdaptiveSpaceModel(
        space_mode="vampnet",
        seed=3,
        lagtime=2,
        latent_dim=2,
        epochs=5,
        encoder_hidden_dims=[16, 8],
        batch_size=64,
        **extra,
    )


# Projection of the `vampnet` arm at commit f3de7ab (before the entropy spawner
# existed), same data, seed and hyper-parameters. Any change to how the 2-D lobe
# is built, seeded or trained moves these numbers.
GOLDEN_ROWS = [0, 17, 59, 60, 121, 179]
GOLDEN = np.array(
    [
        [-0.12820987, -0.34768602],
        [-0.11912823, -0.33325338],
        [-0.12457861, -0.3410036],
        [-0.12007666, -0.3289196],
        [-0.12857488, -0.33727473],
        [-0.14779557, -0.35350743],
    ]
)
GOLDEN_SUM = np.array([-23.68737, -63.990402])


@pytest.mark.parametrize("state_head", [False, True])
def test_vampnet_arm_numerically_unchanged(state_head):
    feats = _vampnet_data()
    m = _vampnet_model(vampnet_state_head=state_head)
    m.fit(feats, [60, 60, 60])
    p = np.asarray(m.project(feats), dtype=float)
    np.testing.assert_allclose(p[GOLDEN_ROWS], GOLDEN, atol=2e-6)
    np.testing.assert_allclose(p.sum(axis=0), GOLDEN_SUM, rtol=1e-5)
    assert (getattr(m, "state_net", None) is not None) is state_head


def test_state_probabilities_are_a_softmax():
    feats = _vampnet_data()
    m = _vampnet_model(vampnet_state_head=True, vampnet_n_states=5)
    m.fit(feats, [60, 60, 60])
    p = m.state_probabilities(feats)
    assert p.shape == (180, 5)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(p >= 0)
    np.testing.assert_array_equal(p, m.state_probabilities(feats))  # eval mode
    with pytest.raises(RuntimeError, match="state"):
        _vampnet_model().state_probabilities(feats)


def test_entropy_run_spawns_highest_entropy_frames(tmp_path, topology, monkeypatch):
    from trails_md.core import TrailsMDCore
    from trails_md.spawners.history import pooled_history_iterations

    cfg = _config(
        tmp_path,
        topology,
        space_mode="vampnet",
        spawning={"spawn_scheme": "entropy", "walker": 3, "step": 200, "stride": 10},
        adaptive_model={
            "lagtime": 2,
            "latent_dim": 2,
            "epochs": 2,
            "encoder_hidden_dims": [8],
            "vampnet_n_states": 3,
        },
        checkpoint_freq=1,
    )
    _use_runner(monkeypatch, _runner(topology, [21, 21, 21]))
    core = TrailsMDCore(cfg)
    walkers = [None] * 3
    for _ in range(3):
        walkers = core.run_iteration(walkers)["walkers"]

    # Recompute the pool the last spawn saw: iterations 0..1 plus the current one.
    pooled = pooled_history_iterations({k: core.history[k] for k in (0, 1)}, 2)
    feats = np.vstack(
        [np.asarray(core.history[k]["features"], dtype=float) for k in [*pooled, 2]]
    )
    probs = core.space_model.state_probabilities(feats)
    expected = np.argsort(-shannon_entropy(probs), kind="stable")[:3]
    assert list(core.history[2]["spawn_indices"]) == expected.tolist()

    # Resume: the state network comes back with the model pickle.
    resumed = TrailsMDCore(cfg, resume=True)
    resumed.restore_checkpoint(resumed.latest_checkpoint_iteration())
    np.testing.assert_array_equal(resumed.space_model.state_probabilities(feats), probs)
