"""Phase 2 hardening guards: strict config keys and run-directory reuse."""

from __future__ import annotations

import warnings

import pytest
from pydantic import ValidationError

warnings.filterwarnings("ignore")

from trails_md.config import TrailsMDConfig  # noqa: E402
from trails_md.core import TrailsMDCore  # noqa: E402


def minimal_config_dict(tmp_path):
    return {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "gromacs"},
        "spawning": {"spawn_scheme": "density"},
        "outdir": str(tmp_path),
    }


def make_core(outdir, resume):
    cfg = minimal_config_dict(outdir)
    return TrailsMDCore(cfg, resume=resume)


def test_unknown_top_level_key_rejected(tmp_path):
    cfg = minimal_config_dict(tmp_path)
    cfg["retrain_frequency"] = 5
    with pytest.raises(ValidationError, match="retrain_frequency"):
        TrailsMDConfig(**cfg)


def test_unknown_nested_key_rejected(tmp_path):
    cfg = minimal_config_dict(tmp_path)
    cfg["spawning"]["walkers"] = 8
    with pytest.raises(ValidationError, match="walkers"):
        TrailsMDConfig(**cfg)


def test_fresh_run_refuses_used_outdir(tmp_path):
    (tmp_path / "iter_0").mkdir()
    with pytest.raises(FileExistsError, match="iter_0"):
        make_core(outdir=tmp_path, resume=False)


def test_resume_allowed_in_used_outdir(tmp_path):
    (tmp_path / "iter_0").mkdir()
    core = make_core(outdir=tmp_path, resume=True)
    assert core.outdir == tmp_path


def test_fresh_run_allowed_in_empty_outdir(tmp_path):
    core = make_core(outdir=tmp_path, resume=False)
    assert core.outdir == tmp_path
