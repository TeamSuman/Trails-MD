"""Phase 2 hardening guards: strict config keys and run-directory reuse."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trails_md.config import TrailsMDConfig  # noqa: E402
from trails_md.core import TrailsMDCore  # noqa: E402


def minimal_config_dict(tmp_path):
    return {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "openmm"},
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
    # A refused run must leave the directory untouched.
    assert not (tmp_path / "output.log").exists()
    assert not (tmp_path / "checkpoints").exists()


def test_resume_allowed_in_used_outdir(tmp_path):
    (tmp_path / "iter_0").mkdir()
    core = make_core(outdir=tmp_path, resume=True)
    assert core.outdir == tmp_path


def test_fresh_run_allowed_in_empty_outdir(tmp_path):
    core = make_core(outdir=tmp_path, resume=False)
    assert core.outdir == tmp_path


class _Reached(Exception):
    pass


def _stop_after_construction(monkeypatch):
    def boom(self):
        raise _Reached

    monkeypatch.setattr(TrailsMDCore, "validate_preflight", boom)


def test_cli_run_without_resume_refuses_used_outdir(tmp_path, monkeypatch):
    from trails_md import cli

    _stop_after_construction(monkeypatch)
    (tmp_path / "iter_0").mkdir()
    # A completed iteration (its checkpoint). An iter_0 alone is a run that died in
    # iteration 0: cli.run moves it aside and starts (test_run_robustness).
    (tmp_path / "checkpoints" / "iter_0").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="iter_0"):
        cli.run(minimal_config_dict(tmp_path), iterations=1)
    assert (tmp_path / "iter_0").is_dir()


def test_cli_run_with_resume_passes_guard(tmp_path, monkeypatch):
    from trails_md import cli

    _stop_after_construction(monkeypatch)
    (tmp_path / "iter_0").mkdir()
    for resume in ("latest", 0):
        with pytest.raises(_Reached):  # got past the guard into preflight
            cli.run(minimal_config_dict(tmp_path), iterations=1, resume=resume)
