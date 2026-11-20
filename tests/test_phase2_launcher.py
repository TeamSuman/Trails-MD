"""srun launcher prefix for mdrun, and the start-up density check."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from trails_md.config import TrailsMDConfig
from trails_md.core import TrailsMDCore
from trails_md.engines.gromacs import GromacsEngine

LAUNCHER = ["srun", "--nodes=1", "--ntasks=1", "--cpus-per-task=48", "--exact", "--cpu-bind=cores"]

ADK_DIR = Path("/scratch/suman/Suman/Project_Trails-MD/Data/revision/adk_pacs/build")


# ---------------------------------------------------------------- launcher
def _prepared_engine(tmp_path, **kw):
    for name in ("start.gro", "topol.top"):
        (tmp_path / name).write_text("x")
    engine = GromacsEngine(**kw)
    engine.topology_file = tmp_path / "topol.top"
    engine.start_coords_file = tmp_path / "start.gro"
    return engine


def _capture_calls(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_launcher_prefixes_mdrun_only(tmp_path, monkeypatch):
    engine = _prepared_engine(
        tmp_path, gromacs_mdrun_launcher=LAUNCHER, gromacs_mdrun_ntomp=48
    )
    calls = _capture_calls(monkeypatch)
    # Drive the engine through the same entry point the walkers use.
    try:
        engine.run_production(
            run_index=0,
            start_coords=str(tmp_path / "start.gro"),
            steps=10,
            traj_out=tmp_path / "out" / "traj.xtc",
            stride=5,
            device_index=0,
        )
    except Exception:  # post-processing of fake outputs may fail; the calls matter
        pass
    cmds = [c for c, _ in calls]
    assert cmds[0][:2] == ["gmx", "grompp"]
    assert cmds[1][: len(LAUNCHER) + 2] == LAUNCHER + ["gmx", "mdrun"]
    assert "-ntomp" in cmds[1] and "48" in cmds[1]
    assert not any(c[0] == "srun" for c in cmds if c[1] == "grompp")


def test_launcher_default_is_empty_and_reaches_engine_from_config(tmp_path):
    engine = GromacsEngine()
    assert engine.gromacs_mdrun_launcher == []
    cfg = TrailsMDConfig(
        system={"conf_file": "a.gro", "top_file": "a.top"},
        engine={"md_engine": "gromacs", "gromacs_mdrun_launcher": LAUNCHER},
        spawning={"spawn_scheme": "density"},
        outdir=str(tmp_path),
    )
    kwargs = {k: v for k, v in cfg.engine.model_dump().items() if k != "md_engine"}
    assert GromacsEngine(**kwargs).gromacs_mdrun_launcher == LAUNCHER


# ----------------------------------------------------------------- density
def _water_box(tmp_path, edge_nm=3.0, density=0.997):
    """Synthetic water: N waters (O+2H, 18.015 u) filling an edge_nm cube."""
    import MDAnalysis as mda

    n_wat = int(round(density * (edge_nm * 10) ** 3 * 0.6022140857 / 18.01528))
    n = 3 * n_wat
    u = mda.Universe.empty(
        n, n_residues=n_wat, atom_resindex=np.repeat(np.arange(n_wat), 3),
        trajectory=True,
    )
    u.add_TopologyAttr("name", ["OW", "HW1", "HW2"] * n_wat)
    u.add_TopologyAttr("resname", ["SOL"] * n_wat)
    u.add_TopologyAttr("masses", [15.9994, 1.008, 1.008] * n_wat)
    u.atoms.positions = np.random.default_rng(0).uniform(0, edge_nm * 10, (n, 3))
    u.dimensions = [edge_nm * 10] * 3 + [90, 90, 90]
    gro = tmp_path / "water.gro"
    u.atoms.write(str(gro))
    return gro, u


def test_density_of_known_box(tmp_path):
    from trails_md.preflight import density_g_cm3

    gro, u = _water_box(tmp_path)
    # Topology = a .pdb carrying elements (masses guessed from them).
    pdb = tmp_path / "water.pdb"
    u.atoms.write(str(pdb))
    assert density_g_cm3(pdb, gro) == pytest.approx(0.997, abs=0.01)


def test_density_triclinic_uses_box_volume(tmp_path):
    from trails_md.preflight import density_g_cm3
    import MDAnalysis as mda

    gro, u = _water_box(tmp_path)
    base = density_g_cm3(gro, gro)
    u.dimensions = [30, 30, 30, 90, 90, 60]  # volume scales by sin(60)
    tri = tmp_path / "tri.gro"
    u.atoms.write(str(tri))
    assert density_g_cm3(gro, tri) == pytest.approx(base / np.sin(np.pi / 3), rel=1e-3)


def test_density_no_box_raises(tmp_path):
    from trails_md.preflight import density_g_cm3

    gro, u = _water_box(tmp_path)
    nobox = tmp_path / "nobox.pdb"
    u.dimensions = None
    u.atoms.write(str(nobox))
    with pytest.raises(ValueError, match="box"):
        density_g_cm3(gro, nobox)


def _core_config(tmp_path, gro, check):
    top = tmp_path / "t.top"
    top.write_text("x")
    return {
        "system": {
            "conf_file": str(gro),
            "top_file": str(top),
            "density_check": check,
        },
        "engine": {"md_engine": "openmm"},
        "spawning": {"spawn_scheme": "density"},
        "outdir": str(tmp_path / "out"),
    }


def test_density_out_of_range_refuses_start(tmp_path, monkeypatch):
    gro, _ = _water_box(tmp_path)
    # real preflight needs engine files; isolate it to the density check
    monkeypatch.setattr(TrailsMDCore, "_validate_engine_preflight", lambda s, e: None)
    monkeypatch.setattr(TrailsMDCore, "_validate_sampling_settings", lambda s, e: None)
    bad = _core_config(tmp_path, gro, {"topology": str(gro), "min": 1.2, "max": 1.4})
    core = TrailsMDCore(bad, resume=False)
    with pytest.raises(ValueError, match=r"0\.99.*1\.2.*1\.4|1\.2.*1\.4"):
        core.validate_preflight()
    assert not list((tmp_path / "out").glob("iter_*"))

    ok = _core_config(tmp_path, gro, {"topology": str(gro), "min": 0.97, "max": 1.05})
    TrailsMDCore(ok, resume=True).validate_preflight()


def test_density_check_runs_on_resume_and_logs(tmp_path, monkeypatch, caplog):
    import logging

    gro, _ = _water_box(tmp_path)
    monkeypatch.setattr(TrailsMDCore, "_validate_engine_preflight", lambda s, e: None)
    monkeypatch.setattr(TrailsMDCore, "_validate_sampling_settings", lambda s, e: None)
    bad = _core_config(tmp_path, gro, {"topology": str(gro), "min": 1.2, "max": 1.4})
    with pytest.raises(ValueError):
        TrailsMDCore(bad, resume=True).validate_preflight()
    ok = _core_config(tmp_path, gro, {"topology": str(gro), "min": 0.97, "max": 1.05})
    with caplog.at_level(logging.INFO):
        TrailsMDCore(ok, resume=True).validate_preflight()
    assert "g/cm" in caplog.text and "box" in caplog.text.lower()


@pytest.mark.skipif(
    not (ADK_DIR / "adk_prod.tpr").exists() or not (ADK_DIR / "adk.gro").exists(),
    reason="stale-box ADK inputs not present",
)
def test_stale_adk_box_is_refused(tmp_path, monkeypatch):
    from trails_md.preflight import density_g_cm3

    d = density_g_cm3(ADK_DIR / "adk_prod.tpr", ADK_DIR / "adk.gro")
    print("ADK stale density", d)
    assert d < 0.97
    monkeypatch.setattr(TrailsMDCore, "_validate_engine_preflight", lambda s, e: None)
    monkeypatch.setattr(TrailsMDCore, "_validate_sampling_settings", lambda s, e: None)
    cfg = _core_config(
        tmp_path,
        ADK_DIR / "adk.gro",
        {"topology": str(ADK_DIR / "adk_prod.tpr"), "min": 0.97, "max": 1.05},
    )
    with pytest.raises(ValueError, match="0.97"):
        TrailsMDCore(cfg, resume=True).validate_preflight()
