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
    """Record every subprocess.run; mdrun "writes" its -x trajectory so the engine
    runs to completion (no exception to tolerate)."""
    calls = []

    def fake_run(cmd, **kwargs):
        cmd = list(cmd)
        calls.append((cmd, kwargs))
        if "mdrun" in cmd:
            Path(cmd[cmd.index("-x") + 1]).write_bytes(b"xtc")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_launcher_prefixes_mdrun_only(tmp_path, monkeypatch):
    for var in ("TRAILS_MD_HEAD_HOST", "TRAILS_MD_HEAD_CORES", "TRAILS_MD_HEAD_NODE_CPUS"):
        monkeypatch.delenv(var, raising=False)  # no head-core prefix on mdrun
    engine = _prepared_engine(
        tmp_path, gromacs_mdrun_launcher=LAUNCHER, gromacs_mdrun_ntomp=48
    )
    calls = _capture_calls(monkeypatch)
    traj = tmp_path / "out" / "traj.xtc"
    # Drive the engine through the same entry point the walkers use.
    ok = engine.run_production(
        run_index=0,
        start_coords=str(tmp_path / "start.gro"),
        steps=10,
        traj_out=traj,
        stride=5,
        device_index=0,
    )
    assert ok is True and traj.read_bytes() == b"xtc"
    cmds = [c for c, _ in calls]
    assert len(cmds) == 2, cmds
    grompp, mdrun = cmds
    # grompp: the bare executable, no launcher word anywhere in the command.
    assert grompp[:2] == ["gmx", "grompp"]
    assert not set(LAUNCHER) & set(grompp), grompp
    # mdrun: exactly the launcher, then gmx mdrun, once; -ntomp 48 as a pair.
    assert mdrun[: len(LAUNCHER) + 2] == LAUNCHER + ["gmx", "mdrun"]
    assert mdrun.count("srun") == 1 and mdrun.count("mdrun") == 1
    i = mdrun.index("-ntomp")
    assert mdrun[i + 1] == "48"
    assert mdrun[mdrun.index("-s") + 1] == grompp[grompp.index("-o") + 1]  # its tpr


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


def _water_tpr(tmp_path, gmx: str, edge_nm: float = 3.0):
    """A real .tpr + .gro of SPC water (gmx solvate + grompp)."""
    import os

    gro = tmp_path / "w.gro"
    env = dict(os.environ)
    subprocess.run(
        [gmx, "solvate", "-cs", "spc216.gro", "-box", *[str(edge_nm)] * 3, "-o", str(gro)],
        check=True, capture_output=True, cwd=tmp_path, env=env,
    )
    n_atoms = int(gro.read_text().splitlines()[1])
    top = tmp_path / "w.top"
    top.write_text(
        '#include "oplsaa.ff/forcefield.itp"\n#include "oplsaa.ff/spc.itp"\n'
        f"[ system ]\nwater\n[ molecules ]\nSOL {n_atoms // 3}\n"
    )
    mdp = tmp_path / "w.mdp"
    mdp.write_text("integrator = md\nnsteps = 0\ncutoff-scheme = Verlet\n")
    tpr = tmp_path / "w.tpr"
    subprocess.run(
        [gmx, "grompp", "-f", str(mdp), "-c", str(gro), "-p", str(top), "-o", str(tpr),
         "-po", str(tmp_path / "mdout.mdp"), "-maxwarn", "5"],
        check=True, capture_output=True, cwd=tmp_path, env=env,
    )
    return tpr, gro, n_atoms


def test_density_tpr_plus_gro(tmp_path, monkeypatch):
    """Item 4.5: the TPR (masses) + GRO (box) path on real GROMACS files, built in
    the test whenever gmx is on PATH (it is in the project env)."""
    import shutil

    import MDAnalysis as mda

    from trails_md.preflight import density_g_cm3

    gmx = shutil.which("gmx")
    if gmx is None:
        pytest.skip("gmx not on PATH")
    tpr, gro, n_atoms = _water_tpr(tmp_path, gmx)
    masses = mda.Universe(str(tpr)).atoms.masses
    assert len(masses) == n_atoms and masses.sum() > 0
    box = mda.Universe(str(gro)).dimensions
    assert np.allclose(box, [30, 30, 30, 90, 90, 90], atol=1e-3)
    expect = masses.sum() / (box[0] * box[1] * box[2]) * 1.66053906660  # u/A^3 -> g/cm^3
    d = density_g_cm3(tpr, gro)
    assert d == pytest.approx(expect, rel=1e-6)
    assert 0.9 < d < 1.1, d

    # The same masses in a box 5 % longer per edge (the stale-box signature):
    # ~14 % less dense, refused by the start-up check.
    u = mda.Universe(str(gro))
    u.dimensions = [31.5, 31.5, 31.5, 90, 90, 90]
    big = tmp_path / "big.gro"
    u.atoms.write(str(big))
    assert density_g_cm3(tpr, big) == pytest.approx(d / 1.05**3, rel=1e-3)
    monkeypatch.setattr(TrailsMDCore, "_validate_engine_preflight", lambda s, e: None)
    monkeypatch.setattr(TrailsMDCore, "_validate_sampling_settings", lambda s, e: None)
    cfg = _core_config(tmp_path, big, {"topology": str(tpr), "min": 0.95, "max": 1.05})
    with pytest.raises(ValueError, match="0.95"):
        TrailsMDCore(cfg, resume=True).validate_preflight()
    cfg = _core_config(tmp_path, gro, {"topology": str(tpr), "min": 0.95, "max": 1.05})
    TrailsMDCore(cfg, resume=True).validate_preflight()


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
