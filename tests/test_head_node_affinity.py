"""Head-node core sharing (1.2.0 item 1.4): optional head pinning and the MD-time probe.

In multi-node runs one or two walkers share the head node with the TRAILS-MD head
process (the Python driver, its walker pool, grompp and the srun clients). The
overhead diagnosis measured +41 % MD time on one head-node walker when a single
unpinned busy process shares its cores. 1.2.0 logs, once per iteration, what the
head node does during MD and, with ``execution.head_process_cores``, pins the head
side to those cores and gives the head-node walkers the rest. The default (None)
must make no affinity call and leave the mdrun command line exactly as before.
"""

from __future__ import annotations

import logging
import os
import socket
import stat
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(
    not (hasattr(os, "sched_setaffinity") and os.path.isdir("/proc/self/task")),
    reason="Linux affinity API and /proc required",
)

_FILTERS = [
    pytest.mark.filterwarnings("ignore:Reader has no dt information:UserWarning"),
    pytest.mark.filterwarnings("ignore:builtin type .* has no __module__:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning"),
]

ENV_KEYS = ("TRAILS_MD_HEAD_HOST", "TRAILS_MD_HEAD_CORES", "TRAILS_MD_HEAD_NODE_CPUS")


def _with_filters(fn):
    for mark in _FILTERS:
        fn = mark(fn)
    return fn


def _core_config(tmp_path, topology, **execution):
    from tests.test_segment_lengths import STEP, STRIDE

    cfg = {
        "system": {
            "conf_file": str(topology),
            "top_file": str(topology),
            "trajectory_topology_file": str(topology),
        },
        "engine": {"md_engine": "gromacs"},
        "spawning": {"spawn_scheme": "density", "walker": 3, "step": STEP, "stride": STRIDE},
        "space_mode": "tica",
        "adaptive_model": {"lagtime": 2, "latent_dim": 2},
        "outdir": str(tmp_path / "run"),
    }
    if execution:
        cfg["execution"] = dict(execution)
    return cfg


def _recording_runner(topology, seen):
    """Fake run_iteration_parallel that records the head's state during 'MD'."""
    from tests.test_segment_lengths import GMX_FRAMES, _fake_gromacs_runner

    inner = _fake_gromacs_runner(topology, GMX_FRAMES, [True, True, True])

    def runner(**kwargs):
        seen["env"] = {k: os.environ.get(k) for k in ENV_KEYS}
        seen["calls_at_md"] = len(seen["calls"])
        return inner(**kwargs)

    return runner


def _fake_affinity(monkeypatch, node_cpus):
    calls = []

    def fake_get(pid):
        return set(node_cpus)

    def fake_set(pid, cpus):
        calls.append((pid, set(cpus)))

    monkeypatch.setattr(os, "sched_getaffinity", fake_get)
    monkeypatch.setattr(os, "sched_setaffinity", fake_set)
    return calls


# --------------------------------------------------------------------------- core


@_with_filters
def test_head_process_pinned_when_configured(tmp_path, monkeypatch):
    import trails_md.core as core_mod
    from tests.test_segment_lengths import _write_topology
    from trails_md.core import TrailsMDCore

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    calls = _fake_affinity(monkeypatch, range(48))
    seen = {"calls": calls}
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _recording_runner(topology, seen))

    core = TrailsMDCore(_core_config(tmp_path, topology, head_process_cores="0-1"))
    core.run_iteration([None, None, None])

    during = calls[: seen["calls_at_md"]]
    after = calls[seen["calls_at_md"] :]
    # Every head thread is pinned to the head cores before any walker starts ...
    assert during, "head process was not pinned before MD"
    assert all(cpus == {0, 1} for _, cpus in during), during
    tids = {int(t) for t in os.listdir("/proc/self/task")}
    assert {pid for pid, _ in during} & tids, "pinned pids are not this process' threads"
    # ... and gets the whole node back for the analysis afterwards.
    assert after and all(cpus == set(range(48)) for _, cpus in after), after
    # The node side learns which host and cores belong to the head.
    assert seen["env"] == {
        "TRAILS_MD_HEAD_HOST": socket.gethostname().split(".")[0],
        "TRAILS_MD_HEAD_CORES": "0-1",
        "TRAILS_MD_HEAD_NODE_CPUS": "0-47",
    }
    assert all(os.environ.get(k) is None for k in ENV_KEYS)


@_with_filters
def test_default_path_makes_no_affinity_call(tmp_path, monkeypatch, caplog):
    import trails_md.core as core_mod
    from tests.test_segment_lengths import _write_topology
    from trails_md.core import TrailsMDCore

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    calls = _fake_affinity(monkeypatch, range(48))
    seen = {"calls": calls}
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _recording_runner(topology, seen))

    core = TrailsMDCore(_core_config(tmp_path, topology))
    assert core.config.execution.head_process_cores is None
    with caplog.at_level(logging.DEBUG):
        out = core.run_iteration([None, None, None])
        core.run_iteration(out["walkers"])
    assert calls == []
    assert seen["env"] == {k: None for k in ENV_KEYS}
    # The probe still reports, once per iteration: INFO the first time, DEBUG after.
    lines = [r for r in caplog.records if "Head node" in r.getMessage()]
    assert len(lines) == 2, [r.getMessage() for r in lines]
    assert lines[0].levelno == logging.INFO
    assert lines[1].levelno in (logging.DEBUG, logging.INFO)
    msg = lines[0].getMessage()
    assert "affinity 0-47" in msg and "threads" in msg and "head_process_cores=None" in msg


def test_head_process_cores_validated():
    from pydantic import ValidationError

    from trails_md.config import TrailsMDConfig

    base = {
        "system": {"conf_file": "a.gro", "top_file": "a.top"},
        "engine": {"md_engine": "gromacs"},
        "spawning": {"spawn_scheme": "density", "walker": 1, "step": 10, "stride": 5},
    }
    cfg = TrailsMDConfig(**base, execution={"head_process_cores": "0-1,5"})
    assert cfg.execution.head_process_cores == "0-1,5"
    assert TrailsMDConfig(**base).execution.head_process_cores is None
    for bad in ("", "1-0", "a", "0-1-2", "-1"):
        with pytest.raises(ValidationError):
            TrailsMDConfig(**base, execution={"head_process_cores": bad})
    with pytest.raises(ValidationError, match="gromacs"):
        TrailsMDConfig(
            system=base["system"],
            spawning=base["spawning"],
            engine={"md_engine": "openmm"},
            execution={"head_process_cores": "0"},
        )


def test_pin_refuses_cores_outside_or_all_of_the_head_set(monkeypatch):
    from trails_md.execution.head_node import HeadCorePin

    _fake_affinity(monkeypatch, range(4))
    with pytest.raises(ValueError, match="not in"):
        HeadCorePin("3-5").__enter__()
    with pytest.raises(ValueError, match="leave"):
        HeadCorePin("0-3").__enter__()


# ------------------------------------------------------------------ mdrun command


def _fake_gmx(tmp_path):
    """A gmx that records argv, OMP_NUM_THREADS and its CPU set, and fakes outputs."""
    rec = tmp_path / "argv.txt"
    fake = tmp_path / "gmx"
    fake.write_text(
        "#!/bin/bash\n"
        f'if [ "$1" = mdrun ]; then printf "%s\\n" "$@" > {rec};\n'
        f'  echo "OMP=${{OMP_NUM_THREADS:-}}" >> {rec};\n'
        f"  awk '/^Cpus_allowed_list/ {{print \"CPUS=\" $2}}' /proc/self/status >> {rec}; fi\n"
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in -o|-x|-c|-e|-g) touch "$2";; esac; shift\n'
        "done\n"
        "exit 0\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    top = tmp_path / "a.top"
    gro = tmp_path / "a.gro"
    top.write_text("; top\n")
    gro.write_text("t\n1\n    1ALA     CA    1   0.000   0.000   0.000\n   1.0 1.0 1.0\n")
    return fake, rec, gro, top


def _run_engine(tmp_path, fake, gro, top, **kw):
    from trails_md.engines.gromacs import GromacsEngine

    engine = GromacsEngine(gromacs_executable=str(fake), **kw)
    engine.prepare(conf=gro, top=top)
    ok = engine.run_production(
        run_index=2,
        start_coords=str(gro),
        steps=10,
        traj_out=tmp_path / "iter_3" / "iteration_3_2.xtc",
        stride=5,
        device_index=-1,
    )
    assert ok is True


def test_default_mdrun_command_unchanged(tmp_path, monkeypatch):
    import trails_md.engines.gromacs as gmx_mod

    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    commands = []
    real_run = subprocess.run

    def spy(cmd, *a, **kw):
        commands.append(list(cmd))
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(gmx_mod.subprocess, "run", spy)
    fake, rec, gro, top = _fake_gmx(tmp_path)
    launcher = ["env", "X_LAUNCH=1"]
    _run_engine(
        tmp_path, fake, gro, top,
        gromacs_mdrun_ntomp=4, gromacs_mdrun_pin="on", gromacs_mdrun_launcher=launcher,
    )
    d = tmp_path / "iter_3"
    mdrun = [c for c in commands if "mdrun" in c]
    # Exactly the 1.1 command line: launcher, then gmx itself (no wrapper in between).
    assert mdrun == [[
        *launcher, str(fake),
        "mdrun", "-s", str(d / "_run_2.tpr"), "-x", str(d / "_traj_2.xtc"),
        "-c", str(d / "_final_2.gro"), "-e", str(d / "_run_2.edr"),
        "-g", str(d / "_run_2.log"), "-cpo", str(d / "_state_2.cpt"),
        "-ntmpi", "1", "-ntomp", "4", "-pin", "on",
    ]]
    assert rec.read_text().splitlines()[:-2] == mdrun[0][3:]


def _contiguous_allowed():
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2 or allowed[-1] - allowed[0] + 1 != len(allowed):
        pytest.skip(f"needs >= 2 contiguous allowed CPUs, have {allowed}")
    return allowed


def test_head_node_walker_gets_remaining_cores(tmp_path, monkeypatch):
    """End to end through the node-side wrapper: same host -> head cores excluded."""
    from trails_md.engines.head_cores_exec import format_cpu_list

    allowed = _contiguous_allowed()
    head = allowed[0]
    monkeypatch.setenv("TRAILS_MD_HEAD_HOST", socket.gethostname().split(".")[0])
    monkeypatch.setenv("TRAILS_MD_HEAD_CORES", str(head))
    monkeypatch.setenv("TRAILS_MD_HEAD_NODE_CPUS", format_cpu_list(allowed))
    fake, rec, gro, top = _fake_gmx(tmp_path)
    _run_engine(
        tmp_path, fake, gro, top, gromacs_mdrun_ntomp=len(allowed), gromacs_mdrun_pin="on"
    )
    argv = rec.read_text().splitlines()
    n = len(allowed) - 1
    assert argv[argv.index("-ntomp") + 1] == str(n)
    assert argv[argv.index("-pinoffset") + 1] == str(head + 1)
    assert argv[argv.index("-pinstride") + 1] == "1"
    assert f"OMP={n}" in argv
    assert f"CPUS={format_cpu_list(allowed[1:])}" in argv


def test_other_host_walker_untouched(tmp_path, monkeypatch):
    allowed = _contiguous_allowed()
    monkeypatch.setenv("TRAILS_MD_HEAD_HOST", "not-this-host")
    monkeypatch.setenv("TRAILS_MD_HEAD_CORES", str(allowed[0]))
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    fake, rec, gro, top = _fake_gmx(tmp_path)
    _run_engine(tmp_path, fake, gro, top, gromacs_mdrun_ntomp=3, gromacs_mdrun_pin="on")
    argv = rec.read_text().splitlines()
    assert argv[argv.index("-ntomp") + 1] == "3"
    assert "-pinoffset" not in argv
    assert "OMP=" in argv


# ------------------------------------------------------------- wrapper (pure)


def test_wrapper_rewrites_mdrun_node_args():
    """Two walkers per node, head on 0-1: the step on 0-23 shrinks, 24-47 is as before."""
    from trails_md.engines.head_cores_exec import (
        parse_cpu_list,
        rewrite_mdrun_args,
        walker_cpus,
    )

    head = parse_cpu_list("0-1")
    node = parse_cpu_list("0-47")
    # mdrun_node.sh appends "-pinoffset <first core> -pinstride 1" after the wrapper.
    cmd = ["gmx", "mdrun", "-ntmpi", "1", "-ntomp", "24", "-pin", "on",
           "-pinoffset", "0", "-pinstride", "1"]
    cpus = walker_cpus(set(range(0, 24)), head, node)
    assert cpus == set(range(2, 24))
    new, n = rewrite_mdrun_args(cmd, cpus)
    assert n == 22
    assert new == ["gmx", "mdrun", "-ntmpi", "1", "-ntomp", "22", "-pin", "on",
                   "-pinoffset", "2", "-pinstride", "1"]

    cpus = walker_cpus(set(range(24, 48)), head, node)
    assert cpus == set(range(24, 48))
    new, n = rewrite_mdrun_args(cmd[:-4] + ["-pinoffset", "24", "-pinstride", "1"], cpus)
    assert n == 24
    assert new[new.index("-pinoffset") + 1] == "24" and new[new.index("-ntomp") + 1] == "24"

    # A walker started locally inherits the head pin: it gets the node minus the head.
    assert walker_cpus({0, 1}, head, node) == set(range(2, 48))
    # No -ntomp given: one thread per remaining core (per thread-MPI rank).
    new, n = rewrite_mdrun_args(["gmx", "mdrun", "-ntmpi", "2"], set(range(2, 24)))
    assert n == 11 and new[-2:] == ["-ntomp", "11"]
    # Without -pin on, only the thread count and the CPU set change.
    new, _ = rewrite_mdrun_args(["gmx", "mdrun", "-ntomp", "24"], set(range(2, 24)))
    assert "-pinoffset" not in new
    with pytest.raises(ValueError, match="contiguous"):
        rewrite_mdrun_args(cmd, {2, 3, 5})
    assert parse_cpu_list("0-1,4,6-7") == {0, 1, 4, 6, 7}


def test_wrapper_main_execs_unchanged_off_the_head_host(monkeypatch):
    import trails_md.engines.head_cores_exec as wrap

    monkeypatch.setenv("TRAILS_MD_HEAD_HOST", "elsewhere")
    monkeypatch.setenv("TRAILS_MD_HEAD_CORES", "0-1")
    calls = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda *a: calls.append(a))
    monkeypatch.setattr(os, "execvp", lambda f, a: calls.append(("exec", f, list(a))))
    wrap.main(["wrap", "gmx", "mdrun", "-ntomp", "24"])
    assert calls == [("exec", "gmx", ["gmx", "mdrun", "-ntomp", "24"])]


# ---------------------------------------------------------------------- probe


def test_probe_reports_head_walkers_and_busy_process(tmp_path):
    """The instrument names a busy process on the node and the walker's cores."""
    from trails_md.execution.head_node import HeadNodeProbe

    fake = tmp_path / "gmx"
    fake.write_text("#!/bin/bash\nsleep 8\ntrue\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "iter_3" / "_run_7.log"
    gmx = subprocess.Popen([str(fake), "mdrun", "-ntomp", "1", "-g", str(log)])
    spin = subprocess.Popen([sys.executable, "-c", "import time\nt=time.time()\nwhile time.time()-t<8: pass"])
    try:
        probe = HeadNodeProbe(head_cores=None, settle=0.2, window=2.0, poll=0.1)
        probe.start()
        time.sleep(3.5)
        rep = probe.stop()
    finally:
        gmx.kill()
        spin.kill()
    assert rep["affinity"] == _fmt(os.sched_getaffinity(0))
    assert rep["threads"] >= 1
    assert rep["window_s"] == pytest.approx(2.0, abs=0.5)
    walkers = {w["walker"]: w for w in rep["walkers"]}
    assert 7 in walkers, rep["walkers"]
    assert walkers[7]["cpus"] == _fmt(os.sched_getaffinity(gmx.pid))
    busy = {p["pid"]: p for p in rep["busiest"]}
    assert spin.pid in busy, rep["busiest"]
    assert busy[spin.pid]["cores"] > 0.5
    assert rep["slow"] is True
    text = HeadNodeProbe.describe(rep, iteration=3)
    assert "Head node" in text and f"[{spin.pid}]" in text and "w7 cpus" in text


def _fmt(cpus):
    from trails_md.engines.head_cores_exec import format_cpu_list

    return format_cpu_list(cpus)
