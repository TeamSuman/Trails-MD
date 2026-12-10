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


# ------------------------------------------- probe: walker starvation and failures


def _report_with_walker(cores, threads=22, cpus="2-23", busy_cores=None):
    """Run the probe's report on a fixed sample: one head-node walker (pid 999001)
    that used ``cores`` over a 10 s window, and optionally one busy other process."""
    from trails_md.execution.head_node import HeadNodeProbe

    hz = os.sysconf("SC_CLK_TCK")
    dt = 10.0
    stat = {"comm": "gmx", "ppid": 1, "threads": threads, "cpu": 2}
    a = {999001: dict(stat, ticks=0)}
    b = {999001: dict(stat, ticks=int(round(cores * hz * dt)))}
    if busy_cores is not None:
        other = {"comm": "spin", "ppid": 1, "threads": 1, "cpu": 0}
        a[999002] = dict(other, ticks=0)
        b[999002] = dict(other, ticks=int(round(busy_cores * hz * dt)))
    probe = HeadNodeProbe(head_cores=None)
    probe._t0 = time.monotonic() - 100.0  # 100 s of MD, head idle
    t = os.times()
    probe._cpu0 = t.user + t.system
    probe._sample = {
        "a": a,
        "b": b,
        "dt": dt,
        "walkers": {999001: {"walker": 0, "pid": 999001, "cpus": cpus}},
    }
    return probe._report()


def test_probe_slow_when_a_head_node_walker_gets_fewer_cores_than_given():
    """(T5 review Minor 1) a head-node walker below 0.9 of the cores it was given
    (min(threads, CPUs in its set)) promotes the line to INFO, with nothing else busy."""
    from trails_md.execution.head_node import WALKER_MIN_CORE_FRACTION, HeadNodeProbe

    assert WALKER_MIN_CORE_FRACTION == 0.9
    # Real pin-run figure (job 259195): 21.89 of 22 cores -> not slow.
    assert _report_with_walker(21.89)["slow"] is False
    assert _report_with_walker(0.9 * 22 + 0.05)["slow"] is False
    starved = _report_with_walker(0.9 * 22 - 0.1)
    assert starved["slow"] is True
    assert starved["walkers"][0]["starved"] is True
    assert "starved" in HeadNodeProbe.describe(starved, iteration=5)
    # Given = min(threads, CPUs): 24 threads on 12 CPUs is judged against 12.
    assert _report_with_walker(11.5, threads=24, cpus="0-11")["slow"] is False
    assert _report_with_walker(10.0, threads=24, cpus="0-11")["slow"] is True
    # A busy non-walker process still promotes on its own.
    assert _report_with_walker(21.89, busy_cores=1.0)["slow"] is True


@_with_filters
@pytest.mark.parametrize("slow", [False, True])
def test_head_node_line_level_follows_slow(tmp_path, monkeypatch, caplog, slow):
    """(T5 review Minor 4) after the first iteration the line is DEBUG unless slow."""
    import trails_md.core as core_mod
    from tests.test_segment_lengths import _write_topology
    from trails_md.core import TrailsMDCore
    from trails_md.execution.head_node import HeadNodeProbe

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    real_report = HeadNodeProbe._report

    def fixed(self):
        rep = real_report(self)
        rep["slow"] = slow
        return rep

    monkeypatch.setattr(HeadNodeProbe, "_report", fixed)
    seen = {"calls": []}
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _recording_runner(topology, seen))
    core = TrailsMDCore(_core_config(tmp_path, topology))
    with caplog.at_level(logging.DEBUG):
        out = core.run_iteration([None, None, None])
        core.run_iteration(out["walkers"])
    lines = [r for r in caplog.records if "Head node" in r.getMessage()]
    assert [r.levelno for r in lines] == [
        logging.INFO,
        logging.INFO if slow else logging.DEBUG,
    ]


def test_probe_vanished_pid():
    """A process that exits between the /proc listing and the reads is skipped."""
    from trails_md.execution import head_node

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    pid = proc.pid
    assert not os.path.exists(f"/proc/{pid}")
    assert head_node._stat(pid) is None
    assert head_node._cpus_of(pid) == set()
    snap = {pid: {"comm": "gmx", "ppid": 1, "ticks": 0, "threads": 1, "cpu": 0}}
    assert head_node._walkers(snap, job_id=None) == {}


def test_probe_unreadable_proc_entries(monkeypatch):
    """Unreadable /proc entries (permission errors) give an empty report section,
    never an exception."""
    import builtins

    from trails_md.execution import head_node

    real_open = builtins.open

    def deny(path, *a, **k):
        if str(path).startswith("/proc/"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", deny)
    assert head_node._read("/proc/self/stat") is None
    assert head_node._stat(os.getpid()) is None
    assert head_node._snapshot() == {}
    probe = head_node.HeadNodeProbe(head_cores=None, settle=0.0, window=0.2, poll=0.05,
                                    fallback_after=0.2)
    probe.start()
    time.sleep(0.6)
    rep = probe.stop()
    assert rep["walkers"] == [] and rep["busiest"] == []
    assert rep["slow"] is False


@_with_filters
def test_probe_failure_never_stops_the_iteration(tmp_path, monkeypatch, caplog):
    """A probe whose report raises, or a describe that raises, logs and continues."""
    import trails_md.core as core_mod
    from tests.test_segment_lengths import _write_topology
    from trails_md.core import TrailsMDCore
    from trails_md.execution.head_node import HeadNodeProbe

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    def broken(self):
        raise OSError("/proc vanished")

    monkeypatch.setattr(HeadNodeProbe, "_report", broken)
    seen = {"calls": []}
    monkeypatch.setattr(core_mod, "run_iteration_parallel", _recording_runner(topology, seen))
    core = TrailsMDCore(_core_config(tmp_path, topology))
    with caplog.at_level(logging.DEBUG):
        out = core.run_iteration([None, None, None])
    assert out["walkers"]
    assert any("probe failed" in r.getMessage() for r in caplog.records)

    def broken_describe(rep, iteration):
        raise ValueError("bad report")

    monkeypatch.setattr(HeadNodeProbe, "describe", staticmethod(broken_describe))
    out = core.run_iteration(out["walkers"])
    assert out["walkers"]


# =========================================================================== #
# Task 8b (Task 5 review, minors 3 and 5)
# =========================================================================== #


@_with_filters
@pytest.mark.parametrize("configured", [False, True])
def test_head_cores_env_follows_config(tmp_path, monkeypatch, caplog, configured):
    """m3: whether mdrun goes through the head-cores wrapper depends on the config
    only. Unset: an inherited TRAILS_MD_HEAD_* is removed (once WARNING); set: the
    head's own values replace it."""
    import trails_md.core as core_mod
    from tests.test_segment_lengths import _write_topology
    from trails_md.core import TrailsMDCore
    from trails_md.engines.head_cores_exec import exec_prefix

    topology = tmp_path / "top.pdb"
    _write_topology(topology)
    inherited = {"TRAILS_MD_HEAD_HOST": "elsewhere", "TRAILS_MD_HEAD_CORES": "5-6",
                 "TRAILS_MD_HEAD_NODE_CPUS": "0-47"}
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    calls = _fake_affinity(monkeypatch, range(48))
    seen = {"calls": calls}
    rec = _recording_runner(topology, seen)

    def runner(**kwargs):
        seen["prefix"] = exec_prefix()
        return rec(**kwargs)

    monkeypatch.setattr(core_mod, "run_iteration_parallel", runner)
    execution = {"head_process_cores": "0-1"} if configured else {}
    core = TrailsMDCore(_core_config(tmp_path, topology, **execution))
    with caplog.at_level(logging.WARNING):
        walkers = core.run_iteration([None, None, None])["walkers"]
        if not configured:  # inherited again (e.g. by a parent shell): removed again, no new warning
            for key, value in inherited.items():
                monkeypatch.setenv(key, value)
            core.run_iteration(walkers)
    if configured:
        assert seen["env"]["TRAILS_MD_HEAD_CORES"] == "0-1"
        assert seen["env"]["TRAILS_MD_HEAD_HOST"] == socket.gethostname().split(".")[0]
        assert seen["prefix"], "the wrapper must be used when configured"
    else:
        assert seen["env"] == dict.fromkeys(ENV_KEYS)
        assert seen["prefix"] == []
        assert not calls
        warns = [r.getMessage() for r in caplog.records if "TRAILS_MD_HEAD" in r.getMessage()]
        assert len(warns) == 1 and "TRAILS_MD_HEAD_CORES=5-6" in warns[0], warns


def test_probe_cmdline_read_is_bounded(monkeypatch):
    """m5: a /proc/<pid>/cmdline read that blocks (a gmx in D state) neither stalls
    the scan nor leaves a new blocked thread per call or per iteration."""
    import threading

    from trails_md.execution import head_node

    release = threading.Event()
    real_read = head_node._read

    def blocking(path):
        if str(path).endswith("/cmdline"):
            release.wait(60)
        return real_read(path)

    monkeypatch.setattr(head_node, "_read", blocking)
    snap = {os.getpid(): {"comm": "gmx", "ppid": 1, "ticks": 0, "threads": 1, "cpu": 0}}
    try:
        before = threading.active_count()
        for _ in range(5):
            out: dict = {}

            def scan(out=out):
                out.update(r=head_node._walkers(snap, None))

            t = threading.Thread(target=scan, daemon=True)
            t0 = time.monotonic()
            t.start()
            t.join(5.0)
            assert not t.is_alive(), "_walkers blocked on the cmdline read"
            assert time.monotonic() - t0 < 2.0
            assert out["r"] == {}  # unknown: not counted as a walker
        assert threading.active_count() <= before + 1  # at most one stuck reader
        monkeypatch.setattr(head_node, "_snapshot", lambda: dict(snap))
        for _ in range(3):  # whole probe iterations, each meeting the blocked "gmx"
            probe = head_node.HeadNodeProbe(settle=0.0, window=0.1, poll=0.05, fallback_after=0.3)
            t0 = time.monotonic()
            probe.start()
            time.sleep(0.2)
            rep = probe.stop()
            assert time.monotonic() - t0 < 3.0
            assert isinstance(rep, dict)
        assert threading.active_count() <= before + 1
    finally:
        release.set()
    # Once the read returns, the reader serves new reads again.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and head_node._read_cmdline(os.getpid()) is None:
        time.sleep(0.05)
    assert head_node._read_cmdline(os.getpid())


def test_probe_stuck_sampler_bounded_and_not_duplicated(monkeypatch):
    """m5: a sampler stuck in some other /proc read (here the snapshot) delays
    stop() by at most STOP_JOIN_S, and no second sampler starts while it is alive,
    so iterations do not pile up blocked threads."""
    import threading

    from trails_md.execution import head_node

    release = threading.Event()

    def stuck_snapshot():
        release.wait(60)
        return {}

    monkeypatch.setattr(head_node, "_snapshot", stuck_snapshot)
    monkeypatch.setattr(head_node, "_LAST_PROBE_THREAD", None)
    try:
        before = threading.active_count()
        first = head_node.HeadNodeProbe(settle=0.0, window=0.1, poll=0.05, fallback_after=0.3)
        first.start()
        time.sleep(0.1)
        t0 = time.monotonic()
        assert isinstance(first.stop(), dict)
        assert time.monotonic() - t0 < 2.5  # STOP_JOIN_S = 1 s (1.1 waited 10 s)
        assert first._thread is not None and first._thread.is_alive()  # still stuck
        for _ in range(3):  # later iterations: head-only report, no new sampler
            probe = head_node.HeadNodeProbe(settle=0.0, window=0.1, poll=0.05, fallback_after=0.3)
            probe.start()
            assert probe._thread is None
            t0 = time.monotonic()
            assert isinstance(probe.stop(), dict)
            assert time.monotonic() - t0 < 1.0
        assert threading.active_count() <= before + 1
    finally:
        release.set()
    first._thread.join(5.0)
    assert not first._thread.is_alive()
