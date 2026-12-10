"""What the head node does while walkers run, and optional pinning of the head side.

In a multi-node run the TRAILS-MD head process (the Python driver), its walker pool,
grompp and the srun clients share the head node with one or more walkers. The
overhead diagnosis (1.2.0 item 1.4) measured +41 % MD time on a walker that shares
its cores with one unpinned busy process. Two tools:

* :class:`HeadNodeProbe` -- always on, log only. Around each iteration's MD it
  records the head process' CPU affinity, its threads and the CPU it used, the
  CPU sets and use of the ``gmx mdrun`` processes of this job on the head node, and
  the busiest other processes on the node over a short window during MD. Reads
  ``/proc`` only; never changes anything.
* :class:`HeadCorePin` -- used only when ``execution.head_process_cores`` is set.
  While the walkers run, every head thread (and so everything the head starts) is
  pinned to those cores; ``TRAILS_MD_HEAD_*`` variables tell the node-side wrapper
  (:mod:`trails_md.engines.head_cores_exec`) to keep head-node walkers off them.
  On exit the head gets its CPU set back for the analysis.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time

from trails_md.engines.head_cores_exec import (
    ENV_CORES,
    ENV_HOST,
    ENV_NODE,
    format_cpu_list,
    parse_cpu_list,
    short_hostname,
)

logger = logging.getLogger(__name__)

# A process (other than a walker) using at least this many cores on average during
# the window, or a head process using this much over the whole MD phase, makes the
# per-iteration line INFO instead of DEBUG. One busy core cost +41 % in the diagnosis.
SLOW_CORES = 0.25
# A head-node walker using less than this fraction of the cores it was given --
# min(its threads, the CPUs in its set) -- over the window also makes the line INFO
# (1.2.0 Task 6, from the Task 5 review). Healthy walkers in the Task 5 runs used
# 0.995 of them (21.89 of 22, 23.88 of 24); a +41 % MD time from lost core time
# alone (the overhead diagnosis) would show as ~0.71.
WALKER_MIN_CORE_FRACTION = 0.9
#: Seconds ``stop`` waits for the sampling thread.
STOP_JOIN_S = 1.0
# The newest sampling thread of this process; a new probe is not started while it
# is alive, so a stuck /proc read never leaves one thread per iteration behind.
_LAST_PROBE_THREAD: threading.Thread | None = None
_RUN_INDEX = re.compile(r"_run_(\d+)\.(?:log|tpr)$")
_JOB = re.compile(r"job_(\d+)")


def _walker_starved(walker: dict) -> bool:
    """Did a walker get materially fewer cores than it was given?"""
    cores, threads = walker.get("cores"), walker.get("threads")
    if cores is None or not threads:
        return False
    given = int(threads)
    try:
        n_cpus = len(parse_cpu_list(walker.get("cpus") or ""))
    except (ValueError, TypeError):
        n_cpus = 0
    if n_cpus:
        given = min(given, n_cpus)
    return given > 0 and cores < WALKER_MIN_CORE_FRACTION * given


def _thread_ids() -> list[int]:
    try:
        return sorted(int(t) for t in os.listdir("/proc/self/task"))
    except OSError:
        return [0]


class HeadCorePin:
    """Context manager: pin every head thread to ``cores`` and export them to walkers."""

    def __init__(self, cores: str):
        self.cores = parse_cpu_list(cores)
        self.text = format_cpu_list(self.cores)
        self._saved: dict[int, set[int]] = {}
        self._env: dict[str, str | None] = {}
        self._base: set[int] = set()

    def __enter__(self) -> HeadCorePin:
        base = set(os.sched_getaffinity(0))
        missing = self.cores - base
        if missing:
            raise ValueError(
                f"execution.head_process_cores {self.text}: cores {format_cpu_list(missing)} "
                f"are not in the head process' CPU set {format_cpu_list(base)}"
            )
        if base <= self.cores:
            raise ValueError(
                f"execution.head_process_cores {self.text} must leave cores for the "
                f"head-node walkers (head CPU set {format_cpu_list(base)})"
            )
        self._base = base
        self._saved = {}
        for tid in _thread_ids():
            try:
                self._saved[tid] = set(os.sched_getaffinity(tid))
                os.sched_setaffinity(tid, self.cores)
            except OSError:  # thread exited meanwhile
                pass
        values = {
            ENV_HOST: short_hostname(),
            ENV_CORES: self.text,
            ENV_NODE: format_cpu_list(base),
        }
        self._env = {k: os.environ.get(k) for k in values}
        os.environ.update(values)
        return self

    def __exit__(self, *exc) -> None:
        for tid in _thread_ids():
            try:
                os.sched_setaffinity(tid, self._saved.get(tid, self._base))
            except OSError:
                pass
        for key, old in self._env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


# ----------------------------------------------------------------------------- probe


def _read(path: str) -> str | None:
    try:
        with open(path, "rb") as fh:
            return fh.read().decode(errors="replace")
    except OSError:
        return None


def _stat(pid: int) -> dict | None:
    text = _read(f"/proc/{pid}/stat")
    if not text:
        return None
    try:
        comm = text[text.index("(") + 1 : text.rindex(")")]
        f = text[text.rindex(")") + 2 :].split()
        return {
            "comm": comm,
            "ppid": int(f[1]),
            "ticks": int(f[11]) + int(f[12]),
            "threads": int(f[17]),
            "cpu": int(f[36]),
        }
    except (ValueError, IndexError):
        return None


def _snapshot() -> dict[int, dict]:
    snap: dict[int, dict] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return snap
    for name in names:
        if name.isdigit():
            st = _stat(int(name))
            if st is not None:
                snap[int(name)] = st
    return snap


#: Seconds a ``/proc/<pid>/cmdline`` read may take before the process is skipped.
CMDLINE_TIMEOUT_S = 0.5


class _BoundedReader:
    """Reads files in one reusable daemon thread; a caller waits at most ``timeout``.

    Reading ``/proc/<pid>/cmdline`` takes the target's mmap lock and blocks while a
    process sits in D state (e.g. a ``gmx`` stuck on Lustre). The read then stays
    with the one reader thread: the caller gets None after ``timeout``, and later
    calls get None at once until that read returns. So at most one thread is ever
    blocked, for the whole process, and no scan waits longer than ``timeout``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._busy = False

    def _serve(self) -> None:
        while True:
            path, done, box = self._requests.get()
            try:
                box["data"] = _read(path)
            finally:
                with self._lock:
                    self._busy = False
                done.set()

    def read(self, path: str, timeout: float) -> str | None:
        with self._lock:
            if self._busy:
                return None  # a previous read is still blocked
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._serve, name="trails-proc-reader", daemon=True
                )
                self._thread.start()
            self._busy = True
            done, box = threading.Event(), {}
            self._requests.put((path, done, box))
        if done.wait(timeout):
            return box.get("data")
        return None


_CMDLINE_READER = _BoundedReader()


def _read_cmdline(pid: int) -> str | None:
    """``/proc/<pid>/cmdline`` or None (unreadable, or no answer in CMDLINE_TIMEOUT_S)."""
    return _CMDLINE_READER.read(f"/proc/{pid}/cmdline", CMDLINE_TIMEOUT_S)


def _cpus_of(pid: int) -> set[int]:
    """Union of a process' thread affinities (mdrun pins each thread to one core)."""
    cpus: set[int] = set()
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        tids = [str(pid)]
    for tid in tids:
        try:
            cpus |= set(os.sched_getaffinity(int(tid)))
        except (OSError, ValueError):
            pass
    return cpus


def _in_this_job(pid: int, job_id: str | None) -> bool:
    if os.stat(f"/proc/{pid}").st_uid != os.getuid():
        return False
    if not job_id:
        return True
    jobs = _JOB.findall(_read(f"/proc/{pid}/cgroup") or "")
    return not jobs or job_id in jobs


def _walkers(snap: dict[int, dict], job_id: str | None) -> dict[int, dict]:
    """``gmx mdrun`` processes of this job on this node, keyed by pid."""
    found: dict[int, dict] = {}
    for pid, st in snap.items():
        if not st["comm"].startswith("gmx"):
            continue
        try:
            args = (_read_cmdline(pid) or "").split("\0")
            if "mdrun" not in args or not _in_this_job(pid, job_id):
                continue
        except OSError:
            continue
        index = None
        for arg in args:
            m = _RUN_INDEX.search(arg)
            if m:
                index = int(m.group(1))
                break
        found[pid] = {"walker": index, "pid": pid, "cpus": format_cpu_list(_cpus_of(pid))}
    return found


class HeadNodeProbe:
    """Measure the head node during one iteration's MD (``start`` ... ``stop``).

    A background thread waits until a ``gmx mdrun`` of this job runs on this node
    (at most ``fallback_after`` seconds), lets it ``settle``, then samples every
    process' CPU time over ``window`` seconds (cut short by ``stop``).
    """

    def __init__(
        self,
        head_cores: str | None = None,
        *,
        settle: float = 2.0,
        window: float = 10.0,
        poll: float = 0.5,
        fallback_after: float = 30.0,
    ):
        self.head_cores = head_cores
        self.settle = settle
        self.window = window
        self.poll = poll
        self.fallback_after = fallback_after
        self.job_id = os.environ.get("SLURM_JOB_ID")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sample: dict | None = None
        self._t0 = 0.0
        self._cpu0 = 0.0

    def start(self) -> None:
        global _LAST_PROBE_THREAD
        try:
            self._t0 = time.monotonic()
            t = os.times()
            self._cpu0 = t.user + t.system
            if _LAST_PROBE_THREAD is not None and _LAST_PROBE_THREAD.is_alive():
                # The previous iteration's sampler has not finished (blocked in
                # /proc): no second one; this iteration reports the head only.
                self._thread = None
                return
            self._thread = threading.Thread(
                target=self._run, name="trails-head-probe", daemon=True
            )
            _LAST_PROBE_THREAD = self._thread
            self._thread.start()
        except Exception:  # noqa: BLE001 - log-only instrument
            self._thread = None

    def _run(self) -> None:
        try:
            deadline = time.monotonic() + self.fallback_after
            while not self._stop.is_set() and time.monotonic() < deadline:
                if _walkers(_snapshot(), self.job_id):
                    break
                self._stop.wait(self.poll)
            if self._stop.wait(self.settle):
                return
            a, ta = _snapshot(), time.monotonic()
            walkers = _walkers(a, self.job_id)
            self._stop.wait(self.window)
            b, tb = _snapshot(), time.monotonic()
            self._sample = {"a": a, "b": b, "dt": tb - ta, "walkers": walkers}
        except Exception:  # noqa: BLE001 - log-only instrument
            self._sample = None

    def stop(self) -> dict:
        """Stop sampling and return the report (an empty dict if anything failed)."""
        try:
            self._stop.set()
            if self._thread is not None:
                # _stop interrupts every wait; only a /proc read can hold the
                # thread, and the cmdline read is bounded (CMDLINE_TIMEOUT_S).
                self._thread.join(timeout=STOP_JOIN_S)
            return self._report()
        except Exception:  # noqa: BLE001 - log-only instrument
            return {}

    def _report(self) -> dict:
        md_s = time.monotonic() - self._t0
        t = os.times()
        head_cores_used = (t.user + t.system - self._cpu0) / md_s if md_s > 0 else 0.0
        affinities: dict[str, int] = {}
        tids = _thread_ids()
        for tid in tids:
            try:
                key = format_cpu_list(os.sched_getaffinity(tid))
            except OSError:
                continue
            affinities[key] = affinities.get(key, 0) + 1
        try:
            affinity = format_cpu_list(os.sched_getaffinity(0))
        except (OSError, AttributeError):
            affinity = "?"
        rep = {
            "host": short_hostname(),
            "pid": os.getpid(),
            "affinity": affinity,
            "threads": len(tids),
            "thread_affinities": affinities,
            "cpu_cores": head_cores_used,
            "md_s": md_s,
            "window_s": None,
            "walkers": [],
            "busiest": [],
            "head_process_cores": self.head_cores,
        }
        sample = self._sample
        if sample and sample["dt"] > 0:
            a, b, dt = sample["a"], sample["b"], sample["dt"]
            hz = os.sysconf("SC_CLK_TCK")
            rep["window_s"] = dt
            walkers = sample["walkers"]
            head = os.getpid()
            def order(kv):
                return (kv[1]["walker"] is None, kv[1]["walker"] or 0)

            for pid, w in sorted(walkers.items(), key=order):
                st_a, st_b = a.get(pid), b.get(pid)
                cores = (st_b["ticks"] - st_a["ticks"]) / hz / dt if st_a and st_b else None
                entry = {**w, "threads": (st_b or st_a or {}).get("threads"), "cores": cores}
                entry["starved"] = _walker_starved(entry)
                rep["walkers"].append(entry)
            busy = []
            for pid, st_b in b.items():
                st_a = a.get(pid)
                if pid in walkers or st_a is None or st_a["comm"] != st_b["comm"]:
                    continue
                cores = (st_b["ticks"] - st_a["ticks"]) / hz / dt
                if cores >= 0.02:
                    role = "head" if pid == head else ("head-child" if st_b["ppid"] == head else "")
                    busy.append(
                        {"pid": pid, "comm": st_b["comm"], "cores": cores,
                         "cpu": st_b["cpu"], "role": role}
                    )
            busy.sort(key=lambda p: -p["cores"])
            rep["busiest"] = busy[:5]
        rep["slow"] = bool(
            head_cores_used >= SLOW_CORES
            or any(p["cores"] >= SLOW_CORES for p in rep["busiest"])
            or any(w.get("starved") for w in rep["walkers"])
        )
        return rep

    @staticmethod
    def describe(rep: dict, iteration: int) -> str:
        if not rep:
            return f"Head node: no report for iteration {iteration} (probe failed)"
        aff = ", ".join(f"{n}x {k}" for k, n in rep["thread_affinities"].items())
        walkers = "; ".join(
            f"w{w['walker'] if w['walker'] is not None else '?'} cpus {w['cpus']} "
            f"({w['threads']} threads, "
            + (f"{w['cores']:.2f} cores" if w["cores"] is not None else "? cores")
            + (", starved" if w.get("starved") else "")
            + ")"
            for w in rep["walkers"]
        ) or "none seen"
        if rep["window_s"] is None:
            busiest = "not sampled (MD ended first)"
        else:
            busiest = ", ".join(
                f"{p['comm']}[{p['pid']}]{'(' + p['role'] + ')' if p['role'] else ''} "
                f"{p['cores']:.2f} cores (cpu {p['cpu']})"
                for p in rep["busiest"]
            ) or "none >= 0.02 cores"
            busiest = f"over {rep['window_s']:.1f} s: {busiest}"
        return (
            f"Head node {rep['host']} during MD (iteration {iteration}): head pid "
            f"{rep['pid']} affinity {rep['affinity']}, {rep['threads']} threads "
            f"(affinities: {aff}), {rep['cpu_cores']:.2f} cores over {rep['md_s']:.1f} s; "
            f"walkers here: {walkers}; busiest other processes {busiest}; "
            f"head_process_cores={rep['head_process_cores']}"
        )
