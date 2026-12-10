"""Node-side wrapper: keep a head-node walker's ``gmx mdrun`` off the head cores.

Used only when ``execution.head_process_cores`` is set. The head process then
exports three variables before it starts the walkers (srun passes them on):

``TRAILS_MD_HEAD_HOST``       short host name of the head node
``TRAILS_MD_HEAD_CORES``      the head's cores, e.g. ``0-1``
``TRAILS_MD_HEAD_NODE_CPUS``  the head's CPU set before pinning (the node's share)

and the GROMACS engine runs ``python -I -S <this file> gmx mdrun ...`` instead of
``gmx mdrun ...`` (after any ``gromacs_mdrun_launcher`` prefix). On any other host
this wrapper just execs the command. On the head host it

* takes the CPU set it was started with (the srun step's cores; or, for a walker
  started locally that inherited the head pin, the node's share) minus the head
  cores,
* sets ``-ntomp`` to at most one thread per remaining core (per thread-MPI rank)
  and ``OMP_NUM_THREADS`` to match (mdrun aborts if the two differ),
* with ``-pin on``, sets ``-pinoffset`` to the first remaining core and
  ``-pinstride 1`` (replacing values a launcher such as Phase2_AdK's
  ``mdrun_node.sh`` appended); the remaining set must then be one contiguous range,
* restricts its own affinity to the remaining cores and execs mdrun.

Standard library only: it runs with ``-I -S`` so that no site packages are
imported on the walker's critical path. ``head_node.py`` imports the helpers.
"""

from __future__ import annotations

import os
import socket
import sys

ENV_HOST = "TRAILS_MD_HEAD_HOST"
ENV_CORES = "TRAILS_MD_HEAD_CORES"
ENV_NODE = "TRAILS_MD_HEAD_NODE_CPUS"
EXIT_REFUSED = 3


def parse_cpu_list(text: str) -> set[int]:
    """Parse a Linux CPU list (``"0-1,4,6-7"``); raise ValueError if malformed or empty."""
    cpus: set[int] = set()
    for part in str(text).strip().split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty element in CPU list {text!r}")
        lo, sep, hi = part.partition("-")
        if not lo.isdigit() or (sep and not hi.isdigit()):
            raise ValueError(f"bad CPU list element {part!r} in {text!r}")
        a, b = int(lo), int(hi) if sep else int(lo)
        if b < a:
            raise ValueError(f"descending range {part!r} in {text!r}")
        cpus.update(range(a, b + 1))
    if not cpus:
        raise ValueError(f"empty CPU list {text!r}")
    return cpus


def format_cpu_list(cpus) -> str:
    """Inverse of :func:`parse_cpu_list` (``{0, 1, 4}`` -> ``"0-1,4"``)."""
    out: list[str] = []
    run: list[int] = []
    for c in sorted(set(cpus)):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
        run = [c]
    if run:
        out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return ",".join(out)


def short_hostname() -> str:
    return socket.gethostname().split(".")[0]


def walker_cpus(allowed: set[int], head: set[int], node: set[int]) -> set[int]:
    """Cores a head-node walker may use: its own set minus the head cores.

    A walker whose set lies inside the head cores inherited the head pin (a local
    walker, no srun step): it gets the node's share minus the head cores instead.
    """
    base = set(allowed)
    if base <= set(head):
        base = set(node)
    return base - set(head)


def _value(cmd: list[str], flag: str) -> str | None:
    value = None
    for j, arg in enumerate(cmd[:-1]):
        if arg == flag:
            value = cmd[j + 1]
    return value


def _set(cmd: list[str], flag: str, value: str) -> list[str]:
    out = list(cmd)
    for j, arg in enumerate(out[:-1]):
        if arg == flag:
            out[j + 1] = value
            return out
    return [*out, flag, value]


def rewrite_mdrun_args(cmd: list[str], cpus: set[int]) -> tuple[list[str], int]:
    """Fit an mdrun command line to ``cpus``; return (new command, OpenMP threads)."""
    if not cpus:
        raise ValueError("no cores left for the walker")
    ntmpi = int(_value(cmd, "-ntmpi") or 1)
    per_rank = max(1, len(cpus) // max(1, ntmpi))
    old = _value(cmd, "-ntomp")
    ntomp = min(int(old), per_rank) if old is not None else per_rank
    out = _set(cmd, "-ntomp", str(ntomp))
    if _value(out, "-pin") == "on":
        lo, hi = min(cpus), max(cpus)
        if hi - lo + 1 != len(cpus):
            raise ValueError(
                f"walker cores {format_cpu_list(cpus)} are not one contiguous range; "
                "mdrun -pin on cannot be given a matching -pinoffset"
            )
        out = _set(out, "-pinoffset", str(lo))
        out = _set(out, "-pinstride", "1")
    return out, ntomp


def main(argv: list[str]) -> int:
    cmd = list(argv[1:])
    if not cmd:
        print("head_cores_exec: no command given", file=sys.stderr)
        return 2
    cores = os.environ.get(ENV_CORES)
    host = os.environ.get(ENV_HOST)
    if not cores or not host or short_hostname() != host:
        os.execvp(cmd[0], cmd)
        return 0  # only reached when execvp is mocked in tests
    try:
        head = parse_cpu_list(cores)
        allowed = set(os.sched_getaffinity(0))
        node_text = os.environ.get(ENV_NODE)
        node = parse_cpu_list(node_text) if node_text else allowed
        cpus = walker_cpus(allowed, head, node)
        new_cmd, ntomp = rewrite_mdrun_args(cmd, cpus)
    except ValueError as exc:
        print(f"head_cores_exec ERROR ({short_hostname()}): {exc}", file=sys.stderr)
        return EXIT_REFUSED
    os.environ["OMP_NUM_THREADS"] = str(ntomp)
    os.sched_setaffinity(0, cpus)
    print(
        f"head_cores_exec ({short_hostname()}): head cores {format_cpu_list(head)}; "
        f"step cpus {format_cpu_list(allowed)} -> mdrun cpus {format_cpu_list(cpus)}, "
        f"ntomp {ntomp}",
        file=sys.stderr,
        flush=True,
    )
    os.execvp(new_cmd[0], new_cmd)
    return 0


def exec_prefix() -> list[str]:
    """Command prefix that runs mdrun through this wrapper; [] unless the head exported cores."""
    if not os.environ.get(ENV_CORES):
        return []
    return [sys.executable, "-I", "-S", os.path.abspath(__file__)]


if __name__ == "__main__":
    sys.exit(main(sys.argv))
