"""The 1.2.0 equivalence rule: a fixed-seed run reproduces the 1.1 golden record.

``tests/golden/run_1_1_8b1046b.json`` was written by ``tools/record_golden.py`` with
the ``trails_md/`` package of commit 8b1046b (the header names the commit, the sha1
of every source file and the sha1 of the recorder). Each case reruns the recorder
for one configuration in a fresh interpreter (threads pinned to 1,
``PYTHONHASHSEED=0``) against the source tree this test belongs to, and compares
it with the golden for the uninterrupted run and the three resume paths
(checkpoint 3, killed after 3 and resumed from 2, checkpoint 6).

What is compared, and how:

- EXACT: spawn indices, parent frame keys, sha256 of the extracted start structures
  (XTC data are float32 on disk; the float64 conversion is exact), the integer
  ``counts`` (walker success flags, segment lengths, feature-memory frame counts),
  every integer or text log cell, and the summary sizes ``n``.
- RELATIVE 1e-6 (about 6 significant digits): model-derived floats, i.e. the
  ``projection`` and ``history_projection`` summaries (mean/std/min/max per latent
  dimension, scaled by that summary's largest |min|/|max|) and the ``refit_log``
  cells ``score``, ``loss_final``, ``overlap_prev``, ``grid_min``, ``grid_max`` and
  the ``output.log`` cell ``exploration_fraction`` (vectors scaled by their largest
  element). ``NA``/``nan`` must match exactly.
- Logs by column NAME over the golden's (1.1.0) columns: appended or reordered
  columns are ignored, a missing one fails. Timing columns are never recorded.
- Not compared: ``diag`` and ``info`` (locating aids; ``info`` holds the recorder's
  own resume-versus-uninterrupted summary).

Validity domain: the golden was recorded on the paramboson cpu partition (Intel
Xeon Gold 6240R) with the versions in its header. A model-derived value depends on
BLAS summation order, so ``test_matches_golden`` SKIPS, naming the difference, when
the Python, numpy, scipy, scikit-learn, torch or deeptime version or the CPU model
differs from the golden's header. Run it on that partition with that environment.

Not covered here: restoring the GLOBAL Python/NumPy/torch RNG on resume
(``restore_rng_state``). No path in these configurations draws from it after a
resume (models reseed torch per fit; spawners and pruning use instance generators),
so dropping that restore passes this test; ``tests/test_run_robustness.py::
test_restore_restores_global_rng_state`` covers it.

Resumed rows (1.2.0 ruling on items 2.17/2.18). 1.1.0 restored the feature memory
as float64 and re-pruned it from the whole history, so its resumed runs were not
the uninterrupted run. Only the resumed variants' ``resumed``, ``iterations``,
``output_log`` and ``refit_log`` were regenerated, with
``tools/record_golden.py --update-resumed`` (which cannot write the uninterrupted
variant or a resumed variant's ``before_stop``); the header's ``resumed_rows``
names the commit that wrote them. ``test_golden_resumed_rows_match_uninterrupted``
checks that every resumed variant now equals the uninterrupted run to the
tolerances above.

Any other behaviour change that cannot keep this record belongs behind a config
option defaulting to the old behaviour (CHANGELOG "Behaviour"), not in a
regenerated golden file. Any edit to ``tools/record_golden.py`` fails
``test_golden_header_names_the_source`` until the resumed rows are regenerated
with the edited recorder (the uninterrupted rows stay those of 8b1046b).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("deeptime")
pytest.importorskip("torch")
pytest.importorskip("openmm")

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "run_1_1_8b1046b.json"
RECORDER = ROOT / "tools" / "record_golden.py"

RTOL = 1e-6
# Not compared. ``columns`` is checked by name in the test.
SKIPPED = {"diag", "info", "columns"}
# Summaries of model output (latent coordinates): compared to RTOL x scale.
SUMMARY_KEYS = {"projection", "history_projection"}
# Log cells holding model-derived floats (single values or comma-separated vectors).
TOLERANT_CELLS = {
    "score",
    "loss_final",
    "overlap_prev",
    "grid_min",
    "grid_max",
    "exploration_fraction",
}
# Environment that must match the golden header for the comparison to be valid.
DOMAIN_MODULES = ("numpy", "scipy", "sklearn", "torch", "deeptime")


def _golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text())


def _close(new: float, golden: float, scale: float) -> bool:
    return math.isclose(new, golden, rel_tol=0.0, abs_tol=RTOL * scale)


def _compare_cell(golden: str, new: Any, path: str) -> list[str]:
    if not isinstance(new, str):
        return [f"{path}: {new!r} is not a log cell"]
    g_parts, n_parts = golden.split(","), new.split(",")
    try:
        g_vals = [float(v) for v in g_parts]
    except ValueError:  # NA or text: exact
        return [] if new == golden else [f"{path}: {new!r} != golden {golden!r}"]
    if len(n_parts) != len(g_parts):
        return [f"{path}: {new!r} != golden {golden!r} (length)"]
    try:
        n_vals = [float(v) for v in n_parts]
    except ValueError:
        return [f"{path}: {new!r} != golden {golden!r}"]
    finite = [abs(v) for v in g_vals if math.isfinite(v)]
    scale = max(finite) if finite else 0.0
    for g, n in zip(g_vals, n_vals, strict=True):
        if math.isnan(g) or math.isnan(n):
            ok = math.isnan(g) and math.isnan(n)
        else:
            ok = _close(n, g, scale)
        if not ok:
            return [f"{path}: {new!r} != golden {golden!r} (rel {RTOL:g})"]
    return []


def _compare_summary(golden: dict, new: Any, path: str) -> list[str]:
    if not isinstance(new, dict):
        return [f"{path}: expected a summary, got {type(new).__name__}"]
    diffs = []
    if new.get("n") != golden["n"]:
        diffs.append(f"{path}/n: {new.get('n')!r} != golden {golden['n']!r}")
    scale = max(abs(v) for v in golden["min"] + golden["max"])
    for stat in ("mean", "std", "min", "max"):
        g, n = golden[stat], new.get(stat)
        if not isinstance(n, list) or len(n) != len(g):
            diffs.append(f"{path}/{stat}: {n!r} != golden {g!r}")
            continue
        for i, (gv, nv) in enumerate(zip(g, n, strict=True)):
            if not _close(float(nv), float(gv), scale):
                diffs.append(
                    f"{path}/{stat}[{i}]: {nv!r} != golden {gv!r} "
                    f"(tolerance {RTOL:g} x {scale:.6g})"
                )
    return diffs


def compare(golden: Any, new: Any, path: str = "", key: str = "") -> list[str]:
    """Differences of ``new`` from ``golden``; keys absent from the golden are ignored."""
    if key in SUMMARY_KEYS and isinstance(golden, dict):
        return _compare_summary(golden, new, path)
    if key in TOLERANT_CELLS and isinstance(golden, str):
        return _compare_cell(golden, new, path)
    if isinstance(golden, dict):
        if not isinstance(new, dict):
            return [f"{path}: expected a mapping, got {type(new).__name__}"]
        diffs: list[str] = []
        # The uninterrupted run first: its first difference is the one to read.
        for k in sorted(golden, key=lambda k: k != "uninterrupted"):
            if k in SKIPPED:
                continue
            if k not in new:
                diffs.append(f"{path}/{k}: missing")
                continue
            diffs.extend(compare(golden[k], new[k], f"{path}/{k}", k))
        return diffs
    if isinstance(golden, list):
        if not isinstance(new, list):
            return [f"{path}: expected a list, got {type(new).__name__}"]
        diffs = []
        if len(golden) != len(new):
            diffs.append(f"{path}: length {len(new)} != golden {len(golden)}")
        for i, (g, n) in enumerate(zip(golden, new, strict=False)):
            diffs.extend(compare(g, n, f"{path}[{i}]", key))
        return diffs
    if golden != new or type(golden) is not type(new):
        return [f"{path}: {new!r} != golden {golden!r}"]
    return []


def missing_columns(golden: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Golden log columns absent from the new record, by name (order is free)."""
    out = []
    for name, variant in golden["variants"].items():
        for table in ("output_log", "refit_log"):
            have = set(new["variants"].get(name, {}).get(table, {}).get("columns", []))
            out += [
                f"{name}/{table}: column {c!r} missing"
                for c in variant[table]["columns"]
                if c not in have
            ]
    return out


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def domain_mismatch(header: dict[str, Any]) -> list[str]:
    """How this environment differs from the one the golden was recorded in."""
    out = []
    want = header["versions"]
    if platform.python_version() != want["python"]:
        out.append(f"python {platform.python_version()} != {want['python']}")
    for mod in DOMAIN_MODULES:
        try:
            have = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            have = None
        if have != want.get(mod):
            out.append(f"{mod} {have} != {want.get(mod)}")
    if _cpu_model() != header.get("cpu_model"):
        out.append(f"CPU {_cpu_model()!r} != {header.get('cpu_model')!r}")
    return out


def test_compare_tolerances_and_names():
    golden = {
        "columns": ["a", "b"],
        "rows": [{"a": "1", "score": "1.5", "grid_min": "-2,0.001"}],
        "projection": {"n": 3, "mean": [0.0], "std": [1.0], "min": [-2.0], "max": [2.0]},
        "counts": {"segment_lengths": [21, 13]},
        "diag": {"x": 1},
    }
    new = {
        "columns": ["b", "new_col", "a"],
        "rows": [{"a": "1", "score": "1.5000001", "grid_min": "-2,0.0010001", "x": "9"}],
        "projection": {"n": 3, "mean": [1e-7], "std": [1.0], "min": [-2.0], "max": [2.0]},
        "counts": {"segment_lengths": [21, 13]},
        "diag": {"x": 2},
    }
    assert compare(golden, new) == []
    bad = json.loads(json.dumps(new))
    bad["rows"][0]["score"] = "1.50001"
    bad["projection"]["mean"] = [1e-5]
    bad["projection"]["n"] = 4
    bad["counts"]["segment_lengths"] = [21, 14]
    assert len(compare(golden, bad)) == 4
    assert compare({"rows": [{"a": "1"}]}, {"rows": [{"a": "1.0"}]}) != []  # exact
    assert compare({"v": [1, 2]}, {"v": [1]}) == ["/v: length 1 != golden 2"]
    assert compare({"o": "NA"}, {"o": "NA"}) == []
    assert compare({"overlap_prev": "nan"}, {"overlap_prev": "0.5"}) != []


def test_golden_header_names_the_source():
    header = _golden()["header"]
    assert header["source_commit"].startswith("8b1046b")
    assert header["trails_md_dirty"] is False
    assert header["trails_md_version"] == "1.1.0"
    assert header["trails_md_py_sha1"]["trails_md/core.py"]
    # The resumed rows were rewritten (2.17/2.18 ruling) by a later commit; the
    # recorder that did so is the pinned one. The uninterrupted rows keep 8b1046b's.
    resumed = header.get("resumed_rows")
    pinned = header["recorder_sha1"]
    if resumed is not None:
        assert resumed["source_commit"] and not resumed["source_commit"].startswith("8b1046b")
        assert resumed["variants"] == ["resume_ckpt3", "resume_ckpt2_rerun3", "resume_ckpt6"]
        assert sorted(resumed["configs"]) == sorted(_golden()["configs"])
        pinned = resumed["recorder_sha1"]
    # The golden was made by THIS recorder (CONFIGS, fake engine, fields).
    assert pinned == hashlib.sha1(RECORDER.read_bytes()).hexdigest(), (
        "tools/record_golden.py changed since the golden was recorded: regenerate "
        "the resumed rows with --update-resumed and review the diff"
    )


RESUMED = ("resume_ckpt3", "resume_ckpt2_rerun3", "resume_ckpt6")


@pytest.mark.parametrize("config", sorted(_golden()["configs"]))
def test_golden_resumed_rows_match_uninterrupted(config):
    """Every resume path continues as the uninterrupted run (to the test tolerances):
    start structures, per-iteration records and both logs."""
    variants = _golden()["configs"][config]["variants"]
    ref = variants["uninterrupted"]
    by_it = {r["iteration"]: r for r in ref["iterations"]}
    present = [v for v in RESUMED if v in variants]
    assert present, "the golden has no resume case for this configuration"
    diffs: list[str] = []
    for name in present:
        var = variants[name]
        nxt = var["resumed"]["next_iteration"]
        if var["resumed"]["walker_sha256"] != by_it[nxt - 1]["walker_sha256"]:
            diffs.append(f"{name}: resumed start structures differ")
        its = [r["iteration"] for r in var["iterations"]]
        if its != list(range(nxt, len(ref["iterations"]))):
            diffs.append(f"{name}: iterations {its}")
        for rec in var["iterations"]:
            diffs += compare(by_it[rec["iteration"]], rec, f"{name}/it{rec['iteration']}")
        for table in ("output_log", "refit_log"):
            diffs += compare(ref[table], var[table], f"{name}/{table}")
    assert not diffs, f"{len(diffs)} difference(s):\n" + "\n".join(diffs[:60])


@pytest.mark.parametrize("config", sorted(_golden()["configs"]))
def test_matches_golden(config, tmp_path):
    golden = _golden()
    mismatch = domain_mismatch(golden["header"])
    if mismatch:
        pytest.skip(
            "outside the golden's validity domain (model-derived floats depend on "
            "the BLAS/CPU): " + "; ".join(mismatch)
        )
    out = tmp_path / "record.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT), env.get("PYTHONPATH")) if p
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(RECORDER),
            "--out",
            str(out),
            "--configs",
            config,
            "--workdir",
            str(tmp_path / "work"),
        ],
        env=env,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=3600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    new = json.loads(out.read_text())
    # The record was made by THIS source tree, not an installed copy.
    assert Path(new["header"]["trails_md_file"]).resolve().is_relative_to(ROOT)

    expected = golden["configs"][config]
    got = new["configs"][config]
    diffs = compare(expected, got, config) + missing_columns(expected, got)
    assert not diffs, f"{len(diffs)} difference(s) from the golden record:\n" + "\n".join(
        diffs[:60]
    )
