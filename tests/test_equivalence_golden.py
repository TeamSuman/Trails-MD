"""The 1.2.0 equivalence rule: a fixed-seed run reproduces the 1.1 golden record.

``tests/golden/run_1_1_8b1046b.json`` was written by ``tools/record_golden.py`` from
commit 8b1046b (the header names the commit and the sha1 of every source file).
Each case reruns the recorder for one configuration in a fresh interpreter (threads
pinned to 1, ``PYTHONHASHSEED=0``) against the source tree this test belongs to,
and compares field by field: spawn indices, parent frame keys and sha256 of the
extracted start structures at every iteration, for the uninterrupted run and both
resume paths, plus the ``output.log`` and ``refit_log.tsv`` rows.

Logs are compared by column NAME over the golden's (1.1.0) columns; columns a
later version appends are ignored, and timing columns are never recorded. Fields
under ``diag`` locate a difference but are not compared. A behaviour change that
cannot keep this record belongs behind a config option defaulting to the old
behaviour (CHANGELOG "Behaviour"), not in a regenerated golden file.
"""

from __future__ import annotations

import json
import os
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


# ``diag``: locating aids only. ``columns``: checked as a prefix in the test, since
# a later version may append columns.
SKIPPED = {"diag", "columns"}


def _golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text())


def compare(golden: Any, new: Any, path: str = "") -> list[str]:
    """Differences of ``new`` from ``golden``; keys absent from the golden are ignored."""
    if isinstance(golden, dict):
        if not isinstance(new, dict):
            return [f"{path}: expected a mapping, got {type(new).__name__}"]
        diffs: list[str] = []
        # The uninterrupted run first: its first difference is the one to read.
        for key in sorted(golden, key=lambda k: k != "uninterrupted"):
            value = golden[key]
            if key in SKIPPED:
                continue
            if key not in new:
                diffs.append(f"{path}/{key}: missing")
                continue
            diffs.extend(compare(value, new[key], f"{path}/{key}"))
        return diffs
    if isinstance(golden, list):
        if not isinstance(new, list):
            return [f"{path}: expected a list, got {type(new).__name__}"]
        diffs = []
        if len(golden) != len(new):
            diffs.append(f"{path}: length {len(new)} != golden {len(golden)}")
        for i, (g, n) in enumerate(zip(golden, new, strict=False)):
            diffs.extend(compare(g, n, f"{path}[{i}]"))
        return diffs
    if golden != new:
        return [f"{path}: {new!r} != golden {golden!r}"]
    return []


def test_compare_ignores_appended_columns_and_diag():
    golden = {"columns": ["a", "b"], "rows": [{"a": "1", "b": "2"}], "diag": {"x": 1}}
    new = {
        "columns": ["a", "b", "new_col"],
        "rows": [{"a": "1", "b": "2", "new_col": "9"}],
        "diag": {"x": 2},
    }
    assert compare(golden, new) == []
    assert compare(golden, {"rows": [{"a": "1", "b": "3"}]}) == [
        "/rows[0]/b: '3' != golden '2'"
    ]
    assert compare({"v": [1, 2]}, {"v": [1]}) == ["/v: length 1 != golden 2"]


def test_golden_header_names_the_source():
    header = _golden()["header"]
    assert header["source_commit"].startswith("8b1046b")
    assert header["trails_md_dirty"] is False
    assert header["trails_md_version"] == "1.1.0"
    assert header["trails_md_py_sha1"]["trails_md/core.py"]


@pytest.mark.parametrize("config", sorted(_golden()["configs"]))
def test_matches_golden(config, tmp_path):
    golden = _golden()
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
    diffs = compare(expected, got, config)
    for name, variant in expected["variants"].items():
        for table in ("output_log", "refit_log"):
            cols = variant[table]["columns"]
            have = got["variants"][name][table]["columns"]
            if have[: len(cols)] != cols:
                diffs.append(f"{config}/{name}/{table}: columns {have} do not start with {cols}")
    assert not diffs, f"{len(diffs)} difference(s) from the golden record:\n" + "\n".join(
        diffs[:60]
    )
