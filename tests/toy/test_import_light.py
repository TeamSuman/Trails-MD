"""trails_md.toy must import (and run its baselines) without the heavy MD stack."""

import subprocess
import sys


def test_toy_imports_without_heavy_dependencies():
    code = (
        "import sys, trails_md.toy.landscapes, trails_md.toy.dynamics, trails_md.toy.truth, "
        "trails_md.toy.harness, trails_md.toy.baselines, trails_md.toy.bench\n"
        "bad = [m for m in ('MDAnalysis', 'torch', 'sklearn', 'openmm', 'deeptime') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
