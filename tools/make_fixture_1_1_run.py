#!/usr/bin/env python
"""Write the tiny TRAILS-MD 1.1.0 run directory used by ``tests/test_checkpoint_size.py``.

The run is made by the ``trails_md`` package of commit 8b1046b (1.1.0) with the
golden recorder's fake engine (``tools/record_golden.py``: five C-alpha atoms, ragged
segments, two failed walkers) in configuration ``density_tica`` with
``checkpoint_freq: 1`` and ``checkpoint_keep: 2``: iterations 0-5, so the 1.1.0
pruning has already made ``checkpoints/iter_4`` self-contained and ``iter_5`` is a
delta on it. Every path is relative (outdir ``run``, topology ``top.pdb``, both
relative to the fixture root), so the directory can be copied anywhere and resumed
from its root as the working directory.

Exact command used (compute node; there is no git on compute nodes, so the archive
is made on the login node first)::

    git archive -o /scratch/.../src_8b1046b.tar 8b1046b          # login node
    # in the job:
    mkdir -p /tmp/fx/src && tar -xf /scratch/.../src_8b1046b.tar -C /tmp/fx/src
    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=/tmp/fx/src \\
        python tools/make_fixture_1_1_run.py --out /tmp/fx/run_1_1_0
    cp -r /tmp/fx/run_1_1_0 tests/fixtures/run_1_1_0

The script refuses to run unless the imported ``trails_md`` reports version 1.1.0.
MDAnalysis offset caches (``.*_offsets.npz``/``.lock``) are removed from the result:
they are a reader cache, not part of the run.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_ITERATIONS = 6  # iterations 0-5


def _recorder():
    spec = importlib.util.spec_from_file_location("record_golden", HERE / "record_golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_config(rg) -> dict:
    """The run's configuration, relative to the fixture root."""
    cfg = rg.build_config("density_tica", Path("top.pdb"), Path("run"))
    cfg["checkpoint_freq"] = 1
    cfg["checkpoint_keep"] = 2
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    import trails_md

    print("trails_md from", trails_md.__file__, "version", trails_md.__version__)
    if trails_md.__version__ != "1.1.0":
        print("refusing: the fixture must be written by trails_md 1.1.0", file=sys.stderr)
        return 1
    out = args.out.resolve()
    if out.exists():
        print(f"refusing: {out} exists", file=sys.stderr)
        return 1
    out.mkdir(parents=True)
    os.chdir(out)
    rg = _recorder()
    rg.write_topology(Path("top.pdb"))
    cfg = fixture_config(rg)
    core = rg._new_core(cfg, Path("top.pdb"), resume=False)
    rg._run(core, [None] * rg.N_WALKERS, N_ITERATIONS)
    core.save_final_checkpoint()
    for cache in Path("run").rglob(".*_offsets.*"):
        cache.unlink()
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} ({total} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
