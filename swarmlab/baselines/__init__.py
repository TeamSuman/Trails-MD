"""Baseline samplers (swarmlab/SPEC.md part C). Each ``run_<name>(land, budget_steps, rng, **params)``
returns a ``swarmlab.harness.Record``."""

from .fps import run_fps
from .least_counts import run_least_counts
from .pathgennie_escape import run_pathgennie_escape
from .plain_md import run_plain_md
from .wtmetad import WTMetaDBias, run_wtmetad_true_cvs

BASELINES = {
    "plain_md": run_plain_md,
    "least_counts": run_least_counts,
    "fps": run_fps,
    "pathgennie_escape": run_pathgennie_escape,
    "wtmetad_true_cvs": run_wtmetad_true_cvs,
}

__all__ = ["BASELINES", "WTMetaDBias", "run_plain_md", "run_least_counts", "run_fps", "run_pathgennie_escape",
           "run_wtmetad_true_cvs"]
