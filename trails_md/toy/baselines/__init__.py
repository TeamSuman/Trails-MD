"""Baseline samplers (trails_md/toy/SPEC.md part C). Each ``run_<name>(land, budget_steps, rng, **params)``
returns a ``trails_md.toy.harness.Record``."""

from functools import partial

from .fps import run_fps
from .fv_atlas import run_fv_atlas
from .least_counts import run_least_counts
from .pathgennie_escape import run_pathgennie_escape
from .plain_md import run_plain_md
from .trailsmd import run_trailsmd_density, run_trailsmd_fps
from .wtmetad import WTMetaDBias, run_wtmetad_true_cvs
from .wtmetad_fv import extract_seeds, run_wtmetad_fv

BASELINES = {
    "plain_md": run_plain_md,
    "least_counts": run_least_counts,
    "fps": run_fps,
    "pathgennie_escape": run_pathgennie_escape,
    "wtmetad_true_cvs": run_wtmetad_true_cvs,
    "trailsmd_density_obs": partial(run_trailsmd_density, cv="observed"),
    "trailsmd_density_true": partial(run_trailsmd_density, cv="true"),
    "trailsmd_fps_true": partial(run_trailsmd_fps, cv="true"),
    "fv_atlas_obs": partial(run_fv_atlas, feature="observed", method="fv_atlas_obs"),
    "fv_atlas_true": partial(run_fv_atlas, feature="true", method="fv_atlas_true"),
    "wtmetad_fv": partial(run_wtmetad_fv, feature="true", method="wtmetad_fv"),
    "wtmetad_fv_obs": partial(run_wtmetad_fv, feature="observed", method="wtmetad_fv_obs"),
    # phase-1 fraction sweep
    "wtmetad_fv_f10": partial(run_wtmetad_fv, feature="true", f=0.1, method="wtmetad_fv_f10"),
    "wtmetad_fv_f50": partial(run_wtmetad_fv, feature="true", f=0.5, method="wtmetad_fv_f50"),
}

__all__ = ["BASELINES", "WTMetaDBias", "run_plain_md", "run_least_counts", "run_fps", "run_pathgennie_escape",
           "run_wtmetad_true_cvs", "run_wtmetad_fv", "extract_seeds", "run_fv_atlas", "run_trailsmd_density", "run_trailsmd_fps"]
