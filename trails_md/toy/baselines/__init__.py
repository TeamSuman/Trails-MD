"""Baseline samplers (trails_md/toy/SPEC.md part C). Each ``run_<name>(land, budget_steps, rng, **params)``
returns a ``trails_md.toy.harness.Record``."""

from functools import partial

from .adaptive_bandit import run_adaptive_bandit
from .devergne_vk import run_devergne_vk
from .fps import run_fps
from .least_counts import run_least_counts
from .opes_explore_pca import run_opes_explore_pca
from .pathgennie_escape import run_pathgennie_escape
from .plain_md import run_plain_md
from .trailsmd import run_trailsmd_density, run_trailsmd_fps
from .wtmetad import WTMetaDBias, run_wtmetad_true_cvs

BASELINES = {
    "plain_md": run_plain_md,
    "least_counts": run_least_counts,
    "fps": run_fps,
    "pathgennie_escape": run_pathgennie_escape,
    "wtmetad_true_cvs": run_wtmetad_true_cvs,
    "trailsmd_density_obs": partial(run_trailsmd_density, cv="observed"),
    "trailsmd_density_true": partial(run_trailsmd_density, cv="true"),
    "trailsmd_fps_true": partial(run_trailsmd_fps, cv="true"),
}

#: SOTA blind-exploration arms run through the authors' code (optional heavy dependencies: HTMD,
#: PLUMED with libtorch, the Devergne mlcolvar fork). Kept out of BASELINES so the generic baseline
#: tests do not need them; ``trails_md.toy.bench`` accepts both registries.
SOTA_ARMS = {
    "adaptive_bandit": run_adaptive_bandit,
    "devergne_vk": run_devergne_vk,
    "opes_explore_pca": run_opes_explore_pca,
}
ALL_METHODS = {**BASELINES, **SOTA_ARMS}

__all__ = ["BASELINES", "SOTA_ARMS", "ALL_METHODS", "WTMetaDBias", "run_plain_md", "run_least_counts", "run_fps", "run_pathgennie_escape",
           "run_wtmetad_true_cvs", "run_trailsmd_density", "run_trailsmd_fps"]
