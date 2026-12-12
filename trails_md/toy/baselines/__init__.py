"""Baseline samplers (trails_md/toy/SPEC.md part C). Each ``run_<name>(land, budget_steps, rng, **params)``
returns a ``trails_md.toy.harness.Record``."""

from functools import partial

from .adaptive_bandit import run_adaptive_bandit
from .devergne_vk import run_devergne_vk
from .fps import run_fps
from .fv_atlas import run_fv_atlas
from .least_counts import run_least_counts
from .opes_explore_pca import run_opes_explore_pca
from .pathgennie_escape import run_pathgennie_escape
from .plain_md import run_plain_md
from .trailsmd import run_trailsmd_density, run_trailsmd_fps
from .wtmetad import WTMetaDBias, run_wtmetad_true_cvs, run_wtmetad_true_cvs_fair
from .wtmetad_fv import extract_seeds, run_wtmetad_fv

BASELINES = {
    "plain_md": run_plain_md,
    "least_counts": run_least_counts,
    "fps": run_fps,
    "pathgennie_escape": run_pathgennie_escape,
    "wtmetad_true_cvs": run_wtmetad_true_cvs,
    # budget-independent pace (= seg_steps); the `_2seg` variant deposits every 2 x seg_steps (hidden_barrier_mb)
    "wtmetad_true_cvs_fair": run_wtmetad_true_cvs_fair,
    "wtmetad_true_cvs_fair_2seg": partial(run_wtmetad_true_cvs_fair, pace_factor=2.0),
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

#: SOTA blind-exploration arms run through the authors' code (optional heavy dependencies: HTMD,
#: PLUMED with libtorch, the Devergne mlcolvar fork). Kept out of BASELINES so the generic baseline
#: tests do not need them; ``trails_md.toy.bench`` accepts both registries.
SOTA_ARMS = {
    "adaptive_bandit": run_adaptive_bandit,
    "devergne_vk": run_devergne_vk,
    "opes_explore_pca": run_opes_explore_pca,
}
#: BARRIER scan for H4 (fragility): same arms with OPES BARRIER = 5, 20, 30, 40 kT (default 10 kT)
for _b in (5, 20, 30, 40):
    SOTA_ARMS[f"devergne_vk_b{_b}"] = partial(run_devergne_vk, barrier_kT=float(_b))
    SOTA_ARMS[f"opes_explore_pca_b{_b}"] = partial(run_opes_explore_pca, barrier_kT=float(_b))
ALL_METHODS = {**BASELINES, **SOTA_ARMS}

__all__ = ["BASELINES", "SOTA_ARMS", "ALL_METHODS", "WTMetaDBias", "run_plain_md", "run_least_counts", "run_fps", "run_pathgennie_escape",
           "run_wtmetad_true_cvs", "run_wtmetad_true_cvs_fair", "run_wtmetad_fv", "extract_seeds", "run_fv_atlas",
           "run_trailsmd_density", "run_trailsmd_fps", "run_adaptive_bandit", "run_devergne_vk", "run_opes_explore_pca"]
