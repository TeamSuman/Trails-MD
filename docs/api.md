# API reference

Auto-generated from the source docstrings. These are the modules a user or
referee is most likely to call directly; the full package has more.

## Configuration

::: trails_md.config.TrailsMDConfig

## Writing an MD engine

A new engine subclasses `trails_md.engines.base.MDEngine` and is registered with
`EngineFactory`. Two class attributes tell the walker runner what the engine needs:

- `needs_torch` (default `False`). Since 1.2.0 a walker process seeds Python's
  `random` and NumPy only; it does not import or seed torch, because importing the
  ML stack in every walker cost tens of seconds per iteration on a cold, shared
  file system. An engine that runs torch code inside the walker process (for
  example an ML force field) must set `needs_torch = True`: torch is then seeded
  with the walker's seed right after the engine is constructed. None of the shipped
  engines (GROMACS, Amber, OpenMM) sets it. Leaving it `False` in an engine that
  does use torch gives unseeded, non-reproducible torch randomness in the walker.
- `supports_warm_reuse` (default `False`). `True` lets a persistent worker
  (`execution.persistent_workers`) cache a prepared instance and re-arm it per
  walker (`rearm_for_walker`); in-process engines with a reusable context (OpenMM)
  set it, subprocess engines leave it `False`.

::: trails_md.engines.base.MDEngine

## MSM estimation & convergence

::: trails_md.msm.estimator

::: trails_md.msm.convergence

## Collective-variable feature selection

::: trails_md.spaces.feature_selection

## Adaptive binning

::: trails_md.binning.adaptive

## Weighted ensemble & kinetics

::: trails_md.spawners.we

::: trails_md.binning.we

## Analysis & plotting

::: trails_md.analysis.data

::: trails_md.analysis.plots
