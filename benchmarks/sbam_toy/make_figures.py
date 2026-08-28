"""Figures for the SBAM Phase 1 validation & benchmark report.

Produces (into --outdir, default this directory/figures):
  wq_landscape.png  -- Wolfe-Quapp contours, boxes, exact committor iso-lines,
                       one committor-campaign lineage path per channel
  mb_landscape.png  -- Muller-Brown equivalent (single channel)
  q_validation.png  -- tabular q vs grid-exact q scatter, both systems
  speed.png         -- per-seed steps-to-first-arrival, committor vs PathGennie
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from run_benchmark import (
    MB_SOURCE,
    MB_TARGET,
    SYSTEMS,
    WQ_SOURCE,
    WQ_TARGET,
    classify_wq_channel,
)
from scipy.interpolate import RegularGridInterpolator

from trails_md.msm.committor import TabularCommittor
from trails_md.toy.campaign import lineage_path, run_committor_campaign
from trails_md.toy.potentials import MullerBrown, WolfeQuapp
from trails_md.toy.reference import grid_committor

C_COMMITTOR = "#2e6e9e"
C_PATHGENNIE = "#b4502a"


def _draw_box(ax, box, label):
    from matplotlib.patches import Rectangle

    (x0, x1), (y0, y1) = box
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.6,
                           edgecolor="#333333"))
    ax.text(x0 + 0.03, y1 - 0.06, label, fontsize=11, fontweight="bold",
            va="top", color="#333333")


def landscape_figure(name, potential, source, target, ref_bounds, kT, campaign_kwargs, out):
    res = run_committor_campaign(
        potential=potential, source=source, target=target, stop_on_hit=False,
        **campaign_kwargs,
    )
    qref, (xs, ys) = grid_committor(potential, bounds=ref_bounds, n_grid=141,
                                    kT=kT, source=source, target=target)
    gx, gy = np.meshgrid(
        np.linspace(ref_bounds[0][0], ref_bounds[0][1], 300),
        np.linspace(ref_bounds[1][0], ref_bounds[1][1], 300),
    )
    V = potential.energy(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    vmin = V.min()

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    ax.contourf(gx, gy, np.clip(V, vmin, vmin + 14), levels=28, cmap="Greys_r", alpha=0.75)
    ax.contour(xs, ys, qref.T, levels=[0.1, 0.3, 0.5, 0.7, 0.9],
               colors=C_COMMITTOR, linewidths=0.9, alpha=0.85)

    # frames visited (subsampled)
    pts = np.vstack(res.segments)[::19]
    ax.plot(pts[:, 0], pts[:, 1], ".", ms=0.7, color="#888855", alpha=0.25, zorder=1)

    # one lineage path per channel (or the first two hits)
    seen = {}
    for h in res.hits:
        p = lineage_path(res, h)
        ch = classify_wq_channel(p) if name == "wolfe_quapp" else "main"
        if ch not in seen:
            seen[ch] = p
        if len(seen) == 2:
            break
    for i, (ch, p) in enumerate(seen.items()):
        ax.plot(p[:, 0], p[:, 1], lw=1.7, color=["#b4502a", "#3d7a4a"][i % 2],
                label=f"lineage path ({ch})", zorder=3)

    _draw_box(ax, source, "A")
    _draw_box(ax, target, "B")
    ax.set_xlim(ref_bounds[0])
    ax.set_ylim(ref_bounds[1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"{name}: committor iso-lines (exact) + discovered lineage paths")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return res


def validation_figure(campaigns, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), dpi=150)
    for ax, (name, (res, ref_bounds, kT, source, target)) in zip(axes, campaigns.items()):
        qref, (xs, ys) = grid_committor(
            SYSTEMS[name]["potential"], bounds=ref_bounds, n_grid=141, kT=kT,
            source=source, target=target)
        interp = RegularGridInterpolator((xs, ys), qref, bounds_error=False,
                                         fill_value=np.nan)
        tc = TabularCommittor(n_cells=120, lag=4, posterior_samples=0, seed=0)
        fit = tc.fit(res.segments, source=source, target=target)
        counts, _ = tc.count_transitions(res.segments, source, target)
        good = np.isfinite(fit.q) & (counts.sum(axis=1) >= 20)
        ref = interp(fit.centers[good])
        ok = np.isfinite(ref)
        dq = np.abs(fit.q[good][ok] - ref[ok])
        ax.plot([0, 1], [0, 1], "-", lw=0.8, color="#999999")
        ax.plot(ref[ok], fit.q[good][ok], "o", ms=4, alpha=0.75, color=C_COMMITTOR)
        ax.set_xlabel("grid-exact committor")
        ax.set_ylabel("tabular committor")
        ax.set_title(f"{name}\nmedian |dq|={np.median(dq):.3f}, max={dq.max():.3f}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def speed_figure(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=150)
    for ax, name in zip(axes, results["speed"]):
        data = results["speed"][name]
        budget = results["config"][name]["budget"]
        for i, (policy, color) in enumerate(
            [("committor", C_COMMITTOR), ("pathgennie", C_PATHGENNIE)]
        ):
            vals = [v if v is not None else budget for v in data[policy]]
            censored = [v is None for v in data[policy]]
            x = np.full(len(vals), i) + np.random.default_rng(0).uniform(-0.13, 0.13, len(vals))
            ax.semilogy(x, vals, "o", ms=6, alpha=0.7, color=color)
            for xi, v, c in zip(x, vals, censored):
                if c:
                    ax.annotate("^", (xi, v), ha="center", fontsize=8, color=color)
            med = np.median(vals)
            ax.hlines(med, i - 0.22, i + 0.22, color=color, lw=2.2)
        ax.axhline(budget, ls=":", lw=0.9, color="#666666")
        ax.text(0.02, budget, " budget", fontsize=7, va="bottom", color="#666666")
        ax.set_xticks([0, 1], ["committor", "PathGennie"])
        ax.set_ylabel("MD steps to first A→B arrival")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).parent / "results.json"))
    ap.add_argument("--outdir", default=str(Path(__file__).parent / "figures"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    wq = SYSTEMS["wolfe_quapp"]
    mb = SYSTEMS["muller_brown"]
    wq_ck = dict(n_walkers=12, segment_steps=250, stride=5, n_iterations=60,
                 dt=wq["dt"], kT=wq["kT"], seed=1, committor_cells=80)
    mb_ck = dict(n_walkers=12, segment_steps=400, stride=5, n_iterations=60,
                 dt=mb["dt"], kT=mb["kT"], seed=1, committor_cells=80)
    wq_ref_bounds = [[-2.2, 2.2], [-2.2, 2.2]]
    mb_ref_bounds = [[-2.6, 1.9], [-1.4, 3.0]]

    res_wq = landscape_figure("wolfe_quapp", wq["potential"], WQ_SOURCE, WQ_TARGET,
                              wq_ref_bounds, wq["kT"], wq_ck, outdir / "wq_landscape.png")
    res_mb = landscape_figure("muller_brown", mb["potential"], MB_SOURCE, MB_TARGET,
                              mb_ref_bounds, mb["kT"], mb_ck, outdir / "mb_landscape.png")
    validation_figure(
        {
            "wolfe_quapp": (res_wq, wq_ref_bounds, wq["kT"], WQ_SOURCE, WQ_TARGET),
            "muller_brown": (res_mb, mb_ref_bounds, mb["kT"], MB_SOURCE, MB_TARGET),
        },
        outdir / "q_validation.png",
    )
    results = json.loads(Path(args.results).read_text())
    speed_figure(results, outdir / "speed.png")
    print(f"figures in {outdir}")


if __name__ == "__main__":
    main()
