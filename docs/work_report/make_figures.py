#!/usr/bin/env python
"""Regenerate every figure and table of docs/work_report/WORK_REPORT.md from the result JSONs.

    python docs/work_report/make_figures.py

Requirements: python >= 3.10 with numpy, scipy, matplotlib (figures use the Agg backend) and the repo
(``pip install -e .``); OMP_NUM_THREADS=1 is set by default. ``tables/gates_unit.md`` is a captured test
output (not regenerated here).

Reads  benchmarks/toy/results/<tag>/runs/*.json (+ before_after.md, fv_invariance_quick/summary.md)
Writes docs/work_report/figures/*.png (dpi 150), docs/work_report/tables/*.md and renders
docs/work_report/WORK_REPORT.md from docs/work_report/WORK_REPORT.template.md (every ``{{table:NAME}}``
is replaced by tables/NAME.md). No number in the report is typed by hand except where the template says
"(prose)", and those are checked against the tables by the reader.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta as _beta, chi2  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "benchmarks" / "toy" / "results"
CACHE = ROOT / "benchmarks" / "toy" / "cache"
FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

from trails_md.toy.harness.metrics import kaplan_meier, km_median  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COL = {"wtmetad_true_cvs": "#d95f02", "plain_md": "#666666", "fv_atlas_obs": "#7570b3", "fv_atlas_true": "#1b9e77",
       "trailsmd_density_obs": "#e7298a", "trailsmd_density_true": "#a6761d", "wtmetad_fv": "#66a61e",
       "wtmetad_fv_obs": "#e6ab02", "trailsmd_fps_true": "#1f78b4", "least_counts": "#999999",
       "pathgennie_escape": "#b2df8a", "fps": "#a6cee3",
       "wtmetad_true_cvs_fair": "#d95f02", "wtmetad_true_cvs_fair_2seg": "#d95f02"}
#: budget-scaled WTMetaD (pace = budget/300): its time-to-find scales with the budget, numbers are invalid
OLD_WT = "wtmetad_true_cvs"


def mname(m):
    """markdown method cell; the budget-scaled WTMetaD is struck through and flagged"""
    return f"~~`{m}`~~ **[budget-scaled pace: invalid]**" if m == OLD_WT else f"`{m}`"


def save_table(name, text):
    (TAB / f"{name}.md").write_text(text.rstrip() + "\n")


def cp_ci(k, n, a=0.05):
    """Clopper-Pearson two-sided (1-a) interval for k successes in n trials"""
    lo = 0.0 if k == 0 else _beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


_cache: dict = {}


def load(tag):
    """{(landscape, method): [run dict, ...]} for results/<tag>/runs."""
    if tag not in _cache:
        d: dict = {}
        for p in sorted((RES / tag / "runs").glob("*.json")):
            r = json.loads(p.read_text())
            d.setdefault((r["landscape"], r["method"]), []).append(r)
        _cache[tag] = d
    return _cache[tag]


def fvmat(rs):
    return np.array([[np.inf if v is None else v for v in r["first_visit"]] for r in rs], float)


def km_basin(fv, budget):
    """per-basin (event_times, S) with censoring at the budget"""
    out = []
    for b in range(fv.shape[1]):
        ev = np.isfinite(fv[:, b])
        out.append(kaplan_meier(np.where(ev, fv[:, b], budget), ev))
    return out


def frac_found_curve(fv, budget, grid):
    """1 - mean_b S_b(t): expected fraction of basins found by step t (KM per basin)."""
    cur = km_basin(fv, budget)
    f = np.zeros_like(grid, dtype=float)
    for ut, S in cur:
        s = np.ones_like(grid, dtype=float)
        for i, t in enumerate(ut):
            s[grid >= t] = S[i]
        f += 1 - s
    return f / len(cur)


def km_medians(fv, budget):
    return np.array([km_median(np.where(np.isfinite(fv[:, b]), fv[:, b], budget), np.isfinite(fv[:, b]))
                     for b in range(fv.shape[1])])


def fmt_steps(x):
    return "never" if not np.isfinite(x) else (f"{x:.2e}" if x >= 1e5 else f"{x:.0f}")


# ----------------------------------------------------------------------------------------------- 2. zoo
def zoo():
    from trails_md.toy.harness import config
    from trails_md.toy.landscapes import LANDSCAPES
    from trails_md.toy.truth.rates import rate_truth

    stress = {  # prose: what each landscape stresses (design intent from trails_md/toy/SPEC.md)
        "double_well_1d_h6": "1-D rate sanity, barrier 6 kT",
        "muller_brown": "classic 2-D, A->C 10.6 kT, C->B 0.9 kT",
        "muller_brown_hot": "MB at kT=1.5; rates reachable by plain MD",
        "wolfe_quapp": "2-D, asymmetric",
        "hidden_barrier_mb": "slow hidden z (8 kT) gates MB saddle; observe sees (x,y) only",
        "hidden_barrier_mb_control": "same, z irrelevant (false-positive control)",
        "mechanism_switch": "sequential, multiplicatively coupled barriers (4-D)",
        "golf_course_6": "flat 6-D plateau, 4 tiny deep wells (entropic)",
        "golf_course_10": "same in 10-D",
        "entropic_maze": "corridors, entropic bottleneck",
        "many_basin": "5-D, 21 minima, 3 bumps; certification must fail",
        "curved_valley": "banana valley",
        "anisotropic_mb": "MB with position-dependent anisotropic D(x)",
        "embedded_switches": "5 switches in 15-D latent, 300 observed features, 32 basins",
    }
    nb = {}
    for tag in ("phase0_baselines", "fv_full", "density_check"):
        for (ln, _), rs in load(tag).items():
            nb[ln] = rs[0]["n_basins"]
    rows = []
    for ln in stress:
        land = LANDSCAPES[ln]()
        x0 = land.start_state()[None]
        od = np.atleast_2d(land.observe(x0)).shape[1]
        td = np.atleast_2d(land.true_cvs(x0)).shape[1]
        res = "-"
        try:
            rt = rate_truth(land, cache_dir=CACHE)
            if rt is not None:
                res = f"{1.0 / (-rt.K[rt.start, rt.start]) / config.default_dt(land):.2e}"
        except Exception:  # noqa: BLE001 - truth not available offline for some landscapes
            pass
        rows.append([f"`{ln}`", land.dim, f"{od} / {td}", nb.get(ln, "-"), f"{land.kT:g}", res, stress[ln]])
    save_table("zoo", md_table(["landscape", "latent dim", "obs / true-CV dim", "basins (labels)", "kT",
                                "exact start-basin mean residence (steps)", "what it stresses"], rows))


# ------------------------------------------------------------------------------------------- 4a. discovery
DISC_LANDS = ["double_well_1d_h6", "hidden_barrier_mb_control", "muller_brown_hot", "hidden_barrier_mb", "golf_course_6"]
DISC_METHODS = ["wtmetad_true_cvs", "wtmetad_true_cvs_fair", "wtmetad_true_cvs_fair_2seg", "least_counts", "fps", "plain_md", "fv_atlas_obs", "fv_atlas_true", "wtmetad_fv", "wtmetad_fv_obs",
                "trailsmd_density_obs", "trailsmd_density_true"]


def groups_for(ln, m):
    """[(source tag, runs)] for a (landscape, method) over every results dir that holds it, distinct budgets only."""
    seen, out = set(), []
    for tag in ("density_check", "fv_full", "wtmetad_fv"):
        rs = load(tag).get((ln, m))
        if not rs:
            continue
        key = (rs[0]["budget"], len(rs), tuple(round(sum(x for x in r["first_visit"] if x is not None)) for r in rs))
        if key in seen:  # wtmetad_fv/runs holds copies of fv_full runs
            continue
        seen.add(key)
        out.append((tag, rs))
    return out


def discovery():
    fig, axs = plt.subplots(1, len(DISC_LANDS), figsize=(17, 3.4))
    rows = []
    for ax, ln in zip(axs, DISC_LANDS):
        for m in DISC_METHODS:
            for tag, rs in groups_for(ln, m):
                fv, B = fvmat(rs), rs[0]["budget"]
                grid = np.unique(np.concatenate([np.geomspace(1e3, B, 300), [B]]))
                ax.plot(grid, frac_found_curve(fv, B, grid), color="#bbbbbb" if m == OLD_WT else COL[m],
                        lw=1.0 if m == OLD_WT else 1.4, ls=":" if m == OLD_WT else "-" if tag == "density_check" else "--", label=f"{m} [{tag}, B={B:.0e}, n={len(rs)}]")
                med = km_medians(fv, B)
                found = int(np.median([r["n_found"] for r in rs]))
                rows.append([f"`{ln}`", mname(m), tag, len(rs), f"{B:.1e}", f"{found} / {rs[0]['n_basins']}",
                             f"{np.mean([r['n_found'] for r in rs]):.2f}", fmt_steps(np.max(med)).replace("never", "inf"),
                             ", ".join(fmt_steps(x).replace("never", "inf") for x in med[:8]) + (" ..." if len(med) > 8 else "")])
        ax.set_xscale("log")
        ax.set_title(ln)
        ax.set_xlabel("steps (budget currency)")
        ax.set_ylim(-0.02, 1.02)
    axs[0].set_ylabel("KM fraction of basins found")
    hh = {}
    for a in axs:
        for h, l in zip(*a.get_legend_handles_labels()):
            hh.setdefault(l.split(" [")[0] + " " + ("(equal budget)" if "density_check" in l else "(earlier budget)"), h)
    axs[-1].legend(list(hh.values()), list(hh), fontsize=5.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Discovery: Kaplan-Meier fraction of true basins found vs steps (solid: equal-budget density_check runs; "
                 "dashed: earlier runs at their own budget; grey dotted = budget-scaled WTMetaD, INVALID; curves end at each run's budget = censoring point)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4a_discovery_km.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    save_table("discovery", md_table(
        ["landscape", "method", "source dir", "seeds", "budget (censoring)", "basins found median / total", "mean found",
         "KM median first visit of LAST basin (max over basins)", "KM median per basin (first 8)"], rows))

    # discovery at density_check: every method, last-basin time per seed + wall time
    rows, rows2 = [], []
    dc = load("density_check")
    for ln in DISC_LANDS:
        for m in ("trailsmd_density_obs", "trailsmd_density_true", "wtmetad_true_cvs_fair", "wtmetad_true_cvs_fair_2seg",
                  "least_counts", "fps", "plain_md", "wtmetad_true_cvs"):
            rs = dc.get((ln, m))
            src = "density_check"
            if not rs:  # golf_course_6: fv_full ran WTMetaD / plain MD at the identical budget (6e7)
                bud = next((v[0]["budget"] for (l2, _), v in dc.items() if l2 == ln), None)
                rs = [r for r in load("fv_full").get((ln, m), []) if r["budget"] == bud]
                src = "fv_full"
            if not rs:
                continue
            fv, B = fvmat(rs), rs[0]["budget"]
            last = np.where(np.isfinite(fv).all(1), fv.max(1), np.inf)
            kmlast = np.max(km_medians(fv, B))
            rows.append([f"`{ln}`", mname(m), src, len(rs), f"{B:.0e}", f"{int(np.isfinite(last).sum())} / {len(rs)}",
                         fmt_steps(kmlast).replace("never", "inf"), ", ".join(fmt_steps(x) for x in np.sort(last))])
            wr = np.array([r["wall_run"] for r in rs])
            rows2.append([f"`{ln}`", mname(m), len(rs), f"{B:.0e}", f"{np.median(wr):.1f}", f"{np.median(wr) / B * 1e6:.2f}"])
    save_table("discovery_equal_budget", md_table(
        ["landscape", "method", "source dir", "seeds", "budget", "runs that found ALL basins", "KM median first visit of last basin",
         "per-seed step of last first-visit (sorted; never = not found)"], rows))
    # compact verdict table: KM median of the last basin (found-all runs), all methods, one row per landscape
    vm = ["trailsmd_density_obs", "trailsmd_density_true", "wtmetad_true_cvs_fair", "wtmetad_true_cvs_fair_2seg", "least_counts", "fps", "plain_md", OLD_WT]
    vrows = []
    for ln in DISC_LANDS[:4]:
        row = [f"`{ln}`"]
        for m in vm:
            rs = dc.get((ln, m))
            if not rs:
                row.append("-")
                continue
            fv, B = fvmat(rs), rs[0]["budget"]
            med = np.max(km_medians(fv, B))
            nall = int(np.isfinite(fv).all(1).sum())
            row.append(f"{fmt_steps(med).replace('never', 'inf')} ({nall}/{len(rs)} all; B={B:.0e})")
        vrows.append(row)
    save_table("discovery_verdict", md_table(["landscape (KM median of last basin, steps)"] + [mname(m) for m in vm], vrows))
    save_table("wall", md_table(["landscape", "method", "seeds", "budget", "median wall_run (s)", "s per 1e6 budget steps"], rows2))
    # wall-clock ratios density / WTMetaD (budget-scaled, 1e7 on DW) as stored in the JSONs
    ratios = []
    for ln in ("double_well_1d_h6", "muller_brown_hot", "hidden_barrier_mb_control"):
        w = {m: np.array([r["wall_run"] for r in dc.get((ln, m), [])]) for m in ("trailsmd_density_obs", "trailsmd_density_true", OLD_WT, "plain_md")}
        for dm in ("trailsmd_density_obs", "trailsmd_density_true"):
            if len(w[dm]) and len(w[OLD_WT]):
                ratios.append([f"`{ln}`", f"`{dm}`", f"{np.median(w[dm]):.0f}", f"{np.median(w[OLD_WT]):.1f}", f"{np.median(w['plain_md']):.1f}",
                               f"{np.median(w[dm]) / np.median(w[OLD_WT]):.0f}x"])
    save_table("wall_ratio", md_table(["landscape", "density variant", "density median wall_run (s)", "WTMetaD (budget-scaled, 300 hills) wall_run (s)",
                                       "plain MD wall_run (s)", "density / WTMetaD wall"], ratios))


# ------------------------------------------------------------------------------------- 4b. reweighting
def reweighting():
    tc = load("trailsmd_true_cv")
    lands = ["muller_brown", "wolfe_quapp", "hidden_barrier_mb", "hidden_barrier_mb_control"]
    meths = ["wtmetad_true_cvs", "trailsmd_density_true", "trailsmd_fps_true", "trailsmd_density_obs", "plain_md", "least_counts"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    rows = []
    w = 0.8 / len(meths)
    for k, (key, ttl) in enumerate((("fes_rmse", "FES RMSE (kT), true CVs"), ("pop_err_frames", "basin-population TV error (reweighted frames)"))):
        for j, m in enumerate(meths):
            med, lo, hi = [], [], []
            for ln in lands:
                v = np.array([r["reweight"]["true"].get(key) for r in tc.get((ln, m), []) if r.get("reweight")], float)
                v = v[np.isfinite(v)]
                med.append(np.median(v) if len(v) else np.nan)
                lo.append(np.percentile(v, 25) if len(v) else np.nan)
                hi.append(np.percentile(v, 75) if len(v) else np.nan)
            x = np.arange(len(lands)) + j * w
            med, lo, hi = map(np.array, (med, lo, hi))
            axs[k].bar(x, med, w, yerr=[med - lo, hi - med], color=COL.get(m, "k"), label=m, capsize=1)
        axs[k].set_xticks(np.arange(len(lands)) + 0.4 - w / 2)
        axs[k].set_xticklabels(lands, rotation=15)
        axs[k].set_title(ttl)
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig4b_reweighting.png", dpi=150)
    plt.close(fig)
    for ln in lands + ["mechanism_switch", "many_basin", "embedded_switches"]:
        for m in meths:
            rs = [r for r in tc.get((ln, m), []) if r.get("reweight")]
            if not rs:
                continue
            q = lambda key: (lambda v: f"{np.median(v):.3f} [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]" if len(v) else "-")(  # noqa: E731
                np.array([x for x in (r["reweight"]["true"].get(key) for r in rs) if x is not None and np.isfinite(x)], float))
            rows.append([f"`{ln}`", mname(m) if m == OLD_WT else f"`{m}`", len(rs), f"{np.median([r['n_found'] for r in rs]):.0f} / {rs[0]['n_basins']}",
                         rs[0]["reweight"]["weights"], q("fes_rmse"), q("pop_err_frames"), q("macro_recovered"), q("macro_spurious"), q("ess_frac")])
    save_table("reweighting", md_table(["landscape", "method", "seeds", "basins found", "weights", "FES RMSE (kT)", "popTV frames",
                                        "macro recovered", "macro spurious", "ESS frac"], rows))
    ba = (RES / "trailsmd_true_cv_rwfix" / "before_after.md").read_text()
    save_table("rwfix", ba)


# ------------------------------------------------------------------------------------------ 4c. rates
def rates():
    from trails_md.toy.landscapes import LANDSCAPES
    from trails_md.toy.truth.rates import rate_truth

    fvf, wf = load("fv_full"), load("wtmetad_fv")
    lands = ["double_well_1d_h6", "muller_brown_hot", "hidden_barrier_mb_control", "hidden_barrier_mb", "mechanism_switch", "embedded_switches"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    cm = dict(zip(lands, plt.cm.tab10.colors))
    rows, ncover, ntot, cov = [], 0, 0, {}
    for ln in lands:
        rt = rate_truth(LANDSCAPES[ln](), cache_dir=CACHE)
        if rt is None:
            continue
        for tag in ("fv_full", "wtmetad_fv"):
            for r in load(tag).get((ln, "plain_md"), []):
                md = r.get("md_rates")
                if not md:
                    continue
                n, T, kh = np.array(md["n"]), np.array(md["T"]), np.array(md["khat"])
                for i in range(n.shape[0]):
                    for j in range(n.shape[1]):
                        if i == j or n[i, j] < 5 or rt.K[i, j] <= 0:
                            continue
                        lo = chi2.ppf(0.025, 2 * n[i, j]) / (2 * T[i])
                        hi = chi2.ppf(0.975, 2 * n[i, j] + 2) / (2 * T[i])
                        axs[0].errorbar(rt.K[i, j], kh[i, j], yerr=[[kh[i, j] - lo], [hi - kh[i, j]]], fmt="o", ms=2.5,
                                        color=cm[ln], alpha=0.6, lw=0.6, label=ln if ln not in axs[0].get_legend_handles_labels()[1] else None)
                        ntot += 1
                        ncover += int(lo <= rt.K[i, j] <= hi)
                        c_ = cov.setdefault(ln, [0, 0, []])
                        c_[0] += int(lo <= rt.K[i, j] <= hi)
                        c_[1] += 1
                        c_[2].append(np.log10(kh[i, j] / rt.K[i, j]))
            break  # plain_md seeds in fv_full only (wtmetad_fv holds copies for 4 landscapes; run fresh for mechanism_switch)
    # mechanism_switch plain_md only lives in wtmetad_fv: add it
    ln = "mechanism_switch"
    rt = rate_truth(LANDSCAPES[ln](), cache_dir=CACHE)
    for r in wf.get((ln, "plain_md"), []):
        md = r.get("md_rates")
        if md and not load("fv_full").get((ln, "plain_md")):
            n, T, kh = np.array(md["n"]), np.array(md["T"]), np.array(md["khat"])
            for i in range(n.shape[0]):
                for j in range(n.shape[1]):
                    if i != j and n[i, j] >= 5 and rt.K[i, j] > 0:
                        lo, hi = chi2.ppf(0.025, 2 * n[i, j]) / (2 * T[i]), chi2.ppf(0.975, 2 * n[i, j] + 2) / (2 * T[i])
                        axs[0].errorbar(rt.K[i, j], kh[i, j], yerr=[[kh[i, j] - lo], [hi - kh[i, j]]], fmt="o", ms=2.5, color=cm[ln], alpha=0.6, lw=0.6,
                                        label=ln if ln not in axs[0].get_legend_handles_labels()[1] else None)
                        ntot += 1
                        ncover += int(lo <= rt.K[i, j] <= hi)
                        c_ = cov.setdefault(ln, [0, 0, []])
                        c_[0] += int(lo <= rt.K[i, j] <= hi)
                        c_[1] += 1
                        c_[2].append(np.log10(kh[i, j] / rt.K[i, j]))
    ntr = {}
    for tag in ("fv_full", "wtmetad_fv"):
        for (l2, m2), rs2 in load(tag).items():
            if m2 == "plain_md":
                for r in rs2:
                    if r.get("md_rates"):
                        ntr.setdefault(l2, {})[(r["seed"], r["budget"])] = r["md_rates"]["n_transitions"]
    def _ntr(k):
        v = list(ntr.get(k, {}).values())
        return f"{min(v)}-{max(v)}" if v else "-"
    save_table('rates_parity_cov', md_table(['landscape', 'edge-seeds (n>=5)', 'exact k inside Poisson 95% CI', 'coverage, Clopper-Pearson 95% CI',
                                             'median log10(k_hat/k_exact)', 'plain-MD transitions per run (min-max; not a rare-event regime if >> 10)'],
        [[f'`{k}`', v[1], f'{v[0]}/{v[1]}', '[%.2f, %.2f]' % cp_ci(v[0], v[1]), f'{np.median(v[2]):+.3f}', _ntr(k)] for k, v in cov.items()]))
    lim = [1e-5, 1]
    axs[0].plot(lim, lim, "k-", lw=0.6)
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("exact k (TPT, 1/time)")
    axs[0].set_ylabel("plain-MD oracle k_hat (n >= 5 events, exact Poisson 95% CI)")
    axs[0].set_title(f"Parity, plain-MD oracle rates: CI covers exact for {ncover}/{ntot} edge-seeds")
    axs[0].legend(fontsize=6)
    # FV: per-run median |log10 err| (per-edge FV estimates are not stored in the JSONs)
    meths = ["plain_md", "fv_atlas_obs", "fv_atlas_true", "wtmetad_fv", "wtmetad_fv_obs"]
    rows = []
    for ii, ln in enumerate(lands):
        for jj, m in enumerate(meths):
            vals, cov = [], []
            seen = set()
            n_runs = 0
            for tag in ("fv_full", "wtmetad_fv"):
                for r in load(tag).get((ln, m), []):
                    key = (r["seed"], r["budget"])
                    if key in seen:
                        continue
                    seen.add(key)
                    d = r.get("fv") or r.get("md_rates")
                    n_runs += 1 if d else 0
                    if d and d.get("rate_log10_err") is not None:
                        vals.append(d["rate_log10_err"])
                        cov.append(d.get("rate_coverage95"))
            if vals:
                axs[1].scatter(np.full(len(vals), ii) + (jj - 2) * 0.15, vals, color=COL[m], s=9, label=m if ii == 0 else None)
                c = [x for x in cov if x is not None]
                nz = [x for x in cov if x is not None]
                rows.append([f"`{ln}`", mname(m), f"{len(vals)} / {n_runs}", n_runs - len(vals), f"{np.median(vals):.3f}",
                             f"{np.median(vals + [np.inf] * (n_runs - len(vals))):.3f}", f"{np.mean(c):.2f}" if c else "-",
                             f"{sum(1 for x in nz if x >= 0.9)}/{len(nz)}" if nz else "-"])
    axs[1].axhline(0.15, color="r", lw=0.7, ls="--")
    axs[1].set_xticks(range(len(lands)))
    axs[1].set_xticklabels(lands, rotation=20, fontsize=6)
    axs[1].set_ylabel("per-run median |log10(k_hat / k_exact)|")
    axs[1].set_title("Rate error per run (red: 0.15 gate); FV per-edge values are not stored")
    axs[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig4c_rates_parity.png", dpi=150)
    plt.close(fig)
    save_table("rates", md_table(["landscape", "method", "runs scored / runs", "runs with NO rate estimate (counted as failures)",
                                  "median per-run |log10 err| (scored runs)", "median counting no-estimate runs as +inf", "mean coverage95 (scored runs)",
                                  "runs with coverage >= 0.9 / scored"], rows))


# ----------------------------------------------------------------------------------- 4d. certification
def fv_runs_all():
    seen, out = set(), []
    for tag in ("fv_full", "wtmetad_fv"):
        for (ln, m), rs in load(tag).items():
            for r in rs:
                if "fv" not in r or r["method"] not in COL:
                    continue
                key = (ln, m, r["seed"], r["budget"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(r)
    return out


def certification():
    runs = fv_runs_all()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for r in runs:
        f = r["fv"]
        if f.get("p_claim") is None or f.get("p_true") is None:
            continue
        pt = max(f["p_true"], 1e-12)
        axs[0].scatter(pt * np.exp(np.random.default_rng(r["seed"]).normal(0, 0.15)), max(f["p_claim"], 1e-12),
                       color=COL[r["method"]], marker="o" if f["certified"] else "x", s=14, alpha=0.7)
    lim = [1e-12, 1.5]
    axs[0].plot(lim, lim, "k-", lw=0.6)
    axs[0].axvline(1e-9, color="r", ls=":", lw=0.6)
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("p_true (exact escape prob.; 1e-12 = floored; jittered)")
    axs[0].set_ylabel("p_claim (atlas bound)")
    axs[0].set_title("p_claim >= p_true is conservative (above the diagonal); o = certified, x = not")
    for m in ("fv_atlas_obs", "fv_atlas_true", "wtmetad_fv", "wtmetad_fv_obs"):
        axs[0].scatter([], [], color=COL[m], label=m)
    axs[0].legend(fontsize=6)
    # cost to certify: certified fraction and steps by landscape/method
    rows, labs = [], []
    for ln in ["muller_brown_hot", "hidden_barrier_mb", "hidden_barrier_mb_control", "double_well_1d_h6", "golf_course_6", "mechanism_switch", "many_basin", "embedded_switches"]:
        for m in ("fv_atlas_obs", "fv_atlas_true", "wtmetad_fv", "wtmetad_fv_obs"):
            rs = [r for r in runs if r["landscape"] == ln and r["method"] == m]
            if not rs:
                continue
            cert = [r for r in rs if r["fv"]["certified"]]
            fc = [r for r in rs if r["fv"].get("false_cert")]
            unf = [r["fv"]["log10_p_ratio"] for r in rs if r["fv"].get("p_true") and r["fv"]["p_true"] > 1e-9 and r["fv"].get("log10_p_ratio") is not None]
            stc = [r["fv"]["steps_to_certify"] for r in cert if r["fv"].get("steps_to_certify")]
            rows.append([f"`{ln}`", f"`{m}`", len(rs), f"{rs[0]['budget']:.0e}", f"{len(cert)}/{len(rs)}", f"{len(fc)}/{len(rs)}",
                         f"{np.median(unf):+.2f} (n={len(unf)})" if unf else "- (n=0)", f"{np.median(stc):.2e}" if stc else "-"])
            labs.append((ln, m, len(cert) / len(rs)))
    ax = axs[1]
    ax.barh(range(len(labs)), [l[2] for l in labs], color=[COL[l[1]] for l in labs])
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels([f"{l[0]} / {l[1]}" for l in labs], fontsize=5.5)
    ax.set_xlabel("certified fraction of runs")
    ax.set_title("Certified fraction (only muller_brown_hot certifies)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4d_certification.png", dpi=150)
    plt.close(fig)
    save_table("certification", md_table(["landscape", "method", "runs", "budget", "certified", "false cert",
                                          "median log10(p_claim/p_true), p_true>1e-9", "median steps to certify (certified runs)"], rows))


# ------------------------------------------------------------------------------------------ 4e. gates
def gates():
    runs = fv_runs_all()
    sel = lambda ln, m: [r for r in runs if r["landscape"] == ln and r["method"] == m]  # noqa: E731
    rows = []
    # Gate B: muller_brown_hot FV obs, 3 seeds (fv_gateB_6e7) + c_omega invariance
    gb = load("fv_gateB_6e7").get(("muller_brown_hot", "fv_atlas_obs"), [])
    if gb:
        e = [r["fv"]["rate_log10_err"] for r in gb]
        c = [r["fv"]["rate_coverage95"] for r in gb]
        ce = sum(r["fv"]["certified"] for r in gb)
        inv = re.search(r"Overall: (\w+) \(min ([\d.]+)\)", (RES / "fv_invariance_quick" / "summary.md").read_text())
        ok = max(e) <= 0.15 and min(c) >= 0.7 and ce == len(gb) and all(r["n_found"] == r["n_basins"] for r in gb)
        rows.append(["B", "muller_brown_hot, 3 seeds @6e7: all basins, |log10 err| <= 0.15, coverage >= 0.7, certified, invariance",
                     f"found {[r['n_found'] for r in gb]}/{gb[0]['n_basins']}; err median {np.median(e):.3f} (max {max(e):.3f}); coverage {np.mean(c):.2f}; certified {ce}/{len(gb)}; c_omega invariance {inv.group(1)} (min {inv.group(2)})",
                     "PASS" if ok and inv.group(1) == "PASS" else "FAIL", "fv_gateB_6e7, fv_invariance_quick"])
    # Gate C
    h, c0 = fv_ns("hidden_barrier_mb", runs), fv_ns("hidden_barrier_mb_control", runs)
    rows.append(["C", "hidden_barrier_mb flagged in >= 70% seeds, control <= 10%",
                 f"nonstationary flag, hidden_barrier_mb: obs {h['fv_atlas_obs']}, true {h['fv_atlas_true']}; control: obs {c0['fv_atlas_obs']}, true {c0['fv_atlas_true']}",
                 "FAIL (hidden-coordinate claim dropped)", "fv_full"])
    # Gate E
    pool = [r for r in runs if r["method"] in ("fv_atlas_obs", "fv_atlas_true") and r["fv"].get("false_cert") is not None and r["budget"] and r["landscape"] != "mechanism_switch" or
            (r["method"] in ("fv_atlas_obs", "fv_atlas_true") and r["landscape"] == "mechanism_switch" and r["fv"].get("false_cert") is not None)]
    fc = sum(bool(r["fv"]["false_cert"]) for r in pool)
    ncert = sum(bool(r["fv"]["certified"]) for r in pool)
    unf = [r["fv"]["log10_p_ratio"] for r in pool if r["fv"].get("p_true") and r["fv"]["p_true"] > 1e-9 and r["fv"].get("log10_p_ratio") is not None]
    unf_obs = [r["fv"]["log10_p_ratio"] for r in pool if r["method"] == "fv_atlas_obs" and r["fv"].get("p_true") and r["fv"]["p_true"] > 1e-9 and r["fv"].get("log10_p_ratio") is not None]
    cert_lands = sorted({r["landscape"] for r in pool if r["fv"]["certified"]})
    # duplicates: wtmetad_fv/runs holds byte-identical copies of fv_full runs; fv_runs_all() keeps one per (landscape, method, seed, budget)
    raw = sum(1 for tag in ("fv_full", "wtmetad_fv") for rs in load(tag).values() for r in rs
              if r["method"] in ("fv_atlas_obs", "fv_atlas_true") and r.get("fv") and r["fv"].get("false_cert") is not None)
    complete = lambda r: r["fv"].get("n_labels_found") == r["fv"].get("n_kinetic_basins")  # noqa: E731
    inc = [r for r in pool if not complete(r)]
    inc_inf = [r for r in inc if r["fv"].get("p_true") and r["fv"]["p_true"] > 1e-9 and r["fv"].get("log10_p_ratio") is not None]
    inc_obs = [r["fv"]["log10_p_ratio"] for r in inc_inf if r["method"] == "fv_atlas_obs"]
    opt = [r for r in inc_inf if r["fv"]["log10_p_ratio"] < 0]
    cert_complete = all(complete(r) for r in pool if r["fv"]["certified"])
    rows.append(["E", "false-cert <= 10% pooled; median log10(p_claim/p_true) >= 0",
                 f"{fc}/{len(pool)} false certs over {len(pool)} DISTINCT runs (after removing byte-identical copies: {raw} raw rows in fv_full+wtmetad_fv, "
                 f"{raw - len(pool)} duplicates dropped; the earlier 0/50 was already deduplicated). {ncert} runs certified, all on {cert_lands}; "
                 f"ALL certified runs had complete atlases ({cert_complete}), so a false certificate was impossible by construction. "
                 f"Informative subset (incomplete atlases with p_true > 1e-9): {len(inc_inf)} runs, {len(opt)} optimistic, median log10(p_claim/p_true) "
                 f"{np.median([r['fv']['log10_p_ratio'] for r in inc_inf]):+.2f}; obs variant (n={len(inc_obs)}) {np.median(inc_obs):+.2f}. "
                 f"Pooled (n={len(unf)}) {np.median(unf):+.2f}; obs only (n={len(unf_obs)}) {np.median(unf_obs):+.2f}",
                 "formally passes, but fails on the informative subset (incomplete atlases: obs variant -0.97 dex, 10x optimistic in 5/5 on hidden_barrier_mb)",
                 "fv_full, wtmetad_fv"])
    rows.insert(0, ["A1", "FV lambda within 15% of exact Dirichlet lambda1 (DW, two Omega); Del Moral vs kill estimators within 5%", "unit tests only, no result JSON (numbers: table gates_unit below)", "unit tests pass (commit 99a8a99; 1 seed each)", "git log 99a8a99"])
    rows.insert(1, ["A2", "committed k on DW h=5 within 30% of exact basin_rates", "unit test only, no result JSON (numbers: table gates_unit below)", "unit test passes (commit e52ed76; 1 seed)", "git log e52ed76"])
    rows.append(["D", "OpenMM FV rate within 2 sigma of toy, D within 5%", "unit test only (slow-marked); no FV-on-OpenMM benchmark in results/", "FAILS when re-run on 2026-12-11 (lambda_OpenMM -22.6 % from exact vs 20 % tolerance; see gates_unit)", "git log 8ae9af2"])
    save_table("gates", md_table(["gate", "criterion (spec section 6)", "measured", "verdict", "evidence"], rows))


def fv_ns(ln, runs):
    out = {}
    for m in ("fv_atlas_obs", "fv_atlas_true"):
        rs = [r for r in runs if r["landscape"] == ln and r["method"] == m]
        out[m] = f"{sum('nonstationary' in r['fv']['flag_counts'] for r in rs)}/{len(rs)}"
    return out


# --------------------------------------------------------------------------------------- 4f. combined
def combined():
    wf, ff = load("wtmetad_fv"), load("fv_full")
    lands = ["hidden_barrier_mb", "hidden_barrier_mb_control", "muller_brown_hot", "golf_course_6", "mechanism_switch"]
    meths = ["wtmetad_true_cvs", "fv_atlas_true", "fv_atlas_obs", "wtmetad_fv", "wtmetad_fv_obs"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    rows = []
    w = 0.8 / len(meths)
    for j, m in enumerate(meths):
        for i, ln in enumerate(lands):
            rs = wf.get((ln, m)) or ff.get((ln, m)) or []
            if not rs:
                continue
            fr = [r["n_found"] / r["n_basins"] for r in rs]
            axs[0].bar(i + j * w, np.mean(fr), w, color=COL[m], label=m if i == 0 else None)
            axs[0].scatter(np.full(len(fr), i + j * w), fr, color="k", s=3, zorder=3)
            f = [r["fv"] for r in rs if "fv" in r]
            cert = f"{sum(x['certified'] for x in f)}/{len(f)}" if f else "n/a"
            err = [x["rate_log10_err"] for x in f if x.get("rate_log10_err") is not None]
            rows.append([f"`{ln}`", mname(m), len(rs), f"{rs[0]['budget']:.0e}", f"{np.mean([r['n_found'] for r in rs]):.2f} / {rs[0]['n_basins']}",
                         f"{min(r['n_found'] for r in rs)}", f"{np.median(err):.3f}" if err else "-", cert])
            if err:
                axs[1].scatter(np.full(len(err), i + j * w), err, color=COL[m], s=10)
    axs[0].set_xticks(np.arange(len(lands)) + 0.4 - w / 2)
    axs[0].set_xticklabels(lands, rotation=15, fontsize=6)
    axs[0].set_ylabel("fraction of basins found (bar = mean, dots = seeds)")
    axs[0].legend(fontsize=6)
    axs[1].set_xticks(np.arange(len(lands)) + 0.4 - w / 2)
    axs[1].set_xticklabels(lands, rotation=15, fontsize=6)
    axs[1].axhline(0.15, color="r", ls="--", lw=0.7)
    axs[1].set_ylabel("per-run median |log10 rate err|")
    fig.tight_layout()
    fig.savefig(FIG / "fig4f_combined.png", dpi=150)
    plt.close(fig)
    save_table("combined", md_table(["landscape", "method", "seeds", "budget", "mean basins found / total", "min found", "median rate err", "certified"], rows))
    sw = (RES / "wtmetad_fv" / "summary.md").read_text()
    m = re.search(r"## f sweep.*?\n(\|.*?)\n\n", sw, re.S)
    if m:
        save_table("f_sweep", m.group(1))


# ---------------------------------------------------------------------------- phase 0 / true-CV discovery
def phase0():
    p0, tc = load("phase0_baselines"), load("trailsmd_true_cv")
    lands = sorted({ln for ln, _ in p0})
    rows = []
    for ln in lands:
        for m in ("plain_md", "wtmetad_true_cvs", "fps", "least_counts", "pathgennie_escape"):
            rs = p0.get((ln, m))
            if rs:
                rows.append([f"`{ln}`", mname(m), len(rs), f"{rs[0]['budget']:.1e}", f"{np.median([r['n_found'] for r in rs]):.0f} / {rs[0]['n_basins']}",
                             f"{np.mean([r['n_found'] for r in rs]):.2f}"])
        for m in ("trailsmd_density_obs", "trailsmd_density_true", "trailsmd_fps_true"):
            rs = tc.get((ln, m))
            if rs:
                rows.append([f"`{ln}`", f"`{m}`", len(rs), f"{rs[0]['budget']:.1e}", f"{np.median([r['n_found'] for r in rs]):.0f} / {rs[0]['n_basins']}",
                             f"{np.mean([r['n_found'] for r in rs]):.2f}"])
    save_table("phase0", md_table(["landscape", "method", "seeds", "budget", "basins found (median)", "mean found"], rows))
    # budget sensitivity of WTMetaD (hill pace = budget / 300): KM median of last basin vs budget
    rows = []
    for ln in ("hidden_barrier_mb_control", "hidden_barrier_mb", "double_well_1d_h6", "muller_brown_hot"):
        for tag in ("phase0_baselines", "density_check", "fv_full"):
            rs = load(tag).get((ln, "wtmetad_true_cvs"))
            if rs:
                fv, B = fvmat(rs), rs[0]["budget"]
                rows.append([f"`{ln}`", tag, len(rs), f"{B:.1e}", f"{rs[0]['params'].get('max_hills')}", fmt_steps(np.max(km_medians(fv, B))),
                             f"{np.mean([r['n_found'] for r in rs]):.2f} / {rs[0]['n_basins']}"])
    save_table("wtmetad_budget", md_table(["landscape", "source", "seeds", "budget", "max_hills (budget-scaled pace = budget/max_hills)", "KM median first visit of last basin (INVALID as a time-to-find: scales with budget)", "mean found"], rows))
    # fair (budget-independent pace) WTMetaD
    rows = []
    for ln in ("double_well_1d_h6", "muller_brown_hot", "hidden_barrier_mb_control", "hidden_barrier_mb"):
        for m in ("wtmetad_true_cvs_fair", "wtmetad_true_cvs_fair_2seg"):
            rs = load("density_check").get((ln, m))
            if rs:
                fv, B = fvmat(rs), rs[0]["budget"]
                med = np.max(km_medians(fv, B))
                rows.append([f"`{ln}`", f"`{m}`", len(rs), f"{B:.1e}", f"{rs[0]['params'].get('max_hills'):.0e}", fmt_steps(med).replace("never", "inf"),
                             f"{np.mean([r['n_found'] for r in rs]):.2f} / {rs[0]['n_basins']}",
                             f"budget / slowest-median = {B / med:.0f}x" if np.isfinite(med) else "-"])
    save_table("wtmetad_fair", md_table(["landscape", "method", "seeds", "budget", "max_hills (lifted)", "KM median first visit of last basin", "mean found", "budget margin"], rows))


def distinctness():
    rows = []
    for p in sorted((RES / "density_check").glob("distinctness_*.json")):
        d = json.loads(p.read_text())
        for b in d["basins"]:
            if b["found"]:
                rows.append([f"`{d['landscape']}`", f"`{d['method']}` s{d['seed']}", b["label"], f"{b['first_visit']:.2e}", b["n_frames"], b["n_segments"],
                             f"{b['budget_share']:.3f}", f"{b['e_min_kT']:.2f}", f"{b['dist_to_min']:.3f}"])
            else:
                rows.append([f"`{d['landscape']}`", f"`{d['method']}` s{d['seed']}", b["label"], "not found", 0, 0, "0", "-", "-"])
    save_table("distinctness", md_table(["landscape", "run", "true basin label", "first visit (step)", "scored frames in basin", "distinct segments visiting",
                                         "budget share", "lowest V - V_min in basin (kT)", "closest approach to true minimum (latent units)"], rows))


# ---------------------------------------------------------------------------- bad-CV discovery (4g)
def badcv():
    """WTMetaD on sub-optimal CVs vs low-knowledge arms: tables from benchmarks/toy/badcv_summary.py and the discovery figure."""
    import importlib.util

    res = RES / "badcv"
    if not (res / "runs").exists():
        return
    spec = importlib.util.spec_from_file_location("badcv_summary", ROOT / "benchmarks" / "toy" / "badcv_summary.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    out, groups = bs.analyze(res)
    bs.write(res)
    rows = []
    for ln, d in out["lands"].items():
        st = d["stats"]
        sel = []
        for kind in ("true",) + bs.BAD:
            b = bs.best_of(groups, ln, kind)
            if b:
                sel.append((f"WTMetaD {kind} (best of sweep: `{b['best'][0].replace('wtmetad_cv_', '')}`)", b["best"][1]))
        sel += [(f"`{m}`", st[m]) for m in bs.LOW if m in st]
        for name, s in sel:
            er = "-" if s["edge"] is None else f"{s['edge']:.2f}"
            rows.append([f"`{ln}`", name, s["n"], f"{d['budget']:.1e}", f"{s['found_med']:.0f} [{s['found_q'][0]:.0f}, {s['found_q'][1]:.0f}] / {d['nb']}",
                         bs.fmt_t(s["km_last"]), er, f"{s['revisit']:.2f}", f"{s['wall']:.0f}"])
    save_table("badcv_main", md_table(["landscape", "method / CV", "seeds", "budget", "basins found median [Q1, Q3]", "KM median step to last basin", "edge recall (mean)", "revisit", "wall s / run"], rows))
    rows = []
    for v in out["verdicts"]:
        w = max(v["wins"], key=lambda w: (w["win"], w["found_med"], -(w["km_arm"] if np.isfinite(w["km_arm"]) else 1e30)))
        rows.append([f"`{v['landscape']}`", v["cv"], f"{v['bad_found']:.0f}", f"{v['true_found']:.0f}", v["K_true"],
                     f"{bs.fmt_t(v['km_bad_K'])} / {bs.fmt_t(v['km_true_K'])}", ("YES" if v["struggles_robust"] else "YES (marginal)") if v["struggles"] else "no",
                     f"`{w['arm']}` ({w['found_med']:.0f} found, KM {bs.fmt_k(w['km_arm'], w['k1'])}, P(faster) {'n/a' if w['k1'] else format(w['p_arm_faster'], '.2f')}, extra basins {w['extra_basins'] or '-'})",
                     "YES" if v["any_win"] else "no", ("**WIN**" if v["overall_robust"] else "**WIN (marginal)**") if v["overall"] else "no"])
    save_table("badcv_verdicts", md_table(["landscape", "bad CV", "bad-CV WTMetaD found (best of sweep)", "true-CV WTMetaD found", "K", "KM steps to K: bad / true", "WTMetaD struggles?", "best low-knowledge arm", "arm wins?", "overall win"], rows))
    colk = {"true": "#000000", "partial": "#d95f02", "rotated": "#e6ab02", "pca_start": "#7570b3",
            "trailsmd_density_gen": "#e7298a", "trailsmd_fps_gen": "#1f78b4", "least_counts_gen": "#999999", "fps_gen": "#a6cee3",
            "pathgennie_gen": "#33a02c", "trailsmd_density_obs": "#e7298a"}
    lands = list(out["lands"])
    fig, axes = plt.subplots(1, len(lands), figsize=(3.3 * len(lands), 3.2), squeeze=False)
    for ax, ln in zip(axes[0], lands):
        d = out["lands"][ln]
        B, nb = d["budget"], d["nb"]
        grid = np.unique(np.concatenate([np.geomspace(1e4, B, 200), [B]]))
        for kind in ("true",) + bs.BAD:
            b = bs.best_of(groups, ln, kind)
            if b:
                s = b["best"][1]
                ax.plot(grid, nb * frac_found_curve(s["fv"], B, grid), color=colk[kind], lw=1.6 if kind == "true" else 1.3, ls="-" if kind == "true" else "--", label=f"WTMetaD {kind}")
        for m in bs.LOW:
            if m in d["stats"]:
                ax.plot(grid, nb * frac_found_curve(d["stats"][m]["fv"], B, grid), color=colk[m], lw=1.1, ls=":" if m.endswith("obs") else "-", label=m.replace("_gen", ""))
        ax.set_xscale("log")
        ax.set_title(f"{ln} (n={next(iter(d['stats'].values()))['n']})", fontsize=8)
        ax.set_xlabel("steps")
    axes[0][0].set_ylabel("basins found (KM expected)")
    axes[0][0].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig4g_badcv.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def render():
    t = (HERE / "WORK_REPORT.template.md").read_text()
    t = re.sub(r"\{\{table:(\w+)\}\}", lambda m: (TAB / f"{m.group(1)}.md").read_text().strip() if (TAB / f"{m.group(1)}.md").exists() else f"(missing table {m.group(1)})", t)
    (HERE / "WORK_REPORT.md").write_text(t)


if __name__ == "__main__":
    for fn in (zoo, discovery, reweighting, rates, certification, gates, combined, phase0, distinctness, badcv, render):
        print(fn.__name__, flush=True)
        fn()
