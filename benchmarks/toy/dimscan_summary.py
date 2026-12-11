"""Analysis of the dimension-scan benchmark with HELD-OUT sweep selection and bootstrap confidence intervals.

    python benchmarks/toy/dimscan_summary.py --res benchmarks/toy/results/dimscan/B [--out DIR]
    (also works on stage A: --res .../A)

Protocol (docs/work_report/preregistration_dimscan.md):
* seeds 0-4 are TUNING seeds: for every swept arm family (WTMetaD-all, PBMetaD, WTMetaD-true reference, old bad-CV WTMetaD)
  the configuration with the smallest Kaplan-Meier median time to ALL basins on the tuning seeds is chosen (ties: more basins
  found, then smaller mean censored time); the best of the three spawners is chosen the same way;
* seeds 5-9 are EVALUATION seeds: every reported number (primary endpoint: time to all slow basins, KM median) comes from them;
  the same quantities over all 10 seeds are given as a sensitivity column;
* CIs: percentile bootstrap (2000 resamples, fixed RNG) over seeds; the CI of a speed ratio resamples the two arms
  independently (inf / inf resamples are dropped; a ratio with an infinite numerator is inf).
Right-censoring: a seed that does not find every basin is censored at the budget; KM median = inf if the curve never gets to 0.5.
Pathway metrics (secondary; trails_md/toy/harness/pathway.py) and wall clock are averaged over the same seeds.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trails_md.toy.harness.metrics import km_median  # noqa: E402

TUNE = list(range(5))
EVAL = list(range(5, 10))
NBOOT = 2000
SWEPT = {  # family -> regex of its configurations
    "WTMetaD-all": r"wtmetad_cv_all_bf\d+_h\d+",
    "PBMetaD-all (PLUMED)": r"pbmetad_bf\d+_h\d+",
    "PBMetaD-all (numpy)": r"pbmetad_np_bf\d+_h\d+",
    "WTMetaD-true (reference)": r"wtmetad_cv_true_bf\d+_h\d+",
    "WTMetaD-partial": r"wtmetad_cv_partial_bf\d+_h\d+",
    "WTMetaD-pca_start": r"wtmetad_cv_pca_start_bf\d+_h\d+",
}
SINGLE = {"plain MD": "plain_md", "OPES-explore PCA": "opes_pca", "OPES-explore TICA": "opes_tica",
          "density (all)": "trailsmd_density_gen", "fps (all)": "trailsmd_fps_gen", "least-counts (all)": "least_counts_gen",
          "density (partial CV)": "trailsmd_density_partial", "fps (partial CV)": "trailsmd_fps_partial",
          "density (PCA CV)": "trailsmd_density_pca_start", "fps (PCA CV)": "trailsmd_fps_pca_start"}
SPAWNER_FAMILIES = ["density (all)", "fps (all)", "least-counts (all)"]
BIAS_FAMILIES = ["WTMetaD-all", "PBMetaD-all (PLUMED)", "PBMetaD-all (numpy)", "OPES-explore PCA", "OPES-explore TICA"]
REFERENCE = ["WTMetaD-true (reference)"]


def load(res: Path):
    g: dict = {}
    for p in sorted((res / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        g.setdefault((r["landscape"], r["method"]), {})[int(r["seed"])] = r
    return g


def t_all(r):
    """Time to the last basin (inf if some basin was never found)."""
    fv = [np.inf if v is None else v for v in r["first_visit"]]
    return float(np.max(fv))


def km_all(runs, budget):
    """KM median of the time to all basins over runs (right-censored at the budget)."""
    if not runs:
        return np.nan
    t = np.array([t_all(r) for r in runs])
    ev = np.isfinite(t)
    return km_median(np.where(ev, t, budget), ev)


def _score(runs, budget):
    km = km_all(runs, budget)
    found = np.mean([r["n_found"] for r in runs]) if runs else 0.0
    cens = np.mean([min(t_all(r), budget) for r in runs]) if runs else np.inf
    return (bool(np.isfinite(km)), -km if np.isfinite(km) else 0.0, found, -cens)


def pick_config(cands, seeds_tune, budget, min_tune=3):
    """Best configuration (name) among {name: {seed: run}} on the tuning seeds; falls back to all seeds with a flag."""
    best, bscore, used_all = None, None, False
    for nm, byseed in cands.items():
        runs = [byseed[s] for s in seeds_tune if s in byseed]
        if len(runs) < min_tune:
            runs, used_all = list(byseed.values()), True
        sc = _score(runs, budget)
        if bscore is None or sc > bscore:
            best, bscore = nm, sc
    return best, used_all


def boot_km(runs, budget, rng, n=NBOOT):
    """Bootstrap distribution of the KM median time to all basins over seeds."""
    if not runs:
        return np.array([])
    t = np.array([t_all(r) for r in runs])
    ev = np.isfinite(t)
    tt = np.where(ev, t, budget)
    out = np.empty(n)
    for i in range(n):
        j = rng.integers(0, len(t), len(t))
        out[i] = km_median(tt[j], ev[j])
    return out


def ci(x, q=(2.5, 97.5)):
    x = np.asarray(x, float)
    return (float(np.percentile(x, q[0], method="nearest")), float(np.percentile(x, q[1], method="nearest"))) if len(x) else (np.nan, np.nan)


def ratio_ci(num_runs, den_runs, budget, rng, n=NBOOT):
    """(point ratio of KM medians num/den, bootstrap CI, fraction of resamples dropped). inf numerator -> inf."""
    a, b = km_all(num_runs, budget), km_all(den_runs, budget)
    ba, bb = boot_km(num_runs, budget, rng, n), boot_km(den_runs, budget, rng, n)
    if not len(ba) or not len(bb):
        return np.nan, (np.nan, np.nan), 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ba / np.maximum(bb, 1.0)
    ok = ~np.isnan(r) & ~(np.isinf(ba) & np.isinf(bb)) & np.isfinite(bb)
    pt = (a / max(b, 1.0)) if np.isfinite(b) else np.nan
    return pt, ci(r[ok]), float(1 - ok.mean())


def fmt(x, p=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return "inf" if not np.isfinite(x) else f"{x:.{p}g}"


def fmt_ci(pt, c):
    return f"{fmt(pt)} [{fmt(c[0])}, {fmt(c[1])}]"


def family_runs(groups, ln, seeds, budget, use_all_seeds=False, tune=TUNE):
    """-> {family: dict(config, runs(eval), runs_all, used_all_seeds)} with held-out selection."""
    out = {}
    for fam, rx in SWEPT.items():
        cands = {m: byseed for (l, m), byseed in groups.items() if l == ln and re.fullmatch(rx, m)}
        if not cands:
            continue
        best, flag = pick_config(cands, tune, budget)
        by = cands[best]
        out[fam] = dict(config=best, tuned_on_all=flag, runs=[by[s] for s in seeds if s in by], runs_all=list(by.values()),
                        n_configs=len(cands))
    for fam, m in SINGLE.items():
        by = groups.get((ln, m))
        if by:
            out[fam] = dict(config=m, tuned_on_all=False, runs=[by[s] for s in seeds if s in by], runs_all=list(by.values()), n_configs=1)
    sp = {f: out[f] for f in SPAWNER_FAMILIES if f in out}
    if sp:  # best spawner chosen on the tuning seeds
        bestf, flag = None, False
        bscore = None
        for f, d in sp.items():
            tr = [r for r in d["runs_all"] if int(r["seed"]) in tune]
            sc = _score(tr if len(tr) >= 3 else d["runs_all"], budget)
            if bscore is None or sc > bscore:
                bestf, bscore, flag = f, sc, len(tr) < 3
        out["best spawner"] = dict(out[bestf], config=f"{bestf}: {out[bestf]['config']}", tuned_on_all=flag)
    return out


def secondary(runs):
    def mean(key, sub=None):
        v = [(r[sub][key] if sub else r[key]) for r in runs]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None

    return dict(found=float(np.mean([r["n_found"] for r in runs])) if runs else None,
                stitched_edge_recall=mean("stitched_edge_recall", "pathway"), edge_recall_old=mean("edge_recall"),
                saddle_crossed_unbiased=mean("saddle_crossed_unbiased", "pathway"),
                barrier_err_mean_abs=mean("barrier_err_mean_abs", "pathway"), wall_s=mean("wall_run"))


def analyze_landscape(groups, ln, seed=0):
    budget = next(next(iter(by.values()))["budget"] for (l, m), by in groups.items() if l == ln)
    nb = next(next(iter(by.values()))["n_basins"] for (l, m), by in groups.items() if l == ln)
    fams = family_runs(groups, ln, EVAL, budget)
    rng = np.random.default_rng(seed)
    res = dict(landscape=ln, budget=budget, n_basins=nb, families={})
    sp = fams.get("best spawner")
    for fam, d in fams.items():
        if not d["runs"]:
            continue
        km = km_all(d["runs"], budget)
        c = ci(boot_km(d["runs"], budget, rng))
        e = dict(config=d["config"], n_eval=len(d["runs"]), km=km, km_ci=c, km_all10=km_all(d["runs_all"], budget),
                 tuned_on_all=d["tuned_on_all"], n_configs=d["n_configs"], **secondary(d["runs"]))
        if sp is not None and fam != "best spawner" and sp["runs"]:
            r, rc, drop = ratio_ci(d["runs"], sp["runs"], budget, rng)
            e["ratio_vs_best_spawner"] = dict(point=r, ci=rc, dropped=drop)
        pm = fams.get("plain MD")
        if pm is not None and sp is not None and fam == "best spawner" and pm["runs"]:
            r, rc, drop = ratio_ci(pm["runs"], d["runs"], budget, rng)
            e["plain_over_spawner"] = dict(point=r, ci=rc, dropped=drop)
        res["families"][fam] = e
    return res


def verdict_for_cell(res):
    """Win / kill ingredients for one (D, mode) cell from ``analyze_landscape`` output."""
    F = res["families"]
    if "best spawner" not in F:
        return dict(win=None)
    bias = [f for f in BIAS_FAMILIES if f in F and not (f == "PBMetaD-all (numpy)" and "PBMetaD-all (PLUMED)" in F)]
    beats = {}
    for f in bias:
        rr = F[f]["ratio_vs_best_spawner"]
        beats[f] = bool(np.isfinite(rr["point"]) or rr["point"] == np.inf) and rr["point"] >= 2.0 and rr["ci"][0] > 1.0
    po = F["best spawner"].get("plain_over_spawner")
    beats_plain = bool(po and po["point"] >= 3.0 and po["ci"][0] > 1.0)
    within2 = [f for f in bias if f in ("PBMetaD-all (PLUMED)", "PBMetaD-all (numpy)", "OPES-explore PCA", "OPES-explore TICA")
               and F[f]["ratio_vs_best_spawner"]["point"] <= 2.0]
    plain_level = bool(po and not (po["ci"][0] > 1.0))
    return dict(win=bool(beats and all(beats.values()) and beats_plain), beats=beats, beats_plain=beats_plain,
                bias_families=bias, pb_or_opes_within_2x=within2, spawner_at_plain_level=plain_level)


def scan_report(groups, out_md, out_json):
    lands = sorted({l for (l, m) in groups})
    results = {ln: analyze_landscape(groups, ln) for ln in lands}
    for ln in lands:
        results[ln]["verdict_cell"] = verdict_for_cell(results[ln])
    L = ["# Dimension-scan summary (held-out sweep selection, bootstrap CIs)", "",
         "Selection on seeds 0-4, reporting on seeds 5-9 (n = 5 per arm). Primary endpoint: KM median time to ALL basins "
         "(steps; inf = median not reached within the budget), 95 % percentile-bootstrap CI over seeds in brackets. "
         "Ratio columns are KM(arm) / KM(best spawner): > 1 means the spawner is faster.", ""]
    parsed = {}
    for ln in lands:
        m = re.fullmatch(r"slowfast_d(\d)_D(\d+)_([abc])", ln)
        parsed[ln] = (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None
    scan = [ln for ln in lands if parsed[ln]]
    other = [ln for ln in lands if not parsed[ln]]
    for ds in sorted({parsed[l][0] for l in scan}):
        for mode in "abc":
            cells = sorted([l for l in scan if parsed[l][0] == ds and parsed[l][2] == mode], key=lambda l: parsed[l][1])
            if not cells:
                continue
            L += [f"## slowfast d_s = {ds}, mode ({mode})", ""]
            fam_order = ["plain MD", "WTMetaD-all", "PBMetaD-all (PLUMED)", "PBMetaD-all (numpy)", "OPES-explore PCA", "OPES-explore TICA",
                         "density (all)", "fps (all)", "least-counts (all)", "best spawner", "WTMetaD-true (reference)"]
            L += ["| D | " + " | ".join(fam_order) + " | win? |", "|---|" + "---|" * (len(fam_order) + 1)]
            wins = []
            for ln in cells:
                r = results[ln]
                row = []
                for f in fam_order:
                    e = r["families"].get(f)
                    if e is None:
                        row.append("-")
                        continue
                    s = fmt_ci(e["km"], e["km_ci"]) + f" ({e['found']:.1f}/{r['n_basins']})"
                    if f not in ("best spawner", "plain MD", "WTMetaD-true (reference)") and "ratio_vs_best_spawner" in e:
                        rr = e["ratio_vs_best_spawner"]
                        s += f" x{fmt(rr['point'], 2)}"
                    row.append(s)
                v = r["verdict_cell"]
                wins.append((parsed[ln][1], v.get("win")))
                L.append(f"| {parsed[ln][1]} | " + " | ".join(row) + f" | {'WIN' if v.get('win') else 'no'} |")
            wd = [d for d, w in wins if w]
            L += ["", f"Win D values (best spawner >= 2x faster, CI excl. 1, than every no-knowledge bias arm AND >= 3x faster than plain MD, CI excl. 1): "
                      f"{wd if wd else 'none'}."]
            kill_pb = all(results[ln]["verdict_cell"].get("pb_or_opes_within_2x") for ln in cells)
            L += [f"Kill check 1 (PBMetaD or OPES-explore within 2x of the best spawner at every D): {'KILL' if kill_pb else 'not triggered'}."]
            if mode == "b":
                big = [ln for ln in cells if parsed[ln][1] >= 8]
                kill_b = bool(big) and all(results[ln]["verdict_cell"].get("spawner_at_plain_level") for ln in big)
                L += [f"Kill check 2 (spawners at plain-MD level for D >= 8 in mode b): {'KILL' if kill_b else 'not triggered'}."]
            L += ["", "Selected configurations (tuning seeds): " + "; ".join(
                f"D={parsed[ln][1]}: " + ", ".join(f"{f}={results[ln]['families'][f]['config'].replace('wtmetad_cv_', '')}" for f in ('WTMetaD-all', 'PBMetaD-all (PLUMED)') if f in results[ln]['families'])
                for ln in cells), ""]
            L += ["Pathway endpoints (secondary; mean over evaluation seeds): stitched edge recall / saddles crossed within one unbiased segment / mean |barrier error| (kT) / wall s per run:", ""]
            L += ["| D | " + " | ".join(fam_order) + " |", "|---|" + "---|" * len(fam_order)]
            for ln in cells:
                row = []
                for f in fam_order:
                    e = results[ln]["families"].get(f)
                    row.append("-" if e is None else f"{fmt(e['stitched_edge_recall'], 2)} / {fmt(e['saddle_crossed_unbiased'], 2)} / {fmt(e['barrier_err_mean_abs'], 2)} / {fmt(e['wall_s'], 3)}")
                L.append(f"| {parsed[ln][1]} | " + " | ".join(row) + " |")
            L += [""]
    for ln in other:
        r = results[ln]
        L += [f"## {ln}", "", f"budget {r['budget']:.2e}, {r['n_basins']} basins.", "",
              "| arm | selected config | KM time to all basins [95 % CI] | KM, all 10 seeds | basins found | x best spawner (CI) | stitched edge recall | wall s |", "|---|---|---|---|---|---|---|---|"]
        for f, e in r["families"].items():
            rr = e.get("ratio_vs_best_spawner")
            L.append(f"| {f} | `{e['config']}`{' (tuned on all seeds: too few tuning seeds)' if e['tuned_on_all'] else ''} | {fmt_ci(e['km'], e['km_ci'])} | {fmt(e['km_all10'])} | "
                     f"{e['found']:.1f}/{r['n_basins']} | {fmt_ci(rr['point'], rr['ci']) if rr else '-'} | {fmt(e['stitched_edge_recall'], 2)} | {fmt(e['wall_s'], 3)} |")
        L.append("")
    Path(out_md).write_text("\n".join(L) + "\n")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else ("inf" if np.isinf(o) else float(o))
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        return o

    Path(out_json).write_text(json.dumps(clean(results), indent=1))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True, help="directory with runs/*.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = Path(a.res)
    out = Path(a.out) if a.out else res
    out.mkdir(parents=True, exist_ok=True)
    groups = load(res)
    scan_report(groups, out / "dimscan_summary.md", out / "dimscan_summary.json")
    print(f"wrote {out / 'dimscan_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
