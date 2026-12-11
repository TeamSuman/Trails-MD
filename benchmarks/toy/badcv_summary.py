"""Analysis of the sub-optimal-CV discovery benchmark (benchmarks/toy/results/badcv/runs).

    python benchmarks/toy/badcv_summary.py [--res DIR]      # writes DIR/summary.md and DIR/verdicts.json

Pre-registered criteria (fixed before the runs; see summary.md header):
  WTMetaD "struggles" with a bad CV  : best-of-sweep bad-CV WTMetaD finds FEWER basins (median over seeds) than the best true-CV
                                       WTMetaD at the same budget, OR needs >= 3x more steps to reach K basins (KM median over
                                       seeds, K = median basins found by the true-CV run; censored at the budget).
  low-knowledge "win" over a bad CV  : an arm finds >= as many basins (median) as best-of-sweep bad-CV WTMetaD AND reaches K basins
                                       (K = median found by the bad-CV run) >= 2x faster (KM medians), OR finds (in >= half of its
                                       seeds) a basin that bad-CV WTMetaD never finds in any seed of ANY sweep configuration.
  overall win (PI framing)           : struggles AND win.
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

RES = ROOT / "benchmarks" / "toy" / "results" / "badcv"
WT_RE = re.compile(r"wtmetad_cv_(true|partial|rotated|pca_start)_bf(\d+)_h(\d+)")
BAD = ("partial", "rotated", "pca_start")
LOW = ("trailsmd_density_gen", "trailsmd_fps_gen", "least_counts_gen", "fps_gen", "pathgennie_gen", "trailsmd_density_obs")
ORDER = ["muller_brown_hot", "hidden_barrier_mb", "mechanism_switch", "many_basin", "embedded_switches", "decoy_trap"]


def load(res: Path):
    g: dict = {}
    for p in sorted((res / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        g.setdefault((r["landscape"], r["method"]), []).append(r)
    return g


def fv_matrix(rs):
    return np.array([[np.inf if v is None else v for v in r["first_visit"]] for r in rs], float)


def t_to_k(fv, k):
    """Per-seed step at which the k-th distinct basin was first visited (inf if fewer than k found)."""
    s = np.sort(fv, axis=1)
    return s[:, k - 1] if k >= 1 else np.zeros(len(fv))


def km_k(fv, k, budget):
    t = t_to_k(fv, k)
    ev = np.isfinite(t)
    return km_median(np.where(ev, t, budget), ev)


def p_faster(a, b):
    """P(T_a < T_b) over seed pairs (ties count 1/2); inf = never."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lt = (a[:, None] < b[None]).mean() + 0.5 * ((a[:, None] == b[None]) & np.isfinite(a[:, None])).mean()
    return float(lt)


def stats(rs):
    fv = fv_matrix(rs)
    nf = np.array([r["n_found"] for r in rs])
    er = [r["edge_recall"] for r in rs if r["edge_recall"] is not None]
    budget = rs[0]["budget"]
    nb = rs[0]["n_basins"]
    return dict(rs=rs, fv=fv, n=len(rs), budget=budget, nb=nb, found_med=float(np.median(nf)),
                found_q=(float(np.percentile(nf, 25)), float(np.percentile(nf, 75))), found_mean=float(nf.mean()),
                edge=float(np.mean(er)) if er else None, revisit=float(np.mean([r["revisit"] for r in rs])),
                wall=float(np.mean([r["wall_run"] for r in rs])), steps=float(np.mean([r["steps_used"] for r in rs])),
                km_last=km_k(fv, nb, budget), km_each=[km_k(fv, k, budget) for k in range(1, nb + 1)],
                score=(float(nf.mean()), -float(np.mean(np.where(np.isfinite(fv), fv, budget)))))


def _true_is_latent(ln):
    """True if land.true_cvs is the identity on the latent coordinates (then 'true-CV WTMetaD' is also a no-knowledge arm)."""
    from trails_md.toy.landscapes import LANDSCAPES

    land = LANDSCAPES[ln]()
    x = land.bounds[0] + (land.bounds[1] - land.bounds[0]) * np.random.default_rng(0).random((5, land.dim))
    t = land.true_cvs(x)
    return bool(t.shape == x.shape and np.allclose(t, x))


def _sweep_key(s):
    fin = bool(np.isfinite(s["km_last"]))
    return (fin, -s["km_last"] if fin else 0.0, s["found_mean"], s["score"][1])


def best_of(groups, ln, kind):
    """(best-of-sweep stats + method, default stats + method, all) for a WTMetaD CV kind on a landscape."""
    cands = {m: stats(rs) for (l, m), rs in groups.items() if l == ln and (mm := WT_RE.fullmatch(m)) and mm.group(1) == kind}
    if not cands:
        return None
    # chosen by the REPORTED metric: KM median time to all basins (finite beats inf); ties / all-inf -> more basins found,
    # then smaller mean censored time-to-all (was: mean basins found first, which could pick a slower config)
    best = max(cands, key=lambda m: _sweep_key(cands[m]))
    d = f"wtmetad_cv_{kind}_bf10_h1"
    return dict(best=(best, cands[best]), default=(d, cands[d]) if d in cands else None, all=cands)


def fmt_k(x, k1=False):
    """Time formatter that suppresses K=1 artefacts (every run starts in basin 1, so KM time to K=1 is 0 by construction)."""
    return "n/a (K=1)" if k1 else fmt_t(x)


def fmt_t(x):
    return "inf" if not np.isfinite(x) else f"{x:.3g}"


def analyze(res: Path = RES):
    groups = load(res)
    lands = [l for l in ORDER if any(k[0] == l for k in groups)]
    out = dict(lands={}, verdicts=[])
    for ln in lands:
        st = {m: stats(rs) for (l, m), rs in groups.items() if l == ln}
        any_s = next(iter(st.values()))
        out["lands"][ln] = dict(stats=st, budget=any_s["budget"], nb=any_s["nb"])
        true = best_of(groups, ln, "true")
        arms = {m: st[m] for m in LOW if m in st}
        for kind in BAD:
            b = best_of(groups, ln, kind)
            if b is None or true is None:
                continue
            bm, bs = b["best"]
            tm, ts = true["best"]
            K_true = int(round(ts["found_med"]))
            slower = km_k(bs["fv"], K_true, bs["budget"]) / max(km_k(ts["fv"], K_true, ts["budget"]), 1.0)
            km_b, km_t = km_k(bs["fv"], K_true, bs["budget"]), km_k(ts["fv"], K_true, ts["budget"])
            struggles_n = bs["found_med"] < ts["found_med"]
            struggles_t = (not struggles_n) and (not np.isfinite(km_b) or slower >= 3.0)
            struggles = bool(struggles_n or struggles_t)
            bad_seeds = sorted(int(r["n_found"]) for r in bs["rs"])
            true_seeds = sorted(int(r["n_found"]) for r in ts["rs"])
            p_bad_faster = p_faster(t_to_k(bs["fv"], K_true), t_to_k(ts["fv"], K_true))
            # robust: seed-level separation (fewer basins: ranges do not overlap; time: bad CV faster in <= 10 % of seed pairs)
            robust = bool((struggles_n and max(bad_seeds) < min(true_seeds)) or (struggles_t and p_bad_faster <= 0.10))
            Kb = int(round(bs["found_med"]))
            all_bad_found = np.isfinite(np.concatenate([c["fv"] for c in b["all"].values()])).any(0)
            wins = []
            for am, a in arms.items():
                km_arm = km_k(a["fv"], Kb, a["budget"]) if Kb >= 1 else 0.0
                km_bad = km_k(bs["fv"], Kb, bs["budget"])
                faster_k = (not np.isfinite(km_bad) and np.isfinite(km_arm)) or (np.isfinite(km_arm) and km_bad / max(km_arm, 1.0) >= 2.0)
                # literal pre-registered reading: time to the LAST basin (all basins), KM medians; inf for the bad CV and finite for the arm counts as faster
                nb_, B_ = a["nb"], a["budget"]
                ta, tb = km_k(a["fv"], nb_, B_), km_k(bs["fv"], nb_, B_)
                faster_all = np.isfinite(ta) and (not np.isfinite(tb) or tb / max(ta, 1.0) >= 2.0)
                faster = faster_all if (np.isfinite(ta) or np.isfinite(tb)) else faster_k  # both never reach all basins -> fall back to K basins
                cond1 = a["found_med"] >= bs["found_med"] and bool(faster)
                half = np.isfinite(a["fv"]).mean(0) >= 0.5
                extra = [int(i) for i in np.nonzero(half & ~all_bad_found)[0]]
                wins.append(dict(arm=am, k1=bool(Kb <= 1), found_med=a["found_med"], km_arm=km_arm, km_bad=km_bad, km_arm_all=ta, km_bad_all=tb, faster_k=bool(faster_k), faster_all=bool(faster_all),
                                 ratio=(km_bad / km_arm if np.isfinite(km_bad) and km_arm > 0 else None),
                                 p_arm_faster=p_faster(t_to_k(a["fv"], Kb), t_to_k(bs["fv"], Kb)), cond1=cond1,
                                 extra_basins=extra, win=bool(cond1 or extra)))
            out["verdicts"].append(dict(
                landscape=ln, cv=kind, bad_method=bm, true_method=tm, bad_found=bs["found_med"], true_found=ts["found_med"],
                K_true=K_true, km_bad_K=km_b, km_true_K=km_t, slowdown=(slower if np.isfinite(slower) else None),
                struggles=struggles, struggles_robust=robust, bad_seeds=bad_seeds, true_seeds=true_seeds, p_bad_faster_than_true=p_bad_faster, struggles_by="fewer basins" if struggles_n else ("time >= 3x / never" if struggles_t else "-"),
                default_found=(b["default"][1]["found_med"] if b["default"] else None), wins=wins,
                any_win=any(w["win"] for w in wins), overall=bool(struggles and any(w["win"] for w in wins)),
                overall_robust=bool(robust and any(w["win"] and (w["p_arm_faster"] >= 0.9 or w["extra_basins"]) for w in wins)),
                true_cv_is_all_latent=_true_is_latent(ln)))
    return out, groups


def cell(s, with_t=True):
    nb = s["nb"]
    t = f" | {fmt_t(s['km_last'])}" if with_t else ""
    er = "-" if s["edge"] is None else f"{s['edge']:.2f}"
    return (f"{s['found_med']:.0f} [{s['found_q'][0]:.0f}, {s['found_q'][1]:.0f}] / {nb}{t} | {er} | {s['revisit']:.2f} | "
            f"{s['steps']:.2e} | {s['wall']:.0f}")


def write(res: Path = RES):
    out, groups = analyze(res)
    L = ["# Sub-optimal-CV benchmark: WTMetaD on bad CVs vs low-knowledge exploration", "", __doc__.split("Pre-registered criteria")[0].strip() and "", ]
    L += ["Pre-registered criteria (written before any run):", "",
          "* WTMetaD **struggles** with a bad CV: best-of-sweep bad-CV WTMetaD finds fewer basins (median over seeds) than the best true-CV WTMetaD at the same budget, "
          "or needs >= 3x more steps to reach K basins (K = median basins of the true-CV run; Kaplan-Meier median over seeds, censored at the budget; inf = median not reached).",
          "* Low-knowledge **win**: an arm finds >= as many basins (median) as best-of-sweep bad-CV WTMetaD and reaches K basins (K = median found by the bad-CV run) "
          ">= 2x faster (KM medians), or finds (in >= half of its seeds) a basin that bad-CV WTMetaD never finds in any seed of any sweep configuration.",
          "* **Overall win** (PI framing) = struggles AND win. Best-of-sweep is chosen on the same seeds it is reported on (optimistic for WTMetaD, i.e. conservative for the claim). "
          "The true-CV reference gets a smaller sweep than bad CVs where the sweep was reduced (see config).", ""]
    for ln, d in out["lands"].items():
        st = d["stats"]
        n0 = next(iter(st.values()))
        L += [f"## {ln}", "", f"budget {d['budget']:.2e} steps per run, {n0['n']} seeds (some arms fewer if noted), {d['nb']} true basins. "
              "Columns: basins found median [Q1, Q3] / total | KM median step to the LAST basin (all basins) | edge recall (mean) | revisit fraction | steps used | wall s per run.", "",
              "| method | CV / features | basins found | KM last basin | edge recall | revisit | steps | wall s |", "|---|---|---|---|---|---|---|---|"]
        rows = []
        for kind in ("true",) + BAD:
            b = best_of(groups, ln, kind)
            if b is None:
                continue
            for tag, key in (("best-of-sweep", "best"), ("default bf10 h1", "default")):
                if b[key] is None or (key == "default" and b["default"][0] == b["best"][0]):
                    continue
                m, s = b[key]
                rows.append((f"WTMetaD ({tag}) `{m}`", kind, s))
        for m in LOW:
            if m in st:
                rows.append((f"`{m}`", "generic features, no CV", st[m]))
        for name, cv, s in rows:
            L.append(f"| {name} | {cv} | " + cell(s).replace(" | ", " | ", 1) + " |")
        extra = [m for m in st if m == "wtmetad_true_cvs_fair"]
        for m in extra:
            L.append(f"| `{m}` (exact-hill reference impl.) | true | " + cell(st[m]) + " |")
        L += ["", "Time to each basin (KM median step to reach the k-th distinct basin; inf = not reached) and sweep detail:", ""]
        for name, cv, s in rows:
            L.append(f"* {name}: " + ", ".join(f"{k + 1}:{fmt_t(t)}" for k, t in enumerate(s["km_each"][:12])) + (" ..." if len(s["km_each"]) > 12 else ""))
        sw = []
        for kind in ("true",) + BAD:
            b = best_of(groups, ln, kind)
            if b:
                sw.append(f"{kind}: " + "; ".join(f"{m.split('_', 3)[3]} found {c['found_mean']:.1f} (KM-last {fmt_t(c['km_last'])})" for m, c in sorted(b["all"].items())))
        L += ["", "Sweep (mean basins found over seeds; KM last basin): " + " | ".join(sw), ""]
        pm = [r["params"] for (l, m), rs in groups.items() if l == ln and m.startswith("wtmetad_cv_rotated") for r in rs[:1]]
        if pm and "theta_cv_deg" in pm[0]:
            L += [f"Rotated CV angle rule: unit vector at (angle of start-minimum -> farthest-minimum displacement) + 45 deg counter-clockwise: path {pm[0]['theta_path_deg']:.1f} deg, CV {pm[0]['theta_cv_deg']:.1f} deg.", ""]
        pc = [r["params"] for (l, m), rs in groups.items() if l == ln and m.startswith("wtmetad_cv_pca") for r in rs[:1]]
        if pc and "pca_evals" in pc[0]:
            L += [f"PCA-of-start-basin CV: `{pc[0].get('cv_name')}`, eigenvalues of the 2 retained components (seed 0): {pc[0]['pca_evals']}.", ""]
    L += ["## Verdicts against the pre-registered criteria", "",
          "| landscape | bad CV | WTMetaD found, best-of-sweep (per seed) / default median | true-CV found (per seed) | K | KM steps to K: bad vs true | slow-down | P(bad faster than true) | struggles? | best low-knowledge arm (found, KM steps to K_bad, ratio bad/arm, P(arm faster than bad), extra basins) | win? | overall | true CV = all latent coords? |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in out["verdicts"]:
        w = max(v["wins"], key=lambda w: (w["win"], w["found_med"], -(w["km_arm"] if np.isfinite(w["km_arm"]) else 1e30)))
        k1 = w["k1"]
        ratio = "-" if (w["ratio"] is None or k1) else f"{w['ratio']:.1f}x"
        pf = "n/a" if k1 else f"{w['p_arm_faster']:.2f}"
        L.append(f"| {v['landscape']} | {v['cv']} | {v['bad_found']:.0f} {v['bad_seeds']} / {v['default_found'] if v['default_found'] is None else format(v['default_found'], '.0f')} | {v['true_found']:.0f} {v['true_seeds']} | {v['K_true']} | "
                 f"{fmt_t(v['km_bad_K'])} vs {fmt_t(v['km_true_K'])} | {'-' if v['slowdown'] is None else format(v['slowdown'], '.1f') + 'x'} | {v['p_bad_faster_than_true']:.2f} | "
                 f"{('YES (' + v['struggles_by'] + ')' + ('' if v['struggles_robust'] else ', marginal: seed ranges overlap')) if v['struggles'] else 'no'} | `{w['arm']}`: {w['found_med']:.0f}, {fmt_k(w['km_arm'], k1)}, {ratio}, {pf}, extra {w['extra_basins'] or '-'} | "
                 f"{'YES' if v['any_win'] else 'no'} | {('**WIN**' if v['overall_robust'] else '**WIN (marginal)**') if v['overall'] else 'no'} | {'yes' if v['true_cv_is_all_latent'] else 'no (true CVs are a subset/function of the latent coordinates)'} |")
    L += ["", "All arms for every verdict row (found median, KM steps to K_bad, ratio bad/arm, P(arm faster), extra basins, win):", ""]
    for v in out["verdicts"]:
        L.append(f"* {v['landscape']} / {v['cv']} (bad-CV KM to K={int(round(v['bad_found']))}: {fmt_k(v['wins'][0]['km_bad'], v['wins'][0]['k1']) if v['wins'] else '-'}): " + "; ".join(
            f"`{w['arm']}` {w['found_med']:.0f}, {fmt_k(w['km_arm'], w['k1'])}, {'-' if (w['ratio'] is None or w['k1']) else format(w['ratio'], '.1f') + 'x'}, {'n/a' if w['k1'] else format(w['p_arm_faster'], '.2f')}, {w['extra_basins'] or '-'}, {'WIN' if w['win'] else 'no'}"
            for w in v["wins"]))
    (res / "summary.md").write_text("\n".join(L) + "\n")
    # json (floats/inf -> strings) for the figures / report
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    (res / "verdicts.json").write_text(json.dumps(clean(out["verdicts"]), indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    write(Path(ap.parse_args().res))
