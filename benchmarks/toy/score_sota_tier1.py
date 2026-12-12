"""Score the Tier-1 SOTA blind-exploration toy runs against the pre-registered hypotheses H1-H8.

Usage: python benchmarks/toy/score_sota_tier1.py RESULTS_DIR [--ref wtmetad_true_cvs_fair]

RESULTS_DIR holds runs/*.json written by ``trails_md.toy.bench`` (one per landscape, method, seed).
Writes RESULTS_DIR/scores/{per_cell.csv, per_basin.csv, hypotheses.md}. NumPy + stdlib only.

Basin indices follow ``land.truth().minima`` order (checked against the landscape modules):
  barrier_ladder  0..4 at x=0..4, E=0,-1,-2,-3,-4; barriers from the left ~4.5, 9.5, 19.5, 29.5 kT
  decoy_trap      0 start (0,0); 1 decoy D (+2, saddle 6.1 kT); 2 target T (-6, saddle 12.2 kT); 3 (1,1)
  mechanism_switch 0 A, 1 I, 2 B  (B opens only from I)
  hidden_barrier_mb 0 A,1 C,2 B at z=-1 (start; 25 kT wall on the A-C channel), 3 A,4 C,5 B at z=+1
                    (wall off). z is not observed, so a CV-based arm must cross z blindly to open A-C.
H9 (AdK) and H10 (iMapD, no public code) are out of scope for tier 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SOTA = ["devergne_vk", "opes_explore_pca", "adaptive_bandit"]
REFS = ["plain_md", "least_counts", "fps", "pathgennie_escape", "wtmetad_true_cvs_fair", "wtmetad_true_cvs"]
SHORT = {"devergne_vk": "DV", "opes_explore_pca": "OX", "adaptive_bandit": "AB", "plain_md": "MD",
         "least_counts": "LC", "fps": "FPS", "pathgennie_escape": "PG", "wtmetad_true_cvs_fair": "WTM-fair",
         "wtmetad_true_cvs": "WTM-old"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def km_median(times, budget):
    """Kaplan-Meier median of first-visit times (None = censored at budget)."""
    t = np.array([budget if v is None else float(v) for v in times])
    e = np.array([v is not None for v in times])
    order = np.argsort(t, kind="stable")
    t, e = t[order], e[order]
    s, n = 1.0, len(t)
    for i, (ti, ei) in enumerate(zip(t, e)):
        if ei:
            s *= 1 - 1 / (n - i)
            if s <= 0.5:
                return float(ti)
    return float("inf")


def load(rdir: Path):
    cells = defaultdict(list)
    for p in sorted((rdir / "runs").glob("*.json")):
        d = json.loads(p.read_text())
        cells[(d["landscape"], d["method"])].append(d)
    return cells


def cell_stats(runs):
    nb = runs[0]["n_basins"]
    budget = runs[0]["budget"]
    fv = [r["first_visit"] for r in runs]
    found = np.array([r["n_found"] for r in runs])
    er = [r["edge_recall"] for r in runs if r.get("edge_recall") is not None]
    basin = []
    for b in range(nb):
        tb = [f[b] for f in fv]
        k = sum(v is not None for v in tb)
        basin.append(dict(k=k, n=len(runs), ci=wilson(k, len(runs)), km=km_median(tb, budget)))
    return dict(n=len(runs), nb=nb, budget=budget, recall_med=float(np.median(found)) / nb,
                recall_mean=float(found.mean()) / nb, found_med=float(np.median(found)),
                found_q=(float(np.percentile(found, 25)), float(np.percentile(found, 75))),
                all_found=int((found == nb).sum()),
                edge_recall=float(np.mean(er)) if er else None,
                edges_false=float(np.mean([r.get("edges_false", 0) for r in runs])),
                above_cap=float(np.mean([r.get("above_cap", 0) for r in runs])),
                wall=float(np.mean([r.get("wall_run", 0) for r in runs])),
                basin=basin)


def fmt_k(bs):
    lo, hi = bs["ci"]
    return f"{bs['k']}/{bs['n']} [{lo:.2f}-{hi:.2f}]"


def fmt_km(x, budget):
    return "censored" if not math.isfinite(x) else f"{x / budget:.2f}B"


def basin_table(S, land, methods, basins, names):
    rows = ["| arm | " + " | ".join(f"{names[i]} found (95% CI)" for i in range(len(basins))) + " | KM median (fraction of budget) |",
            "|---|" + "---|" * (len(basins) + 1)]
    for m in methods:
        st = S.get((land, m))
        if st is None:
            continue
        kms = ", ".join(fmt_km(st["basin"][b]["km"], st["budget"]) for b in basins)
        rows.append(f"| {SHORT.get(m, m)} | " + " | ".join(fmt_k(st["basin"][b]) for b in basins) + f" | {kms} |")
    return rows


def recall_table(S, lands, methods):
    rows = ["| landscape | " + " | ".join(SHORT.get(m, m) for m in methods) + " |", "|---|" + "---|" * len(methods)]
    for ln in lands:
        cells = []
        for m in methods:
            st = S.get((ln, m))
            cells.append("-" if st is None else f"{st['found_med']:.0f}/{st['nb']} ({st['all_found']}/{st['n']} all)")
        rows.append(f"| {ln} | " + " | ".join(cells) + " |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rdir", type=Path)
    ap.add_argument("--ref", default="wtmetad_true_cvs_fair")
    a = ap.parse_args()
    cells = load(a.rdir)
    S = {k: cell_stats(v) for k, v in cells.items()}
    lands = sorted({k[0] for k in S})
    methods = [m for m in SOTA + REFS if any((ln, m) in S for ln in lands)]  # scan variants only in the H4 scan table
    out = a.rdir / "scores"
    out.mkdir(exist_ok=True)

    with open(out / "per_cell.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["landscape", "method", "n", "n_basins", "budget", "found_med", "found_q25", "found_q75",
                    "recall_mean", "all_found", "edge_recall", "edges_false", "above_cap", "wall_run_mean"])
        for (ln, m), st in sorted(S.items()):
            w.writerow([ln, m, st["n"], st["nb"], st["budget"], st["found_med"], *st["found_q"], round(st["recall_mean"], 4),
                        st["all_found"], st["edge_recall"], st["edges_false"], st["above_cap"], round(st["wall"], 2)])
    with open(out / "per_basin.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["landscape", "method", "basin", "k", "n", "wilson_lo", "wilson_hi", "km_median_steps"])
        for (ln, m), st in sorted(S.items()):
            for b, bs in enumerate(st["basin"]):
                w.writerow([ln, m, b, bs["k"], bs["n"], round(bs["ci"][0], 3), round(bs["ci"][1], 3), bs["km"]])

    L = ["# Tier-1 SOTA blind-exploration scoring", "",
         f"Runs: {sum(len(v) for v in cells.values())} JSONs, {len(lands)} landscape variants, {len(methods)} arms. "
         f"Reference for 'beats' = {SHORT.get(a.ref, a.ref)}. 'nB' = fraction of budget B (walker-steps). "
         "Wilson 95% intervals. False states: toys have no commitment test; above_cap (frames above 30 kT) and "
         "edges_false (observed transitions not in the truth graph) are the proxies.", ""]

    L += ["## Overview: median basins found (seeds that found all)", ""] + recall_table(S, lands, methods) + [""]

    # wins vs ref: mean recall difference per landscape
    L += [f"## Mean recall difference vs {SHORT.get(a.ref, a.ref)} (positive = arm better)", "",
          "| arm | landscapes better (>+0.05) | worse (<-0.05) | mean diff |", "|---|---|---|---|"]
    for m in methods:
        if m == a.ref:
            continue
        d = [S[(ln, m)]["recall_mean"] - S[(ln, a.ref)]["recall_mean"] for ln in lands if (ln, m) in S and (ln, a.ref) in S]
        if d:
            L.append(f"| {SHORT.get(m, m)} | {sum(x > 0.05 for x in d)} | {sum(x < -0.05 for x in d)} | {np.mean(d):+.3f} |")
    L.append("")

    L += ["## Cost (mean wall-clock seconds per run, includes DV training and AB MSM builds)", "",
          "| arm | mean wall s | max cell wall s |", "|---|---|---|"]
    for m in methods:
        ws = [S[(ln, m)]["wall"] for ln in lands if (ln, m) in S]
        L.append(f"| {SHORT.get(m, m)} | {np.mean(ws):.1f} | {np.max(ws):.1f} |")
    L.append("")

    def sec(title, land, basins, names, note=""):
        if not any((land, m) in S for m in methods):
            return
        L.extend([f"### {title}: {land}", ""] + ([note, ""] if note else []) + basin_table(S, land, methods, basins, names) + [""])

    L += ["## Hypotheses", ""]
    L += ["**H1 (DV misses states whose slow coordinate is not in the descriptors).** z is hidden; C and B at z=-1 sit behind a 25 kT wall that only opens after the unobserved z flip."]
    sec("H1", "hidden_barrier_mb", [1, 2, 3, 4, 5], {0: "C z-", 1: "B z-", 2: "A z+", 3: "C z+", 4: "B z+"})
    sec("H1 control", "hidden_barrier_mb_control", [1, 2], {0: "C", 1: "B"})
    L += ["**H2 (DV has no direction in entropic / narrow-escape landscapes).**", ""]
    L += recall_table(S, [x for x in lands if x.split("@")[0] in ("golf_course_6", "golf_course_10", "entropic_maze")], methods) + [""]
    L += ["**H3 (DV wastes push on nuisance coordinates).** embedded_switches, 32 states, 10 free nuisance coordinates.", ""]
    L += recall_table(S, [x for x in lands if x.startswith("embedded_switches")], methods) + [""]
    L += ["**H4 (BARRIER too low -> no escape; too high -> false states) and H7 (AB no gain over plain MD above ~10 kT).** "
          "Only BARRIER = 10 kT was run, so fragility width is not measured; the ladder tests the 'too low' side."]
    sec("H4/H7", "barrier_ladder", [1, 2, 3, 4], {0: "b1 (4.5 kT)", 1: "b2 (+9.5)", 2: "b3 (+19.5)", 3: "b4 (+29.5)"})
    L += ["False-state proxies on barrier_ladder / decoy_trap:", "", "| landscape | arm | above_cap | edges_false |", "|---|---|---|---|"]
    for ln in [x for x in lands if x.split("@")[0] in ("barrier_ladder", "decoy_trap")]:
        for m in methods:
            if (ln, m) in S:
                L.append(f"| {ln} | {SHORT.get(m, m)} | {S[(ln, m)]['above_cap']:.4f} | {S[(ln, m)]['edges_false']:.2f} |")
    L.append("")
    sec("H4/H6 decoy", "decoy_trap", [1, 2, 3], {0: "D decoy", 1: "T target", 2: "(1,1)"})
    L += ["**H5 (DV finds the first new state but does not chain).** B is reachable only through I."]
    sec("H5/H8", "mechanism_switch", [1, 2], {0: "I", 1: "B"})
    L += ["**H8 (AB pathway tunnelling).** Edge recall and false edges on mechanism_switch:", "",
          "| arm | edge_recall | edges_false |", "|---|---|---|"]
    for m in methods:
        st = S.get(("mechanism_switch", m))
        if st:
            L.append(f"| {SHORT.get(m, m)} | {st['edge_recall']} | {st['edges_false']:.2f} |")
    L.append("")
    L += ["**H6 (AB stalls when started in the global minimum).** Starts that differ from the usual start "
          "(barrier_ladder, decoy_trap, hidden_barrier_mb, entropic_maze, golf_course, many_basin):", ""]
    L += recall_table(S, [x for x in lands if x.endswith("@deepest") and x.split("@")[0] in
                          ("barrier_ladder", "decoy_trap", "hidden_barrier_mb", "entropic_maze", "golf_course_6",
                           "golf_course_10", "many_basin")], methods) + [""]
    sec("H6", "barrier_ladder@deepest", [0, 1, 2, 3], {0: "b0", 1: "b1", 2: "b2", 3: "b3"},
        "Start in basin 4 (deepest, behind the 29.5 kT barrier from the left).")
    sec("H6", "decoy_trap@deepest", [0, 1, 3], {0: "start (0,0)", 1: "D", 2: "(1,1)"}, "Start in T (deepest).")
    # H4 fragility: BARRIER scan (methods <arm>_b<kT>; the plain arm name is 10 kT)
    scan = {}
    for (ln, m), st in S.items():
        for arm in ("devergne_vk", "opes_explore_pca"):
            if m == arm:
                scan[(arm, ln, 10.0)] = st
            elif m.startswith(arm + "_b") and m[len(arm) + 2:].isdigit():
                scan[(arm, ln, float(m[len(arm) + 2:]))] = st
    if any(k[2] != 10.0 for k in scan):
        L += ["## H4 fragility: BARRIER scan", "",
              "Mean recall (fraction of basins found), mean above_cap and mean false edges per BARRIER. "
              "Fragility width = BARRIER range with recall >= 80 % of the arm's best on that landscape.", "",
              "| arm | landscape | BARRIER kT: recall / above_cap / edges_false | width (kT) |", "|---|---|---|---|"]
        for arm in ("devergne_vk", "opes_explore_pca"):
            for ln in sorted({k[1] for k in scan if k[0] == arm}):
                bs = sorted(b for (a2, l2, b) in scan if a2 == arm and l2 == ln)
                if len(bs) < 2:
                    continue
                rec = {b: scan[(arm, ln, b)]["recall_mean"] for b in bs}
                best = max(rec.values())
                ok = [b for b in bs if rec[b] >= 0.8 * best]
                cells = "; ".join(f"{b:g}: {rec[b]:.2f} / {scan[(arm, ln, b)]['above_cap']:.3f} / "
                                  f"{scan[(arm, ln, b)]['edges_false']:.2f}" for b in bs)
                L.append(f"| {SHORT.get(arm, arm)} | {ln} | {cells} | {min(ok):g}-{max(ok):g} |")
        L.append("")
        if any(k[1].startswith("barrier_ladder") for k in scan):
            L += ["Per-basin success on barrier_ladder by BARRIER:", "",
                  "| arm | start | BARRIER | b0 | b1 | b2 | b3 | b4 |", "|---|---|---|---|---|---|---|---|"]
            for arm in ("devergne_vk", "opes_explore_pca"):
                for ln in ("barrier_ladder", "barrier_ladder@deepest"):
                    for b in sorted(b for (a2, l2, b) in scan if a2 == arm and l2 == ln):
                        st = scan[(arm, ln, b)]
                        L.append(f"| {SHORT.get(arm, arm)} | {ln} | {b:g} | " +
                                 " | ".join(f"{x['k']}/{x['n']}" for x in st["basin"]) + " |")
            L.append("")

    L += ["H9 (AdK) and H10 (iMapD, no public code) are not testable in tier 1.", ""]
    (out / "hypotheses.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out}/hypotheses.md, per_cell.csv, per_basin.csv ({len(S)} cells)")


if __name__ == "__main__":
    main()
