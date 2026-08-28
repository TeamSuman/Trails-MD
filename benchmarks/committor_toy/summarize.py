"""Console summary of results.json: medians, win rates, sign-test p, diversity."""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np


def sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact sign test (ties dropped before calling)."""
    return sum(comb(n, k) for k in range(min(wins, n - wins) + 1)) * 2 / 2**n if n else 1.0


def main(path: str) -> None:
    r = json.loads(Path(path).read_text())
    print(f"seeds={r['seeds']}  pg_sigma={r['pg_sigma']}\n")

    for name, data in r["speed"].items():
        budget = r["config"][name]["budget"]
        c = [v if v is not None else budget for v in data["committor"]]
        p = [v if v is not None else budget for v in data["pathgennie"]]
        wins = sum(ci < pi for ci, pi in zip(c, p, strict=False))
        ties = sum(ci == pi for ci, pi in zip(c, p, strict=False))
        n = len(c) - ties
        cen_c = sum(v is None for v in data["committor"])
        cen_p = sum(v is None for v in data["pathgennie"])
        print(f"SPEED {name}: median committor={np.median(c):.0f} "
              f"pathgennie={np.median(p):.0f} speedup={np.median(p)/np.median(c):.2f}x "
              f"wins={wins}/{n} p={sign_test_p(wins, n):.4f} "
              f"censored: c={cen_c} pg={cen_p}")

    for name, data in r.get("diversity", {}).items():
        print(f"\nDIVERSITY {name}:")
        for policy in ("committor", "pathgennie"):
            rows = data[policy]
            both = sum(len(x["channels"]) == 2 for x in rows)
            hits = [x["n_hits"] for x in rows]
            left = sum(x["counts"].get("left", 0) for x in rows)
            right = sum(x["counts"].get("right", 0) for x in rows)
            extra = (f" runs/seed={np.mean([x['runs'] for x in rows]):.1f}"
                     if "runs" in rows[0] else "")
            print(f"  {policy:10s}: both-channels {both}/{len(rows)} seeds; "
                  f"arrivals/seed median={np.median(hits):.0f}; "
                  f"total L/R={left}/{right}{extra}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         str(Path(__file__).parent / "results.json"))
