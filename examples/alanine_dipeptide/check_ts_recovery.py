"""TS-recovery check for the AlaD committor campaign (config_committor_ts.yaml).

Reads the latest iter_N/committor.npz and asserts, following the standard
alanine-dipeptide TS-recovery protocol:

  1. the cell nearest the known Ramachandran saddle (phi ~ 0, psi ~ 0.05)
     has committor q in the TS band [0.25, 0.75];
  2. the approach to each basin box reads the right boundary value:
     q < 0.2 just outside alphaR, q > 0.8 just outside alphaL.

Probes sit OUTSIDE the absorbing boxes: frames inside a box are boundary
states, so a cell centred in-box carries counts only from edge slivers and its
q is not a statement about the committor field.

Exit code 0 = all assertions hold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RUN_DIR = Path(__file__).parent / "runs" / "alanine_dipeptide_committor_ts"
PERIOD = 2 * np.pi


def wrapped_nearest(centers: np.ndarray, point: np.ndarray) -> int:
    d = centers - point
    d = (d + PERIOD / 2) % PERIOD - PERIOD / 2
    return int(np.argmin((d**2).sum(axis=1)))


def nearest_solved(centers, q, point, label):
    order = np.argsort(
        ((((centers - point) + PERIOD / 2) % PERIOD - PERIOD / 2) ** 2).sum(axis=1)
    )
    for i in order:
        if np.isfinite(q[i]):
            return int(i)
    raise SystemExit(f"no solved cell anywhere near {label}")


def main() -> int:
    iters = sorted(RUN_DIR.glob("iter_*/committor.npz"),
                   key=lambda p: int(p.parent.name.split("_")[1]))
    if not iters:
        print(f"no committor.npz under {RUN_DIR}; run the campaign first")
        return 2
    data = np.load(iters[-1])
    centers, q = data["centers"], data["q"]
    print(f"using {iters[-1]} ({np.isfinite(q).sum()}/{len(q)} cells solved, "
          f"{int(data['n_transitions'])} transitions)")

    checks = []
    ts = nearest_solved(centers, q, np.array([0.0, 0.05]), "the TS probe")
    checks.append(("q at TS probe (phi~0)", q[ts], 0.25 <= q[ts] <= 0.75))
    ar = nearest_solved(centers, q, np.array([-1.0, 0.6]), "alphaR approach")
    checks.append(("q approaching alphaR", q[ar], q[ar] < 0.2))
    al = nearest_solved(centers, q, np.array([0.9, -0.1]), "alphaL approach")
    checks.append(("q approaching alphaL", q[al], q[al] > 0.8))

    ok = True
    for name, value, passed in checks:
        print(f"  {name}: {value:.3f}  {'PASS' if passed else 'FAIL'}")
        ok &= passed
    print("TS recovery:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
