"""Rate posteriors and unseen-rate bounds for the state atlas."""

from __future__ import annotations

import numpy as np
from scipy import stats


def gamma_post(n: float, T: float, a0: float = 0.5, cl: float = 0.95):
    """Gamma(n + a0, rate T) posterior of a Poisson rate from n events in exposure T.
    Returns (mean, lo, hi) with an equal-tailed ``cl`` interval. T == 0 -> (inf, 0, inf)."""
    if T <= 0:
        return float("inf"), 0.0, float("inf")
    a = float(n) + a0
    d = stats.gamma(a, scale=1.0 / T)
    return a / T, float(d.ppf((1 - cl) / 2)), float(d.ppf(1 - (1 - cl) / 2))


def unseen_rate_ub(n1: int, T: float, delta: float = 0.05) -> float:
    """Upper bound (prob. 1 - delta) on the total rate of exit channels not yet seen:
    Gamma(n1 + 1, 1/T) quantile, with n1 = channels seen exactly once (Good-Turing). n1 = 0 gives
    ln(1/delta)/T. Infinite when there is no exposure."""
    if T <= 0:
        return float("inf")
    return float(stats.gamma(n1 + 1, scale=1.0 / T).ppf(1 - delta))


def dispersion_inflation(batch_kills, batch_T) -> float:
    """max(1, Pearson dispersion) of per-batch kill counts about the pooled rate (var/mean for equal
    batch exposure). CI half-widths are multiplied by its square root."""
    k = np.asarray(batch_kills, dtype=float)
    T = np.asarray(batch_T, dtype=float)
    if k.size < 2 or T.sum() <= 0 or k.sum() <= 0:
        return 1.0
    e = k.sum() / T.sum() * T
    ok = e > 0
    if ok.sum() < 2:
        return 1.0
    disp = float((((k - e) ** 2)[ok] / e[ok]).sum() / (ok.sum() - 1))
    return max(1.0, disp)


def stationarity_pvalue(n_early, T_early, n_late, T_late) -> float:
    """Two-sided p-value that the rate is the same in an early and a late exposure window:
    conditional on the total count, n_early ~ Binomial(n, T_early / (T_early + T_late))."""
    n = int(n_early) + int(n_late)
    if n == 0 or T_early <= 0 or T_late <= 0:
        return 1.0
    return float(stats.binomtest(int(n_early), n, T_early / (T_early + T_late)).pvalue)
