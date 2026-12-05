"""Paired statistics for RSD-1. Pure standard library (math only) so the offline
verifier can reproduce every number without numpy or scipy.

All functions are deterministic. The Student-t CDF is the regularised incomplete beta
(Numerical Recipes 6.4); the quantile is a bisection on that CDF.
"""
from __future__ import annotations

import math

ALPHA = 0.05
POWER = 0.80
SESOI = 0.05  # smallest effect of interest, on the metric scale (proportion points)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    MAXIT, EPS, FPMIN = 200, 3.0e-12, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a,b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    """P(T <= t) for a Student-t with df degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t * t)
    p = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - p if t > 0 else p


def t_ppf(q: float, df: int) -> float:
    """Quantile of the Student-t by bisection on t_cdf. q in (0,1)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0,1)")
    lo, hi = -1.0e4, 1.0e4
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired(xs, ys) -> dict:
    """Paired summary for matched vectors xs (treatment) and ys (control)."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("paired vectors must be non-empty and equal length")
    n = len(xs)
    diffs = [float(a) - float(b) for a, b in zip(xs, ys)]
    mean = sum(diffs) / n
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        sd = math.sqrt(var)
    else:
        sd = 0.0
    se = sd / math.sqrt(n) if n else 0.0
    df = n - 1
    if se > 0 and df > 0:
        t = mean / se
        p = 2.0 * (1.0 - t_cdf(abs(t), df))
        tcrit = t_ppf(0.975, df)
        half = tcrit * se
    else:
        t = 0.0
        p = 1.0 if mean == 0 else 0.0
        tcrit = 0.0
        half = 0.0
    mde = (t_ppf(0.975, df) + t_ppf(POWER, df)) * se if df > 0 else float("inf")
    # n required to detect SESOI at 80% power (large-sample z; disclosed)
    z = 1.959963984540054 + 0.8416212335729143
    n_req = math.ceil((z * sd / SESOI) ** 2) if sd > 0 else 1
    return {
        "n": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "se": se,
        "t": t,
        "df": df,
        "p": p,
        "ci95": [mean - half, mean + half],
        "mde80": mde,
        "n_required_sesoi": n_req,
    }


def classify(summary: dict) -> str:
    p, d, mde, sd = summary["p"], summary["mean_diff"], summary["mde80"], summary["sd_diff"]
    if sd == 0.0 and d == 0.0:
        return "IDENTICAL_BY_CONSTRUCTION"
    if p < ALPHA and abs(d) >= SESOI:
        return "CONFIRMED"
    if p < ALPHA:
        return "SIGNIFICANT_BELOW_SESOI"
    if mde <= SESOI:
        return "INFORMATIVE_NULL"
    return "UNDERPOWERED"


def direction(d: float) -> str:
    if d > 0:
        return "positive"
    if d < 0:
        return "negative"
    return "zero"
