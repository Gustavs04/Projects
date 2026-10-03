"""Forecast and portfolio evaluation.

* r2_oos           Campbell-Thompson out-of-sample R^2 against a benchmark forecast
* clark_west       Clark and West (2007) MSPE-adjusted test for nested models
* nw_t / nw_se     Newey-West (1987) HAC t-statistic of a mean
* sharpe           annualised Sharpe ratio
* sharpe_diff      Ledoit and Wolf (2008)-style HAC delta-method test of SR_a - SR_b
* ct_sharpe        CT (2008) mapping from R^2 to the active investor's Sharpe ratio
* fl_sharpe        cross-sectional analogue (Grinold, 1989): SR ~ sqrt(N R^2/(1-R^2))
* ce_gain          certainty-equivalent gain of a mean-variance timer (CT 2008, Sec. 4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(x):
    x = np.asarray(x, float)
    return x[~np.isnan(x)]


def nw_se(x, L: int | None = None) -> float:
    """Newey-West standard error of the sample mean (Bartlett kernel)."""
    x = _clean(x)
    n = len(x)
    if n < 3:
        return np.nan
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if L is None else L
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(L, n - 1) + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(v, 0) / n))


def nw_t(x, L: int | None = None) -> float:
    x = _clean(x)
    se = nw_se(x, L)
    return float(x.mean() / se) if se and se > 0 else np.nan


def r2_oos(y, f, bench) -> float:
    """1 - sum (y - f)^2 / sum (y - bench)^2 (CT 2008, eq. 7)."""
    y, f, b = (np.asarray(a, float) for a in (y, f, bench))
    ok = ~(np.isnan(y) | np.isnan(f) | np.isnan(b))
    return float(1 - np.sum((y[ok] - f[ok]) ** 2) / np.sum((y[ok] - b[ok]) ** 2))


def clark_west(y, f_bench, f_model, L: int | None = None) -> tuple[float, float]:
    """Clark-West (2007) statistic: mean of the adjusted MSPE difference and its
    one-sided HAC t-statistic (H1: the larger model is better)."""
    y, b, m = (np.asarray(a, float) for a in (y, f_bench, f_model))
    adj = (y - b) ** 2 - ((y - m) ** 2 - (b - m) ** 2)
    return float(np.nanmean(adj)), nw_t(adj, L)


def dm_t(loss_a, loss_b, L: int | None = None) -> float:
    """Diebold-Mariano HAC t-stat of mean(loss_a - loss_b); < 0 favours a."""
    return nw_t(np.asarray(loss_a, float) - np.asarray(loss_b, float), L)


def sharpe(x, periods: int = 12) -> float:
    x = _clean(x)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan
    return float(np.sqrt(periods) * x.mean() / x.std(ddof=1))


def sharpe_diff(a, b, L: int = 6, periods: int = 12) -> tuple[float, float]:
    """Annualised SR_a - SR_b and its HAC delta-method t-statistic (Ledoit and
    Wolf, 2008, with a Bartlett instead of a pre-whitened QS kernel)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 24:
        return np.nan, np.nan
    ma, mb, va, vb = a.mean(), b.mean(), a.var(), b.var()
    g = np.column_stack([a, a ** 2, b, b ** 2])
    g = g - g.mean(0)
    O = g.T @ g / n
    for k in range(1, L + 1):
        A = g[k:].T @ g[:-k] / n
        O += (1 - k / (L + 1)) * (A + A.T)
    ga, gb = va + ma ** 2, vb + mb ** 2
    grad = np.array([ga / va ** 1.5, -ma / (2 * va ** 1.5), -gb / vb ** 1.5, mb / (2 * vb ** 1.5)])
    se = np.sqrt(max(grad @ O @ grad / n, 1e-18))
    d = ma / np.sqrt(va) - mb / np.sqrt(vb)
    return float(np.sqrt(periods) * d), float(d / se)


def ct_sharpe(s0, r2):
    """CT (2008): Sharpe ratio of an active mean-variance investor who uses a
    forecast with (out-of-sample) R^2, when buy-and-hold has Sharpe ratio s0
    (both per period): s1 = sqrt((s0^2 + R^2) / (1 - R^2))."""
    s0, r2 = np.asarray(s0, float), np.asarray(r2, float)
    return np.sqrt((s0 ** 2 + r2) / (1 - r2))


def ct_return_gain(s0, r2):
    """CT (2008): proportional increase in the expected portfolio return of the
    active investor relative to buy-and-hold: R^2 (1 + s0^2) / ((1 - R^2) s0^2)."""
    s0, r2 = np.asarray(s0, float), np.asarray(r2, float)
    return r2 * (1 + s0 ** 2) / ((1 - r2) * s0 ** 2)


def fl_sharpe(r2, n):
    """Cross-sectional analogue: with N independent residual bets the squared
    per-period Sharpe ratio of the forecast-weighted long-short portfolio is
    N R^2/(1 - R^2) (CT with s0 = 0, summed over N assets; Grinold's 1989
    'fundamental law' IR = IC sqrt(breadth))."""
    r2 = np.asarray(r2, float)
    return np.sqrt(np.maximum(n * r2 / (1 - r2), 0))


def ce_gain(r, f, var_hat, gamma: float = 3.0, w_bounds=(0.0, 1.5), rf=None, periods: int = 12):
    """Certainty-equivalent return of a mean-variance timer, annualised.
    w_t = clip(f_t / (gamma var_t), bounds) as in CT (2008) Sec. 4; r is the
    excess return realised next period."""
    w = np.clip(np.asarray(f, float) / (gamma * np.asarray(var_hat, float)), *w_bounds)
    p = w * np.asarray(r, float)
    return float(periods * (np.nanmean(p) - 0.5 * gamma * np.nanvar(p))), w


def summarize_ls(ret: pd.Series, periods: int = 12) -> dict:
    ret = ret.dropna()
    return {"mean_ann": ret.mean() * periods, "vol_ann": ret.std() * np.sqrt(periods),
            "sharpe": sharpe(ret, periods), "t_mean": nw_t(ret), "n": len(ret)}
