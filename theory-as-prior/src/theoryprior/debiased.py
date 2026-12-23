"""Debiased Sharpe ratio of a portfolio formed from machine-learning forecasts (Barendse and Cheng 2026, arXiv 2611.29747).

The usual out-of-sample Sharpe ratio measures the portfolio built from the *estimated* forecast m. Estimation error in m
pushes it away from the Sharpe ratio of the portfolio one would hold with the true conditional means. The debiased moments
subtract the first-order effect of that error:

  psi1 = w(m)'r            - m'J(m - r)
  psi2 = (w(m)'r)^2        - 2 w(m)'(m m' + S) J (m - r),     J = dw/dm',

with S the covariance of training residuals. Weights must be smooth in m, so deciles are replaced by logistic ones."""
from __future__ import annotations

import numpy as np

from .inference import hac


def _logit(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def _cut(m, tau, share, side):
    lo, hi = m.min() - 40 * tau, m.max() + 40 * tau
    for _ in range(80):
        c = (lo + hi) / 2
        s = _logit(side * (m - c) / tau).sum() - share * len(m)
        if (s > 0) == (side > 0):
            lo = c
        else:
            hi = c
    return (lo + hi) / 2


def smooth_decile(m, tau, share=0.1):
    """Weights long the top and short the bottom `share`, and a function giving J e for any vector e."""
    n = len(m)
    p = _logit((m - _cut(m, tau, share, 1)) / tau)
    q = _logit(-(m - _cut(m, tau, share, -1)) / tau)
    w = (p - q) / (share * n)

    def J(e):
        out = np.zeros(n)
        for a in (p * (1 - p), q * (1 - q)):
            if a.sum() > 0:
                out += a * (e - (a @ e) / a.sum())
        return out / (share * n * tau)
    return w, J


def moments(m, r, E, tau, share=0.1):
    """Standard and debiased (psi1, psi2) for one month. E: training residuals (T x N, zero where a stock was absent)."""
    w, J = smooth_decile(m, tau, share)
    x = w @ r
    je = J(m - r)
    Sw = E.T @ (E @ w) / len(E)
    return (x, x * x), (x - m @ je, x * x - 2 * ((w @ m) * (m @ je) + Sw @ je))


def sharpe_from(psi, m=12):
    """Sharpe ratio, HAC standard error and influence values from a T x 2 array of moments."""
    psi = np.asarray(psi, float)
    t1, t2 = psi.mean(0)
    v = t2 - t1 ** 2
    g = np.array([t2 / v ** 1.5, -t1 / (2 * v ** 1.5)])
    inf = (psi - psi.mean(0)) @ g
    se = np.sqrt(hac(inf[:, None])[0, 0] / len(psi))
    return np.sqrt(m) * t1 / np.sqrt(v), np.sqrt(m) * se, np.sqrt(m) * inf


def difference(a, b, m=12):
    sa, _, ia = sharpe_from(a, m)
    sb, _, ib = sharpe_from(b, m)
    se = np.sqrt(hac((ia - ib)[:, None])[0, 0] / len(ia))
    return sa - sb, se, (sa - sb) / se
