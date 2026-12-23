"""Sharpe-ratio inference, spanning tests and pricing errors."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def sharpe(x, m=12):
    x = np.asarray(x, float)
    return np.sqrt(m) * x.mean() / x.std(ddof=1)


def nw_lags(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def hac(G, L=None):
    G = np.asarray(G, float)
    n = len(G)
    L = nw_lags(n) if L is None else L
    O = G.T @ G / n
    for k in range(1, L + 1):
        A = G[k:].T @ G[:-k] / n
        O += (1 - k / (L + 1)) * (A + A.T)
    return O


def _sr_grad(m1, v):
    g2 = v + m1 ** 2
    return np.array([g2 / v ** 1.5, -m1 / (2 * v ** 1.5)])


def sharpe_diff(a, b, L=None, m=12):
    """Ledoit and Wolf (2008): SR(a) - SR(b), HAC standard error, t. Annualised by sqrt(m)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    ma, mb, va, vb = a.mean(), b.mean(), a.var(), b.var()
    G = np.column_stack([a, a * a, b, b * b])
    O = hac(G - G.mean(0), L)
    g = np.r_[_sr_grad(ma, va), -_sr_grad(mb, vb)]
    se = np.sqrt(max(g @ O @ g, 1e-300) / n)
    d = ma / np.sqrt(va) - mb / np.sqrt(vb)
    return np.sqrt(m) * d, np.sqrt(m) * se, d / se


def sharpe_se(a, L=None, m=12):
    a = np.asarray(a, float)
    G = np.column_stack([a, a * a])
    O = hac(G - G.mean(0), L)
    g = _sr_grad(a.mean(), a.var())
    return np.sqrt(m) * np.sqrt(g @ O @ g / len(a))


def bootstrap_pvalue(a, b, block=6, B=4999, seed=0):
    """Studentised circular block bootstrap p-value of H0: SR(a) = SR(b) (Ledoit and Wolf 2008, section 3.2)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    d0, _, t0 = sharpe_diff(a, b)
    k = int(np.ceil(n / block))
    cnt = 0
    for _ in range(B):
        s = rng.integers(0, n, k)
        idx = ((s[:, None] + np.arange(block)) % n).ravel()[:n]
        x, y = a[idx], b[idx]
        mx, my, vx, vy = x.mean(), y.mean(), x.var(), y.var()
        G = np.column_stack([x, x * x, y, y * y])
        G = G - G.mean(0)
        l = n // block                                       # block variance estimator (Goetze and Kuensch 1996)
        Z = G[:l * block].reshape(l, block, 4).sum(1) / np.sqrt(block)
        O = Z.T @ Z / l
        g = np.r_[_sr_grad(mx, vx), -_sr_grad(my, vy)]
        se = np.sqrt(max(g @ O @ g, 1e-300) / n)
        d = mx / np.sqrt(vx) - my / np.sqrt(vy)
        cnt += abs(d - d0 / np.sqrt(12)) / se >= abs(t0)
    return (cnt + 1) / (B + 1)


def ols_hac(y, X, L=None):
    y, X = np.asarray(y, float), np.asarray(X, float)
    n = len(y)
    Qi = np.linalg.inv(X.T @ X / n)
    b = Qi @ (X.T @ y / n)
    e = y - X @ b
    V = Qi @ hac(X * e[:, None], L) @ Qi / n
    return b, b / np.sqrt(np.diag(V)), e


def spanning_alpha(y, X, m=12):
    """Annualised intercept (% if returns are in %) and t of y on X; both scaled to 10% annual volatility first."""
    s = lambda z: np.asarray(z, float) / np.std(z) * 10 / np.sqrt(m)
    Xs = np.column_stack([np.ones(len(y))] + [s(x) for x in np.atleast_2d(np.asarray(X, float).T)])
    b, t, e = ols_hac(s(y), Xs)
    return m * b[0], t[0]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    r = 0.0
    for i, j in enumerate(o):
        r = max(r, min(1.0, (len(p) - i) * p[j]))
        q[j] = r
    return q


def two_sided(t):
    return 2 * (1 - norm.cdf(abs(t)))


def xs_r2(mu, S, b):
    """Kozak, Nagel and Santosh out-of-sample R2: 1 - |mu - S b|^2 / |mu|^2, moments from the evaluation sample."""
    e = mu - S @ b
    return 1 - (e @ e) / (mu @ mu)
