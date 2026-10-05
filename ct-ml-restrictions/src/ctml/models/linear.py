"""Linear forecasting rungs, written on sufficient statistics (X'X, X'y) so that they
scale to millions of stock-months.

* ridge            ridge regression, penalty chosen on a time-ordered hold-out
* ct_combination   Campbell-Thompson in the cross section / panel: one univariate
                   slope per predictor, CT1 sign filter, equal-weight combination
                   (Rapach, Strauss and Zhou, 2010) - the literal translation
* sign_ls          least squares with the *partial* slopes sign-restricted
                   (s_j beta_j >= 0; s_j = 0 free). This is the projection of OLS
                   onto the sign cone in the X'X metric (docs/THEORY.md, Prop. 2)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

CH = 200_000


def _center(X, center):
    Z = np.asarray(X, np.float64) - center
    return np.where(np.isnan(Z), 0.0, Z)


def moments(X, y, center=0.5, idx=None):
    """X'X, X'y, y'y, n on centred features (NaN -> 0), chunked."""
    n = X.shape[0] if idx is None else len(idx)
    p = X.shape[1]
    G, h, yy = np.zeros((p, p)), np.zeros(p), 0.0
    for i in range(0, n, CH):
        sl = slice(i, min(i + CH, n)) if idx is None else idx[i:i + CH]
        Z = _center(X[sl], center)
        v = np.asarray(y[sl], np.float64)
        G += Z.T @ Z
        h += Z.T @ v
        yy += v @ v
    return G, h, yy, n


def ridge_fit(X, y, center=0.5, alphas=np.logspace(-1, 8, 19), val_frac=0.1):
    """Ridge with alpha picked on the last `val_frac` of rows (time-ordered)."""
    n = X.shape[0]
    k = int(n * (1 - val_frac))
    G1, h1, _, _ = moments(X[:k], y[:k], center)
    G2, h2, yy2, n2 = moments(X[k:], y[k:], center)
    p = G1.shape[0]
    best, ba = np.inf, alphas[0]
    for a in alphas:
        w = np.linalg.solve(G1 + a * np.eye(p), h1)
        mse = (yy2 - 2 * w @ h2 + w @ G2 @ w) / max(n2, 1)
        if mse < best:
            best, ba = mse, a
    return np.linalg.solve(G1 + G2 + ba * np.eye(p), h1 + h2), ba


def predict_linear(X, beta, center=0.5, intercept=0.0):
    return intercept + _center(X, center) @ beta


def univariate_slopes(X, y, center=0.5):
    """Per-column univariate slope through the origin on centred features."""
    num = np.zeros(X.shape[1])
    den = np.zeros(X.shape[1])
    for i in range(0, X.shape[0], CH):
        Z = _center(X[i:i + CH], center)
        v = np.asarray(y[i:i + CH], np.float64)
        num += Z.T @ v
        den += (Z ** 2).sum(0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def ct_combination(X, y, s, center=0.5):
    """Univariate slopes, CT1 filter (wrong sign -> 0), averaged over all p
    predictors (a filtered predictor contributes the benchmark forecast, 0)."""
    b = univariate_slopes(X, y, center)
    s = np.asarray(s)
    keep = (s == 0) | (np.sign(b) == s)
    return np.where(keep, b, 0.0) / X.shape[1], keep


def sign_ls(X, y, s, center=0.5, ridge: float = 0.0, moments_=None):
    """min ||y - X b||^2 + ridge ||b||^2  s.t. s_j b_j >= 0 (s_j != 0)."""
    G, h, _, _ = moments_ if moments_ is not None else moments(X, y, center)
    p = G.shape[0]
    G = G + (ridge + 1e-10 * np.trace(G) / p) * np.eye(p)
    L = np.linalg.cholesky(G)
    s = np.asarray(s)
    lo = np.where(s > 0, 0.0, -np.inf)
    hi = np.where(s < 0, 0.0, np.inf)
    res = lsq_linear(L.T, np.linalg.solve(L, h), bounds=(lo, hi), method="bvls")
    return res.x
