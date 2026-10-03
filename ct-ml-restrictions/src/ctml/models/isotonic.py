"""Separate-then-join: one sign-restricted shape function per characteristic
(isotonic regression on bin means, in the theory direction), then a join.

Joins: equal weights (R7a), ridge (R7b; weights may be negative and so undo a
sign), non-negative least squares (R7c; keeps every sign). With non-negative
join weights the composite is monotone in every characteristic in its theory
direction (composition of monotone maps), i.e. the professor's "paths first,
join later" architecture with a sign-preserving rejoinder.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.isotonic import IsotonicRegression


class IsoJoin:
    def __init__(self, s, n_bins: int = 40, n_join: int = 200_000, seed: int = 0):
        self.s = np.asarray(s)
        self.B = n_bins
        self.n_join = n_join
        self.seed = seed

    def _bins(self, x):
        return np.clip(np.floor(x * self.B).astype(np.int32), 0, self.B - 1)

    def transform(self, X):
        F = np.zeros(X.shape, dtype=np.float64)
        for j in range(X.shape[1]):
            x = X[:, j]
            m = ~np.isnan(x)
            F[m, j] = self.G[j, self._bins(x[m])]
        return F

    def fit(self, X, y):
        p, B = X.shape[1], self.B
        ctr = (np.arange(B) + 0.5) / B
        self.G = np.zeros((p, B))
        self.shadow = np.zeros(p)
        for j in range(p):
            x = X[:, j]
            m = ~np.isnan(x)
            b = self._bins(x[m])
            cnt = np.bincount(b, minlength=B).astype(float)
            sm = np.bincount(b, weights=np.asarray(y, np.float64)[m], minlength=B)
            ok = cnt > 0
            mb = np.zeros(B)
            mb[ok] = sm[ok] / cnt[ok]
            g = mb.copy()
            if self.s[j] != 0 and ok.sum() >= 3:
                ir = IsotonicRegression(increasing=bool(self.s[j] > 0), out_of_bounds="clip")
                ir.fit(ctr[ok], mb[ok], sample_weight=cnt[ok])
                g = ir.predict(ctr)
            self.shadow[j] = np.sum(cnt * (g - mb) ** 2) / max(cnt.sum(), 1.0)
            self.G[j] = g
        rng = np.random.default_rng(self.seed)
        idx = np.sort(rng.choice(len(X), min(self.n_join, len(X)), replace=False))
        F, v = self.transform(X[idx]), np.asarray(y, np.float64)[idx]
        from sklearn.linear_model import RidgeCV
        self.w_ridge = RidgeCV(alphas=np.logspace(-3, 4, 15), fit_intercept=False).fit(F, v).coef_
        Lc = np.linalg.cholesky(F.T @ F + 1e-8 * np.eye(p))
        self.w_nnls, _ = nnls(Lc.T, np.linalg.solve(Lc, F.T @ v))
        return self

    def predict(self, X):
        F = self.transform(X)
        return {"ew": F.mean(1), "ridge": F @ self.w_ridge, "nnls": F @ self.w_nnls}
