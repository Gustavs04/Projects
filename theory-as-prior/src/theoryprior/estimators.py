"""SDF / maximum-Sharpe weights with economic theory entering as constraint, prior or starting model.

Notation (docs/THEORY in the report): F is T x N, each column scaled to unit volatility in the window and
signed so that a positive mean is what the published paper claims. mu = mean(F), S = cov(F) (1/T).

    mu | w ~ N(S w, S/T)          sampling error of the means
    w = c * w0 + u, u ~ N(0, s2 I)   prior: theory portfolio w0, no near-arbitrage around it

Posterior mean given (c, s2):  w = c w0 + (S + g I)^{-1} (mu - c S w0),  g = 1 / (T s2).
c = 0 is Kozak, Nagel and Santosh (2020).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar, nnls

TOL = 1e-10


def moments(F: np.ndarray):
    F = np.asarray(F, float)
    mu = F.mean(0)
    X = F - mu
    return mu, X.T @ X / len(F)


def _isotonic(y):
    """Least-squares nondecreasing fit (pool adjacent violators)."""
    v, n = [], []
    for x in y:
        v.append(float(x)); n.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            a, b = n[-2], n[-1]
            v[-2:] = [(a * v[-2] + b * v[-1]) / (a + b)]; n[-2:] = [a + b]
    return np.repeat(v, n)


def _pool_null(v, lam):
    """Directions with a zero sample eigenvalue (more predictors than months) have no natural basis: give them one common
    variance, so that the estimate does not depend on the basis the eigenvalue routine happens to return."""
    null = lam < 1e-10 * lam.max()
    if null.sum() > 1:
        v = v.copy(); v[null] = v[null].mean()
    return v


def cv_covariance(F, folds=10):
    """Covariance with cross-validated eigenvalues (Abadir, Distaso and Zikes 2014; Bartz 2016).

    Each sample eigenvalue is replaced by the variance that the corresponding eigenvector portfolio had in months that were
    not used to compute it (contiguous folds). That is the variance to expect out of sample, and it is also the variance
    needed in the likelihood of q_j' mu. Works for N > T and with very large leading eigenvalues."""
    F = np.asarray(F, float)
    T, N = F.shape
    d = np.zeros(N)
    for te in np.array_split(np.arange(T), folds):
        tr = np.ones(T, bool); tr[te] = False
        m = F[tr].mean(0)
        lam, Q = np.linalg.eigh(np.cov(F[tr].T, bias=True))
        d += _pool_null((((F[te] - m) @ Q) ** 2).sum(0), lam) / T
    X = F - F.mean(0)
    lam, Q = np.linalg.eigh(X.T @ X / T)
    d = _pool_null(d, lam)
    return (Q * np.maximum(_isotonic(d), 1e-10)) @ Q.T


def nonlinear_shrinkage(F):
    """Analytical nonlinear shrinkage of the covariance matrix (Ledoit and Wolf 2020, Annals of Statistics), N < T.

    Keeps the sample eigenvectors q_j and replaces each sample eigenvalue by an estimate of q_j' Sigma q_j, the variance
    that the portfolio q_j really has out of sample. Kept for comparison only: with a few very large eigenvalues, as in
    the world factors, the kernel estimate of the Hilbert transform is unstable and the leading eigenvalue can collapse."""
    F = np.asarray(F, float)
    T, p = F.shape
    X = F - F.mean(0)
    n = T - 1
    assert p < n, "needs fewer predictors than months"
    lam, Q = np.linalg.eigh(X.T @ X / n)
    lam = np.maximum(lam, 1e-12)
    h = n ** (-1 / 3)
    Lm = np.tile(lam[:, None], (1, p))
    H = h * Lm.T
    x = (Lm - Lm.T) / H
    r5 = np.sqrt(5)
    f = 3 / 4 / r5 * np.mean(np.maximum(1 - x ** 2 / 5, 0) / H, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Hf = -3 / 10 / np.pi * x + 3 / 4 / r5 / np.pi * (1 - x ** 2 / 5) * np.log(np.abs((r5 - x) / (r5 + x)))
    edge = np.isclose(np.abs(x), r5)
    Hf[edge] = -3 / 10 / np.pi * x[edge]
    Hf = np.mean(Hf / H, 1)
    c = p / n
    d = lam / ((np.pi * c * lam * f) ** 2 + (1 - c - np.pi * c * lam * Hf) ** 2)
    return (Q * d) @ Q.T


def _eig(S):
    d, Q = np.linalg.eigh(S)
    keep = d > TOL * max(d.max(), 1e-300)
    return d[keep], Q[:, keep]


# ------------------------------------------------------------------ building blocks
def ridge(mu, S, g, w0=None, c=0.0):
    """Posterior mean for given penalty g and theory scale c."""
    rhs = mu if w0 is None else mu - c * (S @ w0)
    u = np.linalg.solve(S + g * np.eye(len(mu)), rhs)
    return u if w0 is None else c * w0 + u


def markowitz(mu, S):
    return np.linalg.lstsq(S, mu, rcond=1e-10)[0]


def nonneg(mu, S, g=0.0):
    """argmin 0.5 w'(S+gI)w - mu'w subject to w >= 0 (exact, by NNLS on the Cholesky factor)."""
    n = len(mu)
    eps = 0.0 if g > 0 else 1e-10 * np.trace(S) / n
    L = np.linalg.cholesky(S + (g + eps) * np.eye(n))
    return nnls(L.T, np.linalg.solve(L, mu), maxiter=100 * n)[0]


# ------------------------------------------------------------------ empirical Bayes
def _profile(ls2, d, m, a, T):
    """Negative log marginal likelihood at s2 = exp(ls2), c concentrated out (c >= 0). a=None means c = 0."""
    v = d / T + np.exp(ls2) * d ** 2
    c = 0.0
    if a is not None:
        x = d * a
        c = max(float((x * m / v).sum() / (x * x / v).sum()), 0.0)
        r = m - c * x
    else:
        r = m
    return 0.5 * float(np.log(v).sum() + (r * r / v).sum()), c


def eb_fit(mu, S, T, w0=None):
    """Marginal-likelihood estimates of (c, s2). Returns dict(c, s2, g, nll, z) with z the Wald statistic of c."""
    d, Q = _eig(S)
    m = Q.T @ mu
    a = None if w0 is None else Q.T @ w0
    grid = np.linspace(np.log(1e-8), np.log(1e2), 61)
    f = [_profile(x, d, m, a, T)[0] for x in grid]
    i = int(np.argmin(f))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    o = minimize_scalar(lambda x: _profile(x, d, m, a, T)[0], bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-6})
    x = o.x if o.fun <= f[i] else grid[i]
    nll, c = _profile(x, d, m, a, T)
    s2 = float(np.exp(x))
    z = np.nan
    if a is not None:
        v = d / T + s2 * d ** 2
        z = float(((d * a) * m / v).sum() / np.sqrt(((d * a) ** 2 / v).sum()))
    return dict(c=c, s2=s2, g=1.0 / (T * s2), nll=nll, z=z)


def ridge_eb(mu, S, T):
    h = eb_fit(mu, S, T)
    return ridge(mu, S, h["g"]), h


def anchored_eb(mu, S, T, w0):
    h = eb_fit(mu, S, T, w0)
    w = ridge(mu, S, h["g"], w0, h["c"])
    th = h["c"] ** 2 * float(w0 @ S @ w0)
    h["trust"] = th / (th + h["s2"] * np.trace(S))       # share of the prior squared Sharpe that is theory
    return w, h


def link_eb(mu, S, T, eta):
    """No near-arbitrage with a free strength: mu ~ N(0, s2 S^eta) (Kozak, Nagel and Santosh, eq. 20).
    eta = 0: means have nothing to do with covariances; eta = 2: ridge_eb; larger eta: only large common risks are priced."""
    d, Q = _eig(S)
    m = Q.T @ mu
    f = lambda x: 0.5 * float(np.log(d / T + np.exp(x) * d ** eta).sum() + (m * m / (d / T + np.exp(x) * d ** eta)).sum())
    grid = np.linspace(np.log(1e-9), np.log(1e2), 61)
    v = [f(x) for x in grid]
    i = int(np.argmin(v))
    o = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 60)]), method="bounded", options={"xatol": 1e-6})
    s2 = float(np.exp(o.x))
    w = Q @ (s2 * d ** (eta - 1) / (d / T + s2 * d ** eta) * m)
    return w, dict(s2=s2, nll=float(o.fun), eta=eta)


# ------------------------------------------------------------------ hierarchical prior
def hierarchical_eb(mu, S, T, Z):
    """w = c 1 + Z a + u, a_k ~ N(0, s2a), u ~ N(0, s2u). Z is the N x K group indicator matrix.
    (c, s2a, s2u) by marginal likelihood; c >= 0."""
    d, Q = _eig(S)
    m = Q.T @ mu
    one = Q.T @ np.ones(len(mu))
    A = Q.T @ Z
    DA = d[:, None] * A
    x = d * one

    def parts(p):
        s2u, s2a = np.exp(p)
        v = d / T + s2u * d ** 2                         # diagonal part
        W = DA / v[:, None]
        M = np.eye(Z.shape[1]) / s2a + DA.T @ W          # Woodbury core
        L = np.linalg.cholesky(M)
        logdet = np.log(v).sum() + 2 * np.log(np.diag(L)).sum() + Z.shape[1] * np.log(s2a)

        def vinv(y):
            return y / v - W @ np.linalg.solve(L.T, np.linalg.solve(L, DA.T @ (y / v)))
        vx = vinv(x)
        c = max(float(vx @ m / (vx @ x)), 0.0)
        r = m - c * x
        return 0.5 * float(logdet + r @ vinv(r)), c, vinv(r), s2u, s2a

    h0 = eb_fit(mu, S, T, np.ones(len(mu)))
    best = None
    for f in (0.01, 0.3, 3.0):
        o = minimize(lambda p: parts(p)[0], [np.log(h0["s2"]), np.log(h0["s2"] * f)], method="L-BFGS-B",
                     bounds=[(np.log(1e-9), np.log(1e2))] * 2)
        if best is None or o.fun < best.fun:
            best = o
    nll, c, y, s2u, s2a = parts(best.x)
    # posterior mean: c 1 + P S (S P S + S/T)^{-1} (mu - c S 1), P = s2u I + s2a ZZ'
    Sy = Q @ (d * y)
    w = c + s2u * Sy + s2a * (Z @ (Z.T @ Sy))
    ak = c + s2a * (Z.T @ Sy)
    return w, dict(c=c, s2=s2u, s2a=s2a, g=1 / (T * s2u), nll=nll, groups=ak)


# ------------------------------------------------------------------ cross-validation alternative
def augmented(mu, M2, g, w0):
    """Joint minimiser over (c, u) of (1/T) sum (1 - (c w0 + u)'F_t)^2 + g |u|^2, M2 = E[FF'] (uncentred).
    This is 'theory first, machine learning on what it leaves unexplained' solved exactly."""
    n = len(mu)
    K = np.zeros((n + 1, n + 1))
    v = M2 @ w0
    K[0, 0] = w0 @ v
    K[0, 1:] = K[1:, 0] = v
    K[1:, 1:] = M2 + g * np.eye(n)
    b = np.linalg.solve(K, np.r_[w0 @ mu, mu])
    if b[0] < 0:
        return np.linalg.solve(M2 + g * np.eye(n), mu), 0.0
    return b[0] * w0 + b[1:], float(b[0])


def cv_penalty(F, w0=None, folds=5, grid=None, constrained=False):
    """Penalty by contiguous K-fold cross-validation of the loss (1 - w'F)^2 (Britten-Jones; HJ-type distance)."""
    F = np.asarray(F, float)
    T, N = F.shape
    grid = np.exp(np.linspace(np.log(1e-4), np.log(1e3), 29)) if grid is None else grid
    loss = np.zeros(len(grid))
    for te in np.array_split(np.arange(T), folds):
        tr = np.setdiff1d(np.arange(T), te)
        X = F[tr]
        mu, M2 = X.mean(0), X.T @ X / len(tr)
        for i, g in enumerate(grid):
            if constrained:
                w = nonneg(mu, M2, g)
            elif w0 is None:
                w = np.linalg.solve(M2 + g * np.eye(N), mu)
            else:
                w = augmented(mu, M2, g, w0)[0]
            loss[i] += ((1 - F[te] @ w) ** 2).sum() / T
    return float(grid[int(np.argmin(loss))]), loss


# ------------------------------------------------------------------ alternative ways to use the same theory
def alternate(mu, M2, g, w0, iters=10000, tol=1e-13):
    """Francke and van de Minne's iteration in this setting: refit the structural part given the machine-learning
    part, then the machine-learning part given the structural part, until nothing changes."""
    n = len(mu)
    u = np.zeros(n)
    A = np.linalg.inv(M2 + g * np.eye(n))
    c = 0.0
    for k in range(iters):
        c_new = float(w0 @ (mu - M2 @ u)) / float(w0 @ M2 @ w0)
        u_new = A @ (mu - c_new * (M2 @ w0))
        done = abs(c_new - c) + np.abs(u_new - u).max() < tol
        c, u = c_new, u_new
        if done:
            break
    return c * w0 + u, c, k + 1


def fine_tune(mu, M2, w_start, lr, steps):
    """Transfer learning: gradient descent on the loss started at the theory weights, stopped after `steps`."""
    w = np.array(w_start, float)
    for _ in range(steps):
        w = w + lr * (mu - M2 @ w)
    return w
