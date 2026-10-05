"""Economic restrictions on return forecasts.

Notation. A month has N stocks with characteristics X (N x p, within-month ranks in
(0, 1]) and a theory sign vector s in {-1, 0, +1}^p (0 = no restriction). A forecast
is a vector f in R^N. Inner products are cross-sectional averages with weights w
(equal weights by default): <u, v>_w = sum_i w_i u_i v_i, sum_i w_i = 1.

Campbell and Thompson (2008), univariate time series:
  CT1  if the estimated slope has the wrong sign, set it to zero  -> `ct_slope_filter`
  CT2  if the forecast premium is negative, set it to zero        -> `ct_truncate`

Both are Euclidean projections onto convex cones (a half-line for the slope, the
non-negative orthant for the forecasts). That observation is what generalises:

* `project_cone`   projects f onto {g : <g, a_j> >= 0, j = 1..p}. With
  a_j = s_j (x_j - mean x_j) this says "the forecast's cross-sectional covariance
  with every theory-oriented characteristic is non-negative" (CT1 in the cross
  section: the implied univariate Fama-MacBeth slope has the theory sign). With
  a_j = s_j (1[top tercile]/w_top - 1[bottom tercile]/w_bot) it says "the forecast
  expected return of every theory-oriented JKP tercile factor is non-negative"
  (CT2 applied to the published factor portfolios).
* `project_marginal_monotone` projects f onto {g : the bin means of g along each
  oriented characteristic are monotone} - the model's implied univariate decile
  sort must be monotone, which is what anomaly papers report.

Proposition 1 (docs/THEORY.md): if the true conditional mean m lies in the cone C,
then ||P_C f - m||^2 <= ||f - m||^2 - ||f - P_C f||^2 for every f, and (for cones)
corr(P_C f, m) >= corr(f, m) whenever corr(f, m) > 0.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

# --------------------------------------------------------------------------- CT


def ct_slope_filter(beta: np.ndarray, s: np.ndarray) -> np.ndarray:
    """CT restriction 1: zero every slope whose sign contradicts theory (s_j != 0)."""
    beta = np.asarray(beta, float)
    s = np.asarray(s, float)
    bad = (s != 0) & (np.sign(beta) * s < 0)
    return np.where(bad, 0.0, beta)


def ct_truncate(f: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """CT restriction 2: a negative forecast premium is replaced by zero."""
    return np.maximum(np.asarray(f, float), floor)


# ------------------------------------------------------------- helper geometry


def _weights(n: int, w: np.ndarray | None) -> np.ndarray:
    if w is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(w, float)
    return w / w.sum()


def orient(X: np.ndarray, s: np.ndarray, center: float = 0.5) -> np.ndarray:
    """Theory-oriented, centred characteristics: s_j (x_j - center); NaN kept."""
    X = np.asarray(X)
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(float)
    sg = np.where(np.asarray(s) == 0, 1, np.asarray(s)).astype(X.dtype)
    return (X - X.dtype.type(center)) * sg


def constraint_directions(X: np.ndarray, s: np.ndarray, kind: str = "cov",
                          w: np.ndarray | None = None, q: float = 1 / 3) -> tuple[np.ndarray, np.ndarray]:
    """Columns a_j (one per restricted characteristic) with <1, a_j>_w = 0.

    kind="cov"     a_j = s_j (x_j - mean_w x_j); missing x_j -> 0 (neutral)
    kind="spread"  a_j = s_j (1[top q]/w(top) - 1[bottom q]/w(bottom)) - the JKP
                   tercile long-short portfolio weights (q = 1/3)
    Returns (A, idx) where idx are the indices of the restricted characteristics.
    """
    X = np.asarray(X, float)
    s = np.asarray(s)
    n = X.shape[0]
    w = _weights(n, w)
    idx = np.flatnonzero(s != 0)
    A = np.zeros((n, len(idx)))
    for k, j in enumerate(idx):
        x = X[:, j]
        ok = ~np.isnan(x)
        if ok.sum() < 3:
            continue
        if kind == "cov":
            mu = np.sum(w[ok] * x[ok]) / w[ok].sum()
            a = np.where(ok, x - mu, 0.0)
            a -= np.sum(w * a)                       # exact mean zero under w
        elif kind == "spread":
            lo, hi = np.nanquantile(x, [q, 1 - q])
            top, bot = ok & (x >= hi), ok & (x <= lo)
            if top.sum() == 0 or bot.sum() == 0:
                continue
            a = top / w[top].sum() - bot / w[bot].sum()
            a = a.astype(float)
        else:
            raise ValueError(kind)
        A[:, k] = s[j] * a
    return A, idx


def project_cone(f: np.ndarray, A: np.ndarray, w: np.ndarray | None = None,
                 tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray, dict]:
    """Project f onto C = {g : <g, a_j>_w >= 0 for all columns a_j of A}.

    Dual: lambda = argmin_{lambda >= 0} ||f + A lambda||_w^2, then g = f + A lambda.
    Solved as a non-negative least-squares problem (exact, no tuning).
    """
    f = np.asarray(f, float)
    n = len(f)
    w = _weights(n, w)
    keep = np.abs(A).sum(0) > 0
    lam = np.zeros(A.shape[1])
    viol0 = A.T @ (w * f)
    if keep.sum() == 0 or np.all(viol0[keep] >= -tol):
        return f.copy(), lam, {"n_binding": 0, "dist2": 0.0, "n_violated": 0,
                               "max_violation": float(min(0.0, viol0[keep].min() if keep.any() else 0.0))}
    sw = np.sqrt(w)
    Ak = A[:, keep]
    lk, _ = nnls(sw[:, None] * Ak, -sw * f, maxiter=50 * Ak.shape[1])
    lam[keep] = lk
    g = f + Ak @ lk
    after = Ak.T @ (w * g)
    info = {"n_violated": int((viol0[keep] < -tol).sum()),
            "n_binding": int((lk > 0).sum()),
            "dist2": float(np.sum(w * (g - f) ** 2)),
            "max_violation": float(min(0.0, after.min()))}
    return g, lam, info


# ----------------------------------------------- marginal (sort) monotonicity


def _pava(y: np.ndarray, wt: np.ndarray, increasing: bool = True) -> np.ndarray:
    """Weighted pool-adjacent-violators for a short vector."""
    if not increasing:
        return -_pava(-y, wt, True)
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, wt):
        vals.append(yi)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            wsum = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wsum if wsum > 0 else 0.5 * (vals[-2] + vals[-1])
            c = cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v], [wsum], [c]
    return np.repeat(vals, cnt)


def sort_bins(X: np.ndarray, s: np.ndarray, n_bins: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Within-cross-section quantile bin index (0..n_bins-1, -1 if missing) per
    restricted characteristic."""
    X = np.asarray(X, float)
    idx = np.flatnonzero(np.asarray(s) != 0)
    B = np.full((X.shape[0], len(idx)), -1, dtype=np.int32)
    for k, j in enumerate(idx):
        x = X[:, j]
        ok = ~np.isnan(x)
        if ok.sum() < n_bins:
            continue
        r = (np.argsort(np.argsort(x[ok], kind="mergesort"), kind="mergesort") + 0.5) / ok.sum()
        B[ok, k] = np.minimum((r * n_bins).astype(np.int32), n_bins - 1)
    return B, idx


def project_marginal_monotone(f: np.ndarray, X: np.ndarray, s: np.ndarray, w: np.ndarray | None = None,
                              n_bins: int = 5, max_iter: int = 300, tol: float = 1e-9,
                              bins: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, dict]:
    """Project f onto the intersection over j of
        C_j = {g : bin means of g over quantile bins of x_j are s_j-monotone}
    with Dykstra's alternating-projection algorithm (converges to the exact
    projection onto the intersection; Boyle and Dykstra, 1986).

    Projection onto one C_j: shift every member of bin k by (iso_k - mean_k),
    where iso is the weighted isotonic fit of the bin means (bin weight = sum w).
    """
    f = np.asarray(f, float)
    n = len(f)
    w = _weights(n, w)
    B, idx = bins if bins is not None else sort_bins(X, s, n_bins)
    s = np.asarray(s)
    m = B.shape[1]
    # precompute per-constraint bin weights
    Wb = np.zeros((m, n_bins))
    for k in range(m):
        ok = B[:, k] >= 0
        Wb[k] = np.bincount(B[ok, k], weights=w[ok], minlength=n_bins)

    def bin_means(g, k):
        ok = B[:, k] >= 0
        num = np.bincount(B[ok, k], weights=(w * g)[ok], minlength=n_bins)
        return np.divide(num, Wb[k], out=np.zeros(n_bins), where=Wb[k] > 0), ok

    def violated(g):
        v = 0
        for k in range(m):
            mu, _ = bin_means(g, k)
            d = np.diff(mu[Wb[k] > 0]) * s[idx[k]]
            v += int((d < -1e-12).any())
        return v

    n_viol0 = violated(f)
    if n_viol0 == 0:
        return f.copy(), {"n_violated": 0, "dist2": 0.0, "iters": 0, "converged": True}
    x = f.copy()
    P = np.zeros((m, n))                      # Dykstra increments
    it, converged = 0, False
    for it in range(1, max_iter + 1):
        x_prev = x.copy()
        for k in range(m):
            y = x + P[k]
            mu, ok = bin_means(y, k)
            nz = Wb[k] > 0
            iso = mu.copy()
            iso[nz] = _pava(mu[nz], Wb[k][nz], increasing=bool(s[idx[k]] > 0))
            shift = np.zeros(n)
            shift[ok] = (iso - mu)[B[ok, k]]
            x_new = y + shift
            P[k] = y - x_new
            x = x_new
        if np.sqrt(np.sum(w * (x - x_prev) ** 2)) < tol * (1 + np.sqrt(np.sum(w * x ** 2))):
            converged = True
            break
    return x, {"n_violated": n_viol0, "dist2": float(np.sum(w * (x - f) ** 2)),
               "iters": it, "converged": converged, "n_violated_after": violated(x)}


# ------------------------------------------------- theme-directional coordinates


def theme_coordinates(X: np.ndarray, s: np.ndarray, themes: np.ndarray,
                      center: float = 0.5) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Reparametrise oriented characteristics into theme scores and within-theme
    deviations, so that a *standard* monotone constraint on the theme score u_g
    (deviations unconstrained) is a *directional* monotonicity constraint:

        z_j = s_j (x_j - center)          (oriented)
        u_g = mean_{j in g, s_j != 0} z_j (theme score)
        e_j = z_j - u_g                    (within-theme deviation)

    Moving a stock by delta along the theme direction (every oriented z_j in g up
    by delta) raises u_g by delta and leaves every e_j unchanged. So
    "f non-decreasing in u_g holding e fixed" <=> "f non-decreasing along the
    theme direction" - the theme's claim - while the model stays free to use
    *differences* between measures inside a theme (hedges) and interactions.
    Characteristics with s_j = 0 are passed through unconstrained.
    Returns (Z, monotone, names) with monotone = +1 for u_g columns, 0 otherwise.
    """
    X = np.asarray(X)
    s = np.asarray(s)
    themes = np.asarray(themes)
    dt = np.float32 if X.dtype == np.float32 else np.float64      # keep big panels in float32
    Zo = orient(X, s, center).astype(dt, copy=False)
    cols, mono, names = [], [], []
    groups = [g for g in dict.fromkeys(themes) if np.any((themes == g) & (s != 0))]
    U = {}
    for g in groups:
        jj = np.flatnonzero((themes == g) & (s != 0))
        with np.errstate(invalid="ignore"):
            u = np.nanmean(Zo[:, jj], axis=1) if len(jj) > 1 else Zo[:, jj[0]]
        U[g] = u
        cols.append(u)
        mono.append(1)
        names.append(f"theme:{g}")
    for j in range(X.shape[1]):
        if s[j] != 0:
            cols.append(Zo[:, j] - U[themes[j]])
            names.append(f"dev:{j}")
        else:
            cols.append(Zo[:, j])
            names.append(f"free:{j}")
        mono.append(0)
    return np.column_stack(cols).astype(dt, copy=False), np.array(mono, dtype=int), names


# ------------------------------------------------------------------- testing


def restriction_test_terms(r: np.ndarray, f: np.ndarray, g: np.ndarray,
                           w: np.ndarray | None = None) -> tuple[float, float]:
    """Per-period terms for the test of the restriction itself.

    G = <(r - f)^2 - (r - g)^2>_w  realised MSE gain from projecting f -> g
    D = ||f - g||_w^2              the distance moved (known ex ante)
    If the true conditional mean lies in the cone, E[G - D] >= 0 (Proposition 1);
    G - D = 2 <g - f, r - g>_w, i.e. twice the lambda-weighted realised return of
    the theory portfolios whose constraints bind. A significantly negative mean
    of G - D rejects the restriction where the model disagrees with theory.
    """
    w = _weights(len(r), w)
    G = float(np.sum(w * ((r - f) ** 2 - (r - g) ** 2)))
    D = float(np.sum(w * (f - g) ** 2))
    return G, D


# ------------------------------------------------------- portfolio restrictions


def tangency_long_only(mu: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Maximum-Sharpe portfolio with w >= 0 (up to scale), exactly, as NNLS.

    The KKT conditions of  min w'Sw s.t. mu'w = 1, w >= 0  and of the long-only
    mean-variance problem  min_{w>=0} w'Sw - 2 mu'w  coincide up to scale, and the
    latter is  min_{w>=0} ||L'w - L^-1 mu||^2  with S = LL'."""
    mu = np.asarray(mu, float)
    if np.all(mu <= 0):
        return np.zeros(len(mu))
    L = np.linalg.cholesky(S)
    w, _ = nnls(L.T, np.linalg.solve(L, mu))
    return w


def tangency_premia_nonneg(mu: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CT2 for a mean-variance investor in the metric that governs the Sharpe ratio.

    m* = argmin_{m >= 0} (m - mu)' S^-1 (m - mu),  w = S^-1 m*.
    With the true premia mu0 and covariance S, the tangency portfolio built from an
    estimate m has Sharpe ratio ||mu0||_{S^-1} cos_{S^-1}(m, mu0), so Corollary 1
    applies to a cone projection in the S^-1 inner product: if mu0 >= 0, this
    projection cannot lower the (population) Sharpe ratio. Coordinate-wise
    truncation max(mu, 0) is the Euclidean projection and has no such guarantee.
    Substituting m = S w: mean-variance subject to non-negative *implied* premia
    (S w >= 0), not non-negative weights. Returns (w, m*)."""
    L = np.linalg.cholesky(S)
    Li = np.linalg.solve(L, np.eye(len(mu)))
    m, _ = nnls(Li, Li @ np.asarray(mu, float))
    return np.linalg.solve(S, m), m
