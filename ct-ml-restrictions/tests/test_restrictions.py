import numpy as np
import pytest

from ctml import restrictions as R


def test_ct_rules():
    assert np.allclose(R.ct_slope_filter([0.5, -0.2, -0.3, 0.1], [1, 1, -1, 0]), [0.5, 0.0, -0.3, 0.1])
    assert np.allclose(R.ct_truncate([-1.0, 0.2]), [0.0, 0.2])


def _panel(n=800, p=6, seed=0):
    rng = np.random.default_rng(seed)
    C = 0.5 * np.ones((p, p)) + 0.5 * np.eye(p)
    Z = rng.multivariate_normal(np.zeros(p), C, size=n)
    X = (np.argsort(np.argsort(Z, 0), 0) + 1) / n
    return X, rng


@pytest.mark.parametrize("kind", ["cov", "spread"])
def test_projection_feasible_and_nonexpansive(kind):
    X, rng = _panel()
    s = np.array([1, 1, -1, 1, 0, -1])
    A, idx = R.constraint_directions(X, s, kind)
    # truth inside the cone: positive loadings on oriented characteristics
    m = R.orient(X, s)[:, s != 0] @ rng.uniform(0.1, 1.0, (s != 0).sum())
    m -= m.mean()
    m, _, _ = R.project_cone(m, A)                      # make sure the truth is in C
    assert np.all(A.T @ m / len(m) >= -1e-9)
    for t in range(20):
        f = m + rng.normal(0, 2 * m.std(), len(m))
        f -= f.mean()
        g, lam, info = R.project_cone(f, A)
        assert np.all(A.T @ g / len(g) >= -1e-9)          # feasible
        lhs = np.mean((g - m) ** 2)
        rhs = np.mean((f - m) ** 2) - np.mean((f - g) ** 2)
        assert lhs <= rhs + 1e-10                         # Proposition 1
        if np.corrcoef(f, m)[0, 1] > 0:                   # correlation corollary
            assert np.corrcoef(g, m)[0, 1] >= np.corrcoef(f, m)[0, 1] - 1e-10


def test_projection_matches_generic_qp():
    from scipy.optimize import minimize
    X, rng = _panel(n=120, p=4, seed=3)
    s = np.array([1, -1, 1, 1])
    A, _ = R.constraint_directions(X, s, "cov")
    f = rng.normal(size=120)
    f -= f.mean()
    g, _, _ = R.project_cone(f, A)
    cons = [{"type": "ineq", "fun": (lambda v, a=A[:, k]: a @ v / len(v))} for k in range(A.shape[1])]
    res = minimize(lambda v: np.mean((v - f) ** 2), f, constraints=cons, method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 500})
    assert np.allclose(g, res.x, atol=1e-5)


def test_marginal_monotone_projection():
    X, rng = _panel(n=600, p=4, seed=1)
    s = np.array([1, -1, 1, 0])
    m = R.orient(X, s)[:, :3] @ np.array([1.0, 0.5, 0.8])
    m -= m.mean()
    # positive partial loadings do NOT imply monotone marginal sorts when the
    # characteristics are correlated (here corr(z1, z2) < 0); put the truth in C first
    m, _ = R.project_marginal_monotone(m, X, s, n_bins=5, max_iter=5000, tol=1e-14)
    for t in range(5):
        f = m + rng.normal(0, 2 * m.std(), len(m))
        g, info = R.project_marginal_monotone(f, X, s, n_bins=5, max_iter=2000, tol=1e-12)
        assert info["n_violated_after"] == 0
        assert np.mean((g - m) ** 2) <= np.mean((f - m) ** 2) - np.mean((f - g) ** 2) + 1e-8


def test_theme_coordinates_direction():
    X, rng = _panel(n=50, p=4, seed=2)
    s = np.array([1, -1, 1, 0])
    th = np.array(["a", "a", "b", "b"])
    Z, mono, names = R.theme_coordinates(X, s, th)
    # move every oriented characteristic in theme a by +delta
    d = 0.05
    X2 = X.copy()
    X2[:, 0] += d * s[0]
    X2[:, 1] += d * s[1]
    Z2, _, _ = R.theme_coordinates(X2, s, th)
    ia = names.index("theme:a")
    assert np.allclose(Z2[:, ia] - Z[:, ia], d)
    dev = [k for k, nm in enumerate(names) if nm.startswith("dev:")]
    assert np.allclose(Z2[:, dev], Z[:, dev])


def test_restriction_test_identity():
    rng = np.random.default_rng(5)
    r, f = rng.normal(size=100), rng.normal(size=100)
    g = f + rng.normal(size=100)
    G, D = R.restriction_test_terms(r, f, g)
    assert np.isclose(G - D, 2 * np.mean((g - f) * (r - g)))


def test_tangency_long_only_matches_slsqp():
    from scipy.optimize import minimize
    rng = np.random.default_rng(7)
    A = rng.standard_normal((300, 12)) * 0.02 + rng.standard_normal((300, 1)) * 0.01
    S = np.cov(A.T) + 1e-5 * np.eye(12)
    mu = A.mean(0) + rng.normal(0.001, 0.002, 12)
    w = R.tangency_long_only(mu, S)
    res = minimize(lambda v: v @ S @ v, np.full(12, 1 / 12) / (mu @ np.full(12, 1 / 12)),
                   method="SLSQP", bounds=[(0, None)] * 12,
                   constraints=[{"type": "eq", "fun": lambda v: mu @ v - 1}], options={"ftol": 1e-14})
    sr = lambda v: (mu @ v) / np.sqrt(v @ S @ v)
    assert np.all(w >= 0) and abs(sr(w) - sr(res.x)) < 1e-6


def test_mahalanobis_premia_projection_raises_population_sharpe():
    rng = np.random.default_rng(8)
    n = 10
    B = rng.standard_normal((n, n))
    S = B @ B.T / n + 0.5 * np.eye(n)
    mu0 = rng.uniform(0.0, 1.0, n)                    # true premia all non-negative
    sr = lambda w: (mu0 @ w) / np.sqrt(w @ S @ w)
    for _ in range(50):
        mu_hat = mu0 + rng.normal(0, 0.8, n)
        if mu_hat @ np.linalg.solve(S, mu0) <= 0:
            continue
        w0 = np.linalg.solve(S, mu_hat)
        w1, m = R.tangency_premia_nonneg(mu_hat, S)
        assert np.all(m >= -1e-12) and np.all(S @ w1 >= -1e-9)
        assert sr(w1) >= sr(w0) - 1e-10              # Corollary 1 in the S^-1 metric
