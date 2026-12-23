import numpy as np
import pytest
from scipy.stats import multivariate_normal

from theoryprior import estimators as E
from theoryprior import inference as I


def data(T=200, N=12, seed=0):
    r = np.random.default_rng(seed)
    B = r.normal(size=(N, 3))
    S = B @ B.T + np.eye(N)
    s = np.sqrt(np.diag(S))
    F = r.multivariate_normal(np.full(N, 0.1) * s, S, T)
    return F / F.std(0)


def test_ridge_zero_anchor_is_kns():
    F = data(); mu, S = E.moments(F); w0 = np.ones(12)
    assert np.allclose(E.ridge(mu, S, 0.3, w0, 0.0), np.linalg.solve(S + 0.3 * np.eye(12), mu))


def test_posterior_mean_brute_force():
    """The closed form equals Gaussian conditioning written out in full."""
    F = data(); mu, S = E.moments(F); T, N = F.shape; w0 = np.ones(N); c, s2 = 0.02, 0.003
    P = s2 * np.eye(N)
    V = S @ P @ S + S / T
    w = c * w0 + P @ S @ np.linalg.solve(V, mu - c * S @ w0)
    assert np.allclose(w, E.ridge(mu, S, 1 / (T * s2), w0, c))


def test_limits():
    F = data(); mu, S = E.moments(F); w0 = np.ones(12)
    assert np.allclose(E.ridge(mu, S, 1e12, w0, 0.05), 0.05 * w0, atol=1e-9)
    assert np.allclose(E.ridge(mu, S, 1e-12, w0, 0.05), np.linalg.solve(S, mu), rtol=1e-6)


def test_marginal_likelihood_matches_scipy():
    F = data(); mu, S = E.moments(F); T, N = F.shape; w0 = np.ones(N)
    d, Q = E._eig(S)
    nll, c = E._profile(np.log(0.004), d, Q.T @ mu, Q.T @ w0, T)
    V = S / T + 0.004 * S @ S
    ref = -multivariate_normal(c * S @ w0, V).logpdf(mu) - 0.5 * N * np.log(2 * np.pi)
    assert np.isclose(nll, ref)
    # c is the GLS coefficient
    x = S @ w0
    assert np.isclose(c, x @ np.linalg.solve(V, mu) / (x @ np.linalg.solve(V, x)))


def test_hierarchical_matches_brute_force():
    F = data(); mu, S = E.moments(F); T, N = F.shape
    Z = np.zeros((N, 3)); Z[np.arange(N), np.arange(N) % 3] = 1
    w, h = E.hierarchical_eb(mu, S, T, Z)
    P = h["s2"] * np.eye(N) + h["s2a"] * Z @ Z.T
    V = S @ P @ S + S / T
    x = S @ np.ones(N)
    c = max(x @ np.linalg.solve(V, mu) / (x @ np.linalg.solve(V, x)), 0)
    assert np.isclose(c, h["c"], rtol=1e-6)
    assert np.allclose(w, c + P @ S @ np.linalg.solve(V, mu - c * x), rtol=1e-6)


def test_three_literatures_one_estimator():
    """Prior mean = joint residual fit = Francke-van de Minne iteration."""
    F = data(); mu = F.mean(0); M2 = F.T @ F / len(F); w0 = np.ones(12); g = 0.2
    w1, c1 = E.augmented(mu, M2, g, w0)
    w2, c2, k = E.alternate(mu, M2, g, w0)
    w3 = c1 * w0 + np.linalg.solve(M2 + g * np.eye(12), mu - c1 * M2 @ w0)
    assert np.isclose(c1, c2, rtol=1e-7) and np.allclose(w1, w2, rtol=1e-6) and np.allclose(w1, w3)
    # centred and uncentred moments give the same portfolio once c is rescaled
    S = M2 - np.outer(mu, mu)
    v = np.linalg.solve(S + g * np.eye(12), mu * (1 - mu @ w1) + g * c1 * w0)
    assert np.allclose(v, w1)


def test_fine_tuning_is_ridge_like():
    """Gradient descent from w0 shrinks eigen-direction d by 1-(1-lr d)^k, exactly."""
    F = data(); mu = F.mean(0); M2 = F.T @ F / len(F); w0 = np.ones(12) * 0.02
    d, Q = np.linalg.eigh(M2)
    lr, k = 0.01, 60
    s = 1 - (1 - lr * d) ** k
    ref = w0 + Q @ (s * (Q.T @ (np.linalg.solve(M2, mu) - w0)))
    assert np.allclose(E.fine_tune(mu, M2, w0, lr, k), ref)


def test_nonneg_kkt():
    F = data(seed=3); mu, S = E.moments(F); g = 0.05
    w = E.nonneg(mu, S, g)
    grad = (S + g * np.eye(12)) @ w - mu
    assert (w >= 0).all() and (grad > -1e-8).all() and np.allclose(w * grad, 0, atol=1e-8)


def test_bootstrap_and_hac_size():
    r = np.random.default_rng(1); rej = 0
    for i in range(150):
        z = r.normal(size=(300, 2)); a = .2 + z[:, 0]; b = .2 + .6 * z[:, 0] + .8 * z[:, 1]
        rej += abs(I.sharpe_diff(a, b)[2]) > 1.96
    assert 0.01 < rej / 150 < 0.11


def test_holm():
    assert np.allclose(I.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_cv_covariance_recovers_out_of_sample_variance():
    """Eigenvalues must be close to q'Sigma q, which sample eigenvalues miss badly when N/T is large. With one or two very
    large eigenvalues the analytical formula can fail (this happened with the world factors), cross-validation must not."""
    r = np.random.default_rng(0); T = 240
    for N, spike in [(150, 0.5), (200, 0.5), (140, 3.0)]:
        B = r.normal(size=(N, 4)) * 0.4
        B[:, 0] += spike
        Sig = B @ B.T + np.diag(r.uniform(.3, 1, N))
        F = r.multivariate_normal(np.zeros(N), Sig, T)
        S = np.cov(F.T); d, Q = np.linalg.eigh(S)
        true = np.einsum("ij,ik,kj->j", Q, Sig, Q)
        dn = np.einsum("ij,ik,kj->j", Q, E.cv_covariance(F), Q)
        err = lambda a: np.mean(np.abs(np.log(a) - np.log(true)))
        assert err(dn) < 0.2 and err(d) > 0.5
        assert abs(np.log(dn[-1] / true[-1])) < 0.25


def test_isotonic():
    assert np.allclose(E._isotonic([1, 3, 2, 4]), [1, 2.5, 2.5, 4])


def test_link_prior():
    F = data(); mu, S = E.moments(F); T, N = F.shape
    a, _ = E.link_eb(mu, S, T, 2.0); b, _ = E.ridge_eb(mu, S, T)
    assert np.allclose(a, b, rtol=1e-3)
    w, h = E.link_eb(mu, S, T, 1.0)                      # brute force: mu ~ N(0, s2 S), so w = S^-1 E[mu | data]
    P = h["s2"] * S
    assert np.allclose(w, np.linalg.solve(S, P @ np.linalg.solve(P + S / T, mu)))


def test_gain_formula():
    """Claim 2: expected utility gain of the anchored over the ridge weights at the same penalty equals
    0.5 [w'Qw - (w - c w0)'Q(w - c w0)] with Q = S g^2 (S + g)^-2, for any fixed true w."""
    r = np.random.default_rng(5); N, T, g, c = 8, 60, 0.15, 0.05
    B = r.normal(size=(N, 2)); S = B @ B.T + np.eye(N); s = np.sqrt(np.diag(S)); S = S / np.outer(s, s)
    w0 = np.ones(N); w = 0.06 * w0 + 0.05 * r.normal(size=N)
    L = np.linalg.cholesky(S / T); R = 200000
    mu = S @ w + r.normal(size=(R, N)) @ L.T
    G = np.linalg.inv(S + g * np.eye(N))
    a = mu @ G; b = c * w0 + (mu - c * S @ w0) @ G
    U = lambda v: v @ (S @ w) - 0.5 * np.einsum("ij,jk,ik->i", v, S, v)
    Q = S @ G @ G * g ** 2
    e = w - c * w0
    ref = 0.5 * (w @ Q @ w - e @ Q @ e)
    d = U(b) - U(a)
    assert abs(d.mean() - ref) < 4 * d.std() / np.sqrt(R)


def test_equicorrelation_signs():
    """With correlated predictors and all premia positive, about half of the optimal weights are negative when N is large."""
    r = np.random.default_rng(0); N, rho = 400, 0.3
    mu = np.abs(r.normal(size=N)) * 0.1 + 0.05
    S = (1 - rho) * np.eye(N) + rho
    w = np.linalg.solve(S, mu)
    assert np.allclose(w * (1 - rho), mu - rho * N / (1 + rho * (N - 1)) * mu.mean())
    assert (mu > 0).all() and 0.4 < (w < 0).mean() < 0.65


def test_cv_covariance_does_not_depend_on_column_order():
    """With fewer months than predictors the zero-eigenvalue directions have no natural basis; the estimate must not depend
    on the arbitrary basis that the eigenvalue routine returns."""
    r = np.random.default_rng(0)
    for T, N in [(40, 70), (60, 60), (240, 200)]:
        F = r.normal(size=(T, N)) @ (np.eye(N) + 0.3 * r.normal(size=(N, N)) / np.sqrt(N)); p = r.permutation(N)
        a, b = E.cv_covariance(F)[np.ix_(p, p)], E.cv_covariance(F[:, p])
        assert np.allclose(a, b, atol=1e-8 * np.trace(a))
