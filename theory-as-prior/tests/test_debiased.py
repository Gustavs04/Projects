import numpy as np

from theoryprior import debiased as B


def test_weights_and_jacobian():
    r = np.random.default_rng(0); m = r.normal(size=200) * 0.02; tau = 0.004
    w, J = B.smooth_decile(m, tau)
    assert np.isclose(w[w > 0].sum() - w[w < 0].sum(), 2, atol=0.05) and abs(w.sum()) < 1e-6
    e = r.normal(size=200); h = 1e-6
    num = (B.smooth_decile(m + h * e, tau)[0] - B.smooth_decile(m - h * e, tau)[0]) / (2 * h)
    assert np.allclose(num, J(e), rtol=1e-3, atol=1e-5)


def test_debiasing_reduces_the_bias():
    """Known truth: r = mu0 + noise, forecast = mu0 + error. The usual estimate is too low and the correction moves it
    towards the truth. It removes the first-order effect only, so part of the bias stays when the error is large."""
    r = np.random.default_rng(1); N, T, tau = 100, 3000, 0.004
    mu0 = 0.01 * r.normal(size=(T, N)); eps = 0.05 * r.normal(size=(T, N))
    E = 0.05 * r.normal(size=(2000, N))
    R = mu0 + eps
    o = np.array([B.moments(mu0[t], R[t], E, tau)[0] for t in range(T)])
    # population value of the oracle portfolio, using the true conditional mean and variance
    W = [B.smooth_decile(mu0[t], tau)[0] for t in range(T)]
    m1 = np.mean([w @ mu0[t] for t, w in enumerate(W)]); m2 = np.mean([(w @ mu0[t]) ** 2 + 0.0025 * w @ w for t, w in enumerate(W)])
    true = np.sqrt(12) * m1 / np.sqrt(m2 - m1 ** 2)
    f = mu0 + 0.004 * r.normal(size=(T, N))
    x = [B.moments(f[t], R[t], E, tau) for t in range(T)]
    std, deb = B.sharpe_from([a for a, _ in x])[0], B.sharpe_from([b for _, b in x])[0]
    assert std < true and std < deb < true + 0.1 and abs(deb - true) < 0.75 * abs(std - true)
