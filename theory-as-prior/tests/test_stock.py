import numpy as np

from theoryprior import stock as K


def test_dual_ridge_and_loo_match_brute_force():
    r = np.random.default_rng(0)
    T, P = 40, 90
    F = r.normal(size=(T, P)) * 0.1 + 0.01
    z = r.normal(size=T) + 0.4
    sc = np.trace(F @ F.T) / T
    for zz in (None, z):
        for lam in (0.1, 3.0):
            h = K.dual_ridge(F, zz, grid=[lam])

            def fit(idx):
                G = F[idx] / np.sqrt(sc)
                X = G if zz is None else np.column_stack([zz[idx], G])
                D = lam * np.eye(X.shape[1])
                if zz is not None:
                    D[0, 0] = 0
                return np.linalg.solve(X.T @ X + D, X.T @ np.ones(len(idx)))
            b = fit(np.arange(T))
            th = F.T @ h["alpha"]
            if zz is None:
                assert np.allclose(b / np.sqrt(sc), th)
            else:
                assert np.isclose(b[0], h["c"]) and np.allclose(b[1:] / np.sqrt(sc), th)
            e = []
            for t in range(T):
                bb = fit(np.delete(np.arange(T), t))
                x = F[t] / np.sqrt(sc)
                e.append(1 - (x @ bb if zz is None else np.r_[zz[t], x] @ bb))
            assert np.isclose(np.mean(np.square(e)), h["loo"])
