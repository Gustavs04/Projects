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


def _toy():
    r = np.random.default_rng(0); n = 20; b = np.zeros(n); b[:5] = 1
    ms = []
    for t in range(60):
        X = r.uniform(-.5, .5, (200, n)).astype(np.float32)
        y = 0.03 * (X @ b) + 0.03 * np.sign(X[:, 5] * X[:, 6]) + 0.1 * r.normal(size=200)
        ms.append(dict(X=X, r=y - y.mean()))
    z = np.array([m["r"] @ (m["X"] @ b) / 200 for m in ms])
    sc = lambda X: (X @ (b / z.std())).astype(np.float32)
    return ms, sc, z / z.std()


def test_networks_start_at_theory_and_learn():
    import torch
    from theoryprior import nets as N
    ms, sc, z = _toy()
    lev = N.leverage(ms, sc)
    D = N.pad(ms, sc, lev)
    assert np.allclose(N.port(D[3], D[1], D[2]).numpy(), z, rtol=1e-3)      # scaling leaves the theory portfolio unchanged
    for mk in (lambda: N.MLP(20), lambda: N.Transformer(20, d=16)):
        net, c, h = N.train(mk, D, 12, "anchored", epochs=0)
        assert float(net(D[0], D[2]).detach().abs().max()) == 0 and np.isclose(c, h["c0"])
        for m in ("free", "anchored", "pretrained"):
            net, c, h = N.train(mk, D, 12, m, epochs=30, patience=10, pre_epochs=20)
            assert h["val_loss"] < 0.5
