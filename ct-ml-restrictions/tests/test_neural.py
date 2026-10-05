import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ctml.models import neural as NN  # noqa: E402

P, MONO = 6, np.array([1, 1, 1, 0, 1, 0], bool)
FAST = dict(seeds=1, max_epochs=3, patience=2, hidden=(12, 8), path_hidden=6)


def _x(n=400, seed=0):
    return torch.as_tensor(np.random.default_rng(seed).uniform(-0.5, 0.5, (n, P)).astype(np.float32))


def _grad(model, x):
    x = x.clone().requires_grad_(True)
    return torch.autograd.grad(model(x).sum(), x)[0].numpy()


@pytest.mark.parametrize("key", ["N2 nam-mono", "N3 mono", "N3L lip-mono", "NP paths+join", "N+ relu-pos"])
def test_monotone_by_construction(key):
    # random (untrained) weights: the guarantee must not depend on training
    for seed in range(3):
        torch.manual_seed(seed)
        model = NN.build(key, P, MONO, dict(NN.DEFAULTS, lip=0.3))
        x = _x(seed=seed)
        g = _grad(model, x)
        assert g[:, MONO].min() >= -1e-6, key
        # finite steps along every monotone coordinate, others fixed
        for j in np.flatnonzero(MONO):
            grid = torch.linspace(-0.5, 0.5, 41)
            A = x[:20].repeat_interleave(41, 0)
            A[:, j] = grid.repeat(20)
            with torch.no_grad():
                f = model(A).reshape(20, 41).numpy()
            assert np.diff(f, axis=1).min() >= -1e-5, (key, j)


def test_free_mlp_is_not_constrained():
    torch.manual_seed(0)
    g = _grad(NN.build("N0 mlp", P, MONO), _x())
    assert (g[:, MONO] < 0).any()


def test_relu_nonnegative_net_is_convex():
    # non-negative weights + ReLU only: convex in the inputs (the pitfall the mixed
    # activations of Runje & Shankaranarayana 2023 avoid)
    torch.manual_seed(1)
    model = NN.build("N+ relu-pos", P, np.ones(P, bool))
    a, b = _x(500, 1), _x(500, 2)
    with torch.no_grad():
        lhs = model(0.5 * a + 0.5 * b)
        rhs = 0.5 * model(a) + 0.5 * model(b)
    assert (lhs <= rhs + 1e-6).all()


def test_mixed_activation_net_can_be_concave_somewhere():
    torch.manual_seed(3)
    model = NN.build("N3 mono", P, np.ones(P, bool))
    a, b = _x(2000, 3), _x(2000, 4)
    with torch.no_grad():
        gap = model(0.5 * a + 0.5 * b) - 0.5 * model(a) - 0.5 * model(b)
    assert (gap > 1e-6).any() and (gap < -1e-6).any()   # neither convex nor concave


def test_lipschitz_bound():
    torch.manual_seed(2)
    lam = 0.3
    model = NN.build("N3L lip-mono", P, MONO, dict(NN.DEFAULTS, lip=lam))
    g = _grad(model, _x())
    g_inner = g - lam * MONO[None, :]           # gradient of g in f = g + lam * sum z_mono
    assert np.abs(g_inner).max() <= lam + 1e-5


def test_oriented_inputs():
    X = np.array([[0.9, 0.9, 0.9, np.nan]])
    Z, mono = NN.oriented_inputs(X, np.array([1, -1, 0, 1]))
    assert np.allclose(Z, [[0.4, -0.4, 0.4, 0.0]]) and list(mono) == [True, True, False, True]


def test_training_end_to_end_and_ct2_floor():
    from ctml.data.synthetic import SimConfig, Simulator
    sim = Simulator(SimConfig(n_stocks=150, dgp="additive", snr=0.05, seed=4))
    X, y, m, t = sim.panel(14)
    tr, te = t < 10, t >= 10
    preds, info = NN.fit_predict_nn(X[tr], y[tr], t[tr], X[te], sim.s, sim.themes, cfg=FAST)
    assert set(NN.KEYS) <= set(preds)
    assert all(np.isfinite(v).all() for v in preds.values())
    Z, mono = NN.oriented_inputs(X[te], sim.s)
    for key in ("N3 mono", "N2 nam-mono", "N3L lip-mono", "NP paths+join"):
        ens, mm = info["models"][key]
        aud = NN.audit_monotone_nn(ens, Z, mm, n_grid=11, n_rows=20)
        assert max(a["worst_step_rel"] for a in aud) < 1e-5, key
    # CT2 inside the loss: the forecast never falls below the floor
    Ztr, mono = NN.oriented_inputs(X[tr], sim.s)
    floor = np.full(tr.sum(), np.quantile(y[tr], 0.6))
    ens = NN.NetEnsemble("N0 mlp", FAST).fit(Ztr, y[tr], t[tr], mono, floor=floor)
    f = ens.predict(Z, floor=np.full(len(Z), floor[0]))
    assert f.min() >= floor[0] - 1e-9


def test_chunked_validation_matches_and_inputs_untouched():
    # the early-stopping loss is computed in chunks (memory on the WRDS panel); the
    # result must not depend on the chunk size, and the caller's array must not change
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (600, P)).astype(np.float32)
    X[0, 0] = np.nan
    X0 = X.copy()
    Z, mono = NN.oriented_inputs(X, np.array([1, -1, 1, 0, 1, 0]))
    assert Z.dtype == np.float32 and np.array_equal(np.isnan(X), np.isnan(X0)) and np.allclose(np.nan_to_num(X), np.nan_to_num(X0))
    y = Z[:, 0] - Z[:, 1] + rng.normal(0, 1, 600)
    t = np.repeat(np.arange(12), 50)
    h1 = NN.train("N2 nam-mono", Z, y, t, mono, dict(FAST, val_chunk=7), seed=1)[3]["val_mse"]
    h2 = NN.train("N2 nam-mono", Z, y, t, mono, dict(FAST, val_chunk=10_000), seed=1)[3]["val_mse"]
    assert np.allclose(h1, h2, rtol=1e-5)
