import numpy as np
import pandas as pd

from ctml import evaluation as E


def test_ct_sharpe_closed_form():
    # CT (2008): s1^2 = (s0^2 + R^2)/(1 - R^2); R^2 = 0 leaves s0 unchanged
    assert np.isclose(E.ct_sharpe(0.12, 0.0), 0.12)
    assert np.isclose(E.ct_sharpe(0.12, 0.005) ** 2, (0.12 ** 2 + 0.005) / 0.995)
    # proportional return gain R^2 (1 + s0^2) / ((1 - R^2) s0^2)
    assert np.isclose(E.ct_return_gain(0.1, 0.01), 0.01 * 1.01 / (0.99 * 0.01))


def test_ct_sharpe_matches_simulation():
    # simulate the CT economy: r = mu + x + e, timer holds (mu + x)
    rng = np.random.default_rng(0)
    n, mu, r2 = 400_000, 0.1, 0.02
    x = rng.normal(0, np.sqrt(r2), n)
    e = rng.normal(0, np.sqrt(1 - r2), n)
    r = mu + x + e
    sr_timer = np.mean((mu + x) * r) / np.std((mu + x) * r)
    # CT's formula is for the conditional mean-variance investor; the managed
    # portfolio's unconditional Sharpe ratio is close for small R^2
    assert abs(sr_timer - E.ct_sharpe(mu, r2)) < 0.02


def test_r2_oos_and_clark_west():
    rng = np.random.default_rng(1)
    y = rng.normal(size=5000)
    assert np.isclose(E.r2_oos(y, np.zeros_like(y), np.zeros_like(y)), 0.0)
    f = 0.3 * y + rng.normal(0, 0.5, 5000)
    assert E.r2_oos(y, f, np.zeros_like(y)) > 0
    _, t = E.clark_west(y, np.zeros_like(y), f)
    assert t > 3


def test_sharpe_diff_symmetry():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.01, 0.05, 600), rng.normal(0.005, 0.05, 600)
    d1, t1 = E.sharpe_diff(a, b)
    d2, t2 = E.sharpe_diff(b, a)
    assert np.isclose(d1, -d2) and np.isclose(t1, -t2)


def test_ladder_end_to_end_small():
    from ctml import ladder as LD
    from ctml.data.synthetic import SimConfig, Simulator
    sim = Simulator(SimConfig(n_stocks=200, dgp="hedge", snr=0.05, seed=3))
    X, y, m, t = sim.panel(30)
    tr, te = t < 24, t >= 24
    small = dict(LD.LGB_BASE, n_estimators=40, min_child_samples=100, n_jobs=1)
    xs = dict(LD.XGB_BASE, n_estimators=40, min_child_weight=100, n_jobs=1)
    preds, info = LD.fit_predict(X[tr], y[tr], t[tr], X[te], sim.s, sim.themes, lgb_base=small, xgb_base=xs)
    assert set(LD.ALL_RUNGS) <= set(preds)
    post, diag = LD.postprocess(preds, X[te], t[te], sim.s, record_terms_y=y[te])
    preds.update(post)
    df = pd.DataFrame({"month": t[te], "y": y[te], "m": m[te], **preds})
    ev = LD.evaluate_xs(df, list(preds), truth="m")
    assert ev["R2_truth"].notna().all()
    # the monotone rungs must be exactly monotone
    from ctml.models.trees import audit_monotone
    for r in ("R5 mono", "R4 additive+mono", "X5 xgb-mono"):
        a = audit_monotone(info["models"][r], X[te][:20], sim.s)
        assert np.nanmax(a["worst"]) < 1e-10, r


def test_sign_sources():
    from ctml.data.wrds_jkp import sign_vector
    S = pd.DataFrame({"jkp": [1, -1, 1, -1], "insample": [1, 1, 1, -1], "pub_year": [1980, 2005, np.nan, 1995],
                      "significance": [1, 1, 0, 1], "controls": [2, 0, 2, np.nan]}, index=list("abcd"))
    assert list(sign_vector(S, "jkp", "1990-01-31")) == [1, -1, 1, -1]
    assert list(sign_vector(S, "pubdate", "1990-01-31")) == [1, 0, 0, 0]      # undated -> 2021
    assert list(sign_vector(S, "reliable", "1990-01-31")) == [1, 0, 0, -1]    # significant and data agree
