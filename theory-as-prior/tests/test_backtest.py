import numpy as np
import pandas as pd

from theoryprior import backtest as B


def toy(T=420, N=15, seed=0, mean=0.25):
    r = np.random.default_rng(seed)
    idx = pd.date_range("1980-01-31", periods=T, freq="ME")
    f = r.normal(size=(T, 2))
    F = mean + f @ r.normal(size=(2, N)) + 2 * r.normal(size=(T, N))
    F = pd.DataFrame(F, index=idx, columns=[f"p{i}" for i in range(N)])
    doc = pd.DataFrame({"Year": 1985 + np.arange(N), "SampleStartYear": 1980, "SampleEndYear": 1984 + np.arange(N),
                        "group": np.arange(N) % 3}, index=F.columns)
    return F, doc


def test_no_look_ahead():
    """Changing the future must not change a single return before the change, except through the holding-period returns."""
    F, doc = toy()
    a = B.run(F, doc, window=120, start=1995)
    G = F.copy()
    G.loc["2005":] = np.random.default_rng(9).normal(size=G.loc["2005":].shape) * 7
    b = B.run(G, doc, window=120, start=1995)
    pd.testing.assert_frame_equal(a["ret"].loc[:"2004"], b["ret"].loc[:"2004"])
    # weights in January 2005 use data to December 2004 only
    c = [k for k in a["info"].columns if k.startswith(("gross", "c_", "s2_"))]
    pd.testing.assert_series_equal(a["info"].loc["2005-01-31", c], b["info"].loc["2005-01-31", c])


def test_real_time_universe():
    F, doc = toy()
    a = B.run(F, doc, window=120, start=1995, methods=["T", "R"])
    for d, n in a["info"]["n"].items():
        assert n == (doc["Year"] < d.year).sum()


def test_theory_portfolio_by_hand():
    F, doc = toy()
    a = B.run(F, doc, window=120, start=1995, methods=["T", "R"])
    d = pd.Timestamp("2000-01-31")
    cols = doc.index[doc.Year < 2000]
    w = F.loc["1990-01":"1999-12", cols]
    assert len(w) == 120
    x = (w / w.std(ddof=0)).sum(axis=1)
    r = (F.loc["2000", cols] / w.std(ddof=0)).sum(axis=1) / x.std(ddof=0) * B.VOL
    a = B.run(F, doc, window=120, start=1995, methods=["T", "R"], cov="sample")
    assert np.allclose(a["ret"].loc["2000", "T"], r)


def test_placebo_with_true_signs_equals_anchored():
    F, doc = toy()
    a = B.run(F, doc, window=120, start=1995, methods=["R", "A"], keep_moments=True)
    p, _ = B.placebo(a["store"], B=3, frac=1.1)
    assert np.allclose(p[:, 0], a["ret"]["A"], atol=1e-3)


def test_sign_flip_invariance():
    """Ridge does not know the published side: flipping a column leaves it unchanged. The anchored one does know."""
    F, doc = toy()
    G = F.copy(); G["p0"] *= -1
    a, b = (B.run(x, doc, window=120, start=1995, methods=["R", "M", "A"])["ret"] for x in (F, G))
    assert np.allclose(a["R"], b["R"]) and np.allclose(a["M"], b["M"]) and not np.allclose(a["A"], b["A"])
