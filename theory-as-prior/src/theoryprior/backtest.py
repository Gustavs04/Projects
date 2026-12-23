"""Real-time backtest: re-estimate every January on a rolling window, hold for the next twelve months.

At the start of year y a predictor is used only if (a) it was published before y and (b) it has a complete return
history in the estimation window. Nothing dated y or later enters the estimation. Each portfolio is scaled to 10%
annual volatility as measured in the estimation window, so estimators differ in direction and not in leverage timing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import estimators as E

VOL = 10 / np.sqrt(12)                    # monthly target volatility in percent
MAIN = ["T", "M", "M+", "R", "R+", "A", "A-H", "A-D"]


def decay_ratio(F, doc, y, min_post=36, min_n=5):
    """Average post-publication mean over average in-sample mean, from data before year y only."""
    a, b = [], []
    yr = F.index.year
    for c in F.columns:
        d = doc.loc[c]
        if not d["Year"] < y:
            continue
        post = F.loc[(yr > d["Year"]) & (yr < y), c].dropna()
        ins = F.loc[(yr >= d["SampleStartYear"]) & (yr <= d["SampleEndYear"]) & (yr < y), c].dropna()
        if len(post) >= min_post and len(ins) >= 60:
            a.append(post.mean() * len(post)); b.append(ins.mean() * len(post))
    if len(a) < min_n or sum(b) <= 0:
        return 1.0
    return float(np.clip(sum(a) / sum(b), 0, 1))


def weights(X, names, methods, groups=None, disc=None, tuning="eb", w0=None, cov="cv", extra=None):
    """Weights on unit-volatility factors for every requested estimator. X is the T x N window, already scaled.
    cov: "cv" cross-validated eigenvalues (default), "sample", "nls" (Ledoit-Wolf 2020) or "kns"."""
    T, N = X.shape
    mu, S = E.moments(X)
    if cov == "cv":
        S = E.cv_covariance(X)
    if cov == "nls":
        S = E.nonlinear_shrinkage(X)
    if cov == "kns":                      # Wishart shrinkage used by Kozak, Nagel and Santosh
        a = N / (N + T)
        S = a * np.trace(S) / N * np.eye(N) + (1 - a) * S
    one = np.ones(N) if w0 is None else w0
    W, H = {}, {}
    if tuning == "eb":
        hr = E.eb_fit(mu, S, T)
        gr = hr["g"]
        H["R"] = hr
    else:
        gr, _ = E.cv_penalty(X)
        M2 = S + np.outer(mu, mu)
    for m in methods:
        if m == "T":
            W[m] = one.copy()
        elif m == "M":
            W[m] = E.markowitz(mu, S)
        elif m == "M+":
            W[m] = E.nonneg(mu, S)
        elif m == "R":
            W[m] = E.ridge(mu, S, gr) if tuning == "eb" else np.linalg.solve(M2 + gr * np.eye(N), mu)
        elif m == "R+":
            W[m] = E.nonneg(mu, S, gr) if tuning == "eb" else E.nonneg(mu, M2, E.cv_penalty(X, constrained=True)[0])
        elif m == "A":
            if tuning == "eb":
                W[m], H[m] = E.anchored_eb(mu, S, T, one)
            else:
                g, _ = E.cv_penalty(X, one)
                W[m], c = E.augmented(mu, M2, g, one)
                H[m] = dict(c=c, g=g)
        elif m == "A-H":
            lab = pd.Series([groups[n] for n in names])
            Z = pd.get_dummies(lab).to_numpy(float)
            W[m], H[m] = E.hierarchical_eb(mu, S, T, Z)
        elif m == "A-D":
            W[m], H[m] = E.anchored_eb(disc, S, T, one)
        elif m.startswith("eta"):          # "eta0", "eta1", "eta3", or "eta*": strength chosen by marginal likelihood
            if m == "eta*":
                c = [E.link_eb(mu, S, T, e) for e in (0, 0.5, 1, 1.5, 2, 2.5, 3)]
                W[m], H[m] = min(c, key=lambda x: x[1]["nll"])
            else:
                W[m], H[m] = E.link_eb(mu, S, T, float(m[3:]))
        elif m.startswith("anchor:"):      # any other anchor, supplied as a vector
            W[m], H[m] = E.anchored_eb(mu, S, T, extra[m]) if np.abs(extra[m]).sum() > 0 else (W["R"], H["R"])
        elif m == "R-D":
            h = E.eb_fit(disc, S, T)
            W[m], H[m] = E.ridge(disc, S, h["g"]), h
    return W, H, mu, S


def run(F, doc, window=240, start=1990, end=None, methods=MAIN, universe="published", tuning="eb", every=12,
        group_col="group", mkt=None, cov="cv", min_n=5, keep_moments=False, exclude=(), anchors=None):
    """Returns dict(ret, info, weights). F: monthly returns in percent, long the published side; doc indexed by name."""
    F = F.drop(columns=list(exclude))
    end = F.index.year.max() if end is None else end
    idx = F.index
    ret, info, store = {m: [] for m in methods}, [], []
    prev = {}
    dates = []
    p0s = [i for i in range(len(idx)) if start <= idx[i].year <= end and (idx[i].month - 1) % every == 0]
    dcache = {}
    for p in p0s:
        if p < window:
            continue
        y = idx[p].year
        win = F.iloc[p - window:p]
        ok = win.notna().all() & (win.std() > 0)
        if universe == "published":
            ok &= (doc["Year"].reindex(F.columns) < y)
        cols = list(F.columns[ok])
        if len(cols) < min_n:
            continue
        W0 = win[cols].to_numpy()
        hold = F.iloc[p:p + every][cols]
        hold = hold[hold.index.year <= end]
        fut = hold.to_numpy()
        if mkt is not None:               # hedge the market with betas from the window
            mw, mh = mkt.reindex(win.index).to_numpy(), mkt.reindex(hold.index).to_numpy()
            b = np.linalg.lstsq(np.column_stack([np.ones(window), mw]), W0, rcond=None)[0][1]
            W0, fut = W0 - np.outer(mw, b), fut - np.outer(mh, b)
        s = W0.std(0)
        X = W0 / s
        disc = None
        if any(m in methods for m in ("A-D", "R-D")):
            if y not in dcache:
                dcache[y] = decay_ratio(F, doc, y)
            dl = dcache[y]
            pre = win.index.year.to_numpy()[:, None] <= doc.loc[cols, "Year"].to_numpy()[None, :]
            disc = np.where(pre, dl * X, X).mean(0)
        extra = None
        if anchors:                       # functions of (data before the window, names, year) -> anchor vector
            extra = {f"anchor:{k}": f(F.iloc[:p - window][cols], cols, y) for k, f in anchors.items()}
        w, H, mu, S = weights(X, cols, methods, doc[group_col] if group_col in doc else None, disc, tuning, cov=cov, extra=extra)
        miss = np.isnan(fut).sum()
        fut = np.nan_to_num(fut)
        row = dict(date=idx[p], n=len(cols), missing=int(miss), agree=float((mu > 0).mean()), mean_corr=float((S.sum() - np.trace(S)) / (len(cols) * (len(cols) - 1))))
        for m in methods:
            v = w[m]
            sd = np.sqrt(max(v @ S @ v, 1e-300))
            h = pd.Series(v / s * VOL / sd, index=cols)     # units of each long-short portfolio per unit of capital
            ret[m].append(fut @ h.to_numpy())
            q = prev.get(m)
            row[f"gross_{m}"] = h.abs().sum()
            row[f"turn_{m}"] = np.nan if q is None else h.sub(q, fill_value=0).abs().sum()
            row[f"neg_{m}"] = float((v < 0).mean())
            prev[m] = h
        for m, h in H.items():
            for k in ("c", "s2", "z", "trust", "g", "s2a", "eta"):
                if k in h:
                    row[f"{k}_{m}"] = h[k]
        if "A-D" in methods or "R-D" in methods:
            row["decay"] = dcache[y]
        if "R" in H:                      # share of the theory portfolio's squared Sharpe ratio that ridge has not learned
            d_, Q_ = np.linalg.eigh(S)
            a_ = Q_.T @ np.ones(len(cols))
            g_ = H["R"]["g"]
            row["unlearned"] = float((d_ * a_ ** 2 * (g_ / (d_ + g_)) ** 2).sum() / (d_ * a_ ** 2).sum())
        # alignment of theory with what the data say (shrunken), in the metric that matters for the gain
        if "R" in w:
            d, Q = np.linalg.eigh(S)
            g = H["R"]["g"] if "R" in H else 1.0
            q = np.maximum(d, 0) * (g / (np.maximum(d, 0) + g)) ** 2
            a, b = Q.T @ np.ones(len(cols)), Q.T @ w["R"]
            row["align"] = float((q * a * b).sum() / np.sqrt((q * a * a).sum() * (q * b * b).sum()))
        info.append(row)
        dates += list(hold.index)
        if keep_moments:
            store.append(dict(mu=mu, S=S, s=s, fut=fut, cols=cols, T=window, dates=hold.index))
    R = pd.DataFrame({m: np.concatenate(ret[m]) for m in methods}, index=pd.DatetimeIndex(dates))
    return dict(ret=R, info=pd.DataFrame(info).set_index("date"), store=store)


def placebo(store, B=1000, seed=0, frac=None):
    """Out-of-sample returns of the anchored portfolio when the anchor has random signs (one draw per predictor, kept for
    the whole sample). frac: share of correct signs; None draws each sign with probability one half."""
    rng = np.random.default_rng(seed)
    names = sorted({c for s in store for c in s["cols"]})
    pos = {c: i for i, c in enumerate(names)}
    if frac is None:
        G = rng.choice([-1.0, 1.0], size=(len(names), B))
    else:
        G = np.where(rng.random((len(names), B)) < frac, 1.0, -1.0)
    out = []
    for st in store:
        W0 = G[[pos[c] for c in st["cols"]]]
        out.append(_anchored_many(st["mu"], st["S"], st["T"], W0, st["s"], st["fut"]))
    return np.concatenate(out), G


def _anchored_many(mu, S, T, W0, s, fut):
    """Vectorised empirical-Bayes anchored fit for many anchors (columns of W0)."""
    d, Q = E._eig(S)
    m = Q.T @ mu
    A = Q.T @ W0
    X = d[:, None] * A
    B = W0.shape[1]

    def f(ls2):                                              # ls2: length-B vector or scalar
        v = d[:, None] / T + np.exp(np.atleast_1d(ls2))[None, :] * (d ** 2)[:, None]
        c = np.maximum((X * m[:, None] / v).sum(0) / (X * X / v).sum(0), 0)
        r = m[:, None] - c * X
        return 0.5 * (np.log(v).sum(0) + (r * r / v).sum(0)), c
    grid = np.linspace(np.log(1e-8), np.log(1e2), 61)
    L = np.array([f(np.full(B, g))[0] for g in grid])
    i = L.argmin(0)
    lo, hi = grid[np.maximum(i - 1, 0)], grid[np.minimum(i + 1, 60)]
    phi = (np.sqrt(5) - 1) / 2                                # golden-section search, all columns at once
    x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
    f1, f2 = f(x1)[0], f(x2)[0]
    for _ in range(22):
        left = f1 < f2
        hi = np.where(left, x2, hi); lo = np.where(left, lo, x1)
        x1n, x2n = hi - phi * (hi - lo), lo + phi * (hi - lo)
        f1, f2, x1, x2 = f(x1n)[0], f(x2n)[0], x1n, x2n
    x = (lo + hi) / 2
    _, c = f(x)
    g = 1 / (T * np.exp(x))
    U = Q @ ((m[:, None] - c * X) / (d[:, None] + g))
    W = c * W0 + U
    sd = np.sqrt((W * (S @ W)).sum(0))
    return fut @ (W / s[:, None] * VOL / sd)
