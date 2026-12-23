"""Checks asked for by a critical reader: costs and leverage, how independent the three data sets are, pooled evidence on
short windows, power of the main test, comparison with the best alternative instead of ridge only, calibration."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from theoryprior import backtest as B, data as D, estimators as E, inference as I

OUT = ROOT / "outputs" / "tables"
P, doc = D.load_cz(); K, kmkt = D.load_kns(); L, meta = D.load_jkp_world()
SETS = {"D1": (P, doc), "D2": (K * 100, D.kns_doc(K.columns)), "D3": (L, meta)}


def lasso(mu, S, g, l1, w=None, it=2000):
    """min 0.5 w'(S + gI)w - mu'w + l1 sum|w| by coordinate descent."""
    A = S + g * np.eye(len(mu)); w = np.zeros(len(mu)) if w is None else w.copy(); r = mu - A @ w
    for _ in range(it):
        m = 0
        for j in range(len(mu)):
            z = r[j] + A[j, j] * w[j]
            n = np.sign(z) * max(abs(z) - l1, 0) / A[j, j]
            if n != w[j]:
                r -= A[:, j] * (n - w[j]); m = max(m, abs(n - w[j])); w[j] = n
        if m < 1e-7:
            break
    return w


def gross(v, st):
    return np.abs(v / st["s"]).sum() / np.sqrt(v @ st["S"] @ v) * B.VOL


# ---------------------------------------------------------------- 1. leverage: is R+ better after costs because of signs?
rows = []
for k, (F, d) in SETS.items():
    r = B.run(F, d, methods=["T", "R", "R+", "A"], keep_moments=True)
    ret = {"R": [], "R+": [], "R, same leverage as R+": []}; lev = {m: [] for m in ret}
    for st in r["store"]:
        g = E.eb_fit(st["mu"], st["S"], st["T"])["g"]
        a, b = E.ridge(st["mu"], st["S"], g), E.nonneg(st["mu"], st["S"], g)
        target = gross(b, st)
        lo, hi, w = 0.0, np.abs(st["mu"]).max(), a
        if gross(a, st) > target:
            for _ in range(22):
                mid = (lo + hi) / 2
                w = lasso(st["mu"], st["S"], g, mid, w)
                if np.abs(w).sum() == 0 or gross(w, st) < target:
                    hi = mid
                else:
                    lo = mid
            w = lasso(st["mu"], st["S"], g, lo)
        for m, v in (("R", a), ("R+", b), ("R, same leverage as R+", w)):
            ret[m] += list(st["fut"] @ (v / st["s"]) / np.sqrt(v @ st["S"] @ v) * B.VOL)
            lev[m] += [gross(v, st)] * len(st["dates"])
    base = np.array(ret["R+"]) ; lb = np.array(lev["R+"])
    for m in ret:
        x, l = np.array(ret[m]), np.array(lev[m])
        q = dict(data=k, model=m, gross=l.mean(), **{f"SR at {c} bp": I.sharpe(x - c / 100 * l) for c in (0, 5, 10, 20, 30)})
        if m != "R+":
            q["t against R+ at 0 bp"] = I.sharpe_diff(x, base)[2]; q["t against R+ at 20 bp"] = I.sharpe_diff(x - .2 * l, base - .2 * lb)[2]
        rows.append(q)
X = pd.DataFrame(rows); X.to_csv(OUT / "leverage_costs.csv", index=False); print(X.round(2).to_string(), flush=True)

# ---------------------------------------------------------------- 2. how independent are the data sets?
R = {k: pd.read_parquet(OUT / f"returns_{k}.parquet") for k in SETS}
rows = [dict(model=m, pair=f"{a}-{b}", corr=R[a][m].corr(R[b][m])) for m in ("T", "R", "A") for a, b in (("D1", "D2"), ("D1", "D3"), ("D2", "D3"))]
X = pd.DataFrame(rows).pivot(index="model", columns="pair", values="corr"); X.to_csv(OUT / "independence.csv"); print(X.round(2).to_string(), flush=True)

# ---------------------------------------------------------------- 3. pooled evidence over the data sets by window


def influence(a, b):
    def f(x):
        m, v = x.mean(), x.var(); g = np.array([(v + m * m) / v ** 1.5, -m / (2 * v ** 1.5)])
        return (np.column_stack([x, x * x]) - [m, v + m * m]) @ g
    return pd.Series(np.sqrt(12) * (f(a.to_numpy()) - f(b.to_numpy())), index=a.index)


rows = []
for w in (36, 48, 60, 84, 120, 180, 240):
    rr = {k: B.run(F, d, window=w, methods=["M", "R", "A"])["ret"] for k, (F, d) in SETS.items()}
    for a, b in (("A", "R"), ("A", "M"), ("R", "M")):
        diff = {k: I.sharpe(x[a]) - I.sharpe(x[b]) for k, x in rr.items()}
        inf = pd.DataFrame({k: influence(x[a], x[b]) * (432 / len(x)) for k, x in rr.items()}).reindex(rr["D1"].index).fillna(0).mean(axis=1)
        se = np.sqrt(I.hac(inf.to_numpy()[:, None])[0, 0] / len(inf))
        m = np.mean(list(diff.values()))
        rows.append(dict(window=w, pair=f"{a}-{b}", **diff, mean=m, se=se, t=m / se, p=I.two_sided(m / se)))
X = pd.DataFrame(rows); X.to_csv(OUT / "pooled_short_windows.csv", index=False); print(X.round(3).to_string(), flush=True)

# ---------------------------------------------------------------- 4. calibration of planned against realised volatility, by run
rows = []
for run in ("first_run", "second_run", "."):
    for k in SETS:
        x = pd.read_parquet(OUT / run / f"returns_{k}.parquet")
        rows.append(dict(run={"first_run": "sample covariance", "second_run": "analytical shrinkage", ".": "cross-validated"}[run], data=k,
                         **{m: np.sqrt(12) * x[m].std() for m in ("T", "M", "M+", "R", "R+", "A")}))
X = pd.DataFrame(rows); X.to_csv(OUT / "calibration.csv", index=False); print(X.round(1).to_string(), flush=True)

# ---------------------------------------------------------------- 5. do predictors earn less right after publication than later?
rows = []
for y in range(1990, 2026):
    w = P.loc[f"{y - 20}-01":f"{y - 1}-12"]
    ok = w.notna().all() & (doc["Year"] < y)
    for c in ok[ok].index:
        rows.append((y, y - doc.loc[c, "Year"], np.sqrt(12) * (P.loc[str(y), c] / w[c].std(ddof=0)).mean(), np.sqrt(12) * w[c].mean() / w[c].std(ddof=0)))
X = pd.DataFrame(rows, columns=["year", "age", "next year", "window"])
X["years since publication"] = pd.cut(X["age"], [0, 5, 10, 15, 60], labels=["1-5", "6-10", "11-15", "over 15"])
G = X.groupby("years since publication", observed=True)[["next year", "window"]].mean(); G["n"] = X.groupby("years since publication", observed=True).size()
G.to_csv(OUT / "age_since_publication.csv"); print(G.round(2).to_string())
a, b = X[X.age <= 5].groupby("year")["next year"].mean(), X[X.age > 10].groupby("year")["next year"].mean()
d = (a - b).dropna(); print("same year, up to 5 against over 10 years: %.3f, t = %.2f" % (d.mean(), d.mean() / d.std() * np.sqrt(len(d))))
