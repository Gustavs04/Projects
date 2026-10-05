"""Experiment 7 - the thesis setting: CT on the equity premium with many predictors.

Needs the Goyal-Welch predictor file (e.g. PredictorData2023.xlsx, sheet
"Monthly", from Amit Goyal's website) in data/raw/. That host was not reachable
from the environment that built this repository, so the script was tested on a
synthetic file with the same columns (`--synthetic`); never quote those numbers.

Predictors (Welch and Goyal 2008 definitions) and theory signs as used by
Campbell and Thompson (2008) and Rapach, Strauss and Zhou (2010) - check against
CT's Table 1 before relying on them:
  dp, dy, ep (+), de (0), svar (+), bm (+), ntis (-), tbl (-), lty (-), ltr (+),
  tms (+), dfy (+), dfr (+), infl (-, lagged one extra month)
Target: monthly equity premium (CRSP value-weighted return incl. dividends minus
the T-bill rate). Out of sample from 1957 (expanding window, monthly re-estimation
for the linear models, annual refits for the trees).

Models: per-predictor CT regressions (raw / CT1 / CT1+CT2) and their equal-weight
combination; kitchen-sink OLS; multivariate least squares with *partial* sign
restrictions (the literal multivariate CT1, which the thesis found hard to
interpret); LightGBM/XGBoost free and monotone, each with and without CT2.
"""
from __future__ import annotations

import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from ctml import evaluation as E
from ctml.config import RAW, TAB, ensure_dirs
from ctml.data import public_jkp as J
from ctml.models import linear as LIN
from ctml.models import trees as TR

warnings.filterwarnings("ignore")
ensure_dirs()
ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--oos-start", default="1957-01-31")
args = ap.parse_args()

SIGNS = dict(dp=1, dy=1, ep=1, de=0, svar=1, bm=1, ntis=-1, tbl=-1, lty=-1, ltr=1, tms=1, dfy=1, dfr=1, infl=-1)


def synthetic_goyal_welch(n=1200, seed=0):
    """Random-walk-ish macro series with the Goyal-Welch column names; the premium
    loads weakly on dp and tms. Only for testing the code path."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"yyyymm": pd.period_range("1926-01", periods=n, freq="M").strftime("%Y%m").astype(int)})
    ar = lambda phi, s: pd.Series(r.normal(0, s, n)).ewm(alpha=1 - phi).mean().to_numpy()
    d["Index"] = 10 * np.exp(np.cumsum(r.normal(0.005, 0.045, n)))
    d["D12"] = d["Index"] * np.exp(-3.4 + ar(0.99, 0.05))
    d["E12"] = d["Index"] * np.exp(-2.8 + ar(0.98, 0.06))
    d["b/m"] = 0.6 + ar(0.99, 0.02)
    d["tbl"] = np.clip(0.04 + ar(0.99, 0.003), 0, None)
    d["lty"] = d["tbl"] + 0.015 + ar(0.97, 0.002)
    d["AAA"] = d["lty"] + 0.005
    d["BAA"] = d["AAA"] + 0.01 + ar(0.97, 0.001)
    d["ntis"] = ar(0.98, 0.003)
    d["Rfree"] = d["tbl"] / 12
    d["infl"] = 0.003 + ar(0.6, 0.004)
    d["ltr"] = 0.005 + r.normal(0, 0.02, n)
    d["corpr"] = d["ltr"] + r.normal(0, 0.005, n)
    d["svar"] = np.abs(r.normal(0.002, 0.002, n))
    dp = np.log(d["D12"]) - np.log(d["Index"])
    prem = 0.004 + 0.02 * (dp - dp.mean()) + 0.2 * (d["lty"] - d["tbl"] - 0.015) + r.normal(0, 0.045, n)
    d["CRSP_SPvw"] = np.r_[prem[1:], 0] + d["Rfree"]                # return realised next month
    return d


raw = synthetic_goyal_welch() if args.synthetic else J.welch_goyal()
if raw is None:
    raise SystemExit("Put the Goyal-Welch file (PredictorData20xx.xlsx) in data/raw/ or run with --synthetic")
if "date" not in raw:
    raw["date"] = pd.to_datetime(raw["yyyymm"].astype(int).astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
d = raw.set_index("date").sort_index()
num = lambda c: pd.to_numeric(d[c], errors="coerce")
X = pd.DataFrame(index=d.index)
X["dp"] = np.log(num("D12")) - np.log(num("Index"))
X["dy"] = np.log(num("D12")) - np.log(num("Index").shift(1))
X["ep"] = np.log(num("E12")) - np.log(num("Index"))
X["de"] = np.log(num("D12")) - np.log(num("E12"))
X["svar"] = num("svar")
X["bm"] = num("b/m")
X["ntis"] = num("ntis")
X["tbl"] = num("tbl")
X["lty"] = num("lty")
X["ltr"] = num("ltr")
X["tms"] = num("lty") - num("tbl")
X["dfy"] = num("BAA") - num("AAA")
X["dfr"] = num("corpr") - num("ltr")
X["infl"] = num("infl").shift(1)                                  # released with a lag
eq = num("CRSP_SPvw") - num("Rfree")
y = eq.shift(-1)                                                  # premium of month t+1
df = pd.concat([X, y.rename("y")], axis=1).dropna()
names = list(SIGNS)
s = np.array([SIGNS[k] for k in names])
oos = df.index[df.index >= args.oos_start]
print(f"{len(df)} months {df.index.min():%Y-%m}..{df.index.max():%Y-%m}; OOS {len(oos)} months")

P = {k: [] for k in ["HA"] + [f"CT {k} {v}" for k in ("raw", "ct1", "ct1+ct2") for v in ("comb",)]
     + ["kitchen sink", "kitchen sink +ct2", "sign-LS", "sign-LS +ct2"]}
uni = {f"{n} {v}": [] for n in names for v in ("raw", "ct1", "ct1+ct2")}
trees = {k: [] for k in ["LGB free", "LGB mono", "XGB free", "XGB mono"]}
models_cache = {}
LG = dict(n_estimators=300, learning_rate=0.02, num_leaves=4, min_child_samples=60, verbose=-1, n_jobs=1,
          deterministic=True, force_row_wise=True, random_state=0)
XG = dict(n_estimators=300, learning_rate=0.02, max_depth=2, min_child_weight=60, n_jobs=1, random_state=0,
          tree_method="hist")
for t in oos:
    tr = df[df.index < t]
    xt = df.loc[[t], names].to_numpy()
    yt = tr["y"].to_numpy()
    P["HA"].append(yt.mean())
    fc = {"raw": [], "ct1": [], "ct1+ct2": []}
    for j, n in enumerate(names):
        x = tr[n].to_numpy()
        b = np.cov(x, yt)[0, 1] / np.var(x, ddof=1)
        a = yt.mean() - b * x.mean()
        f_raw = a + b * xt[0, j]
        b1 = b if (s[j] == 0 or np.sign(b) == s[j]) else 0.0
        f1 = (yt.mean() - b1 * x.mean()) + b1 * xt[0, j]
        for v, f in (("raw", f_raw), ("ct1", f1), ("ct1+ct2", max(f1, 0.0))):
            uni[f"{n} {v}"].append(f)
            fc[v].append(f)
    for v in fc:
        P[f"CT {v} comb"].append(np.mean(fc[v]))
    Z = tr[names].to_numpy()
    mu, sd = Z.mean(0), Z.std(0)
    Zs, xs = (Z - mu) / sd, (xt - mu) / sd
    A = np.column_stack([np.ones(len(Zs)), Zs])
    beta = np.linalg.lstsq(A, yt, rcond=None)[0]
    f_ks = float(np.r_[1, xs[0]] @ beta)
    P["kitchen sink"].append(f_ks)
    P["kitchen sink +ct2"].append(max(f_ks, 0.0))
    yc = yt - yt.mean()
    G, h = Zs.T @ Zs, Zs.T @ yc
    bs = LIN.sign_ls(Zs, yc, s, center=0.0, moments_=(G, h, None, None))
    f_s = yt.mean() + float(xs[0] @ bs)
    P["sign-LS"].append(f_s)
    P["sign-LS +ct2"].append(max(f_s, 0.0))
    if t.month == 1 or not models_cache:                         # annual refits for the trees
        Xtr, ytr = tr[names].to_numpy(), yt
        models_cache = {
            "LGB free": lgb.LGBMRegressor(**TR.lgbm_params("free", s, LG)).fit(Xtr, ytr),
            "LGB mono": lgb.LGBMRegressor(**TR.lgbm_params("mono", s, LG, "basic")).fit(Xtr, ytr),
            "XGB free": xgb.XGBRegressor(**TR.xgb_params("free", s, XG)).fit(Xtr, ytr),
            "XGB mono": xgb.XGBRegressor(**TR.xgb_params("mono", s, XG)).fit(Xtr, ytr)}
    for k, mdl in models_cache.items():
        trees[k].append(float(mdl.predict(xt)[0]))

R = pd.DataFrame({**P, **{k: v for k, v in trees.items()}, **{k + " +ct2": np.maximum(v, 0) for k, v in trees.items()}},
                 index=oos)
U = pd.DataFrame(uni, index=oos)
yo = df.loc[oos, "y"]
rows = []
for c in list(R.columns) + list(U.columns):
    f = (R[c] if c in R else U[c]).to_numpy()
    cw, cwt = E.clark_west(yo.to_numpy(), R["HA"].to_numpy(), f)
    var = yo.rolling(60, min_periods=24).var().shift(1).fillna(yo.var()).to_numpy()
    ce_m, _ = E.ce_gain(yo.to_numpy(), f, var)
    ce_b, _ = E.ce_gain(yo.to_numpy(), R["HA"].to_numpy(), var)
    rows.append(dict(model=c, R2_oos_pct=100 * E.r2_oos(yo, f, R["HA"]), CW_t=cwt,
                     CE_gain_pct_per_year=100 * (ce_m - ce_b)))
T = pd.DataFrame(rows).set_index("model")
out = TAB / ("timeseries_ct_synthetic.csv" if args.synthetic else "timeseries_ct_welch_goyal.csv")
T.to_csv(out)
with pd.option_context("display.width", 200):
    print(T.loc[[c for c in R.columns]].round(3).to_string())
print("per-predictor results ->", out)
