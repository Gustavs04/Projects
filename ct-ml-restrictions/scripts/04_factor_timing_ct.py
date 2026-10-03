"""Experiment 4 - Campbell-Thompson on the 153 JKP factors (public data).

Question: can anything beat each factor's historical average (HA) premium out of
sample, and do the CT restrictions help - univariately (CT exactly) and in
multivariate machine-learning models with many predictors?

Assets   153 US JKP factors, capped value-weighted, already signed so that theory
         says the premium is positive (so CT2, 'forecast premium >= 0', is the
         theory's own restriction for every factor).
Target   r_{j,t+1}; benchmark HA_{j,t} = expanding mean of r_j up to t (CT 2008).
Signals  (sign from the literature in brackets; 0 = no restriction)
         own 1-month return            (+)  factor momentum: Gupta-Kelly 2019
         own 12-month return           (+)  Ehsani-Linnainmaa 2022
         own return t-59..t-12         (0)
         own 36-month volatility       (0)  risk-return vs Moreira-Muir 2017: ambiguous
         theme 12-month return         (+)  momentum in themes / clusters
         post-publication dummy        (-)  McLean-Pontiff 2016
         post-original-sample dummy    (-)  McLean-Pontiff 2016
         market 12-month excess return (0)
         market 12-month volatility    (0)
         HA itself                     (0)
OOS      target months 1975-01 .. 2024-12, expanding window, refit every January.
Models   per-factor univariate CT regressions (raw / CT1 / CT1+CT2) combined
         equal-weight (Rapach-Strauss-Zhou 2010); pooled panel models on
         vol-scaled deviations from HA: OLS, sign-restricted LS, LightGBM free /
         monotone / additive / additive+monotone, XGBoost free / monotone; each
         also with CT2 (forecast truncated at 0).
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from ctml import evaluation as E
from ctml import plotting as P
from ctml.config import FIG, TAB, CACHE, ensure_dirs
from ctml.data import public_jkp as J
from ctml.models import linear as LIN
from ctml.models import trees as TR

warnings.filterwarnings("ignore")
ensure_dirs()
P.style()
ap = argparse.ArgumentParser()
ap.add_argument("--weighting", default="vw_cap", choices=["vw_cap", "ew", "vw"])
WEIGHTING = ap.parse_args().weighting
SFX = "" if WEIGHTING == "vw_cap" else f"_{WEIGHTING}"     # robustness runs get their own files
NJ = int(os.environ.get("CTML_NJOBS", "4"))
OOS_START, OOS_END = "1975-01-31", "2024-12-31"
MIN_HIST = 60

# --------------------------------------------------------------------- data
F = J.load_factors(WEIGHTING)
meta = J.factor_meta()
themes_ret = J.load_themes("vw_cap") if WEIGHTING == "vw_cap" else None
mkt = J.load_market()
dates = F.index
theme_of = meta["theme"].str.lower().str.replace(" ", "_").str.replace("-", "_")


def roll_sum(df, w, minp=None):
    return df.rolling(w, min_periods=minp or w).sum()


feat = {}
feat["ret_1"] = F
feat["ret_12"] = roll_sum(F, 12, 10)
feat["ret_60_12"] = roll_sum(F, 48, 36).shift(12)
feat["vol_36"] = F.rolling(36, min_periods=24).std()
if themes_ret is None:   # rebuild equal-weighted theme returns from the factors of this weighting
    themes_ret = pd.DataFrame({g: F[theme_of.index[theme_of == g]].mean(axis=1) for g in theme_of.unique()})
th12 = themes_ret.rolling(12, min_periods=10).sum()
feat["theme_12"] = pd.DataFrame({c: th12[theme_of[c]] if theme_of[c] in th12 else np.nan for c in F.columns})
pub = meta["pub_year"].fillna(2021)
send = meta["sample_end"]
yrs = pd.Series(dates.year, index=dates)
feat["post_pub"] = pd.DataFrame({c: (yrs > pub[c]).astype(float) for c in F.columns})
feat["post_sample"] = pd.DataFrame({c: (yrs > send[c]).astype(float) for c in F.columns})
mx = mkt["mkt_vw_exc"].reindex(dates)
m12 = mx.rolling(12, min_periods=10).sum()
mv12 = mx.rolling(12, min_periods=10).std()
feat["mkt_12"] = pd.DataFrame({c: m12 for c in F.columns})
feat["mktvol_12"] = pd.DataFrame({c: mv12 for c in F.columns})
HA = F.expanding(min_periods=MIN_HIST).mean()
feat["ha"] = HA
NAMES = list(feat)
SIGN = dict(ret_1=1, ret_12=1, ret_60_12=0, vol_36=0, theme_12=1, post_pub=-1, post_sample=-1,
            mkt_12=0, mktvol_12=0, ha=0)
s_vec = np.array([SIGN[k] for k in NAMES])

# long panel: features at t, target at t+1
target = F.shift(-1)
long = pd.concat({k: v.stack(future_stack=True) for k, v in feat.items()}, axis=1)
long["y"] = target.stack(future_stack=True)
long["ha_t"] = HA.stack(future_stack=True)
long["sig"] = F.rolling(60, min_periods=36).std().stack(future_stack=True)
long.index.names = ["date", "factor"]
long = long.reset_index()
long["tdate"] = long["date"] + pd.offsets.MonthEnd(1)           # month the target is realised
long = long.dropna(subset=["y", "ha_t", "sig", "ret_1"])
long = long.sort_values(["date", "factor"]).reset_index(drop=True)
print(f"panel: {len(long):,} factor-months, {long.factor.nunique()} factors, "
      f"{long.date.min():%Y-%m} .. {long.date.max():%Y-%m}")

# ------------------------------------------------- per-factor univariate CT
# expanding OLS r_{t+1} = a + b x_t, re-estimated every month from cumulative
# moments (CT 2008 re-estimate monthly); combine the K forecasts equally.
uni_preds = {"TS-CT raw": [], "TS-CT ct1": [], "TS-CT ct1+ct2": []}
uni_keys = [k for k in NAMES if k not in ("ha",)]
rows = []
for fac, g in long.groupby("factor", sort=False):
    g = g.sort_values("date")
    y = g["y"].to_numpy()
    out = {k: np.full(len(g), np.nan) for k in uni_preds}
    fc = np.zeros((len(g), len(uni_keys)))
    fc1 = np.zeros_like(fc)
    for k_i, k in enumerate(uni_keys):
        x = g[k].to_numpy()
        ok = ~(np.isnan(x) | np.isnan(y))
        # moments using observations whose target is known at forecast time:
        # at row i (forecast made at date_i) we can use pairs (x_s, y_s) with s < i
        cs = lambda v: np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])[:-1]
        n = cs(np.ones_like(y))
        sx, sy, sxx, sxy = cs(x), cs(y), cs(x * x), cs(x * y)
        with np.errstate(invalid="ignore", divide="ignore"):
            vx = sxx / n - (sx / n) ** 2
            b = (sxy / n - sx / n * sy / n) / vx
            b = np.where((n >= MIN_HIST) & (vx > 1e-14), b, 0.0)
            a = sy / n - b * sx / n
        xf = np.where(np.isnan(x), sx / np.maximum(n, 1), x)
        fc[:, k_i] = a + b * xf
        b1 = np.where((SIGN[k] != 0) & (np.sign(b) * SIGN[k] < 0), 0.0, b)
        a1 = sy / n - b1 * sx / n
        fc1[:, k_i] = a1 + b1 * xf
    out["TS-CT raw"] = fc.mean(1)
    out["TS-CT ct1"] = fc1.mean(1)
    out["TS-CT ct1+ct2"] = np.maximum(fc1, 0).mean(1)
    rows.append(pd.DataFrame({"date": g["date"].to_numpy(), "factor": fac, **out}))
UNI = pd.concat(rows)
long = long.merge(UNI, on=["date", "factor"], how="left")

# ------------------------------------------------------- pooled panel models
XCOLS = NAMES
long["d"] = (long["y"] - long["ha_t"]) / long["sig"]        # vol-scaled deviation from HA
oos = long[(long.tdate >= OOS_START) & (long.tdate <= OOS_END)].copy()
years = sorted(oos.tdate.dt.year.unique())
LGBP = dict(n_estimators=500, learning_rate=0.02, num_leaves=15, min_child_samples=500,
            verbose=-1, n_jobs=NJ, deterministic=True, force_row_wise=True, random_state=0)
XGBP = dict(n_estimators=500, learning_rate=0.02, max_depth=4, min_child_weight=500, n_jobs=NJ,
            random_state=0, tree_method="hist")
pooled = {k: np.full(len(oos), np.nan) for k in ["OLS", "sign-LS", "LGB free", "LGB mono", "LGB additive",
                                                  "LGB add+mono", "XGB free", "XGB mono"]}
best_iters = []
oos_pos = {i: k for k, i in enumerate(oos.index)}
ck = CACHE / f"factor_pooled{SFX}.parquet"
if ck.exists():
    PP = pd.read_parquet(ck)
    for k in pooled:
        pooled[k] = PP[k].to_numpy()
else:
    t0 = time.time()
    for yr in years:
        cut = pd.Timestamp(f"{yr}-01-01")
        tr = long[long.tdate < cut].dropna(subset=["d"])
        te_idx = oos.index[oos.tdate.dt.year == yr]
        te = oos.loc[te_idx]
        Xtr = tr[XCOLS].to_numpy(np.float64)
        Xte = te[XCOLS].to_numpy(np.float64)
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-12
        Ztr = np.nan_to_num((Xtr - mu) / sd)
        Zte = np.nan_to_num((Xte - mu) / sd)
        ytr = tr["d"].to_numpy()
        pos = [oos_pos[i] for i in te_idx]
        # linear
        G = Ztr.T @ Ztr
        h = Ztr.T @ ytr
        b_ols = np.linalg.solve(G + 1e-6 * np.eye(len(h)), h)
        b_sls = LIN.sign_ls(Ztr, ytr, s_vec, center=0.0, moments_=(G, h, None, None))
        pooled["OLS"][pos] = Zte @ b_ols
        pooled["sign-LS"][pos] = Zte @ b_sls
        # trees: early stopping on the last 20% of training months
        months = np.sort(tr.tdate.unique())
        vcut = months[int(0.8 * len(months))]
        fi, vi = (tr.tdate < vcut).to_numpy(), (tr.tdate >= vcut).to_numpy()
        for name, kind in [("LGB free", "free"), ("LGB mono", "mono"), ("LGB additive", "additive"),
                           ("LGB add+mono", "additive_mono")]:
            prm = TR.lgbm_params(kind, s_vec, LGBP, "basic")
            mdl = lgb.LGBMRegressor(**prm).fit(Ztr[fi], ytr[fi], eval_set=[(Ztr[vi], ytr[vi])],
                                              callbacks=[lgb.early_stopping(50, verbose=False)])
            pooled[name][pos] = mdl.predict(Zte)
            best_iters.append(dict(year=yr, model=name, best_iter=mdl.best_iteration_))
        for name, kind in [("XGB free", "free"), ("XGB mono", "mono")]:
            mdl = xgb.XGBRegressor(**TR.xgb_params(kind, s_vec, XGBP), early_stopping_rounds=50)
            mdl.fit(Ztr[fi], ytr[fi], eval_set=[(Ztr[vi], ytr[vi])], verbose=False)
            pooled[name][pos] = mdl.predict(Zte)
            best_iters.append(dict(year=yr, model=name, best_iter=mdl.best_iteration + 1))
        if yr % 10 == 0:
            print(f"  refit {yr}: train {len(tr):,}  test {len(te):,}  ({time.time() - t0:.0f}s)")
    pd.DataFrame(pooled, index=oos.index).to_parquet(ck)
    pd.DataFrame(best_iters).to_csv(TAB / f"factor_best_iters{SFX}.csv", index=False)

for k, v in pooled.items():
    oos[k] = oos["ha_t"] + oos["sig"] * v                    # back to return units
    oos[k + " +ct2"] = np.maximum(oos[k], 0.0)
    # look-ahead-free variant: the factor's sign (hence CT2) is only known after
    # the original paper is published; before that the forecast is left alone
    oos[k + " +ct2pub"] = np.where(oos["post_pub"] > 0, oos[k + " +ct2"], oos[k])
oos["TS-CT ct1+ct2pub"] = np.where(oos["post_pub"] > 0, oos["TS-CT ct1+ct2"], oos["TS-CT ct1"])
oos["HA"] = oos["ha_t"]
oos["zero"] = 0.0
MODELS = (["zero", "TS-CT raw", "TS-CT ct1", "TS-CT ct1+ct2", "TS-CT ct1+ct2pub"] + [k for k in pooled]
          + [k + " +ct2" for k in pooled] + [k + " +ct2pub" for k in pooled])
oos.to_parquet(CACHE / f"factor_oos{SFX}.parquet")


# ------------------------------------------------------------------ evaluate
def evaluate(df, label):
    res = []
    for mname in MODELS:
        f, y, b = df[mname].to_numpy(), df["y"].to_numpy(), df["HA"].to_numpy()
        r2 = E.r2_oos(y, f, b)
        # Clark-West on the cross-factor monthly average of adjusted differences
        adj = (y - b) ** 2 - ((y - f) ** 2 - (b - f) ** 2)
        cw_t = E.nw_t(pd.Series(adj).groupby(df["tdate"].to_numpy()).mean().to_numpy())
        # vol-scaled R2 (each factor weighted by 1/sigma^2)
        w = 1 / df["sig"].to_numpy() ** 2
        r2w = 1 - np.sum(w * (y - f) ** 2) / np.sum(w * (y - b) ** 2)
        per = df.assign(e1=(y - f) ** 2, e0=(y - b) ** 2).groupby("factor")[["e1", "e0"]].sum()
        share_pos = float(np.mean(1 - per.e1 / per.e0 > 0))
        # CT2 restriction test term: 2 r |f| 1(f<0) (G - D, Prop. 1); mean >= 0 if E_t r >= 0
        neg = f < 0
        gd = np.where(neg, 2 * y * np.abs(f), 0.0)
        gd_m = pd.Series(gd).groupby(df["tdate"].to_numpy()).mean()
        res.append(dict(sample=label, model=mname, R2_oos=r2, R2_oos_volw=r2w, CW_t=cw_t,
                        share_factors_R2pos=share_pos, share_neg_forecasts=float(neg.mean()),
                        ct2_test_mean=float(gd_m.mean() * 1e4), ct2_test_t=E.nw_t(gd_m.to_numpy())))
    return pd.DataFrame(res)


EV = pd.concat([evaluate(oos, "1975-2024"),
                evaluate(oos[oos.tdate.dt.year < 2000], "1975-1999"),
                evaluate(oos[oos.tdate.dt.year >= 2000], "2000-2024"),
                evaluate(oos[oos.post_pub > 0], "post-publication"),
                evaluate(oos[oos.post_pub == 0], "pre-publication")])
EV.to_csv(TAB / f"factor_ct_forecasts{SFX}.csv", index=False)
with pd.option_context("display.width", 200):
    print(EV[EV["sample"] == "1975-2024"].set_index("model").round(4).to_string())


# ------------------------------------------------- economic value (CT Sec. 4)
# per factor: timer w_t = f_t / (gamma sigma_t^2), clipped to [0, 1.5]/(gamma ...)
# reported as the Sharpe ratio of the managed factor and a CE gain vs the HA timer
def econ(df, mname, gamma=3.0, bounds=(0.0, 1.5)):
    out = []
    for fac, g in df.groupby("factor"):
        if len(g) < 120:
            continue
        v = g["sig"].to_numpy() ** 2
        ce_m, wm = E.ce_gain(g["y"].to_numpy(), g[mname].to_numpy(), v, gamma, bounds)
        ce_b, wb = E.ce_gain(g["y"].to_numpy(), g["HA"].to_numpy(), v, gamma, bounds)
        rm, rb = wm * g["y"].to_numpy(), wb * g["y"].to_numpy()
        out.append(dict(factor=fac, ce_gain_bp=1e4 * (ce_m - ce_b),
                        sr_timer=E.sharpe(rm), sr_ha=E.sharpe(rb), sr_bh=E.sharpe(g["y"].to_numpy()),
                        r2=E.r2_oos(g["y"], g[mname], g["HA"])))
    return pd.DataFrame(out)


econ_rows, per_factor = [], {}
for mname in ["TS-CT raw", "TS-CT ct1", "TS-CT ct1+ct2", "OLS", "OLS +ct2", "sign-LS", "sign-LS +ct2",
              "LGB free", "LGB free +ct2", "LGB mono", "LGB mono +ct2", "LGB add+mono", "LGB add+mono +ct2",
              "XGB free", "XGB mono"]:
    d = econ(oos, mname)
    per_factor[mname] = d
    econ_rows.append(dict(model=mname, median_ce_gain_bp=d.ce_gain_bp.median(),
                          mean_ce_gain_bp=d.ce_gain_bp.mean(), share_ce_pos=(d.ce_gain_bp > 0).mean(),
                          mean_sr_timer=d.sr_timer.mean(), mean_sr_ha=d.sr_ha.mean(),
                          mean_sr_bh=d.sr_bh.mean()))
EC = pd.DataFrame(econ_rows)
EC.to_csv(TAB / f"factor_ct_economic{SFX}.csv", index=False)
print(EC.round(3).to_string(index=False))


# ------------------------------------- multi-factor portfolio of timed factors
def port(df, mname):
    w = df[mname] / df["sig"] ** 2
    if mname != "HA":
        w = w.clip(lower=-np.inf)
    r = (w * df["y"]).groupby(df["tdate"]).sum() / w.abs().groupby(df["tdate"]).sum()
    return r


PR = pd.DataFrame({m: port(oos, m) for m in ["HA", "TS-CT ct1+ct2", "OLS", "OLS +ct2", "sign-LS +ct2",
                                              "LGB free", "LGB free +ct2", "LGB mono +ct2", "XGB free +ct2"]})
PR["1/N buy-and-hold"] = oos.groupby("tdate")["y"].mean()
PS = []
for c in PR:
    dsr, t = E.sharpe_diff(PR[c].to_numpy(), PR["HA"].to_numpy()) if c != "HA" else (np.nan, np.nan)
    PS.append(dict(portfolio=c, SR=E.sharpe(PR[c]), dSR_vs_HA=dsr, t=t, mean_ann=PR[c].mean() * 12))
PS = pd.DataFrame(PS)
PS.to_csv(TAB / f"factor_ct_portfolios{SFX}.csv", index=False)
print(PS.round(3).to_string(index=False))

# ------------------------------------------------------------------- figures
ev = EV[EV["sample"] == "1975-2024"].set_index("model")
show = ["TS-CT raw", "TS-CT ct1", "TS-CT ct1+ct2", "OLS", "OLS +ct2", "sign-LS", "sign-LS +ct2",
        "LGB free", "LGB free +ct2", "LGB mono", "LGB mono +ct2", "LGB additive", "LGB add+mono",
        "LGB add+mono +ct2", "XGB free", "XGB mono", "zero"]
fig, ax = P.plt.subplots(figsize=(7.5, 5.2))
vals = ev.loc[show, "R2_oos"] * 100
cols = [P.SERIES[2] if ("ct" in m or "mono" in m or "sign" in m) else P.SERIES[0] for m in show]
ax.barh(range(len(show))[::-1], vals, color=cols, height=0.6)
ax.set_yticks(range(len(show))[::-1], show)
ax.axvline(0, color=P.INK2, lw=0.8)
ax.set_xlabel("pooled out-of-sample R² vs each factor's historical average (%)")
ax.set_title("Forecasting 153 JKP factor premia, 1975-2024\ngreen = with an economic restriction",
             loc="left")
for i, v in enumerate(vals):
    ax.text(v + (0.02 if v >= 0 else -0.02), len(show) - 1 - i, f"{v:.2f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=7, color=P.INK2)
P.save(fig, FIG / f"04_factor_r2{SFX}.png")

# CT relation: per-factor R2 vs Sharpe of the timer relative to HA timer
d = per_factor["TS-CT ct1+ct2"]
fig, ax = P.plt.subplots(figsize=(6, 4))
ax.scatter(d.r2 * 100, d.sr_timer - d.sr_ha, s=14, color=P.SERIES[0], alpha=0.7, edgecolor=P.SURFACE, lw=0.5)
r2g = np.linspace(-0.02, 0.02, 100)
s0 = np.nanmedian(d.sr_ha) / np.sqrt(12)
ax.plot(r2g * 100, (E.ct_sharpe(s0, np.clip(r2g, 0, None)) - s0) * np.sqrt(12), color=P.SERIES[1],
        label=f"CT mapping, s0 = {s0 * np.sqrt(12):.2f} p.a.")
ax.axhline(0, color=P.AXIS)
ax.axvline(0, color=P.AXIS)
ax.set_xlabel("factor's out-of-sample R² vs HA (%)")
ax.set_ylabel("Sharpe of CT timer minus HA timer (p.a.)")
ax.set_title("Per factor: does a higher R² buy a higher Sharpe ratio?", loc="left")
ax.legend()
P.save(fig, FIG / f"04_factor_r2_vs_sharpe{SFX}.png")

cum = PR.cumsum()
fig, ax = P.plt.subplots(figsize=(8, 3.8))
for k, c in enumerate(["1/N buy-and-hold", "HA", "TS-CT ct1+ct2", "LGB free", "LGB free +ct2"]):
    ax.plot(cum.index, cum[c] / PR[c].std(), color=P.SERIES[k], lw=1.6, label=c)
ax.set_ylabel("cumulative return / monthly sd")
ax.set_title("Timed portfolio of all factors (weights ∝ forecast / variance)", loc="left")
ax.legend(ncol=2)
P.save(fig, FIG / f"04_factor_portfolios{SFX}.png")
print("done")

# ------------------------------------------- is the CT2 gain significant? (DM test)
rows = []
for base in ["TS-CT ct1"] + list(pooled):
    restricted = "TS-CT ct1+ct2" if base == "TS-CT ct1" else base + " +ct2"
    for lab, dfx in (("1975-2024", oos), ("1975-1999", oos[oos.tdate.dt.year < 2000]),
                     ("2000-2024", oos[oos.tdate.dt.year >= 2000]), ("post-publication", oos[oos.post_pub > 0])):
        d = (dfx["y"] - dfx[restricted]) ** 2 - (dfx["y"] - dfx[base]) ** 2
        dm = d.groupby(dfx["tdate"].to_numpy()).mean()
        rows.append(dict(model=base, sample=lab, mean_loss_diff_x1e4=1e4 * dm.mean(), DM_t=E.nw_t(dm.to_numpy()),
                         share_months_ct2_better=float((dm < 0).mean())))
DM = pd.DataFrame(rows)
DM.to_csv(TAB / f"factor_ct2_dm_tests{SFX}.csv", index=False)
print(DM.pivot(index="model", columns="sample", values="DM_t").round(2).to_string())
