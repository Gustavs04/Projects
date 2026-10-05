"""The restriction ladder, shared by the Monte Carlo and the WRDS stock-level run.

Rungs fitted on a training window (names are stable keys in every output):
  R1  ridge             ridge on centred ranks                         (no restriction)
  R1s sign-LS           least squares, partial slopes sign-restricted (partial, linear)
  R2  CT-comb           univariate slopes, CT1 filter, equal-weight    (marginal, linear)
  R3  additive          LightGBM, one feature per tree                 (none)
  R4  additive+mono     R3 + monotone constraints                      (partial = marginal-per-path)
  R5  mono              LightGBM, monotone, interactions allowed       (partial, everywhere)
  R6  free              LightGBM, unrestricted                         (none)
  R7a/b/c iso+join      isotonic per characteristic; EW / ridge / NNLS (marginal per path)
  T   theme-dir         LightGBM on theme coordinates, monotone in theme scores only
                        (directional: the theme's claim; hedges inside a theme allowed)
  X5/X6                 XGBoost monotone / free (library cross-check of R5/R6)
  R5c mono-controls     monotone only in characteristics whose original evidence
                        controlled for other characteristics (JKP `controls` == 2;
                        reading of that undocumented column to be verified); the
                        partial sign is imposed only where the theory claim is partial
Post-processing of a base forecast, month by month (no re-fitting):
  P-cov   projection on {forecast covariance with every oriented characteristic >= 0}
  P-spr   projection on {forecast tercile spread of every oriented characteristic >= 0}
          (CT2 applied to every published JKP factor portfolio)
  P-mono  projection on {forecast's quintile sort on every characteristic is monotone}
  B       0.5 R5 + 0.5 R6 (soft restriction / forecast combination)
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd

from . import restrictions as RS
from .models import linear as LIN
from .models import trees as TR
from .models.isotonic import IsoJoin

ALL_RUNGS = ["R1 ridge", "R1s sign-LS", "R2 CT-comb", "R3 additive", "R4 additive+mono", "R5 mono",
             "R6 free", "R7a iso+EW", "R7b iso+ridge", "R7c iso+NNLS", "T theme-dir", "X5 xgb-mono",
             "X6 xgb-free"]
POST = ["P-cov", "P-spr", "P-mono", "B blend"]

NJOBS = int(os.environ.get("CTML_NJOBS", "4"))          # keep <= free cores: OpenMP oversubscription is slow
LGB_BASE = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=500,
                subsample=1.0, colsample_bytree=1.0, verbose=-1, n_jobs=NJOBS, deterministic=True,
                force_row_wise=True, random_state=0)
XGB_BASE = dict(n_estimators=600, learning_rate=0.05, max_depth=5, min_child_weight=500,
                n_jobs=NJOBS, random_state=0, tree_method="hist")


def _impute(X, how):
    if how in ("all",):
        return np.where(np.isnan(X), 0.5, X).astype(np.float32)
    return X


def fit_predict(Xtr, ytr, ttr, Xte, s, themes, rungs=None, lgb_base=None, xgb_base=None,
                val_frac=0.2, early_stopping=50, mono_method="basic", impute="all", log=None,
                s_partial=None):
    """Fit every requested rung on (Xtr, ytr) and predict Xte.

    ttr: month index of each training row (sorted ascending); the last `val_frac`
    of months is the early-stopping validation set (set early_stopping=None to
    train the fixed number of trees on everything, as in Geertsema's setup).
    impute: 'all' fills missing ranks with 0.5 for every rung (keeps LightGBM's
    monotone constraints exact - see outputs/tables/tree_audit*.csv);
    'constrained' only for constrained rungs; 'none' keeps NaN.
    """
    import lightgbm as lgb
    import xgboost as xgb

    rungs = rungs or ALL_RUNGS
    lgb_base = dict(LGB_BASE if lgb_base is None else lgb_base)
    xgb_base = dict(XGB_BASE if xgb_base is None else xgb_base)
    s = np.asarray(s).astype(int)
    p = len(s)
    Xtr_i, Xte_i = _impute(Xtr, impute), _impute(Xte, impute)
    if impute == "constrained":
        Xtr_c, Xte_c = _impute(Xtr, "all"), _impute(Xte, "all")
    else:
        Xtr_c, Xte_c = Xtr_i, Xte_i
    months = np.unique(ttr)
    if early_stopping:
        cut = months[int(len(months) * (1 - val_frac))]
        fit_idx, val_idx = np.flatnonzero(ttr < cut), np.flatnonzero(ttr >= cut)
    else:
        fit_idx, val_idx = np.arange(len(ytr)), None
    out, info = {}, {"timing": {}}

    def lgb_fit(name, prm, A_tr, A_te):
        t0 = time.time()
        mdl = lgb.LGBMRegressor(**prm)
        if val_idx is not None:
            with warnings.catch_warnings():          # eval_set is deprecated in LightGBM >= 4.6
                warnings.simplefilter("ignore")
                mdl.fit(A_tr[fit_idx], ytr[fit_idx], eval_set=[(A_tr[val_idx], ytr[val_idx])],
                        callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
            info.setdefault("best_iter", {})[name] = int(mdl.best_iteration_ or prm["n_estimators"])
        else:
            mdl.fit(A_tr, ytr)
        out[name] = mdl.predict(A_te)
        info["timing"][name] = time.time() - t0
        info.setdefault("models", {})[name] = mdl

    def xgb_fit(name, prm, A_tr, A_te):
        t0 = time.time()
        if val_idx is not None:
            mdl = xgb.XGBRegressor(**prm, early_stopping_rounds=early_stopping)
            mdl.fit(A_tr[fit_idx], ytr[fit_idx], eval_set=[(A_tr[val_idx], ytr[val_idx])], verbose=False)
            info.setdefault("best_iter", {})[name] = int(mdl.best_iteration + 1)
        else:
            mdl = xgb.XGBRegressor(**prm).fit(A_tr, ytr)
        out[name] = mdl.predict(A_te)
        info["timing"][name] = time.time() - t0
        info.setdefault("models", {})[name] = mdl

    # -------- linear rungs
    if "R1 ridge" in rungs:
        b, a = LIN.ridge_fit(Xtr_i, ytr)
        out["R1 ridge"] = LIN.predict_linear(Xte_i, b)
        info["ridge_alpha"] = a
    if "R1s sign-LS" in rungs:
        b = LIN.sign_ls(Xtr_c, ytr, s, ridge=info.get("ridge_alpha", 0.0))
        out["R1s sign-LS"] = LIN.predict_linear(Xte_c, b)
        info["signls_zero_share"] = float(np.mean(np.abs(b[s != 0]) < 1e-12))
    if "R2 CT-comb" in rungs:
        b, keep = LIN.ct_combination(Xtr_i, ytr, s)
        out["R2 CT-comb"] = LIN.predict_linear(Xte_i, b)
        info["ct_kept"] = int(keep[s != 0].sum())
    # -------- isotonic separate-then-join
    if any(r.startswith("R7") for r in rungs):
        iso = IsoJoin(s).fit(Xtr, ytr)
        pr = iso.predict(Xte)
        for key, r in (("ew", "R7a iso+EW"), ("ridge", "R7b iso+ridge"), ("nnls", "R7c iso+NNLS")):
            if r in rungs:
                out[r] = pr[key]
        info["iso_ridge_negative_share"] = float(np.mean(iso.w_ridge[s != 0] < 0))
        info["iso_nnls_zero_share"] = float(np.mean(iso.w_nnls[s != 0] == 0))
    # -------- LightGBM rungs
    spec = {"R3 additive": "additive", "R4 additive+mono": "additive_mono", "R5 mono": "mono", "R6 free": "free"}
    for r, kind in spec.items():
        if r in rungs:
            prm = TR.lgbm_params(kind, s, lgb_base, mono_method)
            A_tr, A_te = (Xtr_c, Xte_c) if "mono" in kind else (Xtr_i, Xte_i)
            lgb_fit(r, prm, A_tr, A_te)
    if "R5c mono-controls" in rungs and s_partial is not None:
        lgb_fit("R5c mono-controls", TR.lgbm_params("mono", np.asarray(s_partial).astype(int), lgb_base, mono_method),
                Xtr_c, Xte_c)
    if "T theme-dir" in rungs:
        Ztr, mono, _ = RS.theme_coordinates(Xtr_c, s, themes)
        Zte, _, _ = RS.theme_coordinates(Xte_c, s, themes)
        prm = dict(lgb_base, monotone_constraints=[int(v) for v in mono],
                   monotone_constraints_method=mono_method)
        lgb_fit("T theme-dir", prm, np.nan_to_num(Ztr, nan=0.0), np.nan_to_num(Zte, nan=0.0))
    # -------- XGBoost cross-check
    if "X5 xgb-mono" in rungs:
        xgb_fit("X5 xgb-mono", TR.xgb_params("mono", s, xgb_base), Xtr_c, Xte_c)
    if "X6 xgb-free" in rungs:
        xgb_fit("X6 xgb-free", TR.xgb_params("free", s, xgb_base), Xtr_i, Xte_i)
    return out, info


def postprocess(preds: dict, Xte, tte, s, base: str = "R6 free", which=None, n_bins: int = 5,
                record_terms_y=None):
    """Month-by-month projections of `base` (and a 50/50 blend with R5).

    Returns (new_preds, diag) where diag has per-month number of violated
    constraints, distance moved and - if realised returns are passed - the
    terms (G, D) of the restriction test in restrictions.restriction_test_terms.
    """
    which = POST if which is None else list(which)
    s = np.asarray(s).astype(int)
    f_all = np.asarray(preds[base], float)
    new = {f"{w}({base.split()[0]})" if w != "B blend" else w: np.full(len(f_all), np.nan) for w in which}
    rows = []
    for t in np.unique(tte):
        ii = np.flatnonzero(tte == t)
        X = np.where(np.isnan(Xte[ii]), 0.5, Xte[ii])
        f = f_all[ii] - f_all[ii].mean()
        rec = {"month": t}
        for w in which:
            if w == "B blend":
                if "R5 mono" in preds:
                    g = 0.5 * np.asarray(preds["R5 mono"])[ii] + 0.5 * f_all[ii]
                    new["B blend"][ii] = g
                continue
            key = f"{w}({base.split()[0]})"
            if w in ("P-cov", "P-spr"):
                A, _ = RS.constraint_directions(X, s, "cov" if w == "P-cov" else "spread")
                g, lam, inf = RS.project_cone(f, A)
            elif w == "P-mono":
                g, inf = RS.project_marginal_monotone(f, X, s, n_bins=n_bins, max_iter=200, tol=1e-7)
            new[key][ii] = g + f_all[ii].mean()
            rec[f"{w}_violated"] = inf["n_violated"]
            rec[f"{w}_dist2_rel"] = inf["dist2"] / max(np.mean(f ** 2), 1e-18)
            if record_terms_y is not None:
                yy = np.asarray(record_terms_y)[ii]
                yy = yy - yy.mean()
                G, D = RS.restriction_test_terms(yy, f, g)
                rec[f"{w}_G"], rec[f"{w}_D"] = G, D
        rows.append(rec)
    return new, pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation


def evaluate_xs(df: pd.DataFrame, models, y="y", truth=None, month="month", me=None, min_n=50):
    """Cross-sectional evaluation, pooled over months.

    R2_zero : 1 - sum (y - f)^2 / sum y^2 on within-month demeaned y and f
    IC      : mean monthly Spearman correlation of f with y
    SR_ls   : annualised Sharpe of the EW decile long-short portfolio
    R2_truth, corr_truth : against the true conditional mean (simulation only)
    """
    from .evaluation import nw_t, sharpe
    res = {}
    g = df.groupby(month, sort=True)
    yd = df[y] - g[y].transform("mean")
    for mname in models:
        f = df[mname]
        fd = f - g[mname].transform("mean")
        r = {"R2_zero": 1 - np.nansum((yd - fd) ** 2) / np.nansum(yd ** 2)}
        ic, ls, lsv = [], [], []
        for t, d in df.groupby(month, sort=True):
            d = d[[mname, y] + ([me] if me else [])].dropna()
            if len(d) < min_n:
                continue
            ic.append(d[mname].rank().corr(d[y].rank()))
            k = max(1, len(d) // 10)
            o = d.sort_values(mname, kind="mergesort")
            ls.append(o[y].iloc[-k:].mean() - o[y].iloc[:k].mean())
            if me:
                hi, lo = o.iloc[-k:], o.iloc[:k]
                lsv.append(np.average(hi[y], weights=hi[me]) - np.average(lo[y], weights=lo[me]))
        r["IC"] = float(np.mean(ic))
        r["IC_t"] = nw_t(np.array(ic))
        r["SR_ls"] = sharpe(np.array(ls))
        if me:
            r["SR_ls_vw"] = sharpe(np.array(lsv))
        if truth is not None:
            td = df[truth] - g[truth].transform("mean")
            r["R2_truth"] = 1 - np.nansum((td - fd) ** 2) / np.nansum(td ** 2)
            cc = [np.corrcoef(a, b)[0, 1] for (_, a), (_, b) in zip(fd.groupby(df[month]), td.groupby(df[month]))]
            r["corr_truth"] = float(np.nanmean(cc))
        res[mname] = r
    return pd.DataFrame(res).T
