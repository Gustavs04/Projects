"""The JKP factor-timing panel and its forecast evaluation (experiments 4 and 9).

`build_panel` turns the public JKP factor returns into a long factor-month panel
of signals at t and the return at t+1; `evaluate_forecasts` computes the CT
statistics against each factor's historical average (HA). Both were moved here
from scripts/04_factor_timing_ct.py unchanged, so that the neural-network run
(scripts/09_nn_factor_timing.py) sees exactly the same data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluation as E
from .data import public_jkp as J

MIN_HIST = 60
# sign from the literature (0 = no restriction); see the docstring of experiment 4
SIGN = dict(ret_1=1, ret_12=1, ret_60_12=0, vol_36=0, theme_12=1, post_pub=-1, post_sample=-1,
            mkt_12=0, mktvol_12=0, ha=0)


def _roll_sum(df, w, minp=None):
    return df.rolling(w, min_periods=minp or w).sum()


def build_panel(weighting: str = "vw_cap"):
    """Returns (long, names, s_vec, F): the factor-month panel with signals at t,
    target y = r_{t+1}, ha_t, sig (60-month volatility), tdate (month of y), the
    signal names, their theory signs and the wide factor-return frame."""
    F = J.load_factors(weighting)
    meta = J.factor_meta()
    themes_ret = J.load_themes("vw_cap") if weighting == "vw_cap" else None
    mkt = J.load_market()
    dates = F.index
    theme_of = meta["theme"].str.lower().str.replace(" ", "_").str.replace("-", "_")

    feat = {}
    feat["ret_1"] = F
    feat["ret_12"] = _roll_sum(F, 12, 10)
    feat["ret_60_12"] = _roll_sum(F, 48, 36).shift(12)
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
    names = list(feat)
    s_vec = np.array([SIGN[k] for k in names])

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
    return long, names, s_vec, F


def evaluate_forecasts(df: pd.DataFrame, models, label: str) -> pd.DataFrame:
    """CT statistics of each forecast column against the HA column, pooled over
    factor-months: R2_oos, its 1/sigma^2-weighted version, the Clark-West t on the
    cross-factor monthly average, the share of factors with R2 > 0, and the CT2
    restriction test term 2 r |f| 1(f < 0) (G - D of Prop. 1; mean >= 0 if E_t r >= 0)."""
    res = []
    for mname in models:
        f, y, b = df[mname].to_numpy(), df["y"].to_numpy(), df["HA"].to_numpy()
        r2 = E.r2_oos(y, f, b)
        adj = (y - b) ** 2 - ((y - f) ** 2 - (b - f) ** 2)
        cw_t = E.nw_t(pd.Series(adj).groupby(df["tdate"].to_numpy()).mean().to_numpy())
        w = 1 / df["sig"].to_numpy() ** 2
        r2w = 1 - np.sum(w * (y - f) ** 2) / np.sum(w * (y - b) ** 2)
        per = df.assign(e1=(y - f) ** 2, e0=(y - b) ** 2).groupby("factor")[["e1", "e0"]].sum()
        share_pos = float(np.mean(1 - per.e1 / per.e0 > 0))
        neg = f < 0
        gd = np.where(neg, 2 * y * np.abs(f), 0.0)
        gd_m = pd.Series(gd).groupby(df["tdate"].to_numpy()).mean()
        res.append(dict(sample=label, model=mname, R2_oos=r2, R2_oos_volw=r2w, CW_t=cw_t,
                        share_factors_R2pos=share_pos, share_neg_forecasts=float(neg.mean()),
                        ct2_test_mean=float(gd_m.mean() * 1e4), ct2_test_t=E.nw_t(gd_m.to_numpy())))
    return pd.DataFrame(res)


def subsamples(oos: pd.DataFrame):
    """The evaluation samples of experiment 4."""
    return [("1975-2024", oos), ("1975-1999", oos[oos.tdate.dt.year < 2000]),
            ("2000-2024", oos[oos.tdate.dt.year >= 2000]), ("post-publication", oos[oos.post_pub > 0]),
            ("pre-publication", oos[oos.post_pub == 0])]


def dm_ct2(oos: pd.DataFrame, pairs) -> pd.DataFrame:
    """Diebold-Mariano t of the CT2-restricted forecast against its base, on the
    cross-factor monthly average loss difference; pairs = [(base, restricted)]."""
    rows = []
    for base, restricted in pairs:
        for lab, dfx in subsamples(oos)[:4]:
            d = (dfx["y"] - dfx[restricted]) ** 2 - (dfx["y"] - dfx[base]) ** 2
            dm = d.groupby(dfx["tdate"].to_numpy()).mean()
            rows.append(dict(model=base, restricted=restricted, sample=lab, mean_loss_diff_x1e4=1e4 * dm.mean(),
                             DM_t=E.nw_t(dm.to_numpy()), share_months_ct2_better=float((dm < 0).mean())))
    return pd.DataFrame(rows)
