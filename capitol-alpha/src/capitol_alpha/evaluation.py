"""Statistical evaluation toolkit.

Implements the standard empirical-finance / quant-research tests used in the
report. Formulas are written out in docs/METHODOLOGY.md.

* Newey & West (1987) HAC standard errors
* Fama & MacBeth (1973) cross-sectional regressions
* Rank information coefficient (Grinold & Kahn 2000)
* Within-cohort percentile ranks (removes common horizon and market effects)
* Moving-block bootstrap (Kuensch 1989)
* Probabilistic / Deflated Sharpe Ratio (Bailey & Lopez de Prado 2012, 2014)
* Performance statistics and HAC alpha regressions
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


# ------------------------------------------------------------------ basics
def winsorize(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    lo, hi = s.quantile(lower), s.quantile(upper)
    return s.clip(lo, hi)


def default_nw_lags(n: int) -> int:
    """Newey-West (1994) plug-in: floor(4 (n/100)^(2/9))."""
    return int(math.floor(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def newey_west_se(x: np.ndarray | pd.Series, lags: int | None = None) -> float:
    """HAC standard error of the sample mean with Bartlett weights."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 2:
        return np.nan
    lags = default_nw_lags(n) if lags is None else min(lags, n - 1)
    u = x - x.mean()
    s = u @ u / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        s += 2.0 * w * (u[lag:] @ u[:-lag]) / n
    return float(np.sqrt(max(s, 0.0) / n))


def mean_test(x: pd.Series, lags: int | None = None) -> dict:
    """Mean, HAC s.e., t-stat and two-sided p-value of a time series."""
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 3:
        return {"mean": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}
    se = newey_west_se(x, lags)
    t = x.mean() / se if se and se > 0 else np.nan
    p = 2 * (1 - stats.t.cdf(abs(t), df=n - 1)) if np.isfinite(t) else np.nan
    return {"mean": float(x.mean()), "se": se, "t": float(t), "p": float(p), "n": n}


# ------------------------------------------------------------------ cross-sectional tools
def cohort_percentile(df: pd.DataFrame, value: str, cohort: str) -> pd.Series:
    """Percentile rank of `value` within each cohort, mapped to (0, 1).

    Rank-transforming within cohort removes (i) the common market component
    and (ii) the common measurement horizon, and tames the heavy tails of
    long-horizon buy-and-hold returns (cf. Gu, Kelly & Xiu 2020 who rank
    characteristics cross-sectionally).
    """
    g = df.groupby(cohort)[value]
    r = g.rank(method="average")
    n = g.transform("count")
    return (r - 0.5) / n


def rank_ic(df: pd.DataFrame, feature: str, target: str, cohort: str, min_obs: int = 20) -> pd.Series:
    """Per-cohort Spearman rank correlation between feature and target."""
    out = {}
    for c, g in df[[feature, target, cohort]].dropna().groupby(cohort):
        if len(g) < min_obs or g[feature].nunique() < 2 or g[target].nunique() < 2:
            continue
        out[c] = stats.spearmanr(g[feature], g[target]).statistic
    return pd.Series(out, dtype=float).sort_index()


def ic_summary(ics: pd.Series, lags: int | None = None, periods_per_year: float = 12) -> dict:
    t = mean_test(ics, lags)
    sd = ics.std()
    return {
        "mean_ic": t["mean"], "ic_t": t["t"], "ic_p": t["p"], "n_cohorts": t["n"],
        "ic_std": float(sd) if len(ics) > 1 else np.nan,
        "icir_annual": float(ics.mean() / sd * np.sqrt(periods_per_year)) if sd and sd > 0 else np.nan,
        "hit_rate": float((ics > 0).mean()) if len(ics) else np.nan,
    }


def fama_macbeth(df: pd.DataFrame, y: str, xcols: list[str], cohort: str,
                 min_obs: int = 30, lags: int | None = None) -> pd.DataFrame:
    """Fama-MacBeth (1973): per-cohort OLS, then time-series mean of slopes
    with Newey-West standard errors."""
    coefs = []
    for c, g in df[[y, *xcols, cohort]].dropna().groupby(cohort):
        if len(g) < min_obs:
            continue
        X = g[xcols].to_numpy(float)
        keep = X.std(axis=0) > 0
        if not keep.all():
            continue  # a regressor is constant in this cohort
        X = np.column_stack([np.ones(len(g)), X])
        beta, *_ = np.linalg.lstsq(X, g[y].to_numpy(float), rcond=None)
        coefs.append(pd.Series(beta, index=["const", *xcols], name=c))
    if not coefs:
        return pd.DataFrame()
    B = pd.DataFrame(coefs)
    rows = []
    for col in B.columns:
        t = mean_test(B[col], lags)
        rows.append({"variable": col, "coef": t["mean"], "se": t["se"], "t": t["t"], "p": t["p"],
                     "n_cohorts": t["n"]})
    return pd.DataFrame(rows).set_index("variable")


def cohort_spread(df: pd.DataFrame, value: str, cohort: str, group: str,
                  a=True, b=False, min_each: int = 3) -> pd.Series:
    """Per-cohort difference in mean `value` between df[group]==a and ==b."""
    out = {}
    for c, g in df[[value, group, cohort]].dropna().groupby(cohort):
        ga, gb = g.loc[g[group] == a, value], g.loc[g[group] == b, value]
        if len(ga) >= min_each and len(gb) >= min_each:
            out[c] = ga.mean() - gb.mean()
    return pd.Series(out, dtype=float).sort_index()


def block_bootstrap_ci(x: pd.Series, block: int = 12, n_boot: int = 2000,
                       alpha: float = 0.05, seed: int = 7) -> tuple[float, float]:
    """Moving-block bootstrap CI for the mean of a dependent series."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 2 * block:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


# ------------------------------------------------------------------ Sharpe ratio inference
def probabilistic_sharpe_ratio(sr: float, n: int, skew: float, kurt: float, sr_star: float = 0.0) -> float:
    """PSR (Bailey & Lopez de Prado 2012). `sr` and `sr_star` per period,
    `kurt` is the (non-excess) kurtosis."""
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4.0 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr_star) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(sr_var: float, n_trials: int) -> float:
    """E[max SR] of `n_trials` independent zero-skill strategies."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sr_var) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int, sr_var_trials: float | None = None) -> dict:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    If the variance of Sharpe ratios across the trials is unknown we use the
    asymptotic variance of a single SR estimate, 1/(T-1) (conservative).
    """
    r = pd.Series(returns).dropna()
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    sk = float(stats.skew(r))
    ku = float(stats.kurtosis(r, fisher=False))
    var = sr_var_trials if sr_var_trials is not None else 1.0 / (n - 1)
    sr0 = expected_max_sharpe(var, n_trials)
    return {"sr_per_period": float(sr), "sr0": sr0, "psr": probabilistic_sharpe_ratio(sr, n, sk, ku),
            "dsr": probabilistic_sharpe_ratio(sr, n, sk, ku, sr0), "n": n, "skew": sk, "kurt": ku}


# ------------------------------------------------------------------ performance
def performance_stats(r: pd.Series, periods_per_year: int = 252) -> dict:
    r = pd.Series(r).dropna()
    if r.empty:
        return {}
    wealth = (1 + r).cumprod()
    years = len(r) / periods_per_year
    cagr = wealth.iloc[-1] ** (1 / years) - 1 if years > 0 and wealth.iloc[-1] > 0 else np.nan
    vol = r.std() * np.sqrt(periods_per_year)
    downside = r[r < 0].std() * np.sqrt(periods_per_year)
    dd = wealth / wealth.cummax() - 1
    return {
        "cagr": float(cagr),
        "ann_vol": float(vol),
        "sharpe": float(r.mean() / r.std() * np.sqrt(periods_per_year)) if r.std() > 0 else np.nan,
        "sortino": float(r.mean() * periods_per_year / downside) if downside > 0 else np.nan,
        "max_drawdown": float(dd.min()),
        "calmar": float(cagr / abs(dd.min())) if dd.min() < 0 else np.nan,
        "hit_rate": float((r > 0).mean()),
        "n_periods": int(len(r)),
    }


def alpha_regression(port: pd.Series, factors: pd.DataFrame, periods_per_year: int = 252,
                     lags: int | None = None) -> dict:
    """OLS of portfolio (excess) returns on factor returns with HAC s.e.

    With a single market factor this is Jensen's alpha / CAPM; with FF3/FF5
    + momentum columns it is the Carhart / Fama-French alpha.
    """
    import statsmodels.api as sm

    data = pd.concat([port.rename("y"), factors], axis=1, join="inner").dropna()
    if len(data) < 30:
        return {}
    X = sm.add_constant(data[factors.columns])
    lags = default_nw_lags(len(data)) if lags is None else lags
    res = sm.OLS(data["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"alpha_ann": float(res.params["const"] * periods_per_year),
           "alpha_t": float(res.tvalues["const"]), "r2": float(res.rsquared), "n": int(res.nobs)}
    for c in factors.columns:
        out[f"beta_{c}"] = float(res.params[c])
        out[f"t_{c}"] = float(res.tvalues[c])
    return out
