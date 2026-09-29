"""Price-based evaluation: event studies and calendar-time portfolios.

Conventions (identical for every signal, to avoid look-ahead bias):
* An event disclosed on public date D is tradable at the close of the first
  trading day strictly after D (t0). Returns start accruing on t0+1.
* Buy-and-hold abnormal return (BHAR, Barber & Lyon 1997):
      BHAR_i(h) = prod_{k=1..h}(1+r_i,t0+k) - prod_{k=1..h}(1+r_m,t0+k)
* Calendar-time portfolio (Jaffe 1974; Mitchell & Stafford 2000; used by
  Ziobrowski et al. 2004/2011 and Eggers & Hainmueller 2013): each day hold
  every stock with an event in the last `hold_days` trading days, equal- or
  amount-weighted; alpha from a time-series regression on factor returns
  with Newey-West errors. This handles cross-sectional correlation of
  overlapping events, which inflates t-stats in pooled event studies.
* Costs: `cost_bps` per unit of one-way turnover (sum |w_t - w_{t-1}|).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import alpha_regression, mean_test, performance_stats


def _entry_index(dates: pd.DatetimeIndex, public_dates: pd.Series) -> np.ndarray:
    """Position of the first trading day strictly after each public date."""
    return np.searchsorted(dates.values, pd.to_datetime(public_dates).values, side="right")


def event_study(events: pd.DataFrame, prices: pd.DataFrame, benchmark: str = "SPY",
                horizons: tuple[int, ...] = (1, 5, 21, 63, 126, 252),
                date_col: str = "public_date", sign_col: str | None = "signal_direction") -> pd.DataFrame:
    """Market-adjusted BHARs from the disclosure date for each event.

    If `sign_col` is given, BHARs are multiplied by it so that a positive
    value always means the congressional bet was right.
    """
    px = prices.sort_index()
    dates = px.index
    rets = px.pct_change(fill_method=None)
    bench = rets[benchmark]
    t0 = _entry_index(dates, events[date_col])
    out = {f"bhar_{h}": np.full(len(events), np.nan) for h in horizons}
    tick = events["ticker"].to_numpy()
    for i in range(len(events)):
        if tick[i] not in rets.columns or t0[i] >= len(dates):
            continue
        r = rets[tick[i]].to_numpy()
        m = bench.to_numpy()
        for h in horizons:
            a, b = t0[i] + 1, t0[i] + 1 + h
            if b > len(dates):
                continue
            ri, rm = r[a:b], m[a:b]
            if np.isnan(ri).any() or np.isnan(rm).any():
                continue
            out[f"bhar_{h}"][i] = np.prod(1 + ri) - np.prod(1 + rm)
    res = pd.DataFrame(out, index=events.index)
    if sign_col:
        res = res.mul(events[sign_col].to_numpy(), axis=0)
    return res


def summarize_event_study(bhar: pd.DataFrame, event_dates: pd.Series) -> pd.DataFrame:
    """Mean BHAR per horizon with t-stats from *monthly-cohort* means
    (averaging within month first handles same-day clustering)."""
    month = pd.to_datetime(event_dates).dt.to_period("M")
    rows = []
    for c in bhar.columns:
        cohort = bhar[c].groupby(month).mean().dropna()
        h = int(c.split("_")[1])
        t = mean_test(cohort, lags=max(1, h // 21))
        rows.append({"horizon_days": h, "mean_bhar": bhar[c].mean(), "median_bhar": bhar[c].median(),
                     "hit_rate": (bhar[c] > 0).mean(), "cohort_mean": t["mean"], "t_nw": t["t"],
                     "n_events": int(bhar[c].notna().sum()), "n_months": t["n"]})
    return pd.DataFrame(rows).set_index("horizon_days")


def calendar_time_portfolio(events: pd.DataFrame, prices: pd.DataFrame, hold_days: int = 63,
                            weight_col: str | None = None, date_col: str = "public_date",
                            cost_bps: float = 10.0, max_weight: float = 0.10) -> pd.DataFrame:
    """Daily returns of a long-only portfolio holding each event's stock for
    `hold_days` trading days after entry. Returns gross, cost, net, turnover,
    n_positions."""
    px = prices.sort_index()
    dates, cols = px.index, list(px.columns)
    col_idx = {c: j for j, c in enumerate(cols)}
    rets = px.pct_change(fill_method=None).to_numpy()
    W = np.zeros((len(dates), len(cols)))
    t0 = _entry_index(dates, events[date_col])
    wts = events[weight_col].to_numpy(float) if weight_col else np.ones(len(events))
    for i, t in enumerate(events["ticker"].to_numpy()):
        j = col_idx.get(t)
        if j is None or t0[i] >= len(dates) - 1:
            continue
        a, b = t0[i] + 1, min(t0[i] + 1 + hold_days, len(dates))
        W[a:b, j] += wts[i]
    valid = ~np.isnan(rets)
    W = np.where(valid, W, 0.0)
    tot = W.sum(axis=1, keepdims=True)
    Wn = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    if max_weight < 1:  # cap concentration, redistribute pro-rata (one pass)
        Wn = np.minimum(Wn, max_weight)
        s = Wn.sum(axis=1, keepdims=True)
        Wn = np.divide(Wn, s, out=np.zeros_like(Wn), where=s > 0)
    gross = np.nansum(Wn * np.nan_to_num(rets), axis=1)
    turnover = np.abs(np.diff(Wn, axis=0, prepend=np.zeros((1, Wn.shape[1])))).sum(axis=1)
    cost = turnover * cost_bps / 1e4
    invested = Wn.sum(axis=1) > 0
    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover,
                        "n_positions": (Wn > 0).sum(axis=1), "invested": invested}, index=dates)
    return out


def portfolio_report(port: pd.DataFrame, prices: pd.DataFrame, benchmark: str = "SPY",
                     factors: pd.DataFrame | None = None) -> dict:
    """Performance stats of an invested-days-only portfolio and its alpha.

    `factors` (optional): daily Fama-French factor returns (Mkt-RF, SMB, HML,
    RMW, CMA, MOM) from Ken French's data library; otherwise CAPM vs SPY.
    """
    p = port[port["invested"]]
    bench = prices[benchmark].pct_change(fill_method=None).reindex(p.index)
    rep = {"strategy": performance_stats(p["net"]), "benchmark": performance_stats(bench),
           "avg_positions": float(p["n_positions"].mean()), "avg_daily_turnover": float(p["turnover"].mean())}
    if factors is not None:
        f = factors.reindex(p.index)
        rf = f.pop("RF") if "RF" in f else 0.0
        rep["alpha"] = alpha_regression(p["net"] - rf, f)
    else:
        rep["alpha"] = alpha_regression(p["net"], bench.rename("MKT").to_frame())
    return rep


def long_short(port_long: pd.DataFrame, port_short: pd.DataFrame) -> pd.Series:
    """Dollar-neutral long-short daily return (costs of both legs)."""
    idx = port_long.index.intersection(port_short.index)
    both = port_long.loc[idx, "invested"] & port_short.loc[idx, "invested"]
    ls = port_long.loc[idx, "net"] - port_short.loc[idx, "gross"] - port_short.loc[idx, "cost"]
    return ls[both]
