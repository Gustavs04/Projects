"""Market-level timing signals ("when to invest").

1. WallStreetBets Fear & Greed index (Quiver): sentiment of WSB discussion
   on a 0 (fear) .. 100 (greed) scale. Sentiment research (Baker & Wurgler
   2006, 2007; Brown & Cliff 2005) finds that *high* sentiment predicts
   *lower* subsequent returns, especially for speculative stocks -> use it
   contrarian and only at extremes.

2. Aggregate congressional net buying: monthly net purchase ratio of
   discretionary single-stock disclosures. Karadas & Schlosky (2024) show
   members buy more when policy uncertainty/volatility is high; insiders in
   aggregate are contrarian and predict market returns (Lakonishok & Lee
   2001). Treated as a hypothesis to be validated with index prices.

The overlay maps the two into an equity exposure multiplier in [0.5, 1.5].
It must be validated with `evaluate_overlay` on SPY prices before use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clean_fear_greed(raw: pd.DataFrame) -> pd.Series:
    s = raw.assign(Date=pd.to_datetime(raw["Date"])).set_index("Date")["Index"].astype(float)
    return s.sort_index()[~s.index.duplicated(keep="last")].rename("fear_greed")


def fear_greed_features(fg: pd.Series, window: int = 252) -> pd.DataFrame:
    df = pd.DataFrame({"fg": fg})
    df["fg_ma5"] = fg.rolling(5, min_periods=1).mean()
    df["fg_z"] = (fg - fg.rolling(window, min_periods=60).mean()) / fg.rolling(window, min_periods=60).std()
    df["regime"] = pd.cut(df["fg_ma5"], [-np.inf, 20, 40, 60, 80, np.inf],
                          labels=["extreme_fear", "fear", "neutral", "greed", "extreme_greed"])
    return df


def congress_net_buying(events: pd.DataFrame, freq: str = "MS", min_events: int = 20) -> pd.DataFrame:
    """Monthly net purchase ratio of qualified events, by *disclosure* month.

    npr = (buys - sells) / (buys + sells), computed on counts and on estimated
    dollar amounts; members are equal-weighted to stop two managed accounts
    from dominating.
    """
    e = events.copy()
    e["month"] = e["public_date"].dt.to_period("M").dt.to_timestamp()
    per_member = e.groupby(["month", "member_id"]).agg(
        buys=("signal_direction", lambda s: (s > 0).sum()),
        sells=("signal_direction", lambda s: (s < 0).sum()),
    )
    per_member["npr"] = (per_member["buys"] - per_member["sells"]) / (per_member["buys"] + per_member["sells"])
    by_month = per_member.groupby("month").agg(npr_member_eq=("npr", "mean"), n_members=("npr", "size"),
                                               buys=("buys", "sum"), sells=("sells", "sum"))
    by_month["npr_count"] = (by_month["buys"] - by_month["sells"]) / (by_month["buys"] + by_month["sells"])
    dollars = e.assign(sd=e["signal_direction"] * e["amount_mid"]).groupby("month").agg(
        net=("sd", "sum"), gross=("amount_mid", "sum"))
    by_month["npr_dollar"] = dollars["net"] / dollars["gross"]
    by_month = by_month[(by_month["buys"] + by_month["sells"]) >= min_events]
    by_month["npr_member_eq_z"] = (
        (by_month["npr_member_eq"] - by_month["npr_member_eq"].rolling(36, min_periods=12).mean())
        / by_month["npr_member_eq"].rolling(36, min_periods=12).std()
    )
    return by_month


def exposure_overlay(fg: pd.DataFrame | None, congress_flow: pd.DataFrame | None,
                     index: pd.DatetimeIndex, fg_weight: float = 0.25, flow_weight: float = 0.25) -> pd.Series:
    """Daily equity exposure multiplier in [0.5, 1.5] (1 = neutral).

    * extreme fear  -> +fg_weight, extreme greed -> -fg_weight (contrarian);
    * congress net-buying z-score (lagged one month, as it is known only
      after month end) scaled to +-flow_weight.
    Missing inputs contribute 0 (neutral).
    """
    expo = pd.Series(1.0, index=index)
    if fg is not None and len(fg):
        reg = fg["regime"].astype("object").reindex(index, method="ffill")
        expo += np.select([reg == "extreme_fear", reg == "extreme_greed"], [fg_weight, -fg_weight], 0.0)
    if congress_flow is not None and len(congress_flow):
        z = congress_flow["npr_member_eq_z"].copy()
        z.index = z.index + pd.offsets.MonthBegin(1)  # usable from the next month
        z = z.reindex(index, method="ffill").fillna(0.0).clip(-2, 2) / 2
        expo += flow_weight * z
    return expo.clip(0.5, 1.5)


def evaluate_overlay(exposure: pd.Series, market_returns: pd.Series, rf_daily: float = 0.0) -> pd.DataFrame:
    """Compare buy-and-hold vs overlay; exposure applied with a one-day lag."""
    from .evaluation import performance_stats

    r = market_returns.dropna()
    e = exposure.reindex(r.index, method="ffill").shift(1).fillna(1.0)
    strat = e * r + (1 - e) * rf_daily
    return pd.DataFrame({"buy_and_hold": performance_stats(r), "overlay": performance_stats(strat)})
