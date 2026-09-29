"""Empirical tests that can be run with Quiver data alone (no price feed).

Outcome variable
----------------
`excess_return` (ER): stock minus SPY return, trade date -> as-of date T.
Because all ERs are measured to the same T, trades made in the same week
share (almost) the same horizon and the same SPY term. We therefore compare
trades *within* weekly/monthly cohorts using percentile ranks
(`evaluation.cohort_percentile`); a rank of 0.5 = the median congress-traded
stock of that cohort.

Tests
-----
1. level_summary      -- raw ER of buys/sells by horizon (vs SPY)
2. buy_sell_spread    -- within-cohort buy-minus-sell rank spread
                         (trade-date informativeness; Ziobrowski et al.
                         2004/2011, Eggers & Hainmueller 2013, Belmont et al.
                         2022 use the same buy-vs-sell logic)
3. copy_trade_spread  -- the same, but measured from the *disclosure* date via
                         price probes (what a follower can actually earn;
                         Pyun 2025 compares the two dates)
4. feature_regressions -- Fama-MacBeth of within-cohort ER rank on trade
                         characteristics (size, lag, clustering, routine...)
5. member_skill        -- shrunk member track records + split-sample persistence
6. wsb_attention_test  -- does WSB attention predict the subsequent ER of
                         congress-probed stocks? (Da et al. 2011; Barber et al. 2022)
7. lobbying_test       -- exploratory: lobbying intensity vs subsequent ER
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .congress import qualified_mask
from .er_probe import ERProbe
from .evaluation import (
    block_bootstrap_ci, cohort_percentile, fama_macbeth, ic_summary, mean_test, rank_ic, winsorize,
)

HORIZON_BUCKETS = [0, 182, 365, 730, 1826, 10_000]
HORIZON_LABELS = ["<6m", "6-12m", "1-2y", "2-5y", ">5y"]


def _stock_events(ev: pd.DataFrame, include_options: bool = False) -> pd.DataFrame:
    classes = ["stock", "option"] if include_options else ["stock"]
    e = ev[qualified_mask(ev) & ev["asset_class"].isin(classes) & ev["excess_return"].notna()].copy()
    e["horizon_bucket"] = pd.cut(e["horizon_days"], HORIZON_BUCKETS, labels=HORIZON_LABELS, right=False)
    e["trade_week"] = e["traded_date"].dt.to_period("W").dt.start_time
    e["trade_month"] = e["traded_date"].dt.to_period("M").dt.start_time
    e["public_week"] = e["public_date"].dt.to_period("W").dt.start_time
    e["member_w"] = 1.0 / e.groupby(["trade_week", "member_id"])["event_id"].transform("size")
    return e


# ------------------------------------------------------------------ 1. levels
def level_summary(ev: pd.DataFrame) -> pd.DataFrame:
    e = _stock_events(ev)
    e["er_w"] = winsorize(e["excess_return"])
    rows = []
    for (h, d), g in e.groupby(["horizon_bucket", "signal_direction"], observed=True):
        w = g["member_w"]
        rows.append({
            "horizon": h, "side": "buy" if d > 0 else "sell", "events": len(g),
            "members": g["member_id"].nunique(),
            "mean_er_pct_w": g["er_w"].mean(),
            "median_er_pct": g["excess_return"].median(),
            "member_weighted_mean_er_pct": np.average(g["er_w"], weights=w),
            "share_beating_spy": (g["excess_return"] > 0).mean(),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. buy-sell spread
def buy_sell_spread(ev: pd.DataFrame, cohort: str = "trade_week", subset: pd.Series | None = None,
                    value: str = "excess_return", member_weighted: bool = True) -> dict:
    """Within-cohort mean percentile rank of buys minus sells.

    Returns summary stats and the cohort time series. A positive spread means
    the stocks members bought subsequently beat the stocks they sold.
    """
    e = _stock_events(ev) if subset is None else subset.copy()
    e = e[e[value].notna()]
    e["rank"] = cohort_percentile(e, value, cohort)
    e["w"] = e["member_w"] if member_weighted and "member_w" in e else 1.0
    e["is_buy"] = e["signal_direction"] > 0
    rows = {}
    for c, g in e.groupby(cohort):
        b, s = g[g["is_buy"]], g[~g["is_buy"]]
        if len(b) >= 3 and len(s) >= 3:
            rows[c] = (np.average(b["rank"], weights=b["w"]) - np.average(s["rank"], weights=s["w"]),
                       len(b) + len(s))
    ts = pd.DataFrame(rows, index=["spread", "n"]).T.sort_index()
    # Cohorts share the same end date T, so consecutive cohorts overlap almost
    # entirely -> strong positive autocorrelation. Use long HAC lags.
    lags = 26 if cohort.endswith("week") else 12
    t = mean_test(ts["spread"], lags=lags)
    lo, hi = block_bootstrap_ci(ts["spread"], block=lags)
    return {"mean_spread": t["mean"], "t_nw": t["t"], "p": t["p"], "ci_lo": lo, "ci_hi": hi,
            "n_cohorts": t["n"], "n_events": int(ts["n"].sum()) if len(ts) else 0, "series": ts}


def spread_table(ev: pd.DataFrame) -> pd.DataFrame:
    """Buy-sell spread for the full sample and informative sub-samples."""
    e = _stock_events(ev)
    year = e["traded_date"].dt.year
    subsets = {
        "All discretionary stock trades": e,
        "Opportunistic members (not high-activity)": e[~e["high_activity_member"]],
        "High-activity / managed members": e[e["high_activity_member"]],
        "House": e[e["chamber"] == "House"],
        "Senate": e[e["chamber"] == "Senate"],
        "Democrats": e[e["party"] == "D"],
        "Republicans": e[e["party"] == "R"],
        "Trades >= $50k": e[e["amount_low"] >= 50_001],
        "Clustered (>=1 other buyer/seller in 30d)": e[(e["n_other_buyers_30d"] + e["n_other_sellers_30d"]) > 0],
        "2014-2019": e[year.between(2014, 2019)],
        "2020-2022": e[year.between(2020, 2022)],
        "2023-2026": e[year >= 2023],
        "Horizon < 1y (trades since Sep-2025)": e[e["horizon_days"] < 365],
    }
    rows = []
    for name, sub in subsets.items():
        r = buy_sell_spread(ev, subset=sub)
        rows.append({"sample": name, **{k: v for k, v in r.items() if k != "series"}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. copy-trade (disclosure-date) spread
def attach_disclosure_probe(ev: pd.DataFrame, trades: pd.DataFrame, forward_days: int = 5) -> pd.DataFrame:
    """Excess return from the disclosure date: the ER of the first same-ticker
    congressional trade dated within [public_date, public_date + forward_days]."""
    probe = ERProbe(trades)
    look = probe.lookup(ev["ticker"], ev["public_date"], forward_days=forward_days)
    out = ev.copy()
    out["er_public"] = look["probe_er"].to_numpy()
    out["er_public_gap_days"] = look["probe_gap_days"].to_numpy()
    return out


def copy_trade_comparison(ev_probed: pd.DataFrame) -> pd.DataFrame:
    """Buy-sell spread from trade date vs from disclosure date on the SAME events."""
    e = _stock_events(ev_probed)
    e = e[e["er_public"].notna()].copy()
    e["member_w"] = 1.0 / e.groupby(["public_week", "member_id"])["event_id"].transform("size")
    rows = []
    for label, sub in {"All": e, "Opportunistic members": e[~e["high_activity_member"]],
                       "2023-2026": e[e["traded_date"].dt.year >= 2023]}.items():
        trade = buy_sell_spread(ev_probed, subset=sub, cohort="trade_week", value="excess_return")
        pub = buy_sell_spread(ev_probed, subset=sub, cohort="public_week", value="er_public")
        rows.append({"sample": label, "events": len(sub),
                     "spread_from_trade_date": trade["mean_spread"], "t_trade": trade["t_nw"],
                     "spread_from_disclosure": pub["mean_spread"], "t_disclosure": pub["t_nw"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4. feature regressions
FEATURES = {
    "log_amount": "log10 $ size (band midpoint)",
    "log_lag": "log(1+filing lag days)",
    "late_filing": "filed > 45 days after trade",
    "high_activity_member": "member > 150 events / yr",
    "cmp_routine": "CMP routine trader",
    "n_other_buyers_30d": "other members buying (30d)",
    "n_other_sellers_30d": "other members selling (30d)",
    "bipartisan_buy_90d": "bought by both parties (90d)",
    "first_position": "first trade of member in ticker",
    "republican": "Republican",
    "senate": "Senate",
    "retirement_account": "IRA / retirement account",
    "spouse_or_dependent": "spouse / dependent account",
    "log_ticker_activity": "log(1+congress events in ticker, 365d)",
}


def _feature_frame(e: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=e.index)
    x["log_amount"] = e["log_amount"]
    x["log_lag"] = np.log1p(e["filing_lag_days"])
    x["late_filing"] = e["late_filing"].astype(float)
    x["high_activity_member"] = e["high_activity_member"].astype(float)
    x["cmp_routine"] = (e["cmp_class"] == "routine").astype(float)
    x["n_other_buyers_30d"] = e["n_other_buyers_30d"].clip(upper=5).astype(float)
    x["n_other_sellers_30d"] = e["n_other_sellers_30d"].clip(upper=5).astype(float)
    x["bipartisan_buy_90d"] = e["bipartisan_buy_90d"].astype(float)
    x["first_position"] = e["first_position"].astype(float)
    x["republican"] = (e["party"] == "R").astype(float)
    x["senate"] = (e["chamber"] == "Senate").astype(float)
    x["retirement_account"] = e["retirement_account"].astype(float)
    x["spouse_or_dependent"] = e["spouse_or_dependent"].astype(float)
    x["log_ticker_activity"] = np.log1p(e["ticker_events_365d"])
    return x


def feature_regressions(ev: pd.DataFrame, side: int = 1, cohort: str = "trade_month") -> dict:
    """Univariate rank ICs and multivariate Fama-MacBeth for buys (side=+1)
    or sells (side=-1). Target = within-cohort percentile of ER (buys) or of
    -ER (sells), so positive coefficients always mean 'better trade'."""
    e = _stock_events(ev)
    e = e[e["signal_direction"] == side].copy()
    e["target"] = cohort_percentile(e.assign(s=side * e["excess_return"]), "s", cohort)
    X = _feature_frame(e)
    d = pd.concat([e[["target", cohort]], X], axis=1).dropna()
    ics = []
    for f in FEATURES:
        ic = rank_ic(d, f, "target", cohort, min_obs=30)
        s = ic_summary(ic, lags=12)
        ics.append({"feature": f, "description": FEATURES[f], **s})
    ic_df = pd.DataFrame(ics).set_index("feature")
    # standardise within cohort for comparable FM slopes
    Z = d.copy()
    for f in FEATURES:
        g = Z.groupby(cohort)[f]
        Z[f] = (Z[f] - g.transform("mean")) / g.transform("std")
    fm = fama_macbeth(Z.fillna(0.0), "target", list(FEATURES), cohort, min_obs=50, lags=12)
    return {"ic": ic_df, "fama_macbeth": fm, "n_events": len(d), "n_cohorts": d[cohort].nunique()}


def benjamini_hochberg(pvals: pd.Series, q: float = 0.10) -> pd.Series:
    p = pvals.dropna().sort_values()
    m = len(p)
    thresh = q * np.arange(1, m + 1) / m
    passed = p.values <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    out = pd.Series(False, index=pvals.index)
    out[p.index[:k]] = True
    return out


# ------------------------------------------------------------------ 5. member skill
def member_skill(ev: pd.DataFrame, cohort: str = "trade_week", min_events: int = 20,
                 split_year: int = 2021) -> tuple[pd.DataFrame, dict]:
    """Member track record = mean within-cohort percentile of signed ER.

    Shrunk towards 0.5 with an empirical-Bayes factor n / (n + k), where
    k = noise variance / between-member variance (James & Stein 1961).
    Persistence: correlation of skill before vs after `split_year`.
    CAVEAT: both halves are measured to the same end date, so persistent
    *style* (e.g. owning big tech) is not separable from skill.
    """
    e = _stock_events(ev, include_options=True)
    # Rank every traded stock's ER within the week (all congress-traded
    # stocks = the benchmark universe); a buy is a good call if the stock
    # ranks high, a sell if it ranks low.
    rank = cohort_percentile(e, "excess_return", cohort)
    e["signed_rank"] = np.where(e["signal_direction"] > 0, rank, 1 - rank)
    g = e.groupby("member_id")
    sk = pd.DataFrame({
        "member": g["member"].first(), "party": g["party"].first(), "chamber": g["chamber"].first(),
        "events": g.size(), "buys": g["signal_direction"].apply(lambda s: (s > 0).sum()),
        "raw_skill": g["signed_rank"].mean(), "first_trade": g["traded_date"].min(),
        "last_trade": g["traded_date"].max(), "high_activity_share": g["high_activity_member"].mean(),
    })
    sk = sk[sk["events"] >= min_events]
    noise_var = e["signed_rank"].var()  # ~1/12 for uniform ranks
    between = max(sk["raw_skill"].var() - (noise_var / sk["events"]).mean(), 1e-6)
    k = noise_var / between
    sk["shrinkage_k"] = k
    sk["skill"] = 0.5 + (sk["raw_skill"] - 0.5) * sk["events"] / (sk["events"] + k)
    sk["skill_se"] = np.sqrt(noise_var / sk["events"])
    sk["skill_z"] = (sk["raw_skill"] - 0.5) / sk["skill_se"]
    early = e[e["traded_date"].dt.year < split_year].groupby("member_id")["signed_rank"].agg(["mean", "size"])
    late = e[e["traded_date"].dt.year >= split_year].groupby("member_id")["signed_rank"].agg(["mean", "size"])
    both = early.join(late, lsuffix="_early", rsuffix="_late", how="inner")
    both = both[(both["size_early"] >= min_events) & (both["size_late"] >= min_events)]
    persistence = {
        "members": len(both),
        "spearman": float(both["mean_early"].corr(both["mean_late"], method="spearman")) if len(both) > 3 else np.nan,
        "pearson": float(both["mean_early"].corr(both["mean_late"])) if len(both) > 3 else np.nan,
        "between_member_sd": float(np.sqrt(between)),
        "shrinkage_k": float(k),
    }
    return sk.sort_values("skill", ascending=False), persistence


# ------------------------------------------------------------------ 5b. stock-level congressional flow
def congress_flow_at(ev: pd.DataFrame, tickers: pd.Series, dates: pd.Series,
                     window_days: int = 90, activity_days: int = 365) -> pd.DataFrame:
    """Point-in-time stock-level congressional features for (ticker, date).

    Uses qualified events *disclosed strictly before* each date:
      net_members_90d  distinct members net buying (buyers - sellers)
      buy_share_90d    buys / (buys + sells) among events
      n_events_365d    congressional activity in the ticker (popularity)
    """
    q = ev[qualified_mask(ev)][["ticker", "public_date", "member_id", "signal_direction"]]
    q = q.sort_values("public_date")
    tickers = pd.Series(tickers).reset_index(drop=True)
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    out = pd.DataFrame(index=tickers.index, columns=["net_members_90d", "buy_share_90d", "n_events_365d"],
                       dtype=float)
    groups = {t: g for t, g in q.groupby("ticker")}
    for t, idx in tickers.groupby(tickers).indices.items():
        g = groups.get(t)
        if g is None:
            out.loc[idx, :] = [0.0, np.nan, 0.0]
            continue
        pub = g["public_date"].to_numpy()
        d = dates.iloc[idx].to_numpy()
        hi = np.searchsorted(pub, d, side="left")
        lo90 = np.searchsorted(pub, d - np.timedelta64(window_days, "D"), side="left")
        lo365 = np.searchsorted(pub, d - np.timedelta64(activity_days, "D"), side="left")
        mem, sd = g["member_id"].to_numpy(), g["signal_direction"].to_numpy()
        vals = []
        for a, b, c in zip(lo90, hi, lo365):
            m, s = mem[a:b], sd[a:b]
            buyers, sellers = set(m[s > 0]), set(m[s < 0])
            nb, ns = (s > 0).sum(), (s < 0).sum()
            vals.append([len(buyers) - len(sellers), nb / (nb + ns) if nb + ns else np.nan, b - c])
        out.loc[idx, :] = np.array(vals, dtype=float)
    return out


def stock_flow_test(ev: pd.DataFrame, trades: pd.DataFrame, start: str = "2015-01-01") -> dict:
    """Does trailing congressional net buying in a stock predict its ER?

    Cross-section = all congressional price probes (ticker, trade date).
    This is the direct test of the screen's congressional signal.
    """
    probe = ERProbe(trades[trades["valid_ticker"]]).table
    p = probe[probe["date"] >= start].reset_index(drop=True)
    f = congress_flow_at(ev, p["ticker"], p["date"])
    p = pd.concat([p, f], axis=1)
    p["cohort"] = p["date"].dt.to_period("M").dt.start_time
    p["target"] = cohort_percentile(p, "er", "cohort")
    p["log_activity"] = np.log1p(p["n_events_365d"])
    p["net_buy_sign"] = np.sign(p["net_members_90d"])
    rows = []
    for fcol in ["net_members_90d", "net_buy_sign", "buy_share_90d", "log_activity"]:
        ic = rank_ic(p, fcol, "target", "cohort", min_obs=30)
        rows.append({"feature": fcol, **ic_summary(ic, lags=12)})
    fm = fama_macbeth(p.dropna(subset=["target", "net_members_90d", "log_activity"]), "target",
                      ["net_members_90d", "log_activity"], "cohort", min_obs=50, lags=12)
    return {"ic": pd.DataFrame(rows).set_index("feature"), "fama_macbeth": fm, "n_probes": len(p), "panel": p}


def instrument_breakdown(ev: pd.DataFrame, cohort: str = "trade_month") -> pd.DataFrame:
    """Mean within-cohort ER percentile (signed so that >0.5 = good call) for
    special instruments: call buys, put buys (Molk & Partnoy 2024 'negative
    trading'), short sales, full vs partial sales."""
    e = ev[ev["excess_return"].notna() & ~ev["non_discretionary"] & ev["valid_ticker"]].copy() \
        if "valid_ticker" in ev else ev[ev["excess_return"].notna() & ~ev["non_discretionary"]].copy()
    e[cohort] = e["traded_date"].dt.to_period("M").dt.start_time
    e["rank"] = cohort_percentile(e, "excess_return", cohort)
    e["good_call"] = np.where(e["signal_direction"] > 0, e["rank"], 1 - e["rank"])
    groups = {
        "Stock purchases": (e["asset_class"] == "stock") & (e["direction"] == 1),
        "Stock sales (full)": (e["asset_class"] == "stock") & (e["direction"] == -1) & e["sale_full"],
        "Stock sales (partial/unspecified)": (e["asset_class"] == "stock") & (e["direction"] == -1) & ~e["sale_full"],
        "Call option purchases": (e["option_type"] == "call") & (e["direction"] == 1),
        "Put option purchases": (e["option_type"] == "put") & (e["direction"] == 1),
        "Short sales": e["short_sale"],
    }
    rows = []
    for name, m in groups.items():
        g = e[m]
        if len(g) < 10:
            continue
        rows.append({"instrument": name, "events": len(g), "members": g["member_id"].nunique(),
                     "mean_good_call_pctile": g["good_call"].mean(),
                     "t_vs_0.5": (g["good_call"].mean() - 0.5) / (g["good_call"].std() / np.sqrt(len(g))),
                     "median_er_pct": g["excess_return"].median()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 6. WSB attention
def wsb_attention_test(trades: pd.DataFrame, panel: dict[str, pd.DataFrame], ambiguous: set[str],
                       cohort_freq: str = "W") -> dict:
    """Cross-section of congress price probes inside the WSB sample window.

    For every (ticker, date) probe we look up WSB features as of date-1 and
    test whether they predict the within-week rank of the ER to T.
    """
    from .wsb import features_at

    probe = ERProbe(trades[trades["valid_ticker"]]).table
    start, end = panel["mentions"].index.min() + pd.Timedelta(days=35), panel["mentions"].index.max()
    p = probe[(probe["date"] >= start) & (probe["date"] <= end) & ~probe["ticker"].isin(ambiguous)].copy()
    p = p.reset_index(drop=True)
    f = features_at(panel, p["ticker"], p["date"], lag_days=1)
    p = pd.concat([p, f], axis=1)
    p["cohort"] = p["date"].dt.to_period(cohort_freq).dt.start_time
    p["target"] = cohort_percentile(p, "er", "cohort")
    p["mentioned_7d"] = (p["mentions_7d"] > 0).astype(float)
    p["log_mentions_7d"] = np.log1p(p["mentions_7d"])
    feats = ["mentioned_7d", "log_mentions_7d", "abn_attention_7d", "sentiment_7d", "call_put_7d", "hype_7d"]
    rows = []
    for fcol in feats:
        ic = rank_ic(p, fcol, "target", "cohort", min_obs=20)
        rows.append({"feature": fcol, **ic_summary(ic, lags=26, periods_per_year=52)})
    # among mentioned stocks only: is an attention *spike* good or bad news?
    m = p[p["mentions_7d"] > 0].copy()
    m["target_m"] = cohort_percentile(m, "er", "cohort")
    for fcol in ["abn_attention_7d", "log_mentions_7d", "hype_7d", "call_put_7d", "sentiment_7d"]:
        ic = rank_ic(m, fcol, "target_m", "cohort", min_obs=15)
        rows.append({"feature": f"{fcol} | mentioned only", **ic_summary(ic, lags=26, periods_per_year=52)})
    # spike effect controlling for the level of attention (popularity)
    mz = m.copy()
    for fcol in ["abn_attention_7d", "log_mentions_7d"]:
        g = mz.groupby("cohort")[fcol]
        mz[fcol] = (mz[fcol] - g.transform("mean")) / g.transform("std")
    fm_m = fama_macbeth(mz.dropna(subset=["abn_attention_7d", "log_mentions_7d", "target_m"]), "target_m",
                        ["abn_attention_7d", "log_mentions_7d"], "cohort", min_obs=15, lags=26)
    # quintiles of abnormal attention among mentioned stocks
    m["attn_q"] = m.groupby("cohort")["abn_attention_7d"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) if len(s) >= 10 else np.nan)
    quint = m.groupby("attn_q")["target"].agg(["mean", "count"])
    unmentioned = p.loc[p["mentions_7d"] == 0, "target"].agg(["mean", "count"])
    return {"ic": pd.DataFrame(rows).set_index("feature"), "quintiles": quint, "fm_mentioned": fm_m,
            "unmentioned": unmentioned, "n_probes": len(p), "n_mentioned": len(m), "panel": p}


# ------------------------------------------------------------------ 7. lobbying (exploratory)
def lobbying_test(trades: pd.DataFrame, lob: pd.DataFrame) -> dict:
    """Probes dated after each quarterly filing wave vs lobbying spend known
    at that date. Horizon < 1 year; exploratory only (spend ~ firm size)."""
    from .lobbying import quarterly_spend

    probe = ERProbe(trades[trades["valid_ticker"]]).table
    first_wave = lob["filed_at"].min() + pd.Timedelta(days=25)
    p = probe[probe["date"] >= first_wave].copy()
    lob = lob.sort_values("filed_at")
    # spend known at date d = ORIGINAL reports filed before d (amendments filed
    # later are ignored to stay point-in-time), trailing 4 quarters
    q = quarterly_spend(lob, amendments="first").merge(
        lob.groupby(["ticker", "report_quarter"])["filed_at"].max().rename("known_from").reset_index()
        .rename(columns={"report_quarter": "quarter"}), on=["ticker", "quarter"])
    vals = []
    for d, g in p.groupby("date"):
        known = q[q["known_from"] < d]
        latest = known["quarter"].max() if len(known) else None
        if latest is None:
            vals.append(pd.Series(np.nan, index=g.index))
            continue
        k = known[known["quarter"] > latest - 4].groupby("ticker")["spend"].sum()
        vals.append(g["ticker"].map(k))
    p["lobby_ttm"] = pd.concat(vals).reindex(p.index)
    p["lobbies"] = p["lobby_ttm"].notna().astype(float)
    p["log_lobby"] = np.log1p(p["lobby_ttm"].fillna(0.0))
    p["cohort"] = p["date"].dt.to_period("W").dt.start_time
    p["target"] = cohort_percentile(p, "er", "cohort")
    act = trades.groupby("ticker").size()
    p["log_congress_activity"] = np.log1p(p["ticker"].map(act))
    rows = []
    for fcol in ["lobbies", "log_lobby", "log_congress_activity"]:
        ic = rank_ic(p, fcol, "target", "cohort", min_obs=20)
        rows.append({"feature": fcol, **ic_summary(ic, lags=8, periods_per_year=52)})
    fm = fama_macbeth(p.dropna(subset=["target"]), "target", ["log_lobby", "log_congress_activity"],
                      "cohort", min_obs=30, lags=8)
    return {"ic": pd.DataFrame(rows).set_index("feature"), "fama_macbeth": fm, "n_probes": len(p), "panel": p}
