"""End-to-end pipeline: data -> research evidence -> figures -> screen.

`run_research()` needs only the Quiver exports.
`run_price_backtests()` additionally needs daily prices (yfinance or your own).
All outputs go to outputs/ (tables as CSV, figures as PNG, results.json).
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from . import contracts as C
from . import lobbying as L
from . import plots as P
from . import research as R
from . import timing as T
from . import wsb as W
from .config import SETTINGS
from .congress import build_congress_events, clean_trades, qualified_mask
from .loaders import DatasetNotFound, load_raw
from .screen import build_screen, screen_markdown

log = logging.getLogger("capitol_alpha")


def _jsonable(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def load_events(use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = SETTINGS.paths.ensure()
    raw = load_raw("congress")
    trades = clean_trades(raw)
    cache = paths.interim / "events.parquet"
    src_rows = len(raw)
    if use_cache and cache.exists():
        ev = pd.read_parquet(cache)
        if ev.attrs.get("src_rows") == src_rows or ev["n_lines"].sum() == (trades["direction"] != 0).sum():
            return trades, ev
    ev = build_congress_events(raw)
    ev.to_parquet(cache)
    return trades, ev


def run_research(make_figures: bool = True) -> dict:
    t0 = time.time()
    paths = SETTINGS.paths.ensure()
    tab, fig = paths.tables, paths.figures
    res: dict = {}

    trades, ev = load_events()
    ev["valid_ticker"] = ev["ticker"].str.match(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")
    asof = trades["er_asof"].iloc[0]
    res["er_asof"] = asof
    res["congress"] = {
        "rows": len(trades), "events": len(ev), "members": int(trades["member_id"].nunique()),
        "tickers": int(trades["ticker"].nunique()),
        "first_trade": trades["traded_date"].min(), "last_filing": trades["filed_date"].max(),
        "share_top2_members": float(trades["member"].value_counts(normalize=True).head(2).sum()),
        "median_filing_lag": float(trades["filing_lag_days"].median()),
        "share_late": float((trades["filing_lag_days"] > 45).mean()),
        "share_non_discretionary": float(trades["non_discretionary"].mean()),
        "asset_classes": trades["asset_class"].value_counts().to_dict(),
        "qualified_events": int(qualified_mask(ev).sum()),
        "share_high_activity_events": float(ev["high_activity_member"].mean()),
        "er_missing_share": float(trades["excess_return"].isna().mean()),
    }
    log.info("events built (%.0fs)", time.time() - t0)

    # 1-2. levels & spreads
    levels = R.level_summary(ev)
    levels.to_csv(tab / "congress_levels_by_horizon.csv", index=False)
    spreads = R.spread_table(ev)
    spreads.to_csv(tab / "congress_buy_sell_spread.csv", index=False)
    full = R.buy_sell_spread(ev)
    full["series"].to_csv(tab / "congress_spread_weekly.csv")
    res["spread_all"] = {k: v for k, v in full.items() if k != "series"}

    # 3. copy trade
    evp = R.attach_disclosure_probe(ev, trades)
    copy = R.copy_trade_comparison(evp)
    copy.to_csv(tab / "congress_copy_trade.csv", index=False)
    res["probe_coverage"] = float(evp["er_public"].notna().mean())

    # 4. features
    fr_b, fr_s = R.feature_regressions(ev, 1), R.feature_regressions(ev, -1)
    for name, fr in [("buys", fr_b), ("sells", fr_s)]:
        fr["ic"].to_csv(tab / f"congress_feature_ic_{name}.csv")
        fr["fama_macbeth"].to_csv(tab / f"congress_feature_fm_{name}.csv")
    allp = pd.concat([fr_b["ic"]["ic_p"].add_prefix("buy:"), fr_s["ic"]["ic_p"].add_prefix("sell:")])
    res["bh_significant_features"] = list(R.benjamini_hochberg(allp, 0.10).loc[lambda s: s].index)

    inst = R.instrument_breakdown(ev)
    inst.to_csv(tab / "congress_instruments.csv", index=False)

    # 5. member skill & stock-level flow
    skill, pers = R.member_skill(ev)
    skill.to_csv(tab / "congress_member_skill.csv")
    res["member_persistence"] = pers
    flow = R.stock_flow_test(ev, trades)
    flow["ic"].to_csv(tab / "stock_flow_ic.csv")
    flow["fama_macbeth"].to_csv(tab / "stock_flow_fm.csv")
    res["stock_flow"] = {"ic": flow["ic"].to_dict("index"), "fm": flow["fama_macbeth"].to_dict("index"),
                         "n_probes": flow["n_probes"]}
    fp = flow["panel"]
    top10 = fp.groupby("ticker").size().sort_values(ascending=False).index[:10]
    q = fp[~fp["ticker"].isin(top10)].copy()
    q["target"] = R.cohort_percentile(q, "er", "cohort")
    res["activity_ic_ex_top10"] = R.ic_summary(R.rank_ic(q, "log_activity", "target", "cohort", 30), lags=12)
    by_year = {int(y): float(R.rank_ic(g, "log_activity", "target", "cohort", 30).mean())
               for y, g in fp.groupby(fp["date"].dt.year)}
    res["activity_ic_by_year"] = by_year

    # 6. WSB & sentiment
    wsb_res, fg = None, None
    try:
        wraw = W.clean_wsb(load_raw("wsb"))
        qual = W.ticker_quality(wraw)
        qual[qual["ambiguous"]].to_csv(tab / "wsb_ambiguous_tickers.csv")
        amb = set(qual.index[qual["ambiguous"]])
        panel = W.attention_panel(wraw, exclude=amb)
        wsb_res = R.wsb_attention_test(trades, panel, amb)
        wsb_res["ic"].to_csv(tab / "wsb_attention_ic.csv")
        wsb_res["fm_mentioned"].to_csv(tab / "wsb_spike_fm_mentioned.csv")
        res["wsb"] = {"ic": wsb_res["ic"].to_dict("index"), "n_probes": wsb_res["n_probes"],
                      "n_mentioned": wsb_res["n_mentioned"], "fm_mentioned": wsb_res["fm_mentioned"].to_dict("index"),
                      "n_ambiguous": len(amb), "quintiles": wsb_res["quintiles"]["mean"].to_dict(),
                      "unmentioned": float(wsb_res["unmentioned"]["mean"])}
    except DatasetNotFound:
        wraw = None
    try:
        fg = T.clean_fear_greed(load_raw("fear_greed"))
        fgf = T.fear_greed_features(fg)
        res["fear_greed"] = {"last_date": fg.index.max(), "last_value": float(fg.iloc[-1]),
                             "regime_share": fgf["regime"].value_counts(normalize=True).to_dict()}
    except DatasetNotFound:
        pass
    flowm = T.congress_net_buying(ev[qualified_mask(ev) & (ev["asset_class"] == "stock")])
    flowm.to_csv(tab / "congress_monthly_net_buying.csv")

    # 7. lobbying & contracts
    lob = con = None
    try:
        lob = L.clean_lobbying(load_raw("lobbying"))
        names = trades.dropna(subset=["company"]).groupby("ticker")["company"].agg(lambda s: s.value_counts().index[0])
        lob = L.audit_ticker_mapping(lob, names)
        sus = lob[lob["mapping_suspect"]][["ticker", "Client", "ref_name", "name_score"]].drop_duplicates("Client")
        sus.to_csv(tab / "lobbying_mapping_suspects.csv", index=False)
        lt = R.lobbying_test(trades, lob)
        lt["ic"].to_csv(tab / "lobbying_ic.csv")
        lt["fama_macbeth"].to_csv(tab / "lobbying_fm.csv")
        res["lobbying"] = {
            "rows": len(lob), "tickers": int(lob["ticker"].nunique()), "self_filed_share": float(lob["self_filed"].mean()),
            "zero_amount_share": float((lob["amount"] == 0).mean()),
            "suspect_share": float(lob.loc[lob["name_score"].notna(), "mapping_suspect"].mean()),
            "ic": lt["ic"].to_dict("index"), "fm": lt["fama_macbeth"].to_dict("index"), "n_probes": lt["n_probes"],
        }
    except DatasetNotFound:
        pass
    try:
        con = C.clean_contracts(load_raw("contracts"))
        con.groupby("category")["amount"].agg(["size", "sum"]).to_csv(tab / "contracts_by_category.csv")
        res["contracts"] = {"rows": len(con), "tickers": int(con["ticker"].nunique()),
                            "total_usd": float(con["amount"].sum()), "zero_share": float(con["zero_dollar"].mean()),
                            "routine_share": float(con["routine"].mean()),
                            "gsa_share": float((con["agency"] == "General Services Administration").mean())}
    except DatasetNotFound:
        pass

    # 8. screen
    scr, meta = build_screen(events=ev, skill=skill["skill"])
    scr.to_csv(paths.outputs / "screen_latest.csv")
    (paths.outputs / "screen_snapshot.md").write_text(screen_markdown(scr, meta["asof"]))
    res["screen"] = {"asof": meta["asof"], "n_tickers": meta["n_tickers"], "weights": meta["weights"],
                     "top10": list(scr.index[:10])}
    recent = ev[qualified_mask(ev) & (ev["public_date"] > meta["asof"] - pd.Timedelta(days=30))]
    recent.sort_values("public_date", ascending=False)[
        ["public_date", "traded_date", "member", "party", "chamber", "ticker", "company", "signal_direction",
         "asset_class", "amount_low", "amount_mid", "filing_lag_days", "high_activity_member"]
    ].to_csv(tab / "congress_recent_30d.csv", index=False)

    # 9. figures
    if make_figures:
        ranges = {k: v for k, v in meta["datasets"].items()}
        if fg is not None:
            ranges["fear_greed"] = (fg.index.min(), fg.index.max())
        P.coverage(ranges, fig / "01_coverage.png")
        P.congress_activity(trades, ev, fig / "02_congress_activity.png")
        P.filing_lag(trades, fig / "03_filing_lag.png")
        P.level_by_horizon(levels, fig / "04_levels_by_horizon.png")
        P.spread_timeseries(full["series"], fig / "05_buy_sell_spread.png",
                            "Stocks Congress buys vs stocks it sells: no persistent edge",
                            f"Within-week percentile of excess return; mean {full['mean_spread'] * 100:+.2f} pts, "
                            f"t = {full['t_nw']:.2f} (Newey-West, 26 lags)")
        P.feature_ic(fr_b["ic"], fr_s["ic"], fig / "06_feature_ic.png")
        P.flow_buckets(fp, fig / "07_stock_flow.png")
        P.member_funnel(skill, fig / "08_member_skill.png",
                        ["Pelosi", "Tuberville", "Khanna", "McCaul", "Greene", "Gottheimer", "Mark Green"],
                        pers["spearman"])
        P.copy_trade(copy, fig / "09_copy_trade.png")
        if wraw is not None and fg is not None:
            P.wsb_overview(wraw, fg, fig / "10_wsb_overview.png")
        if wsb_res is not None:
            P.wsb_quintiles(wsb_res, fig / "11_wsb_quintiles.png")
        if lob is not None:
            qs = L.quarterly_spend(lob)
            last4 = sorted(qs["quarter"].unique())[-4:]
            P.lobbying_overview(lob[~lob["superseded"]], qs[qs["quarter"].isin(last4)], fig / "12_lobbying.png")
        if con is not None:
            P.contracts_overview(con, fig / "13_contracts.png")
        P.screen_top(scr, meta["weights"], fig / "14_screen_top.png")

    res["runtime_s"] = time.time() - t0
    (paths.outputs / "results.json").write_text(json.dumps(_jsonable(res), indent=2, default=str))
    return res


# ---------------------------------------------------------------------- prices
def run_price_backtests(provider, start: str = "2015-01-01", hold_days: tuple[int, ...] = (21, 63, 126),
                        cost_bps: float = 10.0, factors: pd.DataFrame | None = None) -> dict:
    """Event studies + calendar-time portfolios from the disclosure date.

    provider: a prices.PriceProvider (e.g. YFinanceProvider()).
    """
    from . import backtest as B

    paths = SETTINGS.paths.ensure()
    trades, ev = load_events()
    q = ev[qualified_mask(ev) & (ev["asset_class"] == "stock") & (ev["public_date"] >= start)].copy()
    q = q[q["ticker"].str.match(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")]
    tickers = sorted(set(q["ticker"]) | {"SPY"})
    px = provider.get(tickers, pd.Timestamp(start) - pd.Timedelta(days=10), pd.Timestamp.today())
    if px.empty or "SPY" not in px:
        raise RuntimeError("No prices returned (is the price source reachable?)")
    out: dict = {"coverage": float(q["ticker"].isin(px.columns).mean())}

    bhar = B.event_study(q, px)
    subsets = {"buys": q["signal_direction"] > 0, "sells": q["signal_direction"] < 0,
               "buys_opportunistic": (q["signal_direction"] > 0) & ~q["high_activity_member"],
               "buys_clustered": (q["signal_direction"] > 0) & (q["n_other_buyers_30d"] >= 1),
               "buys_large": (q["signal_direction"] > 0) & (q["amount_low"] >= 50_001)}
    es = {}
    for name, m in subsets.items():
        s = B.summarize_event_study(bhar[m], q.loc[m, "public_date"])
        s.to_csv(paths.tables / f"prices_event_study_{name}.csv")
        es[name] = s.to_dict("index")
    out["event_study"] = es

    ports = {}
    for h in hold_days:
        pb = B.calendar_time_portfolio(q[q["signal_direction"] > 0], px, hold_days=h, cost_bps=cost_bps)
        ps = B.calendar_time_portfolio(q[q["signal_direction"] < 0], px, hold_days=h, cost_bps=cost_bps)
        out[f"hold_{h}"] = {"buys": B.portfolio_report(pb, px, factors=factors),
                            "sells": B.portfolio_report(ps, px, factors=factors)}
        ls = B.long_short(pb, ps)
        from .evaluation import deflated_sharpe_ratio, performance_stats
        out[f"hold_{h}"]["long_short"] = {**performance_stats(ls),
                                          "dsr": deflated_sharpe_ratio(ls, n_trials=len(hold_days) * 3)}
        ports[h] = (pb, ps)
    h = hold_days[len(hold_days) // 2]
    pb, ps = ports[h]
    spy = px["SPY"].pct_change(fill_method=None)
    idx = pb.index[pb["invested"]]
    P.backtest_equity({"Congress buys (net of costs)": pb.loc[idx, "net"],
                       "Congress sells": ps.loc[idx, "net"], "SPY": spy.reindex(idx)},
                      paths.figures / "20_backtest_equity.png",
                      f"Calendar-time portfolios, {h}-day hold from disclosure, {cost_bps:.0f} bps costs")

    # market-timing overlay
    try:
        fg = T.clean_fear_greed(load_raw("fear_greed"))
        fgf = T.fear_greed_features(fg)
    except DatasetNotFound:
        fgf = None
    flowm = T.congress_net_buying(ev[qualified_mask(ev) & (ev["asset_class"] == "stock")])
    expo = T.exposure_overlay(fgf, flowm, spy.dropna().index)
    out["timing_overlay"] = T.evaluate_overlay(expo, spy.dropna()).to_dict()
    (paths.outputs / "results_prices.json").write_text(json.dumps(_jsonable(out), indent=2, default=str))
    return out
