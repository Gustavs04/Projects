"""The stock screen: one row per ticker with a full breakdown of how the
stock is being traded, lobbied for and contracted by government, plus the
composite model score and plain-language notes.

All features are point-in-time as of `asof` (only data public on or before
that date is used).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contracts as C
from . import lobbying as L
from . import wsb as W
from .config import SETTINGS
from .congress import build_congress_events, clean_trades, qualified_mask
from .loaders import DatasetNotFound, load_raw
from .model import CompositeScore
from .text import display_company


def congress_ticker_features(ev: pd.DataFrame, asof: pd.Timestamp, skill: pd.Series | None = None) -> pd.DataFrame:
    p = SETTINGS.screen
    q = ev[qualified_mask(ev) & ev["public_date"].le(asof)].copy()
    q = q[q["asset_class"].isin(["stock", "option"])]
    feats = {}
    for w in p.windows_days:
        d = q[q["public_date"] > asof - pd.Timedelta(days=w)]
        buys, sells = d[d["signal_direction"] > 0], d[d["signal_direction"] < 0]
        g_b, g_s = buys.groupby("ticker"), sells.groupby("ticker")
        feats[f"buys_{w}d"] = g_b.size()
        feats[f"sells_{w}d"] = g_s.size()
        feats[f"buyers_{w}d"] = g_b["member_id"].nunique()
        feats[f"sellers_{w}d"] = g_s["member_id"].nunique()
        feats[f"buy_usd_{w}d"] = g_b["amount_mid"].sum()
        feats[f"sell_usd_{w}d"] = g_s["amount_mid"].sum()
    f = pd.DataFrame(feats).fillna(0)
    for w in p.windows_days:
        f[f"net_members_{w}d"] = f[f"buyers_{w}d"] - f[f"sellers_{w}d"]
    y = q[q["public_date"] > asof - pd.Timedelta(days=365)]
    f["congress_events_365d"] = y.groupby("ticker").size().reindex(f.index).fillna(0)
    f["congress_members_365d"] = y.groupby("ticker")["member_id"].nunique().reindex(f.index).fillna(0)

    # Decayed, weighted net flow (displayed; zero weight in the composite).
    age = (asof - y["public_date"]).dt.days
    decay = 0.5 ** (age / p.signal_half_life_days)
    member_w = np.where(y["high_activity_member"] | (y["cmp_class"] == "routine"), p.routine_member_weight, 1.0)
    size_w = np.log10(y["amount_mid"].clip(lower=1000)) - 2.0  # $1k-15k -> ~1.9
    y = y.assign(flow=y["signal_direction"] * decay * member_w * size_w)
    f["congress_net_flow"] = y.groupby("ticker")["flow"].sum().reindex(f.index).fillna(0)

    b90 = q[(q["public_date"] > asof - pd.Timedelta(days=90)) & (q["signal_direction"] > 0)]
    bip = b90.groupby("ticker")["party"].agg(lambda s: bool({"D", "R"} <= set(s)))
    f["bipartisan_buying_90d"] = bip.reindex(f.index).fillna(False).astype(bool)
    last = q.sort_values("public_date").groupby("ticker").tail(1).set_index("ticker")
    f["last_disclosure"] = last["public_date"].reindex(f.index)
    f["last_trade_side"] = last["signal_direction"].map({1: "buy", -1: "sell"}).reindex(f.index)
    f["median_filing_lag_365d"] = y.groupby("ticker")["filing_lag_days"].median().reindex(f.index)
    top = (b90.groupby(["ticker", "member"])["amount_mid"].sum().reset_index()
           .sort_values(["ticker", "amount_mid"], ascending=[True, False]))
    f["top_buyers_90d"] = top.groupby("ticker")["member"].agg(lambda s: ", ".join(s.head(3))).reindex(f.index)
    s90 = q[(q["public_date"] > asof - pd.Timedelta(days=90)) & (q["signal_direction"] < 0)]
    topS = (s90.groupby(["ticker", "member"])["amount_mid"].sum().reset_index()
            .sort_values(["ticker", "amount_mid"], ascending=[True, False]))
    f["top_sellers_90d"] = topS.groupby("ticker")["member"].agg(lambda s: ", ".join(s.head(3))).reindex(f.index)
    if skill is not None:
        b90s = b90.assign(sk=b90["member_id"].map(skill))
        f["buyer_track_record_90d"] = b90s.groupby("ticker")["sk"].mean().reindex(f.index)
    return f


def screen_markdown(scr: pd.DataFrame, asof: pd.Timestamp, n_top: int = 25, n_bottom: int = 10) -> str:
    """Human-readable snapshot of the screen (written to outputs/screen_snapshot.md)."""
    def usd(x):
        return "" if pd.isna(x) or x == 0 else (f"${x / 1e6:,.1f}m" if x >= 1e6 else f"${x / 1e3:,.0f}k")

    def n(x):
        return 0 if x is None or pd.isna(x) else int(x)

    def table(df):
        lines = ["| # | Ticker | Company | Score | Pctile | Congress events 365d | Buyers / sellers 90d "
                 "| Lobbying TTM | Contracts 30d | Notes |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for i, (t, r) in enumerate(df.iterrows(), 1):
            lines.append(
                f"| {i} | {t} | {str(r.get('company', ''))[:32]} | {r['score']:.2f} | {100 * r['score_pctile']:.0f} "
                f"| {n(r.get('congress_events_365d'))} | {n(r.get('buyers_90d'))} / "
                f"{n(r.get('sellers_90d'))} | {usd(r.get('lobby_spend_ttm'))} "
                f"| {usd(r.get('contract_amount_nonroutine'))} | {str(r.get('notes', '') or '')[:90]} |")
        return "\n".join(lines)

    out = [f"# Screen snapshot - as of {pd.Timestamp(asof):%Y-%m-%d}",
           f"{len(scr)} stocks with government activity. Score = 0.4 x congressional breadth + 0.4 x lobbying "
           "intensity + 0.2 x contract flow - 0.15 x WSB attention spike (rank-normal scores; WSB only when its "
           "data is < 45 days old). Net congressional buying is shown in `screen_latest.csv` but carries zero "
           "weight (no predictive evidence). Not investment advice.",
           f"\n## Top {n_top} (model view: overweight candidates)\n", table(scr.head(n_top)),
           f"\n## Bottom {n_bottom} (model view: underweight)\n", table(scr.tail(n_bottom).iloc[::-1])]
    return "\n".join(out)


def _notes(r: pd.Series) -> str:
    n = []
    if r.get("buyers_90d", 0) >= 2 and r.get("bipartisan_buying_90d", False):
        n.append("bipartisan congressional buying")
    elif r.get("net_members_90d", 0) >= 2:
        n.append("several members buying")
    if r.get("net_members_90d", 0) <= -2:
        n.append("several members selling")
    if r.get("lobby_spend_growth", 0) > np.log(2):
        n.append("lobbying spend doubled vs prior quarters")
    if r.get("contract_amount_nonroutine", 0) >= 10e6:
        n.append(f"${r['contract_amount_nonroutine'] / 1e6:,.0f}m new federal awards (30d)")
    if isinstance(r.get("lobby_hot_topics"), str) and r["lobby_hot_topics"]:
        n.append("lobbying on: " + r["lobby_hot_topics"].replace("_", " "))
    if r.get("lobby_mapping_suspect_share", 0) > 0.5:
        n.append("CHECK lobbying ticker match")
    return "; ".join(n)


def build_screen(asof: str | pd.Timestamp | None = None, weights: dict | None = None,
                 skill: pd.Series | None = None, events: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Assemble the full screen. Returns (screen, metadata)."""
    meta: dict = {"datasets": {}}
    raw_c = load_raw("congress")
    trades = clean_trades(raw_c)
    ev = events if events is not None else build_congress_events(raw_c)
    asof = pd.Timestamp(asof) if asof is not None else trades["public_date"].max().normalize()
    meta["asof"] = asof
    meta["datasets"]["congress"] = (trades["traded_date"].min(), trades["public_date"].max())

    cf = congress_ticker_features(ev, asof, skill)
    fund_tickers = set(ev.loc[ev["asset_class"] == "fund", "ticker"])
    names = trades.dropna(subset=["company"]).groupby("ticker")["company"].agg(lambda s: s.value_counts().index[0])

    parts = [cf]
    try:
        lob = L.clean_lobbying(load_raw("lobbying"))
        lob = L.audit_ticker_mapping(lob, names)
        lf = L.ticker_features(lob, asof)
        lf["lobby_mapping_suspect_share"] = lob.groupby("ticker")["mapping_suspect"].mean().reindex(lf.index)
        parts.append(lf)
        meta["datasets"]["lobbying"] = (lob["filed_at"].min(), lob["filed_at"].max())
        names = names.combine_first(lob.groupby("ticker")["Client"].first())
    except DatasetNotFound:
        pass
    try:
        con = C.clean_contracts(load_raw("contracts"))
        parts.append(C.ticker_features(con, asof))
        meta["datasets"]["contracts"] = (con["date"].min(), con["date"].max())
    except DatasetNotFound:
        pass
    try:
        wraw = W.clean_wsb(load_raw("wsb"))
        qual = W.ticker_quality(wraw)
        amb = set(qual.index[qual["ambiguous"]])
        panel = W.attention_panel(wraw, exclude=amb)
        wsb_date = min(asof, panel["mentions"].index.max())
        cols = ["mentions_7d", "abn_attention_7d", "sentiment_7d", "call_put_7d", "hype_7d"]
        wf = pd.DataFrame({c: panel[c].loc[wsb_date] for c in cols})
        wf = wf[wf["mentions_7d"] > 0].add_prefix("wsb_")
        wf["wsb_asof"] = wsb_date
        wf["wsb_stale_days"] = (asof - wsb_date).days
        parts.append(wf)
        meta["datasets"]["wsb"] = (wraw["date"].min(), wraw["date"].max())
    except DatasetNotFound:
        pass

    scr = pd.concat(parts, axis=1)
    scr.index.name = "ticker"
    # Universe = stocks with *government* activity; WSB alone does not qualify.
    gov_cols = [c for c in ("congress_events_365d", "lobby_spend_ttm", "contract_awards") if c in scr]
    scr = scr[scr[gov_cols].fillna(0).gt(0).any(axis=1) | scr.get("lobby_quarters_active", pd.Series(0, index=scr.index)).fillna(0).gt(0)]
    scr = scr[~scr.index.isin(fund_tickers)]
    scr = scr[scr.index.to_series().str.match(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")]
    scr.insert(0, "company", names.reindex(scr.index).map(display_company))

    comps = pd.DataFrame(index=scr.index)
    comps["congress_breadth"] = np.log1p(scr.get("congress_events_365d", pd.Series(0, index=scr.index)).fillna(0))
    comps["lobbying_intensity"] = np.log1p(scr.get("lobby_spend_ttm", pd.Series(0, index=scr.index)).fillna(0))
    comps["contract_flow"] = scr.get("log_contract_amount", pd.Series(0, index=scr.index)).fillna(0)
    comps["congress_net_flow"] = scr.get("congress_net_flow", pd.Series(0, index=scr.index)).fillna(0)
    stale = scr.get("wsb_stale_days", pd.Series(np.inf, index=scr.index)).fillna(np.inf)
    comps["wsb_attention"] = scr.get("wsb_abn_attention_7d", pd.Series(np.nan, index=scr.index)).where(
        stale <= SETTINGS.screen.staleness_days)

    model = CompositeScore(weights or CompositeScore().weights)
    sc = model.score(comps)
    scr = pd.concat([scr, sc], axis=1)
    scr["model_view"] = pd.cut(scr["score_pctile"], [0, 0.2, 0.8, 1.0], labels=["underweight", "neutral", "overweight"],
                               include_lowest=True)
    scr["notes"] = scr.apply(_notes, axis=1)
    scr = scr.sort_values("score", ascending=False)
    meta["n_tickers"] = len(scr)
    meta["weights"] = model.weights
    return scr, meta
