"""Cleaning, interpretation and point-in-time feature engineering for
congressional Periodic Transaction Reports (PTRs) exported by Quiver.

Pipeline
--------
raw rows  --clean_trades-->  one row per disclosed line item, typed & flagged
          --build_events-->  one row per (member, ticker, trade date, direction,
                             asset class) "event" (dedups multi-lot lines)
          --add_point_in_time_features--> member / ticker features that use only
                             information public at the event's disclosure date

Key interpretation decisions (see docs/DATA_DICTIONARY.md):
* The *public* date is the filing date (or Quiver's upload time when it is
  within a week of filing); the trade date is NOT tradable information.
* `excess_return` is Quiver's (stock return - SPY return) in percent, measured
  from the trade date to a common as-of date (the export date). It is a
  function of (Ticker, Traded) only -- verified in the data audit.
* Amounts are STOCK-Act bands; we keep lower bound, upper bound and midpoint.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import SETTINGS, CongressParams
from .text import (
    CALL_RE, FUND_NAME_RE, INVERSE_ETFS, MUTUAL_FUND_TICKER_RE, NON_DISCRETIONARY_RE,
    OPTION_RE, PUT_RE, RETIREMENT_RE, SHORT_RE, SPOUSE_RE, VALID_TICKER_RE, any_match,
)

OTHER_ASSET_TYPES = {
    "GS", "CT", "HN", "AB", "Corporate Bond", "Cryptocurrency", "PS", "OI", "OL", "RS", "SA", "OT",
}
OPTION_ASSET_TYPES = {"OP", "Stock Option"}
FUND_ASSET_TYPES = {"ET"}


# ------------------------------------------------------------------ parsing helpers
def parse_trade_size(value: object) -> tuple[float, float]:
    """Parse a STOCK-Act amount band into (low, high) USD.

    '$1,001 - $15,000' -> (1001, 15000); 'Over $50,000,000' -> (5e7, nan);
    '$94.91' -> (94.91, 94.91).
    """
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return (np.nan, np.nan)
    s = str(value)
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", s)]
    if not nums:
        return (np.nan, np.nan)
    if re.search(r"\bover\b", s, re.I):
        return (nums[0], np.nan)
    if len(nums) >= 2:
        lo, hi = sorted(nums[:2])
        return (lo, hi)
    return (nums[0], nums[0])


def normalize_ticker(t: pd.Series) -> pd.Series:
    return t.astype("string").str.strip().str.upper().str.replace("-", ".", regex=False)


def pretty_member_name(name: str) -> str:
    s = re.sub(r"\b(Mr|Mrs|Ms|Dr|Hon)\.?\s+", "", str(name)).strip()
    if "," in s:  # 'Perdue, David' -> 'David Perdue'; 'McConnell, A. Mitchell Jr.'
        last, first = [x.strip() for x in s.split(",", 1)]
        s = f"{first} {last}"
    return re.sub(r"\s+", " ", s)


# ------------------------------------------------------------------ cleaning
def clean_trades(raw: pd.DataFrame, params: CongressParams | None = None,
                 asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """Type, normalise and flag every disclosed line item."""
    p = params or SETTINGS.congress
    df = raw.copy()
    out = pd.DataFrame(index=df.index)

    out["ticker"] = normalize_ticker(df["Ticker"])
    out["company"] = df.get("Company", pd.Series(pd.NA, index=df.index)).astype("string")
    out["member_id"] = df["BioGuideID"].astype("string")
    names = df["Name"].astype("string").map(pretty_member_name)
    mode_name = names.groupby(out["member_id"]).agg(lambda s: s.value_counts().index[0])
    out["member"] = out["member_id"].map(mode_name)
    out["party"] = df["Party"].astype("string").str[0].str.upper()  # D / R / I / L
    out["chamber"] = df["Chamber"].astype("string")
    out["state"] = df.get("State", pd.Series(pd.NA, index=df.index)).astype("string")

    tx = df["Transaction"].astype("string").str.strip().str.lower()
    out["direction"] = np.select(
        [tx.str.startswith("purchase"), tx.str.startswith("sale")], [1, -1], 0
    ).astype(int)
    out["sale_type"] = np.select(
        [tx.eq("sale (full)"), tx.eq("sale (partial)"), tx.eq("sale")], ["full", "partial", "unspecified"], ""
    )

    sizes = df["Trade_Size_USD"].astype("string")
    size_map = {v: parse_trade_size(v) for v in sizes.dropna().unique()}
    lo_hi = sizes.map(lambda v: size_map.get(v, (np.nan, np.nan)))
    out["amount_low"] = lo_hi.map(lambda x: x[0]).astype(float)
    out["amount_high"] = lo_hi.map(lambda x: x[1]).astype(float)
    out["amount_mid"] = np.where(
        out["amount_high"].notna(), (out["amount_low"] + out["amount_high"]) / 2, out["amount_low"]
    )

    desc = df.get("Description", pd.Series(pd.NA, index=df.index)).astype("string").fillna("")
    comm = df.get("Comments", pd.Series(pd.NA, index=df.index)).astype("string").fillna("")
    sub = df.get("Subholding", pd.Series(pd.NA, index=df.index)).astype("string").fillna("")
    free_text = desc + " | " + comm + " | " + sub
    ttype = df.get("TickerType", pd.Series(pd.NA, index=df.index)).astype("string")

    # ---- asset class
    is_option = ttype.isin(OPTION_ASSET_TYPES) | any_match(desc, OPTION_RE)
    is_fund = (
        ttype.isin(FUND_ASSET_TYPES)
        | any_match(out["company"], FUND_NAME_RE)
        | out["ticker"].fillna("").str.match(MUTUAL_FUND_TICKER_RE)
        | out["ticker"].isin(INVERSE_ETFS)
    )
    valid = out["ticker"].fillna("").str.match(VALID_TICKER_RE)
    is_other = ttype.isin(OTHER_ASSET_TYPES) & ~is_fund & ~is_option
    out["valid_ticker"] = valid
    out["asset_class"] = np.select(
        [~valid, is_option, is_other, is_fund], ["other", "option", "other", "fund"], "stock"
    )
    out["option_type"] = np.select(
        [is_option & any_match(desc, PUT_RE), is_option & any_match(desc, CALL_RE)], ["put", "call"], ""
    )

    # ---- intent / discretion flags
    out["non_discretionary"] = any_match(free_text, NON_DISCRETIONARY_RE)
    out["retirement_account"] = any_match(free_text, RETIREMENT_RE)
    out["spouse_or_dependent"] = any_match(sub + " | " + desc, SPOUSE_RE)
    out["short_sale"] = (out["direction"] == -1) & any_match(desc, SHORT_RE)
    out["inverse_etf"] = out["ticker"].isin(INVERSE_ETFS)

    # Economic direction of the bet (+1 bullish, -1 bearish, 0 ambiguous):
    # * put purchase / short sale / inverse-ETF purchase are bearish
    #   ("negative trading", Molk & Partnoy 2024);
    # * option *sales* are ambiguous (closing vs writing) -> 0.
    signal_dir = out["direction"].copy()
    signal_dir[(out["asset_class"] == "option") & (out["direction"] == -1)] = 0
    signal_dir[(out["option_type"] == "put") & (out["direction"] == 1)] = -1
    signal_dir[out["inverse_etf"] & (out["direction"] == 1)] = -1
    signal_dir[out["inverse_etf"] & (out["direction"] == -1)] = 1
    out["signal_direction"] = signal_dir.astype(int)

    # ---- dates
    out["traded_date"] = pd.to_datetime(df["Traded"], errors="coerce")
    out["filed_date"] = pd.to_datetime(df["Filed"], errors="coerce")
    upload = pd.to_datetime(df.get("Quiver_Upload_Time"), errors="coerce")
    upload_lag = (upload - out["filed_date"]).dt.days
    trust_upload = upload_lag.between(0, p.upload_trust_days)
    # Conservative publication date: Quiver upload if it is a live upload,
    # else the day after filing (House/Senate sites post PTRs ~same day).
    out["public_date"] = np.where(trust_upload, upload, out["filed_date"] + pd.Timedelta(days=1))
    out["public_date"] = pd.to_datetime(out["public_date"])
    out["public_date"] = out[["public_date", "traded_date"]].max(axis=1)
    lag = (out["filed_date"] - out["traded_date"]).dt.days
    out["filing_lag_days"] = lag.where(lag >= 0)
    out["lag_invalid"] = lag < 0
    out["late_filing"] = lag > p.late_filing_days
    out["backfilled"] = ~trust_upload

    # ---- outcome: Quiver excess return (percent, trade date -> as-of date)
    asof = asof if asof is not None else upload.max()
    out["er_asof"] = asof
    er = pd.to_numeric(df["excess_return"], errors="coerce")
    horizon = (asof - out["traded_date"]).dt.days
    er = er.mask((er == 0) & (horizon > 30))  # exact 0 on old trades = missing price
    out["excess_return"] = er
    out["horizon_days"] = horizon

    return out


# ------------------------------------------------------------------ events
def build_events(trades: pd.DataFrame) -> pd.DataFrame:
    """Collapse line items into unique trade events.

    Multiple identical lines (separate lots/accounts, or duplicated rows) of the
    same member/ticker/day/direction/asset-class become one event whose
    dollar amount is the sum of the lines.
    """
    key = ["member_id", "ticker", "traded_date", "direction", "asset_class"]
    t = trades[trades["direction"] != 0].copy()
    agg = t.groupby(key, observed=True, sort=False).agg(
        member=("member", "first"),
        party=("party", "first"),
        chamber=("chamber", "first"),
        state=("state", "first"),
        company=("company", "first"),
        n_lines=("ticker", "size"),
        amount_low=("amount_low", "sum"),
        amount_mid=("amount_mid", "sum"),
        signal_direction=("signal_direction", "first"),
        option_type=("option_type", "first"),
        sale_full=("sale_type", lambda s: (s == "full").any()),
        non_discretionary=("non_discretionary", "all"),
        retirement_account=("retirement_account", "any"),
        spouse_or_dependent=("spouse_or_dependent", "any"),
        short_sale=("short_sale", "any"),
        inverse_etf=("inverse_etf", "first"),
        filed_date=("filed_date", "min"),
        public_date=("public_date", "min"),
        filing_lag_days=("filing_lag_days", "min"),
        late_filing=("late_filing", "all"),
        backfilled=("backfilled", "all"),
        excess_return=("excess_return", "first"),
        horizon_days=("horizon_days", "first"),
        er_asof=("er_asof", "first"),
    ).reset_index()
    agg["log_amount"] = np.log10(agg["amount_mid"].clip(lower=1000))
    agg = agg.sort_values(["public_date", "member_id", "ticker"]).reset_index(drop=True)
    agg["event_id"] = np.arange(len(agg))
    return agg


# ------------------------------------------------------------------ point-in-time features
def _count_in_window(times: np.ndarray, t0: np.ndarray, window_days: int, inclusive_right=True) -> np.ndarray:
    """For sorted `times`, count elements in (t0 - window, t0]."""
    lo = np.searchsorted(times, t0 - np.timedelta64(window_days, "D"), side="right")
    hi = np.searchsorted(times, t0, side="right" if inclusive_right else "left")
    return hi - lo


def add_member_features(ev: pd.DataFrame, params: CongressParams | None = None) -> pd.DataFrame:
    """Member activity (managed-account detection) and CMP routine flags.

    Only uses events *disclosed* on or before the event's public date.
    """
    p = params or SETTINGS.congress
    ev = ev.copy()
    ev["member_events_365d"] = 0
    for _, idx in ev.groupby("member_id").indices.items():
        pub = ev["public_date"].to_numpy()[idx].astype("datetime64[D]")
        order = np.argsort(pub, kind="stable")
        sorted_pub = pub[order]
        cnt = _count_in_window(sorted_pub, pub, 365) - 1  # exclude itself
        ev.loc[ev.index[idx], "member_events_365d"] = np.maximum(cnt, 0)
    ev["high_activity_member"] = ev["member_events_365d"] > p.high_activity_events_per_year

    # Cohen-Malloy-Pomorski (2012) routine classification: the member traded
    # in the same calendar month in each of the previous `k` years.
    k = p.cmp_routine_years
    ym = ev["traded_date"].dt.year * 12 + ev["traded_date"].dt.month - 1
    member_months = ev.assign(ym=ym).groupby("member_id")["ym"].agg(lambda s: set(s.tolist()))
    first_year = ev.groupby("member_id")["traded_date"].transform("min").dt.year
    routine = []
    for mid, y in zip(ev["member_id"], ym):
        months = member_months[mid]
        routine.append(all((y - 12 * j) in months for j in range(1, k + 1)))
    routine = np.array(routine)
    has_history = (ev["traded_date"].dt.year - first_year) >= k
    ev["cmp_class"] = np.select([~has_history, routine], ["unclassified", "routine"], "opportunistic")

    # First time the member ever trades this ticker (by trade date).
    ev = ev.sort_values(["member_id", "ticker", "traded_date"])
    ev["member_ticker_seq"] = ev.groupby(["member_id", "ticker"]).cumcount()
    ev["first_position"] = ev["member_ticker_seq"].eq(0)
    return ev.sort_values("event_id").reset_index(drop=True)


def add_ticker_cluster_features(ev: pd.DataFrame, params: CongressParams | None = None) -> pd.DataFrame:
    """Congressional cluster / herding features at each event's public date.

    For the ticker of each event, counts *other* members whose discretionary
    stock buys (sells) were disclosed in the trailing window.
    Refs: Alldredge & Blank (2019) insider clusters; Herron, Popescu & Xu
    (2025) congressional herding.
    """
    p = params or SETTINGS.congress
    w = np.timedelta64(p.cluster_window_days, "D")
    ev = ev.copy()
    cols = {
        "n_other_buyers_30d": np.zeros(len(ev), int),
        "n_other_sellers_30d": np.zeros(len(ev), int),
        "bipartisan_buy_90d": np.zeros(len(ev), bool),
        "ticker_events_365d": np.zeros(len(ev), int),
    }
    pub_all = ev["public_date"].to_numpy().astype("datetime64[D]")
    good = ((ev["asset_class"] == "stock") & ~ev["non_discretionary"]).to_numpy()
    direc = ev["signal_direction"].to_numpy()
    mem = ev["member_id"].to_numpy()
    party = ev["party"].fillna("?").to_numpy()
    for _, idx in ev.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(pub_all[idx], kind="stable")]
        pub = pub_all[order]
        cols["ticker_events_365d"][order] = _count_in_window(pub, pub, 365) - 1
        buy_mask = good[order] & (direc[order] == 1)
        sell_mask = good[order] & (direc[order] == -1)
        mem_o, party_o = mem[order], party[order]
        los = np.searchsorted(pub, pub - w, side="left")
        los90 = np.searchsorted(pub, pub - np.timedelta64(90, "D"), side="left")
        his = np.searchsorted(pub, pub, side="right")
        for j, i in enumerate(order):
            lo, hi = los[j], his[j]
            m_w = mem_o[lo:hi]
            cols["n_other_buyers_30d"][i] = len(set(m_w[buy_mask[lo:hi]]) - {mem[i]})
            cols["n_other_sellers_30d"][i] = len(set(m_w[sell_mask[lo:hi]]) - {mem[i]})
            w90 = slice(los90[j], hi)
            parties = set(party_o[w90][buy_mask[w90]])
            cols["bipartisan_buy_90d"][i] = {"D", "R"} <= parties
    for k, v in cols.items():
        ev[k] = v
    return ev


def build_congress_events(raw: pd.DataFrame, params: CongressParams | None = None) -> pd.DataFrame:
    trades = clean_trades(raw, params)
    ev = build_events(trades)
    ev = add_member_features(ev, params)
    ev = add_ticker_cluster_features(ev, params)
    return ev


def qualified_mask(ev: pd.DataFrame) -> pd.Series:
    """Events that are plausible *discretionary single-stock* bets."""
    return (
        ev["asset_class"].isin(["stock", "option"])
        & ~ev["non_discretionary"]
        & (ev["signal_direction"] != 0)
    )
