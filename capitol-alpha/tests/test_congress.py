import numpy as np
import pandas as pd
from conftest import make_raw_congress

from capitol_alpha.congress import (
    add_member_features, add_ticker_cluster_features, build_events, clean_trades, parse_trade_size,
    pretty_member_name,
)


def test_parse_trade_size_bands():
    assert parse_trade_size("$1,001 - $15,000") == (1001.0, 15000.0)
    assert parse_trade_size("$15,001 - $50,000") == (15001.0, 50000.0)
    lo, hi = parse_trade_size("Over $50,000,000")
    assert lo == 5e7 and np.isnan(hi)
    assert parse_trade_size("$94.91") == (94.91, 94.91)
    assert np.isnan(parse_trade_size(None)[0])


def test_pretty_member_name():
    assert pretty_member_name("Perdue, David") == "David Perdue"
    assert pretty_member_name("Mr. Alan S. Lowenthal") == "Alan S. Lowenthal"


def test_clean_trades_directions_and_flags():
    raw = make_raw_congress([
        {"Transaction": "Purchase"},
        {"Transaction": "Sale (Full)"},
        {"Transaction": "Purchase", "TickerType": "OP", "Description": "Option Type: Put Strike price: $100"},
        {"Transaction": "Sale", "TickerType": "OP", "Description": "CALL OPTIONS; STRIKE PRICE $330"},
        {"Transaction": "Purchase", "Ticker": "SQQQ", "Company": "PROSHARES ULTRAPRO SHORT QQQ ETF"},
        {"Transaction": "Purchase", "Description": "DIVIDEND REINVESTMENT"},
        {"Transaction": "Purchase", "Subholding": "MORGAN STANLEY - SELECT UMA ACCOUNT # 1"},
        {"Transaction": "Exchange"},
        {"Transaction": "Purchase", "Ticker": "91282CNG2", "TickerType": "GS"},
    ])
    t = clean_trades(raw)
    assert t["direction"].tolist() == [1, -1, 1, -1, 1, 1, 1, 0, 1]
    # put purchase is bearish; option sale is ambiguous; inverse ETF purchase is bearish
    assert t.loc[2, "signal_direction"] == -1 and t.loc[2, "option_type"] == "put"
    assert t.loc[3, "signal_direction"] == 0 and t.loc[3, "asset_class"] == "option"
    assert t.loc[4, "signal_direction"] == -1 and t.loc[4, "asset_class"] == "fund"
    assert t.loc[5, "non_discretionary"] and t.loc[6, "non_discretionary"]
    assert not t.loc[0, "non_discretionary"]
    assert t.loc[8, "asset_class"] == "other"
    assert t.loc[1, "sale_type"] == "full"


def test_public_date_uses_live_upload_or_day_after_filing():
    raw = make_raw_congress([
        {"Filed": "2024-01-20", "Quiver_Upload_Time": "2024-01-22"},  # live upload -> upload date
        {"Filed": "2016-01-20", "Traded": "2016-01-02", "Quiver_Upload_Time": "2020-07-26"},  # back-fill
    ])
    t = clean_trades(raw)
    assert t.loc[0, "public_date"] == pd.Timestamp("2024-01-22")
    assert t.loc[1, "public_date"] == pd.Timestamp("2016-01-21")
    assert t.loc[1, "backfilled"] and not t.loc[0, "backfilled"]


def test_negative_lag_is_invalid_and_zero_er_on_old_trade_is_missing():
    raw = make_raw_congress([
        {"Traded": "2024-02-10", "Filed": "2024-01-20"},
        {"Traded": "2020-01-02", "Filed": "2020-01-20", "Quiver_Upload_Time": "2024-06-01", "excess_return": 0.0},
    ])
    t = clean_trades(raw, asof=pd.Timestamp("2024-06-01"))
    assert t.loc[0, "lag_invalid"] and np.isnan(t.loc[0, "filing_lag_days"])
    assert np.isnan(t.loc[1, "excess_return"])


def test_build_events_collapses_duplicate_lines():
    raw = make_raw_congress([{}, {}, {"Trade_Size_USD": "$15,001 - $50,000"}, {"Transaction": "Sale"}])
    ev = build_events(clean_trades(raw))
    assert len(ev) == 2
    buy = ev[ev["direction"] == 1].iloc[0]
    assert buy["n_lines"] == 3
    assert buy["amount_low"] == 1001 + 1001 + 15001


def _events_for(rows):
    return build_events(clean_trades(make_raw_congress(rows)))


def test_member_activity_counts_only_prior_disclosures():
    rows = [{"Ticker": f"T{i}", "Traded": f"2024-0{1 + i // 28}-{1 + i % 28:02d}",
             "Filed": f"2024-0{1 + i // 28}-{1 + i % 28:02d}",
             "Quiver_Upload_Time": f"2024-0{1 + i // 28}-{1 + i % 28:02d}"} for i in range(5)]
    ev = add_member_features(_events_for(rows))
    ev = ev.sort_values("public_date")
    assert ev["member_events_365d"].tolist() == [0, 1, 2, 3, 4]


def test_cluster_features_ignore_future_disclosures():
    rows = [
        {"BioGuideID": "A1", "Name": "A", "Traded": "2024-01-02", "Filed": "2024-01-10", "Quiver_Upload_Time": "2024-01-10"},
        {"BioGuideID": "B1", "Name": "B", "Party": "Republican", "Traded": "2024-01-03", "Filed": "2024-01-20",
         "Quiver_Upload_Time": "2024-01-20"},
    ]
    ev = add_ticker_cluster_features(add_member_features(_events_for(rows)))
    ev = ev.set_index("member_id")
    # A's disclosure came first: B's later filing must not count for A.
    assert ev.loc["A1", "n_other_buyers_30d"] == 0
    assert ev.loc["B1", "n_other_buyers_30d"] == 1
    assert bool(ev.loc["B1", "bipartisan_buy_90d"]) and not bool(ev.loc["A1", "bipartisan_buy_90d"])
