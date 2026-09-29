"""WallStreetBets ticker-mention data: cleaning and attention features.

Interpretation of Quiver's columns (one row per ticker-day with >=1 mention):
  Mentions   number of comments/posts mentioning the ticker that day
  Calls/Puts number of those mentions that also talk about calls / puts
  YOLO, Rocket, Stimulus, FOMO, Diamonds, Moon
             counts of WSB slang/emoji ("rocket" = moon-shot hype, "diamonds"
             = diamond hands) in the same comments -> hype intensity
  Sentiment  average sentence sentiment in [-1, 1] (VADER-style compound)

Data-quality issue found in the audit: single-letter and word-like tickers
(E, V, R, J, L, X, B, W, ...) appear almost every day with a call/put
intensity ~1/3 of real tickers -> they are English words, not stock talk.

Research priors:
  * Da, Engelberg & Gao (2011): abnormal retail attention predicts higher
    returns over ~2 weeks and a reversal within the year.
  * Barber, Huang, Odean & Schwarz (2022): Robinhood herding episodes are
    followed by negative abnormal returns.
  * Bradley, Hanousek, Jame & Xiao (2024): WSB research had value pre-GME,
    none post-GME (our sample is entirely post-GME: Dec-2021..Feb-2025).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HYPE_COLS = ["YOLO", "Rocket", "Diamonds", "Moon", "FOMO"]

# Tickers that are also common words / slang on WSB.
WORD_TICKERS = {
    "ALL", "ARE", "FOR", "NOW", "ON", "IT", "GO", "SO", "BE", "DD", "CEO", "EV", "PM", "AM",
    "OR", "ANY", "CAN", "HAS", "NEW", "OUT", "SEE", "TWO", "ONE", "BIG", "REAL", "LOVE", "FUN",
    "GOOD", "EAT", "RUN", "PLAY", "FAST", "HOLD", "MOON", "YOLO", "FOMO", "ATH", "IPO", "USA",
    "EPS", "GDP", "CPI", "FED", "SEC", "IRS", "ETF", "OPEN", "WELL", "BEST", "TRUE", "NICE",
    "CASH", "HUGE", "LOW", "HIGH", "KEY", "MAN", "WORK", "TELL", "EDIT", "LIFE", "JOB", "VERY",
    "PLAN", "SAVE", "BOX", "POST", "FREE", "ROCK", "RIDE", "GAIN", "LOSS", "PUMP", "APE", "BULL",
    "BEAR", "RH", "OP", "PT", "TA", "IMO", "WSB", "GG", "UK", "EU", "US", "NYC", "LOL", "BTC",
    "ETH", "DOGE", "USD", "EOD", "OTM", "ITM", "IV", "API", "AGI", "LLM", "TOO", "YOU", "WAY",
}


def clean_wsb(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if "Datetime" in df:
        df["date"] = pd.to_datetime(df["Datetime"]).dt.normalize()
    else:
        df["date"] = pd.to_datetime(df["Time"], unit="ms").dt.normalize()
    df["ticker"] = df["Ticker"].astype("string").str.upper().str.strip()
    for c in HYPE_COLS + ["Stimulus"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["hype"] = df[[c for c in HYPE_COLS if c in df]].sum(axis=1)
    keep = ["date", "ticker", "Mentions", "Calls", "Puts", "Sentiment", "hype"]
    out = df[keep].rename(columns={"Mentions": "mentions", "Calls": "calls", "Puts": "puts",
                                   "Sentiment": "sentiment"})
    return out.groupby(["date", "ticker"], as_index=False).agg(
        mentions=("mentions", "sum"), calls=("calls", "sum"), puts=("puts", "sum"),
        sentiment=("sentiment", "mean"), hype=("hype", "sum"))


def ticker_quality(wsb: pd.DataFrame, min_mentions: int = 1000, max_option_intensity: float = 0.12) -> pd.DataFrame:
    """Flag ambiguous tickers (words, single letters, crypto) by rule + data."""
    g = wsb.groupby("ticker").agg(total_mentions=("mentions", "sum"), calls=("calls", "sum"),
                                  puts=("puts", "sum"), active_days=("mentions", "size"))
    g["option_intensity"] = (g["calls"] + g["puts"]) / g["total_mentions"]
    single = np.asarray(g.index.str.len() == 1)
    word = np.asarray(g.index.isin(WORD_TICKERS))
    data_driven = ((g["total_mentions"] >= min_mentions) & (g["option_intensity"] < max_option_intensity)).to_numpy()
    g["ambiguous"] = single | word | data_driven
    g["ambiguous_reason"] = np.select([single, word, data_driven],
                                      ["single-letter", "word/slang", "low option talk"], "")
    return g


def attention_panel(wsb: pd.DataFrame, exclude: set[str] | None = None,
                    baseline_days: int = 28) -> dict[str, pd.DataFrame]:
    """Wide (date x ticker) matrices of attention features.

    Values on date d use only data up to and including d (so they are usable
    for decisions on d+1).

    abn_attention_7d = log(1 + mentions over last 7d)
                       - log(1 + 7 * median daily mentions over the previous
                         `baseline_days` days)        [ASVI analogue, Da et al. 2011]
    share_of_voice   = ticker mentions / all WSB mentions (7d)
    call_put_7d      = log((calls+1)/(puts+1)) over 7d  (options bullishness)
    hype_7d          = hype words per mention over 7d
    sentiment_7d     = mention-weighted mean sentiment over 7d
    """
    d = wsb if not exclude else wsb[~wsb["ticker"].isin(exclude)]
    idx = pd.date_range(d["date"].min(), d["date"].max(), freq="D")

    def wide(col):
        return d.pivot_table(index="date", columns="ticker", values=col, aggfunc="sum").reindex(idx).fillna(0.0)

    m, calls, puts, hype = wide("mentions"), wide("calls"), wide("puts"), wide("hype")
    sent_w = (d.assign(sw=d["sentiment"] * d["mentions"])
              .pivot_table(index="date", columns="ticker", values="sw", aggfunc="sum").reindex(idx).fillna(0.0))
    m7 = m.rolling(7, min_periods=1).sum()
    base = m.shift(7).rolling(baseline_days, min_periods=7).median().fillna(0.0)
    total7 = m7.sum(axis=1)
    out = {
        "mentions": m,
        "mentions_7d": m7,
        "abn_attention_7d": np.log1p(m7) - np.log1p(7 * base),
        "share_of_voice_7d": m7.div(total7, axis=0),
        "call_put_7d": np.log((calls.rolling(7, min_periods=1).sum() + 1) / (puts.rolling(7, min_periods=1).sum() + 1)),
        "hype_7d": hype.rolling(7, min_periods=1).sum() / m7.where(m7 > 0),
        "sentiment_7d": sent_w.rolling(7, min_periods=1).sum() / m7.where(m7 > 0),
    }
    return out


def features_at(panel: dict[str, pd.DataFrame], tickers, dates, lag_days: int = 1) -> pd.DataFrame:
    """Point-in-time lookup: feature values as of (date - lag_days).

    Tickers absent from WSB on that date get 0 mentions (and NaN for ratios).
    Dates outside the WSB coverage get NaN everywhere.
    """
    tickers = pd.Series(tickers).reset_index(drop=True).astype(str)
    q = pd.to_datetime(pd.Series(dates).reset_index(drop=True)).dt.normalize() - pd.Timedelta(days=lag_days)
    ref = panel["mentions"]
    rows = ref.index.get_indexer(q)
    cols = ref.columns.get_indexer(tickers)
    in_range = rows >= 0
    known = in_range & (cols >= 0)
    zero_if_unknown = {"mentions", "mentions_7d", "share_of_voice_7d", "abn_attention_7d"}
    out = pd.DataFrame(index=tickers.index)
    for name, mat in panel.items():
        arr = mat.to_numpy()
        vals = np.full(len(tickers), np.nan)
        vals[known] = arr[rows[known], cols[known]]
        if name in zero_if_unknown:  # ticker never mentioned in range -> no attention
            vals[in_range & ~known] = 0.0
        out[name] = vals
    return out
