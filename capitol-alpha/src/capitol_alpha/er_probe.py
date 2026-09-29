"""Use Quiver's congressional `excess_return` column as a sparse price probe.

Data audit finding: `excess_return` depends only on (Ticker, Traded) and is

    ER_i(d) = 100 * [ P_i(T)/P_i(d) - S(T)/S(d) ]

i.e. the buy-and-hold return of stock i from date d to a common as-of date T
(the export date) minus SPY's return over the same window.

So every (ticker, trade-date) pair in the congressional file tells us the
excess return a buyer on that date would have earned until today. That lets
us evaluate signals *without a price feed*:

* comparing tickers probed on the same date (same horizon, same SPY term)
  is a clean cross-sectional comparison -> within-date/week ranks;
* the probe nearest to (on or after) a trade's disclosure date gives the
  excess return a copy-trader could actually have earned.

Limitations (stated in the report): long and varying horizons, survivorship
(delisted tickers have no ER), probes exist only for tickers Congress trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _days(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) in days as float, NaN where either side is NaT."""
    bad = np.isnat(a) | np.isnat(b)
    diff = (a - b).astype("timedelta64[D]").astype("int64").astype(float)
    diff[bad] = np.nan
    return diff


class ERProbe:
    def __init__(self, trades: pd.DataFrame, ticker_col: str = "ticker",
                 date_col: str = "traded_date", er_col: str = "excess_return"):
        d = trades[[ticker_col, date_col, er_col]].dropna()
        d = d.drop_duplicates([ticker_col, date_col]).sort_values([ticker_col, date_col])
        self._index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t, g in d.groupby(ticker_col, sort=False):
            self._index[t] = (g[date_col].to_numpy().astype("datetime64[D]"), g[er_col].to_numpy(float))
        self.table = d.rename(columns={ticker_col: "ticker", date_col: "date", er_col: "er"})
        self.table = self.table.reset_index(drop=True)

    @property
    def tickers(self) -> set[str]:
        return set(self._index)

    def lookup(self, tickers, dates, forward_days: int = 5, backward_days: int = 0) -> pd.DataFrame:
        """For each (ticker, date) return the earliest probe in
        [date - backward_days, date + forward_days], preferring dates >= date.

        Returns columns: probe_date, probe_er, probe_gap_days.
        """
        tickers = pd.Series(tickers).reset_index(drop=True)
        dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True)).to_numpy().astype("datetime64[D]")
        out_date = np.full(len(tickers), np.datetime64("NaT"), dtype="datetime64[D]")
        out_er = np.full(len(tickers), np.nan)
        for t, idx in tickers.groupby(tickers).indices.items():
            if t not in self._index:
                continue
            pd_dates, ers = self._index[t]
            q = dates[idx]
            valid = ~np.isnat(q)
            # first probe on/after date
            j = np.searchsorted(pd_dates, q, side="left")
            j_ok = valid & (j < len(pd_dates))
            fwd_date = np.where(j_ok, pd_dates[np.minimum(j, len(pd_dates) - 1)], np.datetime64("NaT"))
            fwd_gap = _days(fwd_date, q)
            fwd_ok = j_ok & (fwd_gap <= forward_days)
            # last probe before date (only if backward allowed)
            k = j - 1
            k_ok = valid & (k >= 0) & (backward_days > 0)
            bwd_date = np.where(k_ok, pd_dates[np.maximum(k, 0)], np.datetime64("NaT"))
            bwd_gap = _days(q, bwd_date)
            bwd_ok = k_ok & (bwd_gap <= backward_days)
            use_fwd = fwd_ok
            use_bwd = ~fwd_ok & bwd_ok
            sel_date = np.where(use_fwd, fwd_date, np.where(use_bwd, bwd_date, np.datetime64("NaT")))
            sel_er = np.where(use_fwd, ers[np.minimum(j, len(ers) - 1)],
                              np.where(use_bwd, ers[np.maximum(k, 0)], np.nan))
            out_date[idx] = sel_date
            out_er[idx] = sel_er
        gap = _days(out_date, dates)
        return pd.DataFrame({"probe_date": pd.to_datetime(out_date), "probe_er": out_er, "probe_gap_days": gap})
