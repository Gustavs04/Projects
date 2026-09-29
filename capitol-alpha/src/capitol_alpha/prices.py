"""Pluggable daily price providers with a local parquet cache.

The research that can be done with Quiver data alone uses Quiver's own
`excess_return`. For fixed-horizon event studies, calendar-time portfolio
backtests and size-neutral tests you need daily prices. Two providers:

* YFinanceProvider -- free Yahoo Finance data via the `yfinance` package
  (pip install yfinance). Survivorship caveat: delisted tickers are missing.
* FrameProvider    -- any wide DataFrame (date x ticker) of adjusted closes,
  e.g. loaded from CRSP/Norgate/Polygon exports via `from_long_csv`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

from .config import SETTINGS


class PriceProvider(Protocol):
    def get(self, tickers: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DataFrame:
        """Wide DataFrame of split/dividend-adjusted closes (index = dates)."""
        ...


class FrameProvider:
    def __init__(self, prices: pd.DataFrame):
        self.prices = prices.sort_index()

    def get(self, tickers, start, end) -> pd.DataFrame:
        cols = [t for t in tickers if t in self.prices.columns]
        return self.prices.loc[pd.Timestamp(start):pd.Timestamp(end), cols]

    @classmethod
    def from_long_csv(cls, path: str | Path, date_col="date", ticker_col="ticker", price_col="adj_close"):
        df = pd.read_csv(path, parse_dates=[date_col])
        wide = df.pivot_table(index=date_col, columns=ticker_col, values=price_col)
        return cls(wide)


def to_yahoo_symbol(ticker: str) -> str:
    """Quiver uses 'BRK.B'; Yahoo uses 'BRK-B'."""
    return ticker.replace(".", "-")


class YFinanceProvider:
    def __init__(self, cache_dir: Path | None = None, chunk: int = 80):
        self.cache_dir = cache_dir or SETTINGS.paths.prices
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.chunk = chunk

    def _cache_file(self, t: str) -> Path:
        return self.cache_dir / f"{t.replace('/', '_')}.parquet"

    def get(self, tickers, start, end) -> pd.DataFrame:
        import yfinance as yf  # optional dependency

        start, end = pd.Timestamp(start), pd.Timestamp(end)
        out, missing = {}, []
        for t in tickers:
            f = self._cache_file(t)
            if f.exists():
                s = pd.read_parquet(f).iloc[:, 0]
                if s.index.min() <= start + pd.Timedelta(days=7) and s.index.max() >= end - pd.Timedelta(days=5):
                    out[t] = s
                    continue
            missing.append(t)
        for i in range(0, len(missing), self.chunk):
            batch = missing[i:i + self.chunk]
            sym = {to_yahoo_symbol(t): t for t in batch}
            data = yf.download(list(sym), start=start, end=end + pd.Timedelta(days=1), auto_adjust=True,
                               progress=False, threads=True, group_by="column")
            if data is None or data.empty:
                continue
            close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
            if not isinstance(data.columns, pd.MultiIndex):
                close.columns = list(sym)
            for ysym, t in sym.items():
                if ysym in close and close[ysym].notna().sum() > 0:
                    s = close[ysym].dropna().rename(t)
                    s.to_frame().to_parquet(self._cache_file(t))
                    out[t] = s
        if not out:
            return pd.DataFrame()
        return pd.DataFrame(out).sort_index().loc[start:end]

    def market_caps(self, tickers: list[str]) -> pd.Series:
        """Current market caps (used for size-neutral tests / contract-to-size)."""
        import yfinance as yf

        caps = {}
        for t in tickers:
            try:
                caps[t] = yf.Ticker(to_yahoo_symbol(t)).fast_info["market_cap"]
            except Exception:  # noqa: BLE001 - yahoo is flaky; skip ticker
                continue
        return pd.Series(caps, dtype=float)
