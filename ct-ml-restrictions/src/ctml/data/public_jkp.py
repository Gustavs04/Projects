"""Public JKP (Jensen, Kelly and Pedersen, 2023) factor data.

The factor *returns* behind jkpfactors.com are served from a public S3 bucket and
need no WRDS login. Stock-level characteristics do need WRDS (see `wrds_jkp`).

Conventions (verified on the downloaded files, see docs/DATA.md):
* `ret` in the factor files is already *signed*: the factor is long the side the
  original paper says earns the higher return (`direction` = +1 or -1 is the sign
  that was applied to the high-minus-low tercile spread). 136 of 153 US factors
  have a positive full-sample mean.
* Factors are capped value-weighted tercile spreads (`vw_cap`), breakpoints from
  non-micro stocks. Themes are equal-weighted averages of signed factors.
* `jkp_factor_meta.csv` (shipped with the package) holds, per characteristic,
  the published sign, the JKP theme (recovered exactly from the theme files,
  see `scripts/00_download_public_data.py`), the original citation, its year and
  the original in-sample period.
"""
from __future__ import annotations

import io
import time
import urllib.parse
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW, ensure_dirs

S3 = "https://jkpfactors.s3.amazonaws.com"
FACTOR_DETAILS_URL = ("https://github.com/bkelly-lab/jkp-data/raw/main/"
                      "src/jkp/data/resources/factor_details.xlsx")


def _key(region: str, what: str, freq: str, weighting: str) -> str:
    return f"public/[{region}]_[{what}]_[{freq}]_[{weighting}].zip"


def download(keys: list[str] | None = None, dest: Path = RAW, retries: int = 4) -> list[Path]:
    """Download files from the public JKP bucket (skips files already present)."""
    ensure_dirs()
    keys = keys or [
        _key("usa", "all_factors", "monthly", "vw_cap"),
        _key("usa", "all_factors", "monthly", "ew"),
        _key("usa", "all_themes", "monthly", "vw_cap"),
        _key("usa", "mkt", "monthly", "vw_cap"),
        "other_data/market_returns.csv",
    ]
    out = []
    for k in keys:
        f = dest / Path(k).name
        if f.exists() and f.stat().st_size > 0:
            out.append(f)
            continue
        url = f"{S3}/{urllib.parse.quote(k)}"
        for i in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=300) as r:
                    f.write_bytes(r.read())
                break
            except Exception as e:  # network hiccup: exponential back-off
                if i == retries - 1:
                    raise RuntimeError(f"could not download {url}: {e}") from e
                time.sleep(2 ** (i + 1))
        out.append(f)
    return out


def _read_zip_csv(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        return pd.read_csv(io.BytesIO(z.read(name)))


def factor_meta() -> pd.DataFrame:
    """Per-characteristic metadata: sign, theme, citation year, original sample."""
    with resources.files("ctml.data.resources").joinpath("jkp_factor_meta.csv").open() as fh:
        m = pd.read_csv(fh)
    return m.set_index("char")


def load_factors(weighting: str = "vw_cap", region: str = "usa", raw: Path = RAW) -> pd.DataFrame:
    """Wide T x 153 matrix of signed monthly factor returns (index = month end)."""
    f = raw / Path(_key(region, "all_factors", "monthly", weighting)).name
    if not f.exists():
        download([_key(region, "all_factors", "monthly", weighting)], raw)
    df = _read_zip_csv(f)
    df["date"] = pd.to_datetime(df["date"])
    W = df.pivot(index="date", columns="name", values="ret").sort_index()
    W.columns.name = None
    return W


def load_themes(weighting: str = "vw_cap", region: str = "usa", raw: Path = RAW) -> pd.DataFrame:
    f = raw / Path(_key(region, "all_themes", "monthly", weighting)).name
    if not f.exists():
        download([_key(region, "all_themes", "monthly", weighting)], raw)
    df = _read_zip_csv(f)
    df["date"] = pd.to_datetime(df["date"])
    W = df.pivot(index="date", columns="name", values="ret").sort_index()
    W.columns.name = None
    return W


def load_market(region: str = "USA", raw: Path = RAW) -> pd.DataFrame:
    """Monthly market returns (value- and equal-weighted, total and excess)."""
    f = raw / "market_returns.csv"
    if not f.exists():
        download(["other_data/market_returns.csv"], raw)
    m = pd.read_csv(f)
    m = m[m["excntry"] == region].copy()
    m["date"] = pd.to_datetime(m["eom"])
    return m.set_index("date").sort_index()


def theme_membership(F: pd.DataFrame, T: pd.DataFrame, n_factors: pd.DataFrame | None = None) -> pd.Series:
    """Recover which factor belongs to which theme from the theme return files.

    A theme return is the equal-weighted mean of its signed factors, so
    ret_theme(t) * n(t) = sum_f z_f r_f(t) with z_f in {0,1}. Least squares on the
    full history recovers z exactly (residuals ~1e-14 on the 2025 vintage).
    """
    out = {}
    for c in T.columns:
        S = T[c] * (n_factors[c] if n_factors is not None else 1.0)
        S = S.dropna()
        X = F.loc[S.index].fillna(0.0).to_numpy()
        z, *_ = np.linalg.lstsq(X, S.to_numpy(), rcond=None)
        out[c] = pd.Series(z, index=F.columns)
    Z = pd.DataFrame(out)
    return Z.idxmax(axis=1).rename("theme")


def welch_goyal(path: Path | None = None, sheet: str = "Monthly") -> pd.DataFrame | None:
    """Optional: Goyal-Welch predictor file (e.g. PredictorData2023.xlsx) if the
    user drops it into data/raw. Returns None when absent (the file is free from
    Amit Goyal's website but that host is not reachable from every environment)."""
    cands = [path] if path else sorted(RAW.glob("PredictorData*.xls*"))
    cands = [c for c in cands if c is not None and Path(c).exists()]
    if not cands:
        return None
    d = pd.read_excel(cands[-1], sheet_name=sheet)
    d["date"] = pd.to_datetime(d["yyyymm"].astype(int).astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    return d.set_index("date")
