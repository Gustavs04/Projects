"""JKP stock-level panel from WRDS (contrib.global_factor) and its preparation.

Follows the project notebook (sign_ladder_colab.ipynb) so results stay comparable:
* US common stocks, the four standard JKP screens
  (common=1, exch_main=1, primary_sec=1, obs_main=1), one parquet per year;
* within-month percentile ranks of the 153 characteristics in (0, 1];
* target y = arctan of the within-month z-score of ret_exc_lead1m (Geertsema);
* development sample (target months < HOLDOUT_START) and a locked holdout file.

Needs a WRDS account: `pip install wrds` and run `pull(...)`; you will be asked for
the password and a Duo push. Nothing here runs without credentials except
`synthetic_raw`, which writes a fake panel in the exact same schema for testing.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import WRDS_DIR
from .public_jkp import factor_meta

SCREENS = "common=1 AND exch_main=1 AND primary_sec=1 AND obs_main=1"
ID_COLS = ["id", "eom", "excntry", "permno", "size_grp", "me", "ret_exc_lead1m"]
META_COLS = ["eom", "tm", "permno", "size_grp", "me", "ret_exc_lead1m", "y"]


def connect(username: str | None = None):
    import wrds
    print("connecting to WRDS - enter your password when prompted and approve the MFA push")
    return wrds.Connection(wrds_username=username) if username else wrds.Connection()


def pull(username: str | None = None, start_year: int = 1926, end_year: int = 2025, country: str = "USA",
         out: Path = WRDS_DIR, chars: list[str] | None = None) -> None:
    """Monthly JKP panel from WRDS, one parquet per year (skips finished years)."""
    out.mkdir(parents=True, exist_ok=True)
    chars = chars or factor_meta().index.tolist()
    cols = ", ".join(ID_COLS + chars)
    db = connect(username)
    try:
        for yr in range(start_year, end_year + 1):
            f = out / f"raw_{yr}.parquet"
            if f.exists():
                continue
            t0 = time.time()
            df = db.raw_sql(f"""SELECT {cols} FROM contrib.global_factor
                                WHERE {SCREENS} AND excntry='{country}'
                                  AND eom BETWEEN '{yr}-01-01' AND '{yr}-12-31'""", date_cols=["eom"])
            if df.empty:
                print(f"{yr}: no rows")
                continue
            num = [c for c in df.columns if c not in ("id", "eom", "excntry", "size_grp", "permno")]
            df[num] = df[num].astype("float32")
            df["permno"] = pd.to_numeric(df["permno"], errors="coerce").astype("Int64")
            df.to_parquet(f, index=False)
            print(f"{yr}: {len(df):>7,} rows  {time.time() - t0:5.0f}s")
    finally:
        db.close()


def prep(holdout_start: str = "2011-01-31", out: Path = WRDS_DIR, min_stocks: int = 50) -> None:
    """Ranks, arctan target, dev/holdout split (holdout rows to their own file)."""
    files = sorted(out.glob("raw_*.parquet"))
    if not files:
        raise SystemExit(f"no raw_*.parquet in {out} - run pull() (or synthetic_raw()) first")
    meta = factor_meta()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    chars = [c for c in meta.index if c in df.columns]
    df = df.dropna(subset=["ret_exc_lead1m", "permno"]).drop_duplicates(subset=["eom", "permno"])
    n = df.groupby("eom")["permno"].transform("size")
    df = df[n >= min_stocks].copy()
    df["tm"] = df["eom"] + pd.offsets.MonthEnd(1)             # month in which the target is realised
    g = df.groupby("eom")["ret_exc_lead1m"]
    z = (df["ret_exc_lead1m"] - g.transform("mean")) / g.transform("std")
    df["y"] = np.arctan(z).astype("float32")
    for i in range(0, len(chars), 20):                       # rank in column blocks (RAM)
        blk = chars[i:i + 20]
        df[blk] = df.groupby("eom")[blk].rank(pct=True, method="average").astype("float32")
    keep = META_COLS + chars
    hold = df["tm"] >= pd.Timestamp(holdout_start)
    df.loc[~hold, keep].to_parquet(out / "panel_dev.parquet", index=False)
    df.loc[hold, keep].to_parquet(out / "panel_holdout.parquet", index=False)
    dev = df.loc[~hold]
    print(f"dev     : {len(dev):>10,} rows  target months {dev.tm.min():%Y-%m} .. {dev.tm.max():%Y-%m}")
    print(f"holdout : {int(hold.sum()):>10,} rows  LOCKED (target months >= {holdout_start[:7]})")
    print(f"{len(chars)} characteristics ranked within month")


def load(which: str = "dev", out: Path = WRDS_DIR):
    names = ["dev"] if which == "dev" else ["dev", "holdout"]
    df = pd.concat([pd.read_parquet(out / f"panel_{n}.parquet") for n in names], ignore_index=True)
    meta = factor_meta()
    chars = [c for c in meta.index if c in df.columns]
    df = df.sort_values(["tm", "permno"], kind="mergesort").reset_index(drop=True)
    X = np.asfortranarray(df[chars].to_numpy(np.float32))      # time-sorted: train = X[:k]
    return df[META_COLS].copy(), X, df["y"].to_numpy(np.float32), df["tm"].to_numpy("datetime64[ns]"), chars


def sign_table(X, y, tm, chars, valid_start: str, ch: int = 200_000) -> pd.DataFrame:
    """Sign sources: published (jkp), estimated on data before `valid_start`
    (insample: sign of the univariate slope), the publication year, the original
    paper's use of controls and the significance flag (see `sign_vector`)."""
    meta = factor_meta().loc[chars]
    k = int(np.searchsorted(tm, np.datetime64(pd.Timestamp(valid_start))))
    p = len(chars)
    num, cnt = np.zeros(p), np.zeros(p)
    for i in range(0, k, ch):
        Z = X[i:i + ch].astype(np.float64) - 0.5
        v = y[i:i + ch].astype(np.float64)
        M = ~np.isnan(Z)
        num += np.where(M, Z, 0.0).T @ v
        cnt += M.sum(0)
    ins = np.where(cnt >= 5000, np.sign(num), 0).astype(int)
    return pd.DataFrame({"jkp": meta["direction"].astype(int).to_numpy(), "insample": ins,
                         "pub_year": meta["pub_year"].to_numpy(), "theme": meta["theme"].to_numpy(),
                         "controls": meta["controls"].to_numpy(),
                         "significance": meta["significance"].to_numpy()}, index=chars)


def sign_vector(S: pd.DataFrame, source: str, anchor) -> np.ndarray:
    if source == "jkp":
        v = S["jkp"]
    elif source == "insample":
        v = S["insample"]
    elif source == "pubdate":
        v = S["jkp"].where(S["pub_year"].fillna(2021) < pd.Timestamp(anchor).year, 0)
    elif source == "reliable":
        # restrict only where theory looks reliable: the original result was
        # significant (JKP `significance` = 1) and pre-sample data agree with it
        ok = (S["significance"].fillna(0) == 1) & (S["jkp"] == S["insample"])
        v = S["jkp"].where(ok, 0)
    else:
        raise ValueError(source)
    return v.fillna(0).astype(int).to_numpy()


def synthetic_raw(out: Path = WRDS_DIR, n_stocks: int = 400, start: str = "1975-01-31", end: str = "2015-12-31",
                  per_theme: int = 3, seed: int = 0) -> None:
    """Fake raw panel in the exact contrib.global_factor schema (for testing the
    pipeline without WRDS). Real characteristic names, signs and themes; a known
    conditional mean with hedges and one interaction. Never quote its results."""
    from .synthetic import JKP_THEMES
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    meta = factor_meta()
    th = meta["theme"].str.lower().str.replace(" ", "_").str.replace("-", "_")
    chars = []
    for t in JKP_THEMES:
        chars += th[th == t].index[:per_theme].tolist()
    p = len(chars)
    s = meta.loc[chars, "direction"].astype(int).to_numpy()
    theme_id = np.array([JKP_THEMES.index(th[c]) for c in chars])
    C = np.where(theme_id[:, None] == theme_id[None, :], 0.6, 0.1)
    np.fill_diagonal(C, 1.0)
    L = np.linalg.cholesky(C)
    months = pd.date_range(start, end, freq="ME")
    G = rng.standard_normal((n_stocks, p)) @ L.T
    size = rng.standard_normal(n_stocks)
    permno = np.arange(10001, 10001 + n_stocks)
    beta = rng.uniform(0.3, 1.0, p)
    by_year: dict[int, list] = {}
    for m in months:
        G = 0.92 * G + np.sqrt(1 - 0.92 ** 2) * (rng.standard_normal((n_stocks, p)) @ L.T)
        size = 0.98 * size + np.sqrt(1 - 0.98 ** 2) * rng.standard_normal(n_stocks)
        Zo = (np.argsort(np.argsort(G, 0), 0) + 0.5) / n_stocks - 0.5   # oriented ranks
        mu = Zo @ beta + 0.8 * (Zo[:, 0] - Zo[:, 1]) + 1.5 * Zo[:, 3] * (Zo[:, 4])
        mu = (mu - mu.mean()) / mu.std()
        ret = 0.008 + 0.12 * (0.1 * mu + np.sqrt(1 - 0.01) * rng.standard_normal(n_stocks))
        raw = G * s + rng.normal(0, 0.05, G.shape)            # raw characteristic (theory sign s)
        raw[rng.random(raw.shape) < 0.08] = np.nan
        me = np.exp(6 + 1.8 * size)
        grp = pd.qcut(me, [0, .2, .4, .6, .8, 1.], labels=["nano", "micro", "small", "large", "mega"])
        df = pd.DataFrame(raw.astype(np.float32), columns=chars)
        df.insert(0, "id", permno.astype(str))
        df.insert(1, "eom", m)
        df.insert(2, "excntry", "USA")
        df.insert(3, "permno", permno)
        df.insert(4, "size_grp", np.asarray(grp).astype(str))
        df.insert(5, "me", me.astype(np.float32))
        df.insert(6, "ret_exc_lead1m", ret.astype(np.float32))
        by_year.setdefault(m.year, []).append(df)
    for yr, parts in by_year.items():
        pd.concat(parts).to_parquet(out / f"raw_{yr}.parquet", index=False)
    print(f"synthetic JKP-schema panel: {len(months)} months x {n_stocks} stocks x {p} characteristics -> {out}")
