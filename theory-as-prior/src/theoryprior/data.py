"""Loaders for the public data sets. Set THEORYPRIOR_DATA to the folder that scripts/00_get_data.py fills."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("THEORYPRIOR_DATA", Path(__file__).resolve().parents[2] / "data"))

# Published direction of the 50 Kozak-Nagel-Santosh characteristics (+1: high characteristic, high return).
# Taken from the papers that proposed them, never from the returns in this sample.
KNS_SIGN = dict(
    size=-1, value=1, prof=1, valprof=1, fscore=1, debtiss=1, repurch=1, nissa=-1, accruals=-1, growth=-1,
    aturnover=1, gmargins=1, divp=1, ep=1, cfp=1, noa=-1, inv=-1, invcap=-1, igrowth=-1, sgrowth=-1, lev=1,
    roaa=1, roea=1, sp=1, gltnoa=-1, mom=1, indmom=1, valmom=1, valmomprof=1, shortint=-1, mom12=1, momrev=-1,
    lrrev=-1, valuem=1, nissm=-1, sue=1, roe=1, rome=1, roa=1, strev=-1, ivol=-1, betaarb=-1, season=1,
    indrrev=-1, indrrevlv=-1, indmomrev=1, ciss=-1, price=-1, age=-1, shvol=-1)


# Publication year of the paper behind each characteristic (sources in docs/DATA.md).
KNS_YEAR = dict(
    size=1981, value=1985, prof=2013, valprof=2013, fscore=2000, debtiss=1999, repurch=1995, nissa=2008, accruals=1996,
    growth=2008, aturnover=2008, gmargins=2013, divp=1979, ep=1977, cfp=1994, noa=2004, inv=2008, invcap=2008,
    igrowth=2008, sgrowth=1994, lev=1988, roaa=2011, roea=1996, sp=1996, gltnoa=2003, mom=1993, indmom=1999, valmom=2013,
    valmomprof=2013, shortint=2001, mom12=1993, momrev=1993, lrrev=1985, valuem=2013, nissm=2008, sue=1984, roe=2011,
    rome=2011, roa=2010, strev=1990, ivol=2006, betaarb=2014, season=2008, indrrev=2013, indrrevlv=2013, indmomrev=1999,
    ciss=2006, price=1973, age=1984, shvol=1998)


def kns_doc(cols):
    return pd.DataFrame({"Year": pd.Series(KNS_YEAR)[list(cols)], "group": "all"})


def load_cz():
    """Chen and Zimmermann predictors: monthly long-short returns (%, long the published side), T x 212,
    and documentation (publication year, original sample, economic category, coded explanation)."""
    P = pd.read_parquet(ROOT / "cz" / "PredictorLSretWide.parquet")
    P["date"] = pd.to_datetime(P["date"]) + pd.offsets.MonthEnd(0)
    P = P.set_index("date").sort_index()
    doc = pd.read_csv(ROOT / "cz" / "SignalDoc.csv").set_index("Acronym").loc[P.columns]
    th = pd.read_csv(ROOT / "cz" / "SignalsTheoryChecked.csv").set_index("signalname")["theory"]
    doc["group"] = doc["theory"] = th.reindex(P.columns)
    return P, doc


def load_kns(daily=False, signed=True, drop=0.2):
    """Kozak, Nagel and Santosh (2020) authors' anomaly portfolios. drop: maximum share of missing dates."""
    f = "managed_portfolios_anom_d_50.csv" if daily else "managed_portfolios_anom_50.csv"
    D = pd.read_csv(ROOT / "kns" / f)
    D["date"] = pd.to_datetime(D["date"], format="%m/%d/%Y" if daily else "%m/%Y")
    if not daily:
        D["date"] += pd.offsets.MonthEnd(0)
    D = D.set_index("date").sort_index()
    mkt = D.pop("rme")
    D = D.drop(columns="re_ew")
    D.columns = [c[2:] for c in D.columns]
    D = D.loc[:, D.isna().mean() <= drop]
    if signed:
        D = D * pd.Series(KNS_SIGN)[D.columns]
    return D, mkt


def load_ff_daily():
    a = pd.read_csv(ROOT / "kns" / "F-F_Research_Data_5_Factors_2x3_daily.csv", parse_dates=["Date"]).set_index("Date")
    m = pd.read_csv(ROOT / "kns" / "F-F_Momentum_Factor_daily.csv", parse_dates=["Date"]).set_index("Date")
    a["Mom"] = m.iloc[:, 0]
    return a / 100


def load_jkp_world():
    """Jensen, Kelly and Pedersen world factors: tercile 3 minus tercile 1, capped value weights, multiplied by
    the published sign; at least 10 stocks in each leg. Returns (T x 153 frame in %, metadata)."""
    f = next((ROOT / "jkp").glob("*all_factors*.csv"))
    d = pd.read_csv(f, parse_dates=["date"])
    R = d.pivot_table(index="date", columns=["name", "pf"], values="ret")
    n = d.pivot_table(index="date", columns=["name", "pf"], values="n")
    names = sorted(d["name"].unique())
    hi = R.xs(3.0, axis=1, level="pf")[names]
    lo = R.xs(1.0, axis=1, level="pf")[names]
    ok = (n.xs(3.0, axis=1, level="pf")[names] >= 10) & (n.xs(1.0, axis=1, level="pf")[names] >= 10)
    o = pd.read_csv(Path(__file__).with_name("jkp_factor_meta.csv")).set_index("char").loc[names]
    # eleven variants carry no citation: they count as published with the JKP paper itself (2023)
    meta = pd.DataFrame({"sign": o["direction"].astype(float), "group": o["theme"], "Year": o["pub_year"].fillna(2023), "cite": o["cite"]})
    L = ((hi - lo).where(ok) * meta["sign"]) * 100
    L.index = L.index + pd.offsets.MonthEnd(0)
    return L.sort_index(), meta
