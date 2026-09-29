"""Small text-interpretation helpers shared by several datasets.

Government disclosure data is mostly free text written by clerks, brokers
and lobbyists. These helpers turn the most informative parts of that text
into flags. Every regex is deliberately conservative: a false "discretionary"
label is cheaper than silently dropping a real trade.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- names
_CORP_SUFFIXES = re.compile(
    r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|LLC|L\.L\.C|LP|L\.P|PLC|"
    r"HOLDINGS?|GROUP|THE|N\.?A|SA|AG|NV|SE|CLASS [A-Z]|COMMON STOCK|COM|SHS|ORD|ADR|"
    r"SERVICES|US|USA|AMERICA|NORTH|INTERNATIONAL|INTL|ENTERPRISES?|TRUST)\b"
)


def normalize_company(name: object) -> str:
    """Upper-case, strip punctuation and legal suffixes: 'Apple Inc.' -> 'APPLE'."""
    if name is None or (isinstance(name, float) and np.isnan(name)) or name is pd.NA:
        return ""
    s = str(name).upper()
    s = s.split(" - ")[0]  # 'APPLE INC. - COMMON STOCK' -> 'APPLE INC.'
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^A-Z0-9 &]", " ", s)
    s = _CORP_SUFFIXES.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


_DISPLAY_TAIL = re.compile(
    r"[\s,]*\b(CMN|COMMON STOCK|COMMON SHARES|COMMON|COM|ORDINARY SHARES?|ORD(?:INARY)?|CLASS [A-Z]\b.*|CL [A-Z]\b.*|"
    r"SHARES OF BENEFICIAL INTEREST.*|NEW)\s*$|\s*\(DELAWARE\)\s*$", re.I)


def display_company(name: object) -> str:
    """'MICRON TECHNOLOGY, INC. CMN' -> 'MICRON TECHNOLOGY, INC.'"""
    if name is None or name is pd.NA or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).split(" - ")[0].strip()
    for _ in range(3):
        s = _DISPLAY_TAIL.sub("", s).strip()
    return s


def name_similarity(a: str, b: str) -> float:
    """Similarity in [0, 1] between two normalised company names.

    Max of (token-set Jaccard, sequence ratio, prefix containment). Used to
    audit Quiver's entity matching of lobbying clients to tickers.
    """
    if not a or not b:
        return np.nan
    ta, tb = set(a.split()), set(b.split())
    jacc = len(ta & tb) / len(ta | tb)
    seq = SequenceMatcher(None, a, b).ratio()
    contain = 1.0 if (a.startswith(b) or b.startswith(a)) else 0.0
    return float(max(jacc, seq, contain))


# ---------------------------------------------------------------- congress descriptions
NON_DISCRETIONARY_RE = re.compile(
    r"DIVIDEND|REINVEST|\bDRIP\b|REBALANC|MANAGED|\bUMA\b|PARAMETRIC|\bTLH\b|TAX[- ]?LOSS|"
    r"DISCRETIONARY ACCOUNT|ACCOUNT CLOS|CLOSE (?:THE )?ACCOUNT|IN ERROR|EXERCIS|MERGER|"
    r"ACQUI(?:RED|SITION)|SPIN[- ]?OFF|TRANSFER|GIFT|INHERIT|ROLLOVER|CONFLICT|CAPITAL CALL|"
    r"\bVEST|\bRSU\b|REQUIRED MINIMUM|\bRMD\b|TENDER|MATURED|MATURITY|REDEMPTION|REDEEMED|"
    r"AUTOMATIC|FAILED TO NOTIFY|WITHOUT MY KNOWLEDGE|BROKER PURCHASED",
    flags=re.IGNORECASE,
)
RETIREMENT_RE = re.compile(r"\bIRA\b|IRA'S|401\s?\(?K|403\s?\(?B|ROTH|\bSEP\b|RETIRE|PENSION|\bTSP\b", re.I)
SPOUSE_RE = re.compile(r"SPOUSE|WIFE|HUSBAND|\bSP\b|DEPENDENT|CHILD|\bDC\s?#?\d", re.I)
OPTION_RE = re.compile(r"(?<!CAPITAL )\bCALLS?\b(?! MAKE)|\bPUTS?\b|OPTION TYPE|CALL OPTION|PUT OPTION", re.I)
CALL_RE = re.compile(r"(?<!CAPITAL )\bCALLS?\b", re.I)
PUT_RE = re.compile(r"\bPUTS?\b", re.I)
SHORT_RE = re.compile(r"SHORT SALE|SOLD SHORT|COVERED SHORT|\bSHORT\b", re.I)
FUND_NAME_RE = re.compile(
    r"\bETF\b|\bETN\b|ISHARES|SPDR|VANGUARD|PROSHARES|DIREXION|INVESCO QQQ|SELECT SECTOR|"
    r"\bINDEX\b|\bFUND\b|\bFD\b|MUTUAL|PORTFOLIO|MONEY MARKET|WISDOMTREE|SCHWAB [A-Z ]*ETF",
    re.I,
)
MUTUAL_FUND_TICKER_RE = re.compile(r"^[A-Z]{4}X$")
VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")

# Inverse / short ETFs: a *purchase* is a bearish bet (Molk & Partnoy 2024).
INVERSE_ETFS = {
    "SH", "PSQ", "SDS", "QID", "SQQQ", "SPXU", "SPXS", "DOG", "DXD", "SDOW", "RWM", "TWM",
    "TZA", "SRTY", "SOXS", "TECS", "FAZ", "SKF", "LABD", "DRV", "ERY", "YANG", "EDZ", "HDGE",
    "TBF", "TBT", "TMV", "SJB", "BITI", "UVXY", "VXX", "VIXY",
}


def any_match(series: pd.Series, pattern: re.Pattern) -> pd.Series:
    return series.fillna("").astype(str).str.contains(pattern, regex=True)
