"""Corporate lobbying (Lobbying Disclosure Act LD-2 reports) via Quiver.

How to read the raw rows
------------------------
* One row = one quarterly LD-2 report by a *registrant* (a lobbying firm, or
  the company itself when it lobbies in-house) on behalf of a *client*.
* `Amount` = lobbying income (outside firm) or expenses (self-filer) for the
  quarter, rounded to the nearest $10,000; amounts under $5,000 are reported
  as 0, so 0 does NOT mean "no lobbying".
* LD-2s are due 20 days after quarter end (Jan 20 / Apr 20 / Jul 20 /
  Oct 20), which is why filings cluster in Jan, Apr, Jul and Oct. We map
  each filing to the quarter *preceding* its filing date.
* Double counting: a self-filing company's reported expenses already include
  what it pays outside firms. Following OpenSecrets' methodology, when a
  client self-files for a quarter we use its own figure and drop outside
  firms' income for that quarter.
* `Issue` holds the LDA general issue-area codes (78 codes, newline
  separated); `Specific_Issue` is free text (bills, agencies, topics).
* Ticker mapping is Quiver's fuzzy entity match and is sometimes wrong
  (e.g. "FALCON HEALTHCARE INC." -> ALC). `audit_ticker_mapping` flags rows
  whose client name is dissimilar to the ticker's company name.

Research priors: Chen, Parsley & Yang (2015) -- high lobbying-intensity
portfolios outperform over the following 3 years; Borisov, Goldman & Gupta
(2016) -- lobbying creates firm value; Hill et al. (2013).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .text import name_similarity, normalize_company

# LDA general issue codes -> broader policy themes.
ISSUE_THEMES: dict[str, str] = {
    "Taxation/Internal Revenue Code": "Tax", "Tariff (miscellaneous tariff bills)": "Trade",
    "Trade (domestic/foreign)": "Trade", "Health Issues": "Health", "Medicare/Medicaid": "Health",
    "Pharmacy": "Health", "Medical/Disease Research/Clinical Labs": "Health",
    "Defense": "Defense & Security", "Homeland Security": "Defense & Security",
    "Aerospace": "Defense & Security", "Intelligence and Surveillance": "Defense & Security",
    "Budget/Appropriations": "Budget & Government", "Government Issues": "Budget & Government",
    "Energy/Nuclear": "Energy & Environment", "Environment/Superfund": "Energy & Environment",
    "Fuel/Gas/Oil": "Energy & Environment", "Utilities": "Energy & Environment",
    "Clean Air and Water (quality)": "Energy & Environment", "Natural Resources": "Energy & Environment",
    "Financial Institutions/Investments/Securities": "Finance", "Banking": "Finance",
    "Insurance": "Finance", "Accounting": "Finance", "Bankruptcy": "Finance",
    "Telecommunications": "Tech & Telecom", "Computer Industry": "Tech & Telecom",
    "Science/Technology": "Tech & Telecom", "Communications/Broadcasting/Radio/TV": "Tech & Telecom",
    "Copyright/Patent/Trademark": "Tech & Telecom", "Media (information/publishing)": "Tech & Telecom",
    "Transportation": "Transport", "Aviation/Airlines/Airports": "Transport",
    "Automotive Industry": "Transport", "Railroads": "Transport", "Marine/Maritime/Boating/Fisheries": "Transport",
    "Trucking/Shipping": "Transport",
    "Labor Issues/Antitrust/Workplace": "Labor & Antitrust", "Unemployment": "Labor & Antitrust",
    "Agriculture": "Agriculture & Food", "Food Industry (safety, labeling, etc.)": "Agriculture & Food",
    "Manufacturing": "Industry", "Small Business": "Industry", "Consumer Issues/Safety/Products": "Consumer",
}

# Keyword themes in the free-text Specific_Issue field.
KEYWORD_THEMES: dict[str, str] = {
    "tariffs_trade": r"TARIFF|SECTION 232|SECTION 301|EXPORT CONTROL|TRADE AGREEMENT|CUSTOMS|DE MINIMIS",
    "china": r"\bCHINA\b|CHINESE|\bPRC\b|OUTBOUND INVESTMENT|BIOSECURE",
    "ai_semis": r"ARTIFICIAL INTELLIGENCE|\bAI\b|SEMICONDUCTOR|\bCHIPS\b|DATA CENTER",
    "tax_credits": r"TAX CREDIT|SECTION 174|\bR&D\b|TCJA|45X|45Y|48E|45V|BIG BEAUTIFUL BILL|RECONCILIATION",
    "drug_pricing": r"DRUG PRIC|\b340B\b|\bPBM|PHARMACY BENEFIT|MOST FAVORED NATION|MEDICARE NEGOTIATION|IRA DRUG",
    "defense_budget": r"\bNDAA\b|NATIONAL DEFENSE AUTHORIZATION|DEFENSE APPROPRIATIONS|GOLDEN DOME|SHIPBUILDING",
    "energy_policy": r"\bLNG\b|NUCLEAR|PERMITTING|RENEWABLE|CLEAN ENERGY|OIL AND GAS|PIPELINE|GRID",
    "crypto": r"CRYPTO|DIGITAL ASSET|STABLECOIN|BLOCKCHAIN|GENIUS ACT|CLARITY ACT",
    "privacy_online": r"PRIVACY|KIDS ONLINE|SECTION 230|CONTENT MODERATION|DATA SECURITY",
    "antitrust": r"ANTITRUST|COMPETITION POLICY|MERGER REVIEW",
}
BILL_RE = re.compile(r"\b(?:H\.?\s?R\.?|S\.|H\.?\s?RES\.?|S\.?\s?RES\.?|H\.?J\.?\s?RES\.?)\s?\d{1,5}\b", re.I)


def clean_lobbying(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["filed_at"] = pd.to_datetime(df["Date"])
    df["report_quarter"] = df["filed_at"].dt.to_period("Q") - 1
    df["ticker"] = df["Ticker"].astype("string").str.upper().str.strip()
    df["amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    df["client_norm"] = df["Client"].map(normalize_company)
    df["registrant_norm"] = df["Registrant"].map(normalize_company)
    df["self_filed"] = [
        (a == b) or (name_similarity(a, b) >= 0.85) for a, b in zip(df["client_norm"], df["registrant_norm"])
    ]
    issues = df["Issue"].astype("string").fillna("")
    df["issue_codes"] = issues.map(lambda s: [x.strip() for x in re.split(r"\s*\n\s*", s) if x.strip()])
    df["n_issue_codes"] = df["issue_codes"].map(len)
    df["themes"] = df["issue_codes"].map(lambda xs: sorted({ISSUE_THEMES.get(x, "Other") for x in xs}))
    spec = df["Specific_Issue"].astype("string").fillna("")
    df["n_bills"] = spec.map(lambda s: len(set(m.upper().replace(" ", "") for m in BILL_RE.findall(s))))
    for k, pat in KEYWORD_THEMES.items():
        df[f"kw_{k}"] = spec.str.contains(pat, case=False, regex=True)
    # Amendments: Quiver's export has no report-period column, so an amended
    # LD-2 (or a batch of late/amended filings on one day) lands in the same
    # inferred quarter as the original. Keep only the latest filing per
    # client-registrant-quarter (amendments supersede, as OpenSecrets does).
    df = df.sort_values("filed_at")
    df["superseded"] = df.duplicated(["Client", "Registrant", "report_quarter"], keep="last")
    return df.sort_index()


def audit_ticker_mapping(lob: pd.DataFrame, reference_names: pd.Series, threshold: float = 0.5) -> pd.DataFrame:
    """Compare lobbying client names with a reference company name per ticker
    (e.g. the modal `Company` in the congressional file).

    Returns lob with `ref_name`, `name_score` and `mapping_suspect`.
    Tickers without a reference name are left unflagged (NaN score).
    """
    ref = reference_names.map(normalize_company)
    out = lob.copy()
    out["ref_name"] = out["ticker"].map(ref)
    # 'TWINLOGIC STRATEGIES ON BEHALF OF T-MOBILE USA INC' -> 'T-MOBILE USA INC'
    core = out["Client"].astype("string").fillna("").str.upper()
    core = core.str.replace(r"^.*\bON BEHALF OF\b", "", regex=True).str.replace(r"\(FORMERLY[^)]*\)", "", regex=True)
    client_core = core.map(normalize_company)
    scores = []
    for a, b in zip(client_core, out["ref_name"].fillna("")):
        s = name_similarity(a, b) if b else np.nan
        if b and a and np.isfinite(s) and a.split()[0] == b.split()[0]:
            s = max(s, 0.75)  # same leading token: 'ALPHABET' vs 'ALPHABET CLASS A'
        scores.append(s)
    out["name_score"] = scores
    out["mapping_suspect"] = out["name_score"] < threshold
    return out


def quarterly_spend(lob: pd.DataFrame, amendments: str = "latest") -> pd.DataFrame:
    """Ticker x quarter lobbying spend with OpenSecrets de-duplication
    (self-filed expenses replace outside income).

    amendments="latest": keep the most recent filing per client-registrant-
    quarter (best estimate today). amendments="first": keep the original
    filing -- point-in-time safe for back-tests, because a later amendment is
    not known at the original filing date.
    """
    rows = []
    key = ["Client", "Registrant", "report_quarter"]
    if amendments == "first":
        lob = lob.sort_values("filed_at", kind="stable").drop_duplicates(key, keep="first")
    elif "superseded" in lob:
        lob = lob[~lob["superseded"]]
    for (t, q), g in lob.groupby(["ticker", "report_quarter"]):
        self_rows = g[g["self_filed"]]
        spend = self_rows["amount"].sum() if len(self_rows) else g["amount"].sum()
        rows.append({
            "ticker": t, "quarter": q, "spend": spend,
            "self_filed": bool(len(self_rows)),
            "n_outside_firms": g.loc[~g["self_filed"], "Registrant"].nunique(),
            "n_reports": len(g),
            "n_issue_codes": len({c for cs in g["issue_codes"] for c in cs}),
            "n_bills": int(g["n_bills"].sum()),
        })
    return pd.DataFrame(rows)


def ticker_features(lob: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per-ticker lobbying features using reports filed on or before `asof`."""
    asof = asof or lob["filed_at"].max()
    d = lob[lob["filed_at"] <= asof]
    q = quarterly_spend(d)
    latest_q = (pd.Timestamp(asof).to_period("Q") - 1)
    ttm_quarters = [latest_q - i for i in range(4)]
    ttm = q[q["quarter"].isin(ttm_quarters)]
    feats = ttm.groupby("ticker").agg(
        lobby_spend_ttm=("spend", "sum"),
        lobby_quarters_active=("quarter", "nunique"),
        lobby_outside_firms=("n_outside_firms", "max"),
        lobby_issue_codes=("n_issue_codes", "max"),
        lobby_bills=("n_bills", "sum"),
    )
    last = ttm[ttm["quarter"] == latest_q].set_index("ticker")["spend"]
    prev = ttm[ttm["quarter"] < latest_q].groupby("ticker")["spend"].mean()
    feats["lobby_spend_last_q"] = last.reindex(feats.index).fillna(0.0)
    feats["lobby_spend_growth"] = np.log1p(feats["lobby_spend_last_q"]) - np.log1p(prev.reindex(feats.index).fillna(0.0))
    themes = (d.explode("themes").groupby(["ticker", "themes"]).size().rename("n").reset_index()
              .sort_values(["ticker", "n"], ascending=[True, False]))
    feats["lobby_top_themes"] = themes.groupby("ticker")["themes"].agg(lambda s: ", ".join(s.head(3)))
    kw = [c for c in d.columns if c.startswith("kw_")]
    kwf = d.groupby("ticker")[kw].any()
    feats["lobby_hot_topics"] = kwf.apply(lambda r: ", ".join(c[3:] for c, v in r.items() if v), axis=1).reindex(feats.index)
    feats["lobby_latest_quarter"] = str(latest_q)
    return feats
