"""Federal contract awards (USAspending / FPDS) via Quiver.

How to read the raw rows
------------------------
* One row = one contract action mapped to a listed parent company.
* `Amount` = dollars *obligated* by that action. $0 rows are typically base
  IDIQ / BPA vehicles (a hunting licence: no money until task orders come),
  or administrative actions -- they are not zero-value news.
* Many rows are routine: GSA schedule orders (fleet vehicles, office supply),
  monthly "EXPRESS REPORT" prime-vendor expenditure summaries, maintenance.
  We classify descriptions so that the signal focuses on new/large awards.
* The signal that matters is size *relative to the firm* (Pyun 2025: contract
  size predicts long-term returns; event studies find positive announcement
  returns scaled by contract/firm size). Market cap is not in Quiver's file,
  so relative size is computed only when a market-cap table is supplied.
* Ticker mapping is fuzzy (e.g. "JAMES E WOODWARD INC" -> WWD); the vendor
  name is often embedded in the description and can be audited the same way
  as lobbying.
"""
from __future__ import annotations


import numpy as np
import pandas as pd

# Ordered: first match wins.
CATEGORY_RULES: list[tuple[str, str]] = [
    ("expenditure_report", r"EXPRESS REPORT|EXPENDITURES FOR THE MONTH"),
    # USFS emergency equipment rental agreements: '<VENDOR> INC ORDEF000685 E17'
    # -- small vendors, frequently fuzzy-matched to an unrelated listed ticker.
    ("equipment_rental_vendor", r"\b[A-Z]{3,6}F?\d{6}\b\s*E\d+|\bEERA\b"),
    ("supplies_small", r"TONER|CARTRIDGE|\bTAPE\b|WRENCH|CHISEL|MIRROR|FASTENER|PLIERS|SCREWDRIVER|HAMMER|"
                       r"OFFICE SUPPL|BATTER(?:Y|IES)|GLOVES|\bPAPER\b"),
    ("food_commodities", r"COMMODITIES FOR USG|FOOD DONATION|USDA FOODS"),
    ("utilities", r"ELECTRIC(?:AL)? CHARGES|UTILIT|WASTE REMOVAL|NATURAL GAS|WATER SERVICE"),
    ("vehicle_idiq_bpa", r"\bIDIQ\b|INDEFINITE DELIVERY|\bBPA\b|BLANKET PURCHASE|MULTIPLE[- ]AWARD|\bGWAC\b"),
    ("modification_option", r"MODIFICATION|\bMOD\b|OPTION (?:YEAR|PERIOD)|EXERCISE (?:OF )?OPTION|EXTEN[DS]|\bP000\d"),
    ("construction", r"CONSTRUCT|DESIGN[- ]BUILD|RENOVAT|REPAIR AND ALTER|PIER|FACILIT(?:Y|IES) UPGRADE"),
    ("vehicles_fleet", r"VEHICLE|\bSUV\b|SEDAN|PICKUP|TRUCK|\bVAN\b|FLEET"),
    ("it_software", r"SOFTWARE|LICENS|CLOUD|\bSAAS\b|CYBER|\bIT\b|INFORMATION TECHNOLOGY|DATA|NETWORK|COMPUTER|SERVER"),
    ("medical_pharma", r"PHARMA|MEDICAL|MEDICATION|DRUG|VACCINE|SURGICAL|HEALTH|CLINICAL|LAB(?:ORATORY)?\b"),
    ("defense_security", r"DEFENSE|MUNITION|MISSILE|AIRCRAFT|DETENTION|RADIO|TACTICAL|SECURITY|WEAPON|BORDER"),
    ("maintenance_support", r"MAINTENANCE|SUPPORT|SERVICE AGREEMENT|REPAIR|CALIBRAT|WARRANTY"),
    ("professional_services", r"CONSULT|PROFESSIONAL|TECHNICAL SERVICES|PROGRAM MANAGEMENT|ADVISORY|STAFFING|\bSOAR\b"),
]
ROUTINE_CATEGORIES = {"expenditure_report", "vehicles_fleet", "maintenance_support", "supplies_small",
                      "utilities", "equipment_rental_vendor", "food_commodities"}
# FAR 2.101 micro-purchase threshold: purchases below it need no competition
# and are not material news for a listed company.
MICRO_PURCHASE_USD = 10_000


def classify_description(desc: pd.Series) -> pd.Series:
    d = desc.astype("string").fillna("").str.upper()
    out = pd.Series("other", index=desc.index, dtype="object")
    assigned = pd.Series(False, index=desc.index)
    for name, pat in CATEGORY_RULES:
        hit = d.str.contains(pat, regex=True) & ~assigned
        out[hit] = name
        assigned |= hit
    return out


def clean_contracts(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["date"] = pd.to_datetime(df["Date"])
    df["ticker"] = df["Ticker"].astype("string").str.upper().str.strip()
    df["amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    df["agency"] = df["Agency"].astype("string")
    df["category"] = classify_description(df["Description"])
    df["zero_dollar"] = df["amount"] <= 0
    df["micro_purchase"] = (df["amount"] > 0) & (df["amount"] < MICRO_PURCHASE_USD)
    df["routine"] = df["category"].isin(ROUTINE_CATEGORIES) | df["micro_purchase"]
    df["vendor_name_suspect"] = df["category"].eq("equipment_rental_vendor")
    return df


def ticker_features(con: pd.DataFrame, asof: pd.Timestamp | None = None, window_days: int = 30,
                    market_cap: pd.Series | None = None) -> pd.DataFrame:
    asof = asof or con["date"].max()
    d = con[(con["date"] <= asof) & (con["date"] > asof - pd.Timedelta(days=window_days))]
    nr = d[~d["routine"]]
    g = d.groupby("ticker")
    feats = pd.DataFrame({
        "contract_awards": g.size(),
        "contract_amount": g["amount"].sum(),
        "contract_amount_nonroutine": nr.groupby("ticker")["amount"].sum(),
        "contract_max_award": g["amount"].max(),
        "contract_agencies": g["agency"].nunique(),
        "contract_zero_dollar_vehicles": d[d["category"] == "vehicle_idiq_bpa"].groupby("ticker").size(),
    }).fillna({"contract_amount_nonroutine": 0.0, "contract_zero_dollar_vehicles": 0})
    feats["contract_top_agency"] = d.groupby(["ticker", "agency"])["amount"].sum().reset_index() \
        .sort_values("amount", ascending=False).drop_duplicates("ticker").set_index("ticker")["agency"]
    top = d.sort_values("amount", ascending=False).drop_duplicates("ticker").set_index("ticker")
    feats["contract_largest_desc"] = top["Description"].astype("string").str.slice(0, 90)
    feats["contract_largest_category"] = top["category"]
    feats["log_contract_amount"] = np.log10(1 + feats["contract_amount_nonroutine"])
    if market_cap is not None:
        feats["contract_to_mcap_bps"] = 1e4 * feats["contract_amount"] / market_cap.reindex(feats.index)
    return feats
