import numpy as np
import pandas as pd

from capitol_alpha import contracts as C
from capitol_alpha import lobbying as L
from capitol_alpha import patents as PT
from capitol_alpha import wsb as W
from capitol_alpha.model import CompositeScore, ic_weights, rank_normal
from capitol_alpha.text import display_company, name_similarity, normalize_company


def test_normalize_and_similarity():
    assert normalize_company("Apple Inc. - Common Stock") == "APPLE"
    assert name_similarity(normalize_company("ALPHABET INC."), normalize_company("Alphabet Inc Class A")) > 0.9
    assert name_similarity("THURGOOD MARSHALL COLLEGE FUND", "MARSH") < 0.5
    assert display_company("MICRON TECHNOLOGY, INC. CMN") == "MICRON TECHNOLOGY, INC."


def _lob(rows):
    base = {"Date": "2026-01-15 10:00", "Amount": 100000, "Ticker": "XYZ", "Issue": "Taxation/Internal Revenue Code",
            "Specific_Issue": "H.R. 1 tariffs on China", "Client": "XYZ CORP", "Registrant": "BIG LOBBY LLC"}
    return L.clean_lobbying(pd.DataFrame([{**base, **r} for r in rows]))


def test_lobbying_quarter_mapping_and_dedup():
    lob = _lob([
        {"Client": "XYZ CORP", "Registrant": "XYZ CORPORATION", "Amount": 500000},  # self-filed
        {"Registrant": "BIG LOBBY LLC", "Amount": 80000},                          # outside firm
        {"Client": "XYZ CORP", "Registrant": "XYZ CORPORATION", "Amount": 450000,   # amendment, later
         "Date": "2026-02-10 09:00"},
        {"Date": "2026-04-18 10:00", "Registrant": "BIG LOBBY LLC", "Amount": 70000},
    ])
    assert str(lob.loc[0, "report_quarter"]) == "2025Q4"
    assert str(lob.loc[3, "report_quarter"]) == "2026Q1"
    assert lob.loc[0, "self_filed"] and not lob.loc[1, "self_filed"]
    assert lob.loc[0, "superseded"] and not lob.loc[2, "superseded"]
    q = L.quarterly_spend(lob).set_index("quarter")["spend"]
    assert q[pd.Period("2025Q4")] == 450000  # self-filed amendment only; outside income not added
    assert q[pd.Period("2026Q1")] == 70000
    assert lob.loc[0, "kw_tariffs_trade"] and lob.loc[0, "kw_china"] and lob.loc[0, "n_bills"] == 1


def test_lobbying_mapping_audit_handles_on_behalf_of():
    lob = _lob([{"Client": "TWINLOGIC STRATEGIES ON BEHALF OF T-MOBILE USA INC", "Ticker": "TMUS"},
                {"Client": "THURGOOD MARSHALL COLLEGE FUND", "Ticker": "MRSH"}])
    aud = L.audit_ticker_mapping(lob, pd.Series({"TMUS": "T-MOBILE US, INC.", "MRSH": "MARSH CMN"}))
    assert not aud.loc[0, "mapping_suspect"]
    assert aud.loc[1, "mapping_suspect"]


def test_contract_classification():
    d = pd.Series(["EXPRESS REPORT: MEDICAL SURGICAL PRIME VENDOR EXPENDITURES FOR THE MONTH OF AUG",
                   "JAMES E WOODWARD INC ORDEF000685 E17", "CARTRIDGE,TONER", "DESIGN-BUILD CONSTRUCTION OF PIER",
                   "ORDER 10 OF INDEFINITE DELIVERY INDEFINITE QUANTITY (IDIQ) FOR EHR", "something else"])
    assert C.classify_description(d).tolist() == ["expenditure_report", "equipment_rental_vendor", "supplies_small",
                                                  "construction", "vehicle_idiq_bpa", "other"]


def test_wsb_quality_and_point_in_time_features():
    dates = pd.date_range("2024-01-01", periods=60)
    rows = []
    for i, d in enumerate(dates):
        rows.append({"Ticker": "GME", "Datetime": d, "Mentions": 10 if i < 50 else 200, "Calls": 20, "Puts": 10,
                     "Sentiment": 0.1, "YOLO": 0, "Rocket": 1, "Stimulus": 0, "FOMO": 0, "Diamonds": 0, "Moon": 0})
        rows.append({"Ticker": "E", "Datetime": d, "Mentions": 30, "Calls": 0, "Puts": 0, "Sentiment": 0.0,
                     "YOLO": 0, "Rocket": 0, "Stimulus": 0, "FOMO": 0, "Diamonds": 0, "Moon": 0})
    w = W.clean_wsb(pd.DataFrame(rows))
    q = W.ticker_quality(w)
    assert q.loc["E", "ambiguous"] and not q.loc["GME", "ambiguous"]
    panel = W.attention_panel(w, exclude={"E"})
    f = W.features_at(panel, ["GME", "GME", "AAPL"], [dates[50], dates[53], dates[53]], lag_days=1)
    # on dates[50] the spike (day 50) is not yet known with a 1-day lag
    assert f.loc[0, "mentions"] == 10
    assert f.loc[1, "abn_attention_7d"] > 1.0
    assert f.loc[2, "mentions_7d"] == 0.0  # never mentioned -> zero attention


def test_composite_score_rank_normal_and_weights():
    comps = pd.DataFrame({"congress_breadth": [0, 1, 2, 3], "lobbying_intensity": [0, 0, 0, 5],
                          "contract_flow": [0, 0, 0, 0], "congress_net_flow": [9, -9, 9, -9],
                          "wsb_attention": [np.nan] * 4}, index=list("ABCD"))
    s = CompositeScore().score(comps)
    assert s["score"].idxmax() == "D" and s["score"].idxmin() == "A"
    # zero-weight components cannot move the ranking
    comps2 = comps.assign(congress_net_flow=[-9, 9, -9, 9])
    assert (CompositeScore().score(comps2)["score"] == s["score"]).all()
    r = rank_normal(pd.Series([1.0, 2.0, 3.0]))
    assert r.iloc[1] == 0 and r.iloc[0] == -r.iloc[2]
    w = ic_weights(pd.Series({"a": 0.1, "b": 0.05, "c": -0.02}))
    assert w["c"] == 0 and np.isclose(w.sum(), 1)


def test_patents_features_on_synthetic_export():
    raw = pd.DataFrame({
        "Ticker": ["AAA"] * 6 + ["BBB"] * 2,
        "Date": ["2021-03-01", "2022-03-01", "2023-03-01", "2025-06-01", "2025-07-01", "2025-08-01",
                 "2025-05-01", "2025-06-01"],
        "Claims": [10, 12, 14, 20, 22, 24, 5, 7],
        "IPC": ["G06F 16/00", "G06F 17/00", "G06N 3/08", "H01M 10/05", "H01M 4/13", "G06N 3/04", "A61K 9/00", "A61K 31/00"],
        "Abstract": ["database index method", "database query system", "neural network training",
                     "battery electrode lithium", "lithium battery cathode", "neural network pruning",
                     "drug delivery tablet", "drug compound formulation"],
    })
    p = PT.clean_patents(raw)
    f = PT.ticker_features(p, asof=pd.Timestamp("2025-09-01"))
    assert f.loc["AAA", "patent_count_ttm"] == 3
    assert f.loc["AAA", "patent_mean_claims"] == 22
    assert f.loc["AAA", "patent_growth"] > 0
    assert 0 < f.loc["AAA", "patent_tech_drift"] <= 1
    assert np.isnan(f.loc["BBB", "patent_tech_drift"])  # no prior history
    assert "patent_novelty" in f
