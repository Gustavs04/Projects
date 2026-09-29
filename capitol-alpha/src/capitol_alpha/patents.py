"""U.S. patent grants (Quiver "Patents" dataset) -- OPTIONAL module.

No patents export was included in the files analysed for this report, so
this module is tested on synthetic data only. It auto-detects the columns
of a Quiver patents export (or a USPTO/PatentsView extract) and builds
per-ticker innovation features grounded in the literature:

* patent_count_ttm / growth  -- innovation output (Hirshleifer, Hsu & Li 2013
  use patents per R&D dollar, "innovative efficiency", which predicts
  returns; R&D is not in Quiver's data so we report counts and growth).
* mean_claims                -- number of claims is a standard patent-scope /
  quality proxy (Lanjouw & Schankerman 2004).
* tech_breadth               -- number of distinct CPC/IPC classes.
* tech_drift                 -- 1 - cosine similarity between the firm's
  class mix in the last year and in the prior years (in the spirit of
  Quiver's "Tech Drift" metric and of Kelly, Papanikolaou, Seru & Taddy 2021
  text-based novelty): large values = the firm is moving into new
  technologies.
* novelty                    -- 1 - max TF-IDF cosine similarity of each new
  patent's title/abstract to the firm's earlier patents (Kelly et al. 2021
  simplified): high = new directions, not incremental filings.

Interpretation cautions: grant dates lag applications by ~2-3 years, so the
information in a grant is old; count-based signals favour large firms;
market reactions to grants are short-lived (Kogan et al. 2017 measure value
from the 3-day announcement return).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

CANDIDATES = {
    "ticker": ["Ticker", "ticker", "Symbol"],
    "date": ["Date", "date", "GrantDate", "Grant_Date", "grant_date", "patent_date", "Published"],
    "claims": ["Claims", "claims", "NumClaims", "num_claims", "Claims_Count"],
    "classes": ["IPC", "ipc", "CPC", "cpc", "Class", "Classification", "cpc_section", "Classes"],
    "text": ["Abstract", "abstract", "Title", "title", "patent_title", "Description"],
}


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    found = {}
    for k, opts in CANDIDATES.items():
        found[k] = next((c for c in opts if c in df.columns), None)
    if found["ticker"] is None or found["date"] is None:
        raise ValueError(f"Patents file needs ticker and date columns; got {list(df.columns)}")
    return found


def clean_patents(raw: pd.DataFrame) -> pd.DataFrame:
    cols = detect_columns(raw)
    out = pd.DataFrame({"ticker": raw[cols["ticker"]].astype("string").str.upper().str.strip(),
                        "date": pd.to_datetime(raw[cols["date"]], errors="coerce")})
    out["claims"] = pd.to_numeric(raw[cols["claims"]], errors="coerce") if cols["claims"] else np.nan
    if cols["classes"]:
        # keep the 4-character CPC/IPC subclass (e.g. 'G06F'), a common granularity
        out["classes"] = raw[cols["classes"]].astype("string").fillna("").map(
            lambda s: sorted({m[:4] for m in re.findall(r"[A-HY]\d{2}[A-Z]", s.upper())}))
    else:
        out["classes"] = [[] for _ in range(len(out))]
    out["text"] = raw[cols["text"]].astype("string").fillna("") if cols["text"] else ""
    return out.dropna(subset=["date"])


def _class_vector(lists: pd.Series) -> pd.Series:
    return pd.Series([c for cs in lists for c in cs]).value_counts(normalize=True) if len(lists) else pd.Series(dtype=float)


def _cosine(a: pd.Series, b: pd.Series) -> float:
    idx = a.index.union(b.index)
    x, y = a.reindex(idx).fillna(0).to_numpy(), b.reindex(idx).fillna(0).to_numpy()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den > 0 else np.nan


def novelty_scores(p: pd.DataFrame) -> pd.Series:
    """1 - max cosine similarity (TF-IDF) of each patent to the same firm's
    earlier patents. NaN for a firm's first patent or empty text."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    out = pd.Series(np.nan, index=p.index)
    if not p["text"].astype(str).str.strip().any():
        return out
    vec = TfidfVectorizer(stop_words="english", min_df=1, max_features=20000)
    X = vec.fit_transform(p["text"].astype(str))
    for _, idx in p.sort_values("date").groupby("ticker").indices.items():
        rows = p.sort_values("date").index[idx]
        pos = [p.index.get_loc(r) for r in rows]
        for k in range(1, len(pos)):
            sims = (X[pos[:k]] @ X[pos[k]].T).toarray().ravel()
            out.iloc[pos[k]] = 1 - sims.max() if sims.size else np.nan
    return out


def ticker_features(p: pd.DataFrame, asof: pd.Timestamp | None = None, with_novelty: bool = True) -> pd.DataFrame:
    asof = asof or p["date"].max()
    p = p[p["date"] <= asof].copy()
    if with_novelty:
        p["novelty"] = novelty_scores(p)
    last = p[p["date"] > asof - pd.Timedelta(days=365)]
    prev = p[(p["date"] <= asof - pd.Timedelta(days=365)) & (p["date"] > asof - pd.Timedelta(days=4 * 365))]
    g = last.groupby("ticker")
    feats = pd.DataFrame({
        "patent_count_ttm": g.size(),
        "patent_mean_claims": g["claims"].mean(),
        "patent_tech_breadth": g["classes"].agg(lambda s: len({c for cs in s for c in cs})),
    })
    prev_rate = prev.groupby("ticker").size() / 3.0
    feats["patent_growth"] = np.log1p(feats["patent_count_ttm"]) - np.log1p(prev_rate.reindex(feats.index).fillna(0))
    drift = {}
    for t in feats.index:
        a, b = _class_vector(last.loc[last["ticker"] == t, "classes"]), _class_vector(prev.loc[prev["ticker"] == t, "classes"])
        drift[t] = 1 - _cosine(a, b) if len(a) and len(b) else np.nan
    feats["patent_tech_drift"] = pd.Series(drift)
    if with_novelty:
        feats["patent_novelty"] = g["novelty"].mean()
    return feats
