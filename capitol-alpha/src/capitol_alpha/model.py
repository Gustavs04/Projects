"""Scoring models.

1. CompositeScore -- the production model used by the screen. A transparent
   linear multi-signal composite of rank-normalised cross-sectional scores, the
   standard construction in quantitative equity (Grinold & Kahn 2000; an
   equal/IC-weighted composite is hard to beat out of sample, DeMiguel,
   Garlappi & Uppal 2009). Weights are set from the evidence in the report
   (information coefficients measured in this data, shrunk toward the sign
   and magnitude reported in the literature) -- see EVIDENCE below.

2. WalkForwardRanker -- an optional gradient-boosting ranker for when daily
   prices are available (fixed-horizon labels). Expanding-window training
   with a purge gap equal to the label horizon (Lopez de Prado 2018, ch. 7)
   so that no training label overlaps the test period.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Evidence table: in-sample rank IC of each component measured in this
# project (outputs/tables/*.csv) and the prior from the literature.
# The weight is proportional to max(0, shrunk IC); signals without evidence
# get zero weight but are still displayed in the screen.
# ----------------------------------------------------------------------------
EVIDENCE: dict[str, dict] = {  # numbers = outputs/results.json of the Sep-2026 run
    "congress_breadth": {
        "measured_ic": 0.091, "ic_t": 6.1, "prior": "+ (breadth of ownership, Chen-Hong-Stein 2002)",
        "caveat": "Concentrated in the most-traded mega caps; IC 0.027 (t=1.7) excluding the top-10 tickers",
    },
    "lobbying_intensity": {
        "measured_ic": 0.142, "ic_t": 4.8, "prior": "+ (Chen, Parsley & Yang 2015)",
        "caveat": "44 weekly cohorts only (one year), horizon < 1y; FM t=3.2 after controlling for activity",
    },
    "contract_flow": {
        "measured_ic": np.nan, "ic_t": np.nan, "prior": "+ (Pyun 2025; announcement-return studies)",
        "caveat": "Only one month of awards exported -> untestable here; literature prior only",
    },
    "congress_net_flow": {
        "measured_ic": -0.002, "ic_t": -0.25, "prior": "0 post-STOCK Act (Belmont et al. 2022)",
        "caveat": "No predictive power in 82k probes (2015-2026); displayed, not scored",
    },
    "wsb_attention": {  # abnormal attention *spike*, among WSB-mentioned stocks
        "measured_ic": -0.100, "ic_t": -5.4, "prior": "- long-run (Da et al. 2011; Barber et al. 2022)",
        "caveat": "FM t=-4.9 controlling for mention level; IC -0.021 (t=-1.8) ex top-10 tickers; "
                  "only scored when WSB data is fresh (export ends Feb-2025)",
    },
}

DEFAULT_WEIGHTS: dict[str, float] = {
    # Evidence-based, shrunk and rounded (see docs/METHODOLOGY.md D7):
    "congress_breadth": 0.40,
    "lobbying_intensity": 0.40,
    "contract_flow": 0.20,     # literature prior only (untestable with one month of data)
    "congress_net_flow": 0.0,  # no predictive power -> displayed only
    "wsb_attention": -0.15,    # contrarian: spikes underperform; NaN (stale/unmentioned) = neutral
}


def rank_normal(x: pd.Series) -> pd.Series:
    """Cross-sectional rank -> standard-normal score, Phi^-1((rank - 0.5)/n).

    Robust to heavy tails and to zero-inflated inputs (e.g. most stocks have
    no contracts: they tie at the bottom instead of collapsing the MAD).
    Rank transforms are standard for characteristic-based models
    (Gu, Kelly & Xiu 2020). NaN stays NaN.
    """
    from scipy.stats import norm

    x = pd.to_numeric(x, errors="coerce")
    n = x.notna().sum()
    if n == 0:
        return x
    r = x.rank(method="average")
    return pd.Series(norm.ppf((r - 0.5) / n), index=x.index)


def robust_z(x: pd.Series, clip: float = 3.0) -> pd.Series:
    """Cross-sectional robust z-score: (x - median) / (1.4826 * MAD), clipped."""
    x = pd.to_numeric(x, errors="coerce")
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    if not np.isfinite(mad) or mad == 0:
        sd = x.std()
        mad = sd if sd and np.isfinite(sd) and sd > 0 else 1.0
    return ((x - med) / mad).clip(-clip, clip)


@dataclass
class CompositeScore:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    fill_missing: float = 0.0  # a missing component is neutral (z = 0)

    def component_z(self, comps: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: rank_normal(comps[c]) for c in self.weights if c in comps}).fillna(self.fill_missing)

    def score(self, comps: pd.DataFrame) -> pd.DataFrame:
        z = self.component_z(comps)
        w = pd.Series({k: v for k, v in self.weights.items() if k in z.columns}, dtype=float)
        total = w.abs().sum()
        s = z[w.index].mul(w, axis=1).sum(axis=1) / (total if total > 0 else 1.0)
        out = z.add_prefix("z_")
        out["score"] = s
        out["score_pctile"] = s.rank(pct=True)
        return out


def ic_weights(ic: pd.Series, shrink: float = 0.5, floor_zero: bool = True) -> pd.Series:
    """Weights proportional to shrunk information coefficients.

    With (approximately) uncorrelated signals the IR-maximising weight is
    proportional to IC / sigma^2 (Grinold & Kahn 2000); with standardised
    signals this reduces to proportional to IC. `shrink` pulls estimates
    toward 0 to account for estimation error and multiple testing.
    """
    w = ic.fillna(0.0) * (1 - shrink)
    if floor_zero:
        w = w.clip(lower=0)
    return w / w.abs().sum() if w.abs().sum() > 0 else w


# ----------------------------------------------------------------------------
class WalkForwardRanker:
    """Expanding-window, purged walk-forward gradient boosting.

    panel: rows = (date, ticker) with feature columns and a forward label
    whose horizon is `horizon_days`. For each test month m the model is
    trained on rows with date < start(m) - horizon_days (purge) so that no
    training label's window overlaps the test period.
    """

    def __init__(self, features: list[str], label: str, horizon_days: int,
                 min_train_months: int = 24, params: dict | None = None):
        self.features, self.label, self.horizon = features, label, horizon_days
        self.min_train_months = min_train_months
        self.params = params or {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15,
                                 "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                                 "colsample_bytree": 0.8, "reg_lambda": 1.0, "verbose": -1}

    def _model(self):
        try:
            from lightgbm import LGBMRegressor
            return LGBMRegressor(**self.params)
        except ImportError:  # pragma: no cover
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=15)

    def fit_predict(self, panel: pd.DataFrame, date_col: str = "date") -> pd.Series:
        """Out-of-sample predictions aligned to `panel.index` (NaN where the
        row was never in a test fold)."""
        original_index = panel.index
        panel = panel.dropna(subset=[self.label]).sort_values(date_col, kind="stable")
        months = panel[date_col].dt.to_period("M")
        uniq = months.unique()
        preds = pd.Series(np.nan, index=panel.index)
        for m in uniq[self.min_train_months:]:
            test = months == m
            cutoff = m.start_time - pd.Timedelta(days=int(self.horizon * 1.5))  # trading->calendar days
            train = panel[date_col] < cutoff
            if train.sum() < 500:
                continue
            mdl = self._model()
            mdl.fit(panel.loc[train, self.features], panel.loc[train, self.label])
            preds[test] = mdl.predict(panel.loc[test, self.features])
        return preds.reindex(original_index)
