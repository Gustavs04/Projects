"""Known-answer tests for the price-based engine on synthetic prices."""
import numpy as np
import pandas as pd
import pytest

from capitol_alpha.backtest import calendar_time_portfolio, event_study, long_short
from capitol_alpha.model import WalkForwardRanker


@pytest.fixture
def prices():
    dates = pd.bdate_range("2024-01-01", periods=60)
    up = 100 * 1.01 ** np.arange(60)       # +1% every day
    down = 100 * 0.99 ** np.arange(60)     # -1% every day
    flat = np.full(60, 100.0)
    return pd.DataFrame({"UP": up, "DOWN": down, "SPY": flat}, index=dates)


def test_event_study_bhar_known_answer(prices):
    ev = pd.DataFrame({"ticker": ["UP", "DOWN"], "public_date": [prices.index[5]] * 2,
                       "signal_direction": [1, -1]})
    bhar = event_study(ev, prices, horizons=(1, 5))
    # entry at close of the first trading day AFTER the public date
    assert bhar.loc[0, "bhar_1"] == pytest.approx(0.01)
    assert bhar.loc[0, "bhar_5"] == pytest.approx(1.01 ** 5 - 1)
    # a correct sell of DOWN is a positive signed BHAR
    assert bhar.loc[1, "bhar_5"] == pytest.approx(1 - 0.99 ** 5)


def test_event_study_no_lookahead_on_weekend_disclosure(prices):
    sat = prices.index[5] + pd.Timedelta(days=(5 - prices.index[5].weekday()) % 7 or 7)
    ev = pd.DataFrame({"ticker": ["UP"], "public_date": [sat], "signal_direction": [1]})
    t0 = prices.index[prices.index > sat][0]
    b = event_study(ev, prices, horizons=(1,))
    assert b.loc[0, "bhar_1"] == pytest.approx(0.01)
    assert t0 > sat


def test_calendar_time_portfolio_returns_and_costs(prices):
    ev = pd.DataFrame({"ticker": ["UP"], "public_date": [prices.index[10]]})
    port = calendar_time_portfolio(ev, prices, hold_days=5, cost_bps=10, max_weight=1.0)
    held = port[port["invested"]]
    assert len(held) == 5
    assert held.index[0] == prices.index[12]  # entry close t0 = idx 11, first return idx 12
    assert np.allclose(held["gross"], 0.01)
    assert port["turnover"].sum() == pytest.approx(2.0)  # buy 100% then sell 100%
    assert port["cost"].sum() == pytest.approx(2.0 * 10 / 1e4)


def test_long_short_is_spread(prices):
    buys = pd.DataFrame({"ticker": ["UP"], "public_date": [prices.index[10]]})
    sells = pd.DataFrame({"ticker": ["DOWN"], "public_date": [prices.index[10]]})
    pl = calendar_time_portfolio(buys, prices, hold_days=5, cost_bps=0, max_weight=1.0)
    ps = calendar_time_portfolio(sells, prices, hold_days=5, cost_bps=0, max_weight=1.0)
    ls = long_short(pl, ps)
    assert np.allclose(ls.to_numpy(), 0.02)


def test_walk_forward_purges_overlapping_labels(rng):
    dates = pd.date_range("2018-01-01", "2021-12-31", freq="W")
    panel = pd.DataFrame({"date": np.repeat(dates, 30)})
    panel["x"] = rng.normal(size=len(panel))
    panel["y"] = 0.5 * panel["x"] + rng.normal(size=len(panel))
    m = WalkForwardRanker(["x"], "y", horizon_days=63, min_train_months=12,
                          params={"n_estimators": 50, "verbose": -1, "min_child_samples": 20})
    pred = m.fit_predict(panel)
    assert pred.index.equals(panel.index)
    first_pred_date = panel.loc[pred.notna(), "date"].min()
    assert first_pred_date >= pd.Timestamp("2019-01-01")
    ok = pred.notna()
    assert np.corrcoef(pred[ok], panel.loc[ok, "y"])[0, 1] > 0.2
