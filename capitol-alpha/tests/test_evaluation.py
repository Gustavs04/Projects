import numpy as np
import pandas as pd
import pytest

from capitol_alpha.er_probe import ERProbe
from capitol_alpha.evaluation import (
    cohort_percentile, deflated_sharpe_ratio, expected_max_sharpe, fama_macbeth, mean_test, newey_west_se,
    rank_ic,
)


def test_newey_west_equals_iid_se_with_zero_lags(rng):
    x = rng.normal(size=5000)
    assert newey_west_se(x, lags=0) == pytest.approx(x.std() / np.sqrt(len(x)), rel=1e-3)


def test_newey_west_inflates_for_autocorrelated_series(rng):
    e = rng.normal(size=4000)
    x = np.convolve(e, np.ones(10) / 10, mode="valid")  # MA(9): strong positive autocorrelation
    assert newey_west_se(x, lags=20) > 2 * newey_west_se(x, lags=0)


def test_cohort_percentile_is_uniform_within_cohort():
    df = pd.DataFrame({"c": [1] * 4 + [2] * 2, "v": [10, 30, 20, 40, 5, 1]})
    p = cohort_percentile(df, "v", "c")
    assert p.tolist() == [0.125, 0.625, 0.375, 0.875, 0.75, 0.25]


def test_rank_ic_and_fama_macbeth_recover_signal(rng):
    n, k = 200, 60
    df = pd.DataFrame({"c": np.repeat(np.arange(k), n), "x": rng.normal(size=n * k)})
    df["y"] = 0.3 * df["x"] + rng.normal(size=n * k)
    ic = rank_ic(df, "x", "y", "c")
    assert 0.2 < ic.mean() < 0.35
    fm = fama_macbeth(df, "y", ["x"], "c", lags=0)
    assert fm.loc["x", "coef"] == pytest.approx(0.3, abs=0.03)
    assert fm.loc["x", "t"] > 10
    t = mean_test(ic, lags=0)
    assert t["t"] > 10


def test_deflated_sharpe_penalises_many_trials(rng):
    r = pd.Series(rng.normal(0.0005, 0.01, 2000))
    one = deflated_sharpe_ratio(r, n_trials=1)
    many = deflated_sharpe_ratio(r, n_trials=100)
    assert one["dsr"] == pytest.approx(one["psr"])
    assert many["dsr"] < one["dsr"]
    assert expected_max_sharpe(0.01, 10) < expected_max_sharpe(0.01, 1000)


def test_er_probe_forward_window_and_missing():
    trades = pd.DataFrame({"ticker": ["A", "A", "B"],
                           "traded_date": pd.to_datetime(["2024-01-05", "2024-02-01", "2024-01-03"]),
                           "excess_return": [10.0, 7.0, -3.0]})
    p = ERProbe(trades)
    look = p.lookup(["A", "A", "B", "C", "A"],
                    pd.to_datetime(["2024-01-03", "2024-01-10", "2024-01-03", "2024-01-03", "2024-01-31"]),
                    forward_days=5)
    assert look.loc[0, "probe_er"] == 10.0 and look.loc[0, "probe_gap_days"] == 2
    assert np.isnan(look.loc[1, "probe_er"])  # next probe 22 days later: outside window
    assert look.loc[2, "probe_er"] == -3.0 and look.loc[2, "probe_gap_days"] == 0
    assert np.isnan(look.loc[3, "probe_er"])  # unknown ticker
    assert look.loc[4, "probe_er"] == 7.0
