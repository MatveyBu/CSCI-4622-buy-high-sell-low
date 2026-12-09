"""Checks for the backtest accounting."""

import numpy as np
import pandas as pd
import pytest

from bhsl.backtest import strategy_returns


def frame(excess, prob, dates, base_prob=0.5):
    return pd.DataFrame({
        "Date": dates, "Ticker": np.tile([f"T{i}" for i in range(10)], len(set(dates))),
        "test_year": 2010, "vol_regime": "low", "trend_regime": "bull",
        "excess_return": excess, "prob": prob, "base_prob": base_prob,
    })


def test_perfect_foresight_long_short_and_costs():
    dates = np.repeat(pd.to_datetime(["2010-01-04", "2010-01-11"]), 10)
    excess = np.tile(np.linspace(-0.05, 0.04, 10), 2)
    r = strategy_returns(frame(excess, excess, dates), cost_bps=10, quantile=0.2)
    # Long the top 2 (0.03, 0.04), short the bottom 2 (-0.05, -0.04).
    assert r["long_short_gross"].iloc[0] == pytest.approx(0.035 - (-0.045))
    # First period: both legs bought from scratch (turnover 1) -> 2 sides x 2 legs x 10 bps.
    assert r["long_short_gross"].iloc[0] - r["long_short_net"].iloc[0] == pytest.approx(0.004)
    # Same holdings next period: no trading, no cost.
    assert r["turnover_long"].iloc[1] == 0
    assert r["long_short_net"].iloc[1] == pytest.approx(r["long_short_gross"].iloc[1])


def test_timing_flips_pay_both_legs_twice():
    dates = np.repeat(pd.to_datetime(["2010-01-04", "2010-01-11", "2010-01-19"]), 10)
    excess = np.full(30, 0.01)
    prob = np.r_[np.full(10, 0.6), np.full(10, 0.4), np.full(10, 0.4)]
    r = strategy_returns(frame(excess, prob, dates), cost_bps=10)
    assert list(r["timing_side"]) == [1, -1, -1]
    assert list(r["timing_gross"]) == pytest.approx([0.01, -0.01, -0.01])
    assert list(r["timing_gross"] - r["timing_net"]) == pytest.approx([0.002, 0.004, 0.0])
    assert list(r["always_long_gross"]) == pytest.approx([0.01] * 3)
