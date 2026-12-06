"""Checks for the feature-set comparison math."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from bhsl.compare import SortedScores, paired_lift, per_date_auc


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    # Rounded so there are many tied scores.
    p = np.round(rng.random(500) * 0.3 + 0.2 * y, 2)
    return y, p


def test_auc_matches_sklearn_with_ties(scores):
    y, p = scores
    assert SortedScores(y, p).auc() == pytest.approx(roc_auc_score(y, p))


def test_weighted_auc_equals_auc_on_resampled_rows(scores):
    y, p = scores
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(y), len(y))
    weights = np.bincount(idx, minlength=len(y))
    assert SortedScores(y, p).auc(weights) == pytest.approx(roc_auc_score(y[idx], p[idx]))


def test_paired_lift_zero_for_identical_predictions(scores):
    y, p = scores
    dates = pd.date_range("2010-01-01", periods=50).repeat(10)
    frame = pd.DataFrame({"Date": dates, "label": y, "prob": p})
    row = paired_lift(frame, frame.copy(), n_boot=50, rng=np.random.default_rng(0))
    assert row["delta_auc"] == 0
    assert row["delta_auc_lo"] == row["delta_auc_hi"] == 0
    assert row["delta_brier"] == 0


def test_better_scores_give_positive_lift(scores):
    y, p = scores
    dates = pd.date_range("2010-01-01", periods=50).repeat(10)
    uninformative = np.random.default_rng(2).random(len(y))
    base = pd.DataFrame({"Date": dates, "label": y, "prob": uninformative})
    new = pd.DataFrame({"Date": dates, "label": y, "prob": p})
    row = paired_lift(base, new, n_boot=200, rng=np.random.default_rng(0))
    assert row["delta_auc"] > 0 and row["delta_auc_lo"] > 0
    assert row["p_auc_no_better"] < 0.05


def test_per_date_auc_ignores_single_class_dates():
    dates = pd.to_datetime(["2020-01-01"] * 4 + ["2020-01-02"] * 3)
    y = np.array([0, 1, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8, 0.5, 0.6, 0.7])
    aucs = per_date_auc(dates, y, p)
    assert aucs.iloc[0] == 1.0
    assert np.isnan(aucs.iloc[1])
