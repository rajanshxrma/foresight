"""Unit tests for foresight.metrics -- hand-computed expected values."""

from __future__ import annotations

import numpy as np
import pytest

from foresight.metrics import (
    compute_all_metrics,
    coverage_binomial_test,
    empirical_coverage,
    mae,
    mape,
    mean_pinball_loss,
    pinball_loss,
    rmse,
)


def test_mae_hand_computed():
    actual = np.array([10.0, 20.0, 30.0])
    predicted = np.array([12.0, 18.0, 33.0])
    # |2| + |2| + |3| = 7, / 3
    assert mae(actual, predicted) == pytest.approx(7 / 3)


def test_rmse_hand_computed():
    actual = np.array([0.0, 0.0])
    predicted = np.array([3.0, 4.0])
    # sqrt((9+16)/2) = sqrt(12.5)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(12.5))


def test_mape_hand_computed():
    actual = np.array([100.0, 200.0])
    predicted = np.array([110.0, 180.0])
    # |10/100| + |20/200| = 0.10 + 0.10 -> mean 0.10 -> 10%
    assert mape(actual, predicted) == pytest.approx(10.0)


def test_pinball_loss_at_median_equals_half_mae():
    actual = np.array([10.0, 20.0, 5.0])
    predicted = np.array([12.0, 18.0, 5.0])
    # at q=0.5, pinball loss is exactly half of MAE
    assert pinball_loss(actual, predicted, 0.5) == pytest.approx(mae(actual, predicted) / 2)


def test_pinball_loss_penalizes_underprediction_more_at_high_quantile():
    actual = np.array([10.0])
    under = np.array([5.0])  # predicted below actual
    over = np.array([15.0])  # predicted above actual
    # at q=0.9, under-prediction should cost more than over-prediction by the same margin
    loss_under = pinball_loss(actual, under, 0.9)
    loss_over = pinball_loss(actual, over, 0.9)
    assert loss_under > loss_over


def test_pinball_loss_zero_for_perfect_forecast():
    actual = np.array([1.0, 2.0, 3.0])
    assert pinball_loss(actual, actual, 0.1) == pytest.approx(0.0)
    assert pinball_loss(actual, actual, 0.9) == pytest.approx(0.0)


def test_mean_pinball_loss_averages_three_quantiles():
    actual = np.array([10.0, 20.0])
    q10 = np.array([8.0, 18.0])
    q50 = np.array([10.0, 20.0])
    q90 = np.array([12.0, 22.0])
    expected = np.mean(
        [
            pinball_loss(actual, q10, 0.1),
            pinball_loss(actual, q50, 0.5),
            pinball_loss(actual, q90, 0.9),
        ]
    )
    assert mean_pinball_loss(actual, q10, q50, q90) == pytest.approx(expected)


def test_empirical_coverage_all_within():
    actual = np.array([1.0, 2.0, 3.0])
    lower = np.array([0.0, 0.0, 0.0])
    upper = np.array([5.0, 5.0, 5.0])
    cov, count = empirical_coverage(actual, lower, upper)
    assert cov == pytest.approx(1.0)
    assert count == 3


def test_empirical_coverage_partial():
    actual = np.array([1.0, 10.0, 3.0, 20.0])
    lower = np.array([0.0, 0.0, 0.0, 0.0])
    upper = np.array([5.0, 5.0, 5.0, 5.0])
    cov, count = empirical_coverage(actual, lower, upper)
    assert count == 2
    assert cov == pytest.approx(0.5)


def test_coverage_binomial_test_matches_nominal_gives_high_pvalue():
    # 90 of 100 within a 90%-nominal interval is exactly the expected rate
    p = coverage_binomial_test(count_within=90, n=100, nominal=0.90)
    assert p > 0.5


def test_coverage_binomial_test_far_from_nominal_gives_low_pvalue():
    # only 50 of 100 within a supposedly 90% interval -- badly miscalibrated
    p = coverage_binomial_test(count_within=50, n=100, nominal=0.90)
    assert p < 0.01


def test_compute_all_metrics_returns_finite_plausible_values():
    rng = np.random.default_rng(0)
    actual = 370 + rng.normal(0, 1, size=36)
    point = actual + rng.normal(0, 0.5, size=36)
    lower_90 = point - 3
    upper_90 = point + 3
    q10 = point - 1
    q50 = point
    q90 = point + 1
    m = compute_all_metrics(actual, point, lower_90, upper_90, q10, q50, q90)
    d = m.to_dict()
    for key, value in d.items():
        assert np.isfinite(value), f"{key} is not finite: {value}"
    assert d["mae"] >= 0
    assert d["rmse"] >= d["mae"]  # RMSE >= MAE always (Jensen's inequality on L2 vs L1)
    assert 0 <= d["coverage_90"] <= 1
    assert 0 <= d["coverage_pvalue"] <= 1
