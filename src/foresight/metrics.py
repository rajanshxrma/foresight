"""Point-accuracy, quantile-calibration, and interval-coverage metrics.

Shared by every model in the comparison (`evaluate.py`) so all three are
scored identically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binomtest


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error, as a percentage (0-100 scale).

    Safe here because CO2 ppm is always comfortably positive (no
    near-zero-denominator blowup risk, unlike MAPE on series that cross zero).
    """
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100.0)


def pinball_loss(actual: np.ndarray, predicted_quantile: np.ndarray, q: float) -> float:
    """Mean pinball (quantile) loss for a single quantile q in (0, 1).

    Penalizes under-prediction and over-prediction asymmetrically around q:
    at q=0.5 this reduces to half the mean absolute error.
    """
    actual = np.asarray(actual)
    predicted_quantile = np.asarray(predicted_quantile)
    diff = actual - predicted_quantile
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def mean_pinball_loss(
    actual: np.ndarray, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray
) -> float:
    """Average of the pinball loss at quantiles 0.1, 0.5, 0.9 -- the single
    number used to pick the winning model (lower is better; see evaluate.py).
    """
    return float(
        np.mean(
            [
                pinball_loss(actual, q10, 0.1),
                pinball_loss(actual, q50, 0.5),
                pinball_loss(actual, q90, 0.9),
            ]
        )
    )


def empirical_coverage(
    actual: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[float, int]:
    """Fraction of steps where actual fell inside [lower, upper], and the raw count."""
    actual = np.asarray(actual)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    within = (actual >= lower) & (actual <= upper)
    return float(np.mean(within)), int(np.sum(within))


def coverage_binomial_test(count_within: int, n: int, nominal: float = 0.90) -> float:
    """Two-sided p-value testing whether observed coverage differs
    significantly from the nominal level (e.g. 90%), via a real binomial
    test -- not just eyeballing whether the interval "exists".
    """
    result = binomtest(count_within, n, p=nominal, alternative="two-sided")
    return float(result.pvalue)


@dataclass
class ModelMetrics:
    mae: float
    rmse: float
    mape: float
    pinball_q10: float
    pinball_q50: float
    pinball_q90: float
    mean_pinball: float
    coverage_90: float
    coverage_count: int
    coverage_n: int
    coverage_pvalue: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_all_metrics(
    actual: np.ndarray,
    point: np.ndarray,
    lower_90: np.ndarray,
    upper_90: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    nominal_coverage: float = 0.90,
) -> ModelMetrics:
    """Compute the full metrics set for one model's forecast over its test
    horizon. `point` drives MAE/RMSE/MAPE. `lower_90`/`upper_90` (5th/95th
    percentile) drive the coverage/binomial-test calibration check. `q10`/
    `q50`/`q90` (10th/50th/90th percentile -- a *different* pair of tail
    quantiles than lower_90/upper_90, not reused from them) drive pinball
    loss, matching each model's own forecast() output.
    """
    coverage, count = empirical_coverage(actual, lower_90, upper_90)
    n = len(np.asarray(actual))
    pvalue = coverage_binomial_test(count, n, nominal=nominal_coverage)
    return ModelMetrics(
        mae=mae(actual, point),
        rmse=rmse(actual, point),
        mape=mape(actual, point),
        pinball_q10=pinball_loss(actual, q10, 0.1),
        pinball_q50=pinball_loss(actual, q50, 0.5),
        pinball_q90=pinball_loss(actual, q90, 0.9),
        mean_pinball=mean_pinball_loss(actual, q10, q50, q90),
        coverage_90=coverage,
        coverage_count=count,
        coverage_n=n,
        coverage_pvalue=pvalue,
    )
