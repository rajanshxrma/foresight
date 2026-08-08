"""Unit tests for foresight.drift's pure statistics functions.

These are synthetic-known-shift sanity checks of the KS-test/CUSUM
*implementation* itself -- deliberately separate from the real-data drift
demonstration in `run_drift_analysis` (see `test_evaluate.py`/README for
that), so a bug in the statistic wouldn't hide behind "well the real CO2
data happened to show drift anyway."
"""

from __future__ import annotations

import numpy as np

from foresight.drift import cusum, ks_test_block


def test_ks_test_block_same_distribution_high_pvalue():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, size=300)
    block = rng.normal(0, 1, size=200)
    stat, pvalue = ks_test_block(reference, block)
    assert 0 <= stat <= 1
    assert pvalue > 0.05  # should NOT reject "same distribution"


def test_ks_test_block_known_shift_low_pvalue():
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, size=300)
    # a large, unambiguous mean shift -- the statistic must catch this
    shifted = rng.normal(3, 1, size=200)
    stat, pvalue = ks_test_block(reference, shifted)
    assert pvalue < 0.001
    assert stat > 0.5


def test_ks_test_block_known_variance_shift_low_pvalue():
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, size=400)
    # same mean, much larger variance -- KS should still catch a distribution change
    wider = rng.normal(0, 5, size=400)
    stat, pvalue = ks_test_block(reference, wider)
    assert pvalue < 0.01


def test_cusum_exact_values():
    # hand-computable: cumulative sum of [1, 1, 1, 1] is [1, 2, 3, 4]
    result = cusum(np.array([1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_allclose(result, [1.0, 2.0, 3.0, 4.0])


def test_cusum_zero_mean_stays_near_zero():
    rng = np.random.default_rng(3)
    # zero-mean noise: CUSUM should wander but not drift off linearly
    noise = rng.normal(0, 1, size=1000)
    path = cusum(noise)
    # a persistent-mean-shift CUSUM over 1000 steps at |mean|=1 would reach
    # +-1000; zero-mean noise should stay far below that
    assert abs(path[-1]) < 200


def test_cusum_persistent_shift_accumulates_linearly():
    # a constant standardized-residual mean of 0.5 must accumulate to
    # exactly n * 0.5 -- this is what makes CUSUM sensitive to a small but
    # persistent drift that a single block's KS test might miss
    shifted = np.full(100, 0.5)
    path = cusum(shifted)
    assert path[-1] == 50.0
    assert np.all(np.diff(path) == 0.5)
