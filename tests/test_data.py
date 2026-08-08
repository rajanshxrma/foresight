"""Unit tests for foresight.data."""

from __future__ import annotations

import pandas as pd

from foresight.data import (
    TEST_HORIZON,
    VAL_HORIZON,
    chronological_split,
    load_co2_monthly,
    load_co2_weekly,
    split_at_cutoff,
    train_full_and_test,
)


def test_load_co2_weekly_shape():
    weekly = load_co2_weekly()
    # the real bundled record: 2,284 weekly observations, 1958-03-29 to 2001-12-29
    assert len(weekly) == 2284
    assert weekly.index.is_monotonic_increasing
    assert weekly.index.min() == pd.Timestamp("1958-03-29")


def test_load_co2_monthly_shape_and_no_nans():
    monthly = load_co2_monthly()
    # weekly resampled to monthly leaves ~526 rows; must be gap-free after
    # interpolation since every downstream model assumes a regular grid
    assert 520 <= len(monthly) <= 530
    assert monthly.isna().sum() == 0
    assert monthly.index.freqstr == "MS" or pd.infer_freq(monthly.index) == "MS"


def test_load_co2_monthly_plausible_range():
    monthly = load_co2_monthly()
    # real Mauna Loa CO2 over 1958-2001 rose from the mid-310s to the low 370s ppm
    assert 310 < monthly.min() < 320
    assert 365 < monthly.max() < 380
    # CO2 rose monotonically enough that the series end is well above its start
    assert monthly.iloc[-1] > monthly.iloc[0]


def test_chronological_split_sizes_and_order():
    monthly = load_co2_monthly()
    train, val, test = chronological_split(monthly)
    assert len(test) == TEST_HORIZON
    assert len(val) == VAL_HORIZON
    assert len(train) + len(val) + len(test) == len(monthly)
    # strictly chronological: train ends before val starts, val ends before test starts
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()


def test_split_at_cutoff_truncates_and_returns_future():
    monthly = load_co2_monthly()
    train, future = split_at_cutoff(monthly, "1970-01-01", horizon=12)
    assert train.index.max() == pd.Timestamp("1970-01-01")
    assert len(future) == 12
    assert future.index.min() > train.index.max()


def test_train_full_and_test_covers_whole_series_with_no_gap():
    monthly = load_co2_monthly()
    train_full, test = train_full_and_test(monthly)
    assert len(test) == TEST_HORIZON
    assert len(train_full) + len(test) == len(monthly)
    assert train_full.index.max() < test.index.min()
    # test should be exactly the last TEST_HORIZON months
    pd.testing.assert_index_equal(test.index, monthly.index[-TEST_HORIZON:])


def test_split_at_cutoff_near_series_end_truncates_future():
    monthly = load_co2_monthly()
    last = monthly.index.max()
    cutoff = (last - pd.DateOffset(months=5)).strftime("%Y-%m-%d")
    train, future = split_at_cutoff(monthly, cutoff, horizon=36)
    # only ~5 months of real future remain past this cutoff
    assert len(future) <= 5
