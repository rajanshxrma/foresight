"""Mauna Loa CO2 data loading, monthly resampling, and chronological splitting.

The raw series is the weekly Mauna Loa atmospheric CO2 record bundled inside
``statsmodels`` itself (``statsmodels.datasets.co2``) -- no download URL, no
registration, no network call. It ships as a real (if slightly old, ending
1998) NOAA/Scripps flask-sample record, 2,284 weekly observations from
1958-03-29 to 2001-12-29.
"""

from __future__ import annotations

import pandas as pd
from statsmodels.datasets.co2 import load_pandas

# H=36 months is the LSTM's fixed multi-output forecast horizon (see deep.py)
# and is used as the held-out test window for every model, so all three are
# compared on exactly the same evaluation horizon.
TEST_HORIZON = 36

# months held out immediately before the test window, used only by the LSTM
# for early stopping (SARIMAX and the Bayesian model don't need a val split
# at all -- they aren't tuned against it -- but the split is shared so every
# model trains on an identical `train` series).
VAL_HORIZON = 24


def load_co2_weekly() -> pd.Series:
    """Load the raw weekly Mauna Loa CO2 series bundled inside statsmodels."""
    df = load_pandas().data
    series = df["co2"].copy()
    series.index = pd.DatetimeIndex(series.index)
    series.name = "co2"
    return series


def load_co2_monthly() -> pd.Series:
    """Resample the weekly series to a monthly mean.

    The weekly record has 59 missing weekly readings (real instrument
    outages, not injected), which leave 5 calendar months with zero weekly
    observations after resampling (1958-06, 1958-10, 1964-02, 1964-03,
    1964-04). Those single-month gaps are linear-interpolated rather than
    dropped, since SARIMAX/PyMC/the LSTM all assume a regular monthly grid
    with no missing steps. This affects 5 of 526 months (~1%).
    """
    weekly = load_co2_weekly()
    monthly = weekly.resample("MS").mean()
    monthly = monthly.interpolate(method="linear")
    monthly.name = "co2"
    return monthly


def chronological_split(
    series: pd.Series,
    test_horizon: int = TEST_HORIZON,
    val_horizon: int = VAL_HORIZON,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Split a monthly series into (train, val, test), oldest-to-newest.

    No shuffling anywhere -- this is a time series, and a random split would
    leak future information into training.
    """
    n = len(series)
    test_start = n - test_horizon
    val_start = test_start - val_horizon
    train = series.iloc[:val_start]
    val = series.iloc[val_start:test_start]
    test = series.iloc[test_start:]
    return train, val, test


def train_full_and_test(
    series: pd.Series, test_horizon: int = TEST_HORIZON
) -> tuple[pd.Series, pd.Series]:
    """Split into (everything except the held-out test horizon, test).

    This -- not the 3-way `chronological_split` -- is what all three models
    are actually fit on for the head-to-head comparison: SARIMAX and the
    Bayesian regression have no tunable hyperparameter selected via a held-
    out validation set, so there's no reason to withhold `val` months from
    them. The LSTM is the one model that does need a validation split for
    early stopping, and it carves that out of its own training windows
    internally (see `deep.py`'s `val_frac`) rather than needing the external
    `val` series from `chronological_split` -- so all three models end up
    training on the identical time range (`train_full`, i.e. train+val
    combined) and are evaluated on the identical held-out `test` horizon.
    """
    n = len(series)
    test_start = n - test_horizon
    return series.iloc[:test_start], series.iloc[test_start:]


def split_at_cutoff(
    series: pd.Series, cutoff: str, horizon: int = TEST_HORIZON
) -> tuple[pd.Series, pd.Series]:
    """Truncate a series at `cutoff` (inclusive) for retraining.

    Returns (train, future) where `train` is everything up to and including
    `cutoff`, and `future` is up to `horizon` months immediately after it
    (shorter than `horizon`, or empty, if the series runs out) -- used by
    `foresight retrain` to evaluate against whatever real future actually
    exists past the new cutoff.
    """
    cutoff_ts = pd.Timestamp(cutoff)
    train = series.loc[:cutoff_ts]
    future = series.loc[cutoff_ts:].iloc[1 : horizon + 1]
    return train, future
