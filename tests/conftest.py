"""Shared pytest fixtures for foresight's test suite."""

from __future__ import annotations

import pandas as pd
import pytest

from foresight.data import load_co2_monthly


@pytest.fixture(scope="session")
def co2_monthly() -> pd.Series:
    """The real, full monthly Mauna Loa CO2 series (~526 months)."""
    return load_co2_monthly()


@pytest.fixture(scope="session")
def co2_short(co2_monthly: pd.Series) -> pd.Series:
    """A short real slice (last 8 years, ~96 months) for fast pipeline tests.

    Real data, not synthetic -- just fewer months, so SARIMAX/PyMC/LSTM fits
    in the pipeline test layer run in seconds instead of minutes.
    """
    return co2_monthly.iloc[-96:]


@pytest.fixture()
def isolated_tracking(tmp_path, monkeypatch):
    """Point MLflow at a throwaway tracking store for this test only.

    Every test that logs or reads MLflow runs must use this fixture --
    without it, tests would read and write the real project's ./mlruns,
    the exact "testing against a live state file" mistake this fixture
    exists to rule out.
    """
    tracking_dir = tmp_path / "mlruns"
    monkeypatch.setenv("FORESIGHT_TRACKING_URI", f"file:{tracking_dir}")
    return tracking_dir
