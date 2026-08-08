"""Classical baseline: a fixed-order SARIMAX model.

The order -- SARIMA(1,1,1)(1,1,1,12) -- is not grid-searched. It's a
reasonable choice by inspection for a series with one clear nonstationary
trend and a strong 12-month seasonal cycle (one seasonal difference, one
seasonal AR/MA term each), but it's arbitrary in the sense that a proper
`pmdarima.auto_arima` or grid search over (p,d,q)(P,D,Q,12) might do better.
Stated here rather than implied otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults

ORDER = (1, 1, 1)
SEASONAL_ORDER = (1, 1, 1, 12)


class ClassicalForecaster:
    """A fitted SARIMAX(1,1,1)(1,1,1,12) model with Gaussian forecast intervals."""

    def __init__(self, order: tuple = ORDER, seasonal_order: tuple = SEASONAL_ORDER):
        self.order = order
        self.seasonal_order = seasonal_order
        self.results: SARIMAXResults | None = None

    def fit(self, train: pd.Series) -> "ClassicalForecaster":
        model = SARIMAX(
            train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.results = model.fit(disp=False, maxiter=200)
        return self

    def forecast(self, horizon: int, alpha: float = 0.10) -> pd.DataFrame:
        """Return a DataFrame indexed by forecast date with columns
        point, lower_90, upper_90 -- a closed-form Gaussian 90% interval
        from the state-space model's own forecast variance.
        """
        if self.results is None:
            raise RuntimeError("call fit() before forecast()")
        fc = self.results.get_forecast(steps=horizon)
        ci = fc.conf_int(alpha=alpha)
        out = pd.DataFrame(
            {
                "point": fc.predicted_mean,
                "lower_90": ci.iloc[:, 0],
                "upper_90": ci.iloc[:, 1],
            }
        )
        out.index.name = "date"
        return out

    def save(self, path: str | Path) -> None:
        if self.results is None:
            raise RuntimeError("nothing fitted to save")
        self.results.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "ClassicalForecaster":
        obj = cls()
        obj.results = SARIMAXResults.load(str(path))
        obj.order = obj.results.model.order
        obj.seasonal_order = obj.results.model.seasonal_order
        return obj
