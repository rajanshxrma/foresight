"""Bayesian trend+Fourier regression.

Deliberately NOT "Bayesian structural time series" -- this is a plain linear
regression (polynomial time trend + Fourier seasonal basis, Normal priors on
the coefficients, HalfNormal prior on observation noise) fit with NUTS. A
structural time-series model (local level/trend + Kalman-filtered seasonal
component, e.g. `pm.MvGaussianRandomWalk` or similar) is a materially
different model class -- it lets the trend and seasonal shape drift over
time via a hidden state, this doesn't. The regressors here (trend, sin/cos
harmonics) are fixed basis functions with static coefficients; the entire
model is one linear-in-coefficients regression, which is exactly what "trend
+ Fourier regression" says and no more.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

# pytensor's C-compile step unconditionally appends "-ld64" to clang's flags
# on macOS >= 15 (a workaround for an Xcode 15 ld_prime issue -- see
# pytensor/link/c/cmodule.py). On this machine's toolchain that flag is
# itself broken (clang parses "-ld64" as "-l d64", a nonexistent library, and
# the link fails outright), so PyMC/NUTS can't compile at all without this
# patch. Reporting `mac_ver()`'s major version as 14 makes pytensor skip that
# branch and compile normally. Linux (CI) is unaffected -- this only patches
# behavior gated on `sys.platform == "darwin"`.
if sys.platform == "darwin":
    _real_mac_ver = platform.mac_ver()
    if _real_mac_ver[0] and int(_real_mac_ver[0].split(".")[0]) >= 15:
        platform.mac_ver = lambda: ("14.0", _real_mac_ver[1], _real_mac_ver[2])

import pymc as pm  # noqa: E402  (must import after the mac_ver patch above)

FOURIER_ORDER = 4
TREND_DEGREE = 2
PERIOD = 12


def _design_matrix(
    t: np.ndarray,
    month_of_year: np.ndarray,
    t_mean: float,
    t_std: float,
    trend_degree: int = TREND_DEGREE,
    fourier_order: int = FOURIER_ORDER,
) -> tuple[np.ndarray, list[str]]:
    """Build [intercept, trend^1..trend^degree, sin/cos harmonics] columns.

    `t` is standardized using the training set's own mean/std (so the same
    stats must be reused for out-of-sample time indices at forecast time).
    """
    t_scaled = (t - t_mean) / t_std
    cols = [np.ones_like(t_scaled)]
    names = ["intercept"]
    for d in range(1, trend_degree + 1):
        cols.append(t_scaled**d)
        names.append(f"trend_{d}")
    for k in range(1, fourier_order + 1):
        cols.append(np.sin(2 * np.pi * k * month_of_year / PERIOD))
        names.append(f"sin_{k}")
        cols.append(np.cos(2 * np.pi * k * month_of_year / PERIOD))
        names.append(f"cos_{k}")
    return np.column_stack(cols), names


class BayesianForecaster:
    """Bayesian trend+Fourier regression fit with NUTS via PyMC."""

    def __init__(
        self,
        fourier_order: int = FOURIER_ORDER,
        trend_degree: int = TREND_DEGREE,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        seed: int = 42,
    ):
        self.fourier_order = fourier_order
        self.trend_degree = trend_degree
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.seed = seed

        self.t_mean: float | None = None
        self.t_std: float | None = None
        self.n_train: int | None = None
        self.coef_names: list[str] | None = None
        self.idata: az.InferenceData | None = None
        self.train_index: pd.DatetimeIndex | None = None

    def _build_model(self, X: np.ndarray, y: np.ndarray | None) -> pm.Model:
        n, k = X.shape
        coords = {"obs_id": np.arange(n), "coef": self.coef_names}
        with pm.Model(coords=coords) as model:
            X_data = pm.Data("X", X, dims=("obs_id", "coef"))
            beta = pm.Normal("beta", mu=0.0, sigma=50.0, dims="coef")
            sigma = pm.HalfNormal("sigma", sigma=20.0)
            mu = pm.Deterministic("mu", pm.math.dot(X_data, beta), dims="obs_id")
            pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y, dims="obs_id")
        return model

    def fit(self, train: pd.Series) -> "BayesianForecaster":
        n = len(train)
        t = np.arange(n, dtype=float)
        self.t_mean = float(t.mean())
        self.t_std = float(t.std())
        self.n_train = n
        self.train_index = train.index

        month_of_year = train.index.month.values.astype(float)
        X, names = _design_matrix(
            t, month_of_year, self.t_mean, self.t_std, self.trend_degree, self.fourier_order
        )
        self.coef_names = names

        model = self._build_model(X, train.values.astype(float))
        with model:
            self.idata = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                random_seed=self.seed,
                target_accept=0.9,
                progressbar=False,
            )
        return self

    def forecast(self, horizon: int, hdi_prob: float = 0.90) -> pd.DataFrame:
        """Return point/lower_90/upper_90 from the 5th/95th percentile of
        posterior predictive samples (not an HDI -- an equal-tailed
        percentile interval, matching what SARIMAX's conf_int and the LSTM's
        MC-Dropout percentiles both report, so all three are comparable).
        """
        if self.idata is None:
            raise RuntimeError("call fit() before forecast()")

        future_t = np.arange(self.n_train, self.n_train + horizon, dtype=float)
        future_dates = pd.date_range(
            self.train_index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS"
        )
        month_of_year = future_dates.month.values.astype(float)
        X_future, _ = _design_matrix(
            future_t, month_of_year, self.t_mean, self.t_std, self.trend_degree, self.fourier_order
        )

        model_future = self._build_model(X_future, None)
        with model_future:
            pred = pm.sample_posterior_predictive(
                self.idata,
                var_names=["y_obs"],
                predictions=True,
                random_seed=self.seed,
                progressbar=False,
            )

        samples = pred.predictions["y_obs"].values  # (chain, draw, horizon)
        samples = samples.reshape(-1, horizon)

        lower_q = (1 - hdi_prob) / 2
        upper_q = 1 - lower_q
        out = pd.DataFrame(
            {
                "point": samples.mean(axis=0),
                "lower_90": np.quantile(samples, lower_q, axis=0),
                "upper_90": np.quantile(samples, upper_q, axis=0),
                # separate 10th/50th/90th percentiles of the same posterior
                # predictive samples, for pinball loss -- not reused from
                # lower_90/upper_90, which are the 5th/95th percentiles
                "q10": np.quantile(samples, 0.10, axis=0),
                "q50": np.quantile(samples, 0.50, axis=0),
                "q90": np.quantile(samples, 0.90, axis=0),
            },
            index=future_dates,
        )
        out.index.name = "date"
        return out

    def save(self, path: str | Path) -> None:
        if self.idata is None:
            raise RuntimeError("nothing fitted to save")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        az.to_netcdf(self.idata, str(path / "idata.nc"))
        meta = {
            "fourier_order": self.fourier_order,
            "trend_degree": self.trend_degree,
            "draws": self.draws,
            "tune": self.tune,
            "chains": self.chains,
            "seed": self.seed,
            "t_mean": self.t_mean,
            "t_std": self.t_std,
            "n_train": self.n_train,
            "coef_names": self.coef_names,
            "train_index": [str(d) for d in self.train_index],
        }
        (path / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "BayesianForecaster":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        obj = cls(
            fourier_order=meta["fourier_order"],
            trend_degree=meta["trend_degree"],
            draws=meta["draws"],
            tune=meta["tune"],
            chains=meta["chains"],
            seed=meta["seed"],
        )
        obj.t_mean = meta["t_mean"]
        obj.t_std = meta["t_std"]
        obj.n_train = meta["n_train"]
        obj.coef_names = meta["coef_names"]
        obj.train_index = pd.DatetimeIndex(meta["train_index"])
        obj.idata = az.from_netcdf(str(path / "idata.nc"))
        return obj
