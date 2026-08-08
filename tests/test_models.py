"""Pipeline tests: small real fits of all three models on a short real CO2
slice, checking the whole fit -> forecast -> save/load -> MLflow-log path
end to end. Deliberately small hyperparameters (few NUTS draws, few LSTM
epochs) -- this layer checks the pipeline works, not that it's accurate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foresight.bayesian import BayesianForecaster
from foresight.classical import ClassicalForecaster
from foresight.data import chronological_split
from foresight.deep import LSTMForecaster
from foresight.metrics import compute_all_metrics
from foresight.tracking import get_latest_run, load_model_artifact, log_model_run

FORECAST_COLUMNS = {"point", "lower_90", "upper_90", "q10", "q50", "q90"}


def _small_split(co2_short: pd.Series):
    train, val, test = chronological_split(co2_short, test_horizon=12, val_horizon=12)
    train_full = pd.concat([train, val])
    return train_full, test


def test_classical_fit_forecast_save_load(co2_short, tmp_path):
    train_full, test = _small_split(co2_short)
    model = ClassicalForecaster().fit(train_full)
    fc = model.forecast(len(test))
    assert set(fc.columns) == FORECAST_COLUMNS
    assert len(fc) == len(test)
    assert np.isfinite(fc.values).all()

    save_path = tmp_path / "sarimax.pkl"
    model.save(save_path)
    assert save_path.exists()
    reloaded = ClassicalForecaster.load(save_path)
    fc2 = reloaded.forecast(len(test))
    np.testing.assert_allclose(fc["point"].values, fc2["point"].values)


def test_bayesian_fit_forecast_save_load(co2_short, tmp_path):
    train_full, test = _small_split(co2_short)
    model = BayesianForecaster(draws=200, tune=200, chains=2, seed=42).fit(train_full)
    fc = model.forecast(len(test))
    assert set(fc.columns) == FORECAST_COLUMNS
    assert len(fc) == len(test)
    assert np.isfinite(fc.values).all()
    # interval ordering must hold for a real fit, not just by construction
    assert (fc["lower_90"] <= fc["point"]).all()
    assert (fc["point"] <= fc["upper_90"]).all()

    save_dir = tmp_path / "bayesian"
    model.save(save_dir)
    assert (save_dir / "idata.nc").exists()
    assert (save_dir / "meta.json").exists()
    reloaded = BayesianForecaster.load(save_dir)
    fc2 = reloaded.forecast(len(test))
    assert len(fc2) == len(test)


def test_deep_fit_forecast_save_load(co2_short, tmp_path):
    train_full, test = _small_split(co2_short)
    model = LSTMForecaster(max_epochs=15, patience=15, mc_passes=10, seed=42).fit(train_full)
    fc = model.forecast(len(test))
    assert set(fc.columns) == FORECAST_COLUMNS
    assert len(fc) == len(test)
    assert np.isfinite(fc.values).all()
    assert model.epochs_trained is not None and model.epochs_trained > 0
    assert model.n_train_windows is not None and model.n_train_windows > 0

    save_path = tmp_path / "lstm.pt"
    model.save(save_path)
    assert save_path.exists()
    reloaded = LSTMForecaster.load(save_path)
    fc2 = reloaded.forecast(len(test), mc_passes=10)
    assert len(fc2) == len(test)


def test_metrics_on_real_small_fit_are_finite_and_plausible(co2_short):
    train_full, test = _small_split(co2_short)
    model = ClassicalForecaster().fit(train_full)
    fc = model.forecast(len(test))
    m = compute_all_metrics(
        test.values,
        fc["point"].values,
        fc["lower_90"].values,
        fc["upper_90"].values,
        fc["q10"].values,
        fc["q50"].values,
        fc["q90"].values,
    )
    d = m.to_dict()
    for key, value in d.items():
        assert np.isfinite(value), f"{key} not finite: {value}"
    # CO2 is measured in ppm, in the ~300-400 range -- a sane MAE for a
    # 12-month SARIMAX forecast on real data should be a few ppm at most,
    # not hundreds (which would indicate a broken pipeline, not just a bad fit)
    assert d["mae"] < 20


def test_mlflow_run_recorded_for_each_model_type(co2_short, tmp_path, isolated_tracking):
    train_full, test = _small_split(co2_short)

    classical_model = ClassicalForecaster().fit(train_full)
    classical_fc = classical_model.forecast(len(test))
    run_id, metrics = log_model_run(
        "classical",
        {"seed": 42},
        train_full,
        test,
        classical_fc,
        classical_model.save,
    )
    assert run_id
    assert np.isfinite(metrics.mean_pinball)

    latest = get_latest_run("classical", cli_command=None)
    assert latest is not None
    assert latest["run_id"] == run_id
    assert "mean_pinball" in latest["metrics"]

    reloaded_model = load_model_artifact(run_id, "classical")
    fc2 = reloaded_model.forecast(len(test))
    assert len(fc2) == len(test)
