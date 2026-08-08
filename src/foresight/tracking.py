"""Shared MLflow run-logging helpers.

Uses a local file-based tracking URI (`file:./mlruns`) -- no MLflow server,
no Docker. A local file store is sufficient for what this project actually
needs: one developer, fully reproducible local runs, and artifacts small
enough (a few MB per run) to live in a git-ignored directory on disk. A real
multi-user deployment would want a real tracking server backed by a database
and object store; that's out of scope here, and stated plainly rather than
implied as a missing feature.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from foresight.metrics import ModelMetrics, compute_all_metrics  # noqa: E402

EXPERIMENT_NAME = "foresight"
TRACKING_URI = "file:./mlruns"

# conventional artifact filename per model type, so a downloaded run's
# "model" artifact directory is self-describing
ARTIFACT_NAMES = {
    "classical": "sarimax.pkl",
    "bayesian": "bayesian",  # a directory (idata.nc + meta.json)
    "deep": "lstm.pt",
}


def init_tracking() -> None:
    # FORESIGHT_TRACKING_URI lets tests (and any other caller wanting
    # isolation) point at a throwaway tracking store instead of the real
    # project's ./mlruns -- read fresh on every call, not cached at import
    # time, so a test can set it right before exercising the app.
    uri = os.environ.get("FORESIGHT_TRACKING_URI", TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def _forecast_plot(
    train_tail: pd.Series, actual: pd.Series, forecast: pd.DataFrame, title: str
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_tail.index, train_tail.values, label="train (tail)", color="#888888")
    ax.plot(actual.index, actual.values, label="actual", color="black", linewidth=1.5)
    ax.plot(forecast.index, forecast["point"], label="forecast", color="#1f77b4")
    ax.fill_between(
        forecast.index,
        forecast["lower_90"],
        forecast["upper_90"],
        color="#1f77b4",
        alpha=0.2,
        label="90% interval",
    )
    ax.set_title(title)
    ax.set_ylabel("CO2 (ppm)")
    ax.legend()
    fig.tight_layout()
    tmp_dir = Path(tempfile.mkdtemp())
    out_path = tmp_dir / "forecast_vs_actual.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def log_model_run(
    model_type: str,
    params: dict,
    train_series: pd.Series,
    test_series: pd.Series,
    forecast: pd.DataFrame,
    save_fn: Callable[[Path], None],
    run_name: str | None = None,
    extra_tags: dict | None = None,
) -> tuple[str, ModelMetrics]:
    """Log one MLflow run for an already-fitted model's forecast: params,
    metrics, the fitted model itself, and a forecast-vs-actual PNG.
    Returns (run_id, metrics).
    """
    init_tracking()
    metrics = compute_all_metrics(
        test_series.values,
        forecast["point"].values,
        forecast["lower_90"].values,
        forecast["upper_90"].values,
        forecast["q10"].values,
        forecast["q50"].values,
        forecast["q90"].values,
    )

    with mlflow.start_run(run_name=run_name or model_type) as run:
        mlflow.set_tag("model_type", model_type)
        for k, v in (extra_tags or {}).items():
            mlflow.set_tag(k, v)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics.to_dict())

        plot_path = _forecast_plot(
            train_series.iloc[-48:], test_series, forecast, f"{model_type} forecast vs actual"
        )
        mlflow.log_artifact(str(plot_path), artifact_path="plots")

        forecast_csv_dir = Path(tempfile.mkdtemp())
        forecast_csv_path = forecast_csv_dir / "forecast.csv"
        forecast.to_csv(forecast_csv_path)
        mlflow.log_artifact(str(forecast_csv_path), artifact_path="forecast")

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_name = ARTIFACT_NAMES[model_type]
            model_path = Path(tmp_dir) / artifact_name
            save_fn(model_path)
            if model_path.is_dir():
                mlflow.log_artifacts(str(model_path), artifact_path="model")
            else:
                mlflow.log_artifact(str(model_path), artifact_path="model")

        run_id = run.info.run_id

    return run_id, metrics


def get_latest_run(model_type: str, cli_command: str | None = "train") -> dict | None:
    """Return the most recent run's info for a given model_type, or None if
    no run has ever been logged for it.

    By default this only considers runs logged by the standard `foresight
    train` command (tags.cli_command == "train"), not `foresight retrain`
    runs -- retrain invocations use whatever cutoff was passed on the CLI,
    which usually means a different (often shorter) test horizon than the
    canonical 1999-2001 held-out window. Mixing those into evaluate.py's
    headline model comparison would silently compare models against
    different, non-comparable test sets. Pass `cli_command=None` to consider
    every run regardless of which command logged it.
    """
    init_tracking()
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return None
    filter_string = f"tags.model_type = '{model_type}'"
    if cli_command is not None:
        filter_string += f" and tags.cli_command = '{cli_command}'"
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=filter_string,
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        return None
    run = runs[0]
    return {
        "run_id": run.info.run_id,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "start_time": run.info.start_time,
    }


def load_model_artifact(run_id: str, model_type: str):
    """Download and instantiate the exact fitted model tracked under `run_id`.

    Returns a ClassicalForecaster / BayesianForecaster / LSTMForecaster
    instance -- imported lazily here to avoid pulling in torch/pymc for
    callers (like a plain metrics query) that don't need them.
    """
    init_tracking()
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmp_dir:
        local_dir = client.download_artifacts(run_id, "model", tmp_dir)
        artifact_name = ARTIFACT_NAMES[model_type]
        if model_type == "classical":
            from foresight.classical import ClassicalForecaster

            return ClassicalForecaster.load(Path(local_dir) / artifact_name)
        elif model_type == "bayesian":
            from foresight.bayesian import BayesianForecaster

            # bayesian's artifact is a directory, flattened directly into
            # "model/" by log_artifacts, so local_dir itself is the model dir
            return BayesianForecaster.load(Path(local_dir))
        elif model_type == "deep":
            from foresight.deep import LSTMForecaster

            return LSTMForecaster.load(Path(local_dir) / artifact_name)
        else:
            raise ValueError(f"unknown model_type: {model_type}")
