"""ForeSight command-line interface."""

from __future__ import annotations

import click
import pandas as pd

from foresight.data import TEST_HORIZON, load_co2_monthly, split_at_cutoff, train_full_and_test


@click.group()
def main() -> None:
    """ForeSight — CO2 forecasting model comparison."""


@main.command("fetch-data")
def fetch_data() -> None:
    """Verify the bundled Mauna Loa CO2 dataset loads and print a summary.

    There is nothing to download -- the data ships inside statsmodels -- so
    this command exists to make that fact checkable from the CLI rather than
    only from a README claim.
    """
    monthly = load_co2_monthly()
    click.echo(f"loaded {len(monthly)} monthly observations")
    click.echo(f"range: {monthly.index.min().date()} to {monthly.index.max().date()}")
    click.echo(f"ppm range: {monthly.min():.2f} to {monthly.max():.2f}")


def _train_and_log_all(
    train_series: pd.Series,
    test_series: pd.Series,
    seed: int = 42,
    extra_tags: dict | None = None,
) -> dict:
    """Fit SARIMAX, Bayesian trend+Fourier, and the MC-Dropout LSTM on
    `train_series`, forecast over `test_series`'s horizon, and log one
    MLflow run per model. Returns {model_type: {"run_id", "metrics"}}.
    """
    from foresight import tracking
    from foresight.bayesian import BayesianForecaster
    from foresight.classical import SEASONAL_ORDER, ORDER, ClassicalForecaster
    from foresight.deep import LSTMForecaster

    horizon = len(test_series)
    train_start = str(train_series.index[0].date())
    train_end = str(train_series.index[-1].date())
    results: dict = {}

    click.echo(f"fitting classical (SARIMAX{ORDER}x{SEASONAL_ORDER}) ...")
    classical_model = ClassicalForecaster().fit(train_series)
    classical_fc = classical_model.forecast(horizon)
    classical_params = {
        "model_type": "classical",
        "order": str(ORDER),
        "seasonal_order": str(SEASONAL_ORDER),
        "train_start": train_start,
        "train_end": train_end,
        "test_horizon": horizon,
        "seed": seed,
    }
    run_id, metrics = tracking.log_model_run(
        "classical",
        classical_params,
        train_series,
        test_series,
        classical_fc,
        classical_model.save,
        extra_tags=extra_tags,
    )
    results["classical"] = {"run_id": run_id, "metrics": metrics.to_dict()}
    click.echo(f"  logged run {run_id}, mean_pinball={metrics.mean_pinball:.4f}")

    click.echo("fitting bayesian trend+fourier regression (NUTS) ...")
    bayesian_model = BayesianForecaster(seed=seed)
    bayesian_model.fit(train_series)
    bayesian_fc = bayesian_model.forecast(horizon)
    bayesian_params = {
        "model_type": "bayesian",
        "fourier_order": bayesian_model.fourier_order,
        "trend_degree": bayesian_model.trend_degree,
        "draws": bayesian_model.draws,
        "tune": bayesian_model.tune,
        "chains": bayesian_model.chains,
        "train_start": train_start,
        "train_end": train_end,
        "test_horizon": horizon,
        "seed": seed,
    }
    run_id, metrics = tracking.log_model_run(
        "bayesian",
        bayesian_params,
        train_series,
        test_series,
        bayesian_fc,
        bayesian_model.save,
        extra_tags=extra_tags,
    )
    results["bayesian"] = {"run_id": run_id, "metrics": metrics.to_dict()}
    click.echo(f"  logged run {run_id}, mean_pinball={metrics.mean_pinball:.4f}")

    click.echo("fitting mc-dropout lstm ...")
    deep_model = LSTMForecaster(seed=seed)
    deep_model.fit(train_series)
    deep_fc = deep_model.forecast(horizon)
    deep_params = {
        "model_type": "deep",
        "hidden_size": deep_model.hidden_size,
        "num_layers": deep_model.num_layers,
        "dropout": deep_model.dropout,
        "window": deep_model.window,
        "horizon": deep_model.horizon,
        "lr": deep_model.lr,
        "epochs_trained": deep_model.epochs_trained,
        "mc_passes": deep_model.mc_passes,
        "n_train_windows": deep_model.n_train_windows,
        "train_start": train_start,
        "train_end": train_end,
        "test_horizon": horizon,
        "seed": seed,
    }
    run_id, metrics = tracking.log_model_run(
        "deep",
        deep_params,
        train_series,
        test_series,
        deep_fc,
        deep_model.save,
        extra_tags=extra_tags,
    )
    results["deep"] = {"run_id": run_id, "metrics": metrics.to_dict()}
    click.echo(f"  logged run {run_id}, mean_pinball={metrics.mean_pinball:.4f}")

    return results


@main.command("train")
@click.option("--seed", default=42, show_default=True, help="random seed for NUTS/torch")
def train(seed: int) -> None:
    """Fit all three models on the standard train/test split (last 36 months
    held out) and log one MLflow run per model to ./mlruns.
    """
    monthly = load_co2_monthly()
    train_series, test_series = train_full_and_test(monthly)
    click.echo(f"train: {len(train_series)} months ({train_series.index[0].date()} to {train_series.index[-1].date()})")
    click.echo(f"test: {len(test_series)} months ({test_series.index[0].date()} to {test_series.index[-1].date()})")
    _train_and_log_all(train_series, test_series, seed=seed, extra_tags={"cli_command": "train"})


@main.command("retrain")
@click.option("--cutoff", required=True, help="YYYY-MM(-DD) cutoff date; train on data up to this month")
@click.option("--seed", default=42, show_default=True, help="random seed for NUTS/torch")
def retrain(cutoff: str, seed: int) -> None:
    """Refit all three models on data truncated at --cutoff and log fresh
    MLflow runs -- genuinely re-invokable on any cutoff, not a train-once
    script. Evaluated against whatever real months exist after the cutoff
    (up to 36).
    """
    monthly = load_co2_monthly()
    train_series, future = split_at_cutoff(monthly, cutoff, horizon=TEST_HORIZON)
    if len(future) == 0:
        raise click.ClickException(
            f"cutoff {cutoff} leaves no real future months in the dataset to evaluate against"
        )
    if len(train_series) < 60:
        raise click.ClickException(
            f"cutoff {cutoff} leaves only {len(train_series)} training months -- too few to fit SARIMAX's seasonal order"
        )
    click.echo(f"retrain cutoff={cutoff}: train {len(train_series)} months, evaluating against {len(future)} real future months")
    _train_and_log_all(
        train_series, future, seed=seed, extra_tags={"cli_command": "retrain", "cutoff": cutoff}
    )


@main.command("evaluate")
def evaluate() -> None:
    """Compare the latest MLflow run of each model type, pick the winner by
    lowest mean pinball loss, and write results/report.json.
    """
    from foresight.evaluate import write_report

    report = write_report()
    click.echo(f"winner: {report['winning_model']} (run_id={report['winning_run_id']})")
    for model_type, info in report["comparison"].items():
        m = info["metrics"]
        click.echo(
            f"  {model_type}: mean_pinball={m['mean_pinball']:.4f} mae={m['mae']:.4f} "
            f"rmse={m['rmse']:.4f} coverage={m['coverage_90']:.3f} p={m['coverage_pvalue']:.4f}"
        )


@main.command("drift")
def drift() -> None:
    """Fit a reference model on the first ~14 years, evaluate residual
    drift in rolling 24-month blocks over the rest, and write
    results/drift.json.
    """
    from foresight.drift import write_drift_report

    report = write_drift_report()
    n_blocks = len(report["blocks"])
    n_significant = sum(1 for b in report["blocks"] if b["ks_pvalue"] < 0.05)
    click.echo(f"wrote results/drift.json: {n_blocks} rolling 24-month blocks")
    click.echo(f"{n_significant}/{n_blocks} blocks show ks p-value < 0.05 vs the reference period")


@main.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True)
def serve(host: str, port: int) -> None:
    """Serve the winning model behind a FastAPI app (reads results/report.json)."""
    import uvicorn

    uvicorn.run("foresight.serve:app", host=host, port=port)


if __name__ == "__main__":
    main()
