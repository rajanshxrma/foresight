"""FastAPI serving app.

At startup, reads `results/report.json` for the winning model (selected by
`evaluate.py` as the lowest mean-pinball-loss model on the held-out test
horizon) and loads that exact MLflow-tracked artifact via
`mlflow.tracking.MlflowClient` -- the endpoint serves the tracked artifact
itself, not a redundant hand-copied checkpoint. A max-horizon (36-month)
forecast is computed once at startup and cached; `/forecast?horizon=N`
slices the first N months from that cached forecast rather than re-running
inference (cheap, deterministic, and avoids re-running NUTS/MC-Dropout on
every request for the Bayesian/LSTM winners).

`FORESIGHT_REPORT_PATH` / `FORESIGHT_DRIFT_PATH` / `FORESIGHT_TRACKING_URI`
env vars let tests point this app at throwaway fixtures instead of the real
project's `results/` and `./mlruns` -- see `tests/test_serve.py`.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from foresight.tracking import load_model_artifact

MAX_HORIZON = 36


def _report_path() -> Path:
    return Path(os.environ.get("FORESIGHT_REPORT_PATH", "results/report.json"))


def _drift_path() -> Path:
    return Path(os.environ.get("FORESIGHT_DRIFT_PATH", "results/drift.json"))


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    report_path = _report_path()
    if not report_path.exists():
        raise RuntimeError(
            f"{report_path} not found -- run `foresight train` then `foresight evaluate` first"
        )
    report = json.loads(report_path.read_text())
    winning_model = report["winning_model"]
    winning_run_id = report["winning_run_id"]

    model = load_model_artifact(winning_run_id, winning_model)
    forecast_df = model.forecast(MAX_HORIZON)

    state["report"] = report
    state["winning_model"] = winning_model
    state["winning_run_id"] = winning_run_id
    state["forecast_df"] = forecast_df
    yield
    state.clear()


app = FastAPI(
    title="ForeSight",
    description="Mauna Loa CO2 forecasting -- SARIMA vs Bayesian trend+Fourier vs MC-Dropout LSTM",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/forecast")
def forecast(horizon: int = Query(12, description="months ahead, clamped to [1, 36]")) -> dict:
    if "forecast_df" not in state:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    clamped = max(1, min(horizon, MAX_HORIZON))
    df = state["forecast_df"].iloc[:clamped]
    return {
        "model": state["winning_model"],
        "run_id": state["winning_run_id"],
        "horizon_requested": horizon,
        "horizon_served": clamped,
        "forecast": [
            {
                "date": str(idx.date()),
                "point_forecast": float(row["point"]),
                "lower_90": float(row["lower_90"]),
                "upper_90": float(row["upper_90"]),
                "q10": float(row["q10"]),
                "q50": float(row["q50"]),
                "q90": float(row["q90"]),
            }
            for idx, row in df.iterrows()
        ],
    }


@app.get("/model-info")
def model_info() -> dict:
    if "report" not in state:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    return state["report"]


@app.get("/drift")
def drift() -> dict:
    drift_path = _drift_path()
    if not drift_path.exists():
        raise HTTPException(
            status_code=404, detail=f"{drift_path} not found -- run `foresight drift` first"
        )
    report = json.loads(drift_path.read_text())
    # belt-and-suspenders: the report already carries a "note" field stating
    # this is retrospective/historical, not live-traffic monitoring, but
    # guarantee it's present regardless of how the file was generated
    report.setdefault(
        "note",
        "drift retrospectively demonstrated against held-out historical data, not live-traffic monitoring",
    )
    return report
