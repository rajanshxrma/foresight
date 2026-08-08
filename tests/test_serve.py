"""API/integration tests: a real FastAPI TestClient against a tiny pre-fit
fixture -- one real (small) ClassicalForecaster run logged to an isolated
MLflow store, wired up as the "winner" in a throwaway results/report.json,
with plausible (not separately fitted) metrics for the other two model
types so /model-info's full comparison table has all three entries.

Never points at the real project's mlruns/ or results/ -- see conftest's
`isolated_tracking` fixture and `feedback-isolate-tests-from-live-state-files`.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from foresight.classical import ClassicalForecaster
from foresight.data import chronological_split
from foresight.tracking import log_model_run


@pytest.fixture()
def served_app(co2_short, isolated_tracking, tmp_path, monkeypatch):
    train, val, test = chronological_split(co2_short, test_horizon=12, val_horizon=12)
    train_full = pd.concat([train, val])

    model = ClassicalForecaster().fit(train_full)
    fc = model.forecast(len(test))
    run_id, metrics = log_model_run(
        "classical",
        {"seed": 42},
        train_full,
        test,
        fc,
        model.save,
        extra_tags={"cli_command": "train"},
    )

    fake_report = {
        "winning_model": "classical",
        "winning_run_id": run_id,
        "selection_criterion": "lowest mean pinball loss on the held-out test horizon",
        "comparison": {
            "classical": {"run_id": run_id, "metrics": metrics.to_dict(), "params": {"seed": "42"}},
            # bayesian/deep aren't separately fit in this fixture -- only the
            # winner's artifact is ever loaded by serve.py -- but model-info
            # should still report a full three-way table, so these are
            # plausible placeholder metrics rather than real fits.
            "bayesian": {
                "run_id": "fake-bayesian-run",
                "metrics": {**metrics.to_dict(), "mean_pinball": metrics.mean_pinball + 1.0},
                "params": {"seed": "42"},
            },
            "deep": {
                "run_id": "fake-deep-run",
                "metrics": {**metrics.to_dict(), "mean_pinball": metrics.mean_pinball + 2.0},
                "params": {"seed": "42"},
            },
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(fake_report))

    fake_drift = {
        "note": "drift retrospectively demonstrated against held-out historical data, not live-traffic monitoring",
        "n_blocks": 2,
        "blocks": [
            {"block_start": "1972-03-01", "block_end": "1974-02-01", "ks_pvalue": 0.03},
            {"block_start": "1974-03-01", "block_end": "1976-02-01", "ks_pvalue": 0.4},
        ],
    }
    drift_path = tmp_path / "drift.json"
    drift_path.write_text(json.dumps(fake_drift))

    monkeypatch.setenv("FORESIGHT_REPORT_PATH", str(report_path))
    monkeypatch.setenv("FORESIGHT_DRIFT_PATH", str(drift_path))

    from foresight.serve import app

    with TestClient(app) as client:
        yield client, report_path, len(test)


def test_health(served_app):
    client, _, _ = served_app
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_forecast_interval_ordering_and_horizon_count(served_app):
    client, _, _ = served_app
    r = client.get("/forecast?horizon=8")
    assert r.status_code == 200
    body = r.json()
    assert body["horizon_served"] == 8
    rows = body["forecast"]
    assert len(rows) == 8
    for row in rows:
        assert row["lower_90"] <= row["point_forecast"] <= row["upper_90"]
        assert row["q10"] <= row["q50"] <= row["q90"]


def test_forecast_horizon_clamped(served_app):
    client, _, _ = served_app
    r = client.get("/forecast?horizon=100")
    assert r.json()["horizon_served"] == 36
    r = client.get("/forecast?horizon=0")
    assert r.json()["horizon_served"] == 1
    r = client.get("/forecast?horizon=-5")
    assert r.json()["horizon_served"] == 1


def test_model_info_matches_report_on_disk(served_app):
    client, report_path, _ = served_app
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    on_disk = json.loads(report_path.read_text())
    assert body["winning_model"] == on_disk["winning_model"]
    assert body["winning_run_id"] == on_disk["winning_run_id"]
    assert set(body["comparison"].keys()) == {"classical", "bayesian", "deep"}


def test_drift_endpoint_serves_note_field(served_app):
    client, _, _ = served_app
    r = client.get("/drift")
    assert r.status_code == 200
    body = r.json()
    assert "note" in body
    assert "retrospective" in body["note"] or "historical" in body["note"]
    assert body["n_blocks"] == 2
