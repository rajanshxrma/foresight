"""Pipeline test: small real fits of all three models, logged to an isolated
MLflow store, compared end to end by evaluate.py -- checking winner
selection and report.json structure against real (if tiny) runs, not mocks.
"""

from __future__ import annotations

import json

import pandas as pd

from foresight.bayesian import BayesianForecaster
from foresight.classical import ClassicalForecaster
from foresight.data import chronological_split
from foresight.deep import LSTMForecaster
from foresight.evaluate import MODEL_TYPES, build_report, write_report
from foresight.tracking import log_model_run


def _log_small_run(model_type, model, train_full, test, extra_tags=None):
    fc = model.forecast(len(test))
    run_id, metrics = log_model_run(
        model_type, {"seed": 42}, train_full, test, fc, model.save, extra_tags=extra_tags
    )
    return run_id, metrics


def test_build_report_picks_winner_by_mean_pinball(co2_short, isolated_tracking):
    train, val, test = chronological_split(co2_short, test_horizon=12, val_horizon=12)
    train_full = pd.concat([train, val])

    classical = ClassicalForecaster().fit(train_full)
    bayesian = BayesianForecaster(draws=150, tune=150, chains=2, seed=42).fit(train_full)
    deep = LSTMForecaster(max_epochs=15, patience=15, mc_passes=10, seed=42).fit(train_full)

    run_ids = {}
    for model_type, model in [("classical", classical), ("bayesian", bayesian), ("deep", deep)]:
        run_id, _ = _log_small_run(
            model_type, model, train_full, test, extra_tags={"cli_command": "train"}
        )
        run_ids[model_type] = run_id

    report = build_report()
    assert set(report["comparison"].keys()) == set(MODEL_TYPES)
    assert report["winning_model"] in MODEL_TYPES
    assert report["winning_run_id"] == run_ids[report["winning_model"]]

    # winner really does have the lowest mean_pinball among the three
    winner_pinball = report["comparison"][report["winning_model"]]["metrics"]["mean_pinball"]
    for model_type in MODEL_TYPES:
        assert winner_pinball <= report["comparison"][model_type]["metrics"]["mean_pinball"]


def test_write_report_persists_valid_json(co2_short, isolated_tracking, tmp_path):
    train, val, test = chronological_split(co2_short, test_horizon=12, val_horizon=12)
    train_full = pd.concat([train, val])

    for model_type, model in [
        ("classical", ClassicalForecaster().fit(train_full)),
        ("bayesian", BayesianForecaster(draws=100, tune=100, chains=2, seed=42).fit(train_full)),
        ("deep", LSTMForecaster(max_epochs=10, patience=10, mc_passes=5, seed=42).fit(train_full)),
    ]:
        _log_small_run(model_type, model, train_full, test, extra_tags={"cli_command": "train"})

    out_path = tmp_path / "report.json"
    report = write_report(path=out_path)
    assert out_path.exists()
    on_disk = json.loads(out_path.read_text())
    assert on_disk == report
    assert on_disk["winning_model"] in MODEL_TYPES
