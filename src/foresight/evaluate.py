"""Head-to-head comparison across all three models, winner selection, and
the results/report.json writer.

Winner = the model with the lowest mean pinball loss (average of quantiles
0.1/0.5/0.9) on the held-out test horizon -- one concrete criterion, applied
mechanically to whichever run is most recently logged for each model type.
Run `foresight train` (or `foresight retrain --cutoff ...`) first so each
model type has at least one MLflow run to compare.
"""

from __future__ import annotations

import json
from pathlib import Path

from foresight.tracking import get_latest_run

MODEL_TYPES = ["classical", "bayesian", "deep"]
REPORT_PATH = Path("results/report.json")


def build_report() -> dict:
    comparison = {}
    for model_type in MODEL_TYPES:
        run = get_latest_run(model_type)
        if run is None:
            raise RuntimeError(
                f"no MLflow run found for model_type={model_type!r} -- "
                "run `foresight train` first"
            )
        comparison[model_type] = {
            "run_id": run["run_id"],
            "metrics": run["metrics"],
            "params": run["params"],
        }

    winner = min(comparison, key=lambda m: comparison[m]["metrics"]["mean_pinball"])

    return {
        "winning_model": winner,
        "winning_run_id": comparison[winner]["run_id"],
        "selection_criterion": (
            "lowest mean pinball loss (average of quantiles 0.1/0.5/0.9) "
            "on the held-out test horizon"
        ),
        "comparison": comparison,
    }


def write_report(path: Path = REPORT_PATH) -> dict:
    report = build_report()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=False))
    return report
