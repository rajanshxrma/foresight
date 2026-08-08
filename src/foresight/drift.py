"""Rolling drift monitor: a reference SARIMAX fit on the first ~14 years of
real Mauna Loa CO2 data, scored against its own residual distribution over
the remaining ~30 years in rolling 24-month blocks.

This exploits a real, documented atmospheric-science fact rather than
injecting synthetic drift: CO2's annual growth rate accelerated over the
observed period, from roughly 0.7-0.9 ppm/yr in the 1960s to more than
1.5 ppm/yr by the late 1990s (a real and well-known feature of the Mauna Loa
record, driven by rising global emissions). A model whose seasonal-ARIMA
parameters are frozen from the slow-growth 1960s should describe the
fast-growth 1990s progressively worse -- that's the drift this module
measures.

IMPORTANT: this is drift *retrospectively demonstrated against held-out
historical data*, not live-traffic monitoring. There's no streaming input,
no alerting, and no online model here -- `foresight drift` runs once,
against data that's 20-60+ years old, to show the monitoring statistics
correctly flag a known real regime shift after the fact. See the README's
Limitations section.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from foresight.classical import ClassicalForecaster
from foresight.data import load_co2_monthly

REFERENCE_MONTHS = 168  # ~14 years
BLOCK_MONTHS = 24
MIN_BLOCK_MONTHS = 12  # drop a trailing partial block shorter than this
DRIFT_REPORT_PATH = Path("results/drift.json")


def ks_test_block(reference_resid: np.ndarray, block_resid: np.ndarray) -> tuple[float, float]:
    """Two-sample KS test: is `block_resid` drawn from the same distribution
    as `reference_resid`? Returns (statistic, p-value). PRIMARY drift stat.
    """
    stat, pvalue = ks_2samp(np.asarray(reference_resid), np.asarray(block_resid))
    return float(stat), float(pvalue)


def cusum(standardized_residuals: np.ndarray) -> np.ndarray:
    """Cumulative sum of standardized residuals -- a classic CUSUM chart.

    A residual stream with zero mean and no drift should wander near zero;
    a residual stream with a persistent nonzero mean (e.g. a frozen model
    systematically under- or over-predicting a shifted process) accumulates
    steadily away from zero. SECONDARY/alternative drift stat to the KS test.
    """
    return np.cumsum(np.asarray(standardized_residuals))


def _rolling_blocks(index: pd.DatetimeIndex, block_months: int, min_months: int) -> list[slice]:
    n = len(index)
    blocks = []
    start = 0
    while start < n:
        end = min(start + block_months, n)
        if end - start >= min_months:
            blocks.append(slice(start, end))
        start = end
    return blocks


def run_drift_analysis(
    series: pd.Series | None = None,
    reference_months: int = REFERENCE_MONTHS,
    block_months: int = BLOCK_MONTHS,
    min_block_months: int = MIN_BLOCK_MONTHS,
) -> dict:
    if series is None:
        series = load_co2_monthly()

    reference = series.iloc[:reference_months]
    remaining = series.iloc[reference_months:]

    ref_model = ClassicalForecaster().fit(reference)
    reference_resid = ref_model.results.resid.dropna().values
    ref_mean = float(reference_resid.mean())
    ref_std = float(reference_resid.std())

    # freeze the reference-period parameters and filter the rest of the
    # series through them (no re-estimation) via statsmodels' `.append`,
    # which continues the Kalman filter state from where the reference
    # period left off -- the standard way to get one-step-ahead residuals
    # for new data under a model's frozen, already-estimated parameters.
    applied = ref_model.results.append(remaining, refit=False)
    all_resid = applied.resid.dropna()
    remaining_resid = all_resid.loc[remaining.index[0] :]

    blocks_slices = _rolling_blocks(remaining.index, block_months, min_block_months)

    running_cusum = 0.0
    blocks_out = []
    for sl in blocks_slices:
        block_index = remaining.index[sl]
        block_resid = remaining_resid.reindex(block_index).dropna().values
        if len(block_resid) == 0:
            continue
        ks_stat, ks_pvalue = ks_test_block(reference_resid, block_resid)
        standardized = (block_resid - ref_mean) / ref_std
        block_cusum_path = cusum(standardized) + running_cusum
        running_cusum = float(block_cusum_path[-1])
        blocks_out.append(
            {
                "block_start": str(block_index[0].date()),
                "block_end": str(block_index[-1].date()),
                "n_obs": len(block_resid),
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_pvalue,
                "cusum_value": running_cusum,
            }
        )

    first_significant = next((b for b in blocks_out if b["ks_pvalue"] < 0.05), None)

    return {
        "note": (
            "drift retrospectively demonstrated against held-out historical data "
            "(1972-2001), not live-traffic monitoring -- see README Limitations"
        ),
        "reference_period": {
            "start": str(reference.index[0].date()),
            "end": str(reference.index[-1].date()),
            "n_months": len(reference),
        },
        "reference_model": "SARIMAX(1,1,1)(1,1,1,12) fit on the reference period only, frozen",
        "primary_statistic": "rolling two-sample KS test vs. the reference period's in-sample residuals",
        "secondary_statistic": "CUSUM of standardized residuals",
        "block_months": block_months,
        "n_blocks": len(blocks_out),
        "first_block_with_ks_pvalue_below_0.05": (
            {"block_start": first_significant["block_start"], "block_end": first_significant["block_end"]}
            if first_significant
            else None
        ),
        "blocks": blocks_out,
    }


def write_drift_report(path: Path = DRIFT_REPORT_PATH) -> dict:
    report = run_drift_analysis()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return report
