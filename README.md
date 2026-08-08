# foresight

[![ci](https://github.com/rajanshxrma/foresight/actions/workflows/ci.yml/badge.svg)](https://github.com/rajanshxrma/foresight/actions/workflows/ci.yml)

Three forecasting models — a fixed-order SARIMA, a Bayesian trend+Fourier regression fit with NUTS, and an MC-Dropout LSTM — benchmarked head to head on real Mauna Loa atmospheric CO2 data, with calibrated 90% forecast intervals, a real (not injected) drift-monitoring demonstration, MLflow-tracked re-invokable retraining, and a FastAPI endpoint that serves whichever model actually won.

## Why This Exists

Forecasting demos usually show one model, on one dataset, and stop. The harder and more useful question is comparative: given the same real series, the same held-out horizon, and the same scoring rules, which model class actually wins, on what basis, and does its stated uncertainty hold up under a real statistical test? `foresight` answers that for one real, well-understood series — classical statistical forecasting (SARIMA), Bayesian regression (NUTS-sampled posterior predictive intervals), and a small deep model (an LSTM with MC-Dropout uncertainty) — all three trained on identical data, evaluated against an identical 36-month held-out window, and scored on identical point-accuracy, quantile-loss, and interval-coverage metrics. The intervals aren't decorative: each model's 90% forecast interval is checked against how often the real held-out values actually fell inside it, using a real binomial test, not just "the interval exists."

It also asks a second question most single-model forecasting projects never touch: does a model trained on an old slice of the series *know* when the world it's describing has changed? `drift.py` fits a SARIMA on only the first 14 years of the record (the slow-CO2-growth 1960s) and checks, retrospectively, whether its residuals over the next 30 years show a statistically real regime shift — exploiting a real, documented fact about this exact dataset (CO2's annual growth rate roughly doubled between the 1960s and the late 1990s) rather than injecting synthetic drift to make the demo work.

## Data

The [Mauna Loa atmospheric CO2 record](https://gml.noaa.gov/ccgg/trends/), bundled inside `statsmodels` itself as `statsmodels.datasets.co2` — no download URL, no registration, no network call. It's a real weekly flask-sample series from NOAA/Scripps: 2,284 weekly observations, 1958-03-29 to 2001-12-29. This project resamples it to a monthly mean (526 months), linear-interpolating the 5 calendar months (of 526, ~1%) with zero weekly readings due to real instrument outages, since every model here assumes a regular monthly grid with no missing steps.

All three models are fit on the same 490-month training range (1958-03 to 1998-12) and evaluated against the same held-out 36-month test window (1999-01 to 2001-12) — see `data.py`'s `train_full_and_test`. There's also a `chronological_split` returning a 3-way train/val/test split; only the LSTM actually consumes a validation split (for early stopping, carved from its own training windows — see [How It Works](#how-it-works)), so SARIMAX and the Bayesian regression are trained on train+val combined rather than being handed less data than they need to justify a split neither one uses.

## Quickstart

```bash
git clone https://github.com/rajanshxrma/foresight.git
cd foresight
uv sync

uv run foresight fetch-data                 # verify the bundled dataset loads (no download)
uv run foresight train                      # fit all 3 models, log MLflow runs (~60-90s)
uv run foresight evaluate                   # compare runs, pick winner, write results/report.json
uv run foresight drift                      # real drift demonstration, write results/drift.json
uv run foresight retrain --cutoff 1990-06   # re-invokable: refit all 3 on a new cutoff, fresh runs
uv run foresight serve                      # FastAPI app on :8000, serves the tracked winner
```

```bash
curl "http://127.0.0.1:8000/forecast?horizon=12"
curl "http://127.0.0.1:8000/model-info"
curl "http://127.0.0.1:8000/drift"
```

`results/report.json` and `results/drift.json` are committed, so the numbers in this README are checkable without re-running anything; `uv run foresight train` regenerates them from scratch (into a fresh `./mlruns`, gitignored).

## Results

All numbers below are exactly what's in the committed [`results/report.json`](results/report.json) from `uv run foresight train && uv run foresight evaluate` — nothing here is hand-typed separately from that file. All three models are scored on the identical 36-month held-out window (1999-01 to 2001-12).

| Model | MAE (ppm) | RMSE (ppm) | Mean pinball loss | 90% coverage | Coverage p-value |
|---|---:|---:|---:|---:|---:|
| **SARIMA(1,1,1)(1,1,1,12)** | **0.978** | **1.067** | **0.259** | 94.4% (34/36) | 0.577 |
| Bayesian trend+Fourier | 0.994 | 1.093 | 0.297 | 72.2% (26/36) | 0.0022 |
| MC-Dropout LSTM | 10.126 | 10.180 | 4.245 | 0.0% (0/36) | 9.9e-37 |

**Winner: SARIMA**, by the project's one stated criterion (lowest mean pinball loss on the held-out horizon) — and it also happens to win on every other metric here, point accuracy and calibration alike. Its 90% interval actually covers ~94% of the real held-out months, and `scipy.stats.binomtest` can't distinguish that from the nominal 90% rate (p=0.577) — a well-calibrated interval by a real statistical test, not just a plausible-looking band.

**The Bayesian regression is a close second on point accuracy** (MAE 0.994 vs. SARIMA's 0.978 — a 1.6% gap) **but is measurably overconfident**: its 90% interval only covered 72.2% of held-out months, and the binomial test rejects "this is really 90% coverage" at p=0.0022. The trend+Fourier basis fits the mean well but its posterior predictive intervals are too narrow — a real, honest miscalibration finding, not a modeling failure severe enough to hide.

**The LSTM is the clear loser, on both counts, exactly as the design anticipated.** MAE of 10.1 ppm over a 3-year-ahead forecast (vs. SARIMA's 0.98) and 0/36 held-out months inside its own 90% interval — an MC-Dropout uncertainty estimate that is badly overconfident on top of being badly wrong. Looking at the forecast directly (not just the summary metrics — see the committed `mlruns` plots after running `foresight train` locally), the LSTM does track the seasonal *shape* reasonably (its forecast rises and falls with the real April-peak/October-trough cycle), but it systematically undershoots the *level* by 8-11 ppm — a small 2-layer, 32-hidden-unit LSTM trained on ~419 overlapping 36-month windows from one ~40-year series essentially can't extrapolate a 3-year-ahead continuation of an accelerating trend it only ever saw more slowly earlier in training. This is the expected, literature-consistent failure mode for a small direct-multi-output NN asked to extrapolate a nonstationary trend on a short series, not a bug — SARIMA and the Bayesian regression both have the trend structurally built into their forecast equations, and the LSTM does not.

### Real drift, not injected

All numbers below are exactly what's in the committed [`results/drift.json`](results/drift.json) from `uv run foresight drift`. A SARIMA(1,1,1)(1,1,1,12) is fit once on the reference period (1958-03 to 1972-02, 168 months) and its frozen parameters are filtered forward (via `statsmodels`' `.append(..., refit=False)`, no re-estimation) through the remaining 358 months, scored in 15 rolling 24-month blocks against the reference period's own in-sample residual distribution.

The **primary statistic (rolling KS test)** flags 3 of 15 blocks at p < 0.05 — scattered through the record (1972-1974, 1994-1996, 1998-2000) rather than a clean monotonic march toward significance. That's a real, honest result worth explaining rather than smoothing over: SARIMA's seasonal *differencing* already removes most of the trend and level drift from the residuals, so only the growth-rate *acceleration itself* (a second-order effect) leaves a KS-detectable signature, and it does so noisily rather than monotonically.

The **secondary statistic (CUSUM of standardized residuals)** tells a cleaner story: it runs from -0.41 after the first post-reference block (1972-1974) to -6.98 by the last block (2000-2001) — a steady, one-directional accumulation, not noise around zero. That's the real signature of drift: the frozen 1960s-fit model's residuals carry a small but persistent bias against the rest of the record that never resets, which is exactly what you'd expect if the process the model was fit to (CO2's growth rate) kept accelerating past what those frozen parameters describe. In this case the secondary statistic (CUSUM) tells the drift story more clearly than the primary one (KS) — worth knowing going in, not something to have assumed the "primary" label would guarantee.

**This is drift retrospectively demonstrated against held-out historical data (1972-2001), not live-traffic monitoring.** There's no streaming input, no alerting, and no online model — `foresight drift` runs once against data that's 25-60+ years old, to show the monitoring statistics correctly flag a known real regime shift after the fact. `/drift`'s API response carries this same caveat in its `note` field.

## How It Works

**Classical (`classical.py`).** `SARIMAX(1,1,1)(1,1,1,12)` from `statsmodels`, fit with `enforce_stationarity=False, enforce_invertibility=False`. The order is not grid-searched — one seasonal difference plus one AR/MA term each, chosen by inspection for a series with one clear trend and one strong 12-month cycle. A `pmdarima.auto_arima` sweep might do better; not run here, stated plainly. Forecast intervals come straight from the state-space model's own Gaussian forecast variance (`get_forecast().conf_int()`).

**Bayesian (`bayesian.py`).** A plain linear regression — NOT a structural time-series model — over a degree-2 polynomial time trend plus an order-4 Fourier seasonal basis (`sin`/`cos(2*pi*k*t/12)` for k=1..4), Normal(0, 50) priors on all 11 coefficients, HalfNormal(20) on observation noise, sampled with NUTS via PyMC (1,000 tune + 1,000 draws, 2 chains). "Trend+Fourier regression" is the exact and complete description: every regressor is a fixed basis function with a static coefficient, nothing drifts via a hidden state the way a real structural/Kalman-filtered model's level or seasonal component would. Forecast intervals are the 5th/95th percentile of posterior predictive samples generated via PyMC's `predictions=True` out-of-sample mode (a fresh `pm.Model` sharing the fitted posterior, new design matrix for the future horizon).

**Deep (`deep.py`).** A 2-layer LSTM (hidden size 32, dropout 0.2) with a linear head predicting all 36 forecast months directly from the final hidden state — not an autoregressive rollout, which avoids compounding one-step error but means the model can't condition month 20's forecast on its own month 19 prediction. Input per time step: z-scored ppm plus `sin`/`cos`-of-month-of-year — the seasonal cycle handed to the model explicitly as two extra channels, a deliberate crutch given only ~419 overlapping 36-month training windows carved from one series. Uncertainty comes from MC-Dropout (Gal & Ghahramani 2016): dropout is left *active* at inference (`model.train()`, never `.eval()`, during the 200 stochastic forward passes), and the 5th/95th percentile across those 200 passes becomes the 90% interval. Early stopping uses the chronologically last 15% of the model's own training windows as a validation set — carved internally, not from the external `val` split (see [Data](#data)).

**Metrics (`metrics.py`).** MAE/RMSE/MAPE from the point forecast; mean pinball loss as the average of the pinball loss at quantiles 0.1/0.5/0.9, where q10/q50/q90 are each model's own *separate* 10th/50th/90th percentile forecasts (not reused from the 90%-interval's 5th/95th bounds — SARIMAX gets these from a second `conf_int(alpha=0.20)` call, PyMC/the LSTM compute them directly from the same posterior/MC samples used for the 90% interval); empirical coverage plus `scipy.stats.binomtest` against the nominal 90% rate.

**Tracking (`tracking.py`).** `mlflow.set_tracking_uri("file:./mlruns")` — a local file store, no server, no Docker. That's a real, stated choice, not a missing feature: this project has one developer and small (a few MB per run) artifacts, so a local file-based store is sufficient; a real multi-user deployment would want a database-backed tracking server. `foresight train` (and `foresight retrain --cutoff YYYY-MM`, which genuinely refits and re-logs, not a train-once script) logs one MLflow run per model class per invocation: params, all metrics above, the fitted model artifact itself (a SARIMAX pickle, a PyMC `idata.nc` + metadata directory, or an LSTM state dict — whichever the model class actually produces), and a forecast-vs-actual PNG.

**Serving (`serve.py`).** `evaluate.py` picks the winner by lowest mean pinball loss and writes its `run_id` into `results/report.json`; `serve.py` reads that `run_id` at startup and loads the exact tracked artifact via `mlflow.tracking.MlflowClient` — the API serves what was actually tracked, not a redundant hand-copied checkpoint. A 36-month forecast is computed once at startup and cached; `/forecast?horizon=N` (clamped to `[1, 36]`, since 36 is the evaluated horizon) slices it rather than re-running NUTS or MC-Dropout per request. `/model-info` returns the full three-way comparison table from `report.json`; `/drift` serves `results/drift.json` verbatim, including its `note` field.

## Limitations & Roadmap

- **The Bayesian model's overconfident intervals are a real, unresolved finding, not a bug worth chasing quietly.** 72.2% observed coverage against a nominal 90% target (p=0.0022) means the posterior predictive intervals here are meaningfully too narrow. The likely cause is the fixed Normal(0,50)/HalfNormal(20) priors and the linear-in-coefficients model structure understating genuine forecast uncertainty at a multi-year horizon; a wider noise prior or a model that lets uncertainty grow with forecast distance (this one's per-step noise is homoscedastic) would be the natural next experiment.
- **The LSTM's ~419 training windows is genuinely too few for a from-scratch neural forecaster on a strongly trending series**, and its 8-11 ppm 3-year-ahead level miss reflects that plainly rather than a subtler architectural flaw. A larger real dataset (this project deliberately doesn't extend past Mauna Loa's cleanest bundled window) or explicit detrending before the LSTM sees the series (removing the burden of extrapolating trend at all) are the two most direct fixes — not attempted here, since the honest negative result is itself part of what this project measures.
- **SARIMA's order is arbitrary, not tuned.** `(1,1,1)(1,1,1,12)` was chosen by inspection, not `auto_arima` or a grid search; given it also wins the head-to-head, a proper order search is the most likely single change that could still meaningfully improve on the "winner."
- **Drift is retrospective, not live.** `drift.py` runs once against 1972-2001 residuals under a model frozen from the 1960s; there's no streaming ingestion, no alerting, and no re-scoring against genuinely new incoming data. Turning this into real monitoring would mean wiring `drift.py`'s block-scoring logic into `foresight retrain`'s cadence against actually-new months, not re-running it against the same fixed historical file.
- **The primary KS drift statistic is noisier than the secondary CUSUM one, here specifically** — see [Results](#results). That's stated as a property of this particular series/model combination (SARIMA's differencing absorbing most of the trend before the KS test ever sees the residuals), not a general claim that CUSUM strictly dominates KS for drift detection.
- **The dataset itself stops at 2001** (the exact window `statsmodels` bundles) — real Mauna Loa CO2 continues today at higher concentrations and (per NOAA's ongoing record) a still-accelerating growth rate; this project's drift finding is about 1958-2001 only, not a claim about the present.
- **No hyperparameter sweep anywhere** — one architecture per model class, chosen once, not tuned against held-out data (the LSTM's own internal early-stopping is the only place any run-time "selection" happens at all).

Natural next steps: a `pmdarima`-style order search for SARIMA (the model that already wins, worth tuning further), a Bayesian model with per-step-growing predictive variance to close the coverage gap, and wiring `drift.py` into an actual scheduled re-scoring loop against new incoming months rather than a fixed historical file.

## Development

```bash
uv sync
uv run pytest -q
```

Three real test layers:
1. **Unit** (`tests/test_data.py`, `test_metrics.py`, `test_drift.py`) — pure functions, including a synthetic-known-shift sanity check of the KS-test/CUSUM implementation itself (`test_drift.py`), deliberately separate from the real-data drift demonstration above.
2. **Pipeline** (`tests/test_models.py`, `test_evaluate.py`) — small real fits of all three models on a short real CO2 slice, checking fit → forecast → save/load → MLflow-log end to end, and evaluate.py's winner selection against real (if tiny) logged runs.
3. **API/integration** (`tests/test_serve.py`) — a real FastAPI `TestClient` against a tiny pre-fit fixture (one small real SARIMAX run, isolated `./mlruns`), checking `/forecast`'s interval ordering and horizon clamping, and `/model-info` matching `results/report.json` on disk.

Every MLflow-touching test points `FORESIGHT_TRACKING_URI` at a throwaway `tmp_path`, never the real project's `./mlruns`.

## License

MIT — see [LICENSE](LICENSE).
