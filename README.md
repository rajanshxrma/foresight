# ForeSight

Three models forecast the same 36 months of Mauna Loa atmospheric CO₂. SARIMA covered
34 of 36 observations with its nominal 90% interval. The Bayesian model had nearly the
same point error and missed 10 months. The MC-dropout LSTM missed all 36.

| Model | MAE (ppm) | RMSE (ppm) | Mean pinball loss | 90% interval hits | Binomial p-value |
|---|---:|---:|---:|---:|---:|
| SARIMA(1,1,1)(1,1,1,12) | 0.978 | 1.067 | 0.259 | 34/36 (94.4%) | 0.577 |
| Bayesian trend + Fourier | 0.994 | 1.093 | 0.297 | 26/36 (72.2%) | 0.0022 |
| MC-dropout LSTM | 10.125 | 10.180 | 4.245 | 0/36 (0.0%) | 1.0 × 10⁻³⁶ |

[The benchmark report](results/report.json) records parameters, metrics and MLflow run
IDs. Selection uses mean pinball loss at q10, q50 and q90. Coverage uses the separate
q05–q95 interval. The [coverage test](src/foresight/metrics.py) compares the hit count
with a nominal 90% rate under a binomial model. Read its p-values as descriptive for
one forecast origin, where successive monthly misses can be correlated.

## Inspect the interval misses

The [loader](src/foresight/data.py) uses the Mauna Loa weekly CO₂ record bundled with
`statsmodels.datasets.co2`. It averages the weekly observations into 526 monthly
values and linearly interpolates five missing months. Training uses March 1958 through
December 1998. The forecast covers January 1999 through December 2001. The source
record is maintained by
[NOAA's Global Monitoring Laboratory](https://gml.noaa.gov/ccgg/trends/).

- [SARIMA](src/foresight/classical.py) uses a fixed seasonal order with a 12-month
  cycle. It had the lowest measured point error and pinball loss on this horizon.
- [Bayesian regression](src/foresight/bayesian.py) extrapolates a quadratic trend with
  four Fourier harmonics. Its NUTS-based posterior predictive bands under-covered the
  observed series despite the low MAE.
- [The LSTM](src/foresight/deep.py) takes 36 months of standardized CO₂ and calendar
  features and predicts the next 36 months in one pass. Its interval comes from 200
  dropout-enabled forward passes. The recorded run used 419 overlapping training
  windows from one series.

From the checkout with Python 3.11+, run the comparison and locate the plots and
per-month forecast CSVs in the MLflow artifact store.

```bash
uv sync
uv run foresight fetch-data
uv run foresight train
uv run foresight evaluate
find mlruns -name forecast_vs_actual.png -o -name forecast.csv
```

`fetch-data` checks the bundled dataset. Each training run logs a fitted model,
parameters, metrics, a forecast CSV and a plot with the actual values and interval.
The [tracking code](src/foresight/tracking.py) defaults to the local `./mlruns`
directory. To print the exact miss months for the runs in the report, join each
forecast artifact to the observed monthly series.

```bash
uv run python - <<'PYTHON'
import json
from pathlib import Path

import pandas as pd
from foresight.data import load_co2_monthly

report = json.loads(Path("results/report.json").read_text())
observed = load_co2_monthly()
for name, run in report["comparison"].items():
    (forecast_path,) = Path("mlruns").glob(
        f"*/{run['run_id']}/artifacts/forecast/forecast.csv"
    )
    forecast = pd.read_csv(forecast_path, index_col=0, parse_dates=True)
    actual = observed.reindex(forecast.index)
    outside = (actual < forecast["lower_90"]) | (actual > forecast["upper_90"])
    print(name, ", ".join(forecast.index[outside].strftime("%Y-%m")))
PYTHON
```

## Compare residuals after a frozen fit

The [historical drift experiment](src/foresight/drift.py) fits SARIMA to March 1958
through February 1972 and keeps those parameters fixed while updating the filter on
later observations. It compares one-step residuals from the remaining months with the
reference residuals in successive 24-month blocks, including a shorter final block.

In the [drift report](results/drift.json), the two-sample KS test falls below the
unadjusted 0.05 threshold in 3 of 15 blocks, starting in March 1972, March 1994 and
March 1998. CUSUM, the running sum of standardized residuals, falls from −0.41 after
the first block to −6.98 after the last. The negative accumulation shows persistent
residual bias in this historical replay. The KS flags are intermittent and the replay
uses observations through 2001.

```bash
uv run foresight drift
uv run foresight retrain --cutoff 1990-06
```

`retrain` logs new fits and scores up to 36 available months after the cutoff. The
[benchmark selector](src/foresight/evaluate.py) uses the latest standard `train` run
for each model type so that the published comparison uses a common horizon.

## Serve the selected run

Run `train` and `evaluate` locally first so the report points to a model artifact in
your MLflow store. The [FastAPI app](src/foresight/serve.py) loads that exact run and
computes the 36-month forecast once at startup. It clamps each requested horizon to
1–36 months and slices the cached forecast.

```bash
uv run foresight serve

# From a second terminal
curl 'http://127.0.0.1:8000/forecast?horizon=12'
curl 'http://127.0.0.1:8000/model-info'
curl 'http://127.0.0.1:8000/drift'
```

Run the [CI suite](.github/workflows/ci.yml) with `uv run pytest -q`.
[Model tests](tests/test_models.py) fit smaller CO₂ slices and check serialization and
MLflow logging. [API tests](tests/test_serve.py) use a temporary store to check
forecast bounds and horizon clamping. [MIT license](LICENSE).

If this was useful to you, a star on the repo helps other people find it.
