# Project report

## Problem and intended users

Food banks and other nonprofit organizations need to plan services and purchasing around uncertain donation inflows. This repository explores whether familiar time-series models can forecast monthly values and flag unusually low forecasts. The available data are not donation records: the project uses a U.S. retail Superstore dataset as a structural proxy. Consequently, the experiment describes a retail-sales series and does not establish accuracy, usefulness, or operational safety for any nonprofit.

## Goals and scope

The implemented goal is a reproducible comparison of one-month-ahead forecasts for monthly sales, using a shared temporal evaluation and a small set of generated tables and figures. A heuristic shortfall flag is included as a diagnostic.

Out of scope are forecasting actual donations, operational deployment or procurement recommendations, a validated drought-warning system, causal or statistical claims about holidays, and a replacement research paper. The checked-in PDF is not the current implementation's report; `PAPER_CORRECTIONS.md` identifies claims that need replacement.

## Architecture

```mermaid
flowchart LR
    A[Kaggle Superstore archive] --> B[Checksum-verified CSV]
    B --> C[Parse dates and sales; aggregate monthly]
    C --> D[Six pre-test validation origins]
    C --> E[Ten expanding rolling test origins]
    D --> F[Select XGBoost and LSTM settings]
    F --> E
    E --> G[Seven one-month forecast variants]
    G --> H[Metrics and heuristic flags]
    H --> I[CSV tables, protocol JSON, PNG figures]
```

`scripts/fetch_dataset.py` downloads the Kaggle archive, extracts the expected CSV, checks its SHA-256 digest, and writes it under `data/`. `src/donation_forecasting/modeling.py` loads and aggregates the series, tunes two models, evaluates forecasts, and computes metrics and flags. `scripts/run_analysis.py` coordinates the run and writes tables, a protocol record, and figures under `artifacts/`. The six numbered notebooks are lightweight views over the canonical data or generated artifacts; they do not implement separate forecasting pipelines. GitHub Actions runs the test suite on pushes and pull requests.

## Data source, size, and cleaning

The source is Kaggle's [Superstore Sales dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final), described in the repository as Tableau-origin, U.S. retail data for educational purposes. The downloaded CSV contains 9,994 transaction rows and columns including `Order Date` and `Sales`. The CSV itself is not committed; the fetcher expects a fixed archive entry and checksum.

The loader parses `Order Date`, coerces `Sales` to numeric, discards rows where either value is invalid, sums sales at month-end, and reindexes the monthly range with zero for months absent from the input. The checked-in summary and reproduced analysis contain 48 observations from January 2014 through December 2017. Sales range from $4,519.892 to $118,447.825; mean monthly sales are $47,858.35125625. The loader requires at least 38 finite monthly values.

This preprocessing is not donation-specific. Invalid rows are discarded without a reported count, and an absent month becomes a zero; the pipeline does not distinguish a true zero-sales month from missing source coverage. The source is external and its terms should be reviewed before redistribution or non-educational use.

## Design choices and trade-offs

- **Retail proxy and monthly sums:** the available data provide a repeatable series, not evidence from the intended NGO population. Aggregation enables a common monthly horizon but discards transaction-level timing and other fields.
- **Expanding one-step evaluation:** all seven variants are refit at each of ten test origins, and a newly observed test value is available to the next origin. This makes the comparison consistent and leak-aware for sequential one-month forecasts, but does not measure a fixed multi-month forecast issued once before the test period.
- **Validation only for selected models:** six pre-test months choose XGBoost among four tree settings and LSTM among two sequence lengths. This protects the test window from those searches, but the validation sample is small. ARIMA(1,1,1), additive-trend/additive-seasonal ETS with period 12, and Prophet's yearly seasonality are fixed in code rather than selected in this search.
- **Different model inputs:** XGBoost uses four lags, prior-only four-month rolling mean and standard deviation, and month-of-year sine/cosine features. LSTM is univariate and scales each training history separately. These choices keep inputs limited for a short series but do not use donation calendars or organization-specific predictors.
- **Holiday variant:** the second Prophet configuration adds U.S. holidays, matching the dataset's geography; the paper's Indian-holiday experiment is not implemented. The holiday and baseline metrics match to the displayed precision, but monthly endpoint observations are not sufficient to establish that holidays have no effect.
- **Shortfall rule:** the flag compares a forecast with 70% of the prior eight-month mean. The rule is explicitly heuristic; the code provides no empirical calibration or statistical validation for that threshold.

The available code and documentation do not record a selection rationale for the fixed ARIMA order, ETS configuration, Prophet yearly seasonality, or the particular 70%/eight-month threshold.

## Testing, reproduction, and observed results

With Python 3.12 and `uv`, reproduce the checked-in analysis with:

```powershell
uv sync --locked --group dev
uv run --locked python scripts/fetch_dataset.py
uv run --locked python scripts/run_analysis.py
uv run --locked pytest
```

The fetcher verifies the downloaded file before writing it. The run writes `artifacts/evaluation_protocol.json`, five CSV tables, and sixteen PNG figures. The 48 observations are split into six validation months (September 2016–February 2017) and ten rolling test months (March–December 2017). XGBoost selected 50 trees and depth 2; LSTM selected sequence length 6, hidden size 16, and 30 epochs.

The recorded test metrics from the reproduced run are:

| Model | RMSE (USD) | MAE (USD) | MAPE (%) |
|---|---:|---:|---:|
| Prophet | 14,099.11 | 10,762.66 | 15.35 |
| Prophet + U.S. holidays | 14,099.11 | 10,762.66 | 15.35 |
| ETS | 16,044.46 | 13,227.83 | 20.45 |
| ARIMA | 22,711.68 | 16,411.81 | 22.87 |
| XGBoost | 19,276.09 | 16,155.50 | 23.38 |
| Naive last value | 24,634.08 | 21,308.09 | 32.28 |
| LSTM | 34,680.66 | 27,028.26 | 34.35 |

Prophet had the lowest MAPE in this single proxy-series test; the ordering is descriptive, not evidence of general superiority. One of ten actual test months was below its prior-eight-month threshold; the selected Prophet forecast raised no shortfall flags. The test suite contains three synthetic-input checks covering prior-only features, disjoint ordered validation/test indices, and rejection of MAPE when an actual is zero. It does not verify the full analysis against independent donation data.

Commands run before editing this report and their observed outcomes:

- `uv run --locked pytest` — 3 passed in 42.08 seconds on Windows with CPython 3.12.13.
- `uv run --locked python scripts/fetch_dataset.py` — downloaded the archive, verified the expected CSV checksum, and saved `data/Sample - Superstore.csv`.
- `uv run --locked python scripts/run_analysis.py` — completed with 48 observations, six validation months, ten test months, and the metrics above. It printed `Importing plotly failed. Interactive plots will not work.`; the tabular and PNG artifacts were still generated.
- `uv lock --check` — completed successfully (`Resolved 69 packages in 1ms`).

## Known limitations and failure cases

- Retail sales are not donations. There is one 48-month series, a single short holdout, and no external validation.
- The one-step rolling test incorporates each newly observed month into subsequent origins; results should not be represented as a ten-month forecast made at the start of March 2017.
- A zero actual in a metric window raises `ValueError` because MAPE is undefined; the current analysis has no alternate-metric or skip path, so a custom series with a zero validation/test month cannot complete.
- Malformed dates and sales are dropped, missing months are filled with zero, and neither action is summarized for the user.
- The threshold's alert quality, lead time, and operational costs have not been measured. No significance test is run.
- Fixed model settings lack a documented selection rationale. The committed PDF reports a different experiment and metrics; see `PAPER_CORRECTIONS.md` before reusing any of its claims or figures.
- The analysis completed with an environment warning that Plotly could not be imported; saved PNG figures and tabular outputs were still produced. Interactive plotting was not verified.

## Next steps

1. Validate on donation histories supplied with appropriate permission, and compare across organizations and longer time spans.
2. Define missing-month semantics, report excluded-row counts, and decide how to evaluate series containing zero actuals.
3. Document or validate fixed model settings and calibrate the shortfall rule against operational outcomes before treating it as an alert.
4. Replace or clearly retire the stale PDF after re-running and independently checking any claims intended for publication.
