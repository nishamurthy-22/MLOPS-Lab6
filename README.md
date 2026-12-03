# Air Quality Sensor Drift Monitoring: Evidently AI Lab

A data and model monitoring pipeline for a year of hourly readings from a low-cost air quality sensor device. Every month is compared against a reference month with Evidently AI to find data drift, check data quality, and track whether a CO prediction model gets worse. A drift gate fails when too many columns have drifted, and GitHub Actions runs the tests, the monitoring, and the gate on every push, then publishes every report as a downloadable artifact.

This project is based on the Evidently AI data monitoring lab (`Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb`) from the course. I first ran the original lab (one drift report on the Adult income dataset), then rebuilt it with a new time-series dataset, data cleaning and validation, a monthly drift timeline, drift split by column group, data quality checks, model performance monitoring, a drift gate, tests, pinned dependencies, and a CI workflow.

---

## Changes from the original lab

| Area                       | Original lab                                                                   | This version                                                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset                    | Adult income (OpenML), downloaded on every run                                 | UCI Air Quality, 9,357 hourly readings over 13 months, committed as a CSV                                                                             |
| Where the drift comes from | Made by hand: rows split on `education`, so `education` drifts by construction | Real drift over time: every month compared with the April 2004 reference                                                                              |
| Number of comparisons      | One                                                                            | 11 months, each with its own drift and data quality report                                                                                            |
| Data cleaning              | None                                                                           | Semicolon and comma-decimal parsing, `-200` placeholders turned into missing values, empty columns and rows dropped, `NMHC(GT)` dropped (90% missing) |
| Data checks                | None                                                                           | Validation that fails with a list of every problem found                                                                                              |
| Drift method               | Evidently's default                                                            | Normed Wasserstein distance with a 0.3 threshold, chosen after checking real monthly scores                                                           |
| Drift analysis             | One overall result                                                             | Drift share for sensors, ground truth, and weather separately, plus a score heatmap                                                                   |
| Data quality               | `DataSummaryPreset` imported but never used                                    | Data summary report per month, missing-value rate, and device downtime                                                                                |
| Model monitoring           | None                                                                           | CO regression model trained on the reference month, MAE, RMSE, and R^2 per month, alert at 1.5x the baseline MAE                                      |
| Drift gate                 | None                                                                           | Fails when more than half the columns drift                                                                                                           |
| Reports                    | Shown in the notebook, or sent to Evidently Cloud                              | HTML reports, CSVs, and plots saved in `reports/`, and uploaded by CI on every push                                                                   |
| Testing                    | None                                                                           | 30 pytest tests                                                                                                                                       |
| CI                         | None                                                                           | GitHub Actions: tests, dataset validation, timeline, model monitoring, drift gate, report artifacts                                                   |

---

## Dataset

The [Air Quality dataset](https://archive.ics.uci.edu/dataset/360/air+quality) from the UCI Machine Learning Repository (De Vito et al., 2008) contains hourly averages from a device with five metal oxide chemical sensors, placed at road level in a polluted area of an Italian city. A reference analyzer next to it measured the true pollutant concentrations. The data runs from 10 March 2004 to 4 April 2005.

This dataset suits monitoring because the cheap sensors are known to drift over time, and the weather changes with the seasons.

| Column group                      | Columns                                                                       |
| --------------------------------- | ----------------------------------------------------------------------------- |
| Sensors                           | `PT08.S1(CO)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)` |
| Ground truth (reference analyzer) | `CO(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`                                    |
| Weather                           | `T` (temperature), `RH` (relative humidity), `AH` (absolute humidity)         |
| Dropped                           | `NMHC(GT)`, about 90% missing                                                 |

The raw file has a few quirks, which `src/data.py` handles: it uses `;` as the separator and `,` as the decimal mark, missing values are stored as `-200`, and it has two empty trailing columns and empty rows at the end.

| Missing values                  | Share |
| ------------------------------- | ----- |
| `CO(GT)`                        | 18.0% |
| `NO2(GT)`, `NOx(GT)`            | 17.5% |
| Every sensor and weather column | 3.9%  |

The 3.9% are hours when the whole device was down, so every sensor reading is missing at once. The ground truth has extra gaps because the reference analyzer had its own downtime.

---

## Project structure

```
MLOPS-Lab6/
├── .github/
│   └── workflows/
│       └── monitoring.yml    # CI: tests, monitoring, drift gate, report artifacts
├── data/
│   └── AirQualityUCI.csv     # Air Quality dataset
├── original_lab/
│   └── Lab1.ipynb            # Original lab, run with the cloud workspace removed
├── screenshots/              # Screenshots
├── src/
│   ├── __init__.py
│   ├── data.py               # Loads, cleans, and validates the data
│   ├── splits.py             # Reference month and monthly batches
│   ├── monitor.py            # Drift report, summary, HTML export, drift gate
│   ├── timeline.py           # Monthly drift timeline and data quality
│   └── model.py              # CO model and performance monitoring
├── tests/
│   ├── conftest.py           # Synthetic data in the raw UCI format
│   ├── test_data.py
│   ├── test_splits.py
│   ├── test_monitor.py
│   ├── test_timeline.py
│   └── test_model.py
├── .gitignore
├── pytest.ini
├── requirements.txt          # Pinned dependencies
└── README.md
```

---

## Setup

Requires Python 3.11. From the repo root:

```
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

---

## Running the lab

**1. Load and validate the data**

```
python -m src.data
```

Prints the row count, the date range, the number of months, and the missing rate per column.

**2. Check one month for drift**

```
python -m src.monitor 2005-01
```

Prints the drift score of every column and the drift gate result, and saves `reports/drift_2005-01.html`. Without a month, it checks May 2004.

**3. Build the monthly timeline**

```
python -m src.timeline
```

Runs a drift report and a data summary report for every month and saves them in `reports/`, along with the timeline table and plot.

**4. Monitor the CO model**

```
python -m src.model
```

Trains the model on April 2004, scores every later month, and saves the model, the performance table, a plot, and a regression report per month.

**5. Run the tests**

```
python -m pytest -v
```

| Output in `reports/`      | Contents                                                                 |
| ------------------------- | ------------------------------------------------------------------------ |
| `drift_<month>.html`      | Evidently drift report against the reference                             |
| `quality_<month>.html`    | Evidently data summary report                                            |
| `regression_<month>.html` | Evidently regression report for the CO model                             |
| `drift_timeline.csv`      | Drift share, group drift shares, gate result, and data quality per month |
| `drift_scores.csv`        | Drift score of every column per month                                    |
| `drift_timeline.png`      | Drift share, score heatmap, and data quality plot                        |
| `model_performance.csv`   | MAE, RMSE, R^2, and alert per month                                      |
| `model_performance.png`   | Monthly MAE against the baseline, with drift share                       |
| `model.joblib`            | Trained CO model                                                         |

---

## The monitoring pipeline

| Step              | Module           | What it does                                                                                                                                                                         |
| ----------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Load and validate | `data.py`        | Parses the raw format, turns `-200` into missing values, builds timestamps, and checks columns, row count, duplicate or unsorted timestamps, leftover placeholders, and value ranges |
| Split             | `splits.py`      | Uses April 2004 as the reference and every later month with at least 400 rows as a batch to monitor                                                                                  |
| Drift             | `monitor.py`     | Runs Evidently's `DataDriftPreset` for one month, summarizes it, saves the HTML report, and applies the drift gate                                                                   |
| Timeline          | `timeline.py`    | Repeats the drift check for every month, adds drift by column group and data quality, and plots the results                                                                          |
| Model             | `model.py`       | Trains a CO model on the reference month and tracks its error every month                                                                                                            |
| CI                | `monitoring.yml` | Runs all of the above on every push and uploads `reports/`                                                                                                                           |

---

## Improvements

**Real drift instead of made-up drift.** The original lab creates drift by splitting the Adult data on `education`, so the education columns drift by construction. Here the reference is one month and every later month is new data, the same way new production data is compared with the data a model was trained on.

**April 2004 as the reference.** March 2004 starts on the 10th, so April is the first full month. April 2005 has only four days, so it is skipped, because drift tests on so few rows are not reliable.

**A drift method chosen from real data.** Each month has fewer than 1,000 rows, so by default Evidently would use the Kolmogorov–Smirnov test, which flags even tiny differences in samples this large. I used the normed Wasserstein distance instead, which measures how far a distribution moved, in units of the reference column's standard deviation. With Evidently's usual 0.1 threshold, 11 of 12 columns drifted in May, one month after the reference, and every month failed the gate, so the timeline showed nothing. With 0.3 (a shift of about a third of a standard deviation), May passes with 3 drifted columns and January 2005 fails with 7, which gives a useful picture over time.

**Drift by column group.** Temperature and humidity are expected to change with the seasons. Tracking sensors, ground truth, and weather separately shows when the sensors drift beyond what the weather explains.

**Data quality monitoring.** Each month gets an Evidently data summary report, plus the missing-value rate and the share of hours when the whole device was down. `DataSummaryPreset` was imported in the original lab but never used.

**Model performance monitoring.** Data drift only matters if it hurts the model. A random forest is trained on April 2004 to predict true CO from the five sensors and the weather, the way the cheap sensors would be calibrated against the reference analyzer. The last 20% of April (by time) is held out, and the model's error on it is the baseline. A month raises an alert when its MAE is more than 1.5 times the baseline.

**Drift gate.** `check_drift_gate` fails when more than half the columns drift. In CI it runs on the latest month, March 2005, like a check on the newest batch of data. Gating every month would make the workflow fail on every push, because 7 of the 11 months drift, so the gate would stop meaning anything.

**CI with report artifacts.** On every push, GitHub Actions installs the pinned dependencies, runs the tests, validates the dataset, builds the timeline and the model report, runs the drift gate, and uploads everything in `reports/` as an artifact, even if an earlier step fails.

---

## Running the original lab

I ran `Lab1.ipynb` locally with `evidently==0.7.0` and made these changes:

- **Cloud workspace removed.** The `CloudWorkspace` import and connection cells are commented out, and the API token in them was replaced with a placeholder before committing.
- **pandas pinned below 3.** The import cell failed with `ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'`. pip installs pandas 3 by default, which removed a function that Evidently 0.7.0 still uses. Installing `pandas<3` fixed it.

The original lab ran and produced its drift report: **5 of 15 columns drifted (share 0.333), below the 0.5 threshold, so dataset drift was not detected.** The drifted columns include `education` and `education-num`, which is expected, because the reference and current data were split on education.

- **Drift by construction.** Splitting rows on `education` guarantees that the education columns drift, so the report mostly confirms how the data was split.

### Why the cloud workspace was replaced

Evidently Cloud is no longer available: Evidently's [setup page](https://docs.evidentlyai.com/docs/setup/cloud) says it is no longer offered as a SaaS product, and points to self-hosting the open-source platform instead.

I tried the self-hosted UI that comes with `evidently==0.7.0`. The server starts and answers `/api/version`, but its home page returns a 500 error, and creating a project fails because `POST /api/v2/projects` returns 404 Not Found. The 0.7.0 UI server runs the older service, while the new client calls endpoints that server does not have. Upgrading Evidently might fix this, but it would change the version the whole lab is built and tested on.

So instead of a dashboard, every report is saved as a standalone HTML file that opens in any browser, and CI uploads all of them on every push.

---

## Tests

| File               | Tests | What they check                                                                                                                                                                                           |
| ------------------ | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_data.py`     | 9     | The raw format is parsed, `-200` becomes missing, `NMHC(GT)` is dropped, timestamps are built and sorted, validation lists every problem, and the real CSV loads with 9,357 rows and 14 months            |
| `test_splits.py`   | 5     | Months before the reference and partial months are skipped, a missing reference month fails, and batches are correct                                                                                      |
| `test_monitor.py`  | 8     | No drift when a month matches the reference, drift found and the gate failing when a month is shifted, every column scored including names with brackets, HTML saved, and the gate threshold at its edges |
| `test_timeline.py` | 3     | Group drift shares, device downtime, and a full timeline run writing every output                                                                                                                         |
| `test_model.py`    | 5     | No missing values in model rows, the holdout is the latest data, the model learns, an alert fires only when the CO relationship changes, and the plot is saved                                            |

The tests use a synthetic dataset written in the exact raw UCI format, from 10 March to 3 July 2004, so it has a partial first month, the reference month, two months to monitor, and a partial last month, like the real file. Some tests shift a month by two standard deviations or change how CO relates to the sensors, so the right answers are known in advance. **All 30 tests pass** in about 6 seconds locally, and in CI.

---

## Results

### Drift timeline

| Month   | Drift share | Sensors | Ground truth | Weather | Gate   | Missing  | Device down |
| ------- | ----------- | ------- | ------------ | ------- | ------ | -------- | ----------- |
| 2004-05 | 0.25        | 0.2     | 0.00         | 0.67    | Passed | 0.06     | 0.02        |
| 2004-06 | 0.42        | 0.4     | 0.00         | 1.00    | Passed | 0.06     | 0.05        |
| 2004-07 | 0.50        | 0.4     | 0.25         | 1.00    | Passed | 0.03     | 0.00        |
| 2004-08 | **0.92**    | 0.8     | 1.00         | 1.00    | Failed | **0.13** | 0.07        |
| 2004-09 | 0.58        | 0.4     | 0.50         | 1.00    | Failed | 0.10     | 0.02        |
| 2004-10 | 0.67        | 0.6     | 0.50         | 1.00    | Failed | 0.12     | 0.00        |
| 2004-11 | 0.67        | 0.6     | 0.50         | 1.00    | Failed | 0.02     | 0.00        |
| 2004-12 | 0.75        | 0.6     | 0.75         | 1.00    | Failed | 0.12     | **0.11**    |
| 2005-01 | 0.58        | 0.4     | 0.50         | 1.00    | Failed | 0.08     | 0.08        |
| 2005-02 | 0.75        | 0.8     | 0.75         | 0.67    | Failed | 0.09     | **0.11**    |
| 2005-03 | 0.50        | 0.4     | 0.50         | 0.67    | Passed | 0.01     | 0.00        |

The gate failed in **7 of 11 months**.

- **Drift builds up over time.** It rises from 0.25 in May to a peak of 0.92 in August, and stays above the gate until February. March 2005 passes again, because spring weather is close to the April reference.
- **Weather drifts almost every month,** as expected. Temperature and absolute humidity are furthest from April in summer.
- **August stands out.** Every ground-truth pollutant drifts and missing data is highest (13%), most likely because of the August holidays, with less traffic in the city.
- **Some sensor drift is not explained by the seasons.** The drift score of `PT08.S4(NO2)` rises steadily from 0.83 in November to 1.90 in February and is still 1.32 in March, when humidity is back close to the reference (0.07). This points to the sensor itself drifting. `NOx(GT)` is also far from the reference from September on, up to 3.56 in November.
- **The device was down in about 11% of hours in December and February.**
- **The January 2005 data summary report shows the drift in plain numbers.** The mean of `PT08.S4(NO2)` dropped from 1,611 in April to 1,153, the mean of `NOx(GT)` rose from 140 to 350 (with a maximum of 1,230 against 378), and temperature averaged 8.2 °C against 16.8 °C. Missing values in the sensor and weather columns went from 3.75% to 8.2%.

![Drift timeline](screenshots/drift-timeline.png)

### Model performance

The model's baseline on the held-out end of April is **MAE 0.36, RMSE 0.44, R^2 0.91**.

| Month   | Rows | MAE      | RMSE | R^2      | MAE vs baseline | Alert   |
| ------- | ---- | -------- | ---- | -------- | --------------- | ------- |
| 2004-05 | 592  | 0.39     | 0.49 | 0.83     | 1.08            | No      |
| 2004-06 | 607  | 0.38     | 0.49 | 0.82     | 1.06            | No      |
| 2004-07 | 558  | 0.50     | 0.61 | 0.69     | 1.38            | No      |
| 2004-08 | 428  | 0.40     | 0.52 | **0.19** | 1.10            | No      |
| 2004-09 | 555  | 0.35     | 0.47 | 0.89     | 0.98            | No      |
| 2004-10 | 392  | **0.62** | 0.76 | 0.78     | **1.71**        | **Yes** |
| 2004-11 | 679  | 0.50     | 0.79 | 0.83     | 1.38            | No      |
| 2004-12 | 561  | 0.41     | 0.69 | 0.82     | 1.15            | No      |
| 2005-01 | 616  | 0.50     | 0.78 | 0.71     | 1.38            | No      |
| 2005-02 | 588  | 0.32     | 0.49 | 0.84     | 0.90            | No      |
| 2005-03 | 723  | 0.37     | 0.54 | 0.85     | 1.02            | No      |

The data drifted a lot, but the model mostly did not break.

- **The drift gate failed in 7 months, but the model raised only 1 alert (October).** Data drift does not always mean the model gets worse. Monitoring drift alone would have raised six false alarms, which is why model performance is monitored too.
- **The model handles the seasons,** because temperature and humidity are among its inputs, so it has learned how the weather affects the sensors.
- **August's R^2 is only 0.19 while its MAE is close to the baseline.** CO varies much less in August, and R^2 measures error relative to that variation, so it drops even though the errors did not grow. MAE is the more reliable metric to monitor here.
- **RMSE rises from November to January (0.69 to 0.79) while MAE stays moderate.** RMSE weighs large errors more, so this means occasional big misses, most likely during winter pollution peaks that are higher than anything in the April training data. A random forest cannot predict values outside the range it was trained on.
- **October has the fewest usable rows (392),** because of gaps in the reference analyzer, so its alert is based on less data than the other months.
- **In October, the model consistently predicts too high.** Evidently's regression report shows a mean error (predicted minus actual) of +0.49, compared with +0.30 on the reference, so the errors lean one way instead of averaging out. The largest single error grows from 1.14 to 3.22. This points to the sensor readings having shifted relative to true CO, rather than just more random noise.

![Model performance](screenshots/model-performance.png)

---

## Screenshots

### Original lab

**Cloud workspace cells commented out**

![Original notebook cells](screenshots/original-cells.png)

**Drift report: 5 of 15 columns drifted, dataset drift not detected**

![Original drift report](screenshots/original-report.png)

### This version (Air Quality)

**Data loaded and validated**

![Data load](screenshots/data-load.png)

**Monthly splits: April 2004 as the reference, 11 months monitored, partial months skipped**

![Monthly splits](screenshots/monthly-splits.png)

**Before tuning: with a 0.1 threshold, 11 of 12 columns drift one month after the reference**

![Threshold 0.1](screenshots/drift-threshold-0.1.png)

**After tuning: May 2004 passes the drift gate and January 2005 fails**

![Drift gate](screenshots/drift-gate.png)

**Evidently drift report for January 2005: 7 of 12 columns drifted**

![Drift report](screenshots/drift-report.png)

**Drift timeline: the gate fails in 7 of 11 months**

![Drift timeline log](screenshots/drift-timeline-log.png)

**Data summary report for January 2005, sensors: the mean of `PT08.S4(NO2)` dropped from 1,611 to 1,153**

![Data quality sensors](screenshots/data-quality-sensors.png)

**Data summary report for January 2005, ground truth: the mean of `NOx(GT)` rose from 140 to 350, and its maximum from 378 to 1,230**

![Data quality ground truth](screenshots/data-quality-ground-truth.png)

**Data summary report for January 2005, weather: temperature averaged 8.2 °C against 16.8 °C in April**

![Data quality weather](screenshots/data-quality-weather.png)

**Model performance per month**

![Model performance log](screenshots/model-performance-log.png)

**Evidently regression report for October 2004, the month with an alert: MAE 0.62 against 0.36 on the reference, and a mean error of +0.49, so the model predicts too high**

![Regression report](screenshots/regression-report.png)

**October errors: the largest error grows from 1.14 to 3.22, and R² drops from 0.913 to 0.783**

![Regression report errors](screenshots/regression-report-errors.png)

**Self-hosted UI server: `POST /api/v2/projects` returns 404**

![Evidently UI 404](screenshots/evidently-ui-404.png)

**Client side of the same failure: project creation returns Not Found**

![Evidently UI error](screenshots/evidently-ui-error.png)

**All 30 tests passing**

![Pytest results](screenshots/pytest-results.png)

**GitHub Actions run: every step passed**

![GitHub Actions run](screenshots/github-actions-run.png)

**Reports uploaded as an artifact (34.6 MB of HTML reports, CSVs, and plots)**

![GitHub Actions artifacts](screenshots/github-actions-artifacts.png)
