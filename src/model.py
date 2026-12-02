"""CO regression model and monthly performance monitoring."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

from src.data import SENSOR_COLUMNS, WEATHER_COLUMNS  # noqa: E402
from src.monitor import REPORTS_DIR, save_report  # noqa: E402
from src.splits import REFERENCE_MONTH, monitoring_months  # noqa: E402

TARGET = "CO(GT)"
FEATURES = SENSOR_COLUMNS + WEATHER_COLUMNS
PREDICTION = "prediction"
HOLDOUT_SHARE = 0.2
ALERT_RATIO = 1.5  # alert when a month's MAE is more than 1.5 x the baseline
RANDOM_STATE = 42


def model_rows(df, month):
    """Rows of one month that have the target and every feature."""
    rows = df.loc[df["month"] == month, ["timestamp"] + FEATURES + [TARGET]]
    return rows.dropna().sort_values("timestamp").reset_index(drop=True)


def time_split(rows, holdout_share=HOLDOUT_SHARE):
    """Split by time: the first part for training, the last part held out."""
    cut = int(len(rows) * (1 - holdout_share))
    return rows.iloc[:cut], rows.iloc[cut:]


def train_model(train):
    model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(train[FEATURES], train[TARGET])
    return model


def score(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def regression_report(rows_with_predictions, reference_with_predictions):
    """Evidently regression report comparing predictions with true CO."""
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.presets import RegressionPreset

    definition = DataDefinition(
        numerical_columns=FEATURES + [TARGET, PREDICTION],
        regression=[Regression(target=TARGET, prediction=PREDICTION)],
    )
    columns = FEATURES + [TARGET, PREDICTION]

    def as_dataset(frame):
        return Dataset.from_pandas(frame[columns], data_definition=definition)

    report = Report([RegressionPreset()])
    return report.run(as_dataset(rows_with_predictions), as_dataset(reference_with_predictions))


def monitor_performance(df, reports_dir=REPORTS_DIR, save_html=True):
    """Train on the reference month and score every monitored month.

    Returns (model, baseline, performance table).
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train, holdout = time_split(model_rows(df, REFERENCE_MONTH))
    model = train_model(train)

    holdout = holdout.assign(**{PREDICTION: model.predict(holdout[FEATURES])})
    baseline = score(holdout[TARGET], holdout[PREDICTION])
    joblib.dump(model, reports_dir / "model.joblib")

    rows = []
    for month in monitoring_months(df):
        current = model_rows(df, month)
        if current.empty:
            continue
        current = current.assign(**{PREDICTION: model.predict(current[FEATURES])})
        metrics = score(current[TARGET], current[PREDICTION])
        rows.append({
            "month": month,
            "rows": len(current),
            **metrics,
            "mae_ratio": metrics["mae"] / baseline["mae"],
            "alert": metrics["mae"] > ALERT_RATIO * baseline["mae"],
        })
        if save_html:
            save_report(regression_report(current, holdout),
                        reports_dir / f"regression_{month}.html")
        print(f"{month}: MAE {metrics['mae']:.2f} "
              f"({rows[-1]['mae_ratio']:.1f}x baseline)"
              f"{'  ALERT' if rows[-1]['alert'] else ''}")

    performance = pd.DataFrame(rows)
    performance.to_csv(reports_dir / "model_performance.csv", index=False)
    return model, baseline, performance


def plot_performance(performance, baseline, path, timeline=None):
    """MAE per month against the baseline and alert line, with drift share if given."""
    months = performance["month"].tolist()
    x = range(len(months))

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["tab:red" if a else "tab:blue" for a in performance["alert"]]
    ax.bar(x, performance["mae"], color=colors, label="Monthly MAE (red = alert)")
    ax.axhline(baseline["mae"], color="black", linestyle="--",
               label=f"Baseline MAE ({baseline['mae']:.2f})")
    ax.axhline(ALERT_RATIO * baseline["mae"], color="red", linestyle=":",
               label=f"Alert at {ALERT_RATIO}x baseline")
    ax.set_ylabel("MAE of CO prediction (mg/m³)")
    ax.set_xticks(list(x), months, rotation=45)
    ax.set_title(f"CO model trained on {REFERENCE_MONTH}: error per month")
    ax.grid(alpha=0.3, axis="y")

    handles, labels = ax.get_legend_handles_labels()
    if timeline is not None:
        share = timeline.set_index("month").reindex(months)["drift_share"]
        ax2 = ax.twinx()
        ax2.plot(x, share.values, color="tab:orange", marker="o", label="Drift share")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Share of drifted columns")
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, loc="upper left", fontsize=9)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    from src.data import load_clean

    data = load_clean()
    model, baseline, performance = monitor_performance(data)

    timeline_path = REPORTS_DIR / "drift_timeline.csv"
    timeline = pd.read_csv(timeline_path) if timeline_path.exists() else None
    plot_performance(performance, baseline, REPORTS_DIR / "model_performance.png", timeline)

    print(f"\nBaseline on held-out April data: MAE {baseline['mae']:.2f}, "
          f"RMSE {baseline['rmse']:.2f}, R2 {baseline['r2']:.2f}")
    print()
    print(performance.round(2).to_string(index=False))
    print(f"\nAlerts in {int(performance['alert'].sum())} of {len(performance)} months")
    print("Saved model.joblib, model_performance.csv, model_performance.png "
          "and regression reports in reports/")