"""Monthly monitoring timeline."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from evidently import Report  # noqa: E402
from evidently.presets import DataSummaryPreset  # noqa: E402

from src.data import (  # noqa: E402
    GROUND_TRUTH_COLUMNS,
    NUMERIC_COLUMNS,
    SENSOR_COLUMNS,
    WEATHER_COLUMNS,
)
from src.monitor import (  # noqa: E402
    GATE_MAX_SHARE,
    NUM_THRESHOLD,
    REPORTS_DIR,
    run_drift_report,
    save_report,
    summarize_drift,
    to_dataset,
)
from src.splits import REFERENCE_MONTH, monthly_batches  # noqa: E402

COLUMN_GROUPS = {
    "sensors": SENSOR_COLUMNS,
    "ground_truth": GROUND_TRUTH_COLUMNS,
    "weather": WEATHER_COLUMNS,
}


def group_drift_shares(column_scores, threshold=NUM_THRESHOLD):
    """Share of drifted columns within each column group."""
    shares = {}
    for group, columns in COLUMN_GROUPS.items():
        scored = [c for c in columns if c in column_scores]
        drifted = [c for c in scored if column_scores[c] >= threshold]
        shares[f"{group}_drift_share"] = len(drifted) / len(scored) if scored else 0.0
    return shares


def quality_stats(rows):
    """Missing-value rate and share of hours with every sensor reading missing."""
    return {
        "missing_rate": float(rows[NUMERIC_COLUMNS].isna().mean().mean()),
        "device_down_rate": float(rows[SENSOR_COLUMNS].isna().all(axis=1).mean()),
    }


def run_quality_report(reference, current):
    """Evidently data summary report (missing values, ranges, distributions)."""
    report = Report([DataSummaryPreset()])
    return report.run(to_dataset(current), to_dataset(reference))


def build_timeline(df, reports_dir=REPORTS_DIR, save_html=True):
    """Run drift and quality checks for every month.

    Returns (timeline, scores): one row per month, and the drift score of every
    column per month.
    """
    reports_dir = Path(reports_dir)
    reference, batches = monthly_batches(df)

    rows, scores = [], {}
    for month, current in batches.items():
        result = run_drift_report(reference, current)
        summary = summarize_drift(result, month)

        if save_html:
            save_report(result, reports_dir / f"drift_{month}.html")
            save_report(run_quality_report(reference, current),
                        reports_dir / f"quality_{month}.html")

        rows.append({
            "month": month,
            "rows": len(current),
            "drifted_columns": summary.drifted_columns,
            "drift_share": summary.drift_share,
            **group_drift_shares(summary.column_scores),
            "gate_passed": summary.drift_share <= GATE_MAX_SHARE,
            "drifted": ", ".join(summary.drifted()),
            **quality_stats(current),
        })
        scores[month] = summary.column_scores
        print(f"{month}: share {summary.drift_share:.2f}, "
              f"gate {'passed' if rows[-1]['gate_passed'] else 'FAILED'}")

    timeline = pd.DataFrame(rows)
    score_table = pd.DataFrame(scores).reindex(NUMERIC_COLUMNS)
    return timeline, score_table


def plot_timeline(timeline, scores, path):
    """Three panels: drift share by group, drift score heatmap, missing data."""
    months = timeline["month"].tolist()
    x = range(len(months))

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(11, 12), gridspec_kw={"height_ratios": [1.2, 1.4, 0.8]}
    )

    ax1.plot(x, timeline["drift_share"], marker="o", linewidth=2.5, label="All columns")
    for group in COLUMN_GROUPS:
        ax1.plot(x, timeline[f"{group}_drift_share"], marker=".", linestyle="--",
                 label=group.replace("_", " ").capitalize())
    ax1.axhline(GATE_MAX_SHARE, color="red", linestyle=":", label="Gate")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Share of drifted columns")
    ax1.set_title(f"Drift against the {REFERENCE_MONTH} reference "
                  f"(normed Wasserstein >= {NUM_THRESHOLD})")
    ax1.set_xticks(list(x), months, rotation=45)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    ax1.grid(alpha=0.3)

    im = ax2.imshow(scores.values, aspect="auto", cmap="Reds", vmin=0,
                    vmax=max(1.0, float(scores.values.max())))
    ax2.set_yticks(range(len(scores.index)), scores.index)
    ax2.set_xticks(range(len(scores.columns)), scores.columns, rotation=45)
    for i in range(scores.shape[0]):
        for j in range(scores.shape[1]):
            value = scores.values[i, j]
            ax2.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if value > 1 else "black")
    ax2.set_title("Drift score per column (cells at or above "
                  f"{NUM_THRESHOLD} count as drifted)")
    fig.colorbar(im, ax=ax2, fraction=0.025)

    ax3.bar(x, timeline["missing_rate"], label="Missing values (all columns)")
    ax3.plot(x, timeline["device_down_rate"], color="black", marker="o",
             label="Hours with every sensor missing")
    ax3.set_ylabel("Share")
    ax3.set_title("Data quality")
    ax3.set_xticks(list(x), months, rotation=45)
    ax3.legend(loc="upper left", fontsize=9)
    ax3.grid(alpha=0.3)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(df, reports_dir=REPORTS_DIR, save_html=True):
    """Build the timeline and save the CSVs and the plot."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    timeline, scores = build_timeline(df, reports_dir, save_html)
    timeline.to_csv(reports_dir / "drift_timeline.csv", index=False)
    scores.to_csv(reports_dir / "drift_scores.csv")
    plot_timeline(timeline, scores, reports_dir / "drift_timeline.png")
    return timeline, scores


if __name__ == "__main__":
    from src.data import load_clean

    timeline, _ = run(load_clean())
    columns = ["month", "drift_share", "sensors_drift_share", "ground_truth_drift_share",
               "weather_drift_share", "gate_passed", "missing_rate", "device_down_rate"]
    print()
    print(timeline[columns].round(2).to_string(index=False))
    failed = (~timeline["gate_passed"]).sum()
    print(f"\nGate failed in {failed} of {len(timeline)} months")
    print("Saved drift_timeline.csv, drift_scores.csv, drift_timeline.png "
          "and HTML reports in reports/")