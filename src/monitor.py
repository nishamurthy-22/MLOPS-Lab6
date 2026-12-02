"""Data drift checks with Evidently 0.7.

For one current month, this module runs an Evidently drift report against the
reference month, saves it as HTML, turns the result into a short summary, and
applies a drift gate that fails when too many columns have drifted.

Drift method: Evidently picks the Kolmogorov-Smirnov test for numeric columns
when a dataset has fewer than 1,000 rows, as each month here does. On about 700
rows, K-S flags even tiny differences, so almost every column "drifts" every
month. Wasserstein distance (normed) measures how far a distribution moved
instead, which makes the monthly timeline much more informative.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src.data import NUMERIC_COLUMNS

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

NUM_METHOD = "wasserstein"
NUM_THRESHOLD = 0.3   # a column drifts when its normed Wasserstein distance is >= 0.1
DRIFT_SHARE = 0.5     # the dataset drifts when at least half the columns drift
GATE_MAX_SHARE = 0.5  # the gate fails above this share of drifted columns


class DriftGateError(RuntimeError):
    """Raised when the share of drifted columns is above the gate threshold."""


@dataclass
class DriftSummary:
    month: str
    total_columns: int
    drifted_columns: int
    drift_share: float
    dataset_drift: bool
    column_scores: dict = field(default_factory=dict)

    def drifted(self, threshold=NUM_THRESHOLD):
        """Names of the columns whose drift score reached the threshold."""
        return sorted(c for c, s in self.column_scores.items() if s >= threshold)


def to_dataset(df, columns=NUMERIC_COLUMNS):
    """Wrap a DataFrame as an Evidently Dataset with every column numeric."""
    definition = DataDefinition(numerical_columns=list(columns))
    return Dataset.from_pandas(df[list(columns)], data_definition=definition)


def run_drift_report(reference, current, num_threshold=NUM_THRESHOLD,
                     drift_share=DRIFT_SHARE):
    """Run the drift report. Returns Evidently's result object (a snapshot)."""
    report = Report([
        DataDriftPreset(
            num_method=NUM_METHOD,
            num_threshold=num_threshold,
            drift_share=drift_share,
        )
    ])
    return report.run(to_dataset(current), to_dataset(reference))


def summarize_drift(result, month, drift_share=DRIFT_SHARE):
    """Pull the drifted column count, share, and per-column scores out of a result."""
    metrics = result.dict()["metrics"]

    count_metric = next(
        m for m in metrics if m["metric_id"].startswith("DriftedColumnsCount")
    )
    drifted = int(count_metric["value"]["count"])
    share = float(count_metric["value"]["share"])

    # Column names contain brackets, e.g. "CO(GT)", so match each metric
    # against the known column names instead of splitting the string.
    prefix = "ValueDrift(column="
    scores = {}
    for m in metrics:
        metric_id = m["metric_id"]
        if not metric_id.startswith(prefix):
            continue
        rest = metric_id[len(prefix):]
        for column in NUMERIC_COLUMNS:
            if rest == column + ")" or rest.startswith(column + ","):
                scores[column] = float(m["value"])
                break

    total = len(scores) if scores else round(drifted / share) if share else 0

    return DriftSummary(
        month=month,
        total_columns=total,
        drifted_columns=drifted,
        drift_share=share,
        dataset_drift=share >= drift_share,
        column_scores=scores,
    )


def save_report(result, path):
    """Save the report as an HTML file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(path))
    return path


def check_drift_gate(summary, max_share=GATE_MAX_SHARE):
    """Raise DriftGateError if the share of drifted columns is above max_share."""
    if summary.drift_share > max_share:
        raise DriftGateError(
            f"{summary.month}: {summary.drifted_columns} of {summary.total_columns} "
            f"columns drifted (share {summary.drift_share:.2f}), "
            f"above the gate of {max_share:.2f}"
        )


def check_month(df, month, reports_dir=REPORTS_DIR):
    """Run, save, and summarize the drift report for one month."""
    from src.splits import reference_and_current

    reference, current = reference_and_current(df, month)
    result = run_drift_report(reference, current)
    save_report(result, Path(reports_dir) / f"drift_{month}.html")
    return summarize_drift(result, month)


def print_summary(summary):
    print(f"Month: {summary.month}")
    print(f"Drifted columns: {summary.drifted_columns} of {summary.total_columns} "
          f"(share {summary.drift_share:.2f})")
    print(f"Dataset drift: {'yes' if summary.dataset_drift else 'no'}")
    print("\nDrift score per column (normed Wasserstein):")
    for column, score in sorted(summary.column_scores.items(), key=lambda x: -x[1]):
        flag = "  drifted" if score >= NUM_THRESHOLD else ""
        print(f"  {column:<15} {score:.3f}{flag}")


if __name__ == "__main__":
    from src.data import load_clean
    from src.splits import monitoring_months

    data = load_clean()
    month = sys.argv[1] if len(sys.argv) > 1 else monitoring_months(data)[0]

    summary = check_month(data, month)
    print_summary(summary)
    print(f"\nReport saved to reports/drift_{month}.html")

    try:
        check_drift_gate(summary)
        print("\nDrift gate: PASSED")
    except DriftGateError as err:
        print(f"\nDrift gate: FAILED\n{err}")
        sys.exit(1)