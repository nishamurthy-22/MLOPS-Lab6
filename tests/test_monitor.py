import pytest

from src.data import NUMERIC_COLUMNS
from src.monitor import (
    DriftGateError,
    DriftSummary,
    check_drift_gate,
    run_drift_report,
    save_report,
    summarize_drift,
)
from src.splits import reference_and_current
from tests.conftest import make_frame


def test_no_drift_when_month_matches_reference(clean_df):
    reference, current = reference_and_current(clean_df, "2004-05")
    summary = summarize_drift(run_drift_report(reference, current), "2004-05")
    assert summary.drift_share < 0.5
    check_drift_gate(summary)  # does not raise


def test_drift_detected_and_gate_fails_when_month_shifts():
    df = make_frame(shift_months=["2004-06"])
    reference, current = reference_and_current(df, "2004-06")
    summary = summarize_drift(run_drift_report(reference, current), "2004-06")
    # Sensors and weather (8 of 12 columns) were shifted by 2 standard deviations.
    assert summary.drifted_columns >= 8
    assert summary.dataset_drift
    with pytest.raises(DriftGateError, match="2004-06"):
        check_drift_gate(summary)


def test_every_column_is_scored_including_names_with_brackets(clean_df):
    reference, current = reference_and_current(clean_df, "2004-05")
    summary = summarize_drift(run_drift_report(reference, current), "2004-05")
    assert set(summary.column_scores) == set(NUMERIC_COLUMNS)
    assert summary.total_columns == len(NUMERIC_COLUMNS)


def test_save_report_writes_html(clean_df, tmp_path):
    reference, current = reference_and_current(clean_df, "2004-05")
    path = save_report(run_drift_report(reference, current), tmp_path / "r" / "drift.html")
    assert path.exists()
    assert path.stat().st_size > 1000


@pytest.mark.parametrize("share, passes", [(0.25, True), (0.5, True), (0.51, False)])
def test_gate_threshold(share, passes):
    summary = DriftSummary("2004-05", 12, round(share * 12), share, share >= 0.5)
    if passes:
        check_drift_gate(summary)
    else:
        with pytest.raises(DriftGateError):
            check_drift_gate(summary)


def test_drifted_lists_columns_at_or_above_threshold():
    summary = DriftSummary("m", 3, 2, 0.67, True,
                           {"T": 0.3, "RH": 0.9, "AH": 0.29})
    assert summary.drifted() == ["RH", "T"]