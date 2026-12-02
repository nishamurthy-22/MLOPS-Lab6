import pytest

from src.data import NUMERIC_COLUMNS
from src.splits import (
    REFERENCE_MONTH,
    get_month,
    monitoring_months,
    monthly_batches,
)


def test_monitoring_skips_earlier_and_partial_months(clean_df):
    # March is before the reference, July 2004 has only 3 days.
    assert monitoring_months(clean_df) == ["2004-05", "2004-06"]


def test_missing_reference_month_fails(clean_df):
    with pytest.raises(ValueError, match="Reference month"):
        monitoring_months(clean_df, reference_month="2003-01")


def test_get_month_returns_only_monitored_columns(clean_df):
    rows = get_month(clean_df, REFERENCE_MONTH)
    assert list(rows.columns) == NUMERIC_COLUMNS
    assert len(rows) == 720


def test_get_month_fails_for_empty_month(clean_df):
    with pytest.raises(ValueError, match="No data"):
        get_month(clean_df, "2010-01")


def test_monthly_batches(clean_df):
    reference, batches = monthly_batches(clean_df)
    assert len(reference) == 720
    assert list(batches) == ["2004-05", "2004-06"]