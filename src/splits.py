"""Split the cleaned Air Quality data into a reference month and monthly batches.

April 2004 is the reference: it is the first full month in the data (March 2004
only starts on the 10th). Every later month is a "current" batch that gets
compared against the reference, the way new production data is checked against
the data a model was trained on.
"""

from src.data import NUMERIC_COLUMNS

REFERENCE_MONTH = "2004-04"
MIN_MONTH_ROWS = 400  # a full month has about 720 hourly rows


def month_counts(df):
    """Number of rows in each month."""
    return df.groupby("month").size()


def get_month(df, month):
    """Rows for one month, with only the monitored columns."""
    rows = df.loc[df["month"] == month, NUMERIC_COLUMNS].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"No data for month {month}")
    return rows


def monitoring_months(df, reference_month=REFERENCE_MONTH, min_rows=MIN_MONTH_ROWS):
    """Months after the reference that have enough rows to compare.

    Partial months (like April 2005, which has only a few days) are skipped,
    because drift tests on a handful of rows are not reliable.
    """
    counts = month_counts(df)
    if reference_month not in counts.index:
        raise ValueError(f"Reference month {reference_month} is not in the data")
    return [m for m, n in counts.items() if m > reference_month and n >= min_rows]


def reference_and_current(df, current_month, reference_month=REFERENCE_MONTH):
    """Reference rows and current rows for one comparison."""
    return get_month(df, reference_month), get_month(df, current_month)


def monthly_batches(df, reference_month=REFERENCE_MONTH, min_rows=MIN_MONTH_ROWS):
    """Reference rows plus a {month: rows} dict of every month to monitor."""
    reference = get_month(df, reference_month)
    batches = {m: get_month(df, m) for m in monitoring_months(df, reference_month, min_rows)}
    return reference, batches


if __name__ == "__main__":
    from src.data import load_clean

    data = load_clean()
    counts = month_counts(data)
    reference, batches = monthly_batches(data)

    print(f"Reference month: {REFERENCE_MONTH} ({len(reference)} rows)\n")
    print("Rows per month:")
    for month, n in counts.items():
        if month == REFERENCE_MONTH:
            status = "reference"
        elif month in batches:
            status = "monitored"
        else:
            status = "skipped"
        print(f"  {month}  {n:>4}  {status}")
    print(f"\nMonths to monitor: {len(batches)}")