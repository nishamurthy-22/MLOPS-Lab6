"""Load, clean and validate the UCI Air Quality dataset.

The raw file has a few quirks:
- semicolon separated, with commas as decimal marks
- missing values are stored as -200
- two empty trailing columns, plus empty rows at the end of the file
- NMHC(GT) is about 90% missing, so it is dropped
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "AirQualityUCI.csv"
MISSING_VALUE = -200

SENSOR_COLUMNS = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
]
GROUND_TRUTH_COLUMNS = ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]
WEATHER_COLUMNS = ["T", "RH", "AH"]
DROPPED_COLUMNS = ["NMHC(GT)"]
NUMERIC_COLUMNS = SENSOR_COLUMNS + GROUND_TRUTH_COLUMNS + WEATHER_COLUMNS

MIN_ROWS = 100


class DataValidationError(ValueError):
    """Raised when the cleaned data does not meet expectations."""


def load_raw(path=DATA_PATH):
    """Read the raw CSV, dropping the empty trailing columns and rows."""
    df = pd.read_csv(path, sep=";", decimal=",")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.dropna(subset=["Date", "Time"])
    return df


def clean(df):
    """Replace -200 with NaN, drop NMHC(GT), and add timestamp and month columns."""
    df = df.copy()
    df = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        df[col] = df[col].replace(MISSING_VALUE, np.nan)

    df["timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S"
    )
    df = df.drop(columns=["Date", "Time"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["month"] = df["timestamp"].dt.to_period("M").astype(str)

    return df[["timestamp", "month"] + NUMERIC_COLUMNS]


def validate(df):
    """Check the cleaned data and raise DataValidationError listing every problem."""
    problems = []

    expected = ["timestamp", "month"] + NUMERIC_COLUMNS
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing columns: {missing_cols}")

    if len(df) < MIN_ROWS:
        problems.append(f"Only {len(df)} rows, expected at least {MIN_ROWS}")

    if df["timestamp"].duplicated().any():
        problems.append("Duplicate timestamps found")

    if not df["timestamp"].is_monotonic_increasing:
        problems.append("Timestamps are not sorted")

    if (df[NUMERIC_COLUMNS] == MISSING_VALUE).any().any():
        problems.append("-200 placeholders still present")

    rh = df["RH"].dropna()
    if ((rh < 0) | (rh > 100)).any():
        problems.append("RH outside 0-100%")

    t = df["T"].dropna()
    if ((t < -30) | (t > 50)).any():
        problems.append("Temperature outside -30 to 50 C")

    if (df[GROUND_TRUTH_COLUMNS + ["AH"]].dropna(how="all") < 0).any().any():
        problems.append("Negative concentration or absolute humidity values")

    if problems:
        raise DataValidationError("; ".join(problems))


def missing_rates(df):
    """Fraction of missing values per numeric column."""
    return df[NUMERIC_COLUMNS].isna().mean().sort_values(ascending=False)


def load_clean(path=DATA_PATH):
    """Load, clean and validate the dataset in one call."""
    df = clean(load_raw(path))
    validate(df)
    return df


if __name__ == "__main__":
    data = load_clean()
    print(f"Rows: {len(data)}")
    print(f"Range: {data['timestamp'].min()} to {data['timestamp'].max()}")
    print(f"Months: {data['month'].nunique()}")
    print("\nMissing rate per column:")
    print(missing_rates(data).round(3).to_string())