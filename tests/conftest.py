"""Shared setup: small synthetic datasets in the same format as the real one.

The synthetic data runs from 10 March 2004 to 3 July 2004, so it has a partial
first month, the April reference, two full months to monitor, and a partial
last month, just like the real file. Values follow simple known rules, so the
tests know what the right answers are.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import NUMERIC_COLUMNS, SENSOR_COLUMNS, WEATHER_COLUMNS

START = "2004-03-10 18:00"
END = "2004-07-03 23:00"

RAW_COLUMNS = [
    "Date", "Time", "CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "C6H6(GT)",
    "PT08.S2(NMHC)", "NOx(GT)", "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)",
    "PT08.S5(O3)", "T", "RH", "AH",
]

MEANS = {
    "PT08.S1(CO)": (1000, 150), "PT08.S2(NMHC)": (900, 200),
    "PT08.S3(NOx)": (800, 150), "PT08.S4(NO2)": (1500, 250),
    "PT08.S5(O3)": (1000, 300), "T": (15, 5), "RH": (50, 10), "AH": (1.0, 0.3),
    "NOx(GT)": (150, 50), "NO2(GT)": (100, 30),
}


def make_frame(seed=0, shift_months=(), co_offset_months=(), start=START, end=END):
    """Cleaned-format data (timestamp, month, numeric columns).

    shift_months: months where sensors and weather move up by 2 standard deviations.
    co_offset_months: months where true CO is 3 higher than the sensors suggest,
    so a model trained on April gets worse there.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, end, freq="h")
    n = len(ts)
    month = ts.to_period("M").astype(str)

    df = pd.DataFrame({"timestamp": ts, "month": month})
    for col, (mean, std) in MEANS.items():
        df[col] = rng.normal(mean, std, n)

    shifted = np.isin(month, list(shift_months))
    for col in SENSOR_COLUMNS + WEATHER_COLUMNS:
        df.loc[shifted, col] += 2 * MEANS[col][1]

    df["CO(GT)"] = (df["PT08.S1(CO)"] - 600) / 250 + rng.normal(0, 0.15, n)
    df["C6H6(GT)"] = (df["PT08.S2(NMHC)"] - 400) / 50 + rng.normal(0, 0.5, n)
    df.loc[np.isin(month, list(co_offset_months)), "CO(GT)"] += 3

    df["RH"] = df["RH"].clip(5, 95)
    df["AH"] = df["AH"].clip(0.1, None)
    for col in ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]:
        df[col] = df[col].clip(0.1, None)

    # Some missing ground truth, and a few hours with the whole device down.
    df.loc[rng.random(n) < 0.1, "CO(GT)"] = np.nan
    down = rng.random(n) < 0.03
    df.loc[down, SENSOR_COLUMNS + WEATHER_COLUMNS + ["C6H6(GT)"]] = np.nan

    return df[["timestamp", "month"] + NUMERIC_COLUMNS]


def write_raw_csv(df, path):
    """Write data in the raw UCI format: ';' separator, ',' decimals, -200 for
    missing, an all-missing NMHC(GT) column, two empty trailing columns, and
    empty rows at the end."""
    lines = [";".join(RAW_COLUMNS) + ";;"]
    for row in df.itertuples(index=False):
        values = dict(zip(df.columns, row))
        cells = [values["timestamp"].strftime("%d/%m/%Y"),
                 values["timestamp"].strftime("%H.%M.%S")]
        for col in RAW_COLUMNS[2:]:
            v = values.get(col, np.nan)
            cells.append("-200" if pd.isna(v) else f"{v:.4f}".replace(".", ","))
        lines.append(";".join(cells) + ";;")
    lines += [";" * (len(RAW_COLUMNS) + 1)] * 3
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def clean_df():
    return make_frame()


@pytest.fixture
def raw_csv(tmp_path):
    return write_raw_csv(make_frame(), tmp_path / "AirQualityUCI.csv")