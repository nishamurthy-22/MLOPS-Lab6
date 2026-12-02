import pandas as pd
import pytest

from src.data import (
    DATA_PATH,
    NUMERIC_COLUMNS,
    SENSOR_COLUMNS,
    DataValidationError,
    clean,
    load_clean,
    load_raw,
    missing_rates,
    validate,
)


def test_load_raw_drops_empty_columns_and_rows(raw_csv):
    raw = load_raw(raw_csv)
    assert not any(c.startswith("Unnamed") for c in raw.columns)
    assert raw["Date"].notna().all()


def test_clean_replaces_minus_200_and_drops_nmhc(raw_csv):
    df = clean(load_raw(raw_csv))
    assert "NMHC(GT)" not in df.columns
    assert not (df[NUMERIC_COLUMNS] == -200).any().any()
    assert df["CO(GT)"].isna().any()  # the -200s became missing values


def test_clean_builds_sorted_timestamp_and_month(raw_csv):
    df = clean(load_raw(raw_csv))
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2004-03-10 18:00")
    assert df["month"].iloc[0] == "2004-03"


def test_clean_data_passes_validation(raw_csv):
    validate(load_clean(raw_csv))


def test_validation_lists_every_problem(clean_df):
    bad = clean_df.copy()
    bad.loc[0, "RH"] = 150
    bad.loc[1, "timestamp"] = bad.loc[0, "timestamp"]
    with pytest.raises(DataValidationError) as err:
        validate(bad)
    message = str(err.value)
    assert "RH outside" in message
    assert "Duplicate timestamps" in message


def test_validation_fails_on_missing_columns(clean_df):
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate(clean_df.drop(columns=["T"]))


def test_validation_catches_leftover_placeholders(clean_df):
    bad = clean_df.copy()
    bad.loc[5, "NO2(GT)"] = -200
    with pytest.raises(DataValidationError, match="-200"):
        validate(bad)


def test_missing_rates_are_fractions(clean_df):
    rates = missing_rates(clean_df)
    assert set(rates.index) == set(NUMERIC_COLUMNS)
    assert ((rates >= 0) & (rates <= 1)).all()


@pytest.mark.skipif(not DATA_PATH.exists(), reason="real dataset not present")
def test_real_dataset_loads_and_validates():
    df = load_clean()
    assert len(df) == 9357
    assert df["month"].nunique() == 14
    # About 4% of hours have every sensor reading missing (the device was down).
    device_down = df[SENSOR_COLUMNS].isna().all(axis=1).mean()
    assert 0.02 < device_down < 0.06