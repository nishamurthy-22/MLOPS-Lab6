import numpy as np
import pandas as pd

from src.data import SENSOR_COLUMNS
from src.timeline import group_drift_shares, quality_stats, run
from tests.conftest import make_frame


def test_group_drift_shares():
    scores = {c: 0.0 for c in SENSOR_COLUMNS}
    scores["PT08.S1(CO)"] = 0.5
    scores.update({"T": 1.0, "RH": 1.0, "AH": 0.1})
    shares = group_drift_shares(scores)
    assert shares["sensors_drift_share"] == 0.2
    assert np.isclose(shares["weather_drift_share"], 2 / 3)
    assert shares["ground_truth_drift_share"] == 0.0  # not scored, so 0


def test_quality_stats_counts_device_down_hours(clean_df):
    rows = clean_df.head(10).copy()
    rows[SENSOR_COLUMNS] = 1.0
    rows.loc[rows.index[:3], SENSOR_COLUMNS] = np.nan
    stats = quality_stats(rows)
    assert stats["device_down_rate"] == 0.3
    assert 0 < stats["missing_rate"] < 1


def test_timeline_run_writes_outputs(tmp_path):
    df = make_frame(shift_months=["2004-06"])
    timeline, scores = run(df, tmp_path, save_html=False)

    assert list(timeline["month"]) == ["2004-05", "2004-06"]
    assert timeline.set_index("month").loc["2004-05", "gate_passed"]
    assert not timeline.set_index("month").loc["2004-06", "gate_passed"]
    assert scores.shape == (12, 2)
    for name in ["drift_timeline.csv", "drift_scores.csv", "drift_timeline.png"]:
        assert (tmp_path / name).exists()
    assert len(pd.read_csv(tmp_path / "drift_timeline.csv")) == 2