from src.model import (
    TARGET,
    model_rows,
    monitor_performance,
    plot_performance,
    time_split,
)
from tests.conftest import make_frame


def test_model_rows_have_no_missing_values(clean_df):
    rows = model_rows(clean_df, "2004-04")
    assert not rows.isna().any().any()
    assert len(rows) < 720  # rows with missing CO or sensors were dropped


def test_time_split_holds_out_the_latest_rows(clean_df):
    rows = model_rows(clean_df, "2004-04")
    train, holdout = time_split(rows)
    assert train["timestamp"].max() < holdout["timestamp"].min()
    assert abs(len(holdout) / len(rows) - 0.2) < 0.01


def test_model_learns_and_no_alert_without_change(tmp_path):
    _, baseline, performance = monitor_performance(make_frame(), tmp_path, save_html=False)
    assert baseline["r2"] > 0.8
    assert not performance["alert"].any()
    assert (tmp_path / "model.joblib").exists()


def test_alert_when_relationship_changes(tmp_path):
    df = make_frame(co_offset_months=["2004-06"])
    _, _, performance = monitor_performance(df, tmp_path, save_html=False)
    alerts = performance.set_index("month")["alert"]
    assert not alerts["2004-05"]
    assert alerts["2004-06"]


def test_plot_performance_writes_png(tmp_path):
    df = make_frame(co_offset_months=["2004-06"])
    _, baseline, performance = monitor_performance(df, tmp_path, save_html=False)
    path = plot_performance(performance, baseline, tmp_path / "perf.png")
    assert path.exists()
    assert TARGET in df.columns