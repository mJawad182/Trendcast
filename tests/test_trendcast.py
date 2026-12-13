"""Tests for the TrendCast engine. Run:  python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trendcast import analysis, backtest, data, export, models, narrator  # noqa: E402


def _airline():
    df = data.demo("Airline passengers (monthly)")
    dc, vc = data.guess_columns(df)
    return data.prepare_series(df, dc, vc)


def test_column_detection_and_frequency():
    for name, freq in zip(data.demo_names(), ["MS", "D", "h", "W"]):
        df = data.demo(name)
        dc, vc = data.guess_columns(df)
        s, info = data.prepare_series(df, dc, vc)
        assert info["freq"] == freq, name
        assert s.isna().sum() == 0
    s, info = data.prepare_series(data.demo("Store sales (daily)"), "date", "sales")
    assert info["gaps_filled"] == 12  # the 12 removed days are detected and filled


def test_analysis_finds_structure():
    s, info = _airline()
    dec = analysis.decompose(s, 12)
    st = analysis.strengths(dec)
    assert st["trend_strength"] > 0.9 and st["seasonal_strength"] > 0.8
    assert not analysis.stationarity(s)["stationary"]
    peaks = narrator.seasonal_peaks(dec, "MS")
    assert peaks[0] in ("July", "August")


def test_change_point_on_step():
    s = pd.Series(np.r_[np.zeros(60), np.ones(60) * 10] + np.random.default_rng(0).normal(0, 0.5, 120),
                  index=pd.date_range("2020-01-01", periods=120, freq="D"))
    cps = analysis.change_points(s, max_points=1)
    assert abs((cps[0] - s.index[60]).days) <= 2


def test_models_beat_baseline_and_intervals_are_valid():
    s, info = _airline()
    bt = backtest.backtest(s, ["Seasonal naive", "Holt-Winters (ETS)", "Gradient Boosting (ML)", "Drift"], 12, 12, 2)
    board = bt["leaderboard"]
    assert board.iloc[0]["model"] != "Seasonal naive"
    assert board.iloc[0]["MASE"] < 1
    fc = backtest.final_forecast(s, board.iloc[0]["model"], 12, 12, bt["top3"], bt["errors"])
    assert len(fc) == 12 and (fc["lower_95"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["upper_95"]).all()
    assert fc.index[0] > s.index[-1]


def test_every_model_runs():
    s, _ = _airline()
    for name, fn in models.MODELS.items():
        f = fn(s.iloc[:-6], 6, 12)
        assert len(f.mean) == 6 and np.isfinite(f.mean).all(), name


def test_story_scenario_and_export():
    s, info = _airline()
    dec = analysis.decompose(s, 12)
    fc = backtest.final_forecast(s, "Holt-Winters (ETS)", 12, 12)
    f = narrator.facts(s, info, dec, analysis.strengths(dec), analysis.stationarity(s),
                       analysis.detect_anomalies(dec), [], None, fc, "Holt-Winters (ETS)")
    text = " ".join(narrator.story(f))
    assert "rising trend" in text and "seasonality" in text
    sc = narrator.scenario(fc, 0, 50, 0, 2)
    assert np.isclose(sc["forecast"].iloc[0], fc["forecast"].iloc[0] * 1.5)
    assert export.to_excel(s, fc, None, narrator.story(f), f)[:2] == b"PK"
