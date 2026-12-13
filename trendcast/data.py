"""Loading time-series data: column detection, frequency inference, gap filling and demo datasets."""
from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd

FREQ_NAMES = {"h": "Hourly", "D": "Daily", "W": "Weekly", "MS": "Monthly", "QS": "Quarterly", "YS": "Yearly"}
SEASON_LENGTH = {"h": 24, "D": 7, "W": 52, "MS": 12, "QS": 4, "YS": 1}


def read_file(raw: bytes, name: str) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python")


def parse_dates(col: pd.Series) -> pd.Series:
    """Parse dates, trying month-first and day-first and keeping whichever parses more values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pd.to_datetime(col, errors="coerce")
        b = pd.to_datetime(col, errors="coerce", dayfirst=True)
    return b if b.notna().sum() > a.notna().sum() else a


def guess_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Pick the most likely date column and value column."""
    date_col = None
    best = 0.0
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c, _first_numeric(df, exclude=c)
        if not pd.api.types.is_numeric_dtype(df[c]) or "date" in str(c).lower() or "time" in str(c).lower():
            parsed = parse_dates(df[c])
            ok = parsed.notna().mean()
            if ok > best and ok > 0.8:
                best, date_col = ok, c
    return date_col, _first_numeric(df, exclude=date_col)


def _first_numeric(df, exclude=None):
    nums = [c for c in df.select_dtypes("number").columns if c != exclude]
    return nums[0] if nums else None


def infer_freq(index: pd.DatetimeIndex) -> str:
    """Map the median spacing between timestamps to a pandas frequency alias."""
    if len(index) < 3:
        return "D"
    step = pd.Series(index).diff().median()
    hours = step / pd.Timedelta(hours=1)
    if hours <= 1.5:
        return "h"
    if hours <= 36:
        return "D"
    if hours <= 24 * 10:
        return "W"
    if hours <= 24 * 45:
        return "MS"
    if hours <= 24 * 120:
        return "QS"
    return "YS"


def prepare_series(df: pd.DataFrame, date_col: str, value_col: str, agg: str = "sum",
                   freq: str | None = None, fill: str = "interpolate") -> tuple[pd.Series, dict]:
    """Return a clean, regularly spaced series plus a dict describing what was done."""
    d = df[[date_col, value_col]].copy()
    d[date_col] = parse_dates(d[date_col])
    d[value_col] = pd.to_numeric(d[value_col].astype(str).str.replace(r"[,\s$%]", "", regex=True), errors="coerce")
    bad_dates = int(d[date_col].isna().sum())
    d = d.dropna(subset=[date_col]).sort_values(date_col)
    freq = freq or infer_freq(pd.DatetimeIndex(d[date_col]))
    if freq == "W":
        rule = "W-" + d[date_col].iloc[0].strftime("%a").upper()[:3] if len(d) else "W"
    else:
        rule = freq
    s = d.set_index(date_col)[value_col].resample(rule).agg(agg if agg != "sum" else lambda x: x.sum(min_count=1))
    gaps = int(s.isna().sum())
    if fill == "interpolate":
        s = s.interpolate(limit_direction="both")
    elif fill == "zero":
        s = s.fillna(0)
    else:
        s = s.ffill().bfill()
    s.name = value_col
    info = {"freq": freq, "freq_name": FREQ_NAMES.get(freq, freq), "season_length": SEASON_LENGTH.get(freq, 1),
            "points": len(s), "gaps_filled": gaps, "bad_dates": bad_dates,
            "start": s.index.min(), "end": s.index.max()}
    return s.astype(float), info


# ---------------------------------------------------------------- demo datasets
def demo_names() -> list[str]:
    return ["Airline passengers (monthly)", "Store sales (daily)", "Electricity demand (hourly)", "Website signups (weekly)"]


def demo(name: str) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    if name.startswith("Airline"):
        idx = pd.date_range("2012-01-01", periods=156, freq="MS")
        t = np.arange(len(idx))
        season = np.array([0.89, 0.88, 1.02, 0.98, 0.99, 1.12, 1.24, 1.23, 1.06, 0.92, 0.80, 0.90])
        level = 120 * np.exp(0.0105 * t)
        y = level * season[np.asarray(idx.month) - 1] * rng.normal(1, 0.025, len(t))
        return pd.DataFrame({"month": idx.strftime("%Y-%m"), "passengers_thousands": y.round(1)})
    if name.startswith("Store"):
        idx = pd.date_range("2024-01-01", "2026-09-30", freq="D")
        t = np.arange(len(idx))
        weekly = np.array([0.85, 0.82, 0.88, 0.95, 1.12, 1.35, 1.03])[np.asarray(idx.day_of_week)]
        yearly = 1 + 0.18 * np.sin(2 * np.pi * (np.asarray(idx.day_of_year) - 80) / 365.25)
        dec = np.where(idx.month == 12, 1 + 0.4 * (np.asarray(idx.day) / 31), 1)
        y = np.asarray((2200 + 1.1 * t) * weekly * yearly * dec * rng.normal(1, 0.06, len(t)), dtype=float)
        y[rng.choice(len(y), 6, replace=False)] *= rng.choice([0.25, 2.6], 6)  # anomalies
        df = pd.DataFrame({"date": idx.strftime("%d/%m/%Y"), "sales": y.round(0)})
        return df.drop(rng.choice(len(df), 12, replace=False))  # missing days
    if name.startswith("Electricity"):
        idx = pd.date_range("2026-03-01", periods=24 * 42, freq="h")
        h = np.asarray(idx.hour)
        daily = 1 + 0.35 * np.sin(2 * np.pi * (h - 9) / 24) + 0.15 * np.sin(4 * np.pi * (h - 18) / 24)
        weekend = np.where(np.asarray(idx.day_of_week) >= 5, 0.82, 1.0)
        y = 900 * daily * weekend + rng.normal(0, 25, len(idx)) + np.linspace(0, 60, len(idx))
        return pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M"), "load_mw": y.round(1)})
    idx = pd.date_range("2022-01-03", periods=200, freq="W-MON")
    t = np.arange(len(idx))
    trend = 400 + 3.2 * t - 0.004 * t ** 2
    y = trend * (1 + 0.12 * np.sin(2 * np.pi * t / 52)) + rng.normal(0, 18, len(t))
    y[120:] += 140  # a product launch: structural break
    return pd.DataFrame({"week": idx.strftime("%Y-%m-%d"), "signups": y.round(0)})
