"""Exploratory time-series analysis: decomposition, stationarity tests, autocorrelation,
seasonality/trend strength, anomalies and change points."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def decompose(s: pd.Series, period: int) -> pd.DataFrame:
    """STL decomposition (robust). Falls back to a rolling-mean trend if the series is too short."""
    if period >= 2 and len(s) >= 2 * period + 1:
        res = STL(s, period=period, robust=True).fit()
        return pd.DataFrame({"observed": s, "trend": res.trend, "seasonal": res.seasonal, "residual": res.resid})
    trend = s.rolling(max(3, len(s) // 10), center=True, min_periods=1).mean()
    return pd.DataFrame({"observed": s, "trend": trend, "seasonal": 0.0, "residual": s - trend})


def strengths(dec: pd.DataFrame) -> dict:
    """Hyndman's strength of trend and seasonality (0 = none, 1 = very strong)."""
    r = dec["residual"].var()
    ft = max(0.0, 1 - r / max((dec["trend"] + dec["residual"]).var(), 1e-12))
    fs = max(0.0, 1 - r / max((dec["seasonal"] + dec["residual"]).var(), 1e-12)) if dec["seasonal"].abs().sum() else 0.0
    return {"trend_strength": round(ft, 3), "seasonal_strength": round(fs, 3)}


def stationarity(s: pd.Series) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(s.dropna(), autolag="AIC")
        out["adf_stat"], out["adf_p"] = round(adf[0], 3), round(adf[1], 4)
        try:
            k = kpss(s.dropna(), regression="c", nlags="auto")
            out["kpss_stat"], out["kpss_p"] = round(k[0], 3), round(k[1], 4)
        except Exception:  # noqa: BLE001
            out["kpss_stat"], out["kpss_p"] = np.nan, np.nan
    adf_ok = out["adf_p"] < 0.05
    kpss_ok = not (out["kpss_p"] < 0.05) if not np.isnan(out["kpss_p"]) else adf_ok
    if adf_ok and kpss_ok:
        out["verdict"] = "Stationary: mean and variance look stable over time."
    elif not adf_ok and not kpss_ok:
        out["verdict"] = "Non-stationary: the series has a trend or drifting level. Differencing is recommended."
    else:
        out["verdict"] = "Mixed evidence: the tests disagree, so the series may be trend-stationary."
    out["stationary"] = adf_ok and kpss_ok
    return out


def autocorr(s: pd.Series, lags: int) -> pd.DataFrame:
    lags = max(2, min(lags, len(s) // 2 - 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = acf(s, nlags=lags, fft=True)
        p = pacf(s, nlags=lags, method="ywm")
    return pd.DataFrame({"lag": range(lags + 1), "acf": a, "pacf": p, "bound": 1.96 / np.sqrt(len(s))})


def detect_anomalies(dec: pd.DataFrame, z: float = 3.5) -> pd.DataFrame:
    """Flag points whose STL residual is more than z robust standard deviations from zero."""
    r = dec["residual"]
    # robust scale, but not tighter than most of the ordinary spread (avoids flagging normal noise)
    mad = max((r - r.median()).abs().median() * 1.4826, 0.8 * r.std()) or 1.0
    score = (r - r.median()) / mad
    out = dec[["observed"]].copy()
    out["score"] = score
    out["anomaly"] = score.abs() > z
    return out


def change_points(s: pd.Series, max_points: int = 3, min_size: int | None = None) -> list[pd.Timestamp]:
    """Binary segmentation on the mean: repeatedly split where the reduction in squared error is largest."""
    y = s.values.astype(float)
    n = len(y)
    min_size = min_size or max(5, n // 15)
    segs = [(0, n)]
    found = []
    total_var = y.var() * n or 1.0
    for _ in range(max_points):
        best = None
        for a, b in segs:
            if b - a < 2 * min_size:
                continue
            seg = y[a:b]
            cs = np.cumsum(seg)
            cs2 = np.cumsum(seg ** 2)
            tot = cs2[-1] - cs[-1] ** 2 / len(seg)
            for k in range(min_size, len(seg) - min_size):
                left = cs2[k - 1] - cs[k - 1] ** 2 / k
                right = (cs2[-1] - cs2[k - 1]) - (cs[-1] - cs[k - 1]) ** 2 / (len(seg) - k)
                gain = tot - left - right
                if best is None or gain > best[0]:
                    best = (gain, a, b, a + k)
        if best is None or best[0] / total_var < 0.05:
            break
        _, a, b, k = best
        found.append(k)
        segs.remove((a, b))
        segs += [(a, k), (k, b)]
    return [s.index[k] for k in sorted(found)]


def summary_stats(s: pd.Series, period: int) -> dict:
    yoy = None
    if period > 1 and len(s) > 2 * period:
        last, prev = s.iloc[-period:].sum(), s.iloc[-2 * period:-period].sum()
        yoy = (last / prev - 1) * 100 if prev else None
    return {"mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max(),
            "cv_%": 100 * s.std() / abs(s.mean()) if s.mean() else np.nan,
            "last_vs_previous_cycle_%": yoy}
