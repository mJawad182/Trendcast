"""Forecasting models behind one interface.

Every model is a function  f(train: pd.Series, h: int, m: int) -> Forecast
where h is the horizon and m the season length. Forecasts carry 95% intervals.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

Z95 = 1.96


@dataclass
class Forecast:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    note: str = ""


def _future_index(train: pd.Series, h: int) -> pd.DatetimeIndex:
    freq = train.index.freq or pd.infer_freq(train.index)
    return pd.date_range(train.index[-1], periods=h + 1, freq=freq)[1:]


def _band(mean, sigma, h, growth="sqrt"):
    steps = np.arange(1, h + 1)
    scale = np.sqrt(steps) if growth == "sqrt" else np.ones(h)
    w = Z95 * sigma * scale
    return Forecast(np.asarray(mean, float), mean - w, mean + w)


# ---------------------------------------------------------------- baselines
def naive(train, h, m):
    resid = train.diff().dropna()
    return _band(np.repeat(train.iloc[-1], h), resid.std(), h)


def seasonal_naive(train, h, m):
    if m < 2 or len(train) < m:
        return naive(train, h, m)
    last = train.iloc[-m:].values
    mean = np.array([last[i % m] for i in range(h)])
    resid = (train - train.shift(m)).dropna()
    seasons = np.floor(np.arange(h) / m) + 1
    w = Z95 * resid.std() * np.sqrt(seasons)
    return Forecast(mean, mean - w, mean + w)


def drift(train, h, m):
    n = len(train)
    slope = (train.iloc[-1] - train.iloc[0]) / max(n - 1, 1)
    mean = train.iloc[-1] + slope * np.arange(1, h + 1)
    resid = (train.diff() - slope).dropna()
    return _band(mean, resid.std(), h)


def moving_average(train, h, m):
    w = max(3, m if m > 1 else 6)
    level = train.iloc[-w:].mean()
    resid = (train - train.rolling(w).mean().shift(1)).dropna()
    return _band(np.repeat(level, h), resid.std(), h)


# ---------------------------------------------------------------- statistical
def holt_winters(train, h, m):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    seasonal = m > 1 and len(train) >= 2 * m + 2
    mult = seasonal and (train > 0).all() and _variance_grows(train, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(train, trend="add", damped_trend=True,
                                     seasonal=("mul" if mult else "add") if seasonal else None,
                                     seasonal_periods=m if seasonal else None,
                                     initialization_method="estimated").fit(optimized=True)
    mean = np.asarray(model.forecast(h))
    sigma = np.std(model.resid)
    f = _band(mean, sigma, h)
    f.note = f"trend=damped additive, seasonality={'multiplicative' if mult else 'additive' if seasonal else 'none'}"
    return f


def _variance_grows(s, m):
    k = len(s) // m
    if k < 3:
        return False
    first = s.iloc[:m * (k // 2)].std() / max(s.iloc[:m * (k // 2)].mean(), 1e-9)
    amp_first = s.iloc[:m].max() - s.iloc[:m].min()
    amp_last = s.iloc[-m:].max() - s.iloc[-m:].min()
    return amp_last > 1.5 * amp_first and first > 0


def auto_arima(train, h, m):
    """Small AIC grid search over (S)ARIMA orders."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    seasonal = 1 < m <= 24 and len(train) >= 3 * m
    # fitting cost grows with length, so recent history is enough to pick and fit the orders
    cap = max(8 * m, 240) if seasonal else 400
    train = train.iloc[-cap:]
    best = None
    grid = list(itertools.product([0, 1, 2], [1], [0, 1]))
    sgrid = ([(0, 1, 1), (1, 1, 0)] if m <= 12 else [(0, 1, 1)]) if seasonal else [(0, 0, 0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in grid:
            for so in sgrid:
                try:
                    res = SARIMAX(train, order=order, seasonal_order=(*so, m) if seasonal else (0, 0, 0, 0),
                                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=40)
                except Exception:  # noqa: BLE001
                    continue
                if best is None or res.aic < best[0]:
                    best = (res.aic, order, so, res)
    if best is None:
        return drift(train, h, m)
    _, order, so, res = best
    fc = res.get_forecast(h)
    ci = np.asarray(fc.conf_int(alpha=0.05))
    f = Forecast(np.asarray(fc.predicted_mean), ci[:, 0], ci[:, 1])
    f.note = f"SARIMA{order}x{so + (m,)}" if seasonal else f"ARIMA{order}"
    return f


# ---------------------------------------------------------------- machine learning
def _features(values: list[float], t: int, m: int, index: pd.DatetimeIndex | None, lags: list[int]):
    row = [values[t - l] for l in lags]
    window = values[max(0, t - max(m, 3)):t]
    row += [np.mean(window), np.std(window), t]
    if index is not None:
        ts = index[t]
        row += [ts.month, ts.day_of_week, ts.hour]
    return row


def gradient_boosting(train, h, m):
    """Gradient-boosted trees on lag + calendar features, forecasting recursively."""
    lags = sorted({1, 2, 3, *( [m, 2 * m] if m > 1 else [])})
    lags = [l for l in lags if l < len(train) // 2] or [1]
    vals = list(train.values)
    full_index = train.index.append(_future_index(train, h))
    start = max(lags)
    X = [_features(vals, t, m, full_index, lags) for t in range(start, len(vals))]
    y = vals[start:]
    model = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=0)
    # detrend with a linear fit so the trees can extrapolate trends
    tt = np.arange(len(vals))
    coef = np.polyfit(tt, vals, 1)
    base = np.polyval(coef, tt)
    vals_d = list(np.array(vals) - base)
    Xd = [_features(vals_d, t, m, full_index, lags) for t in range(start, len(vals_d))]
    model.fit(Xd, vals_d[start:])
    resid = np.array(vals_d[start:]) - model.predict(Xd)
    hist = vals_d.copy()
    out = []
    for k in range(h):
        t = len(hist)
        p = model.predict([_features(hist + [0.0], t, m, full_index, lags)])[0]
        hist.append(p)
        out.append(p + np.polyval(coef, t))
    # in-sample residuals of boosted trees are optimistic, so never claim more certainty than a seasonal baseline
    base_err = (train - train.shift(m if m > 1 else 1)).dropna().std()
    f = _band(np.array(out), max(resid.std() * 1.3, 0.7 * base_err), h)
    f.note = f"lags {lags} + rolling stats + calendar features"
    del X, y
    return f


MODELS = {
    "Naive": naive,
    "Seasonal naive": seasonal_naive,
    "Drift": drift,
    "Moving average": moving_average,
    "Holt-Winters (ETS)": holt_winters,
    "Auto ARIMA": auto_arima,
    "Gradient Boosting (ML)": gradient_boosting,
}
DEFAULT_MODELS = ["Seasonal naive", "Drift", "Holt-Winters (ETS)", "Auto ARIMA", "Gradient Boosting (ML)"]
