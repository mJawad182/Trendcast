# TrendCast: AI Time-Series Forecasting Studio
**Term Project, Option 2: AI-Based Data Science Tool**
**Student:** Muhammad Jawad · **Roll No.:** MSCS26018

## 1. Problem
Almost every organisation needs forecasts: sales for inventory, demand for staffing, load for capacity planning. Spreadsheet trend lines ignore seasonality and give no sense of uncertainty. Proper forecasting tools need expertise in statistics and code. TrendCast puts a complete forecasting workflow behind a simple interface: decomposition, stationarity testing, model comparison on unseen data, calibrated uncertainty and a written explanation.

## 2. Objectives
1. Accept messy real-world files: unknown column names, day-first dates, duplicate timestamps, missing periods.
2. Explain the structure of the series (trend, seasonality, anomalies, level shifts).
3. Choose a model by **out-of-sample** accuracy, never by how well it fits the history.
4. Give intervals that are honest about uncertainty.
5. Translate results into plain language and support what-if planning.

## 3. Design
The engine (`trendcast/`) is separate from the user interface (`views/`). Every algorithm is a plain function on a pandas Series, so it can be unit-tested and reused. Streamlit session state carries the series, the backtest and the forecast across the five pages.

## 4. Methods
**Data preparation.** Dates are parsed both month-first and day-first, and the version that parses more values is kept. The frequency comes from the median spacing between timestamps. Data is resampled to a regular grid, duplicates are aggregated (sum/mean/last), and gaps are interpolated.

**Exploration.**
- *Robust STL* decomposition with the season length implied by the frequency (24, 7, 52, 12 or 4).
- *Strength of trend and seasonality* (Hyndman): F = max(0, 1 − Var(R)/Var(T+R)).
- *ADF and KPSS* tests, combined into one verdict (stationary / non-stationary / trend-stationary).
- *Anomalies:* STL residuals scaled by a robust spread estimate (MAD, floored at 0.8σ), flagged when |z| > 3.5.
- *Change points:* binary segmentation that maximises the reduction in squared error, stopping when the gain is below 5% of total variance.

**Models.** All seven share one interface, `f(train, h, m) → mean, lower, upper`:
- *baselines:* naive, seasonal naive, drift, moving average;
- *Holt-Winters:* damped additive trend, with additive or multiplicative seasonality chosen from how the seasonal amplitude grows;
- *Auto (S)ARIMA:* AIC search over (p,1,q)×(P,1,Q)ₘ on recent history, for speed;
- *Gradient Boosting:* trees on lags, rolling statistics and calendar features, trained on a linearly detrended series so it can extrapolate trends, forecasting recursively.

**Evaluation.** *Rolling-origin backtesting* with k folds: train up to each cut-off, forecast the next h points, then average MAE, RMSE, MAPE, sMAPE, **MASE** (scaled by the in-sample seasonal-naive error) and interval coverage. The **ensemble** averages the top three models fold by fold, so its score is comparable with the others.

**Calibrated intervals.** In-sample residuals underestimate future error, especially for tree models. For the final forecast, each step's interval half-width is widened to at least 1.1× the largest absolute error the model made at that horizon in backtesting. This is a simple split-conformal idea, and widths never shrink with the horizon.

**Explanation.** The `facts()` function collects computed numbers: trend change %, seasonal peak and trough, anomaly count, change points, best model, improvement over the baseline, forecast change and interval width. A template generator writes the findings offline. If a key is given, an LLM rewrites them into a briefing and answers questions, using only those facts, which prevents invented numbers.

## 5. Results on the demo data
| Dataset | Best model | MAPE | MASE |
|---|---|---|---|
| Airline passengers (monthly) | Holt-Winters (multiplicative) | 4.3% | 0.70 |
| Store sales (daily) | Holt-Winters | 6.5% | 0.80 |
| Electricity demand (hourly) | Gradient Boosting | 3.1% | 0.38 |
| Website sign-ups (weekly) | Drift (Auto ARIMA a close second) | 8.0% | 0.44 |

Different series favour different models, which is why the tool backtests instead of assuming one model fits all. Uncertainty needed care: Gradient Boosting's raw in-sample intervals covered only 15% of backtest outcomes. A floor based on the seasonal-baseline error raised its coverage to over 90%, and the final forecast's intervals are also widened to match the backtest errors.

## 6. Testing
`tests/test_trendcast.py` checks frequency detection on all four demos, detection of the 12 removed days, trend and seasonality detection, the change-point location on a synthetic step (within ±2 days), that the winning model beats seasonal naive (MASE < 1), interval validity, that all seven models run, the narrative content, scenario arithmetic and Excel export. An automated browser run through all five pages raised no errors.

## 7. Limitations and future work
- Single series only. Next steps: multiple series, external regressors (holidays, prices), Prophet-style holiday effects.
- SARIMA is limited to season lengths ≤ 24 for speed. Weekly data with yearly seasonality relies on ETS and gradient boosting.
