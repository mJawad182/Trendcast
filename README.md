# 📈 TrendCast: AI Time-Series Forecasting Studio

TrendCast turns any date + number file (sales, demand, traffic, sign-ups, energy use) into a **validated forecast with honest uncertainty** and a **plain-English explanation**. It runs five steps in one web app: load, explore, compare models, forecast, and explain.

> Term Project, Option 2: AI-Based Data Science Tool
> **Muhammad Jawad** · Roll No. **MSCS26018**

| Explore | Model lab |
|---|---|
| ![Explore](docs/screenshots/2_explore.png) | ![Model lab](docs/screenshots/3_models.png) |
| **Forecast & what-if** | **AI insights** |
| ![Forecast](docs/screenshots/4_forecast.png) | ![Insights](docs/screenshots/5_insights.png) |

---

## ✨ Features

| Page | What it does | Methods |
|---|---|---|
| 📂 **1 · Load data** | Upload CSV/Excel or pick one of 4 demo datasets. It **auto-detects** the date and value columns, the date format (day-first or month-first) and the frequency (hourly to yearly), merges duplicate timestamps and fills missing periods | Frequency inference, resampling, interpolation |
| 🔍 **2 · Explore** | **STL decomposition** (trend + seasonality + noise), trend and seasonal **strength scores**, **ADF + KPSS** stationarity tests with a verdict, **ACF/PACF** plots, **anomaly detection** and **change-point (level shift) detection** | STL, ADF, KPSS, robust z-scores, binary segmentation |
| 🧪 **3 · Model lab** | **Rolling-origin backtest** of up to 7 models on data they have never seen. A leaderboard ranks them by MAE, RMSE, MAPE, sMAPE, **MASE** and interval **coverage**, and an **ensemble of the top 3** is built automatically | Naive, Seasonal naive, Drift, Moving average, Holt-Winters (ETS), Auto (S)ARIMA, Gradient Boosting with lag features |
| 🔮 **4 · Forecast & what-if** | Refits the chosen model on all data and forecasts any horizon with **95% intervals calibrated on real backtest errors**. **What-if scenarios** (extra growth, a temporary shock such as a promotion or outage) are overlaid live. CSV download | Split-conformal style calibration |
| 🧠 **5 · AI insights & export** | Auto-written findings: trend direction, peak season, anomalies, level shifts, best model, expected change. An optional **LLM analyst** writes a management briefing and **answers questions** about the forecast, using only computed facts. **Excel export** (5 sheets) | Template NLG + LLM (Groq / Gemini / OpenAI / Ollama) |

**Works fully offline.** Everything except the optional LLM briefing and Q&A runs locally, with no API key.

---

## 🚀 Setup

Requires **Python 3.10+**.

```bash
# download or clone this repository, then open the folder
cd trendcast
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501** and click **"✅ Use this series"** to start with the demo airline data. Then go through pages 2 → 5 in order.

### Optional: AI analyst
Get a free API key from **Groq** (console.groq.com) or **Google AI Studio**, then paste it on page 5. Or set an environment variable before starting the app:
```bash
export GROQ_API_KEY="gsk_..."      # Windows PowerShell: $env:GROQ_API_KEY="gsk_..."
```
Local models through **Ollama** work without a key. If a provider retires a default model name, type a current one into the **Model** box.

### Run the tests
```bash
pip install pytest
python -m pytest tests
```

---

## 🏗️ Project structure

```
trendcast/
├── app.py                 # entry point: page navigation + sidebar status
├── views/                 # one file per page (p1_data … p5_insights) + shared chart helpers
├── trendcast/             # the engine (no Streamlit code: reusable and testable)
│   ├── data.py            # reading files, column/date/frequency detection, demo datasets
│   ├── analysis.py        # STL, strengths, ADF/KPSS, ACF/PACF, anomalies, change points
│   ├── models.py          # 7 forecasting models behind one interface
│   ├── backtest.py        # rolling-origin evaluation, metrics, ensemble, interval calibration
│   ├── narrator.py        # plain-English findings, LLM briefing/Q&A, what-if scenarios
│   └── export.py          # Excel workbook export
├── tests/test_trendcast.py
└── docs/ (PROJECT_REPORT.md, VIDEO_SCRIPT.md, screenshots/)
```

## 🧪 Demo datasets
| Dataset | Frequency | What it shows |
|---|---|---|
| Airline passengers | monthly | strong trend + multiplicative yearly seasonality |
| Store sales | daily | weekly pattern, a December peak, **12 missing days** and **6 planted anomalies**, day-first dates (`31/12/2025`) |
| Electricity demand | hourly | daily and weekend cycles (gradient boosting wins here) |
| Website sign-ups | weekly | a **level shift** after a product launch |

## 🛠️ Tech stack
Python · Streamlit · pandas · statsmodels · scikit-learn · Plotly · openpyxl · OpenAI-compatible LLM APIs

## 📜 License
MIT, see [LICENSE](LICENSE).
