"""Page 4: final forecast with calibrated intervals, plus what-if scenario planning."""
import streamlit as st

from trendcast import backtest, narrator
from views.common import forecast_figure, header, need_data

header("🔮 Forecast & what-if", "Refit the chosen model on all data, forecast ahead and test business scenarios.")
if not need_data():
    st.stop()
bt = st.session_state.get("bt")
if not bt:
    st.warning("Run the backtest in **3 · Model lab** first, so TrendCast knows which model to trust.", icon="🧪")
    st.page_link("views/p3_models.py", label="Go to Model lab", icon="🧪")
    st.stop()

s = st.session_state.series
m = st.session_state.info["season_length"]
names = list(bt["leaderboard"]["model"])
c1, c2 = st.columns([2, 1])
model = c1.selectbox("Model (ranked by backtest accuracy)", names, index=0)
h = c2.number_input("Forecast horizon (periods)", 1, max(2, len(s)), max(bt["h"], m if m > 1 else 12))

key = (model, int(h))
if st.session_state.get("forecast_key") != key:
    with st.spinner(f"Fitting {model} on all {len(s)} points..."):
        fc = backtest.final_forecast(s, model, int(h), m, bt["top3"], bt.get("errors"))
    st.session_state.update(forecast=fc, forecast_model=model, forecast_key=key)
fc = st.session_state.forecast

st.subheader("What-if scenario")
w1, w2, w3, w4 = st.columns(4)
growth = w1.slider("Extra growth per period (%)", -5.0, 5.0, 0.0, 0.25)
shock = w2.slider("Temporary shock (%)", -60, 100, 0, 5, help="e.g. +30% for a promotion, -40% for an outage")
start = w3.number_input("Shock starts at period", 1, int(h), 1)
length = w4.number_input("Shock lasts (periods)", 1, int(h), min(3, int(h)))
scn = narrator.scenario(fc, growth, shock, int(start) - 1, int(length)) if (growth or shock) else None

tail = st.toggle("Zoom in on recent history", value=len(s) > 300)
st.plotly_chart(forecast_figure(s, fc, f"{s.name}: {int(h)}-period forecast with {model}", scn,
                                show_last=max(4 * int(h), 3 * m) if tail else None), width="stretch")

k = st.columns(4)
recent = s.iloc[-int(h):].sum()
k[0].metric("Forecast total", f"{fc['forecast'].sum():,.0f}", f"{100 * (fc['forecast'].sum() / recent - 1):+.1f}% vs last {int(h)}")
k[1].metric("Peak period", f"{fc['forecast'].idxmax():%Y-%m-%d}")
k[2].metric("Avg. interval width", f"±{((fc['upper_95'] - fc['lower_95']) / 2).mean():,.1f}")
if scn is not None:
    k[3].metric("Scenario total", f"{scn['forecast'].sum():,.0f}", f"{100 * (scn['forecast'].sum() / fc['forecast'].sum() - 1):+.1f}% vs base")
st.caption("95% intervals are widened, where needed, to match the errors this model really made in backtesting, "
           "so they are honest rather than optimistic.")

tab = (scn if scn is not None else fc).copy()
tab.index.name = "date"
st.dataframe(tab.round(2), width="stretch", height=280)
st.download_button("⬇️ Download forecast (CSV)", tab.round(4).to_csv().encode(), f"forecast_{s.name}.csv", "text/csv")
st.page_link("views/p5_insights.py", label="Next: AI insights & export →", icon="🧠")
