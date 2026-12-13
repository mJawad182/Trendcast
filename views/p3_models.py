"""Page 3: rolling-origin backtest of several models and a leaderboard."""
import plotly.graph_objects as go
import streamlit as st

from trendcast import backtest, models
from views.common import TEAL, header, need_data

header("🧪 Model lab", "Every model is trained on the past and tested on data it has never seen (rolling-origin backtest).")
if not need_data():
    st.stop()

s = st.session_state.series
info = st.session_state.info
m = info["season_length"]

c1, c2, c3 = st.columns([3, 1, 1])
chosen = c1.multiselect("Models", list(models.MODELS), default=models.DEFAULT_MODELS)
default_h = min(m * 2 if m > 1 else 12, max(4, len(s) // 5))
h = c2.number_input("Test horizon (periods)", 2, max(3, len(s) // 3), default_h)
folds = c3.number_input("Backtest folds", 1, 5, 3)

with st.expander("How the models work"):
    st.markdown("""
- **Naive / Seasonal naive / Drift / Moving average**: simple baselines. A good model must beat them.
- **Holt-Winters (ETS)**: exponential smoothing of level, damped trend and seasonality (additive or multiplicative, chosen automatically).
- **Auto ARIMA**: searches (S)ARIMA orders and keeps the one with the lowest AIC.
- **Gradient Boosting (ML)**: boosted decision trees on lag values, rolling statistics and calendar features, forecasting recursively.
- **Ensemble (top 3)**: the average of the three best models, which is often the most robust choice.

**Metrics:** MAE and RMSE (in data units), MAPE / sMAPE (in %), **MASE** (< 1 means better than a seasonal-naive forecast),
and **coverage** (how often the truth fell inside the 95% interval).""")

if st.button("🚀 Run backtest", type="primary", disabled=not chosen):
    bar = st.progress(0.0, "Starting...")
    st.session_state.bt = backtest.backtest(s, chosen, int(h), m, int(folds), progress=lambda p, t: bar.progress(min(p, 1.0), t))
    st.session_state.bt["h"] = int(h)
    st.session_state.pop("forecast", None)
    bar.empty()

bt = st.session_state.get("bt")
if bt:
    board = bt["leaderboard"]
    best = board.iloc[0]
    st.success(f"🏆 Best model: **{best['model']}**, MAPE {best['MAPE %']:.2f}%, MASE {best['MASE']:.3f}")
    show = board.copy()
    st.dataframe(show.round(3), width="stretch", hide_index=True,
                 column_config={"MASE": st.column_config.ProgressColumn("MASE", min_value=0,
                                                                         max_value=float(max(2.0, show["MASE"].max())), format="%.3f")})
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=board["MAPE %"], y=board["model"], orientation="h",
                               marker_color=[TEAL if i == 0 else "#99f6e4" for i in range(len(board))]))
        fig.update_layout(title="Error by model (MAPE %, lower is better)", height=360, template="plotly_white",
                          yaxis=dict(autorange="reversed"), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
    with b:
        pick = st.selectbox("Show last backtest fold for", list(bt["last_fold"]), index=0)
        idx, f = bt["last_fold"][pick]
        hist = s[s.index < idx[0]].iloc[-4 * len(idx):]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="training data", line=dict(color="#334155")))
        fig.add_trace(go.Scatter(x=idx, y=s.loc[idx].values, name="actual (hidden)", line=dict(color="#334155", dash="dot")))
        fig.add_trace(go.Scatter(x=list(idx) + list(idx[::-1]), y=list(f.upper) + list(f.lower[::-1]), fill="toself",
                                 fillcolor="rgba(13,148,136,.18)", line=dict(width=0), name="95% interval"))
        fig.add_trace(go.Scatter(x=idx, y=f.mean, name=pick, line=dict(color=TEAL, width=3)))
        fig.update_layout(title="Forecast vs what really happened", height=360, template="plotly_white",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
        st.plotly_chart(fig, width="stretch")
        if f.note:
            st.caption(f"Model details: {f.note}")
    st.page_link("views/p4_forecast.py", label="Next: forecast the future →", icon="🔮")
