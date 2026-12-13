"""Page 2: decomposition, stationarity, autocorrelation, anomalies and change points."""
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from trendcast import analysis
from views.common import GREY, ORANGE, TEAL, header, need_data

header("🔍 Explore", "Understand the structure of the series before forecasting it.")
if not need_data():
    st.stop()

s = st.session_state.series
info = st.session_state.info
m = info["season_length"]

dec = analysis.decompose(s, m)
stg = analysis.strengths(dec)
stat = analysis.stationarity(s)
st.session_state.update(dec=dec, strength=stg, stat=stat)

c = st.columns(4)
c[0].metric("Trend strength", f"{stg['trend_strength']:.2f}", help="0 = no trend, 1 = very strong trend")
c[1].metric("Seasonal strength", f"{stg['seasonal_strength']:.2f}", help="0 = no seasonality, 1 = very strong")
c[2].metric("ADF p-value", f"{stat['adf_p']:.3f}", help="< 0.05 suggests stationarity")
c[3].metric("KPSS p-value", f"{stat['kpss_p']:.3f}", help="< 0.05 suggests non-stationarity")
st.markdown(f"<div class='tc-card'>📐 <b>Stationarity:</b> {stat['verdict']}</div>", unsafe_allow_html=True)

st.subheader("Decomposition (STL)")
st.caption(f"The series is split into trend + seasonality (period {m}) + residual noise.")
fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                    subplot_titles=["Observed", "Trend", "Seasonal", "Residual"])
for i, (col, color) in enumerate([("observed", "#334155"), ("trend", TEAL), ("seasonal", ORANGE), ("residual", GREY)], 1):
    fig.add_trace(go.Scatter(x=dec.index, y=dec[col], line=dict(color=color, width=1.6), showlegend=False), row=i, col=1)
fig.update_layout(height=640, template="plotly_white", margin=dict(t=40))
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Autocorrelation")
    lags = st.slider("Lags", 10, 3 * max(m, 12), min(2 * max(m, 12), 60))
    ac = analysis.autocorr(s, lags)
    sel = st.radio("Function", ["ACF", "PACF"], horizontal=True)
    y = ac["acf"] if sel == "ACF" else ac["pacf"]
    f2 = go.Figure(go.Bar(x=ac["lag"], y=y, marker_color=TEAL))
    f2.add_hline(y=ac["bound"].iloc[0], line_dash="dash", line_color=ORANGE)
    f2.add_hline(y=-ac["bound"].iloc[0], line_dash="dash", line_color=ORANGE)
    f2.update_layout(height=330, template="plotly_white", xaxis_title="lag", margin=dict(t=20))
    st.plotly_chart(f2, width="stretch")
    st.caption("Bars outside the dashed lines are significant. Spikes at multiples of the season length reveal seasonality.")
with right:
    st.subheader("Anomalies & level shifts")
    z = st.slider("Anomaly sensitivity (robust z-score)", 2.0, 5.0, 3.5, 0.5)
    an = analysis.detect_anomalies(dec, z)
    cps = analysis.change_points(s)
    st.session_state.update(anomalies=an, change_points=cps)
    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=s.index, y=s.values, name="series", line=dict(color="#334155", width=1.4)))
    pts = an[an.anomaly]
    f3.add_trace(go.Scatter(x=pts.index, y=pts.observed, mode="markers", name="anomaly",
                            marker=dict(color="#dc2626", size=10, symbol="x")))
    for cp in cps:
        f3.add_vline(x=cp, line_dash="dot", line_color=ORANGE)
    f3.update_layout(height=330, template="plotly_white", legend=dict(orientation="h", y=1.1), margin=dict(t=20))
    st.plotly_chart(f3, width="stretch")
    st.caption(f"{len(pts)} anomalies (red ×) · {len(cps)} level shifts (orange lines): "
               + ", ".join(f"{c:%Y-%m-%d}" for c in cps))
    if len(pts):
        st.dataframe(pts[["observed", "score"]].round(2).sort_values("score", key=abs, ascending=False).head(10),
                     width="stretch")

with st.expander("Summary statistics"):
    st.json({k: (None if v is None else round(float(v), 3)) for k, v in analysis.summary_stats(s, m).items()})
st.page_link("views/p3_models.py", label="Next: compare forecasting models →", icon="🧪")
