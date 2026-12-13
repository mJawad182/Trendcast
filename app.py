"""TrendCast - AI time-series forecasting studio.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="TrendCast - AI forecasting studio", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.5rem}
.tc-head{border-left:6px solid #0d9488;padding:6px 16px;margin-bottom:10px}
.tc-head h2{margin:0;color:#0f766e}.tc-head p{margin:2px 0 0;color:#64748b}
.tc-card{background:#f0fdfa;border:1px solid #99f6e4;border-radius:12px;padding:12px 16px;margin:6px 0}
</style>""", unsafe_allow_html=True)

pages = [
    st.Page("views/p1_data.py", title="1 · Load data", icon="📂", default=True),
    st.Page("views/p2_explore.py", title="2 · Explore", icon="🔍"),
    st.Page("views/p3_models.py", title="3 · Model lab", icon="🧪"),
    st.Page("views/p4_forecast.py", title="4 · Forecast & what-if", icon="🔮"),
    st.Page("views/p5_insights.py", title="5 · AI insights & export", icon="🧠"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### 📈 TrendCast")
    st.caption("Load → explore → compare models → forecast → explain")
    s = st.session_state.get("series")
    if s is not None:
        info = st.session_state["info"]
        st.success(f"**{s.name}**  \n{info['points']} {info['freq_name'].lower()} points", icon="✅")
    else:
        st.info("No data loaded yet.", icon="ℹ️")
    bt = st.session_state.get("bt")
    if bt is not None:
        st.caption(f"Best model: **{bt['leaderboard'].iloc[0]['model']}**")

nav.run()
