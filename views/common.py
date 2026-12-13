"""Helpers shared by the pages."""
import plotly.graph_objects as go
import streamlit as st

TEAL, ORANGE, GREY = "#0d9488", "#f97316", "#94a3b8"


def header(title: str, subtitle: str):
    st.markdown(f"<div class='tc-head'><h2>{title}</h2><p>{subtitle}</p></div>", unsafe_allow_html=True)


def need_data() -> bool:
    if st.session_state.get("series") is None:
        st.warning("Load a dataset first on **1 · Load data**.", icon="📂")
        st.page_link("views/p1_data.py", label="Go to Load data", icon="📂")
        return False
    return True


def reset_results():
    for k in ("bt", "forecast", "forecast_model", "ai_text", "chat"):
        st.session_state.pop(k, None)


def forecast_figure(history, fc, title, scenario=None, show_last=None):
    h = history if show_last is None else history.iloc[-show_last:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h.index, y=h.values, name="history", line=dict(color="#334155", width=2)))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]),
                             y=list(fc["upper_95"]) + list(fc["lower_95"][::-1]),
                             fill="toself", fillcolor="rgba(13,148,136,0.18)", line=dict(width=0),
                             name="95% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["forecast"], name="forecast", line=dict(color=TEAL, width=3)))
    if scenario is not None:
        fig.add_trace(go.Scatter(x=scenario.index, y=scenario["forecast"], name="what-if scenario",
                                 line=dict(color=ORANGE, width=3, dash="dash")))
    fig.update_layout(title=title, height=460, template="plotly_white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.08), margin=dict(t=60))
    return fig
