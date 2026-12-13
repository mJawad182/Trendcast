"""Page 5: plain-English findings, optional LLM briefing and Q&A, Excel export."""
import os

import streamlit as st

from trendcast import analysis, export, narrator
from views.common import header, need_data

header("🧠 AI insights & export", "Everything TrendCast found, explained in plain English.")
if not need_data():
    st.stop()

s = st.session_state.series
info = st.session_state.info
m = info["season_length"]
dec = st.session_state.get("dec")
if dec is None:
    dec = analysis.decompose(s, m)
stg = st.session_state.get("strength") or analysis.strengths(dec)
stat = st.session_state.get("stat") or analysis.stationarity(s)
an = st.session_state.get("anomalies")
if an is None:
    an = analysis.detect_anomalies(dec)
cps = st.session_state.get("change_points")
if cps is None:
    cps = analysis.change_points(s)
bt = st.session_state.get("bt")
fc = st.session_state.get("forecast")
facts = narrator.facts(s, info, dec, stg, stat, an, cps, bt["leaderboard"] if bt else None, fc,
                       st.session_state.get("forecast_model"))
story = narrator.story(facts)

left, right = st.columns([3, 2])
with left:
    st.subheader("Automatic findings")
    for line in story:
        st.markdown(f"- {line}")
    if not bt:
        st.info("Run the **Model lab** and **Forecast** pages to add model accuracy and forecast findings.")
with right:
    st.subheader("AI analyst (optional)")
    provider = st.selectbox("LLM provider", list(narrator.ENDPOINTS))
    env = {"Groq": "GROQ_API_KEY", "Google Gemini": "GEMINI_API_KEY", "OpenAI": "OPENAI_API_KEY"}.get(provider, "")
    key = st.text_input("API key", os.getenv(env, "") if env else "", type="password",
                        help="Free keys: console.groq.com or aistudio.google.com. Not needed for Ollama.")
    model_name = st.text_input("Model", narrator.ENDPOINTS[provider][1])
    ready = bool(key) or provider.startswith("Ollama")
    if st.button("✍️ Write an analyst briefing", type="primary", disabled=not ready):
        with st.spinner("Writing..."):
            try:
                st.session_state.ai_text = narrator.ai_story(provider, key, facts, model_name)
            except Exception as e:  # noqa: BLE001
                st.error(f"LLM request failed: {e}")
    if not ready:
        st.caption("Add a key to let a language model write a briefing and answer questions about the forecast. "
                   "The findings on the left work without it.")

if st.session_state.get("ai_text"):
    st.divider()
    st.subheader("Analyst briefing")
    st.markdown(st.session_state.ai_text)

if ready:
    st.divider()
    st.subheader("Ask about your forecast")
    for q, a in st.session_state.get("chat", []):
        st.chat_message("user").write(q)
        st.chat_message("assistant").write(a)
    q = st.chat_input("e.g. Which month will be the busiest next year?")
    if q:
        try:
            a = narrator.ai_answer(provider, key, facts, q, fc, model_name)
        except Exception as e:  # noqa: BLE001
            a = f"Request failed: {e}"
        st.session_state.setdefault("chat", []).append((q, a))
        st.rerun()

st.divider()
st.subheader("Export")
xlsx = export.to_excel(s, fc, bt["leaderboard"] if bt else None, story, facts)
st.download_button("⬇️ Download full analysis (Excel)", xlsx, f"trendcast_{s.name}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
st.caption("Sheets: Summary · Facts · History · Forecast · Model comparison")
