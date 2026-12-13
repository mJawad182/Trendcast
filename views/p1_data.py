"""Page 1: load a file or a demo dataset and turn it into a clean, regular time series."""
import streamlit as st

from trendcast import data
from views.common import header, reset_results

header("📂 Load data", "Upload a CSV/Excel file with a date column and a numeric column, or try a demo dataset.")

src = st.radio("Source", ["Demo dataset", "Upload file"], horizontal=True)
df = None
if src == "Demo dataset":
    name = st.selectbox("Demo", data.demo_names())
    df = data.demo(name)
    label = name
else:
    up = st.file_uploader("CSV or Excel", type=["csv", "txt", "xlsx", "xls"])
    if up:
        try:
            df = data.read_file(up.getvalue(), up.name)
            label = up.name
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")

if df is not None:
    st.dataframe(df.head(8), width="stretch", hide_index=True)
    dc, vc = data.guess_columns(df)
    cols = list(df.columns)
    c1, c2, c3, c4 = st.columns(4)
    date_col = c1.selectbox("Date column", cols, index=cols.index(dc) if dc in cols else 0)
    num_cols = [c for c in cols if c != date_col]
    value_col = c2.selectbox("Value to forecast", num_cols, index=num_cols.index(vc) if vc in num_cols else 0)
    freq_opts = {"Auto-detect": None, **{v: k for k, v in data.FREQ_NAMES.items()}}
    freq_label = c3.selectbox("Frequency", list(freq_opts))
    agg = c4.selectbox("Combine duplicates by", ["sum", "mean", "last"])
    fill = st.radio("Fill missing periods with", ["interpolate", "previous value", "zero"], horizontal=True)
    if st.button("✅ Use this series", type="primary"):
        try:
            s, info = data.prepare_series(df, date_col, value_col, agg, freq_opts[freq_label],
                                          {"previous value": "ffill"}.get(fill, fill))
            if len(s) < 12:
                st.error("Need at least 12 time points after cleaning.")
            else:
                reset_results()
                st.session_state.update(series=s, info=info, source=label)
                st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not build a time series: {e}")

s = st.session_state.get("series")
if s is not None:
    info = st.session_state["info"]
    st.divider()
    st.subheader(f"Active series: {s.name}")
    m = st.columns(5)
    m[0].metric("Frequency", info["freq_name"])
    m[1].metric("Points", info["points"])
    m[2].metric("Season length", info["season_length"])
    m[3].metric("Gaps filled", info["gaps_filled"])
    m[4].metric("Span", f"{info['start']:%Y-%m-%d} → {info['end']:%Y-%m-%d}")
    st.line_chart(s, height=260, color="#0d9488")
    st.page_link("views/p2_explore.py", label="Next: explore the series →", icon="🔍")
