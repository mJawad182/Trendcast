"""Exports the analysis as a multi-sheet Excel workbook."""
from __future__ import annotations

import io

import pandas as pd


def to_excel(series: pd.Series, forecast: pd.DataFrame | None, leaderboard: pd.DataFrame | None,
             story: list[str], facts: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary = pd.DataFrame({"finding": [s.replace("**", "") for s in story]})
        summary.to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame(list(facts.items()), columns=["fact", "value"]).astype(str).to_excel(xw, sheet_name="Facts", index=False)
        hist = series.rename("actual").to_frame()
        hist.index.name = "date"
        hist.to_excel(xw, sheet_name="History")
        if forecast is not None:
            f = forecast.copy()
            f.index.name = "date"
            f.round(3).to_excel(xw, sheet_name="Forecast")
        if leaderboard is not None:
            leaderboard.round(4).to_excel(xw, sheet_name="Model comparison", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 110)
    return buf.getvalue()
