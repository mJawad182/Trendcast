"""Turns analysis and forecast results into a plain-English story.

`story()` is template-based and always available. `ai_story()` optionally sends the same
facts to an OpenAI-compatible chat model (Groq, Gemini, OpenAI, local Ollama) and asks
it to write an analyst-style briefing and answer follow-up questions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ENDPOINTS = {
    "Groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "Google Gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.0-flash"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "Ollama (local)": ("http://localhost:11434/v1", "llama3.1"),
}

_DAY = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
        "November", "December"]


def seasonal_peaks(dec: pd.DataFrame, freq: str) -> tuple[str, str] | None:
    seas = dec["seasonal"]
    if seas.abs().sum() == 0:
        return None
    if freq == "h":
        g = seas.groupby(seas.index.hour).mean()
        fmt = lambda k: f"{k:02d}:00"  # noqa: E731
    elif freq == "D":
        g = seas.groupby(seas.index.day_of_week).mean()
        fmt = lambda k: _DAY[k]  # noqa: E731
    elif freq in ("MS", "W"):
        g = seas.groupby(seas.index.month).mean()
        fmt = lambda k: _MON[k - 1]  # noqa: E731
    elif freq == "QS":
        g = seas.groupby(seas.index.quarter).mean()
        fmt = lambda k: f"Q{k}"  # noqa: E731
    else:
        return None
    return fmt(int(g.idxmax())), fmt(int(g.idxmin()))


def facts(s: pd.Series, info: dict, dec: pd.DataFrame, strength: dict, stat: dict, anomalies: pd.DataFrame,
          cps: list, board: pd.DataFrame | None, fc: pd.DataFrame | None, model: str | None) -> dict:
    f = {"series": s.name, "frequency": info["freq_name"], "points": len(s),
         "period": f"{s.index.min():%Y-%m-%d} to {s.index.max():%Y-%m-%d}",
         "trend_strength": strength["trend_strength"], "seasonal_strength": strength["seasonal_strength"],
         "stationarity": stat["verdict"], "anomalies": int(anomalies["anomaly"].sum()),
         "change_points": [f"{c:%Y-%m-%d}" for c in cps]}
    tr = dec["trend"].dropna()
    k = max(2, len(tr) // 5)
    f["trend_change_%"] = round(100 * (tr.iloc[-k:].mean() / tr.iloc[:k].mean() - 1), 1) if tr.iloc[:k].mean() else None
    pk = seasonal_peaks(dec, info["freq"])
    if pk:
        f["seasonal_high"], f["seasonal_low"] = pk
    if board is not None and len(board):
        best = board.iloc[0]
        f["best_model"] = best["model"]
        f["best_mape_%"] = round(float(best["MAPE %"]), 2)
        f["best_mase"] = round(float(best["MASE"]), 3)
        naive_rows = board[board["model"].isin(["Seasonal naive", "Naive", "Drift"])]
        if len(naive_rows):
            f["improvement_vs_baseline_%"] = round(100 * (1 - best["MAE"] / naive_rows["MAE"].min()), 1)
    if fc is not None and len(fc):
        recent = s.iloc[-len(fc):]
        f["forecast_model"] = model
        f["forecast_horizon"] = len(fc)
        f["forecast_total"] = float(fc["forecast"].sum())
        f["recent_total"] = float(recent.sum())
        f["forecast_vs_recent_%"] = round(100 * (fc["forecast"].sum() / recent.sum() - 1), 1) if recent.sum() else None
        f["forecast_peak"] = f"{fc['forecast'].idxmax():%Y-%m-%d %H:%M}".replace(" 00:00", "")
        f["uncertainty_%"] = round(100 * float(((fc["upper_95"] - fc["lower_95"]) / 2 / fc["forecast"].abs().clip(lower=1e-9)).mean()), 1)
    return f


def story(f: dict) -> list[str]:
    """Template-based narrative: one bullet per finding."""
    out = [f"**{f['series']}** has {f['points']} {f['frequency'].lower()} observations ({f['period']})."]
    tc = f.get("trend_change_%")
    if f["trend_strength"] >= 0.6 and tc is not None:
        out.append(f"There is a **{'rising' if tc > 0 else 'falling'} trend**: the underlying level changed by "
                   f"**{tc:+.1f}%** from the start to the end of the data (trend strength {f['trend_strength']:.2f}).")
    else:
        out.append(f"There is **no strong trend** (trend strength {f['trend_strength']:.2f}); the level is fairly flat.")
    if f["seasonal_strength"] >= 0.4 and "seasonal_high" in f:
        out.append(f"There is **clear seasonality** (strength {f['seasonal_strength']:.2f}): values peak around "
                   f"**{f['seasonal_high']}** and are lowest around **{f['seasonal_low']}**.")
    elif f["seasonal_strength"] > 0:
        out.append(f"Seasonality is weak (strength {f['seasonal_strength']:.2f}).")
    out.append(f"Stationarity check: {f['stationarity']}")
    if f["anomalies"]:
        out.append(f"**{f['anomalies']} unusual points** were detected. Check whether they are data errors or real events.")
    if f["change_points"]:
        out.append(f"The level **shifted** around {', '.join(f['change_points'])} (possible launches, policy changes or "
                   "data issues). Models trained on old data may lag after such shifts.")
    if "best_model" in f:
        imp = f.get("improvement_vs_baseline_%")
        out.append(f"In backtesting, **{f['best_model']}** was the most accurate model (MAPE {f['best_mape_%']}%, "
                   f"MASE {f['best_mase']})" + (f", **{imp}% more accurate** than the best simple baseline." if imp else "."))
    if "forecast_total" in f and f.get("forecast_vs_recent_%") is not None:
        ch = f["forecast_vs_recent_%"]
        out.append(f"Over the next **{f['forecast_horizon']} periods** the forecast totals **{f['forecast_total']:,.0f}**, "
                   f"which is **{ch:+.1f}%** versus the same number of most recent periods. The peak is expected on "
                   f"{f['forecast_peak']}. The 95% interval is about **±{f['uncertainty_%']}%** wide on average.")
    return out


def _client(provider: str, key: str, model: str | None):
    from openai import OpenAI
    base, default_model = ENDPOINTS[provider]
    return OpenAI(base_url=base, api_key=key or "none", timeout=60), model or default_model


def ai_story(provider: str, key: str, f: dict, model: str | None = None) -> str:
    cli, mdl = _client(provider, key, model)
    lines = "\n".join(f"- {k}: {v}" for k, v in f.items())
    r = cli.chat.completions.create(model=mdl, temperature=0.3, messages=[
        {"role": "system", "content": "You are a senior forecasting analyst writing for business managers."},
        {"role": "user", "content": "Using ONLY these computed facts, write a short forecast briefing in markdown with "
                                    "three sections: 'What happened', 'What we expect', 'Recommended actions' "
                                    "(3 practical bullets). Do not invent numbers.\n\n" + lines}])
    return r.choices[0].message.content or ""


def ai_answer(provider: str, key: str, f: dict, question: str, fc: pd.DataFrame | None, model: str | None = None) -> str:
    cli, mdl = _client(provider, key, model)
    table = fc.round(2).to_string() if fc is not None else "(no forecast yet)"
    r = cli.chat.completions.create(model=mdl, temperature=0.2, messages=[
        {"role": "system", "content": "Answer questions about a time-series analysis using only the facts and the "
                                      "forecast table provided. If the answer is not in them, say so."},
        {"role": "user", "content": f"Facts:\n{f}\n\nForecast table:\n{table}\n\nQuestion: {question}"}])
    return r.choices[0].message.content or ""


def scenario(fc: pd.DataFrame, growth_pct: float, shock_pct: float, shock_start: int, shock_len: int) -> pd.DataFrame:
    """What-if adjustment: extra compound growth per period plus a temporary shock (e.g. a promotion)."""
    out = fc.copy()
    k = np.arange(1, len(fc) + 1)
    mult = (1 + growth_pct / 100) ** k
    shock = np.ones(len(fc))
    shock[shock_start:shock_start + shock_len] = 1 + shock_pct / 100
    for c in ("forecast", "lower_95", "upper_95"):
        out[c] = fc[c] * mult * shock
    return out
