"""Model evaluation with rolling-origin backtesting, accuracy metrics and ensembling."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .models import MODELS, Forecast, _future_index


def metrics(actual: np.ndarray, pred: np.ndarray, train: pd.Series, m: int, lower=None, upper=None) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = actual - pred
    mae = np.mean(np.abs(err))
    nz = actual != 0
    mape = np.mean(np.abs(err[nz] / actual[nz])) * 100 if nz.any() else np.nan
    smape = np.mean(2 * np.abs(err) / (np.abs(actual) + np.abs(pred) + 1e-12)) * 100
    step = m if 1 < m < len(train) else 1
    scale = np.mean(np.abs(train.values[step:] - train.values[:-step])) or 1e-12
    out = {"MAE": mae, "RMSE": np.sqrt(np.mean(err ** 2)), "MAPE %": mape, "sMAPE %": smape, "MASE": mae / scale}
    if lower is not None:
        out["coverage %"] = np.mean((actual >= lower) & (actual <= upper)) * 100
    return out


def backtest(s: pd.Series, models: list[str], h: int, m: int, folds: int = 3, progress=None) -> dict:
    """Rolling-origin evaluation: train on data up to each cut-off, forecast the next h points."""
    n = len(s)
    folds = max(1, min(folds, (n - 2 * max(m, 4)) // h))
    cutoffs = [n - h * (folds - i) for i in range(folds)]
    rows, last_fold, fold_fc, errors = [], {}, {}, {}
    total = len(models) * folds
    done = 0
    for name in models:
        fn = MODELS[name]
        scores, t0 = [], time.time()
        for j, cut in enumerate(cutoffs):
            if progress:
                progress(done / total, f"Backtesting {name} (fold {j + 1}/{folds})")
            train, test = s.iloc[:cut], s.iloc[cut:cut + h]
            try:
                f = fn(train, len(test), m)
            except Exception as e:  # noqa: BLE001
                scores = None
                rows.append({"model": name, "error": str(e)[:80]})
                break
            scores.append(metrics(test.values, f.mean, train, m, f.lower, f.upper))
            fold_fc.setdefault(name, []).append(f)
            errors.setdefault(name, []).append(np.abs(test.values - f.mean))
            if j == len(cutoffs) - 1:
                last_fold[name] = (test.index, f)
            done += 1
        if scores:
            avg = pd.DataFrame(scores).mean().to_dict()
            rows.append({"model": name, **avg, "seconds": round(time.time() - t0, 2)})
    board = pd.DataFrame(rows)
    if "error" in board:
        board = board[board["error"].isna()].drop(columns="error")
    board = board.sort_values("MASE").reset_index(drop=True)
    # ensemble of the best three models (simple average) - often more robust than any single model
    top = list(board["model"].head(3))
    if len(top) >= 2:
        ens_scores, ens = [], None
        for j, cut in enumerate(cutoffs):
            train, test = s.iloc[:cut], s.iloc[cut:cut + h]
            fs = [fold_fc[t][j] for t in top]
            ens = Forecast(np.mean([f.mean for f in fs], 0), np.mean([f.lower for f in fs], 0),
                           np.mean([f.upper for f in fs], 0), " + ".join(top))
            ens_scores.append(metrics(test.values, ens.mean, train, m, ens.lower, ens.upper))
            errors.setdefault("Ensemble (top 3)", []).append(np.abs(test.values - ens.mean))
        row = {"model": "Ensemble (top 3)", **pd.DataFrame(ens_scores).mean().to_dict(),
               "seconds": float(board["seconds"].head(3).sum())}
        board = pd.concat([board, pd.DataFrame([row])]).sort_values("MASE").reset_index(drop=True)
        last_fold["Ensemble (top 3)"] = (last_fold[top[0]][0], ens)
    if progress:
        progress(1.0, "Done")
    return {"leaderboard": board, "last_fold": last_fold, "cutoffs": [s.index[c] for c in cutoffs], "top3": top,
            "errors": {k: np.vstack(v) for k, v in errors.items()}}


def calibrate(f: Forecast, errs: np.ndarray | None) -> Forecast:
    """Widen intervals so they are at least as wide as the errors the model really made in backtesting
    (a simple split-conformal idea). Widths never shrink with the horizon."""
    if errs is None or errs.size == 0:
        return f
    h = len(f.mean)
    emp = np.max(errs, axis=0)[:h] if errs.shape[1] >= h else np.resize(np.max(errs, axis=0), h)
    emp = np.maximum.accumulate(emp * 1.1)
    native = (f.upper - f.lower) / 2
    w = np.maximum(native, emp)
    return Forecast(f.mean, f.mean - w, f.mean + w, f.note)


def final_forecast(s: pd.Series, name: str, h: int, m: int, top3: list[str] | None = None,
                   errors: dict | None = None) -> pd.DataFrame:
    """Refit the chosen model on all data and forecast h steps into the future."""
    if name.startswith("Ensemble"):
        fs = [MODELS[t](s, h, m) for t in (top3 or [])]
        f = Forecast(np.mean([x.mean for x in fs], 0), np.mean([x.lower for x in fs], 0), np.mean([x.upper for x in fs], 0))
    else:
        f = MODELS[name](s, h, m)
    f = calibrate(f, (errors or {}).get(name))
    idx = _future_index(s, h)
    return pd.DataFrame({"forecast": f.mean, "lower_95": f.lower, "upper_95": f.upper}, index=idx)
