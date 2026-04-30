# markowitz70/metrics.py
"""
Backtest metrics + yearly summaries (paper-style).

Given a backtest DataFrame with at least:
- index: date (DatetimeIndex)
- columns: return, turnover, leverage

This file provides:
- daily -> annualized metrics (Sharpe, vol, mean, etc.)
- drawdown
- per-year metrics table (like "yearly_metrics.py" in the reference repo)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def _to_series(x) -> pd.Series:
    if isinstance(x, pd.Series):
        return x
    return pd.Series(x)


def annualized_return(r: pd.Series) -> float:
    r = _to_series(r).dropna()
    if len(r) == 0:
        return np.nan
    # geometric annualization
    return float((1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0)


def annualized_vol(r: pd.Series) -> float:
    r = _to_series(r).dropna()
    if len(r) < 2:
        return np.nan
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(r: pd.Series) -> float:
    r = _to_series(r).dropna()
    v = annualized_vol(r)
    if not np.isfinite(v) or v == 0:
        return np.nan
    return float((r.mean() * TRADING_DAYS) / v)


def max_drawdown(r: pd.Series) -> float:
    r = _to_series(r).dropna()
    if len(r) == 0:
        return np.nan
    wealth = (1.0 + r).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def summarize_backtest(bt: pd.DataFrame) -> dict[str, float]:
    """
    bt must have:
      - return (daily portfolio return)
      - turnover (daily 0.5*||Δw||_1)
      - leverage (daily ||w||_1)
    """
    r = bt["return"]

    out = {
        "ann_return": annualized_return(r),
        "ann_vol": annualized_vol(r),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "avg_turnover": float(bt["turnover"].mean()) if "turnover" in bt else np.nan,
        "avg_leverage": float(bt["leverage"].mean()) if "leverage" in bt else np.nan,
    }
    return out


def yearly_metrics(bt: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a per-year table with:
      - ann_return, ann_vol, sharpe, max_drawdown, avg_turnover, avg_leverage
    """
    if not isinstance(bt.index, pd.DatetimeIndex):
        raise ValueError("bt index must be a DatetimeIndex named 'date'.")

    rows = []
    for year, g in bt.groupby(bt.index.year):
        s = summarize_backtest(g)
        s["year"] = int(year)
        rows.append(s)

    return pd.DataFrame(rows).set_index("year").sort_index()


def print_summary(bt: pd.DataFrame) -> None:
    s = summarize_backtest(bt)
    print(
        f"Ann Return: {s['ann_return']:.3%} | Ann Vol: {s['ann_vol']:.3%} | "
        f"Sharpe: {s['sharpe']:.2f} | MaxDD: {s['max_drawdown']:.2%} | "
        f"Avg Turn: {s['avg_turnover']:.3f} | Avg Lev: {s['avg_leverage']:.3f}"
    )