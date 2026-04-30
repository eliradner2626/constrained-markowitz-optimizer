# markowitz70/tuning.py
"""
Parameter tuning utilities (cyclic tuning + yearly retune), inspired by markowitz-reference.

Goal:
- Tune HyperParams (penalties/priorities) so that realized metrics (vol, turnover, leverage)
  land near targets on a training window.
- Then run out-of-sample backtests with periodic retuning.

This is intentionally concise and "good enough" to reproduce the paper-style workflow.
You can later extend it with dual-based tricks (tuning_duals) once your baseline works.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pandas as pd

from .params import Targets, HyperParams
from .backtest import run_backtest
from .metrics import summarize_backtest


def _clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def cyclic_tune(
    *,
    md,
    targets: Targets,
    hyper0: HyperParams,
    train_start: str,
    train_end: str,
    lookback: int = 60,
    use_soft: bool = True,
    max_iters: int = 40,
    up: float = 1.25,      # multiply penalty when constraint violated
    down: float = 0.80,    # multiply penalty when too conservative
    tol: float = 0.05,     # 5% band around targets
    bounds: dict[str, tuple[float, float]] | None = None,
    verbose: bool = True,
) -> tuple[HyperParams, dict]:
    """
    Tune (gamma_risk, gamma_turn, gamma_lev) so that realized:
      - ann_vol ~ targets.risk_target*sqrt(252)
      - avg_turnover ~ targets.T_tar
      - avg_leverage ~ targets.L_tar
    on [train_start, train_end].

    Notes:
    - risk_target is a daily vol target in our params; annual vol target is daily*sqrt(252)
    - This is a heuristic loop (simple, robust, interview-friendly).
    """

    if bounds is None:
        bounds = {
            "gamma_risk": (1e-6, 1e2),
            "gamma_turn": (1e-6, 1e2),
            "gamma_lev":  (1e-6, 1e2),
        }

    # slice market data window (by date)
    mask = (md.dates >= pd.to_datetime(train_start)) & (md.dates <= pd.to_datetime(train_end))
    md_train = md.__class__(
        dates=md.dates[mask],
        permnos=md.permnos,
        tickers=md.tickers,
        excess_ret=md.excess_ret.loc[mask],
        ret=md.ret.loc[mask],
        prc=md.prc.loc[mask],
        dollar_vol=md.dollar_vol.loc[mask],
        mktcap=md.mktcap.loc[mask],
        rf=md.rf.loc[mask],
    )

    hyper = hyper0
    history = []

    ann_vol_target = targets.risk_target * np.sqrt(252)

    for it in range(max_iters):
        bt = run_backtest(md_train, targets, hyper, lookback=lookback, use_soft=use_soft)
        summ = summarize_backtest(bt)

        ann_vol = summ["ann_vol"]
        avg_turn = summ["avg_turnover"]
        avg_lev = summ["avg_leverage"]

        # multiplicative updates
        g_risk = hyper.gamma_risk
        g_turn = hyper.gamma_turn
        g_lev  = hyper.gamma_lev

        # --- risk ---
        if np.isfinite(ann_vol):
            if ann_vol > ann_vol_target * (1 + tol):
                g_risk *= up
            elif ann_vol < ann_vol_target * (1 - tol):
                g_risk *= down

        # --- turnover ---
        if np.isfinite(avg_turn):
            if avg_turn > targets.T_tar * (1 + tol):
                g_turn *= up
            elif avg_turn < targets.T_tar * (1 - tol):
                g_turn *= down

        # --- leverage ---
        if np.isfinite(avg_lev):
            if avg_lev > targets.L_tar * (1 + tol):
                g_lev *= up
            elif avg_lev < targets.L_tar * (1 - tol):
                g_lev *= down

        # clip to bounds
        g_risk = _clip(g_risk, *bounds["gamma_risk"])
        g_turn = _clip(g_turn, *bounds["gamma_turn"])
        g_lev  = _clip(g_lev,  *bounds["gamma_lev"])

        hyper = replace(hyper, gamma_risk=g_risk, gamma_turn=g_turn, gamma_lev=g_lev)

        history.append({
            "iter": it,
            "ann_vol": ann_vol,
            "ann_vol_target": ann_vol_target,
            "avg_turnover": avg_turn,
            "T_tar": targets.T_tar,
            "avg_leverage": avg_lev,
            "L_tar": targets.L_tar,
            "gamma_risk": hyper.gamma_risk,
            "gamma_turn": hyper.gamma_turn,
            "gamma_lev": hyper.gamma_lev,
            "sharpe": summ["sharpe"],
            "ann_return": summ["ann_return"],
        })

        if verbose:
            print(
                f"[it {it:02d}] vol={ann_vol:.3%} (tar {ann_vol_target:.3%}) | "
                f"turn={avg_turn:.4f} (tar {targets.T_tar:.4f}) | "
                f"lev={avg_lev:.3f} (tar {targets.L_tar:.3f}) | "
                f"g_risk={hyper.gamma_risk:.3g} g_turn={hyper.gamma_turn:.3g} g_lev={hyper.gamma_lev:.3g}"
            )

        # stopping: all within tolerance bands
        ok_vol = (not np.isfinite(ann_vol)) or (abs(ann_vol - ann_vol_target) <= tol * ann_vol_target)
        ok_turn = (not np.isfinite(avg_turn)) or (abs(avg_turn - targets.T_tar) <= tol * targets.T_tar)
        ok_lev = (not np.isfinite(avg_lev)) or (abs(avg_lev - targets.L_tar) <= tol * targets.L_tar)
        if ok_vol and ok_turn and ok_lev:
            break

    return hyper, {"history": pd.DataFrame(history), "final_summary": summ}


def yearly_retune(
    *,
    md,
    targets: Targets,
    hyper0: HyperParams,
    train_years: int = 2,
    lookback: int = 60,
    use_soft: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Walk-forward yearly retuning:
      - For each year Y (out-of-sample), tune on the prior `train_years` years,
        then run backtest on year Y using the tuned hyperparams.

    Returns:
      - bt_all: concatenated daily backtest results across years
      - hypers: per-year tuned hyperparams table
    """
    years = sorted(pd.Index(md.dates.year).unique().tolist())

    all_bt = []
    rows = []

    for y in years:
        # Need enough history to train
        y_start = pd.Timestamp(f"{y}-01-01")
        y_end   = pd.Timestamp(f"{y}-12-31")

        train_end = y_start - pd.Timedelta(days=1)
        train_start = pd.Timestamp(f"{y - train_years}-01-01")

        if train_end < md.dates.min() or y_start < md.dates.min() or y_start > md.dates.max():
            continue

        if verbose:
            print(f"\n=== Year {y}: tune on {train_start.date()}..{train_end.date()} | test on {y_start.date()}..{y_end.date()} ===")

        tuned, info = cyclic_tune(
            md=md,
            targets=targets,
            hyper0=hyper0,
            train_start=str(train_start.date()),
            train_end=str(train_end.date()),
            lookback=lookback,
            use_soft=use_soft,
            verbose=verbose,
        )

        # run out-of-sample year
        mask = (md.dates >= y_start) & (md.dates <= y_end)
        md_y = md.__class__(
            dates=md.dates[mask],
            permnos=md.permnos,
            tickers=md.tickers,
            excess_ret=md.excess_ret.loc[mask],
            ret=md.ret.loc[mask],
            prc=md.prc.loc[mask],
            dollar_vol=md.dollar_vol.loc[mask],
            mktcap=md.mktcap.loc[mask],
            rf=md.rf.loc[mask],
        )

        bt_y = run_backtest(md_y, targets, tuned, lookback=lookback, use_soft=use_soft)
        bt_y["year"] = y
        all_bt.append(bt_y)

        rows.append({
            "year": y,
            "gamma_risk": tuned.gamma_risk,
            "gamma_turn": tuned.gamma_turn,
            "gamma_lev": tuned.gamma_lev,
            "gamma_hold": tuned.gamma_hold,
            "gamma_trade": tuned.gamma_trade,
        })

        # update starting hyper0 for next year (common heuristic)
        hyper0 = tuned

    bt_all = pd.concat(all_bt).sort_index() if all_bt else pd.DataFrame()
    hypers = pd.DataFrame(rows).set_index("year").sort_index()
    return bt_all, hypers