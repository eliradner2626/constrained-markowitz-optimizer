# markowitz70/backtest.py

from __future__ import annotations
import numpy as np
import pandas as pd

from .data import (
    MarketData,
    covariance_square_root,
    ewma_covariance,
    synthetic_mean_prediction,
)
from .model import MarkowitzModel
from .params import Targets, HyperParams


def run_backtest(
    md: MarketData,
    targets: Targets,
    hyper: HyperParams,
    lookback: int = 60,
    use_soft: bool = True,
    info_coeff: float = 0.15,
    forecast_horizon: int = 5,
    ewma_decay: float = 0.94,
    random_seed: int = 0,
) -> pd.DataFrame:

    model = MarkowitzModel(md.N, use_soft=use_soft)
    model.p.set_from(targets, hyper)
    rng = np.random.default_rng(random_seed)

    # initialize portfolio (equal weight start)
    w_prev = np.full(md.N, 1.0 / md.N)

    records = []

    last_rebalance = md.T - forecast_horizon
    for t in range(lookback, last_rebalance + 1):

        # --- build forecasts ---
        mu = synthetic_mean_prediction(
            md,
            t,
            lookback=lookback,
            horizon=forecast_horizon,
            info_coeff=info_coeff,
            rng=rng,
        )
        cov = ewma_covariance(md, t, lookback=lookback, decay=ewma_decay)
        cov_sqrt = covariance_square_root(cov)
        spread_start = max(0, t - 20)
        spread = 1.0 / np.maximum(md.dollar_vol.iloc[spread_start:t].mean().to_numpy(), 1.0)

        # --- solve ---
        res = model.solve(
            mu=mu,
            cov_sqrt=cov_sqrt,
            spread=spread,
            w_prev=w_prev,
            kappa_borrow=0.0,
        )

        if res.status not in ["optimal", "optimal_inaccurate"]:
            print("Solver failed at t =", t)
            break

        w = res.w
        # --- realized next-day return ---
        r_next = md.ret.iloc[t + 1].to_numpy()
        port_ret = w @ r_next

        turnover = 0.5 * np.sum(np.abs(w - w_prev))
        leverage = np.sum(np.abs(w))

        records.append({
            "date": md.dates[t + 1],
            "return": port_ret,
            "turnover": turnover,
            "leverage": leverage,
        })

        w_prev = w

    return pd.DataFrame(records).set_index("date")
