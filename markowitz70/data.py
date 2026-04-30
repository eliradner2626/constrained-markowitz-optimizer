# markowitz70/data.py
"""
Loads saved parquet files and builds the daily matrices/vectors needed for
Markowitz / Markowitz++ backtests.

Inputs (you already have):
- data/sp500_panel.parquet   (permno,date,prc,ret,vol,shrout,prc_abs,mktcap,dollar_vol,ticker)
- data/rf_daily.parquet      (date,rf)

Outputs (in-memory):
- R: (T x N) excess return matrix (date index, permno columns)
- PX: (T x N) prices (abs)
- DV: (T x N) dollar volume
- tickers: dict permno -> ticker (labeling)
- helper methods to get per-date vectors (mu, volas, spread proxy, etc.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketData:
    dates: pd.DatetimeIndex
    permnos: np.ndarray                 # shape (N,)
    tickers: dict[int, str]             # permno -> ticker

    # core matrices (T x N)
    excess_ret: pd.DataFrame
    ret: pd.DataFrame
    prc: pd.DataFrame
    dollar_vol: pd.DataFrame
    mktcap: pd.DataFrame
    rf: pd.Series                       # length T

    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.permnos)


def _pivot(panel: pd.DataFrame, value: str) -> pd.DataFrame:
    return (
        panel.pivot(index="date", columns="permno", values=value)
        .sort_index()
        .sort_index(axis=1)
    )


def load_market_data(
    panel_path: str | Path = "data/sp500_panel.parquet",
    rf_path: str | Path = "data/rf_daily.parquet",
) -> MarketData:
    panel = pd.read_parquet(panel_path)
    rf = pd.read_parquet(rf_path)

    # types
    panel["date"] = pd.to_datetime(panel["date"])
    rf["date"] = pd.to_datetime(rf["date"])
    panel["permno"] = panel["permno"].astype(int)

    # merge RF into panel (left join ensures we stay on CRSP calendar)
    panel = panel.merge(rf, on="date", how="left")
    panel["excess_ret"] = panel["ret"] - panel["rf"]

    # pivot to T x N matrices
    X_ret = _pivot(panel, "ret")
    X_ex  = _pivot(panel, "excess_ret")
    X_prc = _pivot(panel, "prc_abs")     # use abs price
    X_dv  = _pivot(panel, "dollar_vol")
    X_mc  = _pivot(panel, "mktcap")

    # aligned dates/permnos
    dates = X_ret.index
    permnos = X_ret.columns.to_numpy(dtype=int)

    # ticker map (labels only)
    ticker_map = (
        panel[["permno", "ticker"]]
        .dropna()
        .drop_duplicates("permno")
        .set_index("permno")["ticker"]
        .to_dict()
    )

    # rf as a Series aligned to dates
    rf_series = (
        panel[["date", "rf"]]
        .drop_duplicates("date")
        .set_index("date")["rf"]
        .reindex(dates)
    )

    return MarketData(
        dates=dates,
        permnos=permnos,
        tickers={int(k): str(v) for k, v in ticker_map.items()},
        excess_ret=X_ex,
        ret=X_ret,
        prc=X_prc,
        dollar_vol=X_dv,
        mktcap=X_mc,
        rf=rf_series,
    )


# ---------------------------
# Forecast / risk builders
# ---------------------------

def rolling_mean_returns(md: MarketData, t_idx: int, lookback: int = 60) -> np.ndarray:
    """Naive mean forecast mu_t from trailing average excess returns."""
    start = max(0, t_idx - lookback)
    mu = md.excess_ret.iloc[start:t_idx].mean(axis=0).to_numpy()
    return mu


def rolling_volas(md: MarketData, t_idx: int, lookback: int = 60) -> np.ndarray:
    """Asset vol estimates from trailing std dev of raw returns."""
    start = max(0, t_idx - lookback)
    v = md.ret.iloc[start:t_idx].std(axis=0).to_numpy()
    # floor to avoid divide-by-zero issues
    return np.maximum(v, 1e-6)


def synthetic_mean_prediction(
    md: MarketData,
    t_idx: int,
    *,
    lookback: int = 60,
    horizon: int = 5,
    info_coeff: float = 0.15,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Build a paper-style synthetic alpha signal from future realized returns.

    The signal uses the average excess return over the next `horizon` days and
    adds Gaussian noise calibrated to the requested information coefficient.
    This is a research device and intentionally uses future information.
    """
    if rng is None:
        rng = np.random.default_rng()
    if not (0.0 < info_coeff <= 1.0):
        raise ValueError("info_coeff must be in (0, 1].")

    future_stop = min(md.T, t_idx + horizon)
    if future_stop <= t_idx:
        raise ValueError("Not enough future observations to build synthetic predictions.")

    signal = md.excess_ret.iloc[t_idx:future_stop].mean(axis=0).to_numpy(dtype=float)

    start = max(0, t_idx - lookback)
    trailing_var = md.excess_ret.iloc[start:t_idx].var(axis=0, ddof=1).to_numpy(dtype=float)
    trailing_var = np.nan_to_num(trailing_var, nan=0.0, posinf=0.0, neginf=0.0)
    trailing_var = np.maximum(trailing_var, 1e-8)

    alpha = info_coeff ** 2
    noise_std = np.sqrt(trailing_var * max(1.0 / alpha - 1.0, 0.0))
    noise = rng.normal(loc=0.0, scale=noise_std, size=md.N)
    return alpha * (signal + noise)


def ewma_covariance(
    md: MarketData,
    t_idx: int,
    *,
    lookback: int = 60,
    decay: float = 0.94,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Estimate a causal EWMA covariance matrix using returns through t-1."""
    if not (0.0 < decay < 1.0):
        raise ValueError("decay must be in (0, 1).")

    start = max(0, t_idx - lookback)
    window = md.excess_ret.iloc[start:t_idx].to_numpy(dtype=float)
    if window.shape[0] < 2:
        raise ValueError("Need at least two observations to estimate covariance.")

    window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
    m = window.shape[0]
    powers = np.arange(m - 1, -1, -1, dtype=float)
    weights = (1.0 - decay) * np.power(decay, powers)
    weights /= weights.sum()

    mean = np.average(window, axis=0, weights=weights)
    centered = window - mean
    weighted = centered * np.sqrt(weights[:, None])
    cov = weighted.T @ weighted
    cov += ridge * np.eye(md.N)
    return cov


def covariance_square_root(cov: np.ndarray, min_eig: float = 1e-10) -> np.ndarray:
    """Return a symmetric square root of a PSD covariance matrix."""
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    vals = np.maximum(vals, min_eig)
    return (vecs * np.sqrt(vals)) @ vecs.T


def spread_proxy_from_dollar_vol(md: MarketData, t_idx: int, lookback: int = 20) -> np.ndarray:
    """
    Placeholder spread proxy from liquidity:
    - Lower dollar volume -> higher spread.
    Replace later with TAQ quoted spreads once you wire TAQ.
    """
    start = max(0, t_idx - lookback)
    dv = md.dollar_vol.iloc[start:t_idx].mean(axis=0).to_numpy()
    # inverse-liquidity proxy; scale is arbitrary (you'll tune gamma_trade anyway)
    return 1.0 / np.maximum(dv, 1.0)


def equal_weight_prev(md: MarketData) -> np.ndarray:
    """Convenient starting portfolio w_prev."""
    n = md.N
    return np.full(n, 1.0 / n)


if __name__ == "__main__":
    md = load_market_data()
    print(f"T={md.T}, N={md.N}")
    print(md.excess_ret.iloc[:3, :5])
    print({k: md.tickers[k] for k in list(md.tickers)[:5]})
