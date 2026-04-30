# constrained-markowitz-optimizer

A small research repo for Markowitz-style portfolio construction with CVXPY.

The project loads daily equity data, builds simple return and risk estimates, solves a constrained portfolio optimization problem, and evaluates the strategy in a rolling backtest.

## What this repo does

- Loads a saved equity panel and daily risk-free rate data
- Builds portfolio forecasts and risk estimates
- Solves a constrained Markowitz / Markowitz++ style optimization problem
- Runs a daily backtest and reports performance metrics
- Supports simple yearly hyperparameter retuning

## Repo structure

- `markowitz70/data.py`: data loading and forecast / risk helpers
- `markowitz70/params.py`: target constraints and optimization hyperparameters
- `markowitz70/model.py`: CVXPY optimization model
- `markowitz70/backtest.py`: rolling backtest loop
- `markowitz70/metrics.py`: summary and yearly performance metrics
- `markowitz70/tuning.py`: cyclic tuning and yearly walk-forward retuning
- `main.ipynb`: main notebook for running the backtest
- `data.ipynb`: data preparation notebook

## Setup

This repo expects Python 3.11+ and the dependencies listed in `pyproject.toml`.

If you are using the local virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

## How to run

The easiest entry point is `main.ipynb`.

Typical workflow:

```python
from markowitz70.data import load_market_data
from markowitz70.params import DEFAULT_TARGETS, DEFAULT_HYPER
from markowitz70.backtest import run_backtest
from markowitz70.metrics import print_summary, yearly_metrics

md = load_market_data()
bt = run_backtest(md, DEFAULT_TARGETS, DEFAULT_HYPER, lookback=60, use_soft=True)
print_summary(bt)
print(yearly_metrics(bt).head())
```

## Notes

- The current backtest is research-oriented, not production-ready.
- The synthetic alpha setup uses future returns by design, so it introduces lookahead bias.
- The sample construction in `data.ipynb` can also introduce survivorship bias.
- Full backtests can take a while on CPU-only machines.

## Next steps

Natural improvements include:

- replacing synthetic signals with causal forecasts
- improving the trading cost model
- tightening or recalibrating constraints
- reducing known biases in the data and backtest design
