# markowitz70/params.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import cvxpy as cp


# --- Human-friendly "knobs" (Python side) ------------------------------------

@dataclass(frozen=True)
class Targets:
    """Hard/soft targets (risk, leverage, turnover, etc.)."""
    risk_target: float          # daily target vol (e.g. 0.10/sqrt(252))
    L_tar: float = 1.6          # leverage cap (||w||_1)
    T_tar: float = 25 / 252     # daily turnover cap (0.5*||z||_1)

    # box constraints
    w_min: float = -0.05
    w_max: float = 0.10
    c_min: float = -0.05
    c_max: float = 1.00
    z_min: float = -0.10
    z_max: float = 0.10


@dataclass(frozen=True)
class HyperParams:
    """Penalty weights / priorities in the objective (soft constraints + costs)."""
    gamma_hold: float = 1.0
    gamma_trade: float = 1.0

    # priorities for softened constraints (risk / leverage / turnover)
    gamma_risk: float = 5e-2
    gamma_lev: float = 5e-4
    gamma_turn: float = 2.5e-3


# Paper’s Markowitz++ example defaults (convenient starting point)
DEFAULT_TARGETS = Targets(risk_target=0.10 / np.sqrt(252))
DEFAULT_HYPER   = HyperParams()


# --- CVXPY Parameter bundle (CVXPY side) -------------------------------------

class CvxParams:
    """
    CVXPY Parameters live inside the optimization graph.
    Update .value during backtests; avoid rebuilding/recompiling.

    Note: to get DPP speedups you generally want expressions affine in Parameters. :contentReference[oaicite:2]{index=2}
    """
    def __init__(self, n_assets: int):
        self.n = int(n_assets)

        # targets / constraints
        self.risk_target = cp.Parameter(nonneg=True, name="risk_target")
        self.L_tar       = cp.Parameter(nonneg=True, name="L_tar")
        self.T_tar       = cp.Parameter(nonneg=True, name="T_tar")

        self.w_min = cp.Parameter(self.n, name="w_min")
        self.w_max = cp.Parameter(self.n, name="w_max")
        self.z_min = cp.Parameter(self.n, name="z_min")
        self.z_max = cp.Parameter(self.n, name="z_max")

        self.c_min = cp.Parameter(name="c_min")
        self.c_max = cp.Parameter(name="c_max")

        # hyperparameters / priorities
        self.gamma_hold = cp.Parameter(nonneg=True, name="gamma_hold")
        self.gamma_trade = cp.Parameter(nonneg=True, name="gamma_trade")
        self.gamma_risk = cp.Parameter(nonneg=True, name="gamma_risk")
        self.gamma_lev  = cp.Parameter(nonneg=True, name="gamma_lev")
        self.gamma_turn = cp.Parameter(nonneg=True, name="gamma_turn")

    def set_from(self, targets: Targets, hyper: HyperParams) -> None:
        """Broadcast scalar bounds into length-n vectors, then set all .value fields."""
        n = self.n

        self.risk_target.value = float(targets.risk_target)
        self.L_tar.value       = float(targets.L_tar)
        self.T_tar.value       = float(targets.T_tar)

        self.w_min.value = np.full(n, targets.w_min, dtype=float)
        self.w_max.value = np.full(n, targets.w_max, dtype=float)
        self.z_min.value = np.full(n, targets.z_min, dtype=float)
        self.z_max.value = np.full(n, targets.z_max, dtype=float)

        self.c_min.value = float(targets.c_min)
        self.c_max.value = float(targets.c_max)

        self.gamma_hold.value  = float(hyper.gamma_hold)
        self.gamma_trade.value = float(hyper.gamma_trade)
        self.gamma_risk.value  = float(hyper.gamma_risk)
        self.gamma_lev.value   = float(hyper.gamma_lev)
        self.gamma_turn.value  = float(hyper.gamma_turn)