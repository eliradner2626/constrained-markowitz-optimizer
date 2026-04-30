# markowitz70/model.py
"""
CVXPY Markowitz / Markowitz++ (parameterized, backtest-friendly).

Key ideas from the paper:
- Use norms instead of quadratic forms when possible.
- Keep the problem compiled; update Parameters (.value) each day.
- Start simple: "taming" version (mean-variance + leverage/turnover + costs).
- Provide a soft-constraint (Markowitz++) variant using slacks with penalties.

This file does NOT assume you have TAQ spreads yet; it accepts a spread proxy vector.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import cvxpy as cp

from .params import CvxParams


@dataclass
class SolveResult:
    w: np.ndarray
    c: float
    status: str
    objective: float | None


class MarkowitzModel:
    """
    Build once, solve many times by updating:
      - forecasts (mu, covariance, spread, etc.) via CVXPY Parameters
      - previous weights w_prev
      - targets/hyper via CvxParams.set_from(...)
    """

    def __init__(self, n_assets: int, use_soft: bool = True):
        self.n = int(n_assets)
        self.use_soft = bool(use_soft)

        # -------- Decision variables --------
        self.w = cp.Variable(self.n, name="w")        # asset weights
        self.c = cp.Variable(name="c")                # cash weight
        self.z = cp.Variable(self.n, name="z")        # trades (w - w_prev)

        # -------- Parameters (time-varying inputs) --------
        self.p = CvxParams(self.n)

        # forecasts / costs / previous holdings
        self.mu = cp.Parameter(self.n, name="mu")                 # expected *excess* return
        self.rf = cp.Parameter(name="rf")                         # risk-free (optional label)
        self.w_prev = cp.Parameter(self.n, name="w_prev")         # previous weights

        self.cov_sqrt = cp.Parameter((self.n, self.n), name="cov_sqrt")        # Sigma^(1/2) for full covariance risk
        self.spread = cp.Parameter(self.n, nonneg=True, name="spread")         # per-asset spread proxy (cost per abs trade)
        self.kappa_borrow = cp.Parameter(nonneg=True, name="kappa_borrow")     # borrow cost on negative cash

        # -------- Derived expressions --------
        # trades consistency
        self.trade_consistency = (self.z == self.w - self.w_prev)

        # turnover and leverage (paper uses 0.5*||z||_1, ||w||_1)
        self.T = 0.5 * cp.norm1(self.z)
        self.L = cp.norm1(self.w)

        # Risk (simple diagonal risk proxy): || volas ⊙ w ||_2
        # Risk is expressed with a covariance square root so the problem stays convex.
        self.risk = cp.norm2(self.cov_sqrt @ self.w)

        # Costs:
        # - spread cost ~ spread_i * |z_i|
        self.spread_cost = self.spread @ cp.abs(self.z)
        # - (optional) borrow cost on negative cash
        self.borrow_cost = self.kappa_borrow * cp.pos(-self.c)

        # Objective pieces:
        self.exp_ret = self.mu @ self.w  # excess return component
        self.total_cost = self.p.gamma_trade * self.spread_cost + self.p.gamma_hold * self.borrow_cost

        # -------- Soft constraints (Markowitz++) --------
        # We'll soften risk/leverage/turnover with nonnegative slacks and penalize them.
        if self.use_soft:
            self.s_risk = cp.Variable(nonneg=True, name="s_risk")
            self.s_lev  = cp.Variable(nonneg=True, name="s_lev")
            self.s_turn = cp.Variable(nonneg=True, name="s_turn")

            self.soft_penalty = (
                self.p.gamma_risk * self.s_risk
                + self.p.gamma_lev  * self.s_lev
                + self.p.gamma_turn * self.s_turn
            )

            risk_con  = (self.risk <= self.p.risk_target + self.s_risk)
            lev_con   = (self.L    <= self.p.L_tar       + self.s_lev)
            turn_con  = (self.T    <= self.p.T_tar       + self.s_turn)
        else:
            self.soft_penalty = 0.0
            risk_con  = (self.risk <= self.p.risk_target)
            lev_con   = (self.L    <= self.p.L_tar)
            turn_con  = (self.T    <= self.p.T_tar)

        # -------- Constraints --------
        self.constraints = [
            cp.sum(self.w) + self.c == 1,                     # budget
            self.p.w_min <= self.w, self.w <= self.p.w_max,    # box bounds
            self.p.c_min <= self.c, self.c <= self.p.c_max,    # cash bounds
            self.p.z_min <= self.z, self.z <= self.p.z_max,    # per-asset trade bounds
            self.trade_consistency,                             # z = w - w_prev
            risk_con,
            lev_con,
            turn_con,
        ]

        # -------- Objective --------
        # Maximize expected excess return minus costs and soft penalties.
        self.objective = cp.Maximize(self.exp_ret - self.total_cost - self.soft_penalty)

        self.problem = cp.Problem(self.objective, self.constraints)

    def solve(
        self,
        *,
        mu: np.ndarray,
        cov_sqrt: np.ndarray,
        spread: np.ndarray,
        w_prev: np.ndarray,
        kappa_borrow: float = 0.0,
        solver: str | None = "CLARABEL",
        verbose: bool = False,
    ) -> SolveResult:
        # set parameter values
        self.mu.value = np.asarray(mu, dtype=float)
        self.cov_sqrt.value = np.asarray(cov_sqrt, dtype=float)
        self.spread.value = np.asarray(spread, dtype=float)
        self.w_prev.value = np.asarray(w_prev, dtype=float)
        self.kappa_borrow.value = float(kappa_borrow)

        # CLARABEL is a good default for this conic formulation; fall back to SCS.
        try:
            self.problem.solve(solver=solver, verbose=verbose, warm_start=True)
        except Exception:
            self.problem.solve(solver="SCS", verbose=verbose, warm_start=True)

        w = np.asarray(self.w.value).reshape(-1)
        c = float(self.c.value) if self.c.value is not None else np.nan
        status = self.problem.status
        obj = float(self.problem.value) if self.problem.value is not None else None
        return SolveResult(w=w, c=c, status=status, objective=obj)
