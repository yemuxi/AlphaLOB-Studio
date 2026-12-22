"""CVXPY convex enhanced-index portfolio optimizer for A-share rebalancing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
import polars as pl

from alphalob.portfolio.constraints import (
    build_constraint_matrices,
    estimate_multifactor_cov,
)
from alphalob.schema import (
    PORTFOLIO_WEIGHT_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)

_QP_ONLY_SOLVERS: frozenset[str] = frozenset({"OSQP", "PROXQP", "DAQP", "PIQP"})
_ACCEPTABLE_STATUSES: frozenset[str] = frozenset(
    {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
)
_INSTALLED_SOLVERS_CACHE: frozenset[str] | None = None


def _get_installed_solvers() -> frozenset[str]:
    """Return cached set of installed CVXPY solvers without re-probing on every solve."""
    global _INSTALLED_SOLVERS_CACHE
    if _INSTALLED_SOLVERS_CACHE is None:
        cached = getattr(cp.reductions.solvers.defines, "INSTALLED_SOLVERS", None)
        if cached is not None:
            _INSTALLED_SOLVERS_CACHE = frozenset(cached)
        else:
            _INSTALLED_SOLVERS_CACHE = frozenset(cp.installed_solvers())
    return _INSTALLED_SOLVERS_CACHE


@dataclass(frozen=True)
class OptimizationResult:
    """Result container returned by :meth:`EnhancedIndexOptimizer.solve`."""

    weights: np.ndarray
    status: str
    solver_used: str
    relaxed: bool
    objective_value: float
    turnover: float
    max_industry_active: float
    abs_size_active: float


def _project_bounded_simplex(
    v: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    target_sum: float = 1.0,
) -> np.ndarray:
    """Euclidean projection of ``v`` onto ``{w : sum(w) == target_sum, lb <= w <= ub}``."""
    v = np.asarray(v, dtype=np.float64)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)

    sum_lb = float(np.sum(lb))
    sum_ub = float(np.sum(ub))
    if sum_lb >= target_sum - 1e-12:
        if sum_lb > 0.0:
            return lb * (target_sum / sum_lb)
        return np.full_like(v, target_sum / max(len(v), 1))
    if sum_ub <= target_sum + 1e-12:
        if sum_ub > 0.0:
            return ub * (target_sum / sum_ub)
        return np.full_like(v, target_sum / max(len(v), 1))

    # Solve sum(clip(v - tau, lb, ub)) == target_sum by bisection
    lo = float(np.min(v - ub)) - 1.0
    hi = float(np.max(v - lb)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(v - mid, lb, ub)))
        if s > target_sum:
            lo = mid
        else:
            hi = mid
        if abs(s - target_sum) < 1e-13:
            break
    w = np.clip(v - 0.5 * (lo + hi), lb, ub)
    return w


def _ensure_psd(cov: np.ndarray) -> np.ndarray:
    """Symmetrize covariance and clip any tiny negative eigenvalues for CVXPY psd_wrap."""
    mat = np.asarray(cov, dtype=np.float64)
    mat = np.where(np.isfinite(mat), mat, 0.0)
    mat = 0.5 * (mat + mat.T)
    min_eig = float(np.linalg.eigvalsh(mat)[0])
    if min_eig < 0.0:
        mat = mat + np.eye(mat.shape[0], dtype=np.float64) * (-min_eig + 1e-10)
        mat = 0.5 * (mat + mat.T)
    return mat


def _solve_with_solver(prob: cp.Problem, solver_name: str) -> bool:
    """Attempt to solve ``prob`` with a single named CVXPY solver."""
    kwargs: dict[str, Any] = {}
    if solver_name == "SCS":
        kwargs["eps"] = 1e-5
        kwargs["max_iters"] = 25_000
    elif solver_name == "OSQP":
        kwargs["eps_abs"] = 1e-7
        kwargs["eps_rel"] = 1e-7
        kwargs["max_iter"] = 20_000
    try:
        prob.solve(solver=solver_name, **kwargs)
    except Exception:
        return False
    return prob.status in _ACCEPTABLE_STATUSES


class EnhancedIndexOptimizer:
    """Convex enhanced-index long-only portfolio optimizer with A-share constraints.

    Solves:
        maximize   alpha @ w
                 - gamma * (w^T Sigma w)
                 - kappa * ||w - w_prev||_1
                 - c * sum(|w - w_prev|^{1.5})

    subject to:
        - sum(w) == 1
        - min_weight <= w <= max_weight  (with optional tradability locks)
        - |A (w - w_b)| <= industry_active_limit
        - |s^T (w - w_b)| <= size_active_limit
        - 0.5 * ||w - w_prev||_1 <= max_daily_turnover
    """

    def __init__(
        self,
        max_weight: float = 0.03,
        min_weight: float = 0.0,
        industry_active_limit: float = 0.02,
        size_active_limit: float = 0.10,
        max_daily_turnover: float = 0.30,
        risk_aversion_gamma: float = 2.0,
        turnover_penalty_kappa: float = 0.003,
        impact_penalty_c: float = 0.01,
        solver_order: Sequence[str] = ("CLARABEL", "OSQP", "SCS"),
        slack_penalty: float = 1_000.0,
    ) -> None:
        self.max_weight = float(max_weight)
        self.min_weight = float(min_weight)
        self.industry_active_limit = float(industry_active_limit)
        self.size_active_limit = float(size_active_limit)
        self.max_daily_turnover = float(max_daily_turnover)
        self.risk_aversion_gamma = float(risk_aversion_gamma)
        self.turnover_penalty_kappa = float(turnover_penalty_kappa)
        self.impact_penalty_c = float(impact_penalty_c)
        self.solver_order = tuple(str(s).upper() for s in solver_order)
        self.slack_penalty = float(slack_penalty)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> EnhancedIndexOptimizer:
        """Create an optimizer from ``configs/portfolio.yaml`` or a flat mapping."""
        if not cfg:
            return cls()
        port = cfg.get("portfolio", cfg) if isinstance(cfg, Mapping) else {}
        return cls(
            max_weight=float(port.get("max_weight", 0.03)),
            min_weight=float(port.get("min_weight", 0.0)),
            industry_active_limit=float(port.get("industry_active_limit", 0.02)),
            size_active_limit=float(port.get("size_active_limit", 0.10)),
            max_daily_turnover=float(port.get("max_daily_turnover", 0.30)),
            risk_aversion_gamma=float(port.get("risk_aversion_gamma", 2.0)),
            turnover_penalty_kappa=float(port.get("turnover_penalty_kappa", 0.003)),
            impact_penalty_c=float(port.get("impact_penalty_c", 0.01)),
            solver_order=tuple(port.get("solver_order", ("CLARABEL", "OSQP", "SCS"))),
        )

    def _ordered_solvers(self) -> list[tuple[str, bool]]:
        """Build solver execution plan ``[(solver_name, use_power_cone), ...]``.

        When ``impact_penalty_c > 0``, conic solvers (CLARABEL, SCS, ...) are tried first
        with the exact power-1.5 cone; QP-only solvers (OSQP) are tried afterwards with
        a convex quadratic impact surrogate only if conic solvers fail.
        """
        installed = _get_installed_solvers()
        conic: list[tuple[str, bool]] = []
        qp_only: list[tuple[str, bool]] = []
        for name in self.solver_order:
            if name not in installed:
                continue
            if name in _QP_ONLY_SOLVERS:
                qp_only.append((name, False))
            else:
                conic.append((name, self.impact_penalty_c > 0.0))

        if self.impact_penalty_c > 0.0:
            return conic + qp_only
        # When c == 0, every solver handles the exact problem in configured order
        return [
            (name, False)
            for name in self.solver_order
            if name in installed
        ]

    def _compute_bounds(
        self,
        n_assets: int,
        w_prev: np.ndarray,
        can_buy: np.ndarray | None,
        can_sell: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Compute per-asset ``(lb, ub, bounds_relaxed)`` respecting tradability locks."""
        lb = np.full(n_assets, self.min_weight, dtype=np.float64)
        ub = np.full(n_assets, self.max_weight, dtype=np.float64)

        buy_mask = (
            np.ones(n_assets, dtype=bool)
            if can_buy is None
            else np.asarray(can_buy, dtype=bool).reshape(-1)
        )
        sell_mask = (
            np.ones(n_assets, dtype=bool)
            if can_sell is None
            else np.asarray(can_sell, dtype=bool).reshape(-1)
        )
        if buy_mask.shape[0] != n_assets or sell_mask.shape[0] != n_assets:
            raise ValueError("can_buy and can_sell must match asset count N")

        # Apply A-share tradability locks:
        # - Suspended (~buy & ~sell): locked at w_prev
        # - One-word limit-up (~buy & sell): cannot increase weight (w <= w_prev)
        # - One-word limit-down (buy & ~sell): cannot decrease weight (w >= w_prev)
        locked = (~buy_mask) & (~sell_mask)
        no_buy_only = (~buy_mask) & sell_mask
        no_sell_only = buy_mask & (~sell_mask)

        if np.any(locked):
            lb[locked] = w_prev[locked]
            ub[locked] = w_prev[locked]
        if np.any(no_buy_only):
            ub[no_buy_only] = np.minimum(ub[no_buy_only], w_prev[no_buy_only])
            lb[no_buy_only] = np.minimum(lb[no_buy_only], ub[no_buy_only])
        if np.any(no_sell_only):
            lb[no_sell_only] = np.maximum(lb[no_sell_only], w_prev[no_sell_only])
            ub[no_sell_only] = np.maximum(ub[no_sell_only], lb[no_sell_only])

        # Ensure non-negative weights when min_weight >= 0
        if self.min_weight >= 0.0:
            lb = np.maximum(lb, 0.0)
            ub = np.maximum(ub, lb)

        bounds_relaxed = False
        # Auto-relax upper bound ONLY if sum(ub) < 1.0 (e.g., small N fixture where N*0.03 < 1)
        if float(np.sum(ub)) < 1.0 - 1e-9:
            bounds_relaxed = True
            n_buyable = int(np.sum(buy_mask))
            if n_buyable > 0:
                locked_ub = float(np.sum(ub[~buy_mask]))
                needed = max(0.0, 1.0 - locked_ub)
                max_weight_eff = min(1.0, max(self.max_weight, needed / n_buyable + 0.02))
                ub[buy_mask] = np.maximum(ub[buy_mask], max_weight_eff)
            else:
                max_weight_eff = min(1.0, max(self.max_weight, 1.0 / n_assets + 0.02))
                ub = np.maximum(ub, max_weight_eff)

        if float(np.sum(lb)) > 1.0 + 1e-9:
            bounds_relaxed = True
            lb = lb / float(np.sum(lb))
            ub = np.maximum(ub, lb)

        return lb, ub, bounds_relaxed

    def _evaluate_objective(
        self,
        w: np.ndarray,
        alpha: np.ndarray,
        cov: np.ndarray,
        w_prev: np.ndarray,
    ) -> float:
        delta = np.abs(w - w_prev)
        return float(
            alpha @ w
            - self.risk_aversion_gamma * float(w @ cov @ w)
            - self.turnover_penalty_kappa * float(np.sum(delta))
            - self.impact_penalty_c * float(np.sum(delta**1.5))
        )

    def _build_problem(
        self,
        alpha: np.ndarray,
        cov_psd: np.ndarray,
        w_b: np.ndarray,
        a_mat: np.ndarray,
        s_vec: np.ndarray,
        w_prev: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        enforce_turnover_cap: bool,
        use_power_cone: bool,
        soft_relax: bool,
    ) -> tuple[cp.Problem, cp.Variable]:
        n_assets = alpha.shape[0]
        w = cp.Variable(n_assets)
        t = cp.Variable(n_assets, nonneg=True)

        constraints: list[cp.Constraint] = [
            cp.sum(w) == 1.0,
            w >= lb,
            w <= ub,
            t >= w - w_prev,
            t >= w_prev - w,
        ]

        obj_expr = alpha @ w
        if self.risk_aversion_gamma > 0.0:
            obj_expr = obj_expr - self.risk_aversion_gamma * cp.quad_form(
                w, cp.psd_wrap(cov_psd)
            )
        if self.turnover_penalty_kappa > 0.0:
            obj_expr = obj_expr - self.turnover_penalty_kappa * cp.sum(t)
        if self.impact_penalty_c > 0.0:
            if use_power_cone:
                obj_expr = obj_expr - self.impact_penalty_c * cp.sum(cp.power(t, 1.5))
            else:
                obj_expr = obj_expr - self.impact_penalty_c * cp.sum_squares(w - w_prev)

        n_ind = a_mat.shape[0]
        if not soft_relax:
            if n_ind > 0:
                constraints.append(
                    cp.abs(a_mat @ (w - w_b)) <= self.industry_active_limit
                )
            if np.any(s_vec != 0.0):
                constraints.append(
                    cp.abs(s_vec @ (w - w_b)) <= self.size_active_limit
                )
            if enforce_turnover_cap:
                constraints.append(0.5 * cp.sum(t) <= self.max_daily_turnover)
        else:
            penalty_terms: list[cp.Expression] = []
            if n_ind > 0:
                slack_ind = cp.Variable(n_ind, nonneg=True)
                constraints.append(
                    cp.abs(a_mat @ (w - w_b)) <= self.industry_active_limit + slack_ind
                )
                penalty_terms.append(self.slack_penalty * cp.sum(slack_ind))
            if np.any(s_vec != 0.0):
                slack_size = cp.Variable(nonneg=True)
                constraints.append(
                    cp.abs(s_vec @ (w - w_b)) <= self.size_active_limit + slack_size
                )
                penalty_terms.append(self.slack_penalty * slack_size)
            if enforce_turnover_cap:
                slack_turn = cp.Variable(nonneg=True)
                constraints.append(0.5 * cp.sum(t) <= self.max_daily_turnover + slack_turn)
                penalty_terms.append(self.slack_penalty * slack_turn)
            if penalty_terms:
                obj_expr = obj_expr - cp.sum(penalty_terms)

        return cp.Problem(cp.Maximize(obj_expr), constraints), w

    def solve(
        self,
        alpha: np.ndarray,
        cov: np.ndarray,
        bench_weights: np.ndarray,
        industry_matrix: np.ndarray,
        size_exposure: np.ndarray,
        w_prev: np.ndarray | None = None,
        can_buy: np.ndarray | None = None,
        can_sell: np.ndarray | None = None,
        enforce_turnover_cap: bool = True,
    ) -> OptimizationResult:
        """Solve a single-period enhanced-index portfolio optimization problem."""
        alpha_arr = np.asarray(alpha, dtype=np.float64).reshape(-1)
        n_assets = alpha_arr.shape[0]
        if n_assets == 0:
            return OptimizationResult(
                weights=np.empty((0,), dtype=np.float64),
                status="empty",
                solver_used="none",
                relaxed=False,
                objective_value=0.0,
                turnover=0.0,
                max_industry_active=0.0,
                abs_size_active=0.0,
            )

        alpha_arr = np.where(np.isfinite(alpha_arr), alpha_arr, 0.0)
        cov_psd = _ensure_psd(cov)
        if cov_psd.shape != (n_assets, n_assets):
            raise ValueError(f"cov shape {cov_psd.shape} != ({n_assets}, {n_assets})")

        w_b = np.asarray(bench_weights, dtype=np.float64).reshape(-1)
        if w_b.shape[0] != n_assets:
            raise ValueError(f"bench_weights length {w_b.shape[0]} != {n_assets}")
        w_b = np.where(np.isfinite(w_b), np.maximum(w_b, 0.0), 0.0)
        wb_sum = float(np.sum(w_b))
        if wb_sum > 0.0 and abs(wb_sum - 1.0) > 1e-6:
            w_b = w_b / wb_sum
        elif wb_sum <= 0.0:
            w_b = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

        a_mat = np.asarray(industry_matrix, dtype=np.float64)
        if a_mat.size == 0:
            a_mat = np.empty((0, n_assets), dtype=np.float64)
        elif a_mat.ndim != 2 or a_mat.shape[1] != n_assets:
            raise ValueError(
                f"industry_matrix shape {a_mat.shape} incompatible with N={n_assets}"
            )
        a_mat = np.where(np.isfinite(a_mat), a_mat, 0.0)

        s_vec = np.asarray(size_exposure, dtype=np.float64).reshape(-1)
        if s_vec.shape[0] != n_assets:
            raise ValueError(f"size_exposure length {s_vec.shape[0]} != {n_assets}")
        s_vec = np.where(np.isfinite(s_vec), s_vec, 0.0)

        if w_prev is None:
            w_prev_arr = w_b.copy()
        else:
            w_prev_arr = np.asarray(w_prev, dtype=np.float64).reshape(-1)
            if w_prev_arr.shape[0] != n_assets:
                raise ValueError(f"w_prev length {w_prev_arr.shape[0]} != {n_assets}")
            w_prev_arr = np.where(np.isfinite(w_prev_arr), w_prev_arr, 0.0)

        lb, ub, bounds_relaxed = self._compute_bounds(
            n_assets=n_assets,
            w_prev=w_prev_arr,
            can_buy=can_buy,
            can_sell=can_sell,
        )

        # Trivial 1-stock case
        if n_assets == 1:
            w_opt = np.array([1.0], dtype=np.float64)
            return self._pack_result(
                w_opt=w_opt,
                status="optimal",
                solver_used="analytic",
                relaxed=bounds_relaxed,
                alpha=alpha_arr,
                cov=cov_psd,
                w_b=w_b,
                a_mat=a_mat,
                s_vec=s_vec,
                w_prev=w_prev_arr,
            )

        plan = self._ordered_solvers()

        # Pass 1: Hard constraints
        for solver_name, use_power_cone in plan:
            prob, w_var = self._build_problem(
                alpha=alpha_arr,
                cov_psd=cov_psd,
                w_b=w_b,
                a_mat=a_mat,
                s_vec=s_vec,
                w_prev=w_prev_arr,
                lb=lb,
                ub=ub,
                enforce_turnover_cap=enforce_turnover_cap,
                use_power_cone=use_power_cone,
                soft_relax=False,
            )
            if _solve_with_solver(prob, solver_name) and w_var.value is not None:
                w_clean = _project_bounded_simplex(
                    np.asarray(w_var.value, dtype=np.float64), lb, ub, target_sum=1.0
                )
                return self._pack_result(
                    w_opt=w_clean,
                    status=str(prob.status),
                    solver_used=solver_name,
                    relaxed=bounds_relaxed,
                    alpha=alpha_arr,
                    cov=cov_psd,
                    w_b=w_b,
                    a_mat=a_mat,
                    s_vec=s_vec,
                    w_prev=w_prev_arr,
                )

        # Pass 2: Soft-relaxation fallback (replaces hard industry/size/turnover caps with L1 slacks)
        for solver_name, use_power_cone in plan:
            prob, w_var = self._build_problem(
                alpha=alpha_arr,
                cov_psd=cov_psd,
                w_b=w_b,
                a_mat=a_mat,
                s_vec=s_vec,
                w_prev=w_prev_arr,
                lb=lb,
                ub=ub,
                enforce_turnover_cap=enforce_turnover_cap,
                use_power_cone=use_power_cone,
                soft_relax=True,
            )
            if _solve_with_solver(prob, solver_name) and w_var.value is not None:
                w_clean = _project_bounded_simplex(
                    np.asarray(w_var.value, dtype=np.float64), lb, ub, target_sum=1.0
                )
                return self._pack_result(
                    w_opt=w_clean,
                    status=f"relaxed_{prob.status}",
                    solver_used=solver_name,
                    relaxed=True,
                    alpha=alpha_arr,
                    cov=cov_psd,
                    w_b=w_b,
                    a_mat=a_mat,
                    s_vec=s_vec,
                    w_prev=w_prev_arr,
                )

        # Pass 3: Deterministic bounded simplex projection fallback (always feasible)
        base_w = w_prev_arr if float(np.sum(w_prev_arr)) > 0.0 else w_b
        w_fallback = _project_bounded_simplex(base_w, lb, ub, target_sum=1.0)
        return self._pack_result(
            w_opt=w_fallback,
            status="fallback_projection",
            solver_used="projection",
            relaxed=True,
            alpha=alpha_arr,
            cov=cov_psd,
            w_b=w_b,
            a_mat=a_mat,
            s_vec=s_vec,
            w_prev=w_prev_arr,
        )

    def _pack_result(
        self,
        w_opt: np.ndarray,
        status: str,
        solver_used: str,
        relaxed: bool,
        alpha: np.ndarray,
        cov: np.ndarray,
        w_b: np.ndarray,
        a_mat: np.ndarray,
        s_vec: np.ndarray,
        w_prev: np.ndarray,
    ) -> OptimizationResult:
        turnover = 0.5 * float(np.sum(np.abs(w_opt - w_prev)))
        max_ind = (
            float(np.max(np.abs(a_mat @ (w_opt - w_b))))
            if a_mat.shape[0] > 0
            else 0.0
        )
        abs_size = float(abs(float(s_vec @ (w_opt - w_b))))
        obj_val = self._evaluate_objective(w_opt, alpha, cov, w_prev)
        return OptimizationResult(
            weights=w_opt,
            status=status,
            solver_used=solver_used,
            relaxed=relaxed,
            objective_value=obj_val,
            turnover=turnover,
            max_industry_active=max_ind,
            abs_size_active=abs_size,
        )


def _standardize_col(arr: np.ndarray) -> np.ndarray:
    """NaN-safe cross-sectional standardization."""
    x = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros_like(x, dtype=np.float64)
    mu = float(np.mean(x[finite]))
    filled = np.where(finite, x, mu)
    std = float(np.std(filled, ddof=0))
    if std <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (filled - mu) / std


def optimize_portfolio_series(
    pred_df: pl.DataFrame,
    daily_df: pl.DataFrame,
    universe_df: pl.DataFrame,
    cfg: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Run strictly causal enhanced-index optimization over prediction dates.

    On each rebalance date ``d`` selected from ``pred_df`` (every ``rebalance_freq_days``
    trading date, default ``1``), covariance and style exposures are estimated strictly
    from ``daily_df`` rows with ``date <= d`` (zero look-ahead).

    Returns:
        Polars DataFrame strictly matching :data:`alphalob.schema.PORTFOLIO_WEIGHT_SCHEMA`.
    """
    if pred_df.is_empty() or daily_df.is_empty():
        empty = pl.DataFrame(
            {col: pl.Series([], dtype=dt) for col, dt in PORTFOLIO_WEIGHT_SCHEMA.items()}
        )
        validate_polars_schema(empty, PORTFOLIO_WEIGHT_SCHEMA)
        return empty

    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    port_cfg = cfg_map.get("portfolio", cfg_map) if isinstance(cfg_map, Mapping) else {}
    bt_cfg = cfg_map.get("backtest", cfg_map) if isinstance(cfg_map, Mapping) else {}
    if not isinstance(port_cfg, Mapping):
        port_cfg = {}
    if not isinstance(bt_cfg, Mapping):
        bt_cfg = {}

    cov_lookback = int(port_cfg.get("cov_lookback_days", 120))
    enforce_susp = bool(bt_cfg.get("enforce_suspension", True))
    enforce_limit = bool(bt_cfg.get("enforce_limit_up_down", True))
    rebalance_freq_days = max(1, int(bt_cfg.get("rebalance_freq_days", 1)))

    optimizer = EnhancedIndexOptimizer.from_config(cfg_map)

    # Pre-compute strictly causal daily returns & rolling style features per stock
    price_col = "adj_close" if "adj_close" in daily_df.columns else "close"
    daily_sorted = daily_df.sort(["code", "date"]).with_columns(
        pl.col(price_col).pct_change().over("code").alias("_ret"),
    )
    daily_sorted = daily_sorted.with_columns(
        pl.col(price_col).pct_change(20).over("code").alias("_mom20"),
        pl.col("_ret").rolling_std(20, min_samples=5).over("code").alias("_vol20"),
        (
            pl.col("turn").rolling_mean(20, min_samples=5).over("code")
            if "turn" in daily_sorted.columns
            else pl.lit(0.0)
        ).alias("_liq20"),
        (
            (1.0 / pl.col("pb_mrq").clip(lower_bound=1e-4))
            if "pb_mrq" in daily_sorted.columns
            else pl.lit(0.0)
        ).alias("_val_bp"),
    )

    # Build wide return lookup matrix indexed by (all_dates, all_codes) for fast causal slicing
    all_dates = sorted(daily_sorted["date"].unique().to_list())
    all_codes = sorted(daily_sorted["code"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    code_to_idx = {c: i for i, c in enumerate(all_codes)}

    ret_matrix = np.full((len(all_dates), len(all_codes)), np.nan, dtype=np.float64)
    ret_rows = daily_sorted.select(["date", "code", "_ret"]).iter_rows()
    for d_val, c_val, r_val in ret_rows:
        if r_val is not None and np.isfinite(r_val):
            ret_matrix[date_to_idx[d_val], code_to_idx[c_val]] = float(r_val)

    # Join predictions with daily features and universe weights
    pred_clean = pred_df.select(["date", "code", "pred"]).unique(
        subset=["date", "code"], keep="last"
    )
    join_cols = ["date", "code", "float_mktcap", "industry", "_mom20", "_vol20", "_liq20", "_val_bp"]
    for opt_col in ("is_suspended", "is_one_word_up", "is_one_word_down"):
        if opt_col in daily_sorted.columns:
            join_cols.append(opt_col)

    panel = pred_clean.join(daily_sorted.select(join_cols), on=["date", "code"], how="inner")
    if not universe_df.is_empty() and "bench_weight" in universe_df.columns:
        panel = panel.join(
            universe_df.select(["date", "code", "bench_weight"]),
            on=["date", "code"],
            how="left",
        )
    else:
        panel = panel.with_columns(pl.lit(None, dtype=pl.Float64).alias("bench_weight"))

    panel = panel.sort(["date", "code"])
    rebal_dates = sorted(panel["date"].unique().to_list())
    if rebalance_freq_days > 1:
        rebal_dates = rebal_dates[::rebalance_freq_days]

    prev_weights_map: dict[str, float] = {}
    out_dates: list[Any] = []
    out_codes: list[str] = []
    out_weights: list[float] = []
    out_bench: list[float] = []

    for d in rebal_dates:
        day_df = panel.filter(pl.col("date") == d).sort("code")
        codes = day_df["code"].to_list()
        n_assets = len(codes)
        if n_assets == 0:
            continue

        alpha = day_df["pred"].to_numpy().astype(np.float64)
        mktcap = day_df["float_mktcap"].to_numpy().astype(np.float64)
        log_mktcap = np.log(np.where(np.isfinite(mktcap) & (mktcap > 0.0), mktcap, np.nan))
        industries = day_df["industry"].to_list()

        bw_raw = day_df["bench_weight"].to_numpy().astype(np.float64)
        bw_clean = np.where(np.isfinite(bw_raw) & (bw_raw > 0.0), bw_raw, 0.0)
        if float(np.sum(bw_clean)) > 0.0:
            w_b = bw_clean / float(np.sum(bw_clean))
        else:
            mc_clean = np.where(np.isfinite(mktcap) & (mktcap > 0.0), mktcap, 0.0)
            w_b = (
                mc_clean / float(np.sum(mc_clean))
                if float(np.sum(mc_clean)) > 0.0
                else np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
            )

        a_mat, size_vec, _ = build_constraint_matrices(industries, log_mktcap, w_b)

        # Strictly causal historical returns window ending at date d (inclusive)
        d_idx = date_to_idx[d]
        start_idx = max(0, d_idx - cov_lookback + 1)
        col_indices = [code_to_idx[c] for c in codes]
        hist_ret = ret_matrix[start_idx : d_idx + 1, :][:, col_indices]

        style_cols = [
            size_vec,
            _standardize_col(day_df["_mom20"].to_numpy()),
            _standardize_col(day_df["_vol20"].to_numpy()),
            _standardize_col(day_df["_liq20"].to_numpy()),
            _standardize_col(day_df["_val_bp"].to_numpy()),
        ]
        style_mat = np.column_stack(style_cols)
        cov = estimate_multifactor_cov(
            returns_matrix=hist_ret,
            style_exposures=style_mat,
            industry_dummies=a_mat.T,
        )

        # Previous weights mapped to current universe (day 0 initializes from benchmark)
        if not prev_weights_map:
            w_prev = w_b.copy()
        else:
            w_prev = np.array([prev_weights_map.get(c, 0.0) for c in codes], dtype=np.float64)
            if float(np.sum(w_prev)) <= 1e-12:
                w_prev = w_b.copy()

        # Causal tradability locks from day d market state
        can_buy = np.ones(n_assets, dtype=bool)
        can_sell = np.ones(n_assets, dtype=bool)
        if enforce_susp and "is_suspended" in day_df.columns:
            susp = day_df["is_suspended"].fill_null(False).to_numpy().astype(bool)
            can_buy &= ~susp
            can_sell &= ~susp
        if enforce_limit:
            if "is_one_word_up" in day_df.columns:
                up_lock = day_df["is_one_word_up"].fill_null(False).to_numpy().astype(bool)
                can_buy &= ~up_lock
            if "is_one_word_down" in day_df.columns:
                dn_lock = day_df["is_one_word_down"].fill_null(False).to_numpy().astype(bool)
                can_sell &= ~dn_lock

        res = optimizer.solve(
            alpha=alpha,
            cov=cov,
            bench_weights=w_b,
            industry_matrix=a_mat,
            size_exposure=size_vec,
            w_prev=w_prev,
            can_buy=can_buy,
            can_sell=can_sell,
        )

        prev_weights_map = {c: float(w_val) for c, w_val in zip(codes, res.weights)}
        out_dates.extend([d] * n_assets)
        out_codes.extend(codes)
        out_weights.extend(res.weights.tolist())
        out_bench.extend(w_b.tolist())

    if not out_dates:
        out_df = pl.DataFrame(
            {col: pl.Series([], dtype=dt) for col, dt in PORTFOLIO_WEIGHT_SCHEMA.items()}
        )
    else:
        out_df = pl.DataFrame(
            {
                "date": out_dates,
                "code": out_codes,
                "weight": out_weights,
                "bench_weight": out_bench,
            }
        )
        out_df = cast_polars_schema(out_df, PORTFOLIO_WEIGHT_SCHEMA)

    validate_polars_schema(out_df, PORTFOLIO_WEIGHT_SCHEMA)
    return out_df
