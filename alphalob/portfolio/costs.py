"""Transaction cost models and A-share cost accounting for AlphaLOB-Studio.

Provides consistent linear, detailed A-share (commission + sell-side stamp duty + slippage),
and nonlinear market-impact (power-1.5) cost helpers shared between portfolio optimization
and backtest reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class TransactionCostModel:
    """Unified transaction cost parameters for A-share portfolio optimization & backtest.

    Attributes:
        cost_bps_two_side: Total round-trip (two-sided) linear cost in bps (default 30.0 bps = 0.3%).
            Under our accounting convention, selling 100% and buying 100% yields
            ``one_way_turnover = 1.0`` and pays ``cost_bps_two_side / 10000.0``.
        commission_one_side_bps: Brokerage commission charged on each side (buy and sell), in bps.
        stamp_duty_sell_bps: A-share stamp duty charged on sells only, in bps.
        impact_penalty_c: Coefficient for convex power-1.5 market impact penalty in optimization.
        turnover_penalty_kappa: Linear L1 turnover penalty coefficient ``kappa`` in optimization.
    """

    cost_bps_two_side: float = 30.0
    commission_one_side_bps: float = 2.5
    stamp_duty_sell_bps: float = 5.0
    impact_penalty_c: float = 0.01
    turnover_penalty_kappa: float = 0.003

    def __post_init__(self) -> None:
        if self.cost_bps_two_side < 0.0:
            raise ValueError(f"cost_bps_two_side must be >= 0, got {self.cost_bps_two_side}")
        if self.commission_one_side_bps < 0.0:
            raise ValueError(
                f"commission_one_side_bps must be >= 0, got {self.commission_one_side_bps}"
            )
        if self.stamp_duty_sell_bps < 0.0:
            raise ValueError(
                f"stamp_duty_sell_bps must be >= 0, got {self.stamp_duty_sell_bps}"
            )
        if self.impact_penalty_c < 0.0:
            raise ValueError(f"impact_penalty_c must be >= 0, got {self.impact_penalty_c}")
        if self.turnover_penalty_kappa < 0.0:
            raise ValueError(
                f"turnover_penalty_kappa must be >= 0, got {self.turnover_penalty_kappa}"
            )

    @property
    def implied_slippage_one_side_bps(self) -> float:
        """One-side slippage bps implied by ``cost_bps_two_side`` net of commission & stamp duty."""
        residual = (
            self.cost_bps_two_side
            - 2.0 * self.commission_one_side_bps
            - self.stamp_duty_sell_bps
        )
        return max(0.0, 0.5 * residual)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> TransactionCostModel:
        """Construct from a full ``portfolio.yaml`` mapping or a flat dict."""
        port = cfg.get("portfolio", cfg) if isinstance(cfg, Mapping) else {}
        bt = cfg.get("backtest", cfg) if isinstance(cfg, Mapping) else {}
        return cls(
            cost_bps_two_side=float(bt.get("cost_bps_two_side", 30.0)),
            commission_one_side_bps=float(bt.get("commission_one_side_bps", 2.5)),
            stamp_duty_sell_bps=float(bt.get("stamp_duty_sell_bps", 5.0)),
            impact_penalty_c=float(port.get("impact_penalty_c", 0.01)),
            turnover_penalty_kappa=float(port.get("turnover_penalty_kappa", 0.003)),
        )

    def compute_trade_cost(
        self, w_prev: np.ndarray, w_new: np.ndarray
    ) -> dict[str, float]:
        """Compute turnover and linear cost using this model's ``cost_bps_two_side``."""
        return compute_trade_cost(
            w_prev=w_prev,
            w_new=w_new,
            cost_bps_two_side=self.cost_bps_two_side,
        )

    def compute_impact_cost(self, w_prev: np.ndarray, w_new: np.ndarray) -> float:
        """Compute nonlinear power-1.5 market impact penalty."""
        return compute_impact_cost(
            w_prev=w_prev,
            w_new=w_new,
            impact_penalty_c=self.impact_penalty_c,
        )

    def compute_detailed_cost(
        self,
        buy_notional: float,
        sell_notional: float,
        slippage_one_side_bps: float | None = None,
    ) -> dict[str, float]:
        """Compute detailed A-share transaction cost breakdown for notional trades."""
        slip_bps = (
            self.implied_slippage_one_side_bps
            if slippage_one_side_bps is None
            else float(slippage_one_side_bps)
        )
        return compute_detailed_ashare_cost(
            buy_notional=buy_notional,
            sell_notional=sell_notional,
            commission_bps=self.commission_one_side_bps,
            stamp_duty_sell_bps=self.stamp_duty_sell_bps,
            slippage_one_side_bps=slip_bps,
        )


def compute_trade_cost(
    w_prev: np.ndarray,
    w_new: np.ndarray,
    cost_bps_two_side: float = 30.0,
) -> dict[str, float]:
    """Compute portfolio turnover and linear transaction cost between weight vectors.

    Accounting convention:
        - ``two_way_turnover = sum(|w_new - w_prev|)``
        - ``one_way_turnover = 0.5 * sum(|w_new - w_prev|)``
        - ``linear_cost = one_way_turnover * (cost_bps_two_side / 10000.0)``

    Verification: selling 100% of a portfolio and buying 100% into new names gives
    ``two_way_turnover = 2.0``, ``one_way_turnover = 1.0``, and pays the full
    two-sided cost ``cost_bps_two_side / 10000.0``.
    """
    if cost_bps_two_side < 0.0:
        raise ValueError(f"cost_bps_two_side must be >= 0, got {cost_bps_two_side}")

    wp = np.asarray(w_prev, dtype=np.float64).reshape(-1)
    wn = np.asarray(w_new, dtype=np.float64).reshape(-1)
    if wp.shape != wn.shape:
        raise ValueError(f"Weight shape mismatch: w_prev={wp.shape}, w_new={wn.shape}")
    if not (np.all(np.isfinite(wp)) and np.all(np.isfinite(wn))):
        raise ValueError("w_prev and w_new must contain only finite values")

    delta = wn - wp
    two_way_turnover = float(np.sum(np.abs(delta)))
    one_way_turnover = 0.5 * two_way_turnover
    buy_turnover = float(np.sum(np.maximum(delta, 0.0)))
    sell_turnover = float(np.sum(np.maximum(-delta, 0.0)))
    linear_cost = one_way_turnover * (float(cost_bps_two_side) / 10_000.0)

    return {
        "one_way_turnover": one_way_turnover,
        "two_way_turnover": two_way_turnover,
        "buy_turnover": buy_turnover,
        "sell_turnover": sell_turnover,
        "linear_cost": linear_cost,
        "cost_bps": linear_cost * 10_000.0,
    }


def compute_impact_cost(
    w_prev: np.ndarray,
    w_new: np.ndarray,
    impact_penalty_c: float = 0.01,
) -> float:
    """Compute convex power-1.5 market impact cost ``c * sum(|w_new - w_prev|^1.5)``."""
    if impact_penalty_c < 0.0:
        raise ValueError(f"impact_penalty_c must be >= 0, got {impact_penalty_c}")
    wp = np.asarray(w_prev, dtype=np.float64).reshape(-1)
    wn = np.asarray(w_new, dtype=np.float64).reshape(-1)
    if wp.shape != wn.shape:
        raise ValueError(f"Weight shape mismatch: w_prev={wp.shape}, w_new={wn.shape}")
    return float(impact_penalty_c * np.sum(np.abs(wn - wp) ** 1.5))


def compute_detailed_ashare_cost(
    buy_notional: float,
    sell_notional: float,
    commission_bps: float = 2.5,
    stamp_duty_sell_bps: float = 5.0,
    slippage_one_side_bps: float = 10.0,
) -> dict[str, float]:
    """Compute detailed A-share transaction cost breakdown from buy and sell notionals.

    A-share rules:
        - Commission is charged on both buys and sells (``commission_bps`` per side).
        - Stamp duty is charged on sells ONLY (``stamp_duty_sell_bps``).
        - Slippage is charged on both buys and sells (``slippage_one_side_bps`` per side).

    When ``buy_notional == sell_notional == N`` with defaults (2.5 / 5.0 / 10.0 bps):
        total = (2.5*2 + 5.0 + 10.0*2) bps * N = 30.0 bps * N, reconciling identically
        with ``compute_trade_cost(..., cost_bps_two_side=30.0)``.
    """
    buy_n = float(buy_notional)
    sell_n = float(sell_notional)
    if buy_n < 0.0 or sell_n < 0.0:
        raise ValueError(
            f"buy_notional and sell_notional must be >= 0, got buy={buy_n}, sell={sell_n}"
        )
    if commission_bps < 0.0 or stamp_duty_sell_bps < 0.0 or slippage_one_side_bps < 0.0:
        raise ValueError("All cost bps rates must be >= 0")

    comm_rate = float(commission_bps) / 10_000.0
    stamp_rate = float(stamp_duty_sell_bps) / 10_000.0
    slip_rate = float(slippage_one_side_bps) / 10_000.0

    buy_commission = buy_n * comm_rate
    sell_commission = sell_n * comm_rate
    commission = buy_commission + sell_commission
    stamp_duty = sell_n * stamp_rate
    buy_slippage = buy_n * slip_rate
    sell_slippage = sell_n * slip_rate
    slippage = buy_slippage + sell_slippage
    total_cost = commission + stamp_duty + slippage

    one_way_notional = 0.5 * (buy_n + sell_n)
    effective_two_side_bps = (
        (total_cost / one_way_notional) * 10_000.0 if one_way_notional > 0.0 else 0.0
    )

    return {
        "buy_notional": buy_n,
        "sell_notional": sell_n,
        "commission": commission,
        "buy_commission": buy_commission,
        "sell_commission": sell_commission,
        "stamp_duty": stamp_duty,
        "slippage": slippage,
        "buy_slippage": buy_slippage,
        "sell_slippage": sell_slippage,
        "total_cost": total_cost,
        "effective_two_side_bps": effective_two_side_bps,
    }
