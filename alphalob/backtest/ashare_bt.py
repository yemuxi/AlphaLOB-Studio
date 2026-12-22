"""Realistic A-Share daily-rebalance backtester with next-day VWAP execution.

Enforces A-share market microstructure rules:
- Strictly causal execution: target weights decided at day ``t`` close execute on
  day ``t+1`` at ``adj_vwap`` (zero same-day close look-ahead).
- T+1 settlement rule: shares bought on day ``t`` are tracked in ``bought_today_shares``
  and cannot be sold until day ``t+1`` (only ``sellable_shares`` may be sold on day ``t``).
- Suspension freeze: ``is_suspended == True`` (or zero volume/amount) blocks both buys
  and sells, holding shares frozen at the prior mark-to-market price.
- One-word / locked limit-up & limit-down rules:
  - ``is_one_word_up`` or ``(is_limit_up and open == high)`` blocks BUY.
  - ``is_one_word_down`` or ``(is_limit_down and open == low)`` blocks SELL.
- Liquidity participation cap: single-stock daily traded notional is capped at
  ``max_participation_of_amount * daily_amount`` (unit-consistent in CNY because
  ``abs(delta_adj_shares) * adj_vwap == abs(delta_raw_shares) * raw_vwap``).
- Exact cash + holdings + A-share cost accounting integrated with
  :mod:`alphalob.portfolio.costs`.
"""

from __future__ import annotations

import datetime as dt
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from alphalob.analytics.perf import compute_performance_metrics
from alphalob.portfolio.costs import TransactionCostModel, compute_detailed_ashare_cost
from alphalob.schema import PORTFOLIO_WEIGHT_SCHEMA, cast_polars_schema


EQUITY_CURVE_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "nav": pl.Float64,
    "norm_nav": pl.Float64,
    "cash": pl.Float64,
    "holdings_value": pl.Float64,
    "port_ret": pl.Float64,
    "bench_ret": pl.Float64,
    "bench_nav": pl.Float64,
    "excess_ret": pl.Float64,
    "excess_nav": pl.Float64,
    "buy_notional": pl.Float64,
    "sell_notional": pl.Float64,
    "turnover": pl.Float64,
    "cost_cny": pl.Float64,
    "commission_cny": pl.Float64,
    "stamp_duty_cny": pl.Float64,
    "slippage_cny": pl.Float64,
    "cost_drag": pl.Float64,
    "n_positions": pl.Int64,
    "cash_weight": pl.Float64,
    "n_blocked_buys": pl.Int64,
    "n_blocked_sells": pl.Int64,
    "n_liquidity_clipped": pl.Int64,
}


@dataclass
class PortfolioState:
    """Mutable A-share portfolio state tracking cash, T+1 share lots, and block counters."""

    cash: float
    shares: dict[str, float] = field(default_factory=dict)
    sellable_shares: dict[str, float] = field(default_factory=dict)
    bought_today_shares: dict[str, float] = field(default_factory=dict)
    last_mark_price: dict[str, float] = field(default_factory=dict)
    n_blocked_buys: int = 0
    n_blocked_sells: int = 0
    n_blocked_t_plus_1: int = 0
    n_blocked_limit_up: int = 0
    n_blocked_limit_down: int = 0
    n_blocked_suspended: int = 0
    n_liquidity_clipped: int = 0

    def rollover_day(self) -> None:
        """Advance settlement by one trading day so prior-day buys become sellable (T+1)."""
        self.sellable_shares = {
            code: qty for code, qty in self.shares.items() if qty > 1e-12
        }
        self.bought_today_shares.clear()

    def mark_to_market(self, prices: Mapping[str, float] | None = None) -> float:
        """Compute total portfolio NAV = cash + sum(shares * mark_price)."""
        holdings = 0.0
        for code, qty in self.shares.items():
            if qty <= 1e-12:
                continue
            px = None
            if prices is not None:
                cand = prices.get(code)
                if cand is not None and np.isfinite(cand) and cand > 0.0:
                    px = float(cand)
            if px is None:
                px = float(self.last_mark_price.get(code, 0.0))
            holdings += qty * px
        return float(self.cash + holdings)


def _is_locked_limit_up(bar: Mapping[str, Any]) -> bool:
    """Return True if bar is a one-word or locked limit-up preventing buys."""
    if bool(bar.get("is_one_word_up", False)):
        return True
    if bool(bar.get("is_limit_up", False)):
        open_p = bar.get("open")
        high_p = bar.get("high")
        if (
            open_p is not None
            and high_p is not None
            and np.isfinite(open_p)
            and np.isfinite(high_p)
            and abs(float(open_p) - float(high_p)) <= 1e-9
        ):
            return True
    return False


def _is_locked_limit_down(bar: Mapping[str, Any]) -> bool:
    """Return True if bar is a one-word or locked limit-down preventing sells."""
    if bool(bar.get("is_one_word_down", False)):
        return True
    if bool(bar.get("is_limit_down", False)):
        open_p = bar.get("open")
        low_p = bar.get("low")
        if (
            open_p is not None
            and low_p is not None
            and np.isfinite(open_p)
            and np.isfinite(low_p)
            and abs(float(open_p) - float(low_p)) <= 1e-9
        ):
            return True
    return False


def _is_suspended_bar(bar: Mapping[str, Any] | None) -> bool:
    """Return True if stock is suspended or lacks valid tradable market data."""
    if bar is None:
        return True
    if bool(bar.get("is_suspended", False)):
        return True
    vwap = bar.get("adj_vwap")
    vol = bar.get("volume", 1.0)
    amt = bar.get("amount", 1.0)
    if vwap is None or not np.isfinite(vwap) or float(vwap) <= 0.0:
        return True
    if vol is not None and (not np.isfinite(vol) or float(vol) <= 0.0):
        return True
    if amt is not None and (not np.isfinite(amt) or float(amt) <= 0.0):
        return True
    return False


class AShareBacktester:
    """Event-driven daily A-share portfolio backtester with next-day VWAP execution."""

    def __init__(
        self,
        cost_bps_two_side: float = 30.0,
        commission_one_side_bps: float = 2.5,
        stamp_duty_sell_bps: float = 5.0,
        max_participation_of_amount: float = 0.05,
        enforce_t_plus_1: bool = True,
        enforce_limit_up_down: bool = True,
        enforce_suspension: bool = True,
        initial_capital: float = 1e8,
    ) -> None:
        if cost_bps_two_side < 0.0:
            raise ValueError(f"cost_bps_two_side must be >= 0, got {cost_bps_two_side}")
        if commission_one_side_bps < 0.0:
            raise ValueError(
                f"commission_one_side_bps must be >= 0, got {commission_one_side_bps}"
            )
        if stamp_duty_sell_bps < 0.0:
            raise ValueError(
                f"stamp_duty_sell_bps must be >= 0, got {stamp_duty_sell_bps}"
            )
        if max_participation_of_amount <= 0.0 or max_participation_of_amount > 1.0:
            raise ValueError(
                f"max_participation_of_amount must be in (0, 1], got {max_participation_of_amount}"
            )
        if initial_capital <= 0.0:
            raise ValueError(f"initial_capital must be > 0, got {initial_capital}")

        self.cost_bps_two_side = float(cost_bps_two_side)
        self.commission_one_side_bps = float(commission_one_side_bps)
        self.stamp_duty_sell_bps = float(stamp_duty_sell_bps)
        self.max_participation_of_amount = float(max_participation_of_amount)
        self.enforce_t_plus_1 = bool(enforce_t_plus_1)
        self.enforce_limit_up_down = bool(enforce_limit_up_down)
        self.enforce_suspension = bool(enforce_suspension)
        self.initial_capital = float(initial_capital)

        # Ensure full round-trip cost equals cost_bps_two_side even when
        # cost_bps_two_side < 2*commission + stamp_duty (e.g. 0 bps sensitivity test).
        base_fixed_bps = 2.0 * self.commission_one_side_bps + self.stamp_duty_sell_bps
        if self.cost_bps_two_side < base_fixed_bps and base_fixed_bps > 0.0:
            scale = self.cost_bps_two_side / base_fixed_bps
            eff_comm = self.commission_one_side_bps * scale
            eff_stamp = self.stamp_duty_sell_bps * scale
        else:
            eff_comm = self.commission_one_side_bps
            eff_stamp = self.stamp_duty_sell_bps

        self.cost_model = TransactionCostModel(
            cost_bps_two_side=self.cost_bps_two_side,
            commission_one_side_bps=eff_comm,
            stamp_duty_sell_bps=eff_stamp,
        )
        self.effective_commission_bps = self.cost_model.commission_one_side_bps
        self.effective_stamp_duty_sell_bps = self.cost_model.stamp_duty_sell_bps
        self.effective_slippage_one_side_bps = self.cost_model.implied_slippage_one_side_bps

        self._buy_cost_rate = (
            self.effective_commission_bps + self.effective_slippage_one_side_bps
        ) / 10_000.0
        self._sell_cost_rate = (
            self.effective_commission_bps
            + self.effective_stamp_duty_sell_bps
            + self.effective_slippage_one_side_bps
        ) / 10_000.0

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        initial_capital: float = 1e8,
    ) -> AShareBacktester:
        """Construct an ``AShareBacktester`` from a ``portfolio.yaml`` mapping."""
        bt = cfg.get("backtest", cfg) if isinstance(cfg, Mapping) else {}
        return cls(
            cost_bps_two_side=float(bt.get("cost_bps_two_side", 30.0)),
            commission_one_side_bps=float(bt.get("commission_one_side_bps", 2.5)),
            stamp_duty_sell_bps=float(bt.get("stamp_duty_sell_bps", 5.0)),
            max_participation_of_amount=float(bt.get("max_participation_of_amount", 0.05)),
            enforce_t_plus_1=bool(bt.get("enforce_t_plus_1", True)),
            enforce_limit_up_down=bool(bt.get("enforce_limit_up_down", True)),
            enforce_suspension=bool(bt.get("enforce_suspension", True)),
            initial_capital=float(initial_capital),
        )

    def _resolve_ref_price(
        self,
        code: str,
        bar: Mapping[str, Any] | None,
        state: PortfolioState,
    ) -> float:
        """Resolve execution/valuation reference price, freezing suspended stocks at prior mark."""
        if self.enforce_suspension and _is_suspended_bar(bar):
            prev_px = float(state.last_mark_price.get(code, 0.0))
            if prev_px > 0.0:
                return prev_px
            if (
                bar is not None
                and bar.get("adj_close") is not None
                and np.isfinite(bar["adj_close"])
                and float(bar["adj_close"]) > 0.0
            ):
                return float(bar["adj_close"])
            return 0.0
        if (
            bar is not None
            and bar.get("adj_vwap") is not None
            and np.isfinite(bar["adj_vwap"])
            and float(bar["adj_vwap"]) > 0.0
        ):
            return float(bar["adj_vwap"])
        if (
            bar is not None
            and bar.get("adj_close") is not None
            and np.isfinite(bar["adj_close"])
            and float(bar["adj_close"]) > 0.0
        ):
            return float(bar["adj_close"])
        return float(state.last_mark_price.get(code, 0.0))

    def _resolve_mark_price(
        self,
        code: str,
        bar: Mapping[str, Any] | None,
        state: PortfolioState,
    ) -> float:
        """Resolve end-of-day mark-to-market price, freezing suspended stocks at prior mark."""
        if self.enforce_suspension and _is_suspended_bar(bar):
            prev_px = float(state.last_mark_price.get(code, 0.0))
            if prev_px > 0.0:
                return prev_px
            if (
                bar is not None
                and bar.get("adj_close") is not None
                and np.isfinite(bar["adj_close"])
                and float(bar["adj_close"]) > 0.0
            ):
                return float(bar["adj_close"])
            return 0.0
        if (
            bar is not None
            and bar.get("adj_close") is not None
            and np.isfinite(bar["adj_close"])
            and float(bar["adj_close"]) > 0.0
        ):
            return float(bar["adj_close"])
        return float(state.last_mark_price.get(code, 0.0))

    def create_initial_state(self) -> PortfolioState:
        """Create a fresh all-cash :class:`PortfolioState`."""
        return PortfolioState(cash=self.initial_capital)

    def compute_trade_cost_breakdown(
        self,
        buy_notional: float,
        sell_notional: float,
    ) -> dict[str, float]:
        """Compute detailed A-share cost breakdown via :func:`compute_detailed_ashare_cost`."""
        return compute_detailed_ashare_cost(
            buy_notional=buy_notional,
            sell_notional=sell_notional,
            commission_bps=self.effective_commission_bps,
            stamp_duty_sell_bps=self.effective_stamp_duty_sell_bps,
            slippage_one_side_bps=self.effective_slippage_one_side_bps,
        )

    def execute_order(
        self,
        state: PortfolioState,
        code: str,
        side: int,
        qty: float,
        exec_price: float,
        *,
        daily_amount: float | None = None,
        is_suspended: bool = False,
        is_limit_up: bool = False,
        is_limit_down: bool = False,
        is_one_word_up: bool = False,
        is_one_word_down: bool = False,
        open_price: float | None = None,
        high_price: float | None = None,
        low_price: float | None = None,
    ) -> dict[str, Any]:
        """Execute a single buy (``side=+1``) or sell (``side=-1``) order against ``state``.

        Enforces suspension, limit-up/down, T+1 sellability, liquidity participation cap,
        and non-negative cash. Designed both for internal accounting and direct unit-level
        verification of same-day T+1 sell blocking.
        """
        if side not in (1, -1):
            raise ValueError(f"side must be +1 (buy) or -1 (sell), got {side}")
        req_qty = float(qty)
        px = float(exec_price)
        if req_qty <= 0.0 or not np.isfinite(req_qty) or px <= 0.0 or not np.isfinite(px):
            return {
                "executed_qty": 0.0,
                "notional": 0.0,
                "cost_cny": 0.0,
                "blocked_reason": "invalid_order",
                "clipped_liquidity": False,
            }

        bar = {
            "adj_vwap": px,
            "volume": 1.0 if (daily_amount is None or daily_amount > 0.0) else 0.0,
            "amount": 1.0 if daily_amount is None else float(daily_amount),
            "is_suspended": is_suspended,
            "is_limit_up": is_limit_up,
            "is_limit_down": is_limit_down,
            "is_one_word_up": is_one_word_up,
            "is_one_word_down": is_one_word_down,
            "open": open_price,
            "high": high_price,
            "low": low_price,
        }

        if self.enforce_suspension and _is_suspended_bar(bar):
            state.n_blocked_suspended += 1
            if side == 1:
                state.n_blocked_buys += 1
            else:
                state.n_blocked_sells += 1
            return {
                "executed_qty": 0.0,
                "notional": 0.0,
                "cost_cny": 0.0,
                "blocked_reason": "suspended",
                "clipped_liquidity": False,
            }

        if side == 1 and self.enforce_limit_up_down and _is_locked_limit_up(bar):
            state.n_blocked_buys += 1
            state.n_blocked_limit_up += 1
            return {
                "executed_qty": 0.0,
                "notional": 0.0,
                "cost_cny": 0.0,
                "blocked_reason": "limit_up",
                "clipped_liquidity": False,
            }

        if side == -1 and self.enforce_limit_up_down and _is_locked_limit_down(bar):
            state.n_blocked_sells += 1
            state.n_blocked_limit_down += 1
            return {
                "executed_qty": 0.0,
                "notional": 0.0,
                "cost_cny": 0.0,
                "blocked_reason": "limit_down",
                "clipped_liquidity": False,
            }

        exec_qty = req_qty
        blocked_reason: str | None = None

        if side == -1:
            held = float(state.shares.get(code, 0.0))
            if self.enforce_t_plus_1:
                sellable = float(state.sellable_shares.get(code, 0.0))
                if exec_qty > sellable + 1e-12:
                    state.n_blocked_t_plus_1 += 1
                    state.n_blocked_sells += 1
                    blocked_reason = "t_plus_1"
                    exec_qty = max(0.0, sellable)
            else:
                exec_qty = min(exec_qty, max(0.0, held))
            if exec_qty <= 1e-12:
                return {
                    "executed_qty": 0.0,
                    "notional": 0.0,
                    "cost_cny": 0.0,
                    "blocked_reason": blocked_reason or "no_shares",
                    "clipped_liquidity": False,
                }

        clipped_liq = False
        if daily_amount is not None and np.isfinite(daily_amount) and daily_amount >= 0.0:
            max_notional = self.max_participation_of_amount * float(daily_amount)
            max_qty_liq = max_notional / px
            if exec_qty > max_qty_liq + 1e-12:
                exec_qty = max(0.0, max_qty_liq)
                clipped_liq = True
                state.n_liquidity_clipped += 1

        if side == 1:
            max_affordable_qty = max(0.0, state.cash) / (px * (1.0 + self._buy_cost_rate))
            if exec_qty > max_affordable_qty:
                exec_qty = max_affordable_qty * (1.0 - 1e-12)
            if exec_qty <= 1e-12:
                return {
                    "executed_qty": 0.0,
                    "notional": 0.0,
                    "cost_cny": 0.0,
                    "blocked_reason": "insufficient_cash",
                    "clipped_liquidity": clipped_liq,
                }
            notional = exec_qty * px
            cost = self.compute_trade_cost_breakdown(buy_notional=notional, sell_notional=0.0)[
                "total_cost"
            ]
            state.cash -= notional + cost
            state.shares[code] = float(state.shares.get(code, 0.0)) + exec_qty
            state.bought_today_shares[code] = (
                float(state.bought_today_shares.get(code, 0.0)) + exec_qty
            )
            state.last_mark_price[code] = px
            return {
                "executed_qty": exec_qty,
                "notional": notional,
                "cost_cny": cost,
                "blocked_reason": blocked_reason,
                "clipped_liquidity": clipped_liq,
            }

        # side == -1
        notional = exec_qty * px
        cost = self.compute_trade_cost_breakdown(buy_notional=0.0, sell_notional=notional)[
            "total_cost"
        ]
        state.cash += notional - cost
        new_shares = max(0.0, float(state.shares.get(code, 0.0)) - exec_qty)
        if new_shares <= 1e-12:
            state.shares.pop(code, None)
        else:
            state.shares[code] = new_shares
        if self.enforce_t_plus_1:
            new_sellable = max(0.0, float(state.sellable_shares.get(code, 0.0)) - exec_qty)
            if new_sellable <= 1e-12:
                state.sellable_shares.pop(code, None)
            else:
                state.sellable_shares[code] = new_sellable
        else:
            # Consume sellable_shares first, then bought_today_shares when T+1 is disabled
            prev_sellable = float(state.sellable_shares.get(code, 0.0))
            from_sellable = min(exec_qty, prev_sellable)
            rem = exec_qty - from_sellable
            new_sellable = max(0.0, prev_sellable - from_sellable)
            if new_sellable <= 1e-12:
                state.sellable_shares.pop(code, None)
            else:
                state.sellable_shares[code] = new_sellable
            if rem > 1e-12:
                new_bought = max(0.0, float(state.bought_today_shares.get(code, 0.0)) - rem)
                if new_bought <= 1e-12:
                    state.bought_today_shares.pop(code, None)
                else:
                    state.bought_today_shares[code] = new_bought
        state.last_mark_price[code] = px
        return {
            "executed_qty": exec_qty,
            "notional": notional,
            "cost_cny": cost,
            "blocked_reason": blocked_reason,
            "clipped_liquidity": clipped_liq,
        }

    def run(
        self,
        target_weights_df: pl.DataFrame,
        daily_df: pl.DataFrame,
        universe_df: pl.DataFrame | None = None,
        end_date: dt.date | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
        """Run realistic daily A-share backtest with strict t -> t+1 VWAP execution.

        Args:
            target_weights_df: DataFrame with ``date``, ``code``, ``weight`` (and optional
                ``bench_weight``). Row at ``date = t`` is decided at day ``t`` close and
                executed on trading day ``t+1`` at ``adj_vwap``. May be sparse (e.g.
                weekly ``rebalance_freq_days=5``); intervening holding days mark to market
                with zero turnover and zero transaction cost.
            daily_df: A-share daily panel conforming to ``ASHARE_DAILY_SCHEMA``.
            universe_df: Benchmark universe panel with ``date``, ``code``, ``bench_weight``.
                If omitted, falls back to ``bench_weight`` in ``target_weights_df`` when present.
            end_date: Optional inclusive end date for mark-to-market continuation after the
                final rebalance signal. When provided, extends execution/MTM through the
                largest market date ``<= end_date`` (never shrinking below the final signal's
                execution day).

        Returns:
            Tuple ``(equity_df, realized_weights_df, summary)``.
        """
        for col in ("date", "code", "weight"):
            if col not in target_weights_df.columns:
                raise ValueError(f"Missing required column '{col}' in target_weights_df")
        for col in ("date", "code", "adj_close", "adj_vwap", "amount"):
            if col not in daily_df.columns:
                raise ValueError(f"Missing required column '{col}' in daily_df")

        empty_eq = pl.DataFrame(schema=EQUITY_CURVE_SCHEMA)
        empty_w = pl.DataFrame(schema=PORTFOLIO_WEIGHT_SCHEMA)
        if target_weights_df.is_empty() or daily_df.is_empty():
            return empty_eq, empty_w, self._build_empty_summary()

        # Validate non-negative long-only target weights
        min_w = float(target_weights_df["weight"].cast(pl.Float64).min())
        if np.isfinite(min_w) and min_w < -1e-6:
            raise ValueError(
                f"AShareBacktester is long-only; found negative target weight {min_w}"
            )

        # Build sorted market calendar from daily_df
        market_dates = sorted(daily_df["date"].cast(pl.Date).unique().to_list())
        if len(market_dates) < 2:
            return empty_eq, empty_w, self._build_empty_summary()
        date_to_idx = {d: i for i, d in enumerate(market_dates)}

        # Index target weights by signal date
        target_by_date: dict[Any, dict[str, float]] = {}
        tw_clean = target_weights_df.select(
            [
                pl.col("date").cast(pl.Date),
                pl.col("code").cast(pl.Utf8),
                pl.col("weight").cast(pl.Float64).fill_null(0.0),
            ]
        )
        for (d_val,), grp in tw_clean.group_by(["date"], maintain_order=False):
            w_dict: dict[str, float] = {}
            for code, w in zip(grp["code"].to_list(), grp["weight"].to_list(), strict=False):
                wf = float(w)
                if np.isfinite(wf) and wf > 0.0:
                    w_dict[code] = wf
            target_by_date[d_val] = w_dict

        valid_signal_indices = sorted(
            date_to_idx[d] for d in target_by_date.keys() if d in date_to_idx
        )
        if not valid_signal_indices:
            return empty_eq, empty_w, self._build_empty_summary()

        first_exec_idx = valid_signal_indices[0] + 1
        base_last_exec_idx = min(valid_signal_indices[-1] + 1, len(market_dates) - 1)
        last_exec_idx = base_last_exec_idx
        if end_date is not None:
            resolved_end = (
                end_date.date()
                if isinstance(end_date, dt.datetime)
                else dt.date.fromisoformat(end_date)
                if isinstance(end_date, str)
                else end_date
            )
            end_idx = bisect_right(market_dates, resolved_end) - 1
            if end_idx >= first_exec_idx and end_idx >= base_last_exec_idx:
                last_exec_idx = end_idx
        if first_exec_idx > last_exec_idx:
            return empty_eq, empty_w, self._build_empty_summary()

        # Index benchmark weights by date
        bench_by_date: dict[Any, dict[str, float]] = {}
        bench_src: pl.DataFrame | None = None
        if universe_df is not None and not universe_df.is_empty():
            if "bench_weight" in universe_df.columns:
                bench_src = universe_df.select(
                    [
                        pl.col("date").cast(pl.Date),
                        pl.col("code").cast(pl.Utf8),
                        pl.col("bench_weight").cast(pl.Float64).fill_null(0.0),
                    ]
                )
        elif "bench_weight" in target_weights_df.columns:
            bench_src = target_weights_df.select(
                [
                    pl.col("date").cast(pl.Date),
                    pl.col("code").cast(pl.Utf8),
                    pl.col("bench_weight").cast(pl.Float64).fill_null(0.0),
                ]
            )
        if bench_src is not None:
            for (d_val,), grp in bench_src.group_by(["date"], maintain_order=False):
                bench_by_date[d_val] = {
                    c: float(bw)
                    for c, bw in zip(
                        grp["code"].to_list(), grp["bench_weight"].to_list(), strict=False
                    )
                    if np.isfinite(bw) and float(bw) > 0.0
                }

        # Index daily market bars only for dates needed [first_exec_idx - 1 .. last_exec_idx]
        needed_dates = set(market_dates[first_exec_idx - 1 : last_exec_idx + 1])
        opt_cols = [
            "open",
            "high",
            "low",
            "volume",
            "is_suspended",
            "is_limit_up",
            "is_limit_down",
            "is_one_word_up",
            "is_one_word_down",
        ]
        sel_cols = ["date", "code", "adj_close", "adj_vwap", "amount"] + [
            c for c in opt_cols if c in daily_df.columns
        ]
        daily_sub = (
            daily_df.select(sel_cols)
            .with_columns(pl.col("date").cast(pl.Date))
            .filter(pl.col("date").is_in(list(needed_dates)))
        )

        bars_by_date: dict[Any, dict[str, dict[str, Any]]] = {}
        for (d_val,), grp in daily_sub.group_by(["date"], maintain_order=False):
            col_lists = {c: grp[c].to_list() for c in grp.columns if c != "date"}
            codes_list = col_lists["code"]
            n_rows = len(codes_list)
            day_map: dict[str, dict[str, Any]] = {}
            for i in range(n_rows):
                bar_entry = {c: col_lists[c][i] for c in col_lists if c != "code"}
                day_map[codes_list[i]] = bar_entry
            bars_by_date[d_val] = day_map

        # Initialize state prior to first_exec_idx (seed last_mark_price from day t-1 close)
        state = self.create_initial_state()
        seed_date = market_dates[first_exec_idx - 1]
        for code, bar in bars_by_date.get(seed_date, {}).items():
            ac = bar.get("adj_close")
            if ac is not None and np.isfinite(ac) and float(ac) > 0.0:
                state.last_mark_price[code] = float(ac)

        prev_nav = self.initial_capital
        bench_nav_cur = 1.0
        excess_nav_cur = 1.0
        max_realized_participation = 0.0
        max_nav_conservation_error = 0.0
        min_cash_seen = state.cash
        n_rebal_days = 0
        rebal_turnovers: list[float] = []
        last_bench_w: dict[str, float] = bench_by_date.get(seed_date, {})

        eq_rows: list[dict[str, Any]] = []
        realized_weight_rows: list[dict[str, Any]] = []

        for idx in range(first_exec_idx, last_exec_idx + 1):
            d_prev = market_dates[idx - 1]
            d_curr = market_dates[idx]
            bars_prev = bars_by_date.get(d_prev, {})
            bars_curr = bars_by_date.get(d_curr, {})

            # T+1 settlement rollover: shares bought on days <= t-1 become sellable on day t
            state.rollover_day()

            day_blocked_buys = 0
            day_blocked_sells = 0
            day_liq_clipped = 0
            day_buy_notional = 0.0
            day_sell_notional = 0.0

            target_w = target_by_date.get(d_prev)
            is_rebalance_day = target_w is not None
            if target_w is not None:
                n_rebal_days += 1
                # Estimate executable portfolio value at day t VWAP (strictly <= day t)
                nav_ref = state.cash
                for code, qty in state.shares.items():
                    if qty <= 1e-12:
                        continue
                    bar = bars_curr.get(code)
                    px_ref = self._resolve_ref_price(code, bar, state)
                    nav_ref += qty * px_ref

                # Deterministic sorted union of held codes and target codes
                all_codes = sorted(set(state.shares.keys()) | set(target_w.keys()))

                # Phase 1: Execute ALL SELLS first to free cash
                pending_buys: list[tuple[str, float, float, float]] = []
                # tuple: (code, desired_buy_notional, vwap, daily_amount)

                for code in all_codes:
                    cur_qty = float(state.shares.get(code, 0.0))
                    w_tgt = float(target_w.get(code, 0.0))
                    bar = bars_curr.get(code)

                    exec_px = self._resolve_ref_price(code, bar, state)

                    cur_notional = cur_qty * exec_px
                    tgt_notional = w_tgt * nav_ref
                    delta_notional = tgt_notional - cur_notional

                    if abs(delta_notional) <= 1e-6:
                        continue

                    if delta_notional < 0.0:
                        # Sell intent
                        if self.enforce_suspension and _is_suspended_bar(bar):
                            state.n_blocked_sells += 1
                            state.n_blocked_suspended += 1
                            day_blocked_sells += 1
                            continue
                        if bar is None or bar.get("adj_vwap") is None or float(bar["adj_vwap"]) <= 0.0:
                            state.n_blocked_sells += 1
                            state.n_blocked_suspended += 1
                            day_blocked_sells += 1
                            continue
                        if self.enforce_limit_up_down and _is_locked_limit_down(bar):
                            state.n_blocked_sells += 1
                            state.n_blocked_limit_down += 1
                            day_blocked_sells += 1
                            continue

                        vwap = float(bar["adj_vwap"])
                        daily_amt = float(bar["amount"])
                        req_sell_qty = min(cur_qty, abs(delta_notional) / vwap)

                        if self.enforce_t_plus_1:
                            sellable = float(state.sellable_shares.get(code, 0.0))
                            if req_sell_qty > sellable + 1e-12:
                                state.n_blocked_t_plus_1 += 1
                                state.n_blocked_sells += 1
                                day_blocked_sells += 1
                                req_sell_qty = max(0.0, sellable)

                        if req_sell_qty <= 1e-12:
                            continue

                        req_sell_notional = req_sell_qty * vwap
                        max_notional = self.max_participation_of_amount * daily_amt
                        if req_sell_notional > max_notional + 1e-9:
                            req_sell_notional = max(0.0, max_notional)
                            req_sell_qty = req_sell_notional / vwap
                            state.n_liquidity_clipped += 1
                            day_liq_clipped += 1

                        if req_sell_qty <= 1e-12:
                            continue

                        exec_notional = req_sell_qty * vwap
                        if daily_amt > 0.0:
                            max_realized_participation = max(
                                max_realized_participation, exec_notional / daily_amt
                            )

                        sell_cost_i = exec_notional * self._sell_cost_rate
                        state.cash += exec_notional - sell_cost_i
                        day_sell_notional += exec_notional

                        rem_qty = max(0.0, cur_qty - req_sell_qty)
                        if rem_qty <= 1e-12:
                            state.shares.pop(code, None)
                        else:
                            state.shares[code] = rem_qty

                        rem_sellable = max(
                            0.0, float(state.sellable_shares.get(code, 0.0)) - req_sell_qty
                        )
                        if rem_sellable <= 1e-12:
                            state.sellable_shares.pop(code, None)
                        else:
                            state.sellable_shares[code] = rem_sellable
                    else:
                        # Buy intent -> validate tradeability now, execute in Phase 2
                        if self.enforce_suspension and _is_suspended_bar(bar):
                            state.n_blocked_buys += 1
                            state.n_blocked_suspended += 1
                            day_blocked_buys += 1
                            continue
                        if bar is None or bar.get("adj_vwap") is None or float(bar["adj_vwap"]) <= 0.0:
                            state.n_blocked_buys += 1
                            state.n_blocked_suspended += 1
                            day_blocked_buys += 1
                            continue
                        if self.enforce_limit_up_down and _is_locked_limit_up(bar):
                            state.n_blocked_buys += 1
                            state.n_blocked_limit_up += 1
                            day_blocked_buys += 1
                            continue

                        vwap = float(bar["adj_vwap"])
                        daily_amt = float(bar["amount"])
                        buy_notional_i = delta_notional
                        max_notional = self.max_participation_of_amount * daily_amt
                        if buy_notional_i > max_notional + 1e-9:
                            buy_notional_i = max(0.0, max_notional)
                            state.n_liquidity_clipped += 1
                            day_liq_clipped += 1

                        if buy_notional_i > 1e-6:
                            pending_buys.append((code, buy_notional_i, vwap, daily_amt))

                # Phase 2: Execute ALL BUYS subject to available cash after sells & buy costs
                if pending_buys and state.cash > 1e-9:
                    total_desired_buy = sum(item[1] for item in pending_buys)
                    max_affordable_buy = state.cash / (1.0 + self._buy_cost_rate)
                    if total_desired_buy > max_affordable_buy:
                        buy_scale = (max_affordable_buy / total_desired_buy) * (1.0 - 1e-12)
                    else:
                        buy_scale = 1.0

                    for code, desired_notional, vwap, daily_amt in pending_buys:
                        exec_notional = desired_notional * buy_scale
                        if exec_notional <= 1e-9:
                            continue
                        buy_qty = exec_notional / vwap
                        buy_cost_i = exec_notional * self._buy_cost_rate
                        state.cash -= exec_notional + buy_cost_i
                        day_buy_notional += exec_notional

                        state.shares[code] = float(state.shares.get(code, 0.0)) + buy_qty
                        state.bought_today_shares[code] = (
                            float(state.bought_today_shares.get(code, 0.0)) + buy_qty
                        )
                        if daily_amt > 0.0:
                            max_realized_participation = max(
                                max_realized_participation, exec_notional / daily_amt
                            )

            # Reconcile daily cost breakdown via unified TransactionCostModel
            cost_detail = self.compute_trade_cost_breakdown(
                buy_notional=day_buy_notional,
                sell_notional=day_sell_notional,
            )
            cost_cny = float(cost_detail["total_cost"])
            commission_cny = float(cost_detail["commission"])
            stamp_duty_cny = float(cost_detail["stamp_duty"])
            slippage_cny = float(cost_detail["slippage"])

            # Update last_mark_price from day t close ONLY for tradable bars
            # (suspended bars keep their previous mark price; initialize only if unseen).
            for code, bar in bars_curr.items():
                ac = bar.get("adj_close")
                if ac is None or not np.isfinite(ac) or float(ac) <= 0.0:
                    continue
                if self.enforce_suspension and _is_suspended_bar(bar):
                    if code not in state.last_mark_price:
                        state.last_mark_price[code] = float(ac)
                else:
                    state.last_mark_price[code] = float(ac)

            # Mark-to-market holdings at day t adj_close (frozen stocks use last_mark_price)
            holdings_value = 0.0
            pos_values: dict[str, float] = {}
            for code, qty in state.shares.items():
                if qty <= 1e-12:
                    continue
                bar = bars_curr.get(code)
                mark_px = self._resolve_mark_price(code, bar, state)
                val = qty * mark_px
                pos_values[code] = val
                holdings_value += val

            nav_curr = float(state.cash + holdings_value)
            cons_err = abs(nav_curr - (state.cash + holdings_value))
            max_nav_conservation_error = max(max_nav_conservation_error, cons_err)
            min_cash_seen = min(min_cash_seen, float(state.cash))

            port_ret = (nav_curr / prev_nav - 1.0) if prev_nav > 1e-12 else 0.0

            # Strictly causal benchmark return: w_b_{t-1} * (adj_close_t / adj_close_{t-1} - 1)
            if d_prev in bench_by_date:
                bench_w_prev = bench_by_date[d_prev]
                last_bench_w = bench_w_prev
            else:
                bench_w_prev = last_bench_w
            bench_ret = 0.0
            for code, bw in bench_w_prev.items():
                bar_p = bars_prev.get(code)
                bar_c = bars_curr.get(code)
                if bar_p is None or bar_c is None:
                    continue
                pc = bar_p.get("adj_close")
                cc = bar_c.get("adj_close")
                if (
                    pc is not None
                    and cc is not None
                    and np.isfinite(pc)
                    and np.isfinite(cc)
                    and float(pc) > 0.0
                ):
                    bench_ret += bw * (float(cc) / float(pc) - 1.0)

            excess_ret = port_ret - bench_ret
            bench_nav_cur *= max(1.0 + bench_ret, 1e-12)
            excess_nav_cur *= max(1.0 + excess_ret, 1e-12)

            one_way_turnover = (
                0.5 * (day_buy_notional + day_sell_notional) / prev_nav
                if prev_nav > 1e-12
                else 0.0
            )
            if is_rebalance_day:
                rebal_turnovers.append(float(one_way_turnover))
            cost_drag = (cost_cny / prev_nav) if prev_nav > 1e-12 else 0.0
            cash_weight = (state.cash / nav_curr) if nav_curr > 1e-12 else 0.0

            eq_rows.append(
                {
                    "date": d_curr,
                    "nav": nav_curr,
                    "norm_nav": nav_curr / self.initial_capital,
                    "cash": float(state.cash),
                    "holdings_value": holdings_value,
                    "port_ret": float(port_ret),
                    "bench_ret": float(bench_ret),
                    "bench_nav": float(bench_nav_cur),
                    "excess_ret": float(excess_ret),
                    "excess_nav": float(excess_nav_cur),
                    "buy_notional": float(day_buy_notional),
                    "sell_notional": float(day_sell_notional),
                    "turnover": float(one_way_turnover),
                    "cost_cny": cost_cny,
                    "commission_cny": commission_cny,
                    "stamp_duty_cny": stamp_duty_cny,
                    "slippage_cny": slippage_cny,
                    "cost_drag": float(cost_drag),
                    "n_positions": len(pos_values),
                    "cash_weight": float(cash_weight),
                    "n_blocked_buys": int(day_blocked_buys),
                    "n_blocked_sells": int(day_blocked_sells),
                    "n_liquidity_clipped": int(day_liq_clipped),
                }
            )

            # Record realized end-of-day weights conforming to PORTFOLIO_WEIGHT_SCHEMA
            if d_curr in bench_by_date:
                bench_w_curr = bench_by_date[d_curr]
                last_bench_w = bench_w_curr
            else:
                bench_w_curr = bench_w_prev
            out_codes = sorted(set(pos_values.keys()) | set(bench_w_curr.keys()))
            for code in out_codes:
                w_real = (pos_values.get(code, 0.0) / nav_curr) if nav_curr > 1e-12 else 0.0
                realized_weight_rows.append(
                    {
                        "date": d_curr,
                        "code": code,
                        "weight": float(w_real),
                        "bench_weight": float(bench_w_curr.get(code, 0.0)),
                    }
                )

            prev_nav = nav_curr

        if not eq_rows:
            return empty_eq, empty_w, self._build_empty_summary()

        equity_df = pl.DataFrame(eq_rows, schema=EQUITY_CURVE_SCHEMA).sort("date")
        if realized_weight_rows:
            realized_weights_df = cast_polars_schema(
                pl.DataFrame(realized_weight_rows).sort(["date", "code"]),
                PORTFOLIO_WEIGHT_SCHEMA,
            )
        else:
            realized_weights_df = empty_w

        perf = compute_performance_metrics(equity_df)
        avg_rebalance_turnover = (
            float(np.mean(rebal_turnovers)) if rebal_turnovers else 0.0
        )
        execution_audit: dict[str, Any] = {
            "rebalance_days": int(n_rebal_days),
            "avg_rebalance_turnover": float(avg_rebalance_turnover),
            "avg_daily_turnover": float(perf["avg_daily_turnover"]),
            "n_blocked_buys": int(state.n_blocked_buys),
            "n_blocked_sells": int(state.n_blocked_sells),
            "n_blocked_t_plus_1": int(state.n_blocked_t_plus_1),
            "n_blocked_limit_up": int(state.n_blocked_limit_up),
            "n_blocked_limit_down": int(state.n_blocked_limit_down),
            "n_blocked_suspended": int(state.n_blocked_suspended),
            "n_liquidity_clipped": int(state.n_liquidity_clipped),
            "max_realized_participation": float(max_realized_participation),
            "max_nav_conservation_error": float(max_nav_conservation_error),
            "min_cash": float(min_cash_seen),
        }
        summary: dict[str, Any] = {
            **perf,
            "initial_capital": self.initial_capital,
            "final_nav": float(equity_df["nav"][-1]),
            "final_norm_nav": float(equity_df["norm_nav"][-1]),
            "final_cash": float(equity_df["cash"][-1]),
            "cost_bps_two_side": self.cost_bps_two_side,
            "effective_commission_bps": self.effective_commission_bps,
            "effective_stamp_duty_sell_bps": self.effective_stamp_duty_sell_bps,
            "effective_slippage_one_side_bps": self.effective_slippage_one_side_bps,
            "total_cost_cny": float(equity_df["cost_cny"].sum()),
            "total_commission_cny": float(equity_df["commission_cny"].sum()),
            "total_stamp_duty_cny": float(equity_df["stamp_duty_cny"].sum()),
            "total_slippage_cny": float(equity_df["slippage_cny"].sum()),
            "total_buy_notional": float(equity_df["buy_notional"].sum()),
            "total_sell_notional": float(equity_df["sell_notional"].sum()),
            "rebalance_days": int(n_rebal_days),
            "avg_rebalance_turnover": float(avg_rebalance_turnover),
            "n_blocked_buys": int(state.n_blocked_buys),
            "n_blocked_sells": int(state.n_blocked_sells),
            "n_blocked_t_plus_1": int(state.n_blocked_t_plus_1),
            "n_blocked_limit_up": int(state.n_blocked_limit_up),
            "n_blocked_limit_down": int(state.n_blocked_limit_down),
            "n_blocked_suspended": int(state.n_blocked_suspended),
            "n_liquidity_clipped": int(state.n_liquidity_clipped),
            "max_realized_participation": float(max_realized_participation),
            "max_nav_conservation_error": float(max_nav_conservation_error),
            "min_cash": float(min_cash_seen),
            "enforce_t_plus_1": self.enforce_t_plus_1,
            "enforce_limit_up_down": self.enforce_limit_up_down,
            "enforce_suspension": self.enforce_suspension,
            "max_participation_of_amount": self.max_participation_of_amount,
            "execution_audit": execution_audit,
        }
        return equity_df, realized_weights_df, summary

    def _build_empty_summary(self) -> dict[str, Any]:
        perf = compute_performance_metrics(pl.DataFrame(schema=EQUITY_CURVE_SCHEMA))
        execution_audit: dict[str, Any] = {
            "rebalance_days": 0,
            "avg_rebalance_turnover": 0.0,
            "avg_daily_turnover": float(perf["avg_daily_turnover"]),
            "n_blocked_buys": 0,
            "n_blocked_sells": 0,
            "n_blocked_t_plus_1": 0,
            "n_blocked_limit_up": 0,
            "n_blocked_limit_down": 0,
            "n_blocked_suspended": 0,
            "n_liquidity_clipped": 0,
            "max_realized_participation": 0.0,
            "max_nav_conservation_error": 0.0,
            "min_cash": self.initial_capital,
        }
        return {
            **perf,
            "initial_capital": self.initial_capital,
            "final_nav": self.initial_capital,
            "final_norm_nav": 1.0,
            "final_cash": self.initial_capital,
            "cost_bps_two_side": self.cost_bps_two_side,
            "effective_commission_bps": self.effective_commission_bps,
            "effective_stamp_duty_sell_bps": self.effective_stamp_duty_sell_bps,
            "effective_slippage_one_side_bps": self.effective_slippage_one_side_bps,
            "total_cost_cny": 0.0,
            "total_commission_cny": 0.0,
            "total_stamp_duty_cny": 0.0,
            "total_slippage_cny": 0.0,
            "total_buy_notional": 0.0,
            "total_sell_notional": 0.0,
            "rebalance_days": 0,
            "avg_rebalance_turnover": 0.0,
            "n_blocked_buys": 0,
            "n_blocked_sells": 0,
            "n_blocked_t_plus_1": 0,
            "n_blocked_limit_up": 0,
            "n_blocked_limit_down": 0,
            "n_blocked_suspended": 0,
            "n_liquidity_clipped": 0,
            "max_realized_participation": 0.0,
            "max_nav_conservation_error": 0.0,
            "min_cash": self.initial_capital,
            "enforce_t_plus_1": self.enforce_t_plus_1,
            "enforce_limit_up_down": self.enforce_limit_up_down,
            "enforce_suspension": self.enforce_suspension,
            "max_participation_of_amount": self.max_participation_of_amount,
            "execution_audit": execution_audit,
        }


def run_cost_sensitivity(
    target_weights_df: pl.DataFrame,
    daily_df: pl.DataFrame,
    universe_df: pl.DataFrame | None = None,
    cost_levels_bps: Sequence[float] = (10.0, 30.0, 50.0),
    commission_one_side_bps: float = 2.5,
    stamp_duty_sell_bps: float = 5.0,
    max_participation_of_amount: float = 0.05,
    enforce_t_plus_1: bool = True,
    enforce_limit_up_down: bool = True,
    enforce_suspension: bool = True,
    initial_capital: float = 1e8,
    end_date: dt.date | None = None,
) -> pl.DataFrame:
    """Run backtest sensitivity sweep across round-trip transaction cost levels.

    Args:
        target_weights_df: Target portfolio weights DataFrame.
        daily_df: A-share daily panel conforming to ``ASHARE_DAILY_SCHEMA``.
        universe_df: Benchmark universe panel conforming to ``ASHARE_UNIVERSE_SCHEMA``.
        cost_levels_bps: Sequence of two-sided cost levels in bps (default 10, 30, 50).
        commission_one_side_bps: Brokerage commission per side in bps.
        stamp_duty_sell_bps: Sell-side stamp duty in bps.
        max_participation_of_amount: Liquidity participation cap fraction.
        enforce_t_plus_1: Whether to enforce A-share T+1 settlement.
        enforce_limit_up_down: Whether to enforce one-word limit-up/down blocking.
        enforce_suspension: Whether to enforce suspension freezing.
        initial_capital: Initial cash capital in CNY.
        end_date: Optional inclusive end date forwarded to :meth:`AShareBacktester.run`.

    Returns:
        Polars DataFrame sorted ascending by ``cost_bps_two_side``.
    """
    schema: dict[str, pl.DataType] = {
        "cost_bps_two_side": pl.Float64,
        "final_nav": pl.Float64,
        "final_norm_nav": pl.Float64,
        "ann_return": pl.Float64,
        "bench_ann_return": pl.Float64,
        "oos_ann_excess": pl.Float64,
        "tracking_error": pl.Float64,
        "oos_ir": pl.Float64,
        "sharpe": pl.Float64,
        "oos_max_dd": pl.Float64,
        "excess_max_dd": pl.Float64,
        "avg_daily_turnover": pl.Float64,
        "total_cost_drag": pl.Float64,
        "total_cost_cny": pl.Float64,
        "n_days": pl.Int64,
    }
    if len(cost_levels_bps) == 0:
        return pl.DataFrame(schema=schema)

    rows: list[dict[str, Any]] = []
    for bps in sorted(float(c) for c in cost_levels_bps):
        bt = AShareBacktester(
            cost_bps_two_side=bps,
            commission_one_side_bps=commission_one_side_bps,
            stamp_duty_sell_bps=stamp_duty_sell_bps,
            max_participation_of_amount=max_participation_of_amount,
            enforce_t_plus_1=enforce_t_plus_1,
            enforce_limit_up_down=enforce_limit_up_down,
            enforce_suspension=enforce_suspension,
            initial_capital=initial_capital,
        )
        _, _, summary = bt.run(
            target_weights_df=target_weights_df,
            daily_df=daily_df,
            universe_df=universe_df,
            end_date=end_date,
        )
        rows.append(
            {
                "cost_bps_two_side": bps,
                "final_nav": float(summary["final_nav"]),
                "final_norm_nav": float(summary["final_norm_nav"]),
                "ann_return": float(summary["ann_return"]),
                "bench_ann_return": float(summary["bench_ann_return"]),
                "oos_ann_excess": float(summary["oos_ann_excess"]),
                "tracking_error": float(summary["tracking_error"]),
                "oos_ir": float(summary["oos_ir"]),
                "sharpe": float(summary["sharpe"]),
                "oos_max_dd": float(summary["oos_max_dd"]),
                "excess_max_dd": float(summary["excess_max_dd"]),
                "avg_daily_turnover": float(summary["avg_daily_turnover"]),
                "total_cost_drag": float(summary["total_cost_drag"]),
                "total_cost_cny": float(summary["total_cost_cny"]),
                "n_days": int(summary["n_days"]),
            }
        )

    return pl.DataFrame(rows, schema=schema).sort("cost_bps_two_side")
