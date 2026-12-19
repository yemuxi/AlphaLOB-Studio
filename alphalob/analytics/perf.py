"""Portfolio performance and risk analytics for AlphaLOB-Studio.

Conventions:
- ``ann_return``, ``bench_ann_return``, and ``oos_ann_excess`` are geometric annualized
  returns: ``final_nav ** (annualization / n_days) - 1.0`` where each NAV curve starts at 1.0
  prior to day 0.
- ``oos_max_dd`` and ``excess_max_dd`` are reported as non-negative magnitudes (e.g., ``0.12``
  for a 12% peak-to-trough drawdown), matching ``alphalob.models.ensemble`` conventions.
- ``oos_ir = mean(excess_ret) / std(excess_ret, ddof=1) * sqrt(annualization)``.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _compute_max_drawdown(returns: np.ndarray) -> float:
    """Compute non-negative maximum peak-to-trough drawdown from a daily return series."""
    if returns.size == 0:
        return 0.0
    wealth = np.empty(returns.size + 1, dtype=np.float64)
    wealth[0] = 1.0
    wealth[1:] = np.cumprod(np.maximum(1.0 + returns, 1e-12))
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = wealth / np.maximum(running_peak, 1e-12) - 1.0
    min_dd = float(np.min(drawdowns))
    return float(max(0.0, -min_dd))


def _annualized_from_nav(final_nav: float, n_days: int, annualization: int) -> float:
    """Compute annualized geometric return from final cumulative NAV (base = 1.0)."""
    if n_days <= 0:
        return 0.0
    if final_nav <= 0.0 or not np.isfinite(final_nav):
        return -1.0
    return float(final_nav ** (float(annualization) / float(n_days)) - 1.0)


def compute_performance_metrics(
    equity_df: pl.DataFrame,
    annualization: int = 252,
) -> dict[str, float | int]:
    """Compute institutional portfolio & excess-return performance metrics.

    Accepts an equity curve DataFrame (such as the output of ``AShareBacktester.run``).
    Recognizes ``port_ret``, ``bench_ret``, ``excess_ret``, ``excess_nav``, ``nav``,
    ``bench_nav``, ``turnover``, and ``cost_drag``; falls back cleanly to deriving returns
    from NAV columns when return columns are absent.

    Args:
        equity_df: Daily backtest equity curve DataFrame sorted by date.
        annualization: Trading days per year (default 252).

    Returns:
        Dictionary containing:
        ``ann_return``, ``bench_ann_return``, ``oos_ann_excess``, ``tracking_error``,
        ``oos_ir``, ``sharpe``, ``oos_max_dd``, ``excess_max_dd``, ``calmar``,
        ``win_rate``, ``avg_daily_turnover``, ``total_cost_drag``, ``n_days``.
    """
    if annualization <= 0:
        raise ValueError(f"annualization must be > 0, got {annualization}")

    zero_metrics: dict[str, float | int] = {
        "ann_return": 0.0,
        "bench_ann_return": 0.0,
        "oos_ann_excess": 0.0,
        "tracking_error": 0.0,
        "oos_ir": 0.0,
        "sharpe": 0.0,
        "oos_max_dd": 0.0,
        "excess_max_dd": 0.0,
        "calmar": 0.0,
        "win_rate": 0.0,
        "avg_daily_turnover": 0.0,
        "total_cost_drag": 0.0,
        "n_days": 0,
    }
    if equity_df.is_empty():
        return zero_metrics

    df = equity_df.sort("date") if "date" in equity_df.columns else equity_df
    n_days = int(df.height)

    # 1. Portfolio daily returns
    if "port_ret" in df.columns:
        port_ret = df["port_ret"].cast(pl.Float64).to_numpy()
    elif "nav" in df.columns:
        nav_arr = df["nav"].cast(pl.Float64).to_numpy()
        port_ret = np.zeros(n_days, dtype=np.float64)
        if n_days >= 2:
            port_ret[1:] = nav_arr[1:] / np.maximum(nav_arr[:-1], 1e-12) - 1.0
    else:
        raise ValueError("equity_df must contain either 'port_ret' or 'nav'")
    port_ret = np.where(np.isfinite(port_ret), port_ret, 0.0)

    # 2. Benchmark daily returns
    if "bench_ret" in df.columns:
        bench_ret = df["bench_ret"].cast(pl.Float64).to_numpy()
    elif "bench_nav" in df.columns:
        bnav = df["bench_nav"].cast(pl.Float64).to_numpy()
        bench_ret = np.zeros(n_days, dtype=np.float64)
        if n_days >= 2:
            bench_ret[1:] = bnav[1:] / np.maximum(bnav[:-1], 1e-12) - 1.0
    else:
        bench_ret = np.zeros(n_days, dtype=np.float64)
    bench_ret = np.where(np.isfinite(bench_ret), bench_ret, 0.0)

    # 3. Excess daily returns & excess NAV
    if "excess_ret" in df.columns:
        excess_ret = df["excess_ret"].cast(pl.Float64).to_numpy()
        excess_ret = np.where(np.isfinite(excess_ret), excess_ret, 0.0)
    else:
        excess_ret = port_ret - bench_ret

    port_cum_nav = float(np.prod(np.maximum(1.0 + port_ret, 1e-12)))
    bench_cum_nav = float(np.prod(np.maximum(1.0 + bench_ret, 1e-12)))

    if "excess_nav" in df.columns:
        ex_nav_arr = df["excess_nav"].cast(pl.Float64).to_numpy()
        ex_nav_arr = np.where(np.isfinite(ex_nav_arr), ex_nav_arr, 1.0)
        # Rebase cleanly if excess_nav did not start at 1.0*(1+excess_ret[0])
        base_ex = ex_nav_arr[0] / max(1.0 + float(excess_ret[0]), 1e-12)
        excess_cum_nav = float(ex_nav_arr[-1] / base_ex) if base_ex > 1e-12 else float(ex_nav_arr[-1])
    else:
        excess_cum_nav = float(np.prod(np.maximum(1.0 + excess_ret, 1e-12)))

    ann_return = _annualized_from_nav(port_cum_nav, n_days, annualization)
    bench_ann_return = _annualized_from_nav(bench_cum_nav, n_days, annualization)
    oos_ann_excess = _annualized_from_nav(excess_cum_nav, n_days, annualization)

    sqrt_ann = float(np.sqrt(float(annualization)))
    if n_days >= 2:
        port_std = float(np.std(port_ret, ddof=1))
        ex_std = float(np.std(excess_ret, ddof=1))
    else:
        port_std = 0.0
        ex_std = 0.0

    tracking_error = float(ex_std * sqrt_ann)
    oos_ir = float(np.mean(excess_ret) / ex_std * sqrt_ann) if ex_std > 1e-12 else 0.0
    sharpe = float(np.mean(port_ret) / port_std * sqrt_ann) if port_std > 1e-12 else 0.0

    oos_max_dd = _compute_max_drawdown(port_ret)
    excess_max_dd = _compute_max_drawdown(excess_ret)
    calmar = float(ann_return / oos_max_dd) if oos_max_dd > 1e-12 else 0.0
    win_rate = float(np.mean(excess_ret > 0.0))

    if "turnover" in df.columns:
        to_arr = df["turnover"].cast(pl.Float64).to_numpy()
        to_arr = np.where(np.isfinite(to_arr), to_arr, 0.0)
        avg_daily_turnover = float(np.mean(to_arr))
    else:
        avg_daily_turnover = 0.0

    if "cost_drag" in df.columns:
        cd_arr = df["cost_drag"].cast(pl.Float64).to_numpy()
        cd_arr = np.where(np.isfinite(cd_arr), cd_arr, 0.0)
        total_cost_drag = float(np.sum(cd_arr))
    else:
        total_cost_drag = 0.0

    return {
        "ann_return": ann_return,
        "bench_ann_return": bench_ann_return,
        "oos_ann_excess": oos_ann_excess,
        "tracking_error": tracking_error,
        "oos_ir": oos_ir,
        "sharpe": sharpe,
        "oos_max_dd": oos_max_dd,
        "excess_max_dd": excess_max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "avg_daily_turnover": avg_daily_turnover,
        "total_cost_drag": total_cost_drag,
        "n_days": n_days,
    }
