"""End-to-end A-share backtest, performance, cost sensitivity, Barra attribution & IC runner."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Any

import polars as pl

from alphalob.analytics.barra import STYLE_FACTORS, run_barra_attribution
from alphalob.analytics.ic import (
    compute_ic_decay,
    compute_ic_series,
    compute_quantile_backtest,
    summarize_ic,
)
from alphalob.analytics.perf import compute_performance_metrics
from alphalob.backtest.ashare_bt import AShareBacktester, run_cost_sensitivity


def _select_pred_model_slice(
    pred_df: pl.DataFrame,
    model: str | None = None,
) -> pl.DataFrame:
    """Filter ``pred_df`` to a single model if multiple models exist in a ``model`` column."""
    if "model" not in pred_df.columns or pred_df.is_empty():
        return pred_df
    unique_models = sorted(pred_df["model"].drop_nulls().unique().to_list())
    if len(unique_models) <= 1:
        return pred_df
    if model is not None:
        return pred_df.filter(pl.col("model") == model)
    chosen = "ensemble" if "ensemble" in unique_models else unique_models[0]
    return pred_df.filter(pl.col("model") == chosen)


def run_full_backtest_and_attribution(
    target_weights_df: pl.DataFrame,
    daily_df: pl.DataFrame,
    universe_df: pl.DataFrame | None = None,
    pred_df: pl.DataFrame | None = None,
    cfg: Mapping[str, Any] | None = None,
    initial_capital: float = 1e8,
    model: str | None = None,
    end_date: dt.date | None = None,
) -> dict[str, Any]:
    """Run A-share backtest, performance metrics, cost sensitivity, Barra attribution & IC suite.

    Args:
        target_weights_df: Target portfolio weights DataFrame (``date``, ``code``, ``weight``).
        daily_df: A-share daily market panel conforming to ``ASHARE_DAILY_SCHEMA``.
        universe_df: Benchmark universe panel conforming to ``ASHARE_UNIVERSE_SCHEMA``.
        pred_df: Optional cross-sectional predictions DataFrame (``PREDICTION_SCHEMA`` or
            ``date``, ``code``, ``pred``, optional ``label``) for IC, IC decay & quintile analysis.
        cfg: Optional configuration mapping (e.g. loaded ``configs/portfolio.yaml``).
        initial_capital: Starting cash capital in CNY (default ``1e8``).
        model: Optional model filter when ``pred_df`` contains multiple models.
        end_date: Optional inclusive end date forwarded to :meth:`AShareBacktester.run`
            and :func:`run_cost_sensitivity` so sparse/weekly portfolios mark to market
            through ``end_date``.

    Returns:
        Dictionary containing:
        - ``equity_df``: Daily backtest equity & PnL DataFrame.
        - ``realized_weights_df``: End-of-day realized portfolio weights (``PORTFOLIO_WEIGHT_SCHEMA``).
        - ``backtest_summary``: Combined performance + execution audit dictionary.
        - ``performance``: Dictionary from :func:`compute_performance_metrics`.
        - ``barra_daily_df``: Daily CNE-like Barra-style attribution DataFrame.
        - ``barra_summary``: Cumulative Barra attribution summary including disclosure.
        - ``cost_sensitivity_df``: Cost sensitivity sweep DataFrame across bps levels.
        - ``ic_series_df``, ``ic_summary``, ``ic_decay_df``, ``quantile_daily_df``,
          ``quantile_summary_df`` (populated when ``pred_df`` is provided, else ``None``).
    """
    cfg_map: Mapping[str, Any] = cfg if isinstance(cfg, Mapping) else {}
    bt_cfg: Mapping[str, Any] = cfg_map.get("backtest", cfg_map)
    barra_cfg: Mapping[str, Any] = cfg_map.get("barra_attribution", {})

    cost_bps_two_side = float(bt_cfg.get("cost_bps_two_side", 30.0))
    commission_one_side_bps = float(bt_cfg.get("commission_one_side_bps", 2.5))
    stamp_duty_sell_bps = float(bt_cfg.get("stamp_duty_sell_bps", 5.0))
    max_participation = float(bt_cfg.get("max_participation_of_amount", 0.05))
    enforce_t_plus_1 = bool(bt_cfg.get("enforce_t_plus_1", True))
    enforce_limit_up_down = bool(bt_cfg.get("enforce_limit_up_down", True))
    enforce_suspension = bool(bt_cfg.get("enforce_suspension", True))
    cost_levels = tuple(
        float(c) for c in bt_cfg.get("cost_sensitivity_bps", (10.0, 30.0, 50.0))
    )
    style_factors = tuple(barra_cfg.get("style_factors", STYLE_FACTORS))

    backtester = AShareBacktester(
        cost_bps_two_side=cost_bps_two_side,
        commission_one_side_bps=commission_one_side_bps,
        stamp_duty_sell_bps=stamp_duty_sell_bps,
        max_participation_of_amount=max_participation,
        enforce_t_plus_1=enforce_t_plus_1,
        enforce_limit_up_down=enforce_limit_up_down,
        enforce_suspension=enforce_suspension,
        initial_capital=initial_capital,
    )

    equity_df, realized_weights_df, backtest_summary = backtester.run(
        target_weights_df=target_weights_df,
        daily_df=daily_df,
        universe_df=universe_df,
        end_date=end_date,
    )
    performance = compute_performance_metrics(equity_df)

    barra_daily_df, barra_summary = run_barra_attribution(
        weights_df=realized_weights_df,
        daily_df=daily_df,
        style_factors=style_factors,
    )

    cost_sensitivity_df = run_cost_sensitivity(
        target_weights_df=target_weights_df,
        daily_df=daily_df,
        universe_df=universe_df,
        cost_levels_bps=cost_levels,
        commission_one_side_bps=commission_one_side_bps,
        stamp_duty_sell_bps=stamp_duty_sell_bps,
        max_participation_of_amount=max_participation,
        enforce_t_plus_1=enforce_t_plus_1,
        enforce_limit_up_down=enforce_limit_up_down,
        enforce_suspension=enforce_suspension,
        initial_capital=initial_capital,
        end_date=end_date,
    )

    ic_series_df: pl.DataFrame | None = None
    ic_summary: dict[str, float | int] | None = None
    ic_decay_df: pl.DataFrame | None = None
    quantile_daily_df: pl.DataFrame | None = None
    quantile_summary_df: pl.DataFrame | None = None

    if pred_df is not None and not pred_df.is_empty():
        pred_slice = _select_pred_model_slice(pred_df, model=model)
        if "label" in pred_slice.columns:
            ic_series_df = compute_ic_series(pred_slice, pred_col="pred", label_col="label")
            ic_summary = summarize_ic(ic_series_df)
            quantile_daily_df, quantile_summary_df = compute_quantile_backtest(
                pred_slice,
                pred_col="pred",
                ret_col="label",
                n_quantiles=5,
            )

        if "adj_vwap" in pred_slice.columns:
            decay_panel = pred_slice
        elif "adj_vwap" in daily_df.columns:
            decay_panel = pred_slice.with_columns(
                [pl.col("date").cast(pl.Date), pl.col("code").cast(pl.Utf8)]
            ).join(
                daily_df.select(
                    [
                        pl.col("date").cast(pl.Date),
                        pl.col("code").cast(pl.Utf8),
                        pl.col("adj_vwap").cast(pl.Float64),
                    ]
                ),
                on=["date", "code"],
                how="inner",
            )
        else:
            decay_panel = pl.DataFrame()

        if not decay_panel.is_empty():
            ic_decay_df = compute_ic_decay(
                decay_panel,
                pred_col="pred",
                price_col="adj_vwap",
                horizons=(1, 5, 10, 20),
            )

    return {
        "equity_df": equity_df,
        "realized_weights_df": realized_weights_df,
        "backtest_summary": backtest_summary,
        "performance": performance,
        "barra_daily_df": barra_daily_df,
        "barra_summary": barra_summary,
        "cost_sensitivity_df": cost_sensitivity_df,
        "ic_series_df": ic_series_df,
        "ic_summary": ic_summary,
        "ic_decay_df": ic_decay_df,
        "quantile_daily_df": quantile_daily_df,
        "quantile_summary_df": quantile_summary_df,
    }
