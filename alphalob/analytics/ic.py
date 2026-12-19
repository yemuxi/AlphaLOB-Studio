"""Cross-sectional IC, IC decay, and quantile backtest analytics for AlphaLOB-Studio."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import rankdata


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson correlation safely, returning None on zero variance or tiny sample."""
    if x.size < 2 or y.size < 2:
        return None
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
    if not np.isfinite(denom) or denom <= 1e-15:
        return None
    val = float(np.dot(xc, yc) / denom)
    return float(np.clip(val, -1.0, 1.0)) if np.isfinite(val) else None


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Spearman rank correlation with average tie-handling."""
    if x.size < 2 or y.size < 2:
        return None
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    return _safe_pearson(rx, ry)


def compute_ic_series(
    df: pl.DataFrame,
    pred_col: str = "pred",
    label_col: str = "label",
    date_col: str = "date",
    min_obs: int = 3,
) -> pl.DataFrame:
    """Compute daily cross-sectional Spearman RankIC and Pearson IC.

    Args:
        df: Cross-sectional panel containing at least ``date_col``, ``pred_col``, and ``label_col``.
        pred_col: Prediction / signal column name.
        label_col: Realized forward return / label column name.
        date_col: Date column name.
        min_obs: Minimum number of finite cross-sectional pairs required on a date.

    Returns:
        Polars DataFrame sorted by ``date_col`` with columns:
        ``[date_col, "rank_ic", "pearson_ic", "n_obs"]``.
    """
    for col in (date_col, pred_col, label_col):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in DataFrame")

    date_dtype = df.schema[date_col]
    empty_schema: dict[str, pl.DataType] = {
        date_col: date_dtype,
        "rank_ic": pl.Float64,
        "pearson_ic": pl.Float64,
        "n_obs": pl.Int64,
    }
    if df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    clean = (
        df.select(
            [
                pl.col(date_col),
                pl.col(pred_col).cast(pl.Float64).alias("_pred"),
                pl.col(label_col).cast(pl.Float64).alias("_label"),
            ]
        )
        .filter(
            pl.col(date_col).is_not_null()
            & pl.col("_pred").is_finite()
            & pl.col("_label").is_finite()
        )
        .sort(date_col)
    )
    if clean.is_empty():
        return pl.DataFrame(schema=empty_schema)

    rows: list[dict[str, Any]] = []
    for (date_val,), grp in clean.group_by([date_col], maintain_order=True):
        preds = grp["_pred"].to_numpy()
        labels = grp["_label"].to_numpy()
        n_obs = int(preds.size)
        if n_obs < min_obs:
            rank_ic: float | None = None
            pearson_ic: float | None = None
        else:
            rank_ic = _safe_spearman(preds, labels)
            pearson_ic = _safe_pearson(preds, labels)
        rows.append(
            {
                date_col: date_val,
                "rank_ic": rank_ic,
                "pearson_ic": pearson_ic,
                "n_obs": n_obs,
            }
        )

    return pl.DataFrame(rows, schema=empty_schema).sort(date_col)


def summarize_ic(
    ic_df: pl.DataFrame,
    rank_ic_col: str = "rank_ic",
    pearson_ic_col: str = "pearson_ic",
) -> dict[str, float | int]:
    """Summarize daily IC series into mean, std, ICIR, t-stat, positive ratio, and n_days.

    Args:
        ic_df: Output of :func:`compute_ic_series`.
        rank_ic_col: Column containing daily Spearman RankIC values.
        pearson_ic_col: Optional column containing daily Pearson IC values.

    Returns:
        Dictionary with keys ``mean_rankic``, ``std_rankic``, ``icir``, ``t_stat``,
        ``positive_ratio``, ``n_days`` (plus ``mean_pearson_ic`` and ``pearson_icir``
        when ``pearson_ic_col`` is present).
    """
    if rank_ic_col not in ic_df.columns:
        raise ValueError(f"Missing required column '{rank_ic_col}' in ic_df")

    raw_rank = (
        ic_df.select(pl.col(rank_ic_col).cast(pl.Float64))
        .filter(pl.col(rank_ic_col).is_finite())
        .to_series()
        .to_numpy()
    )
    n_days = int(raw_rank.size)
    if n_days == 0:
        out: dict[str, float | int] = {
            "mean_rankic": 0.0,
            "std_rankic": 0.0,
            "icir": 0.0,
            "t_stat": 0.0,
            "positive_ratio": 0.0,
            "n_days": 0,
        }
        if pearson_ic_col in ic_df.columns:
            out["mean_pearson_ic"] = 0.0
            out["pearson_icir"] = 0.0
        return out

    mean_rankic = float(np.mean(raw_rank))
    std_rankic = float(np.std(raw_rank, ddof=1)) if n_days >= 2 else 0.0
    if n_days >= 2 and std_rankic > 1e-12:
        icir = float(mean_rankic / std_rankic)
        t_stat = float(icir * np.sqrt(float(n_days)))
    else:
        icir = 0.0
        t_stat = 0.0
    positive_ratio = float(np.mean(raw_rank > 0.0))

    summary: dict[str, float | int] = {
        "mean_rankic": mean_rankic,
        "std_rankic": std_rankic,
        "icir": icir,
        "t_stat": t_stat,
        "positive_ratio": positive_ratio,
        "n_days": n_days,
    }

    if pearson_ic_col in ic_df.columns:
        raw_p = (
            ic_df.select(pl.col(pearson_ic_col).cast(pl.Float64))
            .filter(pl.col(pearson_ic_col).is_finite())
            .to_series()
            .to_numpy()
        )
        if raw_p.size > 0:
            mean_p = float(np.mean(raw_p))
            std_p = float(np.std(raw_p, ddof=1)) if raw_p.size >= 2 else 0.0
            summary["mean_pearson_ic"] = mean_p
            summary["pearson_icir"] = float(mean_p / std_p) if std_p > 1e-12 else 0.0
        else:
            summary["mean_pearson_ic"] = 0.0
            summary["pearson_icir"] = 0.0

    return summary


def compute_ic_decay(
    panel_df: pl.DataFrame,
    pred_col: str = "pred",
    price_col: str = "adj_vwap",
    horizons: Sequence[int] = (1, 5, 10, 20),
    date_col: str = "date",
    code_col: str = "code",
    entry_delay: int = 1,
    min_obs: int = 3,
) -> pl.DataFrame:
    """Compute causal forward-return IC decay across multiple holding horizons.

    Alignment convention (matching next-day VWAP execution):
        A signal observed at day ``t`` enters at ``price_{t + entry_delay}`` and exits at
        ``price_{t + entry_delay + h}``, yielding forward return
        ``price_{t + entry_delay + h} / price_{t + entry_delay} - 1.0``.

    Args:
        panel_df: Panel containing ``date_col``, ``code_col``, ``pred_col``, and ``price_col``.
        pred_col: Signal / prediction column name.
        price_col: Execution price column (default ``"adj_vwap"``).
        horizons: Sequence of positive integer holding horizons in trading days.
        date_col: Date column name.
        code_col: Security identifier column name.
        entry_delay: Execution delay in trading days (default 1 = next-day execution).
        min_obs: Minimum valid cross-sectional observations per date.

    Returns:
        Polars DataFrame with one row per horizon sorted ascending by ``horizon``.
    """
    for col in (date_col, code_col, pred_col, price_col):
        if col not in panel_df.columns:
            raise ValueError(f"Missing required column '{col}' in panel_df")
    if entry_delay < 0:
        raise ValueError(f"entry_delay must be >= 0, got {entry_delay}")

    schema: dict[str, pl.DataType] = {
        "horizon": pl.Int64,
        "mean_rankic": pl.Float64,
        "std_rankic": pl.Float64,
        "icir": pl.Float64,
        "t_stat": pl.Float64,
        "positive_ratio": pl.Float64,
        "mean_pearson_ic": pl.Float64,
        "n_days": pl.Int64,
    }
    if panel_df.is_empty() or len(horizons) == 0:
        return pl.DataFrame(schema=schema)

    base = (
        panel_df.select([date_col, code_col, pred_col, price_col])
        .with_columns(
            [
                pl.col(pred_col).cast(pl.Float64),
                pl.col(price_col).cast(pl.Float64),
            ]
        )
        .sort([code_col, date_col])
    )

    entry_expr = (
        pl.col(price_col).shift(-entry_delay).over(code_col)
        if entry_delay > 0
        else pl.col(price_col)
    )

    records: list[dict[str, Any]] = []
    for h_raw in sorted({int(h) for h in horizons}):
        if h_raw <= 0:
            raise ValueError(f"Each horizon must be > 0, got {h_raw}")
        exit_expr = pl.col(price_col).shift(-(entry_delay + h_raw)).over(code_col)
        fwd_df = base.with_columns(
            [
                entry_expr.alias("_entry_px"),
                exit_expr.alias("_exit_px"),
            ]
        ).with_columns(
            pl.when(
                pl.col("_entry_px").is_finite()
                & pl.col("_exit_px").is_finite()
                & (pl.col("_entry_px") > 0.0)
                & (pl.col("_exit_px") > 0.0)
            )
            .then(pl.col("_exit_px") / pl.col("_entry_px") - 1.0)
            .otherwise(None)
            .alias("_fwd_ret")
        )
        ic_df = compute_ic_series(
            fwd_df,
            pred_col=pred_col,
            label_col="_fwd_ret",
            date_col=date_col,
            min_obs=min_obs,
        )
        stats = summarize_ic(ic_df)
        records.append(
            {
                "horizon": h_raw,
                "mean_rankic": float(stats["mean_rankic"]),
                "std_rankic": float(stats["std_rankic"]),
                "icir": float(stats["icir"]),
                "t_stat": float(stats["t_stat"]),
                "positive_ratio": float(stats["positive_ratio"]),
                "mean_pearson_ic": float(stats.get("mean_pearson_ic", 0.0)),
                "n_days": int(stats["n_days"]),
            }
        )

    return pl.DataFrame(records, schema=schema).sort("horizon")


def compute_quantile_backtest(
    df: pl.DataFrame,
    pred_col: str = "pred",
    ret_col: str = "label",
    n_quantiles: int = 5,
    date_col: str = "date",
    annualization: int = 252,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute cross-sectional equal-weight quantile backtest and monotonicity statistics.

    Stocks on each date are ranked cross-sectionally by ``pred_col`` and partitioned into
    ``n_quantiles`` buckets ``Q1`` (lowest signal) through ``Q{n_quantiles}`` (highest signal).

    Args:
        df: Panel DataFrame containing ``date_col``, ``pred_col``, and ``ret_col``.
        pred_col: Signal / prediction column.
        ret_col: Realized return / label column.
        n_quantiles: Number of quantiles (e.g., 5 for quintiles, 10 for deciles).
        date_col: Date column name.
        annualization: Trading days per year used for annualized return & Sharpe.

    Returns:
        Tuple ``(daily_df, summary_df)``:
        - ``daily_df``: daily equal-weight returns ``q1_ret .. q{N}_ret``,
          ``long_short_ret`` (``Q_top - Q_bottom``), and cumulative NAV curves
          ``q1_nav .. q{N}_nav``, ``long_short_nav``.
        - ``summary_df``: per-quantile summary with columns ``quantile`` (1..N), ``label``
          (``"Q1".."QN"``), ``mean_ret``, ``std_ret``, ``ann_ret``, ``cum_nav``, ``sharpe``,
          ``n_days``, ``monotonicity_spearman``, ``ls_mean_ret``, ``ls_cum_nav``, ``ls_sharpe``.
    """
    if n_quantiles < 2:
        raise ValueError(f"n_quantiles must be >= 2, got {n_quantiles}")
    for col in (date_col, pred_col, ret_col):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in DataFrame")

    date_dtype = df.schema[date_col]
    daily_schema: dict[str, pl.DataType] = {date_col: date_dtype}
    for q in range(1, n_quantiles + 1):
        daily_schema[f"q{q}_ret"] = pl.Float64
    daily_schema["long_short_ret"] = pl.Float64
    for q in range(1, n_quantiles + 1):
        daily_schema[f"q{q}_nav"] = pl.Float64
    daily_schema["long_short_nav"] = pl.Float64

    summary_schema: dict[str, pl.DataType] = {
        "quantile": pl.Int64,
        "label": pl.Utf8,
        "mean_ret": pl.Float64,
        "std_ret": pl.Float64,
        "ann_ret": pl.Float64,
        "cum_nav": pl.Float64,
        "sharpe": pl.Float64,
        "n_days": pl.Int64,
        "monotonicity_spearman": pl.Float64,
        "ls_mean_ret": pl.Float64,
        "ls_cum_nav": pl.Float64,
        "ls_sharpe": pl.Float64,
    }

    if df.is_empty():
        return pl.DataFrame(schema=daily_schema), pl.DataFrame(schema=summary_schema)

    clean = (
        df.select(
            [
                pl.col(date_col),
                pl.col(pred_col).cast(pl.Float64).alias("_pred"),
                pl.col(ret_col).cast(pl.Float64).alias("_ret"),
            ]
        )
        .filter(
            pl.col(date_col).is_not_null()
            & pl.col("_pred").is_finite()
            & pl.col("_ret").is_finite()
        )
        .sort(date_col)
    )
    if clean.is_empty():
        return pl.DataFrame(schema=daily_schema), pl.DataFrame(schema=summary_schema)

    dates_list: list[Any] = []
    q_ret_lists: list[list[float]] = [[] for _ in range(n_quantiles)]
    ls_ret_list: list[float] = []

    for (date_val,), grp in clean.group_by([date_col], maintain_order=True):
        preds = grp["_pred"].to_numpy()
        rets = grp["_ret"].to_numpy()
        n_obs = preds.size
        if n_obs < n_quantiles:
            continue
        # Rank cross-sectionally using average ties; map linearly to 0..n_quantiles-1
        ranks = rankdata(preds, method="average")
        buckets = np.floor((ranks - 1.0) * n_quantiles / float(n_obs)).astype(np.int64)
        buckets = np.clip(buckets, 0, n_quantiles - 1)

        day_q_rets = np.empty(n_quantiles, dtype=np.float64)
        valid_day = True
        for q_idx in range(n_quantiles):
            mask = buckets == q_idx
            if not np.any(mask):
                valid_day = False
                break
            day_q_rets[q_idx] = float(np.mean(rets[mask]))
        if not valid_day:
            continue

        dates_list.append(date_val)
        for q_idx in range(n_quantiles):
            q_ret_lists[q_idx].append(float(day_q_rets[q_idx]))
        ls_ret_list.append(float(day_q_rets[-1] - day_q_rets[0]))

    n_days = len(dates_list)
    if n_days == 0:
        return pl.DataFrame(schema=daily_schema), pl.DataFrame(schema=summary_schema)

    daily_cols: dict[str, Any] = {date_col: dates_list}
    q_nav_arrays: list[np.ndarray] = []
    for q_idx in range(n_quantiles):
        arr = np.asarray(q_ret_lists[q_idx], dtype=np.float64)
        daily_cols[f"q{q_idx + 1}_ret"] = arr
        nav = np.cumprod(np.maximum(1.0 + arr, 1e-12))
        q_nav_arrays.append(nav)

    ls_arr = np.asarray(ls_ret_list, dtype=np.float64)
    ls_nav = np.cumprod(np.maximum(1.0 + ls_arr, 1e-12))
    daily_cols["long_short_ret"] = ls_arr
    for q_idx in range(n_quantiles):
        daily_cols[f"q{q_idx + 1}_nav"] = q_nav_arrays[q_idx]
    daily_cols["long_short_nav"] = ls_nav

    daily_df = pl.DataFrame(daily_cols, schema=daily_schema)

    # Summary statistics across quantiles
    q_means = np.array([float(np.mean(q_ret_lists[i])) for i in range(n_quantiles)], dtype=np.float64)
    q_indices = np.arange(1, n_quantiles + 1, dtype=np.float64)
    mono_val = _safe_spearman(q_indices, q_means)
    monotonicity_spearman = 0.0 if mono_val is None else float(mono_val)

    ls_mean = float(np.mean(ls_arr))
    ls_std = float(np.std(ls_arr, ddof=1)) if n_days >= 2 else 0.0
    ls_sharpe = (
        float(ls_mean / ls_std * np.sqrt(float(annualization)))
        if n_days >= 2 and ls_std > 1e-12
        else 0.0
    )
    ls_cum_nav = float(ls_nav[-1])

    summary_rows: list[dict[str, Any]] = []
    for q_idx in range(n_quantiles):
        arr = np.asarray(q_ret_lists[q_idx], dtype=np.float64)
        mean_r = float(np.mean(arr))
        std_r = float(np.std(arr, ddof=1)) if n_days >= 2 else 0.0
        cum_nav = float(q_nav_arrays[q_idx][-1])
        ann_ret = float(cum_nav ** (float(annualization) / float(n_days)) - 1.0) if cum_nav > 0.0 else -1.0
        sharpe = (
            float(mean_r / std_r * np.sqrt(float(annualization)))
            if n_days >= 2 and std_r > 1e-12
            else 0.0
        )
        summary_rows.append(
            {
                "quantile": q_idx + 1,
                "label": f"Q{q_idx + 1}",
                "mean_ret": mean_r,
                "std_ret": std_r,
                "ann_ret": ann_ret,
                "cum_nav": cum_nav,
                "sharpe": sharpe,
                "n_days": n_days,
                "monotonicity_spearman": monotonicity_spearman,
                "ls_mean_ret": ls_mean,
                "ls_cum_nav": ls_cum_nav,
                "ls_sharpe": ls_sharpe,
            }
        )

    summary_df = pl.DataFrame(summary_rows, schema=summary_schema)
    return daily_df, summary_df
