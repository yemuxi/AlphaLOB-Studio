"""Vectorized, strictly causal Polars cleaning utilities for A-share market data.

Zero look-ahead guarantees:
- `apply_causal_adjust` computes a strictly backward-adjusted cumulative multiplier
  normalized to 1.0 on each stock's first available date. Truncating or modifying
  rows after date `t` never alters `adj_factor` or `adj_*` on dates `<= t`.
- `compute_float_mktcap` forward-fills `float_shares = volume / turn` causally per stock.
- `detect_limit_up_down` uses board-aware limits (ST 5%, STAR 20%, ChiNext 20% from
  2020-08-24 else 10%, Main board 10%) using only day-`t` data.
- `detect_min5_anomalies` flags intraday jumps using only `shift(1)` within `(code, date)`.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl

from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_MIN5_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)

CHINEXT_REFORM_DATE = dt.date(2020, 8, 24)

DEFAULT_CLEANING_CFG: dict[str, float] = {
    "min5_anomaly_return_threshold": 0.20,
    "limit_main_board": 0.10,
    "limit_chi_next_star": 0.20,
    "limit_st": 0.05,
    "limit_tolerance": 0.002,
}


def _to_float_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    """Safely convert string (with '' -> null) or numeric column to Float64."""
    if dtype in (pl.Utf8, pl.String):
        return (
            pl.col(col)
            .str.strip_chars()
            .replace("", None)
            .cast(pl.Float64, strict=False)
        )
    return pl.col(col).cast(pl.Float64, strict=False)


def _to_int_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    """Safely convert string (with '' -> null) or numeric column to Int64."""
    if dtype in (pl.Utf8, pl.String):
        return (
            pl.col(col)
            .str.strip_chars()
            .replace("", None)
            .cast(pl.Float64, strict=False)
            .cast(pl.Int64, strict=False)
        )
    return pl.col(col).cast(pl.Int64, strict=False)


def _to_date_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    """Safely convert Date, Datetime, or ISO/compact string column to pl.Date."""
    if dtype == pl.Date:
        return pl.col(col)
    if isinstance(dtype, pl.Datetime):
        return pl.col(col).dt.date()
    if dtype in (pl.Utf8, pl.String):
        cleaned = pl.col(col).str.strip_chars().replace("", None)
        return pl.coalesce(
            cleaned.str.to_date("%Y-%m-%d", strict=False),
            cleaned.str.to_date("%Y%m%d", strict=False),
        )
    return pl.col(col).cast(pl.Date, strict=False)


def _to_bool_flag_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    """Parse boolean or BaoStock '0'/'1' flag column to non-null pl.Boolean."""
    if dtype == pl.Boolean:
        return pl.col(col).fill_null(False)
    if dtype in (pl.Utf8, pl.String):
        lowered = pl.col(col).str.strip_chars().str.to_lowercase()
        return lowered.is_in(["1", "true", "yes", "t"]).fill_null(False)
    return (pl.col(col).cast(pl.Float64, strict=False) != 0.0).fill_null(False)


def _empty_from_schema(schema: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series(c, [], dtype=dt_) for c, dt_ in schema.items()})


def apply_causal_adjust(
    daily_df: pl.DataFrame,
    adj_df: pl.DataFrame | None,
) -> pl.DataFrame:
    """Apply strictly causal backward adjustment normalized to 1.0 on each stock's first date.

    Uses BaoStock `backAdjustFactor` (preferred), `adjustFactor`, `adj_factor`, or
    `foreAdjustFactor` converted purely via causal ratios so that future corporate
    actions NEVER leak into earlier `adj_factor` or `adj_*` values.

    Perturbation invariant:
    Modifying or truncating `daily_df` and/or `adj_df` on dates `> t` cannot change
    `adj_factor`, `adj_open`, `adj_high`, `adj_low`, `adj_close`, or `adj_vwap` on
    any date `<= t`.
    """
    if daily_df.height == 0:
        return daily_df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("adj_factor"),
            pl.lit(None, dtype=pl.Float64).alias("adj_open"),
            pl.lit(None, dtype=pl.Float64).alias("adj_high"),
            pl.lit(None, dtype=pl.Float64).alias("adj_low"),
            pl.lit(None, dtype=pl.Float64).alias("adj_close"),
            pl.lit(None, dtype=pl.Float64).alias("adj_vwap"),
        )

    df = daily_df.with_columns(
        _to_date_expr("date", daily_df.schema["date"]).alias("date"),
        pl.col("code").cast(pl.Utf8),
    )
    for col in ("open", "high", "low", "close"):
        if col in df.columns:
            df = df.with_columns(_to_float_expr(col, df.schema[col]).alias(col))
    if "vwap" in df.columns:
        df = df.with_columns(_to_float_expr("vwap", df.schema["vwap"]).alias("vwap"))

    pre_col = (
        "pre_close"
        if "pre_close" in df.columns
        else ("preclose" if "preclose" in df.columns else None)
    )
    if pre_col is not None:
        df = df.with_columns(
            _to_float_expr(pre_col, df.schema[pre_col]).alias("_adj_pre_close")
        )
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_adj_pre_close"))

    df = df.sort(["code", "date"])

    # Determine whether adj_df provides usable adjustment records
    factor_col: str | None = None
    is_fore_factor = False
    date_col_adj: str | None = None
    if adj_df is not None and adj_df.height > 0:
        for candidate, is_fore in (
            ("backAdjustFactor", False),
            ("adjustFactor", False),
            ("adj_factor", False),
            ("foreAdjustFactor", True),
        ):
            if candidate in adj_df.columns:
                factor_col = candidate
                is_fore_factor = is_fore
                break
        for d_cand in ("dividOperateDate", "date"):
            if d_cand in adj_df.columns:
                date_col_adj = d_cand
                break

    if adj_df is None or adj_df.height == 0 or factor_col is None or date_col_adj is None:
        vwap_expr = pl.col("vwap") if "vwap" in df.columns else pl.col("close")
        return df.drop("_adj_pre_close").with_columns(
            pl.lit(1.0, dtype=pl.Float64).alias("adj_factor"),
            pl.col("open").cast(pl.Float64).alias("adj_open"),
            pl.col("high").cast(pl.Float64).alias("adj_high"),
            pl.col("low").cast(pl.Float64).alias("adj_low"),
            pl.col("close").cast(pl.Float64).alias("adj_close"),
            vwap_expr.cast(pl.Float64).alias("adj_vwap"),
        )

    adj_clean = (
        adj_df.select(
            pl.col("code").cast(pl.Utf8).alias("code"),
            _to_date_expr(date_col_adj, adj_df.schema[date_col_adj]).alias("_adj_date"),
            _to_float_expr(factor_col, adj_df.schema[factor_col]).alias("_raw_f"),
        )
        .filter(
            pl.col("code").is_not_null()
            & pl.col("_adj_date").is_not_null()
            & pl.col("_raw_f").is_not_null()
            & pl.col("_raw_f").is_finite()
            & (pl.col("_raw_f") > 0.0)
        )
        .sort(["code", "_adj_date"])
        .unique(subset=["code", "_adj_date"], keep="last")
        .sort(["_adj_date", "code"])
    )

    if adj_clean.height == 0:
        vwap_expr = pl.col("vwap") if "vwap" in df.columns else pl.col("close")
        return df.drop("_adj_pre_close").with_columns(
            pl.lit(1.0, dtype=pl.Float64).alias("adj_factor"),
            pl.col("open").cast(pl.Float64).alias("adj_open"),
            pl.col("high").cast(pl.Float64).alias("adj_high"),
            pl.col("low").cast(pl.Float64).alias("adj_low"),
            pl.col("close").cast(pl.Float64).alias("adj_close"),
            vwap_expr.cast(pl.Float64).alias("adj_vwap"),
        )

    # Polars join_asof requires primary sort on the `on` column (guaranteed above)
    df_joined = (
        df.sort(["date", "code"])
        .join_asof(
            adj_clean,
            left_on="date",
            right_on="_adj_date",
            by="code",
            strategy="backward",
            check_sortedness=False,
        )
        .sort(["code", "date"])
    )

    # Strictly causal incremental step multiplier on each trading day:
    # - First date per stock (`_row_idx == 0`): step = 1.0 -> adj_factor == 1.0.
    # - Before first ex-div (`_raw_f` is null): step = 1.0.
    # - Transition onto first ex-div after t0 (`_prev_f` is null, `_raw_f` not null):
    #   prefer causal price ratio `prev_close / pre_close` when pre_close reflects ex-div
    #   (handles BaoStock backAdjustFactor accumulated since IPO prior to window start);
    #   otherwise fall back to `_raw_f` (for backward factor) or 1.0 (for fore factor).
    # - Subsequent ex-div transitions (`_prev_f` not null and `_raw_f` not null):
    #   exact ratio `_raw_f / _prev_f` (invariant to any global scaling / future actions).
    df_step = df_joined.with_columns(
        pl.int_range(0, pl.len()).over("code").alias("_row_idx"),
        pl.col("_raw_f").shift(1).over("code").alias("_prev_f"),
        pl.col("close").shift(1).over("code").alias("_prev_close"),
    ).with_columns(
        pl.when(
            pl.col("_prev_close").is_not_null()
            & pl.col("_adj_pre_close").is_not_null()
            & (pl.col("_prev_close") > 0.0)
            & (pl.col("_adj_pre_close") > 0.0)
        )
        .then(pl.col("_prev_close") / pl.col("_adj_pre_close"))
        .otherwise(None)
        .alias("_price_ratio")
    )

    first_exdiv_fallback = (
        pl.lit(1.0, dtype=pl.Float64) if is_fore_factor else pl.col("_raw_f")
    )
    first_exdiv_step = (
        pl.when(
            pl.col("_price_ratio").is_not_null()
            & pl.col("_price_ratio").is_finite()
            & ((pl.col("_price_ratio") - 1.0).abs() > 1e-6)
        )
        .then(pl.col("_price_ratio"))
        .otherwise(first_exdiv_fallback)
    )

    step_expr = (
        pl.when(pl.col("_row_idx") == 0)
        .then(pl.lit(1.0, dtype=pl.Float64))
        .when(pl.col("_raw_f").is_null())
        .then(pl.lit(1.0, dtype=pl.Float64))
        .when(pl.col("_prev_f").is_not_null())
        .then(
            pl.when(pl.col("_raw_f") != pl.col("_prev_f"))
            .then(pl.col("_raw_f") / pl.col("_prev_f"))
            .otherwise(pl.lit(1.0, dtype=pl.Float64))
        )
        .otherwise(first_exdiv_step)
        .alias("_step")
    )

    df_out = (
        df_step.with_columns(step_expr)
        .with_columns(
            pl.col("_step").cum_prod().over("code").cast(pl.Float64).alias("adj_factor")
        )
        .drop(
            [
                "_adj_pre_close",
                "_adj_date",
                "_raw_f",
                "_row_idx",
                "_prev_f",
                "_prev_close",
                "_price_ratio",
                "_step",
            ]
        )
    )

    vwap_col = pl.col("vwap") if "vwap" in df_out.columns else pl.col("close")
    return df_out.with_columns(
        (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
        (pl.col("high") * pl.col("adj_factor")).alias("adj_high"),
        (pl.col("low") * pl.col("adj_factor")).alias("adj_low"),
        (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
        (vwap_col * pl.col("adj_factor")).alias("adj_vwap"),
    )


def compute_float_mktcap(
    df: pl.DataFrame,
    turn_is_pct: bool | None = None,
) -> pl.DataFrame:
    """Normalize turnover to decimal fraction and causally compute `float_mktcap`.

    - BaoStock `turn` is reported in percent (e.g. '1.25' = 1.25% -> 0.0125).
    - When `turn_is_pct` is None: string columns are always treated as BaoStock
      percentage; numeric columns inspect only the earliest date with positive `turn`
      (strictly causal) to avoid double-dividing already-decimal turnover.
    - `float_shares = volume / turn` when `volume > 0` and `turn > 0`, forward-filled
      causally per stock; `float_mktcap = close * float_shares`.
    """
    if df.height == 0:
        return df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("turn"),
            pl.lit(None, dtype=pl.Float64).alias("float_mktcap"),
        )

    orig_turn_dtype = df.schema["turn"] if "turn" in df.columns else pl.Float64
    out = df.with_columns(
        _to_date_expr("date", df.schema["date"]).alias("date"),
        pl.col("code").cast(pl.Utf8),
        _to_float_expr("volume", df.schema["volume"]).alias("volume"),
        _to_float_expr("close", df.schema["close"]).alias("close"),
        (
            _to_float_expr("turn", orig_turn_dtype).alias("turn")
            if "turn" in df.columns
            else pl.lit(None, dtype=pl.Float64).alias("turn")
        ),
    ).sort(["code", "date"])

    # Sanitize non-positive or non-finite turnover values to null
    out = out.with_columns(
        pl.when(pl.col("turn").is_finite() & (pl.col("turn") > 0.0))
        .then(pl.col("turn"))
        .otherwise(None)
        .alias("turn")
    )

    # Decide percentage vs already-decimal conversion causally
    should_divide_100: bool
    if turn_is_pct is not None:
        should_divide_100 = bool(turn_is_pct)
    elif orig_turn_dtype in (pl.Utf8, pl.String):
        # Raw BaoStock strings are always in percent
        should_divide_100 = True
    else:
        # Causal check using ONLY the earliest date with positive turnover
        valid_turn = out.filter(pl.col("turn").is_not_null())
        if valid_turn.height == 0:
            should_divide_100 = False
        else:
            first_date = valid_turn.select(pl.col("date").min()).item()
            first_slice = valid_turn.filter(pl.col("date") == first_date)["turn"]
            max_v = float(first_slice.max())  # type: ignore[arg-type]
            med_v = float(first_slice.median())  # type: ignore[arg-type]
            should_divide_100 = (max_v > 1.0) or (med_v > 0.10)

    if should_divide_100:
        out = out.with_columns((pl.col("turn") / 100.0).alias("turn"))

    out = (
        out.with_columns(
            pl.when(
                pl.col("volume").is_not_null()
                & pl.col("turn").is_not_null()
                & (pl.col("volume") > 0.0)
                & (pl.col("turn") > 0.0)
            )
            .then(pl.col("volume") / pl.col("turn"))
            .otherwise(None)
            .alias("_raw_float_shares")
        )
        .with_columns(
            pl.col("_raw_float_shares").forward_fill().over("code").alias("_float_shares")
        )
        .with_columns(
            pl.when(
                pl.col("close").is_not_null()
                & pl.col("_float_shares").is_not_null()
                & (pl.col("close") > 0.0)
                & (pl.col("_float_shares") > 0.0)
            )
            .then(pl.col("close") * pl.col("_float_shares"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("float_mktcap")
        )
        .drop(["_raw_float_shares", "_float_shares"])
    )
    return out


def detect_suspension(df: pl.DataFrame) -> pl.DataFrame:
    """Flag suspended trading days: `(tradestatus == 0) | (volume <= 0) | volume.is_null()`."""
    if df.height == 0:
        return df.with_columns(pl.lit(False, dtype=pl.Boolean).alias("is_suspended"))

    vol_expr = _to_float_expr("volume", df.schema["volume"])
    vol_susp = vol_expr.is_null() | (vol_expr <= 0.0) | (~vol_expr.is_finite())

    if "tradestatus" in df.columns:
        ts_expr = _to_int_expr("tradestatus", df.schema["tradestatus"])
        ts_susp = (ts_expr == 0).fill_null(False)
        susp_expr = (ts_susp | vol_susp).fill_null(True)
    else:
        susp_expr = vol_susp.fill_null(True)

    return df.with_columns(susp_expr.cast(pl.Boolean).alias("is_suspended"))


def detect_limit_up_down(
    df: pl.DataFrame,
    cleaning_cfg: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Detect board-aware limit-up, limit-down, and one-word (yi-zi) limit bars.

    Board limit rules:
    - `is_st` -> 5% (`limit_st`)
    - STAR (`sh.688*`) -> 20% (`limit_chi_next_star`)
    - ChiNext (`sz.30*`) -> 20% for `date >= 2020-08-24` else 10% (`limit_main_board`)
    - Main board -> 10% (`limit_main_board`)
    - Suspended rows always have False for all four limit flags.
    """
    if df.height == 0:
        return df.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("is_limit_up"),
            pl.lit(False, dtype=pl.Boolean).alias("is_limit_down"),
            pl.lit(False, dtype=pl.Boolean).alias("is_one_word_up"),
            pl.lit(False, dtype=pl.Boolean).alias("is_one_word_down"),
        )

    cfg = {**DEFAULT_CLEANING_CFG, **(cleaning_cfg or {})}
    lim_main = float(cfg["limit_main_board"])
    lim_20 = float(cfg["limit_chi_next_star"])
    lim_st = float(cfg["limit_st"])
    tol = float(cfg["limit_tolerance"])

    work = df
    if "is_suspended" not in work.columns:
        work = detect_suspension(work)

    date_expr = _to_date_expr("date", work.schema["date"])
    code_expr = pl.col("code").cast(pl.Utf8)
    high_expr = _to_float_expr("high", work.schema["high"])
    low_expr = _to_float_expr("low", work.schema["low"])
    close_expr = _to_float_expr("close", work.schema["close"])

    pre_col = "pre_close" if "pre_close" in work.columns else "preclose"
    pre_expr = _to_float_expr(pre_col, work.schema[pre_col])

    if "is_st" in work.columns:
        st_expr = _to_bool_flag_expr("is_st", work.schema["is_st"])
    elif "isST" in work.columns:
        st_expr = _to_bool_flag_expr("isST", work.schema["isST"])
    else:
        st_expr = pl.lit(False, dtype=pl.Boolean)

    susp_expr = work.schema["is_suspended"]
    susp_bool = _to_bool_flag_expr("is_suspended", susp_expr)

    is_star = code_expr.str.starts_with("sh.688")
    is_chinext_20 = code_expr.str.starts_with("sz.30") & (date_expr >= CHINEXT_REFORM_DATE)

    limit_pct = (
        pl.when(st_expr)
        .then(pl.lit(lim_st))
        .when(is_star | is_chinext_20)
        .then(pl.lit(lim_20))
        .otherwise(pl.lit(lim_main))
    )

    valid = (
        (~susp_bool)
        & pre_expr.is_not_null()
        & close_expr.is_not_null()
        & pre_expr.is_finite()
        & close_expr.is_finite()
        & (pre_expr > 0.0)
        & (close_expr > 0.0)
    )
    ret = close_expr / pre_expr - 1.0
    is_up = (valid & (ret >= (limit_pct - tol))).fill_null(False)
    is_down = (valid & (ret <= -(limit_pct - tol))).fill_null(False)
    flat_bar = (
        high_expr.is_not_null()
        & low_expr.is_not_null()
        & ((high_expr - low_expr).abs() <= 1e-9)
    ).fill_null(False)

    return work.with_columns(
        is_up.cast(pl.Boolean).alias("is_limit_up"),
        is_down.cast(pl.Boolean).alias("is_limit_down"),
        (is_up & flat_bar).cast(pl.Boolean).alias("is_one_word_up"),
        (is_down & flat_bar).cast(pl.Boolean).alias("is_one_word_down"),
    )


def detect_min5_anomalies(
    df: pl.DataFrame,
    threshold: float = 0.20,
) -> pl.DataFrame:
    """Flag anomalous 5-minute bars strictly causally within each `(code, date)`.

    A bar is marked `is_anomaly = True` if:
    - Any OHLC value is null, non-finite, or `<= 0`
    - `high < low`
    - `abs(close / prev_close - 1) > threshold` within the same `(code, date)`
    """
    if df.height == 0:
        return df.with_columns(pl.lit(False, dtype=pl.Boolean).alias("is_anomaly"))

    sort_time_col = "datetime" if "datetime" in df.columns else "time"
    out = df.with_columns(
        _to_float_expr("open", df.schema["open"]).alias("open"),
        _to_float_expr("high", df.schema["high"]).alias("high"),
        _to_float_expr("low", df.schema["low"]).alias("low"),
        _to_float_expr("close", df.schema["close"]).alias("close"),
    ).sort(["code", "date", sort_time_col])

    prev_close = pl.col("close").shift(1).over(["code", "date"])
    bad_ohlc = (
        pl.col("open").is_null()
        | pl.col("high").is_null()
        | pl.col("low").is_null()
        | pl.col("close").is_null()
        | (~pl.col("open").is_finite())
        | (~pl.col("high").is_finite())
        | (~pl.col("low").is_finite())
        | (~pl.col("close").is_finite())
        | (pl.col("open") <= 0.0)
        | (pl.col("high") <= 0.0)
        | (pl.col("low") <= 0.0)
        | (pl.col("close") <= 0.0)
        | (pl.col("high") < pl.col("low"))
    )
    jump_anomaly = (
        prev_close.is_not_null()
        & prev_close.is_finite()
        & (prev_close > 0.0)
        & pl.col("close").is_not_null()
        & pl.col("close").is_finite()
        & ((pl.col("close") / prev_close - 1.0).abs() > float(threshold))
    )

    return out.with_columns(
        (bad_ohlc | jump_anomaly).fill_null(True).cast(pl.Boolean).alias("is_anomaly")
    )


def clean_ashare_daily(
    raw_daily: pl.DataFrame,
    raw_adj: pl.DataFrame | None = None,
    industry_df: pl.DataFrame | None = None,
    cleaning_cfg: dict[str, Any] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Clean raw BaoStock daily bars into canonical `ASHARE_DAILY_SCHEMA` + quality stats."""
    if raw_daily.height == 0:
        empty_df = _empty_from_schema(ASHARE_DAILY_SCHEMA)
        return empty_df, {
            "n_rows": 0,
            "n_stocks": 0,
            "date_min": None,
            "date_max": None,
            "suspended_count": 0,
            "suspended_rate": 0.0,
            "limit_up_count": 0,
            "limit_up_rate": 0.0,
            "limit_down_count": 0,
            "limit_down_rate": 0.0,
            "one_word_up_count": 0,
            "one_word_up_rate": 0.0,
            "one_word_down_count": 0,
            "one_word_down_rate": 0.0,
            "st_count": 0,
            "st_rate": 0.0,
            "anomaly_count": 0,
            "anomaly_rate": 0.0,
            "missing_rates": {},
        }

    # Parse core columns safely
    exprs: list[pl.Expr] = [
        _to_date_expr("date", raw_daily.schema["date"]).alias("date"),
        pl.col("code").cast(pl.Utf8).str.strip_chars().alias("code"),
        _to_float_expr("open", raw_daily.schema["open"]).alias("open"),
        _to_float_expr("high", raw_daily.schema["high"]).alias("high"),
        _to_float_expr("low", raw_daily.schema["low"]).alias("low"),
        _to_float_expr("close", raw_daily.schema["close"]).alias("close"),
        _to_float_expr("volume", raw_daily.schema["volume"]).alias("volume"),
        _to_float_expr("amount", raw_daily.schema["amount"]).alias("amount"),
    ]

    if "pre_close" in raw_daily.columns:
        exprs.append(_to_float_expr("pre_close", raw_daily.schema["pre_close"]).alias("pre_close"))
    elif "preclose" in raw_daily.columns:
        exprs.append(_to_float_expr("preclose", raw_daily.schema["preclose"]).alias("pre_close"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("pre_close"))

    if "pe_ttm" in raw_daily.columns:
        exprs.append(_to_float_expr("pe_ttm", raw_daily.schema["pe_ttm"]).alias("pe_ttm"))
    elif "peTTM" in raw_daily.columns:
        exprs.append(_to_float_expr("peTTM", raw_daily.schema["peTTM"]).alias("pe_ttm"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("pe_ttm"))

    if "pb_mrq" in raw_daily.columns:
        exprs.append(_to_float_expr("pb_mrq", raw_daily.schema["pb_mrq"]).alias("pb_mrq"))
    elif "pbMRQ" in raw_daily.columns:
        exprs.append(_to_float_expr("pbMRQ", raw_daily.schema["pbMRQ"]).alias("pb_mrq"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("pb_mrq"))

    if "is_st" in raw_daily.columns:
        exprs.append(_to_bool_flag_expr("is_st", raw_daily.schema["is_st"]).alias("is_st"))
    elif "isST" in raw_daily.columns:
        exprs.append(_to_bool_flag_expr("isST", raw_daily.schema["isST"]).alias("is_st"))
    else:
        exprs.append(pl.lit(False, dtype=pl.Boolean).alias("is_st"))

    if "tradestatus" in raw_daily.columns:
        exprs.append(
            _to_int_expr("tradestatus", raw_daily.schema["tradestatus"]).alias("tradestatus")
        )
    if "turn" in raw_daily.columns:
        # Preserve original `turn` column until compute_float_mktcap inspects its dtype
        exprs.append(pl.col("turn"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("turn"))

    df = (
        raw_daily.select(exprs)
        .filter(pl.col("date").is_not_null() & pl.col("code").is_not_null())
        .sort(["code", "date"])
        .unique(subset=["code", "date"], keep="last")
        .sort(["code", "date"])
    )

    # Fallback pre_close from previous trading day's close if missing
    df = df.with_columns(
        pl.coalesce(pl.col("pre_close"), pl.col("close").shift(1).over("code")).alias(
            "pre_close"
        )
    )

    # Compute daily VWAP = (amount / volume) clipped to [low, high], fallback close
    raw_vwap = (
        pl.when(
            pl.col("volume").is_not_null()
            & pl.col("amount").is_not_null()
            & (pl.col("volume") > 0.0)
            & (pl.col("amount") > 0.0)
        )
        .then(pl.col("amount") / pl.col("volume"))
        .otherwise(None)
    )
    clipped_vwap = (
        pl.when(
            raw_vwap.is_not_null()
            & pl.col("low").is_not_null()
            & pl.col("high").is_not_null()
            & (pl.col("low") <= pl.col("high"))
        )
        .then(raw_vwap.clip(pl.col("low"), pl.col("high")))
        .otherwise(raw_vwap)
    )
    df = df.with_columns(pl.coalesce(clipped_vwap, pl.col("close")).alias("vwap"))

    # Run modular causal cleaning steps
    df = detect_suspension(df)
    df = apply_causal_adjust(df, raw_adj)
    df = compute_float_mktcap(df)
    df = detect_limit_up_down(df, cleaning_cfg=cleaning_cfg)

    # Daily anomaly detection (invalid OHLC or negative volume/amount on active bars)
    daily_anomaly = (
        pl.col("open").is_null()
        | pl.col("high").is_null()
        | pl.col("low").is_null()
        | pl.col("close").is_null()
        | (~pl.col("open").is_finite())
        | (~pl.col("high").is_finite())
        | (~pl.col("low").is_finite())
        | (~pl.col("close").is_finite())
        | (pl.col("open") <= 0.0)
        | (pl.col("high") <= 0.0)
        | (pl.col("low") <= 0.0)
        | (pl.col("close") <= 0.0)
        | (pl.col("high") < pl.col("low"))
        | (pl.col("volume").is_not_null() & (pl.col("volume") < 0.0))
        | (pl.col("amount").is_not_null() & (pl.col("amount") < 0.0))
    ).fill_null(True)
    df = df.with_columns(daily_anomaly.cast(pl.Boolean).alias("is_anomaly"))

    # Join industry classification (default "Unknown")
    if industry_df is not None and industry_df.height > 0 and "code" in industry_df.columns:
        ind_col = "industry" if "industry" in industry_df.columns else None
        if ind_col is not None:
            ind_clean = industry_df
            if "updateDate" in ind_clean.columns:
                ind_clean = ind_clean.sort("updateDate")
            ind_clean = (
                ind_clean.select(
                    pl.col("code").cast(pl.Utf8).str.strip_chars().alias("code"),
                    pl.col(ind_col)
                    .cast(pl.Utf8)
                    .str.strip_chars()
                    .replace("", None)
                    .alias("industry"),
                )
                .unique(subset=["code"], keep="last")
            )
            df = df.join(ind_clean, on="code", how="left").with_columns(
                pl.col("industry").fill_null("Unknown")
            )
        else:
            df = df.with_columns(pl.lit("Unknown", dtype=pl.Utf8).alias("industry"))
    else:
        df = df.with_columns(pl.lit("Unknown", dtype=pl.Utf8).alias("industry"))

    df = cast_polars_schema(df, ASHARE_DAILY_SCHEMA, select_only=True).sort(["date", "code"])
    validate_polars_schema(df, ASHARE_DAILY_SCHEMA)

    n_rows = df.height
    n_stocks = int(df["code"].n_unique())
    d_min = df["date"].min()
    d_max = df["date"].max()

    def _cnt_rate(col_name: str) -> tuple[int, float]:
        c = int(df[col_name].sum())  # type: ignore[arg-type]
        return c, (c / n_rows if n_rows > 0 else 0.0)

    susp_c, susp_r = _cnt_rate("is_suspended")
    lu_c, lu_r = _cnt_rate("is_limit_up")
    ld_c, ld_r = _cnt_rate("is_limit_down")
    owu_c, owu_r = _cnt_rate("is_one_word_up")
    owd_c, owd_r = _cnt_rate("is_one_word_down")
    st_c, st_r = _cnt_rate("is_st")
    anom_c, anom_r = _cnt_rate("is_anomaly")

    missing_rates: dict[str, float] = {}
    for col_name in ("pre_close", "vwap", "turn", "float_mktcap", "pe_ttm", "pb_mrq"):
        missing_rates[col_name] = float(df[col_name].null_count() / n_rows) if n_rows > 0 else 0.0
    missing_rates["industry_unknown"] = (
        float((df["industry"] == "Unknown").sum() / n_rows) if n_rows > 0 else 0.0  # type: ignore[operator]
    )

    stats: dict[str, Any] = {
        "n_rows": n_rows,
        "n_stocks": n_stocks,
        "date_min": d_min.isoformat() if isinstance(d_min, dt.date) else None,
        "date_max": d_max.isoformat() if isinstance(d_max, dt.date) else None,
        "suspended_count": susp_c,
        "suspended_rate": susp_r,
        "limit_up_count": lu_c,
        "limit_up_rate": lu_r,
        "limit_down_count": ld_c,
        "limit_down_rate": ld_r,
        "one_word_up_count": owu_c,
        "one_word_up_rate": owu_r,
        "one_word_down_count": owd_c,
        "one_word_down_rate": owd_r,
        "st_count": st_c,
        "st_rate": st_r,
        "anomaly_count": anom_c,
        "anomaly_rate": anom_r,
        "missing_rates": missing_rates,
    }
    return df, stats


def _parse_min5_datetime_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    """Parse BaoStock 17-digit `YYYYMMDDHHMMSSsss` (or 14-digit / ISO) to Datetime('ms')."""
    if isinstance(dtype, pl.Datetime):
        return pl.col(col).dt.cast_time_unit("ms")
    s = pl.col(col).cast(pl.Utf8).str.strip_chars().replace("", None)
    return pl.coalesce(
        s.str.to_datetime("%Y%m%d%H%M%S%3f", time_unit="ms", strict=False),
        s.str.to_datetime("%Y%m%d%H%M%S", time_unit="ms", strict=False),
        s.str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", strict=False),
        s.str.to_datetime("%Y-%m-%dT%H:%M:%S", time_unit="ms", strict=False),
    )


def clean_ashare_min5(
    raw_min5: pl.DataFrame,
    cleaning_cfg: dict[str, Any] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Clean raw BaoStock 5-min bars into canonical `ASHARE_MIN5_SCHEMA` + quality stats."""
    if raw_min5.height == 0:
        empty_df = _empty_from_schema(ASHARE_MIN5_SCHEMA)
        return empty_df, {
            "n_rows": 0,
            "n_stocks": 0,
            "date_min": None,
            "date_max": None,
            "anomaly_count": 0,
            "anomaly_rate": 0.0,
        }

    cfg = {**DEFAULT_CLEANING_CFG, **(cleaning_cfg or {})}
    threshold = float(cfg["min5_anomaly_return_threshold"])

    time_col = "datetime" if "datetime" in raw_min5.columns else "time"
    dt_expr = _parse_min5_datetime_expr(time_col, raw_min5.schema[time_col])

    df = raw_min5.select(
        dt_expr.alias("datetime"),
        pl.col("code").cast(pl.Utf8).str.strip_chars().alias("code"),
        _to_float_expr("open", raw_min5.schema["open"]).alias("open"),
        _to_float_expr("high", raw_min5.schema["high"]).alias("high"),
        _to_float_expr("low", raw_min5.schema["low"]).alias("low"),
        _to_float_expr("close", raw_min5.schema["close"]).alias("close"),
        _to_float_expr("volume", raw_min5.schema["volume"]).alias("volume"),
        _to_float_expr("amount", raw_min5.schema["amount"]).alias("amount"),
    ).filter(pl.col("datetime").is_not_null() & pl.col("code").is_not_null())

    df = (
        df.with_columns(pl.col("datetime").dt.date().alias("date"))
        .sort(["code", "datetime"])
        .unique(subset=["code", "datetime"], keep="last")
        .sort(["code", "datetime"])
    )

    df = detect_min5_anomalies(df, threshold=threshold)
    df = cast_polars_schema(df, ASHARE_MIN5_SCHEMA, select_only=True).sort(["datetime", "code"])
    validate_polars_schema(df, ASHARE_MIN5_SCHEMA)

    n_rows = df.height
    n_stocks = int(df["code"].n_unique())
    d_min = df["date"].min()
    d_max = df["date"].max()
    anom_c = int(df["is_anomaly"].sum())  # type: ignore[arg-type]

    stats: dict[str, Any] = {
        "n_rows": n_rows,
        "n_stocks": n_stocks,
        "date_min": d_min.isoformat() if isinstance(d_min, dt.date) else None,
        "date_max": d_max.isoformat() if isinstance(d_max, dt.date) else None,
        "anomaly_count": anom_c,
        "anomaly_rate": (anom_c / n_rows if n_rows > 0 else 0.0),
    }
    return df, stats
