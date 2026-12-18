"""Strictly causal daily price-volume & style factors, 5-min intraday features,
and forward excess return labeling for the A-share track.

Causality contract:
- Every `@register_factor` function sorts by `["code", "date"]` and uses ONLY
  current and past observations (`shift(k)` with `k >= 1`, backward `rolling_*`
  windows over `"code"`).
- `compute_min5_intraday_features` aggregates strictly within each `(date, code)`
  group using intraday bars only — zero cross-day look-ahead.
- `compute_forward_excess_label` is strictly a supervised learning target (NEVER
  registered in `FACTOR_REGISTRY`) aligned to next-day VWAP execution:
  `fwd_ret_t = adj_vwap_{t + horizon + 1} / adj_vwap_{t + 1} - 1.0`.
"""

from __future__ import annotations

import polars as pl

from alphalob.factors.registry import register_factor

__all__ = [
    "BASE_DAILY_FACTORS",
    "compute_min5_intraday_features",
    "compute_forward_excess_label",
]

_EPS: float = 1e-12
_AMOUNT_FLOOR: float = 1e-6


def _clean_finite(expr: pl.Expr, alias: str) -> pl.Expr:
    """Cast to Float64 and convert NaN/±inf to Polars null."""
    c = expr.cast(pl.Float64)
    return pl.when(c.is_finite()).then(c).otherwise(None).alias(alias)


def _daily_ret_expr() -> pl.Expr:
    """Strictly causal 1-day simple return on backward-adjusted close."""
    prev_close = pl.col("adj_close").shift(1).over("code")
    return (
        pl.when(prev_close.is_not_null() & (prev_close > _EPS) & (pl.col("adj_close") > _EPS))
        .then(pl.col("adj_close") / prev_close - 1.0)
        .otherwise(None)
    )


def _return_n(df: pl.DataFrame, window: int, col_name: str, sign: float = 1.0) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    prev = pl.col("adj_close").shift(window).over("code")
    raw = (
        pl.when(prev.is_not_null() & (prev > _EPS) & (pl.col("adj_close") > _EPS))
        .then((pl.col("adj_close") / prev - 1.0) * sign)
        .otherwise(None)
    )
    return sorted_df.with_columns(_clean_finite(raw, col_name))


def _volatility_n(df: pl.DataFrame, window: int, col_name: str) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    ret = _daily_ret_expr()
    vol = ret.rolling_std(window_size=window, min_samples=window).over("code")
    return sorted_df.with_columns(_clean_finite(vol, col_name))


# ---------------------------------------------------------------------------
# 1. Momentum & Reversal Factors (5)
# ---------------------------------------------------------------------------


@register_factor(
    name="ret_5d",
    lookback=5,
    category="momentum",
    description="5-day causal cumulative return on adj_close.",
)
def factor_ret_5d(df: pl.DataFrame) -> pl.DataFrame:
    return _return_n(df, window=5, col_name="ret_5d", sign=1.0)


@register_factor(
    name="ret_10d",
    lookback=10,
    category="momentum",
    description="10-day causal cumulative return on adj_close.",
)
def factor_ret_10d(df: pl.DataFrame) -> pl.DataFrame:
    return _return_n(df, window=10, col_name="ret_10d", sign=1.0)


@register_factor(
    name="ret_20d",
    lookback=20,
    category="momentum",
    description="20-day causal cumulative return on adj_close.",
)
def factor_ret_20d(df: pl.DataFrame) -> pl.DataFrame:
    return _return_n(df, window=20, col_name="ret_20d", sign=1.0)


@register_factor(
    name="ret_60d",
    lookback=60,
    category="momentum",
    description="60-day causal cumulative return on adj_close.",
)
def factor_ret_60d(df: pl.DataFrame) -> pl.DataFrame:
    return _return_n(df, window=60, col_name="ret_60d", sign=1.0)


@register_factor(
    name="rev_5d",
    lookback=5,
    category="momentum",
    description="5-day short-term reversal (-ret_5d).",
)
def factor_rev_5d(df: pl.DataFrame) -> pl.DataFrame:
    return _return_n(df, window=5, col_name="rev_5d", sign=-1.0)


# ---------------------------------------------------------------------------
# 2. Volatility Factors (3)
# ---------------------------------------------------------------------------


@register_factor(
    name="vol_10d",
    lookback=10,
    category="volatility",
    description="10-day rolling standard deviation of daily adj_close returns.",
)
def factor_vol_10d(df: pl.DataFrame) -> pl.DataFrame:
    return _volatility_n(df, window=10, col_name="vol_10d")


@register_factor(
    name="vol_20d",
    lookback=20,
    category="volatility",
    description="20-day rolling standard deviation of daily adj_close returns.",
)
def factor_vol_20d(df: pl.DataFrame) -> pl.DataFrame:
    return _volatility_n(df, window=20, col_name="vol_20d")


@register_factor(
    name="vol_60d",
    lookback=60,
    category="volatility",
    description="60-day rolling standard deviation of daily adj_close returns.",
)
def factor_vol_60d(df: pl.DataFrame) -> pl.DataFrame:
    return _volatility_n(df, window=60, col_name="vol_60d")


# ---------------------------------------------------------------------------
# 3. Turnover & Liquidity Factors (4)
# ---------------------------------------------------------------------------


@register_factor(
    name="turn_mean_5d",
    lookback=5,
    category="liquidity",
    description="5-day rolling mean of daily turnover fraction.",
)
def factor_turn_mean_5d(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    expr = pl.col("turn").rolling_mean(window_size=5, min_samples=5).over("code")
    return sorted_df.with_columns(_clean_finite(expr, "turn_mean_5d"))


@register_factor(
    name="turn_mean_20d",
    lookback=20,
    category="liquidity",
    description="20-day rolling mean of daily turnover fraction.",
)
def factor_turn_mean_20d(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    expr = pl.col("turn").rolling_mean(window_size=20, min_samples=20).over("code")
    return sorted_df.with_columns(_clean_finite(expr, "turn_mean_20d"))


@register_factor(
    name="turn_ratio_5_20",
    lookback=20,
    category="liquidity",
    description="Ratio of 5-day mean turnover to 20-day mean turnover.",
)
def factor_turn_ratio_5_20(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    t5 = pl.col("turn").rolling_mean(window_size=5, min_samples=5).over("code")
    t20 = pl.col("turn").rolling_mean(window_size=20, min_samples=20).over("code")
    ratio = pl.when(t20.is_not_null() & (t20 > _EPS)).then(t5 / t20).otherwise(None)
    return sorted_df.with_columns(_clean_finite(ratio, "turn_ratio_5_20"))


@register_factor(
    name="amihud_20d",
    lookback=20,
    category="liquidity",
    description="20-day rolling Amihud illiquidity: mean(|ret| / max(amount, 1e-6)).",
)
def factor_amihud_20d(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    ret = _daily_ret_expr()
    denom = pl.max_horizontal(pl.col("amount"), pl.lit(_AMOUNT_FLOOR))
    daily_illiq = ret.abs() / denom
    expr = daily_illiq.rolling_mean(window_size=20, min_samples=20).over("code")
    return sorted_df.with_columns(_clean_finite(expr, "amihud_20d"))


# ---------------------------------------------------------------------------
# 4. Price Structure Factors (3)
# ---------------------------------------------------------------------------


@register_factor(
    name="hl_range_20d",
    lookback=20,
    category="price_volume",
    description="20-day rolling mean of normalized intraday high-low range (adj_high - adj_low) / adj_close.",
)
def factor_hl_range_20d(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    hl = (
        pl.when(pl.col("adj_close") > _EPS)
        .then((pl.col("adj_high") - pl.col("adj_low")) / pl.col("adj_close"))
        .otherwise(None)
    )
    expr = hl.rolling_mean(window_size=20, min_samples=20).over("code")
    return sorted_df.with_columns(_clean_finite(expr, "hl_range_20d"))


@register_factor(
    name="vwap_close_bias_5d",
    lookback=5,
    category="price_volume",
    description="5-day rolling mean of (adj_vwap - adj_close) / adj_close.",
)
def factor_vwap_close_bias_5d(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    bias = (
        pl.when(pl.col("adj_close") > _EPS)
        .then((pl.col("adj_vwap") - pl.col("adj_close")) / pl.col("adj_close"))
        .otherwise(None)
    )
    expr = bias.rolling_mean(window_size=5, min_samples=5).over("code")
    return sorted_df.with_columns(_clean_finite(expr, "vwap_close_bias_5d"))


@register_factor(
    name="vp_corr_20d",
    lookback=20,
    category="price_volume",
    description="20-day rolling Pearson correlation between daily adj_close return and log1p(volume).",
)
def factor_vp_corr_20d(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    ret = _daily_ret_expr()
    log_vol = pl.col("volume").clip(lower_bound=0.0).log1p()
    corr = (
        pl.rolling_corr(ret, log_vol, window_size=20, min_samples=20)
        .over("code")
        .clip(lower_bound=-1.0, upper_bound=1.0)
    )
    return sorted_df.with_columns(_clean_finite(corr, "vp_corr_20d"))


# ---------------------------------------------------------------------------
# 5. Style Proxies (2)
# ---------------------------------------------------------------------------


@register_factor(
    name="log_mktcap",
    lookback=0,
    category="style",
    description="Natural log of float market capitalization: log(max(float_mktcap, 1.0)).",
)
def factor_log_mktcap(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    expr = (
        pl.when(pl.col("float_mktcap").is_not_null())
        .then(pl.max_horizontal(pl.col("float_mktcap"), pl.lit(1.0)).log())
        .otherwise(None)
    )
    return sorted_df.with_columns(_clean_finite(expr, "log_mktcap"))


@register_factor(
    name="bp_ratio",
    lookback=0,
    category="style",
    description="Book-to-price ratio (1.0 / pb_mrq when pb_mrq > 0, else null).",
)
def factor_bp_ratio(df: pl.DataFrame) -> pl.DataFrame:
    sorted_df = df.sort(["code", "date"])
    expr = (
        pl.when(pl.col("pb_mrq").is_not_null() & (pl.col("pb_mrq") > 0.0))
        .then(1.0 / pl.col("pb_mrq"))
        .otherwise(None)
    )
    return sorted_df.with_columns(_clean_finite(expr, "bp_ratio"))


BASE_DAILY_FACTORS: tuple[str, ...] = (
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "rev_5d",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "turn_mean_5d",
    "turn_mean_20d",
    "turn_ratio_5_20",
    "amihud_20d",
    "hl_range_20d",
    "vwap_close_bias_5d",
    "vp_corr_20d",
    "log_mktcap",
    "bp_ratio",
)


# ---------------------------------------------------------------------------
# 6. 5-Minute Intraday High-Frequency Aggregation (Strictly Within-Day)
# ---------------------------------------------------------------------------


def compute_min5_intraday_features(min5_df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate 5-minute bars strictly within each `(date, code)` into daily features.

    Zero cross-day look-ahead: every bar return and aggregate is computed
    strictly inside its own `(date, code)` partition.

    Features produced
    -----------------
    - `rv_5m`: Realized volatility `sqrt(sum(r_i^2))`.
    - `rskew_5m`: Realized skewness `sqrt(N) * sum(r_i^3) / (sum(r_i^2))^(3/2)`
      (Amaya et al., 2015), `null` when `N < 3` or `RV == 0`.
    - `rkurt_5m`: Realized kurtosis `N * sum(r_i^4) / (sum(r_i^2))^2`
      (Amaya et al., 2015), `null` when `N < 4` or `RV == 0`.
    - `vp_corr_5m`: Intraday Pearson correlation between 5-min return `r_i` and
      `log1p(max(volume_i, 0))`, bounded in `[-1, 1]`.
    - `tail_vol_ratio_5m`: Volume share of the last 6 bars (last 30 minutes of
      the session) relative to total intraday volume, bounded in `[0, 1]`.
    - `ud_vol_ratio_5m`: Upside realized variance share `RV_up / (RV_up + RV_down)`
      where `RV_up = sum(r_i^2 * I(r_i > 0))` and `RV_down = sum(r_i^2 * I(r_i < 0))`,
      bounded in `[0, 1]` (`0.5` = symmetric upside/downside variance).
    """
    out_cols = [
        "date",
        "code",
        "rv_5m",
        "rskew_5m",
        "rkurt_5m",
        "vp_corr_5m",
        "tail_vol_ratio_5m",
        "ud_vol_ratio_5m",
    ]
    if min5_df.height == 0:
        return pl.DataFrame(
            schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "rv_5m": pl.Float64,
                "rskew_5m": pl.Float64,
                "rkurt_5m": pl.Float64,
                "vp_corr_5m": pl.Float64,
                "tail_vol_ratio_5m": pl.Float64,
                "ud_vol_ratio_5m": pl.Float64,
            }
        )

    work = min5_df
    if "is_anomaly" in work.columns:
        work = work.filter(~pl.col("is_anomaly").fill_null(False))
    if work.height == 0:
        return pl.DataFrame(
            schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "rv_5m": pl.Float64,
                "rskew_5m": pl.Float64,
                "rkurt_5m": pl.Float64,
                "vp_corr_5m": pl.Float64,
                "tail_vol_ratio_5m": pl.Float64,
                "ud_vol_ratio_5m": pl.Float64,
            }
        )

    work = work.sort(["code", "date", "datetime"]).with_columns(
        # Strictly within-day bar return: bar 0 uses close/open - 1, bars >= 1 use close/prev_close - 1
        pl.col("close").shift(1).over(["date", "code"]).alias("_prev_close"),
        pl.col("volume").clip(lower_bound=0.0).alias("_vol"),
        pl.col("volume").clip(lower_bound=0.0).log1p().alias("_log_vol"),
        pl.int_range(0, pl.len()).over(["date", "code"]).alias("_bar_idx"),
        pl.len().over(["date", "code"]).alias("_n_bars"),
    )

    work = work.with_columns(
        pl.when(pl.col("_prev_close").is_not_null() & (pl.col("_prev_close") > _EPS))
        .then(pl.col("close") / pl.col("_prev_close") - 1.0)
        .when(pl.col("open").is_not_null() & (pl.col("open") > _EPS))
        .then(pl.col("close") / pl.col("open") - 1.0)
        .otherwise(None)
        .alias("_r")
    )

    work = work.with_columns(
        (pl.col("_r") ** 2).alias("_r2"),
        (pl.col("_r") ** 3).alias("_r3"),
        (pl.col("_r") ** 4).alias("_r4"),
        pl.when(pl.col("_r") > 0.0).then(pl.col("_r") ** 2).otherwise(0.0).alias("_r2_up"),
        pl.when(pl.col("_r") < 0.0).then(pl.col("_r") ** 2).otherwise(0.0).alias("_r2_dn"),
        pl.when(pl.col("_bar_idx") >= (pl.col("_n_bars") - 6))
        .then(pl.col("_vol"))
        .otherwise(0.0)
        .alias("_tail_vol"),
    )

    agg = work.group_by(["date", "code"], maintain_order=False).agg(
        pl.col("_r").count().cast(pl.Float64).alias("_n_ret"),
        pl.col("_r2").sum().alias("_sum_r2"),
        pl.col("_r3").sum().alias("_sum_r3"),
        pl.col("_r4").sum().alias("_sum_r4"),
        pl.col("_r2_up").sum().alias("_rv_up"),
        pl.col("_r2_dn").sum().alias("_rv_dn"),
        pl.corr("_r", "_log_vol").alias("_vp_corr_raw"),
        pl.col("_tail_vol").sum().alias("_tail_vol_sum"),
        pl.col("_vol").sum().alias("_total_vol_sum"),
    )

    result = agg.select(
        pl.col("date"),
        pl.col("code"),
        _clean_finite(
            pl.when(pl.col("_n_ret") >= 1.0).then(pl.col("_sum_r2").sqrt()).otherwise(None),
            "rv_5m",
        ),
        _clean_finite(
            pl.when((pl.col("_n_ret") >= 3.0) & (pl.col("_sum_r2") > _EPS))
            .then(pl.col("_n_ret").sqrt() * pl.col("_sum_r3") / (pl.col("_sum_r2").pow(1.5)))
            .otherwise(None),
            "rskew_5m",
        ),
        _clean_finite(
            pl.when((pl.col("_n_ret") >= 4.0) & (pl.col("_sum_r2") > _EPS))
            .then(pl.col("_n_ret") * pl.col("_sum_r4") / (pl.col("_sum_r2").pow(2.0)))
            .otherwise(None),
            "rkurt_5m",
        ),
        _clean_finite(
            pl.col("_vp_corr_raw").clip(lower_bound=-1.0, upper_bound=1.0),
            "vp_corr_5m",
        ),
        _clean_finite(
            pl.when(pl.col("_total_vol_sum") > _EPS)
            .then((pl.col("_tail_vol_sum") / pl.col("_total_vol_sum")).clip(0.0, 1.0))
            .otherwise(None),
            "tail_vol_ratio_5m",
        ),
        _clean_finite(
            pl.when((pl.col("_rv_up") + pl.col("_rv_dn")) > _EPS)
            .then((pl.col("_rv_up") / (pl.col("_rv_up") + pl.col("_rv_dn"))).clip(0.0, 1.0))
            .otherwise(None),
            "ud_vol_ratio_5m",
        ),
    ).sort(["date", "code"])

    return result.select(out_cols)


# ---------------------------------------------------------------------------
# 7. Forward Excess Return Label (STRICTLY FOR LABELING — NOT A FACTOR!)
# ---------------------------------------------------------------------------


def compute_forward_excess_label(
    daily_df: pl.DataFrame,
    universe_df: pl.DataFrame | None = None,
    horizon: int = 5,
) -> pl.DataFrame:
    """Compute forward excess return label aligned with next-day VWAP execution.

    IMPORTANT: This function uses future prices (`shift(-1)` and `shift(-(horizon + 1))`)
    and MUST ONLY be used as the supervised training/evaluation target (`label`),
    NEVER as an input feature or registered factor!

    Alignment
    ---------
    - Decision / signal is formed after close on day `t`.
    - Trade enters at day `t + 1` VWAP (`adj_vwap.shift(-1)`).
    - Trade exits `horizon` trading days later at day `t + 1 + horizon` VWAP
      (`adj_vwap.shift(-(horizon + 1))`).
    - Raw forward return:
      `fwd_ret_t = adj_vwap_{t + horizon + 1} / adj_vwap_{t + 1} - 1.0`.
    - Benchmark return on date `t`: cross-sectional equal-weight mean of `fwd_ret_t`
      over active CSI 800 constituents (`in_hs300 | in_zz500`) from `universe_df`
      (or all stocks in `daily_df` if `universe_df is None`).
    - Excess label: `label_t = fwd_ret_t - mean_{i in CSI800(t)}(fwd_ret_{i, t})`.
    """
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")

    work = daily_df.sort(["code", "date"])
    if work.height == 0:
        return work.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("fwd_ret"),
            pl.lit(None, dtype=pl.Float64).alias("label"),
        )

    entry_vwap = pl.col("adj_vwap").shift(-1).over("code")
    exit_vwap = pl.col("adj_vwap").shift(-(horizon + 1)).over("code")
    fwd_ret_expr = (
        pl.when(
            entry_vwap.is_not_null()
            & exit_vwap.is_not_null()
            & (entry_vwap > _EPS)
            & (exit_vwap > _EPS)
        )
        .then(exit_vwap / entry_vwap - 1.0)
        .otherwise(None)
    )

    work = work.with_columns(_clean_finite(fwd_ret_expr, "fwd_ret"))

    if universe_df is not None:
        univ = universe_df.select(["date", "code", "in_hs300", "in_zz500"]).unique(
            subset=["date", "code"], keep="last"
        )
        work = work.join(univ, on=["date", "code"], how="left")
        active_mask = pl.col("in_hs300").fill_null(False) | pl.col("in_zz500").fill_null(False)
        bench_mean = (
            pl.when(active_mask)
            .then(pl.col("fwd_ret"))
            .otherwise(None)
            .mean()
            .over("date")
        )
        work = work.with_columns(
            _clean_finite(pl.col("fwd_ret") - bench_mean, "label")
        ).drop(["in_hs300", "in_zz500"])
    else:
        bench_mean = pl.col("fwd_ret").mean().over("date")
        work = work.with_columns(_clean_finite(pl.col("fwd_ret") - bench_mean, "label"))

    return work.sort(["code", "date"])
