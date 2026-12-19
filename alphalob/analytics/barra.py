"""Self-constructed CNE-like Barra-style factor attribution for AlphaLOB-Studio.

Disclosure:
    Barra-style attribution using self-constructed CNE-like style factors
    (size, momentum, volatility, liquidity, value_bp) plus industry dummies.

Causality & Identity Guarantees:
    1. Style exposures ``X_{t-1}`` use ONLY market data up to and including day ``t-1``.
    2. Active weights ``w_active_{t-1} = w_p_{t-1} - w_b_{t-1}`` and exposures ``X_{t-1}``
       explain realized stock returns ``r_t = adj_close_t / adj_close_{t-1} - 1.0`` on day ``t``.
    3. Daily cross-sectional regression ``r_t = X_{t-1} f_t + u_t`` defines ``u_t = r_t - X_{t-1} f_t``,
       guaranteeing the exact additive identity on every trading day ``t``:
       ``sum_k style_k_contrib_t + industry_contrib_t + specific_alpha_t == total_active_ret_t``
       to floating-point machine precision (``< 1e-10``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

STYLE_FACTORS: tuple[str, ...] = (
    "size",
    "momentum",
    "volatility",
    "liquidity",
    "value_bp",
)

BARRA_DISCLOSURE: str = (
    "Barra-style attribution using self-constructed CNE-like style factors"
)


def _standardize_cross_section(values: np.ndarray, mad_clip: float = 5.0) -> np.ndarray:
    """MAD-winsorize and z-score a 1D cross-sectional vector, filling non-finite entries with 0."""
    out = np.zeros(values.shape, dtype=np.float64)
    finite = np.isfinite(values)
    if int(np.sum(finite)) < 2:
        return out
    valid = values[finite].astype(np.float64, copy=False)
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    if mad > 1e-12:
        bound = mad_clip * 1.4826 * mad
        clipped = np.clip(valid, med - bound, med + bound)
    else:
        clipped = valid
    mean = float(np.mean(clipped))
    std = float(np.std(clipped, ddof=0))
    if std > 1e-12:
        out[finite] = (clipped - mean) / std
    return out


def build_cne_style_exposures(
    daily_df: pl.DataFrame,
    momentum_window: int = 20,
    volatility_window: int = 20,
    liquidity_window: int = 20,
) -> pl.DataFrame:
    """Build strictly causal per-date cross-sectionally standardized CNE-like style exposures.

    Style factor definitions (all using ONLY information ``<= t``):
        - ``size``: ``log(float_mktcap)`` when ``float_mktcap > 0``
        - ``momentum``: ``momentum_window``-day ``adj_close`` return
        - ``volatility``: ``volatility_window``-day rolling std of daily ``adj_close`` returns
        - ``liquidity``: ``liquidity_window``-day rolling mean of ``log1p(turn)``
        - ``value_bp``: ``1.0 / pb_mrq`` when ``pb_mrq > 0``

    Each style factor is cross-sectionally MAD-winsorized and standardized per date ``t``
    using ONLY stocks on date ``t``.

    Args:
        daily_df: A-share daily panel conforming to ``ASHARE_DAILY_SCHEMA``.
        momentum_window: Lookback window in trading days for momentum (default 20).
        volatility_window: Rolling window for return volatility (default 20).
        liquidity_window: Rolling window for turnover liquidity (default 20).

    Returns:
        Polars DataFrame sorted by ``["date", "code"]`` with columns:
        ``["date", "code", "industry", "float_mktcap", "size", "momentum",
        "volatility", "liquidity", "value_bp"]``.
    """
    required = ("date", "code", "adj_close", "float_mktcap", "turn", "pb_mrq", "industry")
    for col in required:
        if col not in daily_df.columns:
            raise ValueError(f"Missing required column '{col}' in daily_df")

    out_schema: dict[str, pl.DataType] = {
        "date": pl.Date,
        "code": pl.Utf8,
        "industry": pl.Utf8,
        "float_mktcap": pl.Float64,
        "size": pl.Float64,
        "momentum": pl.Float64,
        "volatility": pl.Float64,
        "liquidity": pl.Float64,
        "value_bp": pl.Float64,
    }
    if daily_df.is_empty():
        return pl.DataFrame(schema=out_schema)

    # Strictly causal time-series raw factor computation per stock
    raw_df = (
        daily_df.select(
            [
                pl.col("date").cast(pl.Date),
                pl.col("code").cast(pl.Utf8),
                pl.col("industry").cast(pl.Utf8).fill_null("Unknown").alias("industry"),
                pl.col("float_mktcap").cast(pl.Float64),
                pl.col("adj_close").cast(pl.Float64),
                pl.col("turn").cast(pl.Float64),
                pl.col("pb_mrq").cast(pl.Float64),
            ]
        )
        .sort(["code", "date"])
        .with_columns(
            [
                pl.col("adj_close").shift(1).over("code").alias("_prev_close"),
                pl.col("adj_close").shift(momentum_window).over("code").alias("_mom_base"),
            ]
        )
        .with_columns(
            [
                pl.when(
                    pl.col("_prev_close").is_finite()
                    & (pl.col("_prev_close") > 0.0)
                    & pl.col("adj_close").is_finite()
                )
                .then(pl.col("adj_close") / pl.col("_prev_close") - 1.0)
                .otherwise(None)
                .alias("_ret1d"),
                pl.when(pl.col("turn").is_finite() & (pl.col("turn") >= 0.0))
                .then(pl.col("turn").log1p())
                .otherwise(None)
                .alias("_log_turn"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("float_mktcap").is_finite() & (pl.col("float_mktcap") > 0.0))
                .then(pl.col("float_mktcap").log())
                .otherwise(None)
                .alias("_raw_size"),
                pl.when(
                    pl.col("_mom_base").is_finite()
                    & (pl.col("_mom_base") > 0.0)
                    & pl.col("adj_close").is_finite()
                )
                .then(pl.col("adj_close") / pl.col("_mom_base") - 1.0)
                .otherwise(None)
                .alias("_raw_momentum"),
                pl.col("_ret1d")
                .rolling_std(window_size=volatility_window, min_samples=min(5, volatility_window))
                .over("code")
                .alias("_raw_volatility"),
                pl.col("_log_turn")
                .rolling_mean(window_size=liquidity_window, min_samples=1)
                .over("code")
                .alias("_raw_liquidity"),
                pl.when(pl.col("pb_mrq").is_finite() & (pl.col("pb_mrq") > 0.0))
                .then(1.0 / pl.col("pb_mrq"))
                .otherwise(None)
                .alias("_raw_value_bp"),
            ]
        )
        .sort(["date", "code"])
    )

    # Cross-sectional standardization per date (using ONLY date t rows)
    chunks: list[pl.DataFrame] = []
    for _, grp in raw_df.group_by(["date"], maintain_order=True):
        std_cols: dict[str, Any] = {
            "date": grp["date"],
            "code": grp["code"],
            "industry": grp["industry"],
            "float_mktcap": grp["float_mktcap"],
        }
        for factor in STYLE_FACTORS:
            raw_arr = grp[f"_raw_{factor}"].to_numpy()
            std_cols[factor] = _standardize_cross_section(raw_arr)
        chunks.append(pl.DataFrame(std_cols, schema=out_schema))

    return pl.concat(chunks, how="vertical").sort(["date", "code"])


def _solve_cross_sectional_regression(
    x_mat: np.ndarray,
    r_vec: np.ndarray,
    weights: np.ndarray,
    ridge_eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve WLS cross-sectional regression ``r = X f + u`` safely via SVD.

    Handles rank-deficient exposure matrices (e.g., collinear industry dummies or
    more regressors than observations) without singular-matrix failures.
    Always returns ``u = r - X @ f`` so ``X @ f + u == r`` identically.
    """
    n_obs, n_cols = x_mat.shape
    if n_obs == 0 or n_cols == 0:
        return np.zeros(n_cols, dtype=np.float64), r_vec.copy()

    w_clean = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    w_sum = float(np.sum(w_clean))
    if w_sum <= 0.0:
        w_sqrt = np.ones(n_obs, dtype=np.float64)
    else:
        w_norm = w_clean * (float(n_obs) / w_sum)
        w_sqrt = np.sqrt(w_norm)

    xw = w_sqrt[:, None] * x_mat
    rw = w_sqrt * r_vec

    u_svd, sing_vals, vt_svd = np.linalg.svd(xw, full_matrices=False)
    if sing_vals.size == 0 or float(sing_vals[0]) <= 1e-15:
        f_hat = np.zeros(n_cols, dtype=np.float64)
    else:
        s_max = float(sing_vals[0])
        damp = float(ridge_eps) * (s_max * s_max)
        tol = 1e-12 * s_max
        s_inv = np.where(sing_vals > tol, sing_vals / (sing_vals * sing_vals + damp), 0.0)
        f_hat = vt_svd.T @ (s_inv * (u_svd.T @ rw))
        f_hat = np.where(np.isfinite(f_hat), f_hat, 0.0)

    resid = r_vec - x_mat @ f_hat
    return f_hat, resid


def run_barra_attribution(
    weights_df: pl.DataFrame,
    daily_df: pl.DataFrame,
    style_df: pl.DataFrame | None = None,
    style_factors: Sequence[str] = STYLE_FACTORS,
    use_wls: bool = True,
    ridge_eps: float = 1e-8,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run strictly causal daily Barra-style active return attribution.

    Timing convention:
        Exposures ``X_{t-1}`` and active weights ``w_active_{t-1} = weight_{t-1} - bench_weight_{t-1}``
        at the close of trading day ``t-1`` explain realized stock returns
        ``r_t = adj_close_t / adj_close_{t-1} - 1.0`` on trading day ``t``.

    Exact Daily Identity:
        ``sum_k style_k_contrib_t + industry_contrib_t + specific_alpha_t == total_active_ret_t``
        holds with ``abs(error) < 1e-10`` on every single day ``t``.

    Args:
        weights_df: DataFrame with ``date``, ``code``, ``weight``, and ``bench_weight``.
        daily_df: Daily market panel with ``date``, ``code``, ``adj_close``, ``float_mktcap``,
            ``industry``, ``turn``, ``pb_mrq``.
        style_df: Optional precomputed output of :func:`build_cne_style_exposures`.
        style_factors: Style factor column names (default 5 CNE-like style factors).
        use_wls: Whether to weight cross-sectional regression by ``sqrt(float_mktcap)`` (default True).
        ridge_eps: Tiny SVD damping factor for rank-deficient industry dummies.

    Returns:
        Tuple ``(daily_attr_df, summary_dict)``.
    """
    for col in ("date", "code", "weight", "bench_weight"):
        if col not in weights_df.columns:
            raise ValueError(f"Missing required column '{col}' in weights_df")
    for col in ("date", "code", "adj_close"):
        if col not in daily_df.columns:
            raise ValueError(f"Missing required column '{col}' in daily_df")

    factor_list = list(style_factors)
    if style_df is None:
        style_df = build_cne_style_exposures(daily_df)
    else:
        for col in ("date", "code", "industry", *factor_list):
            if col not in style_df.columns:
                raise ValueError(f"Missing required column '{col}' in style_df")

    daily_schema: dict[str, pl.DataType] = {
        "date": pl.Date,
        "total_active_ret": pl.Float64,
        **{f"{f}_contrib": pl.Float64 for f in factor_list},
        "style_total_contrib": pl.Float64,
        "industry_contrib": pl.Float64,
        "specific_alpha": pl.Float64,
        "identity_error": pl.Float64,
        **{f"{f}_exp": pl.Float64 for f in factor_list},
    }

    empty_summary: dict[str, Any] = {
        "disclosure": BARRA_DISCLOSURE,
        "style_factors": factor_list,
        "n_days": 0,
        "cum_total_active_ret": 0.0,
        "cum_style_contrib": {f: 0.0 for f in factor_list},
        "cum_style_total_contrib": 0.0,
        "cum_industry_contrib": 0.0,
        "cum_specific_alpha": 0.0,
        "cum_identity_error": 0.0,
        "max_daily_identity_error": 0.0,
        "alpha_share_pct": 0.0,
        "alpha_abs_share_pct": 0.0,
        "mean_abs_style_exposure": {f: 0.0 for f in factor_list},
    }
    if weights_df.is_empty() or daily_df.is_empty() or style_df.is_empty():
        return pl.DataFrame(schema=daily_schema), empty_summary

    # Compute strictly causal close-to-close stock returns r_t = adj_close_t / adj_close_{t-1} - 1
    ret_df = (
        daily_df.select(
            [
                pl.col("date").cast(pl.Date),
                pl.col("code").cast(pl.Utf8),
                pl.col("adj_close").cast(pl.Float64),
            ]
        )
        .sort(["code", "date"])
        .with_columns(pl.col("adj_close").shift(1).over("code").alias("_prev_close"))
        .with_columns(
            pl.when(
                pl.col("_prev_close").is_finite()
                & (pl.col("_prev_close") > 0.0)
                & pl.col("adj_close").is_finite()
            )
            .then(pl.col("adj_close") / pl.col("_prev_close") - 1.0)
            .otherwise(0.0)
            .alias("ret")
        )
        .select(["date", "code", "ret"])
    )

    # Map trading date index from daily_df so day t-1 pairs with immediately next market day t
    market_dates = sorted(daily_df["date"].cast(pl.Date).unique().to_list())
    if len(market_dates) < 2:
        return pl.DataFrame(schema=daily_schema), empty_summary
    next_date_map = {market_dates[i]: market_dates[i + 1] for i in range(len(market_dates) - 1)}

    # Partition frames by date once for O(1) lookup per trading day
    ret_by_date: dict[Any, dict[str, float]] = {}
    for (d_val,), grp in ret_df.group_by(["date"], maintain_order=False):
        ret_by_date[d_val] = dict(
            zip(grp["code"].to_list(), grp["ret"].to_list(), strict=False)
        )

    style_cols = ["code", "industry", *factor_list]
    if "float_mktcap" in style_df.columns:
        style_cols.append("float_mktcap")
    style_by_date: dict[Any, pl.DataFrame] = {}
    for (d_val,), grp in style_df.select(["date", *style_cols]).group_by(["date"], maintain_order=False):
        style_by_date[d_val] = grp.sort("code")

    w_norm = weights_df.select(
        [
            pl.col("date").cast(pl.Date),
            pl.col("code").cast(pl.Utf8),
            (
                pl.col("weight").cast(pl.Float64).fill_null(0.0)
                - pl.col("bench_weight").cast(pl.Float64).fill_null(0.0)
            ).alias("active_w"),
        ]
    )
    weights_by_date: dict[Any, dict[str, float]] = {}
    for (d_val,), grp in w_norm.group_by(["date"], maintain_order=False):
        weights_by_date[d_val] = dict(
            zip(grp["code"].to_list(), grp["active_w"].to_list(), strict=False)
        )

    weight_dates = sorted(weights_by_date.keys())
    k_style = len(factor_list)
    rows: list[dict[str, Any]] = []

    for d_prev in weight_dates:
        d_curr = next_date_map.get(d_prev)
        if d_curr is None:
            continue
        if d_prev not in style_by_date or d_curr not in ret_by_date:
            continue

        s_grp = style_by_date[d_prev]
        w_map = weights_by_date[d_prev]
        r_map = ret_by_date[d_curr]

        # Universe on day t-1: union of style panel codes and weighted codes (sorted for determinism)
        style_codes = s_grp["code"].to_list()
        style_idx = {c: idx for idx, c in enumerate(style_codes)}
        all_codes = sorted(set(style_codes) | set(w_map.keys()))
        n_assets = len(all_codes)
        if n_assets == 0:
            continue

        s_mat = np.zeros((n_assets, k_style), dtype=np.float64)
        w_act = np.zeros(n_assets, dtype=np.float64)
        r_vec = np.zeros(n_assets, dtype=np.float64)
        reg_weights = np.ones(n_assets, dtype=np.float64)
        industries: list[str] = ["Unknown"] * n_assets

        style_arrays = {f: s_grp[f].to_numpy() for f in factor_list}
        ind_list = s_grp["industry"].to_list()
        mktcap_arr = (
            s_grp["float_mktcap"].to_numpy()
            if "float_mktcap" in s_grp.columns
            else np.ones(len(style_codes), dtype=np.float64)
        )

        for i, code in enumerate(all_codes):
            w_act[i] = float(w_map.get(code, 0.0))
            r_val = float(r_map.get(code, 0.0))
            r_vec[i] = r_val if np.isfinite(r_val) else 0.0
            s_i = style_idx.get(code)
            if s_i is not None:
                ind_v = ind_list[s_i]
                industries[i] = str(ind_v) if ind_v is not None else "Unknown"
                for k_idx, f_name in enumerate(factor_list):
                    v = float(style_arrays[f_name][s_i])
                    s_mat[i, k_idx] = v if np.isfinite(v) else 0.0
                if use_wls:
                    mc = float(mktcap_arr[s_i])
                    reg_weights[i] = np.sqrt(mc) if np.isfinite(mc) and mc > 0.0 else 0.0
            else:
                if use_wls:
                    reg_weights[i] = 0.0

        # Build industry dummy matrix (N x K_ind)
        unique_inds = sorted(set(industries))
        ind_to_col = {ind: j for j, ind in enumerate(unique_inds)}
        ind_mat = np.zeros((n_assets, len(unique_inds)), dtype=np.float64)
        for i, ind in enumerate(industries):
            ind_mat[i, ind_to_col[ind]] = 1.0

        x_mat = np.concatenate([s_mat, ind_mat], axis=1)
        f_hat, u_resid = _solve_cross_sectional_regression(
            x_mat=x_mat,
            r_vec=r_vec,
            weights=reg_weights if use_wls else np.ones(n_assets, dtype=np.float64),
            ridge_eps=ridge_eps,
        )

        f_style = f_hat[:k_style]
        f_ind = f_hat[k_style:]

        active_style_exp = w_act @ s_mat  # (K_style,)
        style_contribs = active_style_exp * f_style  # (K_style,)
        style_total_contrib = float(np.sum(style_contribs))
        industry_contrib = float((w_act @ ind_mat) @ f_ind)
        specific_alpha = float(w_act @ u_resid)
        total_active_ret = float(w_act @ r_vec)
        identity_error = float(
            abs((style_total_contrib + industry_contrib + specific_alpha) - total_active_ret)
        )

        row: dict[str, Any] = {
            "date": d_curr,
            "total_active_ret": total_active_ret,
            "style_total_contrib": style_total_contrib,
            "industry_contrib": industry_contrib,
            "specific_alpha": specific_alpha,
            "identity_error": identity_error,
        }
        for k_idx, f_name in enumerate(factor_list):
            row[f"{f_name}_contrib"] = float(style_contribs[k_idx])
            row[f"{f_name}_exp"] = float(active_style_exp[k_idx])
        rows.append(row)

    if not rows:
        return pl.DataFrame(schema=daily_schema), empty_summary

    daily_attr_df = pl.DataFrame(rows, schema=daily_schema).sort("date")

    cum_total_active = float(daily_attr_df["total_active_ret"].sum())
    cum_style_contrib = {
        f: float(daily_attr_df[f"{f}_contrib"].sum()) for f in factor_list
    }
    cum_style_total = float(sum(cum_style_contrib.values()))
    cum_industry = float(daily_attr_df["industry_contrib"].sum())
    cum_specific = float(daily_attr_df["specific_alpha"].sum())
    cum_identity_error = float(
        abs((cum_style_total + cum_industry + cum_specific) - cum_total_active)
    )
    max_daily_error = float(daily_attr_df["identity_error"].max())

    if abs(cum_total_active) > 1e-12:
        alpha_share_pct = float((cum_specific / cum_total_active) * 100.0)
    else:
        alpha_share_pct = 0.0

    abs_denom = (
        sum(abs(v) for v in cum_style_contrib.values())
        + abs(cum_industry)
        + abs(cum_specific)
    )
    alpha_abs_share_pct = (
        float((abs(cum_specific) / abs_denom) * 100.0) if abs_denom > 1e-12 else 0.0
    )

    mean_abs_style_exposure = {
        f: float(np.mean(np.abs(daily_attr_df[f"{f}_exp"].to_numpy())))
        for f in factor_list
    }

    summary: dict[str, Any] = {
        "disclosure": BARRA_DISCLOSURE,
        "style_factors": factor_list,
        "n_days": int(daily_attr_df.height),
        "cum_total_active_ret": cum_total_active,
        "cum_style_contrib": cum_style_contrib,
        "cum_style_total_contrib": cum_style_total,
        "cum_industry_contrib": cum_industry,
        "cum_specific_alpha": cum_specific,
        "cum_identity_error": cum_identity_error,
        "max_daily_identity_error": max_daily_error,
        "alpha_share_pct": alpha_share_pct,
        "alpha_abs_share_pct": alpha_abs_share_pct,
        "mean_abs_style_exposure": mean_abs_style_exposure,
    }
    return daily_attr_df, summary
