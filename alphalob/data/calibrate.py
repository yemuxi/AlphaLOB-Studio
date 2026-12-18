"""Calibrate synthetic L2 LOB simulator parameters from real Binance aggTrades & bookDepth.

STRICT PROVENANCE & TEST-PERIOD LOCK:
- Calibration (`run_calibration`) ALWAYS loads `split="train", allow_test=False`.
- Test dates (`2024-12-08`..`2024-12-10`) are NEVER accessed during calibration.
- All outputs carry `simulated=True` and explicit disclosure text.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from alphalob.config import compute_config_hash, get_git_commit, load_yaml
from alphalob.data.crypto import clean_aggtrades, load_crypto_split
from alphalob.schema import (
    CRYPTO_DEPTH_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)

DEFAULT_DISCLOSURE = "simulated, calibrated on Binance trades and bookDepth"


@dataclass
class SimulatorParams:
    """Calibrated parameters for the hybrid synthetic L2 limit order book simulator.

    Model dynamics (Cont-Stoikov-Talreja style birth-death around real trade anchor):
        - Limit arrival volume rate at level `k`: `lambda_k = lambda0 * exp(-alpha * k)`
        - Proportional cancellation rate at level `k`: `theta * q_k`
        - Equilibrium depth at level `k`: `q_k = lambda_k / theta`
    """

    tick_size: float = 0.1
    n_levels: int = 20
    lambda0: float = 5.0
    alpha: float = 0.45
    theta: float = 0.35
    initial_level_qty: list[float] = field(default_factory=list)
    base_spread_ticks: int = 1
    impact_coef: float = 0.0
    mean_trade_rate_per_sec: float = 1.0
    mean_trade_qty: float = 0.15
    simulated: bool = True
    disclosure: str = DEFAULT_DISCLOSURE

    def __post_init__(self) -> None:
        self.tick_size = float(self.tick_size)
        self.n_levels = int(self.n_levels)
        self.lambda0 = float(self.lambda0)
        self.alpha = float(self.alpha)
        self.theta = float(self.theta)
        self.base_spread_ticks = int(self.base_spread_ticks)
        self.impact_coef = float(self.impact_coef)
        self.mean_trade_rate_per_sec = float(self.mean_trade_rate_per_sec)
        self.mean_trade_qty = float(self.mean_trade_qty)
        self.simulated = bool(self.simulated)

        if self.tick_size <= 0.0 or not np.isfinite(self.tick_size):
            raise ValueError(f"tick_size must be positive finite, got {self.tick_size}")
        if self.n_levels < 1:
            raise ValueError(f"n_levels must be >= 1, got {self.n_levels}")
        if self.lambda0 <= 0.0 or not np.isfinite(self.lambda0):
            raise ValueError(f"lambda0 must be positive finite, got {self.lambda0}")
        if self.alpha <= 0.0 or not np.isfinite(self.alpha):
            raise ValueError(f"alpha must be positive finite, got {self.alpha}")
        if self.theta <= 0.0 or not np.isfinite(self.theta):
            raise ValueError(f"theta must be positive finite, got {self.theta}")
        if self.base_spread_ticks < 1:
            raise ValueError(f"base_spread_ticks must be >= 1, got {self.base_spread_ticks}")
        if self.mean_trade_rate_per_sec <= 0.0 or not np.isfinite(self.mean_trade_rate_per_sec):
            raise ValueError(
                f"mean_trade_rate_per_sec must be positive finite, got {self.mean_trade_rate_per_sec}"
            )
        if self.mean_trade_qty <= 0.0 or not np.isfinite(self.mean_trade_qty):
            raise ValueError(f"mean_trade_qty must be positive finite, got {self.mean_trade_qty}")

        if self.initial_level_qty is None or len(self.initial_level_qty) == 0:
            levels = np.arange(self.n_levels, dtype=np.float64)
            q = (self.lambda0 * np.exp(-self.alpha * levels)) / self.theta
            self.initial_level_qty = [float(x) for x in q]
        else:
            arr = np.asarray(self.initial_level_qty, dtype=np.float64)
            if arr.ndim != 1 or arr.shape[0] != self.n_levels:
                raise ValueError(
                    f"initial_level_qty must have length {self.n_levels}, got shape {arr.shape}"
                )
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
                raise ValueError("All initial_level_qty entries must be finite and strictly positive.")
            self.initial_level_qty = [float(x) for x in arr]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a JSON-compatible dictionary."""
        return asdict(self)


def _fit_depth_profile(
    depth_df: pl.DataFrame,
    default_alpha: float = 0.45,
) -> tuple[float, float, float, float, list[float], list[float], list[float]]:
    """Extract empirical cumulative depth across |percentage| bands and fit exponential decay.

    Returns:
        (alpha, first_band_pct, first_band_cum_depth, mape, mae, pcts, cum_obs, cum_hat)
        Wait — returns tuple of:
        (alpha, first_band_pct, first_band_cum_depth, mape, mae, pcts, cum_obs, cum_hat)
    """
    clean_depth = depth_df.drop_nulls(subset=["percentage", "depth"]).filter(
        pl.col("percentage").is_finite()
        & (pl.col("percentage").abs() > 0.0)
        & pl.col("depth").is_finite()
        & (pl.col("depth") > 0.0)
    )
    if clean_depth.height == 0:
        raise ValueError("depth_df contains no valid positive depth rows.")

    bands = (
        clean_depth.with_columns(pl.col("percentage").abs().alias("abs_pct"))
        .group_by("abs_pct")
        .agg(pl.col("depth").mean().alias("cum_depth"))
        .sort("abs_pct")
    )
    pcts = bands["abs_pct"].to_numpy().astype(np.float64)
    cum_obs = bands["cum_depth"].to_numpy().astype(np.float64)
    # Enforce non-decreasing cumulative depth in case of minor sampling noise across bands
    cum_mono = np.maximum.accumulate(cum_obs)
    inc_obs = np.diff(np.concatenate(([0.0], cum_mono)))

    if len(pcts) >= 2:
        pos_mask = inc_obs > 1e-12
        if int(np.sum(pos_mask)) >= 2:
            x = pcts[pos_mask] - pcts[0]
            y = np.log(inc_obs[pos_mask])
            slope, intercept = np.polyfit(x, y, 1)
            raw_alpha = float(-slope)
            alpha = float(np.clip(raw_alpha, 0.05, 1.5))
            # Refit scale A with clamped alpha so total cumulative error is minimized
            basis = np.cumsum(np.exp(-alpha * (pcts - pcts[0])))
            scale = float(np.dot(basis, cum_obs) / max(float(np.dot(basis, basis)), 1e-12))
            cum_hat = scale * basis
        else:
            alpha = float(default_alpha)
            basis = np.cumsum(np.exp(-alpha * (pcts - pcts[0])))
            scale = float(np.dot(basis, cum_obs) / max(float(np.dot(basis, basis)), 1e-12))
            cum_hat = scale * basis
    else:
        alpha = float(default_alpha)
        cum_hat = cum_obs.copy()

    abs_err = np.abs(cum_obs - cum_hat)
    mape = float(np.mean(abs_err / np.maximum(cum_obs, 1e-12)))
    mae = float(np.mean(abs_err))

    return (
        alpha,
        float(pcts[0]),
        float(cum_obs[0]),
        mape,
        mae,
        [float(v) for v in pcts],
        [float(v) for v in cum_obs],
        [float(v) for v in cum_hat],
    )


def _estimate_impact_and_spread(
    trades_df: pl.DataFrame,
    tick_size: float,
) -> tuple[float, float, float, int]:
    """Estimate short-horizon signed-volume price impact (ticks/unit) and base spread (ticks).

    Uses 1-second buckets (`dp_ticks = impact_coef * signed_vol`) with gap filtering (`<= 5s`).
    Falls back to trade-level regression if fewer than 5 buckets exist.
    """
    # Empirical base spread from consecutive opposite-side trades within 500ms
    prices = trades_df["price"].to_numpy()
    ts_ms = trades_df["ts_ms"].to_numpy()
    is_bm = trades_df["is_buyer_maker"].to_numpy()

    base_spread_ticks = 1
    if len(prices) >= 2:
        dt_ms = np.diff(ts_ms)
        opp_mask = (is_bm[1:] != is_bm[:-1]) & (dt_ms >= 0) & (dt_ms <= 500)
        if np.any(opp_mask):
            diffs_ticks = np.abs(np.diff(prices)[opp_mask]) / tick_size
            pos_diffs = diffs_ticks[diffs_ticks >= 0.5]
            if len(pos_diffs) > 0:
                base_spread_ticks = max(1, int(round(float(np.median(pos_diffs)))))

    # 1-second bucketed signed-volume impact regression
    buckets = (
        trades_df.with_columns(
            [
                (pl.col("ts_ms") // 1000).alias("sec"),
                pl.when(pl.col("is_buyer_maker"))
                .then(-pl.col("qty"))
                .otherwise(pl.col("qty"))
                .alias("signed_qty"),
            ]
        )
        .group_by("sec")
        .agg(
            [
                pl.col("price").last().alias("p_close"),
                pl.col("signed_qty").sum().alias("signed_vol"),
            ]
        )
        .sort("sec")
    )

    if buckets.height >= 5:
        sec_arr = buckets["sec"].to_numpy()
        p_close = buckets["p_close"].to_numpy()
        sv_all = buckets["signed_vol"].to_numpy()
        dsec = np.diff(sec_arr)
        valid = (dsec > 0) & (dsec <= 5)
        if int(np.sum(valid)) < 3:
            valid = dsec > 0
        dp_ticks = (p_close[1:][valid] - p_close[:-1][valid]) / tick_size
        sv = sv_all[1:][valid]
    elif len(prices) >= 3:
        dp_ticks = np.diff(prices) / tick_size
        signs = np.where(is_bm[1:], -1.0, 1.0)
        sv = signs * trades_df["qty"].to_numpy()[1:]
    else:
        return 0.0, 0.0, 0.0, base_spread_ticks

    denom = float(np.dot(sv, sv))
    if denom <= 1e-18 or len(dp_ticks) == 0:
        return 0.0, 0.0, 0.0, base_spread_ticks

    beta = float(np.dot(sv, dp_ticks) / denom)
    pred = beta * sv
    ss_res = float(np.sum((dp_ticks - pred) ** 2))
    ss_tot = float(np.sum((dp_ticks - float(np.mean(dp_ticks))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 0.0
    mae_ticks = float(np.mean(np.abs(dp_ticks - pred)))

    return beta, r2, mae_ticks, base_spread_ticks


def calibrate_simulator_params(
    trades_df: pl.DataFrame,
    depth_df: pl.DataFrame,
    tick_size: float = 0.1,
    n_levels: int = 20,
) -> tuple[SimulatorParams, dict[str, Any]]:
    """Calibrate `SimulatorParams` and honest diagnostics from real `aggTrades` + `bookDepth`.

    Args:
        trades_df: Polars DataFrame conforming to `CRYPTO_TRADES_SCHEMA`.
        depth_df: Polars DataFrame conforming to `CRYPTO_DEPTH_SCHEMA`.
        tick_size: Price tick size (e.g. `0.1` for BTCUSDT).
        n_levels: Number of simulated L2 levels per side.

    Returns:
        Tuple `(params, diagnostics)` where `params` is a `SimulatorParams` instance with
        equilibrium depth `q_k = lambda_k / theta` matching observed top-of-book liquidity
        and depth decay, and `diagnostics` contains honest calibration metrics and disclosures.
    """
    if tick_size <= 0.0 or not np.isfinite(tick_size):
        raise ValueError(f"tick_size must be positive finite, got {tick_size}")
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")

    trades = clean_aggtrades(trades_df)
    depth = cast_polars_schema(depth_df, CRYPTO_DEPTH_SCHEMA, select_only=True)
    validate_polars_schema(depth, CRYPTO_DEPTH_SCHEMA)

    if trades.height == 0:
        raise ValueError("trades_df is empty after cleaning; cannot calibrate simulator.")
    if depth.height == 0:
        raise ValueError("depth_df is empty; cannot calibrate simulator.")

    # 1. Empirical depth profile decay & diagnostics from bookDepth
    (
        alpha,
        first_band_pct,
        first_band_cum_depth,
        depth_mape,
        depth_mae,
        depth_bands_pct,
        depth_bands_emp,
        depth_bands_mod,
    ) = _fit_depth_profile(depth)

    # 2. Trade arrival rate, size distribution, and signed-volume price impact from aggTrades
    n_trades = int(trades.height)
    ts_min = int(trades["ts_ms"][0])
    ts_max = int(trades["ts_ms"][-1])
    duration_sec = (ts_max - ts_min) / 1000.0
    if duration_sec <= 0.0:
        duration_sec = max(n_trades * 0.1, 1.0)
    trade_rate_per_sec = float(n_trades / duration_sec)

    mean_trade_qty = float(trades["qty"].mean())
    median_trade_qty = float(trades["qty"].median())
    median_price = float(trades["price"].median())

    impact_coef_raw, impact_r2, impact_mae_ticks, base_spread_ticks = _estimate_impact_and_spread(
        trades, tick_size=tick_size
    )

    # 3. Calibrate equilibrium depth profile q_k = (lambda0 * exp(-alpha * k)) / theta
    # Anchor A: average depth per tick in the innermost bookDepth band (0..first_band_pct%)
    ticks_in_first_band = max((first_band_pct / 100.0) * median_price / tick_size, 1.0)
    depth_per_tick_band = first_band_cum_depth / ticks_in_first_band

    # Anchor B: impact-implied liquidity per tick (~ 1 / impact_coef when impact_coef > 0)
    if impact_coef_raw > 1e-9 and np.isfinite(impact_coef_raw):
        impact_coef = float(impact_coef_raw)
        depth_per_tick_impact = 1.0 / impact_coef
        blended_depth_per_tick = 0.5 * (depth_per_tick_band + depth_per_tick_impact)
    else:
        impact_coef = float(max(impact_coef_raw, 0.0))
        blended_depth_per_tick = depth_per_tick_band

    # Map total top-n_levels depth to exponential profile q_k = q0 * exp(-alpha * k)
    levels = np.arange(n_levels, dtype=np.float64)
    exp_weights = np.exp(-alpha * levels)
    sum_exp = float(np.sum(exp_weights))

    # Ensure total top-n_levels depth sustains empirical order sizes
    min_top_book_depth = max(n_levels * mean_trade_qty * 0.5, 1e-3)
    target_total_depth = max(n_levels * blended_depth_per_tick, min_top_book_depth)
    q0 = float(target_total_depth / max(sum_exp, 1e-12))

    # Calibrate cancellation rate theta from empirical per-side trade volume turnover V_side / q0
    per_side_vol_rate = 0.5 * trade_rate_per_sec * mean_trade_qty
    theta = float(np.clip(per_side_vol_rate / max(q0, 1e-9), 0.05, 5.0))
    # Exact equilibrium relation: q_k = lambda_k / theta  =>  lambda0 = q0 * theta
    lambda0 = float(q0 * theta)
    initial_level_qty = [float((lambda0 * np.exp(-alpha * k)) / theta) for k in range(n_levels)]

    params = SimulatorParams(
        tick_size=tick_size,
        n_levels=n_levels,
        lambda0=lambda0,
        alpha=alpha,
        theta=theta,
        initial_level_qty=initial_level_qty,
        base_spread_ticks=base_spread_ticks,
        impact_coef=impact_coef,
        mean_trade_rate_per_sec=trade_rate_per_sec,
        mean_trade_qty=mean_trade_qty,
        simulated=True,
        disclosure=DEFAULT_DISCLOSURE,
    )

    diagnostics: dict[str, Any] = {
        "depth_profile_mape": depth_mape,
        "depth_profile_mae": depth_mae,
        "trade_rate_per_sec": trade_rate_per_sec,
        "impact_r2": impact_r2,
        "impact_mae_ticks": impact_mae_ticks,
        "impact_coef_ticks_per_unit": impact_coef,
        "n_trades_used": n_trades,
        "n_depth_rows_used": int(depth.height),
        "mean_trade_qty": mean_trade_qty,
        "median_trade_qty": median_trade_qty,
        "base_spread_ticks": base_spread_ticks,
        "calibrated_alpha": alpha,
        "calibrated_lambda0": lambda0,
        "calibrated_theta": theta,
        "depth_bands_pct": depth_bands_pct,
        "depth_bands_empirical": depth_bands_emp,
        "depth_bands_modeled": depth_bands_mod,
        "simulated": True,
        "disclosure": DEFAULT_DISCLOSURE,
    }
    return params, diagnostics


def run_calibration(
    raw_dir: Path | str,
    report_path: Path | str | None = None,
    cfg: dict[str, Any] | None = None,
) -> tuple[SimulatorParams, dict[str, Any]]:
    """Run full train-split calibration (strictly `split="train", allow_test=False`).

    Args:
        raw_dir: Root crypto raw data directory.
        report_path: Optional path to write JSON calibration report (e.g. `reports/sim_calibration.json`).
        cfg: Optional config dictionary. Loads `configs/data.yaml` when None.

    Returns:
        Tuple `(params, report_dict)` with provenance (`git_commit`, `config_hash`,
        `data_range`, `simulated=True`).
    """
    full_cfg = cfg if cfg is not None else load_yaml("data")
    crypto_cfg = full_cfg["crypto"] if "crypto" in full_cfg else full_cfg
    sim_cfg = crypto_cfg.get("simulator", {})

    tick_size = float(crypto_cfg.get("tick_size", 0.1))
    n_levels = int(sim_cfg.get("n_levels", 20))
    symbol = str(crypto_cfg.get("symbol", "BTCUSDT"))

    # STRICT TEST-PERIOD LOCK: ALWAYS split="train", allow_test=False
    split_data = load_crypto_split(
        raw_dir=raw_dir,
        split="train",
        allow_test=False,
        cfg=full_cfg,
    )
    if not split_data:
        raise ValueError("No training dates loaded for crypto simulator calibration.")

    dates = list(split_data.keys())
    all_trades = pl.concat([pair[0] for pair in split_data.values()], how="vertical").sort(
        "ts_ms", maintain_order=True
    )
    all_depth = pl.concat([pair[1] for pair in split_data.values()], how="vertical").sort(
        ["ts_ms", "percentage"], maintain_order=True
    )

    params, diagnostics = calibrate_simulator_params(
        trades_df=all_trades,
        depth_df=all_depth,
        tick_size=tick_size,
        n_levels=n_levels,
    )

    report: dict[str, Any] = {
        **diagnostics,
        "symbol": symbol,
        "train_dates": dates,
        "data_range": f"{dates[0]}..{dates[-1]}",
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
        "simulated": True,
        "disclosure": params.disclosure,
        "params": params.to_dict(),
    }

    if report_path is not None:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)

    return params, report
