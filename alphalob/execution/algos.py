"""Baseline optimal execution algorithms on ``InteractiveLOBEnv``.

Implements:
- ``BaseExecutor``: abstract execution interface returning IS metrics & fills.
- ``TWAPExecutor``: uniform time-weighted slicing with passive-touch posting and
  interval/terminal sweep for high completion.
- ``VWAPExecutor`` + ``fit_vwap_profile``: intraday volume-curve slicing fitted
  STRICTLY on ``train_dates`` (raises ``PermissionError`` on test-date leakage).
- ``AlmgrenChrissExecutor`` + ``compute_almgren_chriss_trajectory``: exact closed-form
  Almgren-Chriss trajectory ``x_k = X * sinh(kappa * (T - t_k)) / sinh(kappa * T)``
  with strictly causal volatility estimation.
"""

from __future__ import annotations

import datetime as dt
import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import polars as pl

from alphalob.config import load_yaml
from alphalob.engine.lob_engine import InteractiveLOBEnv, QTY_EPS
from alphalob.execution.is_metrics import compute_implementation_shortfall
from alphalob.schema import (
    EVENT_TRADE_MARKET,
    ORDER_TYPE_LIMIT,
    ORDER_TYPE_MARKET,
    SIDE_ASK,
    SIDE_BID,
)

__all__ = [
    "BaseExecutor",
    "TWAPExecutor",
    "VWAPExecutor",
    "AlmgrenChrissExecutor",
    "fit_vwap_profile",
    "compute_almgren_chriss_trajectory",
    "estimate_causal_volatility",
]

_SEC_PER_DAY = 86_400
_MIN_EPOCH_MS = 1_577_836_800_000  # 2020-01-01T00:00:00Z


def _load_crypto_test_dates(cfg: dict[str, Any] | None = None) -> set[str]:
    """Return the union of configured crypto ``test_dates`` from ``configs/data.yaml`` and ``cfg``."""
    test_dates: set[str] = set()
    try:
        data_cfg = load_yaml("data")
        for d in data_cfg.get("crypto", {}).get("test_dates", []):
            test_dates.add(str(d))
    except FileNotFoundError:
        pass

    if cfg is not None:
        if "crypto" in cfg and isinstance(cfg["crypto"], dict):
            for d in cfg["crypto"].get("test_dates", []):
                test_dates.add(str(d))
        if "test_dates" in cfg and isinstance(cfg["test_dates"], (list, tuple, set)):
            for d in cfg["test_dates"]:
                test_dates.add(str(d))
    return test_dates


def _utc_dates_from_ts_ms(ts_ms: np.ndarray) -> set[str]:
    """Extract distinct UTC ``YYYY-MM-DD`` strings from epoch-millisecond timestamps."""
    if len(ts_ms) == 0:
        return set()
    arr = np.asarray(ts_ms, dtype=np.int64)
    epoch_mask = arr >= _MIN_EPOCH_MS
    if not np.any(epoch_mask):
        return set()
    day_ids = np.unique(arr[epoch_mask] // (_SEC_PER_DAY * 1000))
    out: set[str] = set()
    for did in day_ids:
        d_str = dt.datetime.fromtimestamp(int(did) * _SEC_PER_DAY, tz=dt.timezone.utc).strftime(
            "%Y-%m-%d"
        )
        out.add(d_str)
    return out


def fit_vwap_profile(
    train_trades_dict: dict[str, pl.DataFrame | tuple[pl.DataFrame, Any]],
    n_buckets: int = 96,
    smoothing: float = 0.05,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit an intraday volume profile curve strictly on training dates.

    Args:
        train_trades_dict: Mapping ``{date_str: trades_df}`` or
            ``{date_str: (trades_df, depth_df)}`` (as returned by ``load_crypto_split``).
            Each ``trades_df`` must contain ``ts_ms`` and ``qty`` columns.
        n_buckets: Number of equal-width intraday buckets over 24 hours (e.g. 24 or 96).
        smoothing: Non-negative uniform smoothing fraction preventing zero-weight buckets.
        cfg: Optional config dict (merged with ``configs/data.yaml`` test-date lock).

    Returns:
        Dictionary with ``weights`` (1D ``np.ndarray`` summing to 1.0),
        ``n_buckets``, ``train_dates``, and ``total_volume``.

    Raises:
        PermissionError: If any date key or trade timestamp falls in ``test_dates``.
        ValueError: If ``train_trades_dict`` is empty or ``n_buckets < 1``.
    """
    n_b = int(n_buckets)
    if n_b < 1:
        raise ValueError(f"n_buckets must be >= 1, got {n_buckets}")
    if float(smoothing) < 0.0:
        raise ValueError(f"smoothing must be >= 0, got {smoothing}")
    if not train_trades_dict:
        raise ValueError("train_trades_dict cannot be empty.")

    test_dates = _load_crypto_test_dates(cfg)
    bucket_vol = np.zeros(n_b, dtype=np.float64)
    train_dates: list[str] = []

    for date_key, val in sorted(train_trades_dict.items()):
        date_str = str(date_key)
        if date_str in test_dates:
            raise PermissionError(
                f"Test-period lock violation: date {date_str!r} is in crypto test_dates "
                "and must NEVER be used to fit VWAP volume profile."
            )
        trades_df = val[0] if isinstance(val, (tuple, list)) else val
        if not isinstance(trades_df, pl.DataFrame):
            raise TypeError(
                f"Expected Polars DataFrame for key {date_str!r}, got {type(trades_df).__name__}"
            )
        if "ts_ms" not in trades_df.columns or "qty" not in trades_df.columns:
            raise ValueError(f"trades_df for {date_str!r} must contain 'ts_ms' and 'qty' columns.")

        ts_ms = trades_df["ts_ms"].to_numpy().astype(np.int64)
        ts_dates = _utc_dates_from_ts_ms(ts_ms)
        leak_dates = ts_dates.intersection(test_dates)
        if leak_dates:
            raise PermissionError(
                f"Test-period lock violation: trades under key {date_str!r} contain "
                f"timestamps from test_dates {sorted(leak_dates)}."
            )

        qtys = trades_df["qty"].to_numpy().astype(np.float64)
        valid = np.isfinite(qtys) & (qtys > 0.0)
        if np.any(valid):
            sec_of_day = (ts_ms[valid] // 1000) % _SEC_PER_DAY
            b_idx = (sec_of_day * n_b) // _SEC_PER_DAY
            b_idx = np.clip(b_idx, 0, n_b - 1)
            np.add.at(bucket_vol, b_idx, qtys[valid])

        train_dates.append(date_str)

    total_vol = float(np.sum(bucket_vol))
    if total_vol <= 0.0:
        weights = np.full(n_b, 1.0 / float(n_b), dtype=np.float64)
    else:
        pos_mask = bucket_vol > 0.0
        mean_pos = float(np.mean(bucket_vol[pos_mask]))
        eps = float(smoothing) * mean_pos
        smoothed = bucket_vol + eps
        weights = smoothed / float(np.sum(smoothed))

    return {
        "weights": weights,
        "n_buckets": n_b,
        "train_dates": train_dates,
        "total_volume": total_vol,
    }


def compute_almgren_chriss_trajectory(
    target_qty: float,
    n_steps: int,
    horizon_sec: float,
    sigma: float,
    eta: float,
    risk_aversion: float,
) -> np.ndarray:
    """Compute exact closed-form Almgren-Chriss remaining-inventory trajectory ``x_k``.

    Formula:
        ``x_k = X * sinh(kappa * (T - t_k)) / sinh(kappa * T)``
        where ``kappa = sqrt(risk_aversion * sigma**2 / eta)``,
        with linear limit ``x_k = X * (1 - t_k / T)`` as ``kappa * T -> 0``.

    Args:
        target_qty: Total parent order quantity ``X`` (> 0).
        n_steps: Number of execution intervals ``N`` (>= 1).
        horizon_sec: Total execution horizon ``T`` in seconds (> 0).
        sigma: Volatility parameter (>= 0).
        eta: Temporary market-impact parameter (> 0).
        risk_aversion: Risk-aversion parameter ``lambda`` (>= 0).

    Returns:
        1D ``np.ndarray`` of shape ``(n_steps + 1,)`` with ``x[0] == target_qty``
        and ``x[n_steps] == 0.0``.
    """
    X = float(target_qty)
    N = int(n_steps)
    T = float(horizon_sec)
    sig = float(sigma)
    eta_f = float(eta)
    lam = float(risk_aversion)

    if not math.isfinite(X) or X <= 0.0:
        raise ValueError(f"target_qty must be positive finite, got {target_qty}")
    if N < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if not math.isfinite(T) or T <= 0.0:
        raise ValueError(f"horizon_sec must be positive finite, got {horizon_sec}")
    if not math.isfinite(sig) or sig < 0.0:
        raise ValueError(f"sigma must be non-negative finite, got {sigma}")
    if not math.isfinite(eta_f) or eta_f <= 0.0:
        raise ValueError(f"eta must be positive finite, got {eta}")
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"risk_aversion must be non-negative finite, got {risk_aversion}")

    t_grid = np.linspace(0.0, T, N + 1, dtype=np.float64)
    kappa = math.sqrt((lam * (sig * sig)) / eta_f)
    kT = kappa * T

    if kT < 1e-6:
        x = X * (1.0 - t_grid / T)
    elif kT <= 500.0:
        denom = math.sinh(kT)
        x = X * np.sinh(kappa * (T - t_grid)) / denom
    else:
        # Overflow-safe exact algebraic form for large kappa * T
        rem_t = T - t_grid
        num = np.exp(-kappa * t_grid) * (1.0 - np.exp(-2.0 * kappa * rem_t))
        den = 1.0 - math.exp(-2.0 * kT)
        x = X * (num / den)

    x[0] = X
    x[-1] = 0.0
    # Guarantee exact monotonic non-increasing numerical precision
    x = np.minimum.accumulate(np.clip(x, 0.0, X))
    x[0] = X
    x[-1] = 0.0
    return x


def estimate_causal_volatility(
    events: np.ndarray,
    start_ts_ns: int,
    tick_size: float,
    default_rel_vol_per_sqrt_sec: float = 2e-4,
) -> float:
    """Causally estimate per-sqrt-second price volatility using ONLY ``ts_ns <= start_ts_ns``.

    Args:
        events: Structured ``LOB_EVENT_DTYPE`` array.
        start_ts_ns: Episode start timestamp (strict upper bound; zero look-ahead).
        tick_size: Price tick size (> 0).
        default_rel_vol_per_sqrt_sec: Fallback relative volatility per ``sqrt(sec)``
            when fewer than 5 historical price points exist before ``start_ts_ns``.

    Returns:
        Strictly positive volatility estimate in price units per ``sqrt(sec)``.
    """
    tsize = float(tick_size)
    if len(events) == 0:
        return max(default_rel_vol_per_sqrt_sec * tsize, 1e-8)

    ts_arr = events["ts_ns"]
    # Strictly causal slice: only events with ts_ns <= start_ts_ns
    cutoff = int(np.searchsorted(ts_arr, int(start_ts_ns), side="right"))
    hist = events[:cutoff]

    if len(hist) == 0:
        # Fall back to first event anchor price at episode start (no future series)
        ref_tick = int(events[0]["price_tick"])
        ref_px = max(ref_tick * tsize, tsize)
        return max(default_rel_vol_per_sqrt_sec * ref_px, 1e-8)

    trades_mask = (hist["event_type"] == EVENT_TRADE_MARKET) & (hist["price_tick"] > 0)
    src = hist[trades_mask] if int(np.sum(trades_mask)) >= 5 else hist[hist["price_tick"] > 0]
    if len(src) == 0:
        return max(default_rel_vol_per_sqrt_sec * tsize, 1e-8)

    prices = src["price_tick"].astype(np.float64) * tsize
    ref_px = float(prices[-1])
    fallback_vol = max(default_rel_vol_per_sqrt_sec * ref_px, 1e-8)

    if len(prices) < 5:
        return fallback_vol

    # Bucket into 1-second bars for clean per-sqrt-sec volatility
    sec = src["ts_ns"] // 1_000_000_000
    unique_sec, last_idx = np.unique(sec[::-1], return_index=True)
    # Convert reversed indices back to forward order
    fwd_idx = (len(sec) - 1) - last_idx
    order = np.argsort(unique_sec)
    bar_sec = unique_sec[order]
    bar_px = prices[fwd_idx[order]]

    if len(bar_px) >= 5:
        dp = np.diff(bar_px)
        dt_s = np.maximum(np.diff(bar_sec).astype(np.float64), 1.0)
        norm_dp = dp / np.sqrt(dt_s)
        sigma = float(np.std(norm_dp, ddof=1))
        if math.isfinite(sigma) and sigma > 1e-12:
            return sigma

    # Fallback to event-to-event normalized price differences
    dp_ev = np.diff(prices)
    dt_ev = np.diff(src["ts_ns"]).astype(np.float64) * 1e-9
    pos = dt_ev > 1e-6
    if int(np.sum(pos)) >= 3:
        sigma_ev = float(np.std(dp_ev[pos] / np.sqrt(dt_ev[pos]), ddof=1))
        if math.isfinite(sigma_ev) and sigma_ev > 1e-12:
            return sigma_ev

    return fallback_vol


def _extract_reference_price(
    snap: dict[str, Any],
    tick_size: float,
    fallback_price: float,
) -> float:
    """Extract a valid finite positive price from an observed LOB snapshot."""
    mid = float(snap.get("mid_price", float("nan")))
    if math.isfinite(mid) and mid > 0.0:
        return mid
    bb = int(snap.get("best_bid_tick", -1))
    ba = int(snap.get("best_ask_tick", -1))
    if bb > 0 and ba > 0:
        return 0.5 * (bb + ba) * float(tick_size)
    if bb > 0:
        return float(bb) * float(tick_size)
    if ba > 0:
        return float(ba) * float(tick_size)
    return float(fallback_price)


class BaseExecutor(ABC):
    """Abstract base class for parent-order execution algorithms on ``InteractiveLOBEnv``."""

    algo_name: str = "base"

    def __init__(
        self,
        passive_frac: float = 0.80,
        cross_each_step: bool = True,
    ) -> None:
        pf = float(passive_frac)
        if not (0.0 <= pf <= 1.0):
            raise ValueError(f"passive_frac must be in [0, 1], got {passive_frac}")
        self.passive_frac = pf
        self.cross_each_step = bool(cross_each_step)

    @abstractmethod
    def compute_slice_schedule(
        self,
        events: np.ndarray,
        start_ts_ns: int,
        horizon_ns: int,
        decision_interval_ns: int,
        target_qty: float,
        tick_size: float,
        arrival_price: float,
    ) -> np.ndarray:
        """Compute strictly causal non-negative slice quantities summing to ``target_qty``."""

    def _reset_env_at_start(
        self,
        env: InteractiveLOBEnv,
        events: np.ndarray,
        start_ts_ns: int,
        tick_size: float,
    ) -> tuple[int, float]:
        if len(events) == 0:
            raise ValueError("events array cannot be empty.")
        t0 = int(events[0]["ts_ns"])
        req_start = int(start_ts_ns)
        if req_start > t0:
            start_idx = int(np.searchsorted(events["ts_ns"], req_start, side="right"))
            start_idx = min(start_idx, len(events))
            env.reset(events, start_idx=start_idx)
            if env.current_ts_ns < req_start:
                env.advance_to(req_start)
        else:
            env.reset(events, start_idx=0)
            if req_start > env.current_ts_ns:
                env.advance_to(req_start)

        effective_start = int(env.current_ts_ns)
        first_valid_ticks = events["price_tick"][events["price_tick"] > 0]
        anchor_px = (
            float(first_valid_ticks[0]) * float(tick_size)
            if len(first_valid_ticks) > 0
            else float(tick_size)
        )
        snap = env.get_snapshot()
        arrival_price = _extract_reference_price(snap, tick_size, anchor_px)
        return effective_start, arrival_price

    @staticmethod
    def _filled_qty(env: InteractiveLOBEnv) -> float:
        fills = env.all_fills
        if len(fills) == 0:
            return 0.0
        return float(np.sum(fills["qty"]))

    @staticmethod
    def _cancel_wait_ns(env: InteractiveLOBEnv) -> int:
        # Upper-bound wait guaranteeing cancel / order arrival under latency + jitter
        return int(env.order_latency_ns + 5 * env.latency_jitter_ns + 1)

    def _cancel_and_settle(self, env: InteractiveLOBEnv, max_ts_ns: int) -> None:
        if env.open_orders or env._pending_orders:
            env.cancel_all_open()
            wait_ts = min(int(max_ts_ns), env.current_ts_ns + self._cancel_wait_ns(env))
            if wait_ts >= env.current_ts_ns:
                env.advance_to(wait_ts)

    def execute_episode(
        self,
        env: InteractiveLOBEnv,
        events: np.ndarray,
        start_ts_ns: int,
        horizon_ns: int,
        decision_interval_ns: int,
        side: int,
        target_qty: float,
        tick_size: float,
    ) -> dict[str, Any]:
        """Execute a parent order over ``[start_ts_ns, start_ts_ns + horizon_ns]``.

        Strictly respects ``env.order_latency_ns``, ``env.feed_latency_ns``, and
        ``env.queue_model_id``.
        """
        side_int = int(side)
        if side_int not in (int(SIDE_BID), int(SIDE_ASK)):
            raise ValueError(f"side must be +1 (BUY) or -1 (SELL), got {side}")
        if int(horizon_ns) <= 0:
            raise ValueError(f"horizon_ns must be > 0, got {horizon_ns}")
        if int(decision_interval_ns) <= 0:
            raise ValueError(f"decision_interval_ns must be > 0, got {decision_interval_ns}")
        tgt = float(target_qty)
        if not math.isfinite(tgt) or tgt <= 0.0:
            raise ValueError(f"target_qty must be positive finite, got {target_qty}")

        effective_start, arrival_price = self._reset_env_at_start(
            env, events, int(start_ts_ns), float(tick_size)
        )
        end_ts_ns = effective_start + int(horizon_ns)
        n_steps = max(1, int(math.ceil(int(horizon_ns) / int(decision_interval_ns))))

        slice_schedule = self.compute_slice_schedule(
            events=events,
            start_ts_ns=effective_start,
            horizon_ns=int(horizon_ns),
            decision_interval_ns=int(decision_interval_ns),
            target_qty=tgt,
            tick_size=float(tick_size),
            arrival_price=arrival_price,
        )
        if len(slice_schedule) != n_steps:
            raise ValueError(
                f"Expected slice_schedule of length {n_steps}, got {len(slice_schedule)}"
            )
        cum_targets = np.cumsum(slice_schedule)
        cum_targets[-1] = tgt

        cancel_wait = self._cancel_wait_ns(env)
        last_valid_mid = arrival_price

        for k in range(n_steps):
            step_start = effective_start + k * int(decision_interval_ns)
            step_end = (
                end_ts_ns
                if k == n_steps - 1
                else min(end_ts_ns, effective_start + (k + 1) * int(decision_interval_ns))
            )

            if step_start > env.current_ts_ns:
                env.advance_to(step_start)

            # Cancel any open resting order from prior interval and settle before sizing
            self._cancel_and_settle(env, step_end)

            filled = self._filled_qty(env)
            remaining = max(0.0, tgt - filled)
            if remaining <= QTY_EPS:
                if step_end > env.current_ts_ns:
                    env.advance_to(step_end)
                continue

            is_final = k == n_steps - 1
            work_qty = remaining if is_final else min(remaining, max(0.0, float(cum_targets[k]) - filled))

            snap = env.get_snapshot()
            last_valid_mid = _extract_reference_price(snap, tick_size, last_valid_mid)
            touch_tick = (
                int(snap["best_bid_tick"]) if side_int == int(SIDE_BID) else int(snap["best_ask_tick"])
            )

            if work_qty > QTY_EPS:
                rem_interval = step_end - env.current_ts_ns
                passive_dur = int(self.passive_frac * float(rem_interval))
                can_passive = (
                    touch_tick > 0
                    and passive_dur > cancel_wait
                    and rem_interval > 2 * cancel_wait + 10
                )

                if can_passive:
                    env.submit_order(
                        ORDER_TYPE_LIMIT,
                        np.int8(side_int),
                        touch_tick,
                        work_qty,
                    )
                    passive_end = min(step_end - cancel_wait, env.current_ts_ns + passive_dur)
                    if passive_end > env.current_ts_ns:
                        env.advance_to(passive_end)
                    self._cancel_and_settle(env, step_end)

                filled = self._filled_qty(env)
                remaining = max(0.0, tgt - filled)
                if remaining > QTY_EPS:
                    if is_final:
                        cross_qty = remaining
                    elif self.cross_each_step:
                        cross_qty = min(remaining, max(0.0, float(cum_targets[k]) - filled))
                    else:
                        cross_qty = 0.0

                    if cross_qty > QTY_EPS:
                        env.submit_order(
                            ORDER_TYPE_MARKET,
                            np.int8(side_int),
                            0,
                            cross_qty,
                        )
                        sweep_ts = max(step_end, env.current_ts_ns + cancel_wait)
                        env.advance_to(sweep_ts)
                    elif step_end > env.current_ts_ns:
                        env.advance_to(step_end)
                elif step_end > env.current_ts_ns:
                    env.advance_to(step_end)
            elif step_end > env.current_ts_ns:
                env.advance_to(step_end)

        # Final cleanup: ensure no lingering open/pending orders remain
        if env.open_orders or env._pending_orders:
            env.cancel_all_open()
            env.advance_to(env.current_ts_ns + cancel_wait)

        final_snap = env.get_snapshot()
        terminal_price = _extract_reference_price(final_snap, tick_size, last_valid_mid)
        fills = env.all_fills

        metrics = compute_implementation_shortfall(
            fills=fills,
            target_qty=tgt,
            side=side_int,
            arrival_price=arrival_price,
            tick_size=float(tick_size),
            terminal_price=terminal_price,
        )
        metrics["algo"] = self.algo_name
        metrics["fills"] = fills
        metrics["n_steps"] = n_steps
        metrics["slice_schedule"] = slice_schedule.tolist()
        return metrics


class TWAPExecutor(BaseExecutor):
    """Time-Weighted Average Price (TWAP) executor with equal target slices."""

    algo_name: str = "twap"

    def __init__(
        self,
        passive_frac: float = 0.80,
        cross_each_step: bool = True,
    ) -> None:
        super().__init__(passive_frac=passive_frac, cross_each_step=cross_each_step)

    def compute_slice_schedule(
        self,
        events: np.ndarray,
        start_ts_ns: int,
        horizon_ns: int,
        decision_interval_ns: int,
        target_qty: float,
        tick_size: float,
        arrival_price: float,
    ) -> np.ndarray:
        n_steps = max(1, int(math.ceil(int(horizon_ns) / int(decision_interval_ns))))
        return np.full(n_steps, float(target_qty) / float(n_steps), dtype=np.float64)


class VWAPExecutor(BaseExecutor):
    """Volume-Weighted Average Price (VWAP) executor using a train-fitted intraday curve."""

    algo_name: str = "vwap"

    def __init__(
        self,
        vwap_profile: dict[str, Any] | np.ndarray | list[float] | None = None,
        passive_frac: float = 0.80,
        cross_each_step: bool = True,
    ) -> None:
        super().__init__(passive_frac=passive_frac, cross_each_step=cross_each_step)
        if vwap_profile is None:
            weights = np.full(24, 1.0 / 24.0, dtype=np.float64)
        elif isinstance(vwap_profile, dict):
            weights = np.asarray(vwap_profile["weights"], dtype=np.float64)
        else:
            weights = np.asarray(vwap_profile, dtype=np.float64)

        if weights.ndim != 1 or len(weights) < 1:
            raise ValueError(f"vwap_profile weights must be 1D non-empty, got shape {weights.shape}")
        if np.any(~np.isfinite(weights)) or np.any(weights < 0.0) or float(np.sum(weights)) <= 0.0:
            raise ValueError("vwap_profile weights must be finite, non-negative, and sum > 0.")
        self.weights = weights / float(np.sum(weights))
        self.n_buckets = int(len(self.weights))

    def _eval_profile_density(self, ts_ns: int) -> float:
        """Evaluate smoothly interpolated cyclic intraday volume weight at ``ts_ns``."""
        sec_of_day = (float(ts_ns) * 1e-9) % float(_SEC_PER_DAY)
        pos = (sec_of_day / float(_SEC_PER_DAY)) * float(self.n_buckets)
        # Cyclic linear interpolation between bucket centers
        idx0 = int(math.floor(pos)) % self.n_buckets
        idx1 = (idx0 + 1) % self.n_buckets
        frac = pos - math.floor(pos)
        return float((1.0 - frac) * self.weights[idx0] + frac * self.weights[idx1])

    def compute_slice_schedule(
        self,
        events: np.ndarray,
        start_ts_ns: int,
        horizon_ns: int,
        decision_interval_ns: int,
        target_qty: float,
        tick_size: float,
        arrival_price: float,
    ) -> np.ndarray:
        n_steps = max(1, int(math.ceil(int(horizon_ns) / int(decision_interval_ns))))
        raw_w = np.empty(n_steps, dtype=np.float64)
        for k in range(n_steps):
            t_mid = int(start_ts_ns) + int((k + 0.5) * int(decision_interval_ns))
            raw_w[k] = max(self._eval_profile_density(t_mid), 1e-12)
        raw_w /= float(np.sum(raw_w))
        return raw_w * float(target_qty)


class AlmgrenChrissExecutor(BaseExecutor):
    """Closed-form Almgren-Chriss optimal execution trajectory executor."""

    algo_name: str = "almgren_chriss"

    def __init__(
        self,
        eta: float = 0.0005,
        gamma: float = 0.0001,
        risk_aversion: float = 1e-6,
        sigma: float | None = None,
        passive_frac: float = 0.80,
        cross_each_step: bool = True,
    ) -> None:
        super().__init__(passive_frac=passive_frac, cross_each_step=cross_each_step)
        if float(eta) <= 0.0 or not math.isfinite(float(eta)):
            raise ValueError(f"eta must be positive finite, got {eta}")
        if float(risk_aversion) < 0.0 or not math.isfinite(float(risk_aversion)):
            raise ValueError(f"risk_aversion must be non-negative finite, got {risk_aversion}")
        if sigma is not None and (float(sigma) < 0.0 or not math.isfinite(float(sigma))):
            raise ValueError(f"sigma must be non-negative finite, got {sigma}")
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.risk_aversion = float(risk_aversion)
        self.sigma_override = float(sigma) if sigma is not None else None
        self.last_sigma: float = float("nan")
        self.last_trajectory: np.ndarray = np.empty(0, dtype=np.float64)

    def compute_slice_schedule(
        self,
        events: np.ndarray,
        start_ts_ns: int,
        horizon_ns: int,
        decision_interval_ns: int,
        target_qty: float,
        tick_size: float,
        arrival_price: float,
    ) -> np.ndarray:
        n_steps = max(1, int(math.ceil(int(horizon_ns) / int(decision_interval_ns))))
        horizon_sec = float(horizon_ns) * 1e-9

        if self.sigma_override is not None:
            sigma_eff = self.sigma_override
            eta_eff = self.eta
        else:
            sigma_eff = estimate_causal_volatility(events, start_ts_ns, tick_size)
            # Scale relative eta (from exec.yaml) into price units consistent with sigma_eff
            eta_eff = max(self.eta * float(arrival_price), 1e-12)

        self.last_sigma = float(sigma_eff)
        traj = compute_almgren_chriss_trajectory(
            target_qty=float(target_qty),
            n_steps=n_steps,
            horizon_sec=horizon_sec,
            sigma=sigma_eff,
            eta=eta_eff,
            risk_aversion=self.risk_aversion,
        )
        self.last_trajectory = traj
        slices = np.maximum(-np.diff(traj), 0.0)
        s_sum = float(np.sum(slices))
        if s_sum > 0.0:
            slices = slices * (float(target_qty) / s_sum)
        else:
            slices = np.full(n_steps, float(target_qty) / float(n_steps), dtype=np.float64)
        return slices
