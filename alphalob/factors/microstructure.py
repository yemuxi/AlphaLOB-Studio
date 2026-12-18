"""Causal L2 limit order book and trade microstructure features.

Implements:
- Cont-Kukanov-Stoikov (2014) Level-1 and multi-level Order Flow Imbalance (OFI).
- Easley-López de Prado-O'Hara (2012) Volume-Synchronized Probability of
  Informed Trading (VPIN) from `aggTrades` (`CRYPTO_TRADES_SCHEMA`).
- Multi-level log depth skew and Stoikov size-weighted micro-price.
- Numba-accelerated causal L2 snapshot replay and microstructure feature
  extraction from `LOB_EVENT_DTYPE` event streams.

All features are strictly causal: outputs at timestamp `t` depend solely on
events/trades with timestamps `<= t`.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
import polars as pl

from alphalob.schema import (
    EVENT_LEVEL_SET,
    EVENT_LIMIT_ADD,
    EVENT_LIMIT_CANCEL,
    EVENT_SNAPSHOT_RESET,
    EVENT_TRADE_MARKET,
    LOB_EVENT_DTYPE,
    SIDE_ASK,
    SIDE_BID,
)

__all__ = [
    "compute_ofi",
    "compute_multilevel_ofi",
    "compute_vpin",
    "compute_depth_skew",
    "compute_micro_price",
    "extract_lob_microstructure_features",
]

_QTY_EPS: float = 1e-12
_EV_RESET = np.int8(EVENT_SNAPSHOT_RESET)
_EV_ADD = np.int8(EVENT_LIMIT_ADD)
_EV_CANCEL = np.int8(EVENT_LIMIT_CANCEL)
_EV_TRADE = np.int8(EVENT_TRADE_MARKET)
_EV_SET = np.int8(EVENT_LEVEL_SET)
_SIDE_BID = np.int8(SIDE_BID)
_SIDE_ASK = np.int8(SIDE_ASK)


# ---------------------------------------------------------------------------
# 1. Cont-Kukanov-Stoikov Order Flow Imbalance (Single & Multi-Level)
# ---------------------------------------------------------------------------


def compute_ofi(
    best_bid_px: np.ndarray,
    best_bid_qty: np.ndarray,
    best_ask_px: np.ndarray,
    best_ask_qty: np.ndarray,
) -> np.ndarray:
    """Compute strictly causal Level-1 Order Flow Imbalance (Cont-Kukanov-Stoikov, 2014).

    For `t == 0`, `ofi[0] = 0.0`.
    For `t >= 1`:
        e_b[t] =  q^B_t                if B_t > B_{t-1}
                  q^B_t - q^B_{t-1}    if B_t == B_{t-1}
                 -q^B_{t-1}            if B_t < B_{t-1}
        e_a[t] =  q^A_t                if A_t < A_{t-1}
                  q^A_t - q^A_{t-1}    if A_t == A_{t-1}
                 -q^A_{t-1}            if A_t > A_{t-1}
        ofi[t] = e_b[t] - e_a[t]
    """
    bp = np.asarray(best_bid_px, dtype=np.float64)
    bq = np.asarray(best_bid_qty, dtype=np.float64)
    ap = np.asarray(best_ask_px, dtype=np.float64)
    aq = np.asarray(best_ask_qty, dtype=np.float64)

    if bp.ndim != 1 or not (bp.shape == bq.shape == ap.shape == aq.shape):
        raise ValueError(
            "compute_ofi expects four 1D arrays of identical length, got "
            f"{bp.shape}, {bq.shape}, {ap.shape}, {aq.shape}."
        )

    n = bp.shape[0]
    ofi = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return ofi

    bp_prev, bp_cur = bp[:-1], bp[1:]
    bq_prev, bq_cur = bq[:-1], bq[1:]
    ap_prev, ap_cur = ap[:-1], ap[1:]
    aq_prev, aq_cur = aq[:-1], aq[1:]

    valid = (
        np.isfinite(bp_prev)
        & np.isfinite(bp_cur)
        & np.isfinite(bq_prev)
        & np.isfinite(bq_cur)
        & np.isfinite(ap_prev)
        & np.isfinite(ap_cur)
        & np.isfinite(aq_prev)
        & np.isfinite(aq_cur)
    )

    e_b = np.where(
        bp_cur > bp_prev,
        bq_cur,
        np.where(bp_cur == bp_prev, bq_cur - bq_prev, -bq_prev),
    )
    e_a = np.where(
        ap_cur < ap_prev,
        aq_cur,
        np.where(ap_cur == ap_prev, aq_cur - aq_prev, -aq_prev),
    )
    ofi[1:] = np.where(valid, e_b - e_a, np.nan)
    return ofi


def compute_multilevel_ofi(
    bid_px: np.ndarray,
    bid_qty: np.ndarray,
    ask_px: np.ndarray,
    ask_qty: np.ndarray,
    levels: int = 5,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strictly causal multi-level OFI across top `levels` book depths.

    Parameters
    ----------
    bid_px, bid_qty, ask_px, ask_qty : np.ndarray
        2D arrays of shape `(T, L)` where column `m` is book level `m + 1`.
    levels : int, default 5
        Number of top levels `K = min(L, levels)` to aggregate.
    weights : np.ndarray | None, default None
        Optional 1D level weights of length `K`. Defaults to equal weights (`1.0`).

    Returns
    -------
    np.ndarray
        1D array of shape `(T,)` containing the weighted sum of per-level OFIs.
    """
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}.")
    bp = np.asarray(bid_px, dtype=np.float64)
    bq = np.asarray(bid_qty, dtype=np.float64)
    ap = np.asarray(ask_px, dtype=np.float64)
    aq = np.asarray(ask_qty, dtype=np.float64)

    if bp.ndim != 2 or not (bp.shape == bq.shape == ap.shape == aq.shape):
        raise ValueError(
            "compute_multilevel_ofi expects four 2D arrays of identical shape `(T, L)`, got "
            f"{bp.shape}, {bq.shape}, {ap.shape}, {aq.shape}."
        )

    T, L = bp.shape
    if T == 0 or L == 0:
        return np.zeros(T, dtype=np.float64)

    K = min(L, levels)
    if weights is None:
        w = np.ones(K, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (K,):
            raise ValueError(f"weights must have shape ({K},), got {w.shape}.")

    per_level = np.empty((T, K), dtype=np.float64)
    for m in range(K):
        per_level[:, m] = compute_ofi(bp[:, m], bq[:, m], ap[:, m], aq[:, m]) * w[m]

    any_valid = np.any(np.isfinite(per_level), axis=1)
    total = np.nansum(per_level, axis=1)
    return np.where(any_valid, total, np.nan)


# ---------------------------------------------------------------------------
# 2. Volume-Synchronized Probability of Informed Trading (VPIN)
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def _build_vpin_buckets_njit(
    ts_ms: np.ndarray,
    qty: np.ndarray,
    is_buyer_maker: np.ndarray,
    bucket_volume: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causally partition trades into exact-volume buckets of size `bucket_volume`."""
    n = ts_ms.shape[0]
    total_vol = 0.0
    for i in range(n):
        q = qty[i]
        if q > 0.0 and not math.isnan(q):
            total_vol += q

    max_buckets = int(total_vol // bucket_volume) + 2
    if max_buckets < 1:
        max_buckets = 1

    out_ts = np.empty(max_buckets, dtype=np.int64)
    out_buy = np.empty(max_buckets, dtype=np.float64)
    out_sell = np.empty(max_buckets, dtype=np.float64)

    b_cnt = 0
    cur_buy = 0.0
    cur_sell = 0.0
    cur_vol = 0.0

    for i in range(n):
        rem = qty[i]
        if rem <= 0.0 or math.isnan(rem):
            continue
        ts_i = ts_ms[i]
        is_sell = is_buyer_maker[i]  # buyer is maker -> seller initiated

        while rem > _QTY_EPS:
            space = bucket_volume - cur_vol
            if rem + _QTY_EPS >= space:
                take = space
                if is_sell:
                    cur_sell += take
                else:
                    cur_buy += take

                if b_cnt >= out_ts.shape[0]:
                    new_cap = out_ts.shape[0] * 2
                    n_ts = np.empty(new_cap, dtype=np.int64)
                    n_buy = np.empty(new_cap, dtype=np.float64)
                    n_sell = np.empty(new_cap, dtype=np.float64)
                    for k in range(b_cnt):
                        n_ts[k] = out_ts[k]
                        n_buy[k] = out_buy[k]
                        n_sell[k] = out_sell[k]
                    out_ts = n_ts
                    out_buy = n_buy
                    out_sell = n_sell

                out_ts[b_cnt] = ts_i
                out_buy[b_cnt] = cur_buy
                out_sell[b_cnt] = cur_sell
                b_cnt += 1

                rem -= take
                cur_buy = 0.0
                cur_sell = 0.0
                cur_vol = 0.0
            else:
                if is_sell:
                    cur_sell += rem
                else:
                    cur_buy += rem
                cur_vol += rem
                rem = 0.0

    return out_ts[:b_cnt], out_buy[:b_cnt], out_sell[:b_cnt]


def compute_vpin(
    trades_df: pl.DataFrame,
    bucket_volume: float = 50.0,
    window: int = 50,
) -> pl.DataFrame:
    """Compute strictly causal Volume-Synchronized Probability of Informed Trading (VPIN).

    Parameters
    ----------
    trades_df : pl.DataFrame
        Trade tape adhering to `CRYPTO_TRADES_SCHEMA` (`ts_ms`, `price`, `qty`, `is_buyer_maker`).
        `is_buyer_maker == True` indicates seller-initiated volume; `False` indicates
        buyer-initiated volume.
    bucket_volume : float, default 50.0
        Fixed volume `V` per volume-clock bucket.
    window : int, default 50
        Rolling number of completed buckets `n` over which
        `VPIN_b = sum_{i = b - n + 1}^{b} |V^B_i - V^S_i| / (n * V)` is evaluated.

    Returns
    -------
    pl.DataFrame
        Columns: `bucket_id` (Int64), `ts_ms` (Int64), `buy_vol` (Float64),
        `sell_vol` (Float64), `total_vol` (Float64), `vpin` (Float64 in `[0, 1]`,
        `null` for the first `window - 1` warm-up buckets).
    """
    if bucket_volume <= 0.0:
        raise ValueError(f"bucket_volume must be positive, got {bucket_volume}.")
    if not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be a positive integer, got {window!r}.")

    required = ["ts_ms", "qty", "is_buyer_maker"]
    missing = [c for c in required if c not in trades_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for compute_vpin: {missing}")

    empty_schema: dict[str, pl.DataType] = {
        "bucket_id": pl.Int64,
        "ts_ms": pl.Int64,
        "buy_vol": pl.Float64,
        "sell_vol": pl.Float64,
        "total_vol": pl.Float64,
        "vpin": pl.Float64,
    }
    if trades_df.height == 0:
        return pl.DataFrame(schema=empty_schema)

    ordered = trades_df.sort("ts_ms")
    ts_arr = ordered["ts_ms"].cast(pl.Int64).to_numpy()
    qty_arr = ordered["qty"].cast(pl.Float64).to_numpy()
    maker_arr = ordered["is_buyer_maker"].cast(pl.Boolean).to_numpy()

    b_ts, b_buy, b_sell = _build_vpin_buckets_njit(ts_arr, qty_arr, maker_arr, float(bucket_volume))
    n_buckets = b_ts.shape[0]
    if n_buckets == 0:
        return pl.DataFrame(schema=empty_schema)

    abs_imb = np.abs(b_buy - b_sell)
    vpin = np.full(n_buckets, np.nan, dtype=np.float64)
    if n_buckets >= window:
        csum = np.concatenate(([0.0], np.cumsum(abs_imb)))
        rolling_imb = csum[window:] - csum[:-window]
        vpin[window - 1 :] = np.clip(rolling_imb / (float(window) * float(bucket_volume)), 0.0, 1.0)

    df = pl.DataFrame(
        {
            "bucket_id": np.arange(n_buckets, dtype=np.int64),
            "ts_ms": b_ts,
            "buy_vol": b_buy,
            "sell_vol": b_sell,
            "total_vol": b_buy + b_sell,
            "vpin": vpin,
        }
    )
    return df.with_columns(
        pl.when(pl.col("vpin").is_finite()).then(pl.col("vpin")).otherwise(None).alias("vpin")
    )


# ---------------------------------------------------------------------------
# 3. Depth Skew & Size-Weighted Micro-Price
# ---------------------------------------------------------------------------


def compute_depth_skew(
    bid_depths: np.ndarray,
    ask_depths: np.ndarray,
    levels: int = 10,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute log depth skew `log(sum(bid_depths[:levels]) + eps) - log(sum(ask_depths[:levels]) + eps)`.

    Accepts 1D `(L,)` or 2D `(T, L)` arrays of non-negative depth quantities.
    """
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    b = np.asarray(bid_depths, dtype=np.float64)
    a = np.asarray(ask_depths, dtype=np.float64)
    if b.shape != a.shape or b.ndim not in (1, 2):
        raise ValueError(f"Expected matching 1D or 2D depth arrays, got {b.shape} and {a.shape}.")

    K = min(b.shape[-1], levels)
    b_sub = np.clip(np.nan_to_num(b[..., :K], nan=0.0), 0.0, None)
    a_sub = np.clip(np.nan_to_num(a[..., :K], nan=0.0), 0.0, None)

    b_sum = np.sum(b_sub, axis=-1)
    a_sum = np.sum(a_sub, axis=-1)
    return np.log(b_sum + eps) - np.log(a_sum + eps)


def compute_micro_price(
    best_bid_px: np.ndarray,
    best_bid_qty: np.ndarray,
    best_ask_px: np.ndarray,
    best_ask_qty: np.ndarray,
) -> np.ndarray:
    """Compute Stoikov size-weighted micro-price.

    `micro_price = (best_bid_px * best_ask_qty + best_ask_px * best_bid_qty) / (best_bid_qty + best_ask_qty)`

    Falls back to simple mid-price when total top-of-book quantity is zero.
    """
    bp = np.asarray(best_bid_px, dtype=np.float64)
    bq = np.asarray(best_bid_qty, dtype=np.float64)
    ap = np.asarray(best_ask_px, dtype=np.float64)
    aq = np.asarray(best_ask_qty, dtype=np.float64)

    if not (bp.shape == bq.shape == ap.shape == aq.shape):
        raise ValueError(
            "compute_micro_price expects matching array shapes, got "
            f"{bp.shape}, {bq.shape}, {ap.shape}, {aq.shape}."
        )

    mid = 0.5 * (bp + ap)
    total_q = bq + aq
    valid_q = np.isfinite(total_q) & (total_q > _QTY_EPS) & (bq >= 0.0) & (aq >= 0.0)
    safe_q = np.where(valid_q, total_q, 1.0)
    micro = (bp * aq + ap * bq) / safe_q
    return np.where(valid_q, micro, mid)


# ---------------------------------------------------------------------------
# 4. Causal L2 Event Stream Replay & Microstructure Feature Extraction
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def _replay_and_sample_lob_njit(
    ts_ns: np.ndarray,
    event_type: np.ndarray,
    side: np.ndarray,
    price_tick: np.ndarray,
    qty: np.ndarray,
    base_tick: np.int64,
    n_ticks: np.int64,
    tick_size: float,
    sample_interval_ns: np.int64,
    n_levels: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causally replay L2 events and sample top-`n_levels` snapshots on a uniform grid."""
    n_events = ts_ns.shape[0]
    t0 = ts_ns[0]
    t_end = ts_ns[n_events - 1]
    n_samples = int((t_end - t0) // sample_interval_ns) + 1

    out_ts = np.empty(n_samples, dtype=np.int64)
    bid_px = np.full((n_samples, n_levels), np.nan, dtype=np.float64)
    bid_qty = np.zeros((n_samples, n_levels), dtype=np.float64)
    ask_px = np.full((n_samples, n_levels), np.nan, dtype=np.float64)
    ask_qty = np.zeros((n_samples, n_levels), dtype=np.float64)
    trade_imb = np.zeros(n_samples, dtype=np.float64)

    bid_depth = np.zeros(n_ticks, dtype=np.float64)
    ask_depth = np.zeros(n_ticks, dtype=np.float64)
    best_bid_idx = np.int64(-1)
    best_ask_idx = np.int64(n_ticks)

    e_idx = 0
    for s_idx in range(n_samples):
        sample_ts = t0 + np.int64(s_idx) * sample_interval_ns
        out_ts[s_idx] = sample_ts

        buy_vol = 0.0
        sell_vol = 0.0

        while e_idx < n_events and ts_ns[e_idx] <= sample_ts:
            et = event_type[e_idx]
            sd = side[e_idx]
            pt = price_tick[e_idx]
            q = qty[e_idx]
            idx = pt - base_tick

            if et == _EV_RESET:
                for k in range(n_ticks):
                    bid_depth[k] = 0.0
                    ask_depth[k] = 0.0
                best_bid_idx = np.int64(-1)
                best_ask_idx = np.int64(n_ticks)
                if q > _QTY_EPS and 0 <= idx < n_ticks:
                    if sd == _SIDE_BID:
                        bid_depth[idx] = q
                        best_bid_idx = idx
                    elif sd == _SIDE_ASK:
                        ask_depth[idx] = q
                        best_ask_idx = idx
            elif et == _EV_ADD:
                if q > _QTY_EPS and 0 <= idx < n_ticks:
                    if sd == _SIDE_BID:
                        bid_depth[idx] += q
                        if idx > best_bid_idx:
                            best_bid_idx = idx
                    elif sd == _SIDE_ASK:
                        ask_depth[idx] += q
                        if idx < best_ask_idx:
                            best_ask_idx = idx
            elif et == _EV_CANCEL:
                if q > _QTY_EPS and 0 <= idx < n_ticks:
                    if sd == _SIDE_BID:
                        new_q = bid_depth[idx] - q
                        if new_q <= _QTY_EPS:
                            new_q = 0.0
                        bid_depth[idx] = new_q
                        if new_q == 0.0 and idx == best_bid_idx:
                            while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                best_bid_idx -= 1
                    elif sd == _SIDE_ASK:
                        new_q = ask_depth[idx] - q
                        if new_q <= _QTY_EPS:
                            new_q = 0.0
                        ask_depth[idx] = new_q
                        if new_q == 0.0 and idx == best_ask_idx:
                            while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                best_ask_idx += 1
            elif et == _EV_SET:
                if 0 <= idx < n_ticks:
                    new_q = q if q > _QTY_EPS else 0.0
                    if sd == _SIDE_BID:
                        bid_depth[idx] = new_q
                        if new_q > 0.0:
                            if idx > best_bid_idx:
                                best_bid_idx = idx
                        elif idx == best_bid_idx:
                            while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                best_bid_idx -= 1
                    elif sd == _SIDE_ASK:
                        ask_depth[idx] = new_q
                        if new_q > 0.0:
                            if idx < best_ask_idx:
                                best_ask_idx = idx
                        elif idx == best_ask_idx:
                            while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                best_ask_idx += 1
            elif et == _EV_TRADE:
                if q > _QTY_EPS:
                    rem = q
                    if sd == _SIDE_ASK:
                        sell_vol += q
                        k = best_bid_idx
                        while k >= 0 and rem > _QTY_EPS:
                            if bid_depth[k] > 0.0:
                                take = bid_depth[k] if bid_depth[k] <= rem else rem
                                bid_depth[k] -= take
                                if bid_depth[k] <= _QTY_EPS:
                                    bid_depth[k] = 0.0
                                rem -= take
                            k -= 1
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1
                    elif sd == _SIDE_BID:
                        buy_vol += q
                        k = best_ask_idx
                        while k < n_ticks and rem > _QTY_EPS:
                            if ask_depth[k] > 0.0:
                                take = ask_depth[k] if ask_depth[k] <= rem else rem
                                ask_depth[k] -= take
                                if ask_depth[k] <= _QTY_EPS:
                                    ask_depth[k] = 0.0
                                rem -= take
                            k += 1
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1

            e_idx += 1

        # Extract top `n_levels` non-zero bid levels (descending from best_bid_idx)
        lvl = 0
        k = best_bid_idx
        while k >= 0 and lvl < n_levels:
            d = bid_depth[k]
            if d > 0.0:
                bid_px[s_idx, lvl] = float(base_tick + k) * tick_size
                bid_qty[s_idx, lvl] = d
                lvl += 1
            k -= 1

        # Extract top `n_levels` non-zero ask levels (ascending from best_ask_idx)
        lvl = 0
        k = best_ask_idx
        while k < n_ticks and lvl < n_levels:
            d = ask_depth[k]
            if d > 0.0:
                ask_px[s_idx, lvl] = float(base_tick + k) * tick_size
                ask_qty[s_idx, lvl] = d
                lvl += 1
            k += 1

        tot_tr = buy_vol + sell_vol
        if tot_tr > _QTY_EPS:
            trade_imb[s_idx] = (buy_vol - sell_vol) / tot_tr
        else:
            trade_imb[s_idx] = 0.0

    return out_ts, bid_px, bid_qty, ask_px, ask_qty, trade_imb


def extract_lob_microstructure_features(
    events: np.ndarray,
    tick_size: float = 0.1,
    sample_interval_ms: int = 1000,
    n_levels: int = 10,
) -> pl.DataFrame:
    """Causally sample L2 snapshots from `LOB_EVENT_DTYPE` events and compute microstructure features.

    Parameters
    ----------
    events : np.ndarray
        Chronologically ordered structured array adhering to `LOB_EVENT_DTYPE`.
    tick_size : float, default 0.1
        Price increment per integer tick (`price = price_tick * tick_size`).
    sample_interval_ms : int, default 1000
        Uniform causal snapshot sampling cadence in milliseconds.
    n_levels : int, default 10
        Number of book levels tracked per side (must be >= 1).

    Returns
    -------
    pl.DataFrame
        Columns: `ts_ns`, `mid_price`, `spread_bps`, `micro_price`,
        `ofi_1`, `ofi_5`, `depth_skew_10`, `trade_imbalance`.
    """
    if tick_size <= 0.0:
        raise ValueError(f"tick_size must be positive, got {tick_size}.")
    if sample_interval_ms <= 0:
        raise ValueError(f"sample_interval_ms must be positive, got {sample_interval_ms}.")
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}.")

    empty_schema: dict[str, pl.DataType] = {
        "ts_ns": pl.Int64,
        "mid_price": pl.Float64,
        "spread_bps": pl.Float64,
        "micro_price": pl.Float64,
        "ofi_1": pl.Float64,
        "ofi_5": pl.Float64,
        "depth_skew_10": pl.Float64,
        "trade_imbalance": pl.Float64,
    }
    ev = np.asarray(events, dtype=LOB_EVENT_DTYPE)
    if ev.shape[0] == 0:
        return pl.DataFrame(schema=empty_schema)

    ts_ns = np.ascontiguousarray(ev["ts_ns"], dtype=np.int64)
    etype = np.ascontiguousarray(ev["event_type"], dtype=np.int8)
    side = np.ascontiguousarray(ev["side"], dtype=np.int8)
    ptick = np.ascontiguousarray(ev["price_tick"], dtype=np.int64)
    qty = np.ascontiguousarray(ev["qty"], dtype=np.float64)

    min_tick = int(ptick.min())
    max_tick = int(ptick.max())
    pad = 16
    base_tick = np.int64(min_tick - pad)
    n_ticks = np.int64((max_tick - min_tick) + 2 * pad + 1)
    sample_interval_ns = np.int64(int(sample_interval_ms) * 1_000_000)

    out_ts, bid_px, bid_qty, ask_px, ask_qty, trade_imb = _replay_and_sample_lob_njit(
        ts_ns,
        etype,
        side,
        ptick,
        qty,
        base_tick,
        n_ticks,
        float(tick_size),
        sample_interval_ns,
        int(n_levels),
    )

    bb_px = bid_px[:, 0]
    bb_qty = bid_qty[:, 0]
    ba_px = ask_px[:, 0]
    ba_qty = ask_qty[:, 0]

    mid_price = 0.5 * (bb_px + ba_px)
    valid_mid = np.isfinite(mid_price) & (mid_price > _QTY_EPS)
    safe_mid = np.where(valid_mid, mid_price, 1.0)
    spread_bps = np.where(valid_mid, (ba_px - bb_px) / safe_mid * 1e4, np.nan)

    micro_price = compute_micro_price(bb_px, bb_qty, ba_px, ba_qty)
    ofi_1 = compute_ofi(bb_px, bb_qty, ba_px, ba_qty)
    ofi_5 = compute_multilevel_ofi(bid_px, bid_qty, ask_px, ask_qty, levels=min(5, n_levels))
    depth_skew_10 = compute_depth_skew(bid_qty, ask_qty, levels=min(10, n_levels))

    df = pl.DataFrame(
        {
            "ts_ns": out_ts,
            "mid_price": mid_price,
            "spread_bps": spread_bps,
            "micro_price": micro_price,
            "ofi_1": ofi_1,
            "ofi_5": ofi_5,
            "depth_skew_10": depth_skew_10,
            "trade_imbalance": trade_imb,
        }
    )

    float_cols = [
        "mid_price",
        "spread_bps",
        "micro_price",
        "ofi_1",
        "ofi_5",
        "depth_skew_10",
        "trade_imbalance",
    ]
    return df.with_columns(
        [
            pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).cast(pl.Float64).alias(c)
            for c in float_cols
        ]
    )
