"""High-performance event-driven L2 LOB matching engine (Numba @njit + Python parity).

Architecture & Book Accounting Convention
-----------------------------------------
- The exchange order book is represented by flat ``np.float64`` depth arrays
  ``bid_depth[n_ticks]`` and ``ask_depth[n_ticks]`` indexed by
  ``idx = price_tick - base_tick`` (zero Python dicts inside ``@njit``), with
  dynamically tracked ``best_bid_idx`` and ``best_ask_idx``.
- ``bid_depth`` and ``ask_depth`` track **market liquidity** (maintained by
  market events and reduced by our own aggressive taker fills).
- Passive resting strategy limit orders are tracked separately in flat
  pre-allocated active-order arrays (FIFO arrival order), initialized with
  ``ahead_qty = current_market_depth`` at the resting price tick (tail of queue).
  Tracking strategy resting orders separately from market depth ensures that
  ``EVENT_LEVEL_SET`` and ``EVENT_LIMIT_CANCEL`` market feed messages never
  corrupt our simulated strategy order size, while trade matching preserves
  exact FIFO volume conservation across both market depth and multiple resting
  strategy orders at the same price level.
- Per-tick strategy order counters (``bid_strat_cnt``, ``ask_strat_cnt``) and
  side totals (``n_live_bid``, ``n_live_ask``) allow O(1) skipping of queue
  scans on ticks/sides with no resting strategy orders.
- Both ``run_matching_numba`` (``@njit(cache=True)``) and ``run_matching_python``
  (pure Python reference loop) implement bit-exact identical matching semantics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from alphalob.engine.queue_models import (
    queue_model_name_to_id,
    update_queue_pos_njit,
    update_queue_pos_py,
)
from alphalob.schema import (
    EVENT_LEVEL_SET,
    EVENT_LIMIT_ADD,
    EVENT_LIMIT_CANCEL,
    EVENT_SNAPSHOT_RESET,
    EVENT_TRADE_MARKET,
    FILL_RECORD_DTYPE,
    LOB_EVENT_DTYPE,
    ORDER_STATUS_ACTIVE,
    ORDER_STATUS_CANCELLED,
    ORDER_STATUS_FILLED,
    ORDER_STATUS_NEW,
    ORDER_STATUS_PARTIAL,
    ORDER_STATUS_REJECTED,
    ORDER_TYPE_CANCEL,
    ORDER_TYPE_LIMIT,
    ORDER_TYPE_MARKET,
    QUEUE_MODEL_PROB_POWER,
    SIDE_ASK,
    SIDE_BID,
)

__all__ = [
    "STRAT_ORDER_DTYPE",
    "QTY_EPS",
    "run_matching_numba",
    "run_matching_python",
    "InteractiveLOBEnv",
]

QTY_EPS: float = 1e-12
_MAX_TICK_SPAN: int = 2_000_000

STRAT_ORDER_DTYPE = np.dtype(
    [
        ("order_id", np.int64),
        ("submit_ts_ns", np.int64),
        ("order_type", np.int8),
        ("side", np.int8),
        ("price_tick", np.int64),
        ("qty", np.float64),
        ("target_order_id", np.int64),
    ]
)

# Integer literal constants for Numba kernels (matching frozen schema.py values)
_EV_RESET = np.int8(EVENT_SNAPSHOT_RESET)
_EV_ADD = np.int8(EVENT_LIMIT_ADD)
_EV_CANCEL = np.int8(EVENT_LIMIT_CANCEL)
_EV_TRADE = np.int8(EVENT_TRADE_MARKET)
_EV_SET = np.int8(EVENT_LEVEL_SET)

_SIDE_BID = np.int8(SIDE_BID)
_SIDE_ASK = np.int8(SIDE_ASK)

_OT_LIMIT = np.int8(ORDER_TYPE_LIMIT)
_OT_MARKET = np.int8(ORDER_TYPE_MARKET)
_OT_CANCEL = np.int8(ORDER_TYPE_CANCEL)

_ST_NEW = np.int8(ORDER_STATUS_NEW)
_ST_ACTIVE = np.int8(ORDER_STATUS_ACTIVE)
_ST_PARTIAL = np.int8(ORDER_STATUS_PARTIAL)
_ST_FILLED = np.int8(ORDER_STATUS_FILLED)
_ST_CANCELLED = np.int8(ORDER_STATUS_CANCELLED)
_ST_REJECTED = np.int8(ORDER_STATUS_REJECTED)


# ---------------------------------------------------------------------------
# Shared Helpers (Input Normalization & Fast Tick Bounds)
# ---------------------------------------------------------------------------


def _resolve_queue_model_id(queue_model_id: int | np.int8 | str) -> np.int8:
    if isinstance(queue_model_id, str):
        return queue_model_name_to_id(queue_model_id)
    val = int(queue_model_id)
    if val not in (0, 1, 2):
        raise ValueError(f"Invalid queue_model_id: {queue_model_id}. Expected 0, 1, or 2.")
    return np.int8(val)


def _normalize_latency_array(
    latency_ns: int | np.integer | np.ndarray,
    n: int,
    name: str,
) -> np.ndarray:
    if np.ndim(latency_ns) == 0:
        val = int(latency_ns)
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
        return np.full(n, val, dtype=np.int64)
    arr = np.asarray(latency_ns, dtype=np.int64)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"{name} array must have shape ({n},), got {arr.shape}")
    if len(arr) > 0 and int(arr.min()) < 0:
        raise ValueError(f"{name} values must all be >= 0")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _validate_feed_latency(feed_latency_ns: int | np.integer | np.ndarray) -> None:
    if np.ndim(feed_latency_ns) == 0:
        if int(feed_latency_ns) < 0:
            raise ValueError(f"feed_latency_ns must be >= 0, got {feed_latency_ns}")
        return
    arr = np.asarray(feed_latency_ns, dtype=np.int64)
    if len(arr) > 0 and int(arr.min()) < 0:
        raise ValueError("feed_latency_ns values must all be >= 0")


@njit(cache=True)
def _scan_event_tick_bounds_njit(events: np.ndarray) -> tuple[np.int8, np.int64, np.int64]:
    found = np.int8(0)
    mn = np.int64(0)
    mx = np.int64(0)
    for i in range(len(events)):
        et = events[i]["event_type"]
        pt = events[i]["price_tick"]
        q = events[i]["qty"]
        if et == _EV_RESET and q <= 0.0 and pt == 0:
            continue
        if found == 0:
            mn = pt
            mx = pt
            found = np.int8(1)
        else:
            if pt < mn:
                mn = pt
            if pt > mx:
                mx = pt
    return found, mn, mx


def _compute_tick_bounds(
    events: np.ndarray,
    strat_orders: np.ndarray | None = None,
    pad: int = 64,
    use_njit: bool = True,
) -> tuple[int, int]:
    """Compute (base_tick, n_ticks) covering valid market and limit order ticks."""
    ev_found = False
    ev_min = 0
    ev_max = 0
    if len(events) > 0:
        if use_njit:
            f_flag, f_mn, f_mx = _scan_event_tick_bounds_njit(events)
            ev_found = bool(f_flag)
            ev_min = int(f_mn)
            ev_max = int(f_mx)
        else:
            mask = ~(
                (events["event_type"] == EVENT_SNAPSHOT_RESET)
                & (events["qty"] <= 0.0)
                & (events["price_tick"] == 0)
            )
            ev_ticks = events["price_tick"][mask]
            if len(ev_ticks) > 0:
                ev_found = True
                ev_min = int(ev_ticks.min())
                ev_max = int(ev_ticks.max())

    lim_found = False
    lim_min = 0
    lim_max = 0
    if strat_orders is not None and len(strat_orders) > 0:
        lmask = (strat_orders["order_type"] == ORDER_TYPE_LIMIT) & (strat_orders["qty"] > 0.0)
        lim_ticks = strat_orders["price_tick"][lmask]
        if len(lim_ticks) > 0:
            lim_found = True
            lim_min = int(lim_ticks.min())
            lim_max = int(lim_ticks.max())

    if not ev_found and not lim_found:
        return 0, 1

    min_t = ev_min if ev_found else lim_min
    max_t = ev_max if ev_found else lim_max

    if lim_found:
        cand_min = min(min_t, lim_min)
        cand_max = max(max_t, lim_max)
        if cand_max - cand_min <= _MAX_TICK_SPAN:
            min_t = cand_min
            max_t = cand_max

    if max_t - min_t > _MAX_TICK_SPAN:
        mid_t = (ev_min + ev_max) // 2 if ev_found else min_t
        half = _MAX_TICK_SPAN // 2
        min_t = mid_t - half
        max_t = mid_t + half

    base_tick = min_t - pad
    n_ticks = (max_t - min_t) + 2 * pad + 1
    return base_tick, max(1, n_ticks)


def _pack_fills(
    fill_ts: np.ndarray,
    fill_oid: np.ndarray,
    fill_side: np.ndarray,
    fill_price: np.ndarray,
    fill_qty: np.ndarray,
    fill_maker: np.ndarray,
    n_fills: int,
) -> np.ndarray:
    fills = np.empty(n_fills, dtype=FILL_RECORD_DTYPE)
    if n_fills > 0:
        fills["ts_ns"] = fill_ts[:n_fills]
        fills["order_id"] = fill_oid[:n_fills]
        fills["side"] = fill_side[:n_fills]
        fills["price_tick"] = fill_price[:n_fills]
        fills["qty"] = fill_qty[:n_fills]
        fills["is_maker"] = fill_maker[:n_fills]
    return fills


# ---------------------------------------------------------------------------
# Numba @njit(cache=True) Core Kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def _grow_fill_buffers_njit(
    fill_ts: np.ndarray,
    fill_oid: np.ndarray,
    fill_side: np.ndarray,
    fill_price: np.ndarray,
    fill_qty: np.ndarray,
    fill_maker: np.ndarray,
    n_fills: int,
    min_extra: int,
):
    new_cap = len(fill_ts) * 2
    needed = n_fills + min_extra
    if new_cap < needed:
        new_cap = needed * 2
    if new_cap < 16:
        new_cap = 16
    n_ts = np.empty(new_cap, dtype=np.int64)
    n_oid = np.empty(new_cap, dtype=np.int64)
    n_side = np.empty(new_cap, dtype=np.int8)
    n_price = np.empty(new_cap, dtype=np.int64)
    n_qty = np.empty(new_cap, dtype=np.float64)
    n_maker = np.empty(new_cap, dtype=np.int8)
    for i in range(n_fills):
        n_ts[i] = fill_ts[i]
        n_oid[i] = fill_oid[i]
        n_side[i] = fill_side[i]
        n_price[i] = fill_price[i]
        n_qty[i] = fill_qty[i]
        n_maker[i] = fill_maker[i]
    return n_ts, n_oid, n_side, n_price, n_qty, n_maker


@njit(cache=True)
def _compact_live_slots_njit(
    live_slots: np.ndarray,
    n_live: int,
    act_alive: np.ndarray,
) -> int:
    write_pos = 0
    for i in range(n_live):
        slot = live_slots[i]
        if act_alive[slot] == 1:
            live_slots[write_pos] = slot
            write_pos += 1
    return write_pos


@njit(cache=True)
def _advance_book_only_njit(
    events: np.ndarray,
    start_e_idx: np.int64,
    end_e_idx: np.int64,
    target_ts_ns: np.int64,
    use_ts_limit: np.int8,
    bid_depth: np.ndarray,
    ask_depth: np.ndarray,
    base_tick: np.int64,
    n_ticks: np.int64,
    best_bid_idx: np.int64,
    best_ask_idx: np.int64,
) -> tuple[np.int64, np.int64, np.int64]:
    """Fast-forward a market-only book (used for warm-up and delayed feed book)."""
    e_idx = start_e_idx
    while e_idx < end_e_idx:
        ev = events[e_idx]
        if use_ts_limit == 1 and ev["ts_ns"] > target_ts_ns:
            break
        etype = ev["event_type"]
        side = ev["side"]
        ptick = ev["price_tick"]
        qty = ev["qty"]
        idx = ptick - base_tick

        if etype == _EV_RESET:
            for k in range(n_ticks):
                bid_depth[k] = 0.0
                ask_depth[k] = 0.0
            best_bid_idx = -1
            best_ask_idx = n_ticks
            if qty > QTY_EPS and 0 <= idx < n_ticks:
                if side == _SIDE_BID:
                    bid_depth[idx] = qty
                    best_bid_idx = idx
                elif side == _SIDE_ASK:
                    ask_depth[idx] = qty
                    best_ask_idx = idx
        elif etype == _EV_ADD:
            if qty > QTY_EPS and 0 <= idx < n_ticks:
                if side == _SIDE_BID:
                    bid_depth[idx] += qty
                    if idx > best_bid_idx:
                        best_bid_idx = idx
                elif side == _SIDE_ASK:
                    ask_depth[idx] += qty
                    if idx < best_ask_idx:
                        best_ask_idx = idx
        elif etype == _EV_CANCEL:
            if qty > QTY_EPS and 0 <= idx < n_ticks:
                if side == _SIDE_BID:
                    new_q = bid_depth[idx] - qty
                    if new_q <= QTY_EPS:
                        new_q = 0.0
                    bid_depth[idx] = new_q
                    if new_q == 0.0 and idx == best_bid_idx:
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1
                elif side == _SIDE_ASK:
                    new_q = ask_depth[idx] - qty
                    if new_q <= QTY_EPS:
                        new_q = 0.0
                    ask_depth[idx] = new_q
                    if new_q == 0.0 and idx == best_ask_idx:
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1
        elif etype == _EV_SET:
            if 0 <= idx < n_ticks:
                new_q = qty if qty > QTY_EPS else 0.0
                if side == _SIDE_BID:
                    bid_depth[idx] = new_q
                    if new_q > 0.0:
                        if idx > best_bid_idx:
                            best_bid_idx = idx
                    elif idx == best_bid_idx:
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1
                elif side == _SIDE_ASK:
                    ask_depth[idx] = new_q
                    if new_q > 0.0:
                        if idx < best_ask_idx:
                            best_ask_idx = idx
                    elif idx == best_ask_idx:
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1
        elif etype == _EV_TRADE:
            if qty > QTY_EPS:
                rem_vol = qty
                if side == _SIDE_ASK:
                    stop_idx = idx if idx >= 0 else 0
                    k = best_bid_idx
                    while k >= stop_idx and k >= 0 and rem_vol > QTY_EPS:
                        if k < n_ticks and bid_depth[k] > 0.0:
                            take = bid_depth[k] if bid_depth[k] <= rem_vol else rem_vol
                            bid_depth[k] -= take
                            if bid_depth[k] <= QTY_EPS:
                                bid_depth[k] = 0.0
                            rem_vol -= take
                        k -= 1
                    while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                        best_bid_idx -= 1
                elif side == _SIDE_BID:
                    stop_idx = idx if idx < n_ticks else n_ticks - 1
                    k = best_ask_idx
                    while k <= stop_idx and k < n_ticks and rem_vol > QTY_EPS:
                        if k >= 0 and ask_depth[k] > 0.0:
                            take = ask_depth[k] if ask_depth[k] <= rem_vol else rem_vol
                            ask_depth[k] -= take
                            if ask_depth[k] <= QTY_EPS:
                                ask_depth[k] = 0.0
                            rem_vol -= take
                        k += 1
                    while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                        best_ask_idx += 1

        e_idx += 1

    return e_idx, best_bid_idx, best_ask_idx


@njit(cache=True)
def _match_trade_orders_bid_njit(
    ts: np.int64,
    ptick: np.int64,
    vol_at_trade_tick: float,
    base_tick: np.int64,
    n_ticks: np.int64,
    bid_strat_cnt: np.ndarray,
    act_orig_idx: np.ndarray,
    act_order_id: np.ndarray,
    act_side: np.ndarray,
    act_price_tick: np.ndarray,
    act_rem_qty: np.ndarray,
    act_ahead_qty: np.ndarray,
    act_alive: np.ndarray,
    live_slots: np.ndarray,
    n_live: np.int64,
    n_live_bid: np.int64,
    order_status: np.ndarray,
    fill_ts: np.ndarray,
    fill_oid: np.ndarray,
    fill_side: np.ndarray,
    fill_price: np.ndarray,
    fill_qty: np.ndarray,
    fill_maker: np.ndarray,
    n_fills: np.int64,
):
    cum_strat_filled = 0.0
    any_dead = 0
    for li in range(n_live):
        slot = live_slots[li]
        if act_side[slot] != _SIDE_BID:
            continue
        optick = act_price_tick[slot]
        if optick > ptick:
            fqty = act_rem_qty[slot]
            if fqty > QTY_EPS:
                fill_ts[n_fills] = ts
                fill_oid[n_fills] = act_order_id[slot]
                fill_side[n_fills] = _SIDE_BID
                fill_price[n_fills] = optick
                fill_qty[n_fills] = fqty
                fill_maker[n_fills] = np.int8(1)
                n_fills += 1
            act_rem_qty[slot] = 0.0
            act_ahead_qty[slot] = 0.0
            act_alive[slot] = np.int8(0)
            order_status[act_orig_idx[slot]] = _ST_FILLED
            n_live_bid -= 1
            oidx = optick - base_tick
            if 0 <= oidx < n_ticks:
                bid_strat_cnt[oidx] -= 1
            any_dead = 1
        elif optick == ptick and vol_at_trade_tick > QTY_EPS:
            avail = vol_at_trade_tick - cum_strat_filled
            if avail <= QTY_EPS:
                continue
            ahead = act_ahead_qty[slot]
            if avail <= ahead:
                act_ahead_qty[slot] = ahead - avail
            else:
                overflow = avail - ahead
                act_ahead_qty[slot] = 0.0
                fqty = act_rem_qty[slot] if act_rem_qty[slot] <= overflow else overflow
                if fqty > QTY_EPS:
                    fill_ts[n_fills] = ts
                    fill_oid[n_fills] = act_order_id[slot]
                    fill_side[n_fills] = _SIDE_BID
                    fill_price[n_fills] = optick
                    fill_qty[n_fills] = fqty
                    fill_maker[n_fills] = np.int8(1)
                    n_fills += 1
                    act_rem_qty[slot] -= fqty
                    cum_strat_filled += fqty
                    if act_rem_qty[slot] <= QTY_EPS:
                        act_rem_qty[slot] = 0.0
                        act_alive[slot] = np.int8(0)
                        order_status[act_orig_idx[slot]] = _ST_FILLED
                        n_live_bid -= 1
                        oidx = optick - base_tick
                        if 0 <= oidx < n_ticks:
                            bid_strat_cnt[oidx] -= 1
                        any_dead = 1
                    else:
                        order_status[act_orig_idx[slot]] = _ST_PARTIAL
    if any_dead == 1:
        n_live = _compact_live_slots_njit(live_slots, n_live, act_alive)
    return n_live, n_live_bid, n_fills


@njit(cache=True)
def _match_trade_orders_ask_njit(
    ts: np.int64,
    ptick: np.int64,
    vol_at_trade_tick: float,
    base_tick: np.int64,
    n_ticks: np.int64,
    ask_strat_cnt: np.ndarray,
    act_orig_idx: np.ndarray,
    act_order_id: np.ndarray,
    act_side: np.ndarray,
    act_price_tick: np.ndarray,
    act_rem_qty: np.ndarray,
    act_ahead_qty: np.ndarray,
    act_alive: np.ndarray,
    live_slots: np.ndarray,
    n_live: np.int64,
    n_live_ask: np.int64,
    order_status: np.ndarray,
    fill_ts: np.ndarray,
    fill_oid: np.ndarray,
    fill_side: np.ndarray,
    fill_price: np.ndarray,
    fill_qty: np.ndarray,
    fill_maker: np.ndarray,
    n_fills: np.int64,
):
    cum_strat_filled = 0.0
    any_dead = 0
    for li in range(n_live):
        slot = live_slots[li]
        if act_side[slot] != _SIDE_ASK:
            continue
        optick = act_price_tick[slot]
        if optick < ptick:
            fqty = act_rem_qty[slot]
            if fqty > QTY_EPS:
                fill_ts[n_fills] = ts
                fill_oid[n_fills] = act_order_id[slot]
                fill_side[n_fills] = _SIDE_ASK
                fill_price[n_fills] = optick
                fill_qty[n_fills] = fqty
                fill_maker[n_fills] = np.int8(1)
                n_fills += 1
            act_rem_qty[slot] = 0.0
            act_ahead_qty[slot] = 0.0
            act_alive[slot] = np.int8(0)
            order_status[act_orig_idx[slot]] = _ST_FILLED
            n_live_ask -= 1
            oidx = optick - base_tick
            if 0 <= oidx < n_ticks:
                ask_strat_cnt[oidx] -= 1
            any_dead = 1
        elif optick == ptick and vol_at_trade_tick > QTY_EPS:
            avail = vol_at_trade_tick - cum_strat_filled
            if avail <= QTY_EPS:
                continue
            ahead = act_ahead_qty[slot]
            if avail <= ahead:
                act_ahead_qty[slot] = ahead - avail
            else:
                overflow = avail - ahead
                act_ahead_qty[slot] = 0.0
                fqty = act_rem_qty[slot] if act_rem_qty[slot] <= overflow else overflow
                if fqty > QTY_EPS:
                    fill_ts[n_fills] = ts
                    fill_oid[n_fills] = act_order_id[slot]
                    fill_side[n_fills] = _SIDE_ASK
                    fill_price[n_fills] = optick
                    fill_qty[n_fills] = fqty
                    fill_maker[n_fills] = np.int8(1)
                    n_fills += 1
                    act_rem_qty[slot] -= fqty
                    cum_strat_filled += fqty
                    if act_rem_qty[slot] <= QTY_EPS:
                        act_rem_qty[slot] = 0.0
                        act_alive[slot] = np.int8(0)
                        order_status[act_orig_idx[slot]] = _ST_FILLED
                        n_live_ask -= 1
                        oidx = optick - base_tick
                        if 0 <= oidx < n_ticks:
                            ask_strat_cnt[oidx] -= 1
                        any_dead = 1
                    else:
                        order_status[act_orig_idx[slot]] = _ST_PARTIAL
    if any_dead == 1:
        n_live = _compact_live_slots_njit(live_slots, n_live, act_alive)
    return n_live, n_live_ask, n_fills


@njit(cache=True)
def _process_strat_order_njit(
    ts: np.int64,
    orig_i: np.int64,
    oid: np.int64,
    otype: np.int8,
    oside: np.int8,
    oprice: np.int64,
    oqty: float,
    target_oid: np.int64,
    bid_depth: np.ndarray,
    ask_depth: np.ndarray,
    bid_strat_cnt: np.ndarray,
    ask_strat_cnt: np.ndarray,
    base_tick: np.int64,
    n_ticks: np.int64,
    best_bid_idx: np.int64,
    best_ask_idx: np.int64,
    act_orig_idx: np.ndarray,
    act_order_id: np.ndarray,
    act_side: np.ndarray,
    act_price_tick: np.ndarray,
    act_rem_qty: np.ndarray,
    act_ahead_qty: np.ndarray,
    act_alive: np.ndarray,
    live_slots: np.ndarray,
    n_live: np.int64,
    n_live_bid: np.int64,
    n_live_ask: np.int64,
    n_act_used: np.int64,
    order_status: np.ndarray,
    fill_ts: np.ndarray,
    fill_oid: np.ndarray,
    fill_side: np.ndarray,
    fill_price: np.ndarray,
    fill_qty: np.ndarray,
    fill_maker: np.ndarray,
    n_fills: np.int64,
):
    if otype == _OT_CANCEL:
        cancelled_any = 0
        for li in range(n_live):
            slot = live_slots[li]
            if act_order_id[slot] == target_oid:
                act_alive[slot] = np.int8(0)
                act_rem_qty[slot] = 0.0
                order_status[act_orig_idx[slot]] = _ST_CANCELLED
                oidx = act_price_tick[slot] - base_tick
                if act_side[slot] == _SIDE_BID:
                    n_live_bid -= 1
                    if 0 <= oidx < n_ticks:
                        bid_strat_cnt[oidx] -= 1
                else:
                    n_live_ask -= 1
                    if 0 <= oidx < n_ticks:
                        ask_strat_cnt[oidx] -= 1
                cancelled_any = 1
                break
        if cancelled_any == 1:
            order_status[orig_i] = _ST_FILLED
            n_live = _compact_live_slots_njit(live_slots, n_live, act_alive)
        else:
            order_status[orig_i] = _ST_REJECTED

    elif otype == _OT_MARKET:
        if oqty <= QTY_EPS or (oside != _SIDE_BID and oside != _SIDE_ASK):
            order_status[orig_i] = _ST_REJECTED
        else:
            rem = oqty
            if oside == _SIDE_BID:
                while best_ask_idx < n_ticks and rem > QTY_EPS:
                    lvl_q = ask_depth[best_ask_idx]
                    if lvl_q > QTY_EPS:
                        fqty = rem if rem <= lvl_q else lvl_q
                        ask_depth[best_ask_idx] = lvl_q - fqty
                        if ask_depth[best_ask_idx] <= QTY_EPS:
                            ask_depth[best_ask_idx] = 0.0
                        rem -= fqty
                        fill_ts[n_fills] = ts
                        fill_oid[n_fills] = oid
                        fill_side[n_fills] = _SIDE_BID
                        fill_price[n_fills] = base_tick + best_ask_idx
                        fill_qty[n_fills] = fqty
                        fill_maker[n_fills] = np.int8(0)
                        n_fills += 1
                    if ask_depth[best_ask_idx] <= 0.0:
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1
            else:
                while best_bid_idx >= 0 and rem > QTY_EPS:
                    lvl_q = bid_depth[best_bid_idx]
                    if lvl_q > QTY_EPS:
                        fqty = rem if rem <= lvl_q else lvl_q
                        bid_depth[best_bid_idx] = lvl_q - fqty
                        if bid_depth[best_bid_idx] <= QTY_EPS:
                            bid_depth[best_bid_idx] = 0.0
                        rem -= fqty
                        fill_ts[n_fills] = ts
                        fill_oid[n_fills] = oid
                        fill_side[n_fills] = _SIDE_ASK
                        fill_price[n_fills] = base_tick + best_bid_idx
                        fill_qty[n_fills] = fqty
                        fill_maker[n_fills] = np.int8(0)
                        n_fills += 1
                    if bid_depth[best_bid_idx] <= 0.0:
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1

            if rem <= QTY_EPS:
                order_status[orig_i] = _ST_FILLED
            elif rem < oqty - QTY_EPS:
                order_status[orig_i] = _ST_PARTIAL
            else:
                order_status[orig_i] = _ST_CANCELLED

    elif otype == _OT_LIMIT:
        if oqty <= QTY_EPS or (oside != _SIDE_BID and oside != _SIDE_ASK):
            order_status[orig_i] = _ST_REJECTED
        else:
            rem = oqty
            if oside == _SIDE_BID:
                while (
                    best_ask_idx < n_ticks
                    and (base_tick + best_ask_idx) <= oprice
                    and rem > QTY_EPS
                ):
                    lvl_q = ask_depth[best_ask_idx]
                    if lvl_q > QTY_EPS:
                        fqty = rem if rem <= lvl_q else lvl_q
                        ask_depth[best_ask_idx] = lvl_q - fqty
                        if ask_depth[best_ask_idx] <= QTY_EPS:
                            ask_depth[best_ask_idx] = 0.0
                        rem -= fqty
                        fill_ts[n_fills] = ts
                        fill_oid[n_fills] = oid
                        fill_side[n_fills] = _SIDE_BID
                        fill_price[n_fills] = base_tick + best_ask_idx
                        fill_qty[n_fills] = fqty
                        fill_maker[n_fills] = np.int8(0)
                        n_fills += 1
                    if ask_depth[best_ask_idx] <= 0.0:
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1
            else:
                while (
                    best_bid_idx >= 0
                    and (base_tick + best_bid_idx) >= oprice
                    and rem > QTY_EPS
                ):
                    lvl_q = bid_depth[best_bid_idx]
                    if lvl_q > QTY_EPS:
                        fqty = rem if rem <= lvl_q else lvl_q
                        bid_depth[best_bid_idx] = lvl_q - fqty
                        if bid_depth[best_bid_idx] <= QTY_EPS:
                            bid_depth[best_bid_idx] = 0.0
                        rem -= fqty
                        fill_ts[n_fills] = ts
                        fill_oid[n_fills] = oid
                        fill_side[n_fills] = _SIDE_ASK
                        fill_price[n_fills] = base_tick + best_bid_idx
                        fill_qty[n_fills] = fqty
                        fill_maker[n_fills] = np.int8(0)
                        n_fills += 1
                    if bid_depth[best_bid_idx] <= 0.0:
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1

            if rem <= QTY_EPS:
                order_status[orig_i] = _ST_FILLED
            else:
                lidx = oprice - base_tick
                ahead = 0.0
                if 0 <= lidx < n_ticks:
                    if oside == _SIDE_BID:
                        ahead = bid_depth[lidx]
                        bid_strat_cnt[lidx] += 1
                    else:
                        ahead = ask_depth[lidx]
                        ask_strat_cnt[lidx] += 1
                if oside == _SIDE_BID:
                    n_live_bid += 1
                else:
                    n_live_ask += 1
                slot = n_act_used
                n_act_used += 1
                act_orig_idx[slot] = orig_i
                act_order_id[slot] = oid
                act_side[slot] = oside
                act_price_tick[slot] = oprice
                act_rem_qty[slot] = rem
                act_ahead_qty[slot] = ahead
                act_alive[slot] = np.int8(1)
                live_slots[n_live] = slot
                n_live += 1
                if rem < oqty - QTY_EPS:
                    order_status[orig_i] = _ST_PARTIAL
                else:
                    order_status[orig_i] = _ST_ACTIVE
    else:
        order_status[orig_i] = _ST_REJECTED

    return best_bid_idx, best_ask_idx, n_live, n_live_bid, n_live_ask, n_act_used, n_fills


@njit(cache=True)
def _step_matching_njit(
    events: np.ndarray,
    start_e_idx: np.int64,
    n_events: np.int64,
    target_ts_ns: np.int64,
    use_ts_limit: np.int8,
    # Pre-sorted due strategy orders for this step
    ord_arrival_ts: np.ndarray,
    ord_orig_idx: np.ndarray,
    ord_id: np.ndarray,
    ord_type: np.ndarray,
    ord_side: np.ndarray,
    ord_price: np.ndarray,
    ord_qty: np.ndarray,
    ord_target_id: np.ndarray,
    n_due_orders: np.int64,
    # Mutable exchange book state
    bid_depth: np.ndarray,
    ask_depth: np.ndarray,
    bid_strat_cnt: np.ndarray,
    ask_strat_cnt: np.ndarray,
    base_tick: np.int64,
    n_ticks: np.int64,
    best_bid_idx: np.int64,
    best_ask_idx: np.int64,
    # Mutable active strategy order state
    act_orig_idx: np.ndarray,
    act_order_id: np.ndarray,
    act_side: np.ndarray,
    act_price_tick: np.ndarray,
    act_rem_qty: np.ndarray,
    act_ahead_qty: np.ndarray,
    act_alive: np.ndarray,
    live_slots: np.ndarray,
    n_live: np.int64,
    n_live_bid: np.int64,
    n_live_ask: np.int64,
    n_act_used: np.int64,
    order_status: np.ndarray,
    # Queue model parameters
    queue_model_id: np.int8,
    queue_power_alpha: float,
):
    """Core Numba @njit matching step used by both batch and interactive engines."""
    init_cap = n_due_orders * 4 + 32
    if init_cap < 64:
        init_cap = 64
    fill_ts = np.empty(init_cap, dtype=np.int64)
    fill_oid = np.empty(init_cap, dtype=np.int64)
    fill_side = np.empty(init_cap, dtype=np.int8)
    fill_price = np.empty(init_cap, dtype=np.int64)
    fill_qty = np.empty(init_cap, dtype=np.float64)
    fill_maker = np.empty(init_cap, dtype=np.int8)
    n_fills = np.int64(0)

    e_idx = start_e_idx
    o_ptr = np.int64(0)

    while True:
        has_ev = e_idx < n_events and (use_ts_limit == 0 or events[e_idx]["ts_ns"] <= target_ts_ns)
        has_ord = o_ptr < n_due_orders and (
            use_ts_limit == 0 or ord_arrival_ts[o_ptr] <= target_ts_ns
        )
        if not has_ev and not has_ord:
            break

        if has_ev and (not has_ord or events[e_idx]["ts_ns"] <= ord_arrival_ts[o_ptr]):
            ev = events[e_idx]
            ts = ev["ts_ns"]
            etype = ev["event_type"]
            side = ev["side"]
            ptick = ev["price_tick"]
            qty = ev["qty"]
            idx = ptick - base_tick

            if etype == _EV_ADD:
                if qty > QTY_EPS and 0 <= idx < n_ticks:
                    if side == _SIDE_BID:
                        bid_depth[idx] += qty
                        if idx > best_bid_idx:
                            best_bid_idx = idx
                    elif side == _SIDE_ASK:
                        ask_depth[idx] += qty
                        if idx < best_ask_idx:
                            best_ask_idx = idx

            elif etype == _EV_CANCEL:
                if qty > QTY_EPS and 0 <= idx < n_ticks:
                    if side == _SIDE_BID:
                        prev_q = bid_depth[idx]
                        new_q = prev_q - qty
                        if new_q <= QTY_EPS:
                            new_q = 0.0
                        bid_depth[idx] = new_q
                        if new_q == 0.0 and idx == best_bid_idx:
                            while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                best_bid_idx -= 1
                        if new_q < prev_q and bid_strat_cnt[idx] > 0:
                            for li in range(n_live):
                                slot = live_slots[li]
                                if act_side[slot] == _SIDE_BID and act_price_tick[slot] == ptick:
                                    act_ahead_qty[slot] = update_queue_pos_njit(
                                        act_ahead_qty[slot],
                                        prev_q,
                                        new_q,
                                        queue_model_id,
                                        queue_power_alpha,
                                    )
                    elif side == _SIDE_ASK:
                        prev_q = ask_depth[idx]
                        new_q = prev_q - qty
                        if new_q <= QTY_EPS:
                            new_q = 0.0
                        ask_depth[idx] = new_q
                        if new_q == 0.0 and idx == best_ask_idx:
                            while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                best_ask_idx += 1
                        if new_q < prev_q and ask_strat_cnt[idx] > 0:
                            for li in range(n_live):
                                slot = live_slots[li]
                                if act_side[slot] == _SIDE_ASK and act_price_tick[slot] == ptick:
                                    act_ahead_qty[slot] = update_queue_pos_njit(
                                        act_ahead_qty[slot],
                                        prev_q,
                                        new_q,
                                        queue_model_id,
                                        queue_power_alpha,
                                    )

            elif etype == _EV_TRADE:
                if qty > QTY_EPS:
                    rem_vol = qty
                    if side == _SIDE_ASK:
                        k = best_bid_idx
                        while k > idx and k >= 0 and rem_vol > QTY_EPS:
                            if k < n_ticks and bid_depth[k] > 0.0:
                                take = bid_depth[k] if bid_depth[k] <= rem_vol else rem_vol
                                bid_depth[k] -= take
                                if bid_depth[k] <= QTY_EPS:
                                    bid_depth[k] = 0.0
                                rem_vol -= take
                            k -= 1
                        vol_at_trade_tick = rem_vol
                        if 0 <= idx < n_ticks and bid_depth[idx] > 0.0 and rem_vol > QTY_EPS:
                            take = bid_depth[idx] if bid_depth[idx] <= rem_vol else rem_vol
                            bid_depth[idx] -= take
                            if bid_depth[idx] <= QTY_EPS:
                                bid_depth[idx] = 0.0
                            rem_vol -= take
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1

                        if n_live_bid > 0:
                            if n_fills + n_live_bid >= len(fill_ts):
                                (
                                    fill_ts,
                                    fill_oid,
                                    fill_side,
                                    fill_price,
                                    fill_qty,
                                    fill_maker,
                                ) = _grow_fill_buffers_njit(
                                    fill_ts,
                                    fill_oid,
                                    fill_side,
                                    fill_price,
                                    fill_qty,
                                    fill_maker,
                                    n_fills,
                                    n_live_bid + 16,
                                )
                            n_live, n_live_bid, n_fills = _match_trade_orders_bid_njit(
                                ts,
                                ptick,
                                vol_at_trade_tick,
                                base_tick,
                                n_ticks,
                                bid_strat_cnt,
                                act_orig_idx,
                                act_order_id,
                                act_side,
                                act_price_tick,
                                act_rem_qty,
                                act_ahead_qty,
                                act_alive,
                                live_slots,
                                n_live,
                                n_live_bid,
                                order_status,
                                fill_ts,
                                fill_oid,
                                fill_side,
                                fill_price,
                                fill_qty,
                                fill_maker,
                                n_fills,
                            )

                    elif side == _SIDE_BID:
                        k = best_ask_idx
                        while k < idx and k < n_ticks and rem_vol > QTY_EPS:
                            if k >= 0 and ask_depth[k] > 0.0:
                                take = ask_depth[k] if ask_depth[k] <= rem_vol else rem_vol
                                ask_depth[k] -= take
                                if ask_depth[k] <= QTY_EPS:
                                    ask_depth[k] = 0.0
                                rem_vol -= take
                            k += 1
                        vol_at_trade_tick = rem_vol
                        if 0 <= idx < n_ticks and ask_depth[idx] > 0.0 and rem_vol > QTY_EPS:
                            take = ask_depth[idx] if ask_depth[idx] <= rem_vol else rem_vol
                            ask_depth[idx] -= take
                            if ask_depth[idx] <= QTY_EPS:
                                ask_depth[idx] = 0.0
                            rem_vol -= take
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1

                        if n_live_ask > 0:
                            if n_fills + n_live_ask >= len(fill_ts):
                                (
                                    fill_ts,
                                    fill_oid,
                                    fill_side,
                                    fill_price,
                                    fill_qty,
                                    fill_maker,
                                ) = _grow_fill_buffers_njit(
                                    fill_ts,
                                    fill_oid,
                                    fill_side,
                                    fill_price,
                                    fill_qty,
                                    fill_maker,
                                    n_fills,
                                    n_live_ask + 16,
                                )
                            n_live, n_live_ask, n_fills = _match_trade_orders_ask_njit(
                                ts,
                                ptick,
                                vol_at_trade_tick,
                                base_tick,
                                n_ticks,
                                ask_strat_cnt,
                                act_orig_idx,
                                act_order_id,
                                act_side,
                                act_price_tick,
                                act_rem_qty,
                                act_ahead_qty,
                                act_alive,
                                live_slots,
                                n_live,
                                n_live_ask,
                                order_status,
                                fill_ts,
                                fill_oid,
                                fill_side,
                                fill_price,
                                fill_qty,
                                fill_maker,
                                n_fills,
                            )

            elif etype == _EV_SET:
                if 0 <= idx < n_ticks:
                    new_q = qty if qty > QTY_EPS else 0.0
                    if side == _SIDE_BID:
                        prev_q = bid_depth[idx]
                        bid_depth[idx] = new_q
                        if new_q > 0.0:
                            if idx > best_bid_idx:
                                best_bid_idx = idx
                        elif idx == best_bid_idx:
                            while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                best_bid_idx -= 1
                        if new_q < prev_q and bid_strat_cnt[idx] > 0:
                            for li in range(n_live):
                                slot = live_slots[li]
                                if act_side[slot] == _SIDE_BID and act_price_tick[slot] == ptick:
                                    act_ahead_qty[slot] = update_queue_pos_njit(
                                        act_ahead_qty[slot],
                                        prev_q,
                                        new_q,
                                        queue_model_id,
                                        queue_power_alpha,
                                    )
                    elif side == _SIDE_ASK:
                        prev_q = ask_depth[idx]
                        ask_depth[idx] = new_q
                        if new_q > 0.0:
                            if idx < best_ask_idx:
                                best_ask_idx = idx
                        elif idx == best_ask_idx:
                            while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                best_ask_idx += 1
                        if new_q < prev_q and ask_strat_cnt[idx] > 0:
                            for li in range(n_live):
                                slot = live_slots[li]
                                if act_side[slot] == _SIDE_ASK and act_price_tick[slot] == ptick:
                                    act_ahead_qty[slot] = update_queue_pos_njit(
                                        act_ahead_qty[slot],
                                        prev_q,
                                        new_q,
                                        queue_model_id,
                                        queue_power_alpha,
                                    )

            elif etype == _EV_RESET:
                for k in range(n_ticks):
                    bid_depth[k] = 0.0
                    ask_depth[k] = 0.0
                best_bid_idx = -1
                best_ask_idx = n_ticks
                if qty > QTY_EPS and 0 <= idx < n_ticks:
                    if side == _SIDE_BID:
                        bid_depth[idx] = qty
                        best_bid_idx = idx
                    elif side == _SIDE_ASK:
                        ask_depth[idx] = qty
                        best_ask_idx = idx
                for li in range(n_live):
                    slot = live_slots[li]
                    aidx = act_price_tick[slot] - base_tick
                    lvl_q = 0.0
                    if 0 <= aidx < n_ticks:
                        if act_side[slot] == _SIDE_BID:
                            lvl_q = bid_depth[aidx]
                        else:
                            lvl_q = ask_depth[aidx]
                    if act_ahead_qty[slot] > lvl_q:
                        act_ahead_qty[slot] = lvl_q

            e_idx += 1

        else:
            ts = ord_arrival_ts[o_ptr]
            orig_i = ord_orig_idx[o_ptr]
            oid = ord_id[o_ptr]
            otype = ord_type[o_ptr]
            oside = ord_side[o_ptr]
            oprice = ord_price[o_ptr]
            oqty = ord_qty[o_ptr]
            target_oid = ord_target_id[o_ptr]

            if otype != _OT_CANCEL and n_fills + n_ticks >= len(fill_ts):
                (
                    fill_ts,
                    fill_oid,
                    fill_side,
                    fill_price,
                    fill_qty,
                    fill_maker,
                ) = _grow_fill_buffers_njit(
                    fill_ts,
                    fill_oid,
                    fill_side,
                    fill_price,
                    fill_qty,
                    fill_maker,
                    n_fills,
                    int(n_ticks) + 16,
                )

            (
                best_bid_idx,
                best_ask_idx,
                n_live,
                n_live_bid,
                n_live_ask,
                n_act_used,
                n_fills,
            ) = _process_strat_order_njit(
                ts,
                orig_i,
                oid,
                otype,
                oside,
                oprice,
                oqty,
                target_oid,
                bid_depth,
                ask_depth,
                bid_strat_cnt,
                ask_strat_cnt,
                base_tick,
                n_ticks,
                best_bid_idx,
                best_ask_idx,
                act_orig_idx,
                act_order_id,
                act_side,
                act_price_tick,
                act_rem_qty,
                act_ahead_qty,
                act_alive,
                live_slots,
                n_live,
                n_live_bid,
                n_live_ask,
                n_act_used,
                order_status,
                fill_ts,
                fill_oid,
                fill_side,
                fill_price,
                fill_qty,
                fill_maker,
                n_fills,
            )
            o_ptr += 1

    return (
        e_idx,
        best_bid_idx,
        best_ask_idx,
        n_live,
        n_live_bid,
        n_live_ask,
        n_act_used,
        fill_ts,
        fill_oid,
        fill_side,
        fill_price,
        fill_qty,
        fill_maker,
        n_fills,
    )


# ---------------------------------------------------------------------------
# Pure Python Reference Core (WITHOUT @njit — 100% bit-exact parity)
# ---------------------------------------------------------------------------


def _step_matching_python(
    events: np.ndarray,
    ord_arrival_ts: np.ndarray,
    ord_orig_idx: np.ndarray,
    ord_id: np.ndarray,
    ord_type: np.ndarray,
    ord_side: np.ndarray,
    ord_price: np.ndarray,
    ord_qty: np.ndarray,
    ord_target_id: np.ndarray,
    base_tick: int,
    n_ticks: int,
    queue_model_id: int,
    queue_power_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure Python reference matching engine without @njit."""
    n_events = len(events)
    n_orders = len(ord_arrival_ts)

    bid_depth = [0.0] * n_ticks
    ask_depth = [0.0] * n_ticks
    best_bid_idx = -1
    best_ask_idx = n_ticks

    ev_ts_l = events["ts_ns"].tolist()
    ev_type_l = events["event_type"].tolist()
    ev_side_l = events["side"].tolist()
    ev_price_l = events["price_tick"].tolist()
    ev_qty_l = events["qty"].tolist()

    ord_arr_l = ord_arrival_ts.tolist()
    ord_orig_l = ord_orig_idx.tolist()
    ord_id_l = ord_id.tolist()
    ord_type_l = ord_type.tolist()
    ord_side_l = ord_side.tolist()
    ord_price_l = ord_price.tolist()
    ord_qty_l = ord_qty.tolist()
    ord_target_l = ord_target_id.tolist()

    order_status = [int(ORDER_STATUS_NEW)] * n_orders
    # Each live entry: [orig_idx, order_id, side, price_tick, rem_qty, ahead_qty, alive]
    live_orders: list[list[Any]] = []

    fill_ts: list[int] = []
    fill_oid: list[int] = []
    fill_side: list[int] = []
    fill_price: list[int] = []
    fill_qty: list[float] = []
    fill_maker: list[int] = []

    ev_reset = int(EVENT_SNAPSHOT_RESET)
    ev_add = int(EVENT_LIMIT_ADD)
    ev_cancel = int(EVENT_LIMIT_CANCEL)
    ev_trade = int(EVENT_TRADE_MARKET)
    ev_set = int(EVENT_LEVEL_SET)

    s_bid = int(SIDE_BID)
    s_ask = int(SIDE_ASK)

    ot_limit = int(ORDER_TYPE_LIMIT)
    ot_market = int(ORDER_TYPE_MARKET)
    ot_cancel = int(ORDER_TYPE_CANCEL)

    st_active = int(ORDER_STATUS_ACTIVE)
    st_partial = int(ORDER_STATUS_PARTIAL)
    st_filled = int(ORDER_STATUS_FILLED)
    st_cancelled = int(ORDER_STATUS_CANCELLED)
    st_rejected = int(ORDER_STATUS_REJECTED)

    e_idx = 0
    o_ptr = 0

    while e_idx < n_events or o_ptr < n_orders:
        if e_idx < n_events and (o_ptr >= n_orders or ev_ts_l[e_idx] <= ord_arr_l[o_ptr]):
            ts = ev_ts_l[e_idx]
            etype = ev_type_l[e_idx]
            side = ev_side_l[e_idx]
            ptick = ev_price_l[e_idx]
            qty = ev_qty_l[e_idx]
            idx = ptick - base_tick

            if etype == ev_reset:
                for k in range(n_ticks):
                    bid_depth[k] = 0.0
                    ask_depth[k] = 0.0
                best_bid_idx = -1
                best_ask_idx = n_ticks
                if qty > QTY_EPS and 0 <= idx < n_ticks:
                    if side == s_bid:
                        bid_depth[idx] = qty
                        best_bid_idx = idx
                    elif side == s_ask:
                        ask_depth[idx] = qty
                        best_ask_idx = idx
                for rec in live_orders:
                    aidx = rec[3] - base_tick
                    lvl_q = 0.0
                    if 0 <= aidx < n_ticks:
                        lvl_q = bid_depth[aidx] if rec[2] == s_bid else ask_depth[aidx]
                    if rec[5] > lvl_q:
                        rec[5] = lvl_q

            elif etype == ev_add:
                if qty > QTY_EPS and 0 <= idx < n_ticks:
                    if side == s_bid:
                        bid_depth[idx] += qty
                        if idx > best_bid_idx:
                            best_bid_idx = idx
                    elif side == s_ask:
                        ask_depth[idx] += qty
                        if idx < best_ask_idx:
                            best_ask_idx = idx

            elif etype == ev_cancel:
                if qty > QTY_EPS and 0 <= idx < n_ticks:
                    if side == s_bid:
                        prev_q = bid_depth[idx]
                        new_q = prev_q - qty
                        if new_q <= QTY_EPS:
                            new_q = 0.0
                        bid_depth[idx] = new_q
                        if new_q == 0.0 and idx == best_bid_idx:
                            while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                best_bid_idx -= 1
                        if new_q < prev_q and live_orders:
                            for rec in live_orders:
                                if rec[2] == s_bid and rec[3] == ptick:
                                    rec[5] = update_queue_pos_py(
                                        rec[5], prev_q, new_q, queue_model_id, queue_power_alpha
                                    )
                    elif side == s_ask:
                        prev_q = ask_depth[idx]
                        new_q = prev_q - qty
                        if new_q <= QTY_EPS:
                            new_q = 0.0
                        ask_depth[idx] = new_q
                        if new_q == 0.0 and idx == best_ask_idx:
                            while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                best_ask_idx += 1
                        if new_q < prev_q and live_orders:
                            for rec in live_orders:
                                if rec[2] == s_ask and rec[3] == ptick:
                                    rec[5] = update_queue_pos_py(
                                        rec[5], prev_q, new_q, queue_model_id, queue_power_alpha
                                    )

            elif etype == ev_set:
                if 0 <= idx < n_ticks:
                    new_q = qty if qty > QTY_EPS else 0.0
                    if side == s_bid:
                        prev_q = bid_depth[idx]
                        bid_depth[idx] = new_q
                        if new_q > 0.0:
                            if idx > best_bid_idx:
                                best_bid_idx = idx
                        elif idx == best_bid_idx:
                            while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                best_bid_idx -= 1
                        if new_q < prev_q and live_orders:
                            for rec in live_orders:
                                if rec[2] == s_bid and rec[3] == ptick:
                                    rec[5] = update_queue_pos_py(
                                        rec[5], prev_q, new_q, queue_model_id, queue_power_alpha
                                    )
                    elif side == s_ask:
                        prev_q = ask_depth[idx]
                        ask_depth[idx] = new_q
                        if new_q > 0.0:
                            if idx < best_ask_idx:
                                best_ask_idx = idx
                        elif idx == best_ask_idx:
                            while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                best_ask_idx += 1
                        if new_q < prev_q and live_orders:
                            for rec in live_orders:
                                if rec[2] == s_ask and rec[3] == ptick:
                                    rec[5] = update_queue_pos_py(
                                        rec[5], prev_q, new_q, queue_model_id, queue_power_alpha
                                    )

            elif etype == ev_trade:
                if qty > QTY_EPS:
                    rem_vol = qty
                    if side == s_ask:
                        k = best_bid_idx
                        while k > idx and k >= 0 and rem_vol > QTY_EPS:
                            if k < n_ticks and bid_depth[k] > 0.0:
                                take = bid_depth[k] if bid_depth[k] <= rem_vol else rem_vol
                                bid_depth[k] -= take
                                if bid_depth[k] <= QTY_EPS:
                                    bid_depth[k] = 0.0
                                rem_vol -= take
                            k -= 1
                        vol_at_trade_tick = rem_vol
                        if 0 <= idx < n_ticks and bid_depth[idx] > 0.0 and rem_vol > QTY_EPS:
                            take = bid_depth[idx] if bid_depth[idx] <= rem_vol else rem_vol
                            bid_depth[idx] -= take
                            if bid_depth[idx] <= QTY_EPS:
                                bid_depth[idx] = 0.0
                            rem_vol -= take
                        while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                            best_bid_idx -= 1

                        if live_orders:
                            cum_strat_filled = 0.0
                            any_dead = False
                            for rec in live_orders:
                                if rec[2] != s_bid:
                                    continue
                                optick = rec[3]
                                if optick > ptick:
                                    fqty = rec[4]
                                    if fqty > QTY_EPS:
                                        fill_ts.append(ts)
                                        fill_oid.append(rec[1])
                                        fill_side.append(s_bid)
                                        fill_price.append(optick)
                                        fill_qty.append(fqty)
                                        fill_maker.append(1)
                                    rec[4] = 0.0
                                    rec[5] = 0.0
                                    rec[6] = 0
                                    order_status[rec[0]] = st_filled
                                    any_dead = True
                                elif optick == ptick and vol_at_trade_tick > QTY_EPS:
                                    avail = vol_at_trade_tick - cum_strat_filled
                                    if avail <= QTY_EPS:
                                        continue
                                    ahead = rec[5]
                                    if avail <= ahead:
                                        rec[5] = ahead - avail
                                    else:
                                        overflow = avail - ahead
                                        rec[5] = 0.0
                                        fqty = rec[4] if rec[4] <= overflow else overflow
                                        if fqty > QTY_EPS:
                                            fill_ts.append(ts)
                                            fill_oid.append(rec[1])
                                            fill_side.append(s_bid)
                                            fill_price.append(optick)
                                            fill_qty.append(fqty)
                                            fill_maker.append(1)
                                            rec[4] -= fqty
                                            cum_strat_filled += fqty
                                            if rec[4] <= QTY_EPS:
                                                rec[4] = 0.0
                                                rec[6] = 0
                                                order_status[rec[0]] = st_filled
                                                any_dead = True
                                            else:
                                                order_status[rec[0]] = st_partial
                            if any_dead:
                                live_orders = [r for r in live_orders if r[6] == 1]

                    elif side == s_bid:
                        k = best_ask_idx
                        while k < idx and k < n_ticks and rem_vol > QTY_EPS:
                            if k >= 0 and ask_depth[k] > 0.0:
                                take = ask_depth[k] if ask_depth[k] <= rem_vol else rem_vol
                                ask_depth[k] -= take
                                if ask_depth[k] <= QTY_EPS:
                                    ask_depth[k] = 0.0
                                rem_vol -= take
                            k += 1
                        vol_at_trade_tick = rem_vol
                        if 0 <= idx < n_ticks and ask_depth[idx] > 0.0 and rem_vol > QTY_EPS:
                            take = ask_depth[idx] if ask_depth[idx] <= rem_vol else rem_vol
                            ask_depth[idx] -= take
                            if ask_depth[idx] <= QTY_EPS:
                                ask_depth[idx] = 0.0
                            rem_vol -= take
                        while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                            best_ask_idx += 1

                        if live_orders:
                            cum_strat_filled = 0.0
                            any_dead = False
                            for rec in live_orders:
                                if rec[2] != s_ask:
                                    continue
                                optick = rec[3]
                                if optick < ptick:
                                    fqty = rec[4]
                                    if fqty > QTY_EPS:
                                        fill_ts.append(ts)
                                        fill_oid.append(rec[1])
                                        fill_side.append(s_ask)
                                        fill_price.append(optick)
                                        fill_qty.append(fqty)
                                        fill_maker.append(1)
                                    rec[4] = 0.0
                                    rec[5] = 0.0
                                    rec[6] = 0
                                    order_status[rec[0]] = st_filled
                                    any_dead = True
                                elif optick == ptick and vol_at_trade_tick > QTY_EPS:
                                    avail = vol_at_trade_tick - cum_strat_filled
                                    if avail <= QTY_EPS:
                                        continue
                                    ahead = rec[5]
                                    if avail <= ahead:
                                        rec[5] = ahead - avail
                                    else:
                                        overflow = avail - ahead
                                        rec[5] = 0.0
                                        fqty = rec[4] if rec[4] <= overflow else overflow
                                        if fqty > QTY_EPS:
                                            fill_ts.append(ts)
                                            fill_oid.append(rec[1])
                                            fill_side.append(s_ask)
                                            fill_price.append(optick)
                                            fill_qty.append(fqty)
                                            fill_maker.append(1)
                                            rec[4] -= fqty
                                            cum_strat_filled += fqty
                                            if rec[4] <= QTY_EPS:
                                                rec[4] = 0.0
                                                rec[6] = 0
                                                order_status[rec[0]] = st_filled
                                                any_dead = True
                                            else:
                                                order_status[rec[0]] = st_partial
                            if any_dead:
                                live_orders = [r for r in live_orders if r[6] == 1]

            e_idx += 1

        else:
            ts = ord_arr_l[o_ptr]
            orig_i = ord_orig_l[o_ptr]
            oid = ord_id_l[o_ptr]
            otype = ord_type_l[o_ptr]
            oside = ord_side_l[o_ptr]
            oprice = ord_price_l[o_ptr]
            oqty = ord_qty_l[o_ptr]
            target_oid = ord_target_l[o_ptr]

            if otype == ot_cancel:
                cancelled_any = False
                for rec in live_orders:
                    if rec[1] == target_oid:
                        rec[6] = 0
                        rec[4] = 0.0
                        order_status[rec[0]] = st_cancelled
                        cancelled_any = True
                        break
                if cancelled_any:
                    order_status[orig_i] = st_filled
                    live_orders = [r for r in live_orders if r[6] == 1]
                else:
                    order_status[orig_i] = st_rejected

            elif otype == ot_market:
                if oqty <= QTY_EPS or (oside != s_bid and oside != s_ask):
                    order_status[orig_i] = st_rejected
                else:
                    rem = oqty
                    if oside == s_bid:
                        while best_ask_idx < n_ticks and rem > QTY_EPS:
                            lvl_q = ask_depth[best_ask_idx]
                            if lvl_q > QTY_EPS:
                                fqty = rem if rem <= lvl_q else lvl_q
                                ask_depth[best_ask_idx] = lvl_q - fqty
                                if ask_depth[best_ask_idx] <= QTY_EPS:
                                    ask_depth[best_ask_idx] = 0.0
                                rem -= fqty
                                fill_ts.append(ts)
                                fill_oid.append(oid)
                                fill_side.append(s_bid)
                                fill_price.append(base_tick + best_ask_idx)
                                fill_qty.append(fqty)
                                fill_maker.append(0)
                            if ask_depth[best_ask_idx] <= 0.0:
                                while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                    best_ask_idx += 1
                    else:
                        while best_bid_idx >= 0 and rem > QTY_EPS:
                            lvl_q = bid_depth[best_bid_idx]
                            if lvl_q > QTY_EPS:
                                fqty = rem if rem <= lvl_q else lvl_q
                                bid_depth[best_bid_idx] = lvl_q - fqty
                                if bid_depth[best_bid_idx] <= QTY_EPS:
                                    bid_depth[best_bid_idx] = 0.0
                                rem -= fqty
                                fill_ts.append(ts)
                                fill_oid.append(oid)
                                fill_side.append(s_ask)
                                fill_price.append(base_tick + best_bid_idx)
                                fill_qty.append(fqty)
                                fill_maker.append(0)
                            if bid_depth[best_bid_idx] <= 0.0:
                                while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                    best_bid_idx -= 1

                    if rem <= QTY_EPS:
                        order_status[orig_i] = st_filled
                    elif rem < oqty - QTY_EPS:
                        order_status[orig_i] = st_partial
                    else:
                        order_status[orig_i] = st_cancelled

            elif otype == ot_limit:
                if oqty <= QTY_EPS or (oside != s_bid and oside != s_ask):
                    order_status[orig_i] = st_rejected
                else:
                    rem = oqty
                    if oside == s_bid:
                        while (
                            best_ask_idx < n_ticks
                            and (base_tick + best_ask_idx) <= oprice
                            and rem > QTY_EPS
                        ):
                            lvl_q = ask_depth[best_ask_idx]
                            if lvl_q > QTY_EPS:
                                fqty = rem if rem <= lvl_q else lvl_q
                                ask_depth[best_ask_idx] = lvl_q - fqty
                                if ask_depth[best_ask_idx] <= QTY_EPS:
                                    ask_depth[best_ask_idx] = 0.0
                                rem -= fqty
                                fill_ts.append(ts)
                                fill_oid.append(oid)
                                fill_side.append(s_bid)
                                fill_price.append(base_tick + best_ask_idx)
                                fill_qty.append(fqty)
                                fill_maker.append(0)
                            if ask_depth[best_ask_idx] <= 0.0:
                                while best_ask_idx < n_ticks and ask_depth[best_ask_idx] <= 0.0:
                                    best_ask_idx += 1
                    else:
                        while (
                            best_bid_idx >= 0
                            and (base_tick + best_bid_idx) >= oprice
                            and rem > QTY_EPS
                        ):
                            lvl_q = bid_depth[best_bid_idx]
                            if lvl_q > QTY_EPS:
                                fqty = rem if rem <= lvl_q else lvl_q
                                bid_depth[best_bid_idx] = lvl_q - fqty
                                if bid_depth[best_bid_idx] <= QTY_EPS:
                                    bid_depth[best_bid_idx] = 0.0
                                rem -= fqty
                                fill_ts.append(ts)
                                fill_oid.append(oid)
                                fill_side.append(s_ask)
                                fill_price.append(base_tick + best_bid_idx)
                                fill_qty.append(fqty)
                                fill_maker.append(0)
                            if bid_depth[best_bid_idx] <= 0.0:
                                while best_bid_idx >= 0 and bid_depth[best_bid_idx] <= 0.0:
                                    best_bid_idx -= 1

                    if rem <= QTY_EPS:
                        order_status[orig_i] = st_filled
                    else:
                        lidx = oprice - base_tick
                        ahead = 0.0
                        if 0 <= lidx < n_ticks:
                            ahead = bid_depth[lidx] if oside == s_bid else ask_depth[lidx]
                        live_orders.append([orig_i, oid, oside, oprice, rem, ahead, 1])
                        order_status[orig_i] = st_partial if rem < oqty - QTY_EPS else st_active
            else:
                order_status[orig_i] = st_rejected

            o_ptr += 1

    n_fills = len(fill_ts)
    fills = np.empty(n_fills, dtype=FILL_RECORD_DTYPE)
    if n_fills > 0:
        fills["ts_ns"] = np.asarray(fill_ts, dtype=np.int64)
        fills["order_id"] = np.asarray(fill_oid, dtype=np.int64)
        fills["side"] = np.asarray(fill_side, dtype=np.int8)
        fills["price_tick"] = np.asarray(fill_price, dtype=np.int64)
        fills["qty"] = np.asarray(fill_qty, dtype=np.float64)
        fills["is_maker"] = np.asarray(fill_maker, dtype=np.int8)

    return fills, np.asarray(order_status, dtype=np.int8)


# ---------------------------------------------------------------------------
# Public Batch Entrypoints
# ---------------------------------------------------------------------------


def _prepare_batch_inputs(
    events: np.ndarray,
    strat_orders: np.ndarray,
    queue_model_id: int | np.int8 | str,
    order_latency_ns: int | np.ndarray,
    feed_latency_ns: int | np.ndarray,
    use_njit: bool = True,
):
    ev = np.ascontiguousarray(events, dtype=LOB_EVENT_DTYPE)
    so = np.ascontiguousarray(strat_orders, dtype=STRAT_ORDER_DTYPE)
    qm_id = _resolve_queue_model_id(queue_model_id)
    n_orders = len(so)
    lat_arr = _normalize_latency_array(order_latency_ns, n_orders, "order_latency_ns")
    _validate_feed_latency(feed_latency_ns)

    if n_orders > 0:
        raw_arrival = so["submit_ts_ns"].astype(np.int64) + lat_arr
        perm = np.argsort(raw_arrival, kind="mergesort")
        ord_arrival = np.ascontiguousarray(raw_arrival[perm], dtype=np.int64)
        ord_orig_idx = np.ascontiguousarray(perm, dtype=np.int64)
        ord_id = np.ascontiguousarray(so["order_id"][perm], dtype=np.int64)
        ord_type = np.ascontiguousarray(so["order_type"][perm], dtype=np.int8)
        ord_side = np.ascontiguousarray(so["side"][perm], dtype=np.int8)
        ord_price = np.ascontiguousarray(so["price_tick"][perm], dtype=np.int64)
        ord_qty = np.ascontiguousarray(so["qty"][perm], dtype=np.float64)
        ord_target = np.ascontiguousarray(so["target_order_id"][perm], dtype=np.int64)
    else:
        ord_arrival = np.empty(0, dtype=np.int64)
        ord_orig_idx = np.empty(0, dtype=np.int64)
        ord_id = np.empty(0, dtype=np.int64)
        ord_type = np.empty(0, dtype=np.int8)
        ord_side = np.empty(0, dtype=np.int8)
        ord_price = np.empty(0, dtype=np.int64)
        ord_qty = np.empty(0, dtype=np.float64)
        ord_target = np.empty(0, dtype=np.int64)

    base_tick, n_ticks = _compute_tick_bounds(ev, so, use_njit=use_njit)
    return (
        ev,
        ord_arrival,
        ord_orig_idx,
        ord_id,
        ord_type,
        ord_side,
        ord_price,
        ord_qty,
        ord_target,
        base_tick,
        n_ticks,
        qm_id,
    )


def run_matching_numba(
    events: np.ndarray,
    strat_orders: np.ndarray,
    tick_size: float = 0.1,
    queue_model_id: int | np.int8 | str = QUEUE_MODEL_PROB_POWER,
    queue_power_alpha: float = 2.0,
    order_latency_ns: int | np.ndarray = 0,
    feed_latency_ns: int | np.ndarray = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batch L2 LOB matching using the Numba ``@njit(cache=True)`` kernel.

    Returns
    -------
    fills : np.ndarray (dtype=FILL_RECORD_DTYPE)
        Chronologically ordered fills at exchange execution timestamps.
    order_status : np.ndarray (dtype=np.int8)
        Final ``ORDER_STATUS_*`` for each entry in ``strat_orders`` in original order.
    """
    if tick_size <= 0.0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    (
        ev,
        ord_arrival,
        ord_orig_idx,
        ord_id,
        ord_type,
        ord_side,
        ord_price,
        ord_qty,
        ord_target,
        base_tick,
        n_ticks,
        qm_id,
    ) = _prepare_batch_inputs(
        events, strat_orders, queue_model_id, order_latency_ns, feed_latency_ns, use_njit=True
    )

    n_events = len(ev)
    n_orders = len(ord_arrival)
    act_cap = max(1, n_orders)

    bid_depth = np.zeros(n_ticks, dtype=np.float64)
    ask_depth = np.zeros(n_ticks, dtype=np.float64)
    bid_strat_cnt = np.zeros(n_ticks, dtype=np.int32)
    ask_strat_cnt = np.zeros(n_ticks, dtype=np.int32)
    act_orig_idx = np.empty(act_cap, dtype=np.int64)
    act_order_id = np.empty(act_cap, dtype=np.int64)
    act_side = np.empty(act_cap, dtype=np.int8)
    act_price_tick = np.empty(act_cap, dtype=np.int64)
    act_rem_qty = np.empty(act_cap, dtype=np.float64)
    act_ahead_qty = np.empty(act_cap, dtype=np.float64)
    act_alive = np.zeros(act_cap, dtype=np.int8)
    live_slots = np.empty(act_cap, dtype=np.int64)
    order_status = np.full(n_orders, ORDER_STATUS_NEW, dtype=np.int8)

    (
        _e_idx,
        _bb,
        _ba,
        _n_live,
        _n_live_bid,
        _n_live_ask,
        _n_act_used,
        fill_ts,
        fill_oid,
        fill_side,
        fill_price,
        fill_qty,
        fill_maker,
        n_fills,
    ) = _step_matching_njit(
        ev,
        np.int64(0),
        np.int64(n_events),
        np.int64(0),
        np.int8(0),
        ord_arrival,
        ord_orig_idx,
        ord_id,
        ord_type,
        ord_side,
        ord_price,
        ord_qty,
        ord_target,
        np.int64(n_orders),
        bid_depth,
        ask_depth,
        bid_strat_cnt,
        ask_strat_cnt,
        np.int64(base_tick),
        np.int64(n_ticks),
        np.int64(-1),
        np.int64(n_ticks),
        act_orig_idx,
        act_order_id,
        act_side,
        act_price_tick,
        act_rem_qty,
        act_ahead_qty,
        act_alive,
        live_slots,
        np.int64(0),
        np.int64(0),
        np.int64(0),
        np.int64(0),
        order_status,
        qm_id,
        float(queue_power_alpha),
    )

    fills = _pack_fills(
        fill_ts, fill_oid, fill_side, fill_price, fill_qty, fill_maker, int(n_fills)
    )
    return fills, order_status


def run_matching_python(
    events: np.ndarray,
    strat_orders: np.ndarray,
    tick_size: float = 0.1,
    queue_model_id: int | np.int8 | str = QUEUE_MODEL_PROB_POWER,
    queue_power_alpha: float = 2.0,
    order_latency_ns: int | np.ndarray = 0,
    feed_latency_ns: int | np.ndarray = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batch L2 LOB matching using the pure Python reference implementation."""
    if tick_size <= 0.0:
        raise ValueError(f"tick_size must be > 0, got {tick_size}")
    (
        ev,
        ord_arrival,
        ord_orig_idx,
        ord_id,
        ord_type,
        ord_side,
        ord_price,
        ord_qty,
        ord_target,
        base_tick,
        n_ticks,
        qm_id,
    ) = _prepare_batch_inputs(
        events, strat_orders, queue_model_id, order_latency_ns, feed_latency_ns, use_njit=False
    )
    return _step_matching_python(
        ev,
        ord_arrival,
        ord_orig_idx,
        ord_id,
        ord_type,
        ord_side,
        ord_price,
        ord_qty,
        ord_target,
        base_tick,
        n_ticks,
        int(qm_id),
        float(queue_power_alpha),
    )


# ---------------------------------------------------------------------------
# Step-by-Step Interactive Environment (for TWAP / VWAP / AC / RL Execution)
# ---------------------------------------------------------------------------


class InteractiveLOBEnv:
    """Step-by-step interactive L2 LOB environment backed by the Numba matching kernel.

    Maintains:
    - An exchange-side matching state advanced to ``current_ts_ns``.
    - A delayed market-data feed book reflecting events up to
      ``current_ts_ns - feed_latency_ns`` so ``get_snapshot()`` strictly respects
      downlink ``feed_latency_ns`` with zero look-ahead.
    - Pending in-flight strategy orders arriving at
      ``submit_ts_ns + order_latency_ns`` (plus optional deterministic jitter).
    """

    def __init__(
        self,
        tick_size: float = 0.1,
        queue_model_id: int | np.int8 | str = QUEUE_MODEL_PROB_POWER,
        queue_power_alpha: float = 2.0,
        order_latency_ns: int = 0,
        feed_latency_ns: int = 0,
        latency_jitter_ns: int = 0,
        seed: int = 42,
    ) -> None:
        if tick_size <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {tick_size}")
        if order_latency_ns < 0:
            raise ValueError(f"order_latency_ns must be >= 0, got {order_latency_ns}")
        if feed_latency_ns < 0:
            raise ValueError(f"feed_latency_ns must be >= 0, got {feed_latency_ns}")
        if latency_jitter_ns < 0:
            raise ValueError(f"latency_jitter_ns must be >= 0, got {latency_jitter_ns}")

        self.tick_size = float(tick_size)
        self.queue_model_id = _resolve_queue_model_id(queue_model_id)
        self.queue_power_alpha = float(queue_power_alpha)
        self.order_latency_ns = int(order_latency_ns)
        self.feed_latency_ns = int(feed_latency_ns)
        self.latency_jitter_ns = int(latency_jitter_ns)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self._events = np.empty(0, dtype=LOB_EVENT_DTYPE)
        self._n_events = 0

        self._base_tick = 0
        self._n_ticks = 1
        self._bid_depth = np.zeros(1, dtype=np.float64)
        self._ask_depth = np.zeros(1, dtype=np.float64)
        self._bid_strat_cnt = np.zeros(1, dtype=np.int32)
        self._ask_strat_cnt = np.zeros(1, dtype=np.int32)
        self._best_bid_idx = -1
        self._best_ask_idx = 1
        self._exch_e_idx = 0

        self._feed_bid_depth = np.zeros(1, dtype=np.float64)
        self._feed_ask_depth = np.zeros(1, dtype=np.float64)
        self._feed_best_bid_idx = -1
        self._feed_best_ask_idx = 1
        self._feed_e_idx = 0
        self._pending_feed_taker_fills: list[tuple[int, int, int, float]] = []

        self._init_ts_ns = 0
        self.current_ts_ns = 0
        self.observed_ts_ns = 0

        self._next_order_id = 1
        self._next_seq = 0
        self._pending_orders: list[tuple[int, int, int, int, int, int, int, float, int]] = []
        self._order_id_to_orig_idx: dict[int, int] = {}

        self._act_cap = 256
        self._alloc_order_arrays(self._act_cap)
        self._n_live = 0
        self._n_live_bid = 0
        self._n_live_ask = 0
        self._n_act_used = 0
        self._n_orders_submitted = 0
        self._fills_history: list[np.ndarray] = []

    def _alloc_order_arrays(self, cap: int) -> None:
        self._act_cap = cap
        self._act_orig_idx = np.empty(cap, dtype=np.int64)
        self._act_order_id = np.empty(cap, dtype=np.int64)
        self._act_side = np.empty(cap, dtype=np.int8)
        self._act_price_tick = np.empty(cap, dtype=np.int64)
        self._act_rem_qty = np.empty(cap, dtype=np.float64)
        self._act_ahead_qty = np.empty(cap, dtype=np.float64)
        self._act_alive = np.zeros(cap, dtype=np.int8)
        self._live_slots = np.empty(cap, dtype=np.int64)
        self._order_status = np.full(cap, ORDER_STATUS_NEW, dtype=np.int8)

    def _ensure_order_capacity(self, needed: int) -> None:
        if needed <= self._act_cap:
            return
        new_cap = self._act_cap
        while new_cap < needed:
            new_cap *= 2
        old_cap = self._act_cap

        def _resize(arr: np.ndarray, fill_val: Any = None) -> np.ndarray:
            out = np.empty(new_cap, dtype=arr.dtype)
            out[:old_cap] = arr
            if fill_val is not None:
                out[old_cap:] = fill_val
            return out

        self._act_orig_idx = _resize(self._act_orig_idx)
        self._act_order_id = _resize(self._act_order_id)
        self._act_side = _resize(self._act_side)
        self._act_price_tick = _resize(self._act_price_tick)
        self._act_rem_qty = _resize(self._act_rem_qty)
        self._act_ahead_qty = _resize(self._act_ahead_qty)
        self._act_alive = _resize(self._act_alive, np.int8(0))
        self._live_slots = _resize(self._live_slots)
        self._order_status = _resize(self._order_status, ORDER_STATUS_NEW)
        self._act_cap = new_cap

    def reset(
        self,
        events: np.ndarray,
        start_idx: int = 0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Reset environment state on an event stream starting at ``start_idx``."""
        ev = np.ascontiguousarray(events, dtype=LOB_EVENT_DTYPE)
        n_ev = len(ev)
        if start_idx < 0 or start_idx > n_ev:
            raise ValueError(f"start_idx must be in [0, {n_ev}], got {start_idx}")

        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        self._events = ev
        self._n_events = n_ev

        base_tick, n_ticks = _compute_tick_bounds(ev, None, pad=512, use_njit=True)
        self._base_tick = base_tick
        self._n_ticks = n_ticks
        self._bid_depth = np.zeros(n_ticks, dtype=np.float64)
        self._ask_depth = np.zeros(n_ticks, dtype=np.float64)
        self._bid_strat_cnt = np.zeros(n_ticks, dtype=np.int32)
        self._ask_strat_cnt = np.zeros(n_ticks, dtype=np.int32)
        self._best_bid_idx = -1
        self._best_ask_idx = n_ticks
        self._exch_e_idx = 0

        self._feed_bid_depth = np.zeros(n_ticks, dtype=np.float64)
        self._feed_ask_depth = np.zeros(n_ticks, dtype=np.float64)
        self._feed_best_bid_idx = -1
        self._feed_best_ask_idx = n_ticks
        self._feed_e_idx = 0
        self._pending_feed_taker_fills = []

        self._next_order_id = 1
        self._next_seq = 0
        self._pending_orders = []
        self._order_id_to_orig_idx = {}
        self._alloc_order_arrays(256)
        self._n_live = 0
        self._n_live_bid = 0
        self._n_live_ask = 0
        self._n_act_used = 0
        self._n_orders_submitted = 0
        self._fills_history = []

        if n_ev == 0:
            self._init_ts_ns = 0
            self.current_ts_ns = 0
            self.observed_ts_ns = 0
            return self.get_snapshot()

        if start_idx > 0:
            new_e, bb, ba = _advance_book_only_njit(
                self._events,
                np.int64(0),
                np.int64(start_idx),
                np.int64(0),
                np.int8(0),
                self._bid_depth,
                self._ask_depth,
                np.int64(base_tick),
                np.int64(n_ticks),
                np.int64(-1),
                np.int64(n_ticks),
            )
            self._exch_e_idx = int(new_e)
            self._best_bid_idx = int(bb)
            self._best_ask_idx = int(ba)
            self.current_ts_ns = int(self._events[start_idx - 1]["ts_ns"])
            self._init_ts_ns = int(self._events[0]["ts_ns"])

            if self.feed_latency_ns == 0:
                self._feed_bid_depth[:] = self._bid_depth
                self._feed_ask_depth[:] = self._ask_depth
                self._feed_best_bid_idx = self._best_bid_idx
                self._feed_best_ask_idx = self._best_ask_idx
                self._feed_e_idx = self._exch_e_idx
                self.observed_ts_ns = self.current_ts_ns
            else:
                raw_feed_cutoff = self.current_ts_ns - self.feed_latency_ns
                if raw_feed_cutoff < self._init_ts_ns:
                    init_end = 0
                    while (
                        init_end < start_idx
                        and int(self._events[init_end]["ts_ns"]) == self._init_ts_ns
                        and int(self._events[init_end]["event_type"]) != int(EVENT_TRADE_MARKET)
                    ):
                        init_end += 1
                    f_e, f_bb, f_ba = _advance_book_only_njit(
                        self._events,
                        np.int64(0),
                        np.int64(init_end),
                        np.int64(0),
                        np.int8(0),
                        self._feed_bid_depth,
                        self._feed_ask_depth,
                        np.int64(base_tick),
                        np.int64(n_ticks),
                        np.int64(-1),
                        np.int64(n_ticks),
                    )
                else:
                    f_e, f_bb, f_ba = _advance_book_only_njit(
                        self._events,
                        np.int64(0),
                        np.int64(start_idx),
                        np.int64(raw_feed_cutoff),
                        np.int8(1),
                        self._feed_bid_depth,
                        self._feed_ask_depth,
                        np.int64(base_tick),
                        np.int64(n_ticks),
                        np.int64(-1),
                        np.int64(n_ticks),
                    )
                self._feed_e_idx = int(f_e)
                self._feed_best_bid_idx = int(f_bb)
                self._feed_best_ask_idx = int(f_ba)
                self.observed_ts_ns = max(self._init_ts_ns, raw_feed_cutoff)
        else:
            t0 = int(self._events[0]["ts_ns"])
            init_end = 0
            while (
                init_end < n_ev
                and int(self._events[init_end]["ts_ns"]) == t0
                and int(self._events[init_end]["event_type"]) != int(EVENT_TRADE_MARKET)
            ):
                init_end += 1

            if init_end > 0:
                new_e, bb, ba = _advance_book_only_njit(
                    self._events,
                    np.int64(0),
                    np.int64(init_end),
                    np.int64(0),
                    np.int8(0),
                    self._bid_depth,
                    self._ask_depth,
                    np.int64(base_tick),
                    np.int64(n_ticks),
                    np.int64(-1),
                    np.int64(n_ticks),
                )
                self._exch_e_idx = int(new_e)
                self._best_bid_idx = int(bb)
                self._best_ask_idx = int(ba)
                self._feed_bid_depth[:] = self._bid_depth
                self._feed_ask_depth[:] = self._ask_depth
                self._feed_best_bid_idx = self._best_bid_idx
                self._feed_best_ask_idx = self._best_ask_idx
                self._feed_e_idx = self._exch_e_idx
                self._init_ts_ns = t0
                self.current_ts_ns = t0
                self.observed_ts_ns = t0
            else:
                self._init_ts_ns = t0 - 1
                self.current_ts_ns = t0 - 1
                self.observed_ts_ns = t0 - 1

        return self.get_snapshot()

    def _draw_order_latency_ns(self) -> int:
        if self.latency_jitter_ns == 0:
            return self.order_latency_ns
        val = self.order_latency_ns + float(self._rng.normal(0.0, self.latency_jitter_ns))
        return max(0, int(round(val)))

    def submit_order(
        self,
        order_type: int | np.int8,
        side: int | np.int8,
        price_tick: int,
        qty: float,
        target_order_id: int = -1,
    ) -> int:
        """Submit a strategy order at ``current_ts_ns`` (arrives after ``order_latency_ns``)."""
        oid = self._next_order_id
        self._next_order_id += 1
        orig_idx = self._n_orders_submitted
        self._n_orders_submitted += 1
        self._ensure_order_capacity(max(self._n_orders_submitted, self._n_act_used + 16))
        self._order_id_to_orig_idx[oid] = orig_idx

        lat_ns = self._draw_order_latency_ns()
        arrival_ts = self.current_ts_ns + lat_ns
        seq = self._next_seq
        self._next_seq += 1

        self._pending_orders.append(
            (
                arrival_ts,
                seq,
                orig_idx,
                oid,
                int(order_type),
                int(side),
                int(price_tick),
                float(qty),
                int(target_order_id),
            )
        )
        return oid

    def cancel_all_open(self) -> list[int]:
        """Submit cancel orders (respecting ``order_latency_ns``) for all open/pending limit orders."""
        targets: list[int] = []
        seen: set[int] = set()

        for li in range(self._n_live):
            slot = int(self._live_slots[li])
            oid = int(self._act_order_id[slot])
            if oid not in seen:
                seen.add(oid)
                targets.append(oid)

        for item in self._pending_orders:
            _, _, _, oid, otype, _, _, _, _ = item
            if otype == int(ORDER_TYPE_LIMIT) and oid not in seen:
                seen.add(oid)
                targets.append(oid)

        cancel_ids: list[int] = []
        for tid in targets:
            cid = self.submit_order(
                ORDER_TYPE_CANCEL,
                SIDE_BID,
                0,
                0.0,
                target_order_id=tid,
            )
            cancel_ids.append(cid)
        return cancel_ids

    def _apply_delayed_taker_fills_to_feed(self, feed_cutoff_ts: int) -> None:
        if not self._pending_feed_taker_fills:
            return
        remaining: list[tuple[int, int, int, float]] = []
        for fts, fside, fprice, fqty in self._pending_feed_taker_fills:
            if fts <= feed_cutoff_ts:
                idx = fprice - self._base_tick
                if 0 <= idx < self._n_ticks:
                    if fside == int(SIDE_BID):
                        new_q = self._feed_ask_depth[idx] - fqty
                        if new_q <= QTY_EPS:
                            new_q = 0.0
                        self._feed_ask_depth[idx] = new_q
                        if new_q == 0.0 and idx == self._feed_best_ask_idx:
                            while (
                                self._feed_best_ask_idx < self._n_ticks
                                and self._feed_ask_depth[self._feed_best_ask_idx] <= 0.0
                            ):
                                self._feed_best_ask_idx += 1
                    else:
                        new_q = self._feed_bid_depth[idx] - fqty
                        if new_q <= QTY_EPS:
                            new_q = 0.0
                        self._feed_bid_depth[idx] = new_q
                        if new_q == 0.0 and idx == self._feed_best_bid_idx:
                            while (
                                self._feed_best_bid_idx >= 0
                                and self._feed_bid_depth[self._feed_best_bid_idx] <= 0.0
                            ):
                                self._feed_best_bid_idx -= 1
            else:
                remaining.append((fts, fside, fprice, fqty))
        self._pending_feed_taker_fills = remaining

    def advance_to(self, target_ts_ns: int) -> np.ndarray:
        """Advance exchange matching up to ``target_ts_ns`` and return new fills."""
        t_ns = int(target_ts_ns)
        if t_ns < self.current_ts_ns:
            raise ValueError(
                f"target_ts_ns ({t_ns}) cannot move backwards below current_ts_ns ({self.current_ts_ns})"
            )

        due: list[tuple[int, int, int, int, int, int, int, float, int]] = []
        still_pending: list[tuple[int, int, int, int, int, int, int, float, int]] = []
        for item in self._pending_orders:
            if item[0] <= t_ns:
                due.append(item)
            else:
                still_pending.append(item)
        self._pending_orders = still_pending

        n_due = len(due)
        if n_due > 0:
            due.sort(key=lambda x: (x[0], x[1]))
            self._ensure_order_capacity(
                max(self._n_orders_submitted, self._n_act_used + n_due + 16)
            )
            ord_arrival = np.array([x[0] for x in due], dtype=np.int64)
            ord_orig_idx = np.array([x[2] for x in due], dtype=np.int64)
            ord_id = np.array([x[3] for x in due], dtype=np.int64)
            ord_type = np.array([x[4] for x in due], dtype=np.int8)
            ord_side = np.array([x[5] for x in due], dtype=np.int8)
            ord_price = np.array([x[6] for x in due], dtype=np.int64)
            ord_qty = np.array([x[7] for x in due], dtype=np.float64)
            ord_target = np.array([x[8] for x in due], dtype=np.int64)
        else:
            ord_arrival = np.empty(0, dtype=np.int64)
            ord_orig_idx = np.empty(0, dtype=np.int64)
            ord_id = np.empty(0, dtype=np.int64)
            ord_type = np.empty(0, dtype=np.int8)
            ord_side = np.empty(0, dtype=np.int8)
            ord_price = np.empty(0, dtype=np.int64)
            ord_qty = np.empty(0, dtype=np.float64)
            ord_target = np.empty(0, dtype=np.int64)

        (
            new_e_idx,
            new_bb,
            new_ba,
            new_n_live,
            new_n_live_bid,
            new_n_live_ask,
            new_n_act_used,
            fill_ts,
            fill_oid,
            fill_side,
            fill_price,
            fill_qty,
            fill_maker,
            n_fills,
        ) = _step_matching_njit(
            self._events,
            np.int64(self._exch_e_idx),
            np.int64(self._n_events),
            np.int64(t_ns),
            np.int8(1),
            ord_arrival,
            ord_orig_idx,
            ord_id,
            ord_type,
            ord_side,
            ord_price,
            ord_qty,
            ord_target,
            np.int64(n_due),
            self._bid_depth,
            self._ask_depth,
            self._bid_strat_cnt,
            self._ask_strat_cnt,
            np.int64(self._base_tick),
            np.int64(self._n_ticks),
            np.int64(self._best_bid_idx),
            np.int64(self._best_ask_idx),
            self._act_orig_idx,
            self._act_order_id,
            self._act_side,
            self._act_price_tick,
            self._act_rem_qty,
            self._act_ahead_qty,
            self._act_alive,
            self._live_slots,
            np.int64(self._n_live),
            np.int64(self._n_live_bid),
            np.int64(self._n_live_ask),
            np.int64(self._n_act_used),
            self._order_status,
            self.queue_model_id,
            self.queue_power_alpha,
        )

        self._exch_e_idx = int(new_e_idx)
        self._best_bid_idx = int(new_bb)
        self._best_ask_idx = int(new_ba)
        self._n_live = int(new_n_live)
        self._n_live_bid = int(new_n_live_bid)
        self._n_live_ask = int(new_n_live_ask)
        self._n_act_used = int(new_n_act_used)
        self.current_ts_ns = t_ns

        fills = _pack_fills(
            fill_ts, fill_oid, fill_side, fill_price, fill_qty, fill_maker, int(n_fills)
        )
        if len(fills) > 0:
            self._fills_history.append(fills)
            if self.feed_latency_ns > 0:
                for i in range(len(fills)):
                    if int(fills["is_maker"][i]) == 0:
                        self._pending_feed_taker_fills.append(
                            (
                                int(fills["ts_ns"][i]),
                                int(fills["side"][i]),
                                int(fills["price_tick"][i]),
                                float(fills["qty"][i]),
                            )
                        )

        if self.feed_latency_ns == 0:
            self.observed_ts_ns = self.current_ts_ns
        else:
            raw_feed_cutoff = self.current_ts_ns - self.feed_latency_ns
            f_e, f_bb, f_ba = _advance_book_only_njit(
                self._events,
                np.int64(self._feed_e_idx),
                np.int64(self._exch_e_idx),
                np.int64(raw_feed_cutoff),
                np.int8(1),
                self._feed_bid_depth,
                self._feed_ask_depth,
                np.int64(self._base_tick),
                np.int64(self._n_ticks),
                np.int64(self._feed_best_bid_idx),
                np.int64(self._feed_best_ask_idx),
            )
            self._feed_e_idx = int(f_e)
            self._feed_best_bid_idx = int(f_bb)
            self._feed_best_ask_idx = int(f_ba)
            self._apply_delayed_taker_fills_to_feed(raw_feed_cutoff)
            self.observed_ts_ns = max(self._init_ts_ns, raw_feed_cutoff)

        return fills

    def get_snapshot(self, n_levels: int = 5) -> dict[str, Any]:
        """Return observed L2 book snapshot respecting ``feed_latency_ns``."""
        if n_levels <= 0:
            raise ValueError(f"n_levels must be > 0, got {n_levels}")

        if self.feed_latency_ns == 0:
            b_arr = self._bid_depth
            a_arr = self._ask_depth
            bb_idx = self._best_bid_idx
            ba_idx = self._best_ask_idx
        else:
            b_arr = self._feed_bid_depth
            a_arr = self._feed_ask_depth
            bb_idx = self._feed_best_bid_idx
            ba_idx = self._feed_best_ask_idx

        bid_depths = np.zeros(n_levels, dtype=np.float64)
        ask_depths = np.zeros(n_levels, dtype=np.float64)

        lvl = 0
        k = bb_idx
        while k >= 0 and lvl < n_levels:
            q = b_arr[k]
            if q > QTY_EPS:
                bid_depths[lvl] = q
                lvl += 1
            k -= 1

        lvl = 0
        k = ba_idx
        while k < self._n_ticks and lvl < n_levels:
            q = a_arr[k]
            if q > QTY_EPS:
                ask_depths[lvl] = q
                lvl += 1
            k += 1

        best_bid_tick = int(self._base_tick + bb_idx) if bb_idx >= 0 else -1
        best_ask_tick = int(self._base_tick + ba_idx) if ba_idx < self._n_ticks else -1

        if best_bid_tick >= 0 and best_ask_tick >= 0:
            mid_price = 0.5 * (best_bid_tick + best_ask_tick) * self.tick_size
            spread_ticks = best_ask_tick - best_bid_tick
        else:
            mid_price = float("nan")
            spread_ticks = -1

        b_sum = float(bid_depths.sum())
        a_sum = float(ask_depths.sum())
        tot = b_sum + a_sum
        imbalance = (b_sum - a_sum) / tot if tot > QTY_EPS else 0.0

        return {
            "best_bid_tick": best_bid_tick,
            "best_ask_tick": best_ask_tick,
            "mid_price": float(mid_price),
            "spread_ticks": int(spread_ticks),
            "bid_depths": bid_depths,
            "ask_depths": ask_depths,
            "imbalance": float(imbalance),
            "observed_ts_ns": int(self.observed_ts_ns),
        }

    def get_order_status(self, order_id: int) -> np.int8:
        """Return current ``ORDER_STATUS_*`` for a submitted ``order_id``."""
        orig_idx = self._order_id_to_orig_idx[order_id]
        return np.int8(self._order_status[orig_idx])

    @property
    def open_orders(self) -> list[dict[str, Any]]:
        """List of currently active resting orders on the exchange book."""
        out: list[dict[str, Any]] = []
        for li in range(self._n_live):
            slot = int(self._live_slots[li])
            out.append(
                {
                    "order_id": int(self._act_order_id[slot]),
                    "side": np.int8(self._act_side[slot]),
                    "price_tick": int(self._act_price_tick[slot]),
                    "rem_qty": float(self._act_rem_qty[slot]),
                    "ahead_qty": float(self._act_ahead_qty[slot]),
                }
            )
        return out

    @property
    def all_fills(self) -> np.ndarray:
        """Concatenated fills across all ``advance_to`` steps since ``reset``."""
        if not self._fills_history:
            return np.empty(0, dtype=FILL_RECORD_DTYPE)
        return np.concatenate(self._fills_history)

    @property
    def is_done(self) -> bool:
        """True when all market events and pending orders have been processed."""
        return self._exch_e_idx >= self._n_events and len(self._pending_orders) == 0
