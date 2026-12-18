"""Hybrid calibrated L2 LOB event stream simulator (Numba-accelerated).

SIMULATION DISCLOSURE:
    The generated L2 limit-order additions and cancellations are SIMULATED
    (calibrated on real Binance `aggTrades` and `bookDepth`), while market
    trade events replay real Binance `aggTrades` timestamps, prices, quantities,
    and aggressor sides verbatim.

Conforms strictly to `LOB_EVENT_DTYPE` in `alphalob.schema`.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
import polars as pl

from alphalob.data.calibrate import SimulatorParams
from alphalob.data.crypto import clean_aggtrades
from alphalob.schema import (
    CRYPTO_TRADES_SCHEMA,
    EVENT_LIMIT_ADD,
    EVENT_LIMIT_CANCEL,
    EVENT_SNAPSHOT_RESET,
    EVENT_TRADE_MARKET,
    LOB_EVENT_DTYPE,
    SIDE_ASK,
    SIDE_BID,
    validate_polars_schema,
)


@nb.njit(cache=True)
def _splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Deterministic, self-contained SplitMix64 PRNG step (no global state mutation)."""
    state = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = state
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    z = np.uint64(z ^ (z >> np.uint64(31)))
    return state, z


@nb.njit(cache=True)
def _next_uniform(state: np.uint64) -> tuple[np.uint64, float]:
    """Return a uniform float64 strictly in (0, 1)."""
    state, r = _splitmix64(state)
    # Use top 53 bits for full double precision, shifted away from 0.0 and 1.0
    u = ((r >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)
    return state, u


@nb.njit(cache=True)
def _next_exp(state: np.uint64, mean: float) -> tuple[np.uint64, float]:
    """Sample from Exponential(mean) bounded away from 0."""
    state, u = _next_uniform(state)
    val = -mean * math.log(u)
    lo = 0.01 * mean
    hi = 6.0 * mean
    if val < lo:
        val = lo
    elif val > hi:
        val = hi
    return state, val


@nb.njit(cache=True)
def _next_poisson(state: np.uint64, lam: float, max_cap: int) -> tuple[np.uint64, int]:
    """Sample from Poisson(lam) using Knuth's algorithm, capped at `max_cap`."""
    if lam <= 0.0:
        return state, 0
    if lam > float(max_cap) * 2.0:
        return state, max_cap
    exp_neg_lam = math.exp(-lam)
    k = 0
    p = 1.0
    while k < max_cap:
        state, u = _next_uniform(state)
        p *= u
        if p <= exp_neg_lam:
            break
        k += 1
    return state, k


@nb.njit(cache=True)
def _grow_buffers(
    ts_buf: np.ndarray,
    etype_buf: np.ndarray,
    side_buf: np.ndarray,
    ptick_buf: np.ndarray,
    qty_buf: np.ndarray,
    min_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Double output buffer capacity to at least `min_cap`."""
    old_cap = ts_buf.shape[0]
    new_cap = old_cap * 2
    while new_cap < min_cap:
        new_cap *= 2

    new_ts = np.empty(new_cap, dtype=np.int64)
    new_et = np.empty(new_cap, dtype=np.int8)
    new_sd = np.empty(new_cap, dtype=np.int8)
    new_pt = np.empty(new_cap, dtype=np.int64)
    new_qt = np.empty(new_cap, dtype=np.float64)

    new_ts[:old_cap] = ts_buf
    new_et[:old_cap] = etype_buf
    new_sd[:old_cap] = side_buf
    new_pt[:old_cap] = ptick_buf
    new_qt[:old_cap] = qty_buf
    return new_ts, new_et, new_sd, new_pt, new_qt


@nb.njit(cache=True)
def _insertion_sort_slice(
    ts_buf: np.ndarray,
    etype_buf: np.ndarray,
    side_buf: np.ndarray,
    ptick_buf: np.ndarray,
    qty_buf: np.ndarray,
    start: int,
    end: int,
) -> None:
    """In-place stable insertion sort by `ts_ns` on `[start, end)`."""
    for i in range(start + 1, end):
        key_ts = ts_buf[i]
        key_et = etype_buf[i]
        key_sd = side_buf[i]
        key_pt = ptick_buf[i]
        key_qt = qty_buf[i]
        j = i - 1
        while j >= start and ts_buf[j] > key_ts:
            ts_buf[j + 1] = ts_buf[j]
            etype_buf[j + 1] = etype_buf[j]
            side_buf[j + 1] = side_buf[j]
            ptick_buf[j + 1] = ptick_buf[j]
            qty_buf[j + 1] = qty_buf[j]
            j -= 1
        ts_buf[j + 1] = key_ts
        etype_buf[j + 1] = key_et
        side_buf[j + 1] = key_sd
        ptick_buf[j + 1] = key_pt
        qty_buf[j + 1] = key_qt


@nb.njit(cache=True)
def _simulate_lob_events_numba(
    trade_ts_ns: np.ndarray,
    trade_price_tick: np.ndarray,
    trade_qty: np.ndarray,
    trade_side: np.ndarray,
    initial_level_qty: np.ndarray,
    lambda_k: np.ndarray,
    theta: float,
    base_spread_ticks: int,
    order_size_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate hybrid L2 event stream anchored to real trades.

    Returns 5 trimmed/allocated arrays plus exact event count.
    """
    n_trades = trade_ts_ns.shape[0]
    n_levels = initial_level_qty.shape[0]

    # Deterministic initial SplitMix64 state (works for any signed int64 seed)
    rng_state = np.uint64(seed) ^ np.uint64(0xA0761D6478BD642F)

    init_cap = max(1024, n_trades * 12 + 2 * n_levels + 16)
    ts_buf = np.empty(init_cap, dtype=np.int64)
    etype_buf = np.empty(init_cap, dtype=np.int8)
    side_buf = np.empty(init_cap, dtype=np.int8)
    ptick_buf = np.empty(init_cap, dtype=np.int64)
    qty_buf = np.empty(init_cap, dtype=np.float64)
    count = 0

    ev_reset = np.int8(EVENT_SNAPSHOT_RESET)
    ev_add = np.int8(EVENT_LIMIT_ADD)
    ev_cancel = np.int8(EVENT_LIMIT_CANCEL)
    ev_trade = np.int8(EVENT_TRADE_MARKET)
    s_bid = np.int8(SIDE_BID)
    s_ask = np.int8(SIDE_ASK)

    # Anchor initial book around the first real trade
    t0 = trade_ts_ns[0]
    p0 = trade_price_tick[0]
    if trade_side[0] == s_bid:
        best_ask = p0 if p0 > base_spread_ticks else 1 + base_spread_ticks
        best_bid = best_ask - base_spread_ticks
    else:
        best_bid = p0 if p0 >= 1 else 1
        best_ask = best_bid + base_spread_ticks

    bid_qty = np.zeros(n_levels, dtype=np.float64)
    ask_qty = np.zeros(n_levels, dtype=np.float64)
    new_bid_qty = np.zeros(n_levels, dtype=np.float64)
    new_ask_qty = np.zeros(n_levels, dtype=np.float64)

    # Emit EVENT_SNAPSHOT_RESET (clears book & sets bid level k=0) + remaining initial EVENT_LIMIT_ADD
    # Contract matches alphalob.engine.lob_engine: EVENT_SNAPSHOT_RESET clears book AND adds qty at (side, price_tick).
    if count + 2 * n_levels > ts_buf.shape[0]:
        ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
            ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + 2 * n_levels
        )
    q0_init = initial_level_qty[0]
    ts_buf[count] = t0
    etype_buf[count] = ev_reset
    side_buf[count] = s_bid
    ptick_buf[count] = best_bid
    qty_buf[count] = q0_init
    count += 1
    bid_qty[0] = q0_init

    for k in range(n_levels):
        q_init = initial_level_qty[k]
        if k >= 1:
            b_tick = best_bid - k
            if b_tick >= 1:
                ts_buf[count] = t0
                etype_buf[count] = ev_add
                side_buf[count] = s_bid
                ptick_buf[count] = b_tick
                qty_buf[count] = q_init
                count += 1
                bid_qty[k] = q_init
        a_tick = best_ask + k
        ts_buf[count] = t0
        etype_buf[count] = ev_add
        side_buf[count] = s_ask
        ptick_buf[count] = a_tick
        qty_buf[count] = q_init
        count += 1
        ask_qty[k] = q_init

    # Precompute level-specific order size scale so E[add vol/s] = lambda_k, E[cancel vol/s] = theta * q_k
    lvl_scale = np.empty(n_levels, dtype=np.float64)
    for k in range(n_levels):
        half_q = 0.5 * initial_level_qty[k]
        sc = order_size_scale if order_size_scale < half_q else half_q
        if sc < 1e-6:
            sc = 1e-6
        lvl_scale[k] = sc

    for i in range(n_trades):
        t_curr = trade_ts_ns[i]

        # 1. Simulate Poisson limit additions and proportional cancellations between trades
        if i > 0:
            t_prev = trade_ts_ns[i - 1]
            dt_ns = t_curr - t_prev
            if dt_ns > 0:
                dt_sec = float(dt_ns) * 1e-9
                dt_eff = dt_sec if dt_sec < 2.0 else 2.0
                bg_start = count

                for k in range(n_levels):
                    sc = lvl_scale[k]
                    min_keep = 0.1 * initial_level_qty[k]
                    mu_add = (lambda_k[k] / sc) * dt_eff

                    # --- Bid side level k ---
                    b_tick = best_bid - k
                    if b_tick >= 1:
                        # Snapshot pre-interval cancellable depth so sorted timestamps
                        # can NEVER cancel liquidity before a same-interval add arrives.
                        pre_bid_q = bid_qty[k]
                        bid_avail = pre_bid_q - min_keep

                        rng_state, n_add = _next_poisson(rng_state, mu_add, 4)
                        if count + n_add > ts_buf.shape[0]:
                            ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
                                ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + n_add + 64
                            )
                        for _ in range(n_add):
                            rng_state, u_t = _next_uniform(rng_state)
                            ev_ts = t_prev + np.int64(u_t * float(dt_ns))
                            if ev_ts < t_prev:
                                ev_ts = t_prev
                            elif ev_ts > t_curr:
                                ev_ts = t_curr
                            rng_state, sz = _next_exp(rng_state, sc)
                            ts_buf[count] = ev_ts
                            etype_buf[count] = ev_add
                            side_buf[count] = s_bid
                            ptick_buf[count] = b_tick
                            qty_buf[count] = sz
                            count += 1
                            bid_qty[k] += sz

                        if bid_avail > 1e-9:
                            mu_can = (theta * pre_bid_q / sc) * dt_eff
                            rng_state, n_can = _next_poisson(rng_state, mu_can, 4)
                            if count + n_can > ts_buf.shape[0]:
                                ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
                                    ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + n_can + 64
                                )
                            for _ in range(n_can):
                                if bid_avail <= 1e-9:
                                    break
                                rng_state, sz = _next_exp(rng_state, sc)
                                if sz > bid_avail:
                                    sz = bid_avail
                                if sz > 1e-9:
                                    rng_state, u_t = _next_uniform(rng_state)
                                    ev_ts = t_prev + np.int64(u_t * float(dt_ns))
                                    if ev_ts < t_prev:
                                        ev_ts = t_prev
                                    elif ev_ts > t_curr:
                                        ev_ts = t_curr
                                    ts_buf[count] = ev_ts
                                    etype_buf[count] = ev_cancel
                                    side_buf[count] = s_bid
                                    ptick_buf[count] = b_tick
                                    qty_buf[count] = sz
                                    count += 1
                                    bid_qty[k] -= sz
                                    bid_avail -= sz

                    # --- Ask side level k ---
                    a_tick = best_ask + k
                    pre_ask_q = ask_qty[k]
                    ask_avail = pre_ask_q - min_keep

                    rng_state, n_add = _next_poisson(rng_state, mu_add, 4)
                    if count + n_add > ts_buf.shape[0]:
                        ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
                            ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + n_add + 64
                        )
                    for _ in range(n_add):
                        rng_state, u_t = _next_uniform(rng_state)
                        ev_ts = t_prev + np.int64(u_t * float(dt_ns))
                        if ev_ts < t_prev:
                            ev_ts = t_prev
                        elif ev_ts > t_curr:
                            ev_ts = t_curr
                        rng_state, sz = _next_exp(rng_state, sc)
                        ts_buf[count] = ev_ts
                        etype_buf[count] = ev_add
                        side_buf[count] = s_ask
                        ptick_buf[count] = a_tick
                        qty_buf[count] = sz
                        count += 1
                        ask_qty[k] += sz

                    if ask_avail > 1e-9:
                        mu_can = (theta * pre_ask_q / sc) * dt_eff
                        rng_state, n_can = _next_poisson(rng_state, mu_can, 4)
                        if count + n_can > ts_buf.shape[0]:
                            ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
                                ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + n_can + 64
                            )
                        for _ in range(n_can):
                            if ask_avail <= 1e-9:
                                break
                            rng_state, sz = _next_exp(rng_state, sc)
                            if sz > ask_avail:
                                sz = ask_avail
                            if sz > 1e-9:
                                rng_state, u_t = _next_uniform(rng_state)
                                ev_ts = t_prev + np.int64(u_t * float(dt_ns))
                                if ev_ts < t_prev:
                                    ev_ts = t_prev
                                elif ev_ts > t_curr:
                                    ev_ts = t_curr
                                ts_buf[count] = ev_ts
                                etype_buf[count] = ev_cancel
                                side_buf[count] = s_ask
                                ptick_buf[count] = a_tick
                                qty_buf[count] = sz
                                count += 1
                                ask_qty[k] -= sz
                                ask_avail -= sz

                if count - bg_start > 1:
                    _insertion_sort_slice(
                        ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, bg_start, count
                    )

        # 2. Re-anchor book smoothly to current real trade price so the book never drifts or crosses
        p_i = trade_price_tick[i]
        s_i = trade_side[i]
        q_i = trade_qty[i]

        if s_i == s_bid:
            new_ask = p_i if p_i > base_spread_ticks else 1 + base_spread_ticks
            new_bid = new_ask - base_spread_ticks
        else:
            new_bid = p_i if p_i >= 1 else 1
            new_ask = new_bid + base_spread_ticks

        shift = new_bid - best_bid
        if shift != 0:
            # Worst-case 4 * n_levels events (cancels + adds for both sides)
            if count + 4 * n_levels + 8 > ts_buf.shape[0]:
                ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
                    ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + 4 * n_levels + 64
                )
            for k in range(n_levels):
                new_bid_qty[k] = 0.0
                new_ask_qty[k] = 0.0

            if shift > 0:
                # Price moved UP: cancel crossed asks (k < shift) & far bids (k >= n_levels - shift)
                cut_a = shift if shift < n_levels else n_levels
                for k in range(cut_a):
                    if ask_qty[k] > 1e-12:
                        ts_buf[count] = t_curr
                        etype_buf[count] = ev_cancel
                        side_buf[count] = s_ask
                        ptick_buf[count] = best_ask + k
                        qty_buf[count] = ask_qty[k]
                        count += 1
                for k in range(cut_a, n_levels):
                    new_ask_qty[k - shift] = ask_qty[k]

                keep_b = n_levels - shift if shift < n_levels else 0
                for k in range(keep_b, n_levels):
                    b_tick = best_bid - k
                    if b_tick >= 1 and bid_qty[k] > 1e-12:
                        ts_buf[count] = t_curr
                        etype_buf[count] = ev_cancel
                        side_buf[count] = s_bid
                        ptick_buf[count] = b_tick
                        qty_buf[count] = bid_qty[k]
                        count += 1
                for k in range(keep_b):
                    new_bid_qty[k + shift] = bid_qty[k]

                # Add newly exposed near bids & far asks
                add_b = shift if shift < n_levels else n_levels
                for k in range(add_b):
                    nb_tick = new_bid - k
                    if nb_tick >= 1:
                        q_add = initial_level_qty[k]
                        ts_buf[count] = t_curr
                        etype_buf[count] = ev_add
                        side_buf[count] = s_bid
                        ptick_buf[count] = nb_tick
                        qty_buf[count] = q_add
                        count += 1
                        new_bid_qty[k] = q_add

                start_a = n_levels - shift if shift < n_levels else 0
                for k in range(start_a, n_levels):
                    q_add = initial_level_qty[k]
                    ts_buf[count] = t_curr
                    etype_buf[count] = ev_add
                    side_buf[count] = s_ask
                    ptick_buf[count] = new_ask + k
                    qty_buf[count] = q_add
                    count += 1
                    new_ask_qty[k] = q_add
            else:
                # Price moved DOWN by d = -shift
                d = -shift
                cut_b = d if d < n_levels else n_levels
                for k in range(cut_b):
                    b_tick = best_bid - k
                    if b_tick >= 1 and bid_qty[k] > 1e-12:
                        ts_buf[count] = t_curr
                        etype_buf[count] = ev_cancel
                        side_buf[count] = s_bid
                        ptick_buf[count] = b_tick
                        qty_buf[count] = bid_qty[k]
                        count += 1
                for k in range(cut_b, n_levels):
                    new_bid_qty[k - d] = bid_qty[k]

                keep_a = n_levels - d if d < n_levels else 0
                for k in range(keep_a, n_levels):
                    if ask_qty[k] > 1e-12:
                        ts_buf[count] = t_curr
                        etype_buf[count] = ev_cancel
                        side_buf[count] = s_ask
                        ptick_buf[count] = best_ask + k
                        qty_buf[count] = ask_qty[k]
                        count += 1
                for k in range(keep_a):
                    new_ask_qty[k + d] = ask_qty[k]

                # Add newly exposed near asks & far bids
                add_a = d if d < n_levels else n_levels
                for k in range(add_a):
                    q_add = initial_level_qty[k]
                    ts_buf[count] = t_curr
                    etype_buf[count] = ev_add
                    side_buf[count] = s_ask
                    ptick_buf[count] = new_ask + k
                    qty_buf[count] = q_add
                    count += 1
                    new_ask_qty[k] = q_add

                start_b = n_levels - d if d < n_levels else 0
                for k in range(start_b, n_levels):
                    nb_tick = new_bid - k
                    if nb_tick >= 1:
                        q_add = initial_level_qty[k]
                        ts_buf[count] = t_curr
                        etype_buf[count] = ev_add
                        side_buf[count] = s_bid
                        ptick_buf[count] = nb_tick
                        qty_buf[count] = q_add
                        count += 1
                        new_bid_qty[k] = q_add

            for k in range(n_levels):
                bid_qty[k] = new_bid_qty[k]
                ask_qty[k] = new_ask_qty[k]
            best_bid = new_bid
            best_ask = new_ask

        # 3. Replenish touch if depleted before replaying the real trade
        if count + 4 > ts_buf.shape[0]:
            ts_buf, etype_buf, side_buf, ptick_buf, qty_buf = _grow_buffers(
                ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count + 64
            )
        min_touch = 0.25 * initial_level_qty[0]
        if s_i == s_bid:
            if ask_qty[0] < min_touch:
                replenish = initial_level_qty[0] - ask_qty[0]
                if replenish > 1e-9:
                    ts_buf[count] = t_curr
                    etype_buf[count] = ev_add
                    side_buf[count] = s_ask
                    ptick_buf[count] = best_ask
                    qty_buf[count] = replenish
                    count += 1
                    ask_qty[0] += replenish
        else:
            if bid_qty[0] < min_touch:
                replenish = initial_level_qty[0] - bid_qty[0]
                if replenish > 1e-9:
                    ts_buf[count] = t_curr
                    etype_buf[count] = ev_add
                    side_buf[count] = s_bid
                    ptick_buf[count] = best_bid
                    qty_buf[count] = replenish
                    count += 1
                    bid_qty[0] += replenish

        # 4. Replay the exact real Binance aggTrade as EVENT_TRADE_MARKET
        ts_buf[count] = t_curr
        etype_buf[count] = ev_trade
        side_buf[count] = s_i
        ptick_buf[count] = p_i
        qty_buf[count] = q_i
        count += 1

        # Synchronize internal resting book state strictly with lob_engine's price-capped trade consumption:
        # Since trade is anchored at best_ask == p_i (buy) or best_bid == p_i (sell), only level k=0 is consumed.
        if s_i == s_bid:
            if p_i >= best_ask and ask_qty[0] > 0.0:
                take = ask_qty[0] if ask_qty[0] <= q_i else q_i
                ask_qty[0] -= take
                if ask_qty[0] <= 1e-12:
                    ask_qty[0] = 0.0
        else:
            if p_i <= best_bid and bid_qty[0] > 0.0:
                take = bid_qty[0] if bid_qty[0] <= q_i else q_i
                bid_qty[0] -= take
                if bid_qty[0] <= 1e-12:
                    bid_qty[0] = 0.0

    return ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count


def generate_lob_events(
    trades_df: pl.DataFrame,
    params: SimulatorParams,
    seed: int = 42,
    max_trades: int | None = None,
) -> np.ndarray:
    """Generate a hybrid L2 LOB event stream (`LOB_EVENT_DTYPE`) anchored on real `aggTrades`.

    Aggressor side convention (Binance `aggTrades`):
        - `is_buyer_maker == True`  -> seller is aggressor -> `SIDE_ASK` (`-1`), hitting the BID book.
        - `is_buyer_maker == False` -> buyer is aggressor  -> `SIDE_BID` (`+1`), lifting the ASK book.

    Args:
        trades_df: Polars DataFrame conforming to `CRYPTO_TRADES_SCHEMA`.
        params: Calibrated `SimulatorParams` instance.
        seed: Deterministic random seed for simulated limit additions/cancellations.
        max_trades: Optional cap on number of leading real trades to replay.

    Returns:
        1D NumPy structured array strictly of dtype `LOB_EVENT_DTYPE`, sorted with
        non-decreasing `ts_ns`, strictly positive `qty` and `price_tick`, and valid
        `event_type` and `side`.
    """
    if max_trades is not None and max_trades <= 0:
        return np.empty(0, dtype=LOB_EVENT_DTYPE)

    trades = clean_aggtrades(trades_df)
    if max_trades is not None:
        trades = trades.head(int(max_trades))

    if trades.height == 0:
        return np.empty(0, dtype=LOB_EVENT_DTYPE)

    trade_ts_ns = (trades["ts_ms"].to_numpy().astype(np.int64)) * np.int64(1_000_000)
    raw_ticks = np.rint(trades["price"].to_numpy().astype(np.float64) / params.tick_size).astype(
        np.int64
    )
    trade_price_tick = np.maximum(raw_ticks, np.int64(1))
    trade_qty = np.ascontiguousarray(trades["qty"].to_numpy().astype(np.float64))
    is_buyer_maker = trades["is_buyer_maker"].to_numpy().astype(np.bool_)
    trade_side = np.where(is_buyer_maker, SIDE_ASK, SIDE_BID).astype(np.int8)

    initial_level_qty = np.ascontiguousarray(params.initial_level_qty, dtype=np.float64)
    levels = np.arange(params.n_levels, dtype=np.float64)
    lambda_k = np.ascontiguousarray(params.lambda0 * np.exp(-params.alpha * levels), dtype=np.float64)
    order_size_scale = float(max(params.mean_trade_qty, 1e-4))

    ts_buf, etype_buf, side_buf, ptick_buf, qty_buf, count = _simulate_lob_events_numba(
        trade_ts_ns=trade_ts_ns,
        trade_price_tick=trade_price_tick,
        trade_qty=trade_qty,
        trade_side=trade_side,
        initial_level_qty=initial_level_qty,
        lambda_k=lambda_k,
        theta=float(params.theta),
        base_spread_ticks=int(params.base_spread_ticks),
        order_size_scale=order_size_scale,
        seed=int(seed),
    )

    events = np.empty(count, dtype=LOB_EVENT_DTYPE)
    events["ts_ns"] = ts_buf[:count]
    events["event_type"] = etype_buf[:count]
    events["side"] = side_buf[:count]
    events["price_tick"] = ptick_buf[:count]
    events["qty"] = qty_buf[:count]
    return events


def slice_trade_window(
    trades_df: pl.DataFrame,
    start_ts_ms: int,
    duration_sec: int,
) -> pl.DataFrame:
    """Slice a half-open `[start_ts_ms, start_ts_ms + duration_sec * 1000)` trade window.

    Args:
        trades_df: Polars DataFrame conforming to `CRYPTO_TRADES_SCHEMA`.
        start_ts_ms: Episode start timestamp in milliseconds (inclusive).
        duration_sec: Window length in seconds (must be > 0).

    Returns:
        Timestamp-sorted Polars DataFrame strictly matching `CRYPTO_TRADES_SCHEMA`.
    """
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")

    validate_polars_schema(trades_df, CRYPTO_TRADES_SCHEMA)
    start_ms = int(start_ts_ms)
    end_ms = start_ms + int(duration_sec) * 1000
    sliced = trades_df.filter(
        (pl.col("ts_ms") >= start_ms) & (pl.col("ts_ms") < end_ms)
    ).sort("ts_ms", maintain_order=True)
    validate_polars_schema(sliced, CRYPTO_TRADES_SCHEMA)
    return sliced
