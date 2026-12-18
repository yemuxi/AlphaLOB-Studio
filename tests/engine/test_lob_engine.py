"""Unit tests for L2 LOB matching engine, queue models, latency, and InteractiveLOBEnv."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alphalob.config import load_yaml
from alphalob.engine.latency import (
    NS_PER_MS,
    LatencyModel,
    generate_bidirectional_latency_ns,
    generate_latency_ns,
    ms_to_ns,
)
from alphalob.engine.lob_engine import (
    STRAT_ORDER_DTYPE,
    InteractiveLOBEnv,
    run_matching_numba,
    run_matching_python,
)
from alphalob.engine.queue_models import (
    QUEUE_MODEL_PROB_POWER,
    QUEUE_MODEL_PROPORTIONAL,
    QUEUE_MODEL_RISK_AVERSE,
    queue_model_id_to_name,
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
    ORDER_STATUS_PARTIAL,
    ORDER_STATUS_REJECTED,
    ORDER_TYPE_CANCEL,
    ORDER_TYPE_LIMIT,
    ORDER_TYPE_MARKET,
    SIDE_ASK,
    SIDE_BID,
)


def _make_events(rows: list[tuple[int, int, int, int, float]]) -> np.ndarray:
    arr = np.empty(len(rows), dtype=LOB_EVENT_DTYPE)
    for i, (ts, et, side, pt, qty) in enumerate(rows):
        arr[i] = (ts, np.int8(et), np.int8(side), pt, qty)
    return arr


def _make_orders(rows: list[tuple[int, int, int, int, int, float, int]]) -> np.ndarray:
    arr = np.empty(len(rows), dtype=STRAT_ORDER_DTYPE)
    for i, (oid, ts, ot, side, pt, qty, toid) in enumerate(rows):
        arr[i] = (oid, ts, np.int8(ot), np.int8(side), pt, qty, toid)
    return arr


def _generate_random_stream(
    n_events: int = 1200,
    n_orders: int = 120,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = 100_000
    events_list: list[tuple[int, int, int, int, float]] = []

    # Initial 10-level snapshot at t = 1_000_000
    t = 1_000_000
    events_list.append((t, int(EVENT_SNAPSHOT_RESET), int(SIDE_BID), base - 1, 10.0))
    for k in range(2, 11):
        events_list.append((t, int(EVENT_LEVEL_SET), int(SIDE_BID), base - k, float(5 + k)))
    for k in range(1, 11):
        events_list.append((t, int(EVENT_LEVEL_SET), int(SIDE_ASK), base + k, float(5 + k)))

    mid = base
    for _ in range(n_events):
        t += int(rng.integers(50_000, 500_000))
        u = float(rng.random())
        side = int(SIDE_BID) if rng.random() < 0.5 else int(SIDE_ASK)
        offset = int(rng.integers(1, 8))
        if u < 0.35:
            # LIMIT_ADD
            pt = mid - offset if side == int(SIDE_BID) else mid + offset
            qty = float(np.round(rng.uniform(0.5, 10.0), 4))
            events_list.append((t, int(EVENT_LIMIT_ADD), side, pt, qty))
        elif u < 0.65:
            # LIMIT_CANCEL
            pt = mid - offset if side == int(SIDE_BID) else mid + offset
            qty = float(np.round(rng.uniform(0.2, 6.0), 4))
            events_list.append((t, int(EVENT_LIMIT_CANCEL), side, pt, qty))
        elif u < 0.80:
            # LEVEL_SET
            pt = mid - offset if side == int(SIDE_BID) else mid + offset
            qty = float(np.round(rng.uniform(0.0, 15.0), 4))
            events_list.append((t, int(EVENT_LEVEL_SET), side, pt, qty))
        else:
            # TRADE_MARKET
            # Aggressor ASK hits BID around mid - 1..2; aggressor BID lifts ASK around mid + 1..2
            pt = mid - int(rng.integers(1, 4)) if side == int(SIDE_ASK) else mid + int(rng.integers(1, 4))
            qty = float(np.round(rng.uniform(0.5, 18.0), 4))
            events_list.append((t, int(EVENT_TRADE_MARKET), side, pt, qty))
            if rng.random() < 0.15:
                mid += 1 if side == int(SIDE_BID) else -1

    events = _make_events(events_list)

    t_min = int(events["ts_ns"][0])
    t_max = int(events["ts_ns"][-1])
    submit_times = np.sort(rng.integers(t_min, t_max, size=n_orders))

    orders_list: list[tuple[int, int, int, int, int, float, int]] = []
    placed_limit_ids: list[int] = []
    for idx in range(n_orders):
        oid = idx + 1
        sts = int(submit_times[idx])
        u = float(rng.random())
        side = int(SIDE_BID) if rng.random() < 0.5 else int(SIDE_ASK)
        if u < 0.60 or not placed_limit_ids:
            # LIMIT (both passive and occasionally marketable)
            shift = int(rng.integers(-3, 5))
            pt = base - shift if side == int(SIDE_BID) else base + shift
            qty = float(np.round(rng.uniform(0.5, 8.0), 4))
            orders_list.append((oid, sts, int(ORDER_TYPE_LIMIT), side, pt, qty, -1))
            placed_limit_ids.append(oid)
        elif u < 0.80:
            # MARKET
            qty = float(np.round(rng.uniform(0.5, 12.0), 4))
            orders_list.append((oid, sts, int(ORDER_TYPE_MARKET), side, 0, qty, -1))
        else:
            # CANCEL
            target = int(placed_limit_ids[int(rng.integers(0, len(placed_limit_ids)))])
            orders_list.append((oid, sts, int(ORDER_TYPE_CANCEL), int(SIDE_BID), 0, 0.0, target))

    return events, _make_orders(orders_list)


# ---------------------------------------------------------------------------
# 1. Queue Model Tests
# ---------------------------------------------------------------------------


def test_queue_model_name_mapping() -> None:
    assert queue_model_name_to_id("risk_averse") == QUEUE_MODEL_RISK_AVERSE
    assert queue_model_name_to_id("PROPORTIONAL") == QUEUE_MODEL_PROPORTIONAL
    assert queue_model_name_to_id(" prob_power ") == QUEUE_MODEL_PROB_POWER
    assert queue_model_id_to_name(QUEUE_MODEL_RISK_AVERSE) == "risk_averse"
    assert queue_model_id_to_name(QUEUE_MODEL_PROPORTIONAL) == "proportional"
    assert queue_model_id_to_name(QUEUE_MODEL_PROB_POWER) == "prob_power"
    with pytest.raises(ValueError):
        queue_model_name_to_id("unknown_model")


def test_queue_models_formulas_and_bit_exact_parity() -> None:
    # Analytical check on ahead=40, prev=100, new=80 (cancel=20, behind=60)
    ra = update_queue_pos_py(40.0, 100.0, 80.0, QUEUE_MODEL_RISK_AVERSE, 2.0)
    prop = update_queue_pos_py(40.0, 100.0, 80.0, QUEUE_MODEL_PROPORTIONAL, 2.0)
    pp = update_queue_pos_py(40.0, 100.0, 80.0, QUEUE_MODEL_PROB_POWER, 2.0)
    pp_a1 = update_queue_pos_py(40.0, 100.0, 80.0, QUEUE_MODEL_PROB_POWER, 1.0)

    assert ra == pytest.approx(40.0)
    assert prop == pytest.approx(32.0)
    expected_pp = 40.0 - 20.0 * (1.0 - (60.0**2) / (40.0**2 + 60.0**2))
    assert pp == pytest.approx(expected_pp)
    # Power model with alpha=1.0 equals proportional model
    assert pp_a1 == pytest.approx(prop)
    # Risk-averse is always the most conservative (largest remaining ahead_qty)
    assert ra >= prop
    assert ra >= pp

    # Bit-exact Python vs Numba parity across random inputs
    rng = np.random.default_rng(7)
    for _ in range(300):
        prev_q = float(rng.uniform(0.0, 200.0))
        ahead_q = float(rng.uniform(0.0, prev_q * 1.1))
        new_q = float(rng.uniform(0.0, prev_q * 1.1))
        alpha = float(rng.choice([1.0, 1.5, 2.0, 3.0]))
        for qm in (QUEUE_MODEL_RISK_AVERSE, QUEUE_MODEL_PROPORTIONAL, QUEUE_MODEL_PROB_POWER):
            v_py = update_queue_pos_py(ahead_q, prev_q, new_q, qm, alpha)
            v_nb = update_queue_pos_njit(ahead_q, prev_q, new_q, qm, alpha)
            assert v_py == v_nb
            assert 0.0 <= v_nb <= max(new_q, 0.0) + 1e-12


# ---------------------------------------------------------------------------
# 2. Latency Tests
# ---------------------------------------------------------------------------


def test_latency_deterministic_and_non_negative() -> None:
    s1 = generate_latency_ns(base_ms=5.0, jitter_ms=1.0, seed=42)
    s2 = generate_latency_ns(base_ms=5.0, jitter_ms=1.0, seed=42)
    assert isinstance(s1, np.int64)
    assert s1 == s2 and s1 >= 0

    # Extreme jitter must still clamp >= 0
    arr1 = generate_latency_ns(base_ms=1.0, jitter_ms=50.0, seed=99, size=500)
    arr2 = generate_latency_ns(base_ms=1.0, jitter_ms=50.0, seed=99, size=500)
    assert arr1.dtype == np.int64
    assert arr1.shape == (500,)
    assert np.array_equal(arr1, arr2)
    assert int(arr1.min()) >= 0

    o_lat, f_lat = generate_bidirectional_latency_ns(5.0, 3.0, jitter_ms=1.0, seed=42, size=50)
    assert o_lat.shape == (50,) and f_lat.shape == (50,)
    assert int(o_lat.min()) >= 0 and int(f_lat.min()) >= 0

    cfg = load_yaml("exec")
    lm = LatencyModel.from_config(cfg)
    p1 = lm.sample_pair_ns(size=20)
    lm.reset()
    p2 = lm.sample_pair_ns(size=20)
    assert np.array_equal(p1[0], p2[0])
    assert np.array_equal(p1[1], p2[1])
    assert ms_to_ns(5.0) == 5 * NS_PER_MS


# ---------------------------------------------------------------------------
# 3. Bit-Exact Numba vs Python Parity Across All Queue Models & Latencies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "queue_model_id",
    [QUEUE_MODEL_RISK_AVERSE, QUEUE_MODEL_PROPORTIONAL, QUEUE_MODEL_PROB_POWER],
)
@pytest.mark.parametrize("latency_mode", ["zero", "scalar", "jitter_array"])
def test_numba_python_bit_exact_parity(queue_model_id: np.int8, latency_mode: str) -> None:
    events, orders = _generate_random_stream(n_events=1200, n_orders=120, seed=2025)

    if latency_mode == "zero":
        ord_lat: int | np.ndarray = 0
        feed_lat: int | np.ndarray = 0
    elif latency_mode == "scalar":
        ord_lat = 5 * NS_PER_MS
        feed_lat = 5 * NS_PER_MS
    else:
        ord_lat, feed_lat = generate_bidirectional_latency_ns(
            order_base_ms=5.0,
            feed_base_ms=5.0,
            jitter_ms=2.0,
            seed=77,
            size=len(orders),
        )

    fills_nb, status_nb = run_matching_numba(
        events,
        orders,
        tick_size=0.1,
        queue_model_id=queue_model_id,
        queue_power_alpha=2.0,
        order_latency_ns=ord_lat,
        feed_latency_ns=feed_lat,
    )
    fills_py, status_py = run_matching_python(
        events,
        orders,
        tick_size=0.1,
        queue_model_id=queue_model_id,
        queue_power_alpha=2.0,
        order_latency_ns=ord_lat,
        feed_latency_ns=feed_lat,
    )

    assert fills_nb.dtype == FILL_RECORD_DTYPE
    assert fills_py.dtype == FILL_RECORD_DTYPE
    assert len(fills_nb) > 0
    assert np.array_equal(fills_nb, fills_py)
    assert np.array_equal(status_nb, status_py)


# ---------------------------------------------------------------------------
# 4. Queue Priority, Partial Fills, Queue-Model Sensitivity & Price Through
# ---------------------------------------------------------------------------


def test_queue_priority_and_partial_fills() -> None:
    # Bid at 100 has qty=5.0; ask at 102 has qty=5.0
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 5.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 102, 5.0),
            # Trade 1 at t=200: sell 3.0 at 100 -> reduces ahead from 5.0 to 2.0 (NO fill yet)
            (200, EVENT_TRADE_MARKET, SIDE_ASK, 100, 3.0),
            # Trade 2 at t=300: sell 4.0 at 100 -> clears remaining 2.0 ahead, overflows 2.0 into our 3.0 order
            (300, EVENT_TRADE_MARKET, SIDE_ASK, 100, 4.0),
            # Trade 3 at t=400: sell 5.0 at 100 -> fills remaining 1.0 of our order
            (400, EVENT_TRADE_MARKET, SIDE_ASK, 100, 5.0),
        ]
    )
    # Submit BUY limit at 100 for qty=3.0 at t=150 (sits behind 5.0)
    orders = _make_orders([(1, 150, ORDER_TYPE_LIMIT, SIDE_BID, 100, 3.0, -1)])

    fills_nb, status_nb = run_matching_numba(events, orders)
    fills_py, status_py = run_matching_python(events, orders)

    assert np.array_equal(fills_nb, fills_py)
    assert np.array_equal(status_nb, status_py)
    assert status_nb[0] == ORDER_STATUS_FILLED
    assert len(fills_nb) == 2

    # First partial fill at t=300 for 2.0
    assert fills_nb[0]["ts_ns"] == 300
    assert fills_nb[0]["qty"] == pytest.approx(2.0)
    assert fills_nb[0]["price_tick"] == 100
    assert fills_nb[0]["is_maker"] == 1

    # Second completing fill at t=400 for 1.0
    assert fills_nb[1]["ts_ns"] == 400
    assert fills_nb[1]["qty"] == pytest.approx(1.0)
    assert fills_nb[1]["price_tick"] == 100
    assert fills_nb[1]["is_maker"] == 1


def test_queue_models_affect_fill_after_cancellation() -> None:
    # Bid at 100 starts at 10.0; our BUY limit (qty=5.0) arrives at t=150 -> ahead=10.0
    # At t=200, +10.0 joins behind us -> depth=20.0 (ahead=10, behind=10)
    # At t=250, 10.0 cancels -> depth=10.0:
    #   RISK_AVERSE:  ahead = min(10, 10) = 10.0
    #   PROPORTIONAL: ahead = 10 - 10*(10/20) = 5.0
    #   PROB_POWER:   ahead = 10 - 10*0.5 = 5.0 (equal ahead/behind)
    # At t=300, sell trade of 8.0 hits 100:
    #   RISK_AVERSE:  0 filled (8 <= 10)
    #   PROPORTIONAL: 3.0 filled (8 - 5)
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 10.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 102, 10.0),
            (200, EVENT_LIMIT_ADD, SIDE_BID, 100, 10.0),
            (250, EVENT_LIMIT_CANCEL, SIDE_BID, 100, 10.0),
            (300, EVENT_TRADE_MARKET, SIDE_ASK, 100, 8.0),
        ]
    )
    orders = _make_orders([(1, 150, ORDER_TYPE_LIMIT, SIDE_BID, 100, 5.0, -1)])

    f_ra, s_ra = run_matching_numba(events, orders, queue_model_id=QUEUE_MODEL_RISK_AVERSE)
    f_pr, s_pr = run_matching_numba(events, orders, queue_model_id=QUEUE_MODEL_PROPORTIONAL)
    f_pp, s_pp = run_matching_numba(events, orders, queue_model_id=QUEUE_MODEL_PROB_POWER)

    assert len(f_ra) == 0 and s_ra[0] == ORDER_STATUS_ACTIVE
    assert len(f_pr) == 1 and f_pr[0]["qty"] == pytest.approx(3.0) and s_pr[0] == ORDER_STATUS_PARTIAL
    assert len(f_pp) == 1 and f_pp[0]["qty"] == pytest.approx(3.0) and s_pp[0] == ORDER_STATUS_PARTIAL


def test_price_traded_through_and_multiple_fifo_orders() -> None:
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 5.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 105, 5.0),
            # Trade strictly below our BUY @ 101 -> BUY @ 101 fills immediately;
            # BUY @ 100 orders (O2 qty=2, O3 qty=3) share 100 with ahead=5.0
            (300, EVENT_TRADE_MARKET, SIDE_ASK, 100, 8.0),
        ]
    )
    orders = _make_orders(
        [
            (1, 150, ORDER_TYPE_LIMIT, SIDE_BID, 101, 4.0, -1),  # traded through
            (2, 160, ORDER_TYPE_LIMIT, SIDE_BID, 100, 2.0, -1),  # first in FIFO at 100
            (3, 170, ORDER_TYPE_LIMIT, SIDE_BID, 100, 3.0, -1),  # second in FIFO at 100
        ]
    )
    fills, status = run_matching_numba(events, orders)
    fills_py, status_py = run_matching_python(events, orders)
    assert np.array_equal(fills, fills_py)
    assert np.array_equal(status, status_py)

    # O1 gets full 4.0 at price 101; O2 gets full 2.0 at 100; O3 gets remaining 1.0 at 100 (5 + 2 + 1 = 8)
    assert status[0] == ORDER_STATUS_FILLED
    assert status[1] == ORDER_STATUS_FILLED
    assert status[2] == ORDER_STATUS_PARTIAL
    f_by_id = {int(f["order_id"]): (int(f["price_tick"]), float(f["qty"])) for f in fills}
    assert f_by_id[1] == (101, pytest.approx(4.0))
    assert f_by_id[2] == (100, pytest.approx(2.0))
    assert f_by_id[3] == (100, pytest.approx(1.0))


# ---------------------------------------------------------------------------
# 5. Book Exhaustion (No Phantom Liquidity) & Marketable Limit Crossing
# ---------------------------------------------------------------------------


def test_book_exhaustion_no_phantom_fills() -> None:
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 3.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 101, 2.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 102, 4.0),
        ]
    )
    # Market BUY for 20.0 when total ask liquidity is only 2.0 + 4.0 = 6.0
    orders = _make_orders(
        [
            (1, 200, ORDER_TYPE_MARKET, SIDE_BID, 0, 20.0, -1),
            # Second market BUY hits completely empty ask book -> 0 fills
            (2, 300, ORDER_TYPE_MARKET, SIDE_BID, 0, 5.0, -1),
        ]
    )
    fills, status = run_matching_numba(events, orders)
    fills_py, status_py = run_matching_python(events, orders)
    assert np.array_equal(fills, fills_py)
    assert np.array_equal(status, status_py)

    assert len(fills) == 2
    assert fills[0]["price_tick"] == 101 and fills[0]["qty"] == pytest.approx(2.0)
    assert fills[1]["price_tick"] == 102 and fills[1]["qty"] == pytest.approx(4.0)
    assert all(f["is_maker"] == 0 for f in fills)
    assert float(fills["qty"].sum()) == pytest.approx(6.0)
    assert status[0] == ORDER_STATUS_PARTIAL
    assert status[1] == ORDER_STATUS_CANCELLED


def test_marketable_limit_crosses_then_rests_remainder() -> None:
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 5.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 101, 2.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 102, 5.0),
            # Later sell trade hits 101 where our remainder rests (ahead=0.0)
            (300, EVENT_TRADE_MARKET, SIDE_ASK, 101, 3.0),
        ]
    )
    # BUY limit at 101 for qty=5.0: crosses 2.0 as taker at 101, rests 3.0 as maker at 101
    orders = _make_orders([(1, 200, ORDER_TYPE_LIMIT, SIDE_BID, 101, 5.0, -1)])
    fills, status = run_matching_numba(events, orders)
    assert status[0] == ORDER_STATUS_FILLED
    assert len(fills) == 2
    assert fills[0]["is_maker"] == 0 and fills[0]["qty"] == pytest.approx(2.0) and fills[0]["ts_ns"] == 200
    assert fills[1]["is_maker"] == 1 and fills[1]["qty"] == pytest.approx(3.0) and fills[1]["ts_ns"] == 300


# ---------------------------------------------------------------------------
# 6. Latency Front-Running & Cancel Race
# ---------------------------------------------------------------------------


def test_latency_prevents_front_running() -> None:
    events = _make_events(
        [
            (1_000_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 0.0),
            (1_000_000, EVENT_LEVEL_SET, SIDE_ASK, 102, 5.0),
            # Trade occurs at t = 10_000_000 (10ms)
            (10_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 100, 5.0),
        ]
    )
    # Order 1 submitted at 7ms with 5ms latency -> arrives at 12ms > 10ms -> MISSES trade!
    # Order 2 submitted at 5ms with 5ms latency -> arrives at 10ms == 10ms -> conservative tie-break -> MISSES trade!
    # Order 3 submitted at 4ms with 5ms latency -> arrives at 9ms < 10ms -> FILLS!
    orders = _make_orders(
        [
            (1, 7_000_000, ORDER_TYPE_LIMIT, SIDE_BID, 100, 2.0, -1),
            (2, 5_000_000, ORDER_TYPE_LIMIT, SIDE_BID, 100, 2.0, -1),
            (3, 4_000_000, ORDER_TYPE_LIMIT, SIDE_BID, 100, 2.0, -1),
        ]
    )
    fills, status = run_matching_numba(events, orders, order_latency_ns=5_000_000)
    fills_py, status_py = run_matching_python(events, orders, order_latency_ns=5_000_000)
    assert np.array_equal(fills, fills_py)
    assert np.array_equal(status, status_py)

    assert len(fills) == 1
    assert fills[0]["order_id"] == 3
    assert status[0] == ORDER_STATUS_ACTIVE
    assert status[1] == ORDER_STATUS_ACTIVE
    assert status[2] == ORDER_STATUS_FILLED


def test_cancel_race_before_and_after_fill() -> None:
    events = _make_events(
        [
            (1_000_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 0.0),
            (1_000_000, EVENT_LEVEL_SET, SIDE_ASK, 102, 5.0),
            (10_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 100, 5.0),
        ]
    )
    # Case A: Cancel submitted at 7ms with 5ms latency -> arrives at 12ms AFTER trade at 10ms!
    orders_late_cancel = _make_orders(
        [
            (1, 2_000_000, ORDER_TYPE_LIMIT, SIDE_BID, 100, 2.0, -1),
            (2, 7_000_000, ORDER_TYPE_CANCEL, SIDE_BID, 0, 0.0, 1),
        ]
    )
    fills_a, status_a = run_matching_numba(events, orders_late_cancel, order_latency_ns=5_000_000)
    assert len(fills_a) == 1
    assert status_a[0] == ORDER_STATUS_FILLED
    assert status_a[1] == ORDER_STATUS_REJECTED  # cancel arrived too late

    # Case B: Cancel submitted at 4ms with 5ms latency -> arrives at 9ms BEFORE trade at 10ms!
    orders_early_cancel = _make_orders(
        [
            (1, 2_000_000, ORDER_TYPE_LIMIT, SIDE_BID, 100, 2.0, -1),
            (2, 4_000_000, ORDER_TYPE_CANCEL, SIDE_BID, 0, 0.0, 1),
        ]
    )
    fills_b, status_b = run_matching_numba(events, orders_early_cancel, order_latency_ns=5_000_000)
    assert len(fills_b) == 0
    assert status_b[0] == ORDER_STATUS_CANCELLED
    assert status_b[1] == ORDER_STATUS_FILLED  # cancel succeeded


def test_out_of_range_ticks_do_not_crash() -> None:
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100_000, 5.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 100_001, 5.0),
            (200, EVENT_TRADE_MARKET, SIDE_ASK, 100_000, 1.0),
        ]
    )
    # Extreme out-of-range limit order tick
    orders = _make_orders(
        [
            (1, 150, ORDER_TYPE_LIMIT, SIDE_BID, 1, 2.0, -1),
            (2, 160, ORDER_TYPE_LIMIT, SIDE_ASK, 10_000_000, 2.0, -1),
        ]
    )
    fills_nb, status_nb = run_matching_numba(events, orders)
    fills_py, status_py = run_matching_python(events, orders)
    assert np.array_equal(fills_nb, fills_py)
    assert np.array_equal(status_nb, status_py)
    assert len(fills_nb) == 0


# ---------------------------------------------------------------------------
# 7. InteractiveLOBEnv Tests (Parity with Batch Engine + Feed Latency)
# ---------------------------------------------------------------------------


def test_interactive_env_matches_batch_engine_exact() -> None:
    events = _make_events(
        [
            (1_000_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 5.0),
            (1_000_000, EVENT_LEVEL_SET, SIDE_BID, 999, 8.0),
            (1_000_000, EVENT_LEVEL_SET, SIDE_ASK, 1002, 4.0),
            (1_000_000, EVENT_LEVEL_SET, SIDE_ASK, 1003, 6.0),
            (10_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1000, 5.0),
            (15_000_000, EVENT_LIMIT_CANCEL, SIDE_BID, 1000, 4.0),
            (20_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 9.0),
            (30_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 999, 10.0),
            (40_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 1002, 5.0),
        ]
    )
    order_lat = 2_000_000

    env = InteractiveLOBEnv(
        tick_size=0.1,
        queue_model_id=QUEUE_MODEL_PROB_POWER,
        queue_power_alpha=2.0,
        order_latency_ns=order_lat,
        feed_latency_ns=0,
    )
    snap0 = env.reset(events, start_idx=0)
    assert snap0["best_bid_tick"] == 1000
    assert snap0["best_ask_tick"] == 1002
    assert snap0["spread_ticks"] == 2
    assert snap0["mid_price"] == pytest.approx(100.1)

    # At t=1ms: place passive BUY @ 1000 qty=3.0 (id=1) and passive BUY @ 999 qty=2.0 (id=2)
    oid1 = env.submit_order(ORDER_TYPE_LIMIT, SIDE_BID, 1000, 3.0)
    oid2 = env.submit_order(ORDER_TYPE_LIMIT, SIDE_BID, 999, 2.0)

    # Advance to t=22ms -> trade at 20ms hits 1000
    f1 = env.advance_to(22_000_000)
    assert len(f1) >= 1

    # At t=22ms: cancel all open (cancels remaining open order(s), arriving at 24ms < 30ms)
    cancel_ids = env.cancel_all_open()
    assert len(cancel_ids) >= 1

    # At t=25ms: submit market BUY qty=3.0 (arrives at 27ms)
    env.advance_to(25_000_000)
    oid_mkt = env.submit_order(ORDER_TYPE_MARKET, SIDE_BID, 0, 3.0)
    f2 = env.advance_to(50_000_000)
    assert len(f2) >= 1
    assert env.get_order_status(oid_mkt) == ORDER_STATUS_FILLED
    assert env.is_done

    # Reconstruct exact same order list in batch engine and verify bit-exact parity!
    batch_rows: list[tuple[int, int, int, int, int, float, int]] = [
        (oid1, 1_000_000, int(ORDER_TYPE_LIMIT), int(SIDE_BID), 1000, 3.0, -1),
        (oid2, 1_000_000, int(ORDER_TYPE_LIMIT), int(SIDE_BID), 999, 2.0, -1),
    ]
    # Add the exact cancel order(s) submitted at t=22_000_000
    # At t=22ms, oid1 was filled/partial? Let's verify which were open by matching cancel_ids
    open_at_22 = [oid1, oid2] if len(cancel_ids) == 2 else [oid2]
    for cid, tid in zip(cancel_ids, open_at_22):
        batch_rows.append((cid, 22_000_000, int(ORDER_TYPE_CANCEL), int(SIDE_BID), 0, 0.0, tid))
    batch_rows.append((oid_mkt, 25_000_000, int(ORDER_TYPE_MARKET), int(SIDE_BID), 0, 3.0, -1))

    batch_fills, _ = run_matching_numba(
        events,
        _make_orders(batch_rows),
        tick_size=0.1,
        queue_model_id=QUEUE_MODEL_PROB_POWER,
        queue_power_alpha=2.0,
        order_latency_ns=order_lat,
    )
    assert np.array_equal(env.all_fills, batch_fills)


def test_interactive_env_feed_latency_delays_snapshot() -> None:
    events = _make_events(
        [
            (0, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 10.0),
            (0, EVENT_LEVEL_SET, SIDE_ASK, 1002, 10.0),
            # Sharp bid jump at t = 3ms
            (3_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1001, 20.0),
        ]
    )
    env = InteractiveLOBEnv(
        tick_size=0.1,
        order_latency_ns=5_000_000,
        feed_latency_ns=5_000_000,
    )
    snap0 = env.reset(events, start_idx=0)
    assert snap0["best_bid_tick"] == 1000
    assert snap0["observed_ts_ns"] == 0

    # At t = 4ms: exchange already knows best_bid=1001, but feed is delayed by 5ms!
    env.advance_to(4_000_000)
    snap_4ms = env.get_snapshot(n_levels=3)
    assert snap_4ms["best_bid_tick"] == 1000
    assert snap_4ms["observed_ts_ns"] == 0
    assert snap_4ms["imbalance"] == pytest.approx(0.0)

    # At t = 7ms: feed cutoff is 2ms < 3ms -> STILL does not see the 3ms jump!
    env.advance_to(7_000_000)
    snap_7ms = env.get_snapshot(n_levels=3)
    assert snap_7ms["best_bid_tick"] == 1000
    assert snap_7ms["observed_ts_ns"] == 2_000_000

    # At t = 8ms: feed cutoff is 3ms >= 3ms -> NOW observes best_bid=1001!
    env.advance_to(8_000_000)
    snap_8ms = env.get_snapshot(n_levels=3)
    assert snap_8ms["best_bid_tick"] == 1001
    assert snap_8ms["observed_ts_ns"] == 3_000_000
    assert snap_8ms["bid_depths"][0] == pytest.approx(20.0)
    assert snap_8ms["bid_depths"][1] == pytest.approx(10.0)
    assert math.isclose(snap_8ms["imbalance"], (30.0 - 10.0) / (30.0 + 10.0))


def test_interactive_env_reset_with_start_idx() -> None:
    events = _make_events(
        [
            (0, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 10.0),
            (0, EVENT_LEVEL_SET, SIDE_ASK, 1002, 10.0),
            (5_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1001, 5.0),
            (10_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 1003, 7.0),
        ]
    )
    env = InteractiveLOBEnv(tick_size=0.1, feed_latency_ns=0)
    snap = env.reset(events, start_idx=3)
    assert snap["best_bid_tick"] == 1001
    assert snap["best_ask_tick"] == 1002
    assert snap["observed_ts_ns"] == 5_000_000
    assert env.current_ts_ns == 5_000_000


def test_sell_side_queue_priority_and_price_through() -> None:
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 99, 4.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 101, 6.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 102, 5.0),
            # Buyer aggressor trade of 8.0 at 101 -> clears 6.0 ahead + fills 2.0 of SELL @ 101
            (200, EVENT_TRADE_MARKET, SIDE_BID, 101, 8.0),
            # Buyer aggressor trade at 103 (> 101 and > 102) -> fills remainder @ 101 AND SELL @ 102
            (300, EVENT_TRADE_MARKET, SIDE_BID, 103, 1.0),
        ]
    )
    orders = _make_orders(
        [
            (1, 150, ORDER_TYPE_LIMIT, SIDE_ASK, 101, 5.0, -1),
            (2, 160, ORDER_TYPE_LIMIT, SIDE_ASK, 102, 3.0, -1),
        ]
    )
    fills_nb, status_nb = run_matching_numba(events, orders)
    fills_py, status_py = run_matching_python(events, orders)
    assert np.array_equal(fills_nb, fills_py)
    assert np.array_equal(status_nb, status_py)
    assert status_nb[0] == ORDER_STATUS_FILLED
    assert status_nb[1] == ORDER_STATUS_FILLED
    assert len(fills_nb) == 3
    assert fills_nb[0]["order_id"] == 1 and fills_nb[0]["qty"] == pytest.approx(2.0) and fills_nb[0]["ts_ns"] == 200
    assert fills_nb[1]["order_id"] == 1 and fills_nb[1]["qty"] == pytest.approx(3.0) and fills_nb[1]["ts_ns"] == 300
    assert fills_nb[2]["order_id"] == 2 and fills_nb[2]["qty"] == pytest.approx(3.0) and fills_nb[2]["ts_ns"] == 300
    assert all(f["is_maker"] == 1 for f in fills_nb)


def test_midstream_snapshot_reset_and_empty_inputs() -> None:
    # Mid-stream snapshot reset clamps ahead_qty identically in Numba & Python
    events = _make_events(
        [
            (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 10.0),
            (100, EVENT_LEVEL_SET, SIDE_ASK, 102, 10.0),
            (200, EVENT_SNAPSHOT_RESET, SIDE_BID, 100, 2.0),
            (300, EVENT_TRADE_MARKET, SIDE_ASK, 100, 4.0),
        ]
    )
    orders = _make_orders([(1, 150, ORDER_TYPE_LIMIT, SIDE_BID, 100, 3.0, -1)])
    f_nb, s_nb = run_matching_numba(events, orders)
    f_py, s_py = run_matching_python(events, orders)
    assert np.array_equal(f_nb, f_py)
    assert np.array_equal(s_nb, s_py)
    # After reset at t=200, ahead clamped from 10.0 -> 2.0, so trade of 4.0 fills 2.0
    assert len(f_nb) == 1 and f_nb[0]["qty"] == pytest.approx(2.0)
    assert s_nb[0] == ORDER_STATUS_PARTIAL

    # Empty events & empty orders
    empty_ev = np.empty(0, dtype=LOB_EVENT_DTYPE)
    empty_ord = np.empty(0, dtype=STRAT_ORDER_DTYPE)
    f0, s0 = run_matching_numba(empty_ev, empty_ord)
    f0p, s0p = run_matching_python(empty_ev, empty_ord)
    assert len(f0) == 0 and len(s0) == 0
    assert np.array_equal(f0, f0p) and np.array_equal(s0, s0p)


def test_interactive_env_feed_latency_isolates_post_snapshot_t0_events() -> None:
    """Regression test for P1-1: post-snapshot trade at t0 must NOT leak before t0 + feed_latency_ns."""
    t0 = 10_000_000  # 10ms
    feed_lat = 5_000_000  # 5ms
    events = _make_events(
        [
            (t0, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 10.0),
            (t0, EVENT_LEVEL_SET, SIDE_ASK, 1002, 10.0),
            # Post-snapshot market trade occurring at the exact same timestamp t0
            (t0, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 7.0),
            # Later book update at t0 + 2ms
            (t0 + 2_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1001, 4.0),
        ]
    )

    env = InteractiveLOBEnv(tick_size=0.1, order_latency_ns=0, feed_latency_ns=feed_lat)
    snap0 = env.reset(events, start_idx=0)
    assert snap0["bid_depths"][0] == pytest.approx(10.0)
    assert snap0["observed_ts_ns"] == t0

    # At t0 + 1ms (elapsed < 5ms): t0 trade MUST NOT leak into feed snapshot
    env.advance_to(t0 + 1_000_000)
    snap_1ms = env.get_snapshot(n_levels=3)
    assert snap_1ms["best_bid_tick"] == 1000
    assert snap_1ms["bid_depths"][0] == pytest.approx(10.0)
    assert snap_1ms["observed_ts_ns"] == t0

    # At t0 + 4.999999ms (still < 5ms): still isolated
    env.advance_to(t0 + feed_lat - 1)
    snap_before = env.get_snapshot(n_levels=3)
    assert snap_before["bid_depths"][0] == pytest.approx(10.0)
    assert snap_before["observed_ts_ns"] == t0

    # At t0 + 5ms (raw_feed_cutoff == t0): t0 trade now becomes visible, t0+2ms add still hidden
    env.advance_to(t0 + feed_lat)
    snap_5ms = env.get_snapshot(n_levels=3)
    assert snap_5ms["best_bid_tick"] == 1000
    assert snap_5ms["bid_depths"][0] == pytest.approx(3.0)
    assert snap_5ms["observed_ts_ns"] == t0

    # At t0 + 7ms (raw_feed_cutoff == t0 + 2ms): t0+2ms add now becomes visible
    env.advance_to(t0 + 7_000_000)
    snap_7ms = env.get_snapshot(n_levels=3)
    assert snap_7ms["best_bid_tick"] == 1001
    assert snap_7ms["bid_depths"][0] == pytest.approx(4.0)
    assert snap_7ms["bid_depths"][1] == pytest.approx(3.0)
    assert snap_7ms["observed_ts_ns"] == t0 + 2_000_000

    # Also check reset with start_idx=3 (right after the t0 trade) under feed_latency_ns > 0
    env2 = InteractiveLOBEnv(tick_size=0.1, order_latency_ns=0, feed_latency_ns=feed_lat)
    snap_start3 = env2.reset(events, start_idx=3)
    assert snap_start3["bid_depths"][0] == pytest.approx(10.0)
    env2.advance_to(t0 + feed_lat)
    assert env2.get_snapshot(n_levels=3)["bid_depths"][0] == pytest.approx(3.0)


