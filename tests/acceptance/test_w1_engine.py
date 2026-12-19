"""Independent adversarial & black-box acceptance tests for Wave 1 (W1-M2a & W1-M2b).

Covers:
1. Crypto test-period lock (`load_crypto_split` and `run_calibration`).
2. Real Binance `2024-12-01` calibration checks and honesty disclosures.
3. Hybrid L2 simulator fidelity, determinism, trade replay, and sim-to-engine coherence.
4. Bit-exact Numba vs Pure Python parity on corner cases and 20,000+ real-trade events
   across all 3 queue models and non-zero latencies.
5. Adversarial matching invariants: book exhaustion, queue priority & cancellation
   monotonicity, latency front-running, `InteractiveLOBEnv` feed latency causal isolation,
   and volume/status/maker-taker conservation.
6. Warm (post-JIT) Numba vs Python speedup sanity on 50,000+ events.
"""

from __future__ import annotations

import time
import typing
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from alphalob.config import load_yaml
from alphalob.data import crypto as crypto_mod
from alphalob.data.calibrate import (
    SimulatorParams,
    _fit_depth_profile,
    calibrate_simulator_params,
    run_calibration,
)
from alphalob.data.crypto import (
    clean_aggtrades,
    load_aggtrades,
    load_bookdepth,
    load_crypto_split,
)
from alphalob.engine.latency import NS_PER_MS, generate_bidirectional_latency_ns
from alphalob.engine.lob_engine import (
    STRAT_ORDER_DTYPE,
    InteractiveLOBEnv,
    run_matching_numba,
    run_matching_python,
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
    QUEUE_MODEL_PROB_POWER,
    QUEUE_MODEL_PROPORTIONAL,
    QUEUE_MODEL_RISK_AVERSE,
    SIDE_ASK,
    SIDE_BID,
)
from alphalob.sim.lob_sim import generate_lob_events

RAW_CRYPTO_DIR = Path("data/raw/crypto")
REAL_2024_12_01_TRADES = RAW_CRYPTO_DIR / "aggTrades" / "BTCUSDT" / "2024-12-01.parquet"
REAL_2024_12_01_DEPTH = RAW_CRYPTO_DIR / "bookDepth" / "BTCUSDT" / "2024-12-01.parquet"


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


def _build_random_strategy_orders(
    events: np.ndarray,
    n_orders: int = 250,
    seed: int = 2026,
) -> np.ndarray:
    """Create mixed limit/market/cancel strategy orders anchored around real trade ticks."""
    rng = np.random.default_rng(seed)
    t_min = int(events["ts_ns"][0])
    t_max = int(events["ts_ns"][-1])
    submit_ts = np.sort(rng.integers(t_min, max(t_min + 1, t_max), size=n_orders))

    trade_mask = events["event_type"] == EVENT_TRADE_MARKET
    if np.any(trade_mask):
        ref_ts = events["ts_ns"][trade_mask]
        ref_ticks = events["price_tick"][trade_mask]
    else:
        ref_ts = events["ts_ns"]
        ref_ticks = events["price_tick"]

    orders = np.empty(n_orders, dtype=STRAT_ORDER_DTYPE)
    placed_limit_ids: list[int] = []
    for i in range(n_orders):
        oid = i + 1
        sts = int(submit_ts[i])
        ridx = min(int(np.searchsorted(ref_ts, sts)), len(ref_ticks) - 1)
        ref_tick = int(ref_ticks[ridx])
        u = float(rng.random())
        side = int(SIDE_BID) if rng.random() < 0.5 else int(SIDE_ASK)

        if u < 0.65 or not placed_limit_ids:
            pt = max(1, ref_tick + int(rng.integers(-6, 7)))
            qty = float(np.round(rng.uniform(0.05, 1.25), 4))
            orders[i] = (oid, sts, ORDER_TYPE_LIMIT, side, pt, qty, -1)
            placed_limit_ids.append(oid)
        elif u < 0.85:
            qty = float(np.round(rng.uniform(0.05, 1.0), 4))
            orders[i] = (oid, sts, ORDER_TYPE_MARKET, side, 0, qty, -1)
        else:
            target = placed_limit_ids[int(rng.integers(0, len(placed_limit_ids)))]
            orders[i] = (oid, sts, ORDER_TYPE_CANCEL, SIDE_BID, 0, 0.0, target)

    return orders


@pytest.fixture(scope="module")
def real_2024_12_01_data() -> tuple[pl.DataFrame, pl.DataFrame, SimulatorParams, dict[str, Any]]:
    if not (REAL_2024_12_01_TRADES.exists() and REAL_2024_12_01_DEPTH.exists()):
        pytest.skip("Real Binance 2024-12-01 parquet files are required")
    trades = clean_aggtrades(load_aggtrades(RAW_CRYPTO_DIR, "BTCUSDT", "2024-12-01")).head(5_000)
    depth = load_bookdepth(RAW_CRYPTO_DIR, "BTCUSDT", "2024-12-01")
    params, diag = calibrate_simulator_params(trades, depth, tick_size=0.1, n_levels=20)
    return trades, depth, params, diag


@pytest.fixture(scope="module")
def real_sim_events_60k(
    real_2024_12_01_data: tuple[pl.DataFrame, pl.DataFrame, SimulatorParams, dict[str, Any]],
) -> np.ndarray:
    trades, _depth, params, _diag = real_2024_12_01_data
    events = generate_lob_events(trades, params, seed=42)
    assert len(events) >= 60_000, f"Expected >= 60,000 events from 5,000 trades, got {len(events)}"
    return events


# ---------------------------------------------------------------------------
# 1. Crypto Test-Period Lock
# ---------------------------------------------------------------------------


class TestCryptoTestPeriodLock:
    def test_load_crypto_split_rejects_test_when_locked(self) -> None:
        with pytest.raises(PermissionError):
            load_crypto_split(RAW_CRYPTO_DIR, split="test", allow_test=False)

        # Default allow_test must also be False (locked)
        with pytest.raises(PermissionError):
            load_crypto_split(RAW_CRYPTO_DIR, split="test")

        # Overlapping train_dates with test_dates must also raise PermissionError
        bad_cfg = {
            "crypto": {
                "symbol": "BTCUSDT",
                "train_dates": ["2024-12-01", "2024-12-08"],
                "test_dates": ["2024-12-08", "2024-12-09", "2024-12-10"],
            }
        }
        with pytest.raises(PermissionError):
            load_crypto_split(RAW_CRYPTO_DIR, split="train", allow_test=False, cfg=bad_cfg)

    def test_run_calibration_reads_only_train_dates_never_test_dates(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        cfg = load_yaml("data")
        expected_train_dates = [str(d) for d in cfg["crypto"]["train_dates"]]
        forbidden_test_dates = set(str(d) for d in cfg["crypto"]["test_dates"])
        assert expected_train_dates == [
            "2024-12-01",
            "2024-12-02",
            "2024-12-03",
            "2024-12-04",
            "2024-12-05",
            "2024-12-06",
            "2024-12-07",
        ]
        assert forbidden_test_dates == {"2024-12-08", "2024-12-09", "2024-12-10"}

        missing_train_files = [
            str(RAW_CRYPTO_DIR / kind / "BTCUSDT" / f"{d}.parquet")
            for d in expected_train_dates
            for kind in ("aggTrades", "bookDepth")
            if not (RAW_CRYPTO_DIR / kind / "BTCUSDT" / f"{d}.parquet").exists()
        ]
        if missing_train_files:
            pytest.skip(
                "real Binance parquet not available (gitignored raw data): "
                f"{len(missing_train_files)} train-date files missing"
            )

        accessed_trade_dates: list[str] = []
        accessed_depth_dates: list[str] = []
        orig_load_aggtrades = crypto_mod.load_aggtrades
        orig_load_bookdepth = crypto_mod.load_bookdepth

        def spy_load_aggtrades(raw_dir: Path | str, symbol: str, date_str: str) -> pl.DataFrame:
            accessed_trade_dates.append(date_str)
            assert date_str not in forbidden_test_dates, (
                f"Test-period lock breach: run_calibration read test trade date {date_str}"
            )
            # Load a small real slice for speed while exercising real parquet schema
            return orig_load_aggtrades(raw_dir, symbol, date_str).head(500)

        def spy_load_bookdepth(raw_dir: Path | str, symbol: str, date_str: str) -> pl.DataFrame:
            accessed_depth_dates.append(date_str)
            assert date_str not in forbidden_test_dates, (
                f"Test-period lock breach: run_calibration read test depth date {date_str}"
            )
            return orig_load_bookdepth(raw_dir, symbol, date_str).head(200)

        monkeypatch.setattr(crypto_mod, "load_aggtrades", spy_load_aggtrades)
        monkeypatch.setattr(crypto_mod, "load_bookdepth", spy_load_bookdepth)

        report_out = tmp_path / "sim_calibration_check.json"
        params, report = run_calibration(RAW_CRYPTO_DIR, report_path=report_out, cfg=cfg)

        assert accessed_trade_dates == expected_train_dates
        assert accessed_depth_dates == expected_train_dates
        assert forbidden_test_dates.isdisjoint(accessed_trade_dates)
        assert forbidden_test_dates.isdisjoint(accessed_depth_dates)
        assert params.simulated is True
        assert report["simulated"] is True
        assert report["train_dates"] == expected_train_dates
        assert report["data_range"] == "2024-12-01..2024-12-07"
        assert report_out.exists()


# ---------------------------------------------------------------------------
# 2. Real Binance Calibration Check
# ---------------------------------------------------------------------------


class TestRealBinanceCalibration:
    def test_real_2024_12_01_calibration_diagnostics_and_disclosures(
        self,
        real_2024_12_01_data: tuple[pl.DataFrame, pl.DataFrame, SimulatorParams, dict[str, Any]],
    ) -> None:
        _trades, _depth, params, diag = real_2024_12_01_data

        assert params.simulated is True
        assert diag["simulated"] is True
        assert isinstance(params.disclosure, str) and len(params.disclosure.strip()) > 0
        assert "simulated" in params.disclosure.lower()
        assert "binance" in params.disclosure.lower()
        assert diag["disclosure"] == params.disclosure

        for name in ("lambda0", "alpha", "theta", "mean_trade_rate_per_sec", "mean_trade_qty"):
            val = getattr(params, name)
            assert np.isfinite(val) and val > 0.0, f"{name} must be finite positive, got {val}"

        init_q = np.asarray(params.initial_level_qty, dtype=np.float64)
        assert init_q.shape == (20,)
        assert np.all(np.isfinite(init_q)) and np.all(init_q > 0.0)
        # Exponentially decaying equilibrium profile q_k = lambda0 * exp(-alpha * k) / theta
        expected_q = params.lambda0 * np.exp(-params.alpha * np.arange(20)) / params.theta
        np.testing.assert_allclose(init_q, expected_q, rtol=1e-9)

        mape = diag["depth_profile_mape"]
        assert np.isfinite(mape) and mape >= 0.0
        assert mape < 0.5, f"Unexpectedly high depth_profile_mape={mape}"
        assert np.isfinite(diag["depth_profile_mae"]) and diag["depth_profile_mae"] >= 0.0

        # Verify _fit_depth_profile return type annotation matches runtime 8-tuple (P2 fix)
        hints = typing.get_type_hints(_fit_depth_profile)
        ret_args = typing.get_args(hints["return"])
        assert len(ret_args) == 8
        raw_fit = _fit_depth_profile(real_2024_12_01_data[1])
        assert len(raw_fit) == 8
        for ann, val in zip(ret_args, raw_fit):
            origin = typing.get_origin(ann) or ann
            assert isinstance(val, origin)


# ---------------------------------------------------------------------------
# 3. Simulator Fidelity & Sim-to-Engine Integration Coherence
# ---------------------------------------------------------------------------


class TestSimulatorFidelity:
    def test_5000_real_trades_fidelity_determinism_and_exact_trade_replay(
        self,
        real_2024_12_01_data: tuple[pl.DataFrame, pl.DataFrame, SimulatorParams, dict[str, Any]],
    ) -> None:
        trades, _depth, params, _diag = real_2024_12_01_data
        assert trades.height == 5_000

        ev_a = generate_lob_events(trades, params, seed=42)
        ev_b = generate_lob_events(trades, params, seed=42)
        ev_diff = generate_lob_events(trades, params, seed=1337)

        assert ev_a.dtype == LOB_EVENT_DTYPE
        assert ev_a.ndim == 1 and len(ev_a) > 5_000
        assert np.all(np.diff(ev_a["ts_ns"]) >= 0), "Event timestamps must be non-decreasing"
        assert np.all(np.isfinite(ev_a["qty"])) and np.all(ev_a["qty"] > 0.0)
        assert np.all(ev_a["price_tick"] > 0)
        assert set(np.unique(ev_a["side"]).tolist()).issubset({int(SIDE_ASK), int(SIDE_BID)})

        # Determinism & seed sensitivity
        assert np.array_equal(ev_a, ev_b), "Identical seed must produce bit-identical events"
        assert not np.array_equal(ev_a, ev_diff), "Different seeds must alter simulated events"

        # Every input trade's (ts_ns, side, qty, price_tick) must match emitted EVENT_TRADE_MARKET
        trade_events = ev_a[ev_a["event_type"] == EVENT_TRADE_MARKET]
        assert len(trade_events) == trades.height

        expected_ts_ns = trades["ts_ms"].to_numpy().astype(np.int64) * np.int64(1_000_000)
        expected_side = np.where(
            trades["is_buyer_maker"].to_numpy().astype(np.bool_), SIDE_ASK, SIDE_BID
        ).astype(np.int8)
        expected_qty = trades["qty"].to_numpy().astype(np.float64)
        expected_ticks = np.maximum(
            np.rint(trades["price"].to_numpy().astype(np.float64) / params.tick_size).astype(
                np.int64
            ),
            np.int64(1),
        )

        np.testing.assert_array_equal(trade_events["ts_ns"], expected_ts_ns)
        np.testing.assert_array_equal(trade_events["side"], expected_side)
        np.testing.assert_array_equal(trade_events["qty"], expected_qty)
        np.testing.assert_array_equal(trade_events["price_tick"], expected_ticks)

        # Different seed must still replay identical real trades
        trade_events_diff = ev_diff[ev_diff["event_type"] == EVENT_TRADE_MARKET]
        assert np.array_equal(trade_events, trade_events_diff)

    def test_sim_to_engine_initial_snapshot_depth_not_double_counted(
        self,
        real_2024_12_01_data: tuple[pl.DataFrame, pl.DataFrame, SimulatorParams, dict[str, Any]],
    ) -> None:
        """Simulator EVENT_SNAPSHOT_RESET + EVENT_LIMIT_ADD MUST NOT double-count initial depth."""
        trades, _depth, params, _diag = real_2024_12_01_data
        events = generate_lob_events(trades.head(100), params, seed=42)

        env = InteractiveLOBEnv(tick_size=params.tick_size, feed_latency_ns=0)
        snap0 = env.reset(events, start_idx=0)

        assert snap0["spread_ticks"] >= 1, (
            f"Initial book crossed or empty: best_bid={snap0['best_bid_tick']}, "
            f"best_ask={snap0['best_ask_tick']}, spread={snap0['spread_ticks']}"
        )
        assert snap0["bid_depths"][0] == pytest.approx(params.initial_level_qty[0], rel=1e-9), (
            f"Initial best-bid depth mismatch (EVENT_SNAPSHOT_RESET double-add): "
            f"got {snap0['bid_depths'][0]}, expected {params.initial_level_qty[0]}"
        )
        assert snap0["ask_depths"][0] == pytest.approx(params.initial_level_qty[0], rel=1e-9), (
            f"Initial best-ask depth mismatch: "
            f"got {snap0['ask_depths'][0]}, expected {params.initial_level_qty[0]}"
        )
        # Verify ALL n_levels match calibrated initial_level_qty with zero phantom depth
        snap0_full = env.get_snapshot(n_levels=params.n_levels)
        np.testing.assert_allclose(
            snap0_full["bid_depths"],
            np.asarray(params.initial_level_qty, dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            snap0_full["ask_depths"],
            np.asarray(params.initial_level_qty, dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_sim_to_engine_book_never_crosses_on_real_trades(
        self,
        real_2024_12_01_data: tuple[pl.DataFrame, pl.DataFrame, SimulatorParams, dict[str, Any]],
        real_sim_events_60k: np.ndarray,
    ) -> None:
        """Replaying >= 5,000 real-trade simulated events in InteractiveLOBEnv MUST NEVER cross.

        Checks EVERY unique timestamp across all 5,000 real 2024-12-01 trades (no subsampling),
        and ensures no phantom resting depth accumulates beyond `params.n_levels` on either side.
        """
        trades, _depth, params, _diag = real_2024_12_01_data
        assert trades.height >= 5_000
        events = real_sim_events_60k

        env = InteractiveLOBEnv(tick_size=params.tick_size, feed_latency_ns=0)
        env.reset(events, start_idx=0)

        ts_unique = np.unique(events["ts_ns"])
        for ts in ts_unique:
            env.advance_to(int(ts))
            bb = env._best_bid_idx
            ba = env._best_ask_idx
            if bb >= 0 and ba < env._n_ticks:
                assert bb < ba, (
                    f"Crossed book in engine at ts_ns={int(ts)}: "
                    f"best_bid={env._base_tick + bb}, best_ask={env._base_tick + ba}, "
                    f"spread_ticks={ba - bb}"
                )
        # Spot-check snapshot cleanliness and zero phantom levels at stream end
        snap_end = env.get_snapshot(n_levels=params.n_levels)
        assert snap_end["spread_ticks"] >= 1
        assert np.all(snap_end["bid_depths"] >= 0.0)
        assert np.all(snap_end["ask_depths"] >= 0.0)
        assert int(np.count_nonzero(env._bid_depth > 1e-12)) <= params.n_levels
        assert int(np.count_nonzero(env._ask_depth > 1e-12)) <= params.n_levels


# ---------------------------------------------------------------------------
# 4. Numba vs Pure Python Bit-Exact Parity
# ---------------------------------------------------------------------------


class TestNumbaPythonBitExactParity:
    @pytest.mark.parametrize(
        "queue_model_id",
        [QUEUE_MODEL_RISK_AVERSE, QUEUE_MODEL_PROPORTIONAL, QUEUE_MODEL_PROB_POWER],
    )
    @pytest.mark.parametrize("alpha", [1.5, 2.0])
    def test_synthetic_corner_cases_bit_exact_parity(
        self,
        queue_model_id: np.int8,
        alpha: float,
    ) -> None:
        events = _make_events(
            [
                (1_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 0.0),
                (1_000, EVENT_LIMIT_ADD, SIDE_BID, 1000, 10.0),
                (1_000, EVENT_LIMIT_ADD, SIDE_BID, 999, 6.0),
                (1_000, EVENT_LIMIT_ADD, SIDE_ASK, 1002, 8.0),
                (1_000, EVENT_LIMIT_ADD, SIDE_ASK, 1003, 5.0),
                (2_000, EVENT_LIMIT_ADD, SIDE_BID, 1000, 12.0),
                (2_500, EVENT_LIMIT_CANCEL, SIDE_BID, 1000, 9.0),
                (3_000, EVENT_LEVEL_SET, SIDE_ASK, 1002, 4.0),
                # Trade at exact tie timestamp with an order arrival
                (4_000, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 14.0),
                (5_000, EVENT_TRADE_MARKET, SIDE_BID, 1003, 12.0),
                # Mid-stream reset
                (6_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 3.0),
                (6_000, EVENT_LEVEL_SET, SIDE_ASK, 1002, 4.0),
                (7_000, EVENT_TRADE_MARKET, SIDE_ASK, 999, 6.0),
                (8_000, EVENT_TRADE_MARKET, SIDE_BID, 1002, 10.0),
            ]
        )
        # Deliberately UNSORTED submit_ts_ns + heterogeneous latencies causing arrival reordering
        orders = _make_orders(
            [
                (10, 3_500, ORDER_TYPE_LIMIT, SIDE_BID, 1000, 3.0, -1),  # arrives at 4_000 (tie!)
                (11, 1_200, ORDER_TYPE_LIMIT, SIDE_BID, 1000, 4.0, -1),
                (12, 1_300, ORDER_TYPE_LIMIT, SIDE_BID, 1000, 2.5, -1),  # 2nd FIFO at 1000
                (13, 1_100, ORDER_TYPE_LIMIT, SIDE_ASK, 1002, 3.0, -1),
                (14, 2_800, ORDER_TYPE_CANCEL, SIDE_BID, 0, 0.0, 12),
                (15, 4_500, ORDER_TYPE_LIMIT, SIDE_BID, 1002, 6.0, -1),  # marketable cross + rest
                (16, 6_200, ORDER_TYPE_MARKET, SIDE_ASK, 0, 10.0, -1),  # exhausts bid side
                (17, 1_500, ORDER_TYPE_LIMIT, SIDE_BID, 1, 1.0, -1),  # extreme out-of-range tick
                (18, 6_500, ORDER_TYPE_LIMIT, SIDE_ASK, 1002, 2.0, -1),
                (19, 1_000, ORDER_TYPE_MARKET, SIDE_BID, 0, -1.0, -1),  # invalid qty -> rejected
            ]
        )
        latencies = np.array([500, 200, 100, 150, 300, 100, 100, 50, 200, 0], dtype=np.int64)

        f_nb, s_nb = run_matching_numba(
            events,
            orders,
            tick_size=0.1,
            queue_model_id=queue_model_id,
            queue_power_alpha=alpha,
            order_latency_ns=latencies,
            feed_latency_ns=500,
        )
        f_py, s_py = run_matching_python(
            events,
            orders,
            tick_size=0.1,
            queue_model_id=queue_model_id,
            queue_power_alpha=alpha,
            order_latency_ns=latencies,
            feed_latency_ns=500,
        )

        assert f_nb.dtype == FILL_RECORD_DTYPE
        assert f_py.dtype == FILL_RECORD_DTYPE
        assert len(f_nb) > 0
        for field in ("ts_ns", "order_id", "side", "price_tick", "qty", "is_maker"):
            assert np.array_equal(f_nb[field], f_py[field]), f"Field mismatch in {field}"
        assert np.array_equal(s_nb, s_py)

    @pytest.mark.parametrize(
        "queue_model_id",
        [QUEUE_MODEL_RISK_AVERSE, QUEUE_MODEL_PROPORTIONAL, QUEUE_MODEL_PROB_POWER],
    )
    @pytest.mark.parametrize("latency_kind", ["scalar_5ms", "jitter_array"])
    def test_20k_real_binance_sim_stream_bit_exact_parity(
        self,
        real_sim_events_60k: np.ndarray,
        queue_model_id: np.int8,
        latency_kind: str,
    ) -> None:
        ev20k = real_sim_events_60k[:20_000]
        orders = _build_random_strategy_orders(ev20k, n_orders=250, seed=9876)

        if latency_kind == "scalar_5ms":
            ord_lat: int | np.ndarray = 5 * NS_PER_MS
            feed_lat: int | np.ndarray = 5 * NS_PER_MS
        else:
            ord_lat, feed_lat = generate_bidirectional_latency_ns(
                order_base_ms=5.0,
                feed_base_ms=5.0,
                jitter_ms=2.0,
                seed=31415,
                size=len(orders),
            )

        f_nb, s_nb = run_matching_numba(
            ev20k,
            orders,
            tick_size=0.1,
            queue_model_id=queue_model_id,
            queue_power_alpha=2.0,
            order_latency_ns=ord_lat,
            feed_latency_ns=feed_lat,
        )
        f_py, s_py = run_matching_python(
            ev20k,
            orders,
            tick_size=0.1,
            queue_model_id=queue_model_id,
            queue_power_alpha=2.0,
            order_latency_ns=ord_lat,
            feed_latency_ns=feed_lat,
        )

        assert f_nb.dtype == FILL_RECORD_DTYPE
        assert len(f_nb) > 0, "Expected non-empty fills on 20k-event stream"
        for field in ("ts_ns", "order_id", "side", "price_tick", "qty", "is_maker"):
            assert np.array_equal(f_nb[field], f_py[field]), (
                f"Numba vs Python mismatch on field '{field}' "
                f"(queue_model={int(queue_model_id)}, latency={latency_kind})"
            )
        assert np.array_equal(s_nb, s_py)


# ---------------------------------------------------------------------------
# 5. Adversarial Matching Invariants
# ---------------------------------------------------------------------------


class TestAdversarialMatchingInvariants:
    def test_single_side_book_exhaustion_both_sides_no_phantom_fills(self) -> None:
        events = _make_events(
            [
                (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 0.0),
                (100, EVENT_LIMIT_ADD, SIDE_BID, 1000, 1.5),
                (100, EVENT_LIMIT_ADD, SIDE_BID, 999, 2.5),
                (100, EVENT_LIMIT_ADD, SIDE_ASK, 1001, 3.0),
                (100, EVENT_LIMIT_ADD, SIDE_ASK, 1002, 4.0),
            ]
        )
        # Huge market BUY (100.0 vs 7.0 total ask depth) + huge market SELL (100.0 vs 4.0 total bid depth)
        # followed by second market orders on both exhausted sides
        orders = _make_orders(
            [
                (1, 200, ORDER_TYPE_MARKET, SIDE_BID, 0, 100.0, -1),
                (2, 250, ORDER_TYPE_MARKET, SIDE_BID, 0, 10.0, -1),
                (3, 300, ORDER_TYPE_MARKET, SIDE_ASK, 0, 100.0, -1),
                (4, 350, ORDER_TYPE_MARKET, SIDE_ASK, 0, 10.0, -1),
            ]
        )
        f_nb, s_nb = run_matching_numba(events, orders)
        f_py, s_py = run_matching_python(events, orders)
        assert np.array_equal(f_nb, f_py) and np.array_equal(s_nb, s_py)

        buy_fills = f_nb[f_nb["order_id"] == 1]
        sell_fills = f_nb[f_nb["order_id"] == 3]
        assert float(buy_fills["qty"].sum()) == pytest.approx(7.0)
        assert float(sell_fills["qty"].sum()) == pytest.approx(4.0)
        assert len(f_nb[f_nb["order_id"] == 2]) == 0
        assert len(f_nb[f_nb["order_id"] == 4]) == 0
        assert np.all(f_nb["is_maker"] == 0)
        assert s_nb[0] == ORDER_STATUS_PARTIAL
        assert s_nb[1] == ORDER_STATUS_CANCELLED
        assert s_nb[2] == ORDER_STATUS_PARTIAL
        assert s_nb[3] == ORDER_STATUS_CANCELLED

    def test_queue_priority_and_cancellation_monotonicity(self) -> None:
        # 1. Exact queue priority: order behind ahead_qty=10.0 gets 0 fill on trade=9.99,
        #    and fills only the excess once ahead_qty clears.
        events_qp = _make_events(
            [
                (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 500, 0.0),
                (100, EVENT_LIMIT_ADD, SIDE_BID, 500, 10.0),
                (100, EVENT_LIMIT_ADD, SIDE_ASK, 502, 10.0),
                (300, EVENT_TRADE_MARKET, SIDE_ASK, 500, 9.99),
                (400, EVENT_TRADE_MARKET, SIDE_ASK, 500, 1.01),
            ]
        )
        orders_qp = _make_orders([(1, 200, ORDER_TYPE_LIMIT, SIDE_BID, 500, 5.0, -1)])
        f_qp, s_qp = run_matching_numba(events_qp, orders_qp)
        assert len(f_qp) == 1
        assert f_qp[0]["ts_ns"] == 400
        assert f_qp[0]["qty"] == pytest.approx(1.0)
        assert f_qp[0]["is_maker"] == 1
        assert s_qp[0] == ORDER_STATUS_PARTIAL

        # 2. Monotonicity across 15 randomized cancel-heavy scenarios (both bid and ask):
        #    filled_qty(RiskAverse) <= filled_qty(Proportional)
        #    filled_qty(RiskAverse) <= filled_qty(ProbPower)
        rng = np.random.default_rng(2025)
        strict_diff_observed = False
        for trial in range(15):
            side = SIDE_BID if trial % 2 == 0 else SIDE_ASK
            opp_side = SIDE_ASK if side == SIDE_BID else SIDE_BID
            pt = 1000 if side == SIDE_BID else 1002
            init_q = float(np.round(rng.uniform(5.0, 20.0), 3))
            add_behind_q = float(np.round(rng.uniform(5.0, 25.0), 3))
            cancel1_q = float(np.round(rng.uniform(2.0, add_behind_q + init_q * 0.5), 3))
            trade_q = float(np.round(rng.uniform(init_q * 0.6, init_q * 1.4), 3))

            ev = _make_events(
                [
                    (100, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 0.0),
                    (100, EVENT_LIMIT_ADD, SIDE_BID, 1000, init_q if side == SIDE_BID else 10.0),
                    (100, EVENT_LIMIT_ADD, SIDE_ASK, 1002, init_q if side == SIDE_ASK else 10.0),
                    (250, EVENT_LIMIT_ADD, side, pt, add_behind_q),
                    (300, EVENT_LIMIT_CANCEL, side, pt, cancel1_q),
                    (400, EVENT_TRADE_MARKET, opp_side, pt, trade_q),
                ]
            )
            ords = _make_orders([(1, 150, ORDER_TYPE_LIMIT, side, pt, 10.0, -1)])

            f_ra, _ = run_matching_numba(ev, ords, queue_model_id=QUEUE_MODEL_RISK_AVERSE)
            f_pr, _ = run_matching_numba(ev, ords, queue_model_id=QUEUE_MODEL_PROPORTIONAL)
            f_pp, _ = run_matching_numba(ev, ords, queue_model_id=QUEUE_MODEL_PROB_POWER)

            q_ra = float(f_ra["qty"].sum()) if len(f_ra) else 0.0
            q_pr = float(f_pr["qty"].sum()) if len(f_pr) else 0.0
            q_pp = float(f_pp["qty"].sum()) if len(f_pp) else 0.0

            assert q_ra <= q_pr + 1e-12, f"Trial {trial}: RiskAverse {q_ra} > Proportional {q_pr}"
            assert q_ra <= q_pp + 1e-12, f"Trial {trial}: RiskAverse {q_ra} > ProbPower {q_pp}"
            if q_ra < q_pr - 1e-9:
                strict_diff_observed = True

        assert strict_diff_observed, "Expected at least one trial where RiskAverse < Proportional"

    def test_latency_prevents_front_running_at_half_latency(self) -> None:
        t0 = 100_000_000
        lat = 10_000_000  # 10ms
        events = _make_events(
            [
                (0, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 0.0),
                (0, EVENT_LIMIT_ADD, SIDE_ASK, 1002, 5.0),
                # Trade at t0 + L/2 = 105ms: order submitted at t0 MUST NOT fill!
                (t0 + lat // 2, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 5.0),
                # Trade at t0 + L = 110ms (exact tie): conservative tie-break -> MUST NOT fill!
                (t0 + lat, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 5.0),
                # Trade at t0 + L + 1: order HAS arrived -> MUST fill!
                (t0 + lat + 1, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 3.0),
            ]
        )
        orders = _make_orders([(1, t0, ORDER_TYPE_LIMIT, SIDE_BID, 1000, 3.0, -1)])
        f_nb, s_nb = run_matching_numba(events, orders, order_latency_ns=lat)
        f_py, s_py = run_matching_python(events, orders, order_latency_ns=lat)

        assert np.array_equal(f_nb, f_py) and np.array_equal(s_nb, s_py)
        assert len(f_nb) == 1
        assert int(f_nb[0]["ts_ns"]) == t0 + lat + 1
        assert float(f_nb[0]["qty"]) == pytest.approx(3.0)
        assert s_nb[0] == ORDER_STATUS_FILLED

    def test_interactive_env_feed_latency_causal_isolation(self) -> None:
        feed_lat = 5_000_000  # 5ms

        # Case A: Mid-stream price/depth updates & own taker fills within last feed_latency_ns
        events_mid = _make_events(
            [
                (10_000_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 0.0),
                (10_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1000, 10.0),
                (10_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 1002, 10.0),
                # Update at t = 13ms: new better bid 1001 qty=25.0
                (13_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1001, 25.0),
                # Update at t = 16ms: ask drops to 1001.5 -> tick 1003 add
                (16_000_000, EVENT_LIMIT_CANCEL, SIDE_ASK, 1002, 6.0),
            ]
        )
        env = InteractiveLOBEnv(
            tick_size=0.1,
            order_latency_ns=1_000_000,
            feed_latency_ns=feed_lat,
        )
        s0 = env.reset(events_mid, start_idx=0)
        assert s0["best_bid_tick"] == 1000 and s0["ask_depths"][0] == pytest.approx(10.0)

        # Advance to t=14ms -> 13ms update happened 1ms ago (< 5ms feed_latency_ns): MUST NOT leak!
        env.advance_to(14_000_000)
        s14 = env.get_snapshot(3)
        assert s14["best_bid_tick"] == 1000
        assert s14["bid_depths"][0] == pytest.approx(10.0)

        # Advance to t=17.999999ms -> 13ms update happened 4.999999ms ago (< 5ms): STILL hidden!
        env.advance_to(17_999_999)
        s17 = env.get_snapshot(3)
        assert s17["best_bid_tick"] == 1000

        # Advance to t=18ms -> 13ms update happened 5ms ago: NOW visible, while 16ms cancel hidden!
        env.advance_to(18_000_000)
        s18 = env.get_snapshot(3)
        assert s18["best_bid_tick"] == 1001
        assert s18["bid_depths"][0] == pytest.approx(25.0)
        assert s18["ask_depths"][0] == pytest.approx(10.0)

        # Advance to t=21ms -> 16ms cancel now visible (ask_depths[0] == 4.0)
        env.advance_to(21_000_000)
        s21 = env.get_snapshot(3)
        assert s21["ask_depths"][0] == pytest.approx(4.0)

        # Case B: Trade occurring at t0 (right after initial snapshot, as emitted by lob_sim)
        # MUST NOT leak into get_snapshot() before t0 + feed_latency_ns!
        events_t0_trade = _make_events(
            [
                (10_000_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 1000, 0.0),
                (10_000_000, EVENT_LIMIT_ADD, SIDE_BID, 1000, 10.0),
                (10_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 1002, 10.0),
                (10_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 1000, 7.0),
            ]
        )
        env_t0 = InteractiveLOBEnv(tick_size=0.1, feed_latency_ns=feed_lat)
        snap_init = env_t0.reset(events_t0_trade, start_idx=0)
        assert snap_init["bid_depths"][0] == pytest.approx(10.0)

        # Only 1ms elapsed (< 5ms feed_latency_ns): trade at t=10ms MUST NOT leak yet!
        env_t0.advance_to(11_000_000)
        snap_11ms = env_t0.get_snapshot(3)
        assert snap_11ms["bid_depths"][0] == pytest.approx(10.0), (
            f"Feed latency causal leak at t0: trade at t=10ms leaked at t=11ms "
            f"(feed_latency_ns=5ms); got bid_depths[0]={snap_11ms['bid_depths'][0]} instead of 10.0"
        )

        # At t=15ms (5ms elapsed == feed_latency_ns): NOW trade impact should be visible!
        env_t0.advance_to(15_000_000)
        snap_15ms = env_t0.get_snapshot(3)
        assert snap_15ms["bid_depths"][0] == pytest.approx(3.0)

        # Case C: reset(start_idx > 0) right after t0 trade + own taker fill at t0
        # MUST NOT leak into delayed feed snapshot before t0 + feed_latency_ns
        env_start = InteractiveLOBEnv(tick_size=0.1, order_latency_ns=0, feed_latency_ns=feed_lat)
        snap_s = env_start.reset(events_t0_trade, start_idx=4)
        assert snap_s["bid_depths"][0] == pytest.approx(10.0)
        assert snap_s["ask_depths"][0] == pytest.approx(10.0)
        # Submit an immediate market BUY of 4.0 at t0 (consumes ask on exchange book at t0)
        env_start.submit_order(ORDER_TYPE_MARKET, SIDE_BID, 0, 4.0)
        env_start.advance_to(14_999_999)
        snap_pre = env_start.get_snapshot(3)
        assert snap_pre["bid_depths"][0] == pytest.approx(10.0)
        assert snap_pre["ask_depths"][0] == pytest.approx(10.0)
        env_start.advance_to(15_000_000)
        snap_post = env_start.get_snapshot(3)
        assert snap_post["bid_depths"][0] == pytest.approx(3.0)
        assert snap_post["ask_depths"][0] == pytest.approx(6.0)

    def test_conservation_and_maker_taker_accuracy(
        self,
        real_sim_events_60k: np.ndarray,
    ) -> None:
        ev20k = real_sim_events_60k[:20_000]
        orders = _build_random_strategy_orders(ev20k, n_orders=300, seed=4242)
        lat_arr, _ = generate_bidirectional_latency_ns(
            order_base_ms=5.0, feed_base_ms=5.0, jitter_ms=1.5, seed=99, size=len(orders)
        )

        fills, statuses = run_matching_numba(
            ev20k,
            orders,
            tick_size=0.1,
            queue_model_id=QUEUE_MODEL_PROB_POWER,
            order_latency_ns=lat_arr,
        )

        assert len(fills) > 0
        # Non-negative / strictly positive finite fill quantities & monotonic fill timestamps
        assert np.all(np.isfinite(fills["qty"])) and np.all(fills["qty"] > 0.0)
        assert np.all(np.diff(fills["ts_ns"]) >= 0)
        assert set(np.unique(fills["is_maker"]).tolist()).issubset({0, 1})

        # Index orders by order_id
        order_map: dict[int, tuple[int, int, int, float, int]] = {}
        for i in range(len(orders)):
            oid = int(orders[i]["order_id"])
            order_map[oid] = (
                i,
                int(orders[i]["order_type"]),
                int(orders[i]["side"]),
                float(orders[i]["qty"]),
                int(orders[i]["submit_ts_ns"]) + int(lat_arr[i]),
            )

        filled_by_oid: dict[int, float] = {}
        for f in fills:
            oid = int(f["order_id"])
            assert oid in order_map
            idx, otype, oside, oqty, arrival_ts = order_map[oid]
            assert otype != int(ORDER_TYPE_CANCEL), "Cancel orders must never produce fills"
            assert int(f["side"]) == oside
            assert int(f["ts_ns"]) >= arrival_ts, "Fill occurred before order arrival (latency leak)"
            if otype == int(ORDER_TYPE_MARKET):
                assert int(f["is_maker"]) == 0, "Market order fills must always have is_maker=0"
                assert int(f["ts_ns"]) == arrival_ts
            elif otype == int(ORDER_TYPE_LIMIT):
                if int(f["ts_ns"]) == arrival_ts:
                    # Immediate crossing at arrival is taker; passive fills occur on later trades
                    assert int(f["is_maker"]) == 0
                else:
                    assert int(f["is_maker"]) == 1
            filled_by_oid[oid] = filled_by_oid.get(oid, 0.0) + float(f["qty"])

        for i in range(len(orders)):
            oid = int(orders[i]["order_id"])
            otype = int(orders[i]["order_type"])
            oqty = float(orders[i]["qty"])
            st = int(statuses[i])
            tot_f = filled_by_oid.get(oid, 0.0)
            if otype == int(ORDER_TYPE_CANCEL):
                assert tot_f == 0.0
                assert st in (int(ORDER_STATUS_FILLED), int(ORDER_STATUS_REJECTED))
            else:
                assert tot_f <= oqty + 1e-12, f"Order {oid} overfilled: {tot_f} > {oqty}"
                if st == int(ORDER_STATUS_FILLED):
                    assert tot_f == pytest.approx(oqty, abs=1e-9)
                elif st == int(ORDER_STATUS_PARTIAL):
                    assert 0.0 < tot_f < oqty + 1e-9
                elif st == int(ORDER_STATUS_ACTIVE):
                    assert tot_f == 0.0


# ---------------------------------------------------------------------------
# 6. Warm Speedup Sanity (50,000+ Events, JIT Warmup Separated)
# ---------------------------------------------------------------------------


class TestWarmSpeedupSanity:
    def test_numba_warm_speedup_50k_plus_events_with_bit_exact_parity(
        self,
        real_sim_events_60k: np.ndarray,
    ) -> None:
        events = real_sim_events_60k[:60_000]
        assert len(events) >= 50_000
        orders = _build_random_strategy_orders(events, n_orders=300, seed=777)

        # Explicit JIT warmup call (excluded from warm timing)
        _ = run_matching_numba(
            events[:200],
            orders[:5],
            tick_size=0.1,
            queue_model_id=QUEUE_MODEL_PROB_POWER,
            order_latency_ns=5 * NS_PER_MS,
        )

        # Measure warm Numba (median of 3 runs)
        nb_times: list[float] = []
        f_nb = np.empty(0, dtype=FILL_RECORD_DTYPE)
        s_nb = np.empty(0, dtype=np.int8)
        for _ in range(3):
            t0 = time.perf_counter()
            f_nb, s_nb = run_matching_numba(
                events,
                orders,
                tick_size=0.1,
                queue_model_id=QUEUE_MODEL_PROB_POWER,
                order_latency_ns=5 * NS_PER_MS,
            )
            nb_times.append(time.perf_counter() - t0)
        warm_nb_s = float(np.median(nb_times))

        # Measure pure Python reference
        t0 = time.perf_counter()
        f_py, s_py = run_matching_python(
            events,
            orders,
            tick_size=0.1,
            queue_model_id=QUEUE_MODEL_PROB_POWER,
            order_latency_ns=5 * NS_PER_MS,
        )
        py_s = time.perf_counter() - t0

        speedup = py_s / warm_nb_s
        assert len(f_nb) > 0
        assert np.array_equal(f_nb, f_py), "Numba vs Python fills differ on 60k benchmark stream"
        assert np.array_equal(s_nb, s_py), "Numba vs Python statuses differ on 60k benchmark stream"
        assert speedup >= 5.0, (
            f"Warm Numba speedup too low: {speedup:.2f}x "
            f"(numba={warm_nb_s * 1000:.2f}ms, python={py_s * 1000:.2f}ms)"
        )
