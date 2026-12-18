"""Unit tests for crypto loader, simulator calibration, and hybrid L2 LOB simulator."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from alphalob.data.calibrate import (
    DEFAULT_DISCLOSURE,
    SimulatorParams,
    calibrate_simulator_params,
    run_calibration,
)
from alphalob.data.crypto import (
    clean_aggtrades,
    load_aggtrades,
    load_bookdepth,
    load_crypto_split,
)
from alphalob.schema import (
    CRYPTO_DEPTH_SCHEMA,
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
from alphalob.sim.lob_sim import generate_lob_events, slice_trade_window

RAW_CRYPTO_DIR = Path("data/raw/crypto")
REAL_TRAIN_TRADES = RAW_CRYPTO_DIR / "aggTrades" / "BTCUSDT" / "2024-12-01.parquet"
REAL_TRAIN_DEPTH = RAW_CRYPTO_DIR / "bookDepth" / "BTCUSDT" / "2024-12-01.parquet"


def _make_synthetic_trades(
    n: int = 2000,
    start_ts_ms: int = 1_733_011_200_000,
    dt_ms: int = 100,
    base_price: float = 97_000.0,
    tick_size: float = 0.1,
    impact_ticks_per_unit: float = 4.0,
    seed: int = 123,
) -> pl.DataFrame:
    """Create deterministic synthetic aggTrades with known signed-volume price impact."""
    rng = np.random.default_rng(seed)
    ts_ms = start_ts_ms + np.arange(n, dtype=np.int64) * dt_ms
    is_buyer_maker = rng.random(n) < 0.5
    qty = np.round(rng.exponential(scale=0.2, size=n) + 0.005, 4)
    signs = np.where(is_buyer_maker, -1.0, 1.0)
    noise_ticks = rng.normal(0.0, 0.2, size=n)
    dp_ticks = impact_ticks_per_unit * signs * qty + noise_ticks
    prices = base_price + np.cumsum(dp_ticks) * tick_size
    prices = np.round(prices / tick_size) * tick_size

    return pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "price": prices.astype(np.float64),
            "qty": qty.astype(np.float64),
            "is_buyer_maker": is_buyer_maker,
        },
        schema=CRYPTO_TRADES_SCHEMA,
    )


def _make_synthetic_depth(
    n_snapshots: int = 50,
    start_ts_ms: int = 1_733_011_200_000,
    alpha_true: float = 0.35,
    base_band_depth: float = 1800.0,
    ref_price: float = 97_000.0,
) -> pl.DataFrame:
    """Create deterministic synthetic bookDepth with known exponential band decay."""
    pcts_pos = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    inc = base_band_depth * np.exp(-alpha_true * (pcts_pos - 1.0))
    cum = np.cumsum(inc)

    rows_ts: list[int] = []
    rows_pct: list[float] = []
    rows_depth: list[float] = []
    rows_notional: list[float] = []

    for s in range(n_snapshots):
        ts = start_ts_ms + s * 30_000
        for side_sign in (-1.0, 1.0):
            for p, d in zip(pcts_pos, cum):
                rows_ts.append(ts)
                rows_pct.append(float(side_sign * p))
                rows_depth.append(float(d))
                rows_notional.append(float(d * ref_price))

    return pl.DataFrame(
        {
            "ts_ms": rows_ts,
            "percentage": rows_pct,
            "depth": rows_depth,
            "notional": rows_notional,
        },
        schema=CRYPTO_DEPTH_SCHEMA,
    )


def _write_temp_crypto_dataset(
    tmp_path: Path,
    dates: list[str],
    symbol: str = "BTCUSDT",
) -> Path:
    raw_dir = tmp_path / "crypto"
    t_dir = raw_dir / "aggTrades" / symbol
    d_dir = raw_dir / "bookDepth" / symbol
    t_dir.mkdir(parents=True, exist_ok=True)
    d_dir.mkdir(parents=True, exist_ok=True)

    for idx, date_str in enumerate(dates):
        base_ts = 1_733_011_200_000 + idx * 86_400_000
        trades = _make_synthetic_trades(n=400, start_ts_ms=base_ts, seed=100 + idx)
        depth = _make_synthetic_depth(n_snapshots=10, start_ts_ms=base_ts)
        trades.write_parquet(t_dir / f"{date_str}.parquet")
        depth.write_parquet(d_dir / f"{date_str}.parquet")
    return raw_dir


class TestCryptoLoaderAndLock:
    def test_clean_aggtrades_filters_invalid_and_sorts(self) -> None:
        raw = pl.DataFrame(
            {
                "ts_ms": [300, 100, 200, 250, 260, 270],
                "price": [100.0, 99.5, -1.0, 100.2, 0.0, float("nan")],
                "qty": [0.5, 0.2, 0.1, -0.3, 0.4, 0.1],
                "is_buyer_maker": [True, False, True, False, True, False],
            },
            schema=CRYPTO_TRADES_SCHEMA,
        )
        cleaned = clean_aggtrades(raw)
        validate_polars_schema(cleaned, CRYPTO_TRADES_SCHEMA)
        assert cleaned.height == 2
        assert cleaned["ts_ms"].to_list() == [100, 300]
        assert (cleaned["price"] > 0).all()
        assert (cleaned["qty"] > 0).all()

    def test_load_aggtrades_and_bookdepth_schema(self, tmp_path: Path) -> None:
        raw_dir = _write_temp_crypto_dataset(tmp_path, ["2024-12-01"])
        trades = load_aggtrades(raw_dir, "BTCUSDT", "2024-12-01")
        depth = load_bookdepth(raw_dir, "BTCUSDT", "2024-12-01")

        validate_polars_schema(trades, CRYPTO_TRADES_SCHEMA)
        validate_polars_schema(depth, CRYPTO_DEPTH_SCHEMA)
        assert trades["ts_ms"].is_sorted()
        assert depth.select(["ts_ms", "percentage"]).equals(
            depth.select(["ts_ms", "percentage"]).sort(["ts_ms", "percentage"])
        )

    def test_test_period_lock_enforced(self, tmp_path: Path) -> None:
        raw_dir = _write_temp_crypto_dataset(tmp_path, ["2024-12-01", "2024-12-08"])
        cfg = {
            "crypto": {
                "symbol": "BTCUSDT",
                "train_dates": ["2024-12-01"],
                "test_dates": ["2024-12-08"],
            }
        }
        with pytest.raises(PermissionError):
            load_crypto_split(raw_dir, split="test", allow_test=False, cfg=cfg)

        # Explicit allow_test=True succeeds
        test_data = load_crypto_split(raw_dir, split="test", allow_test=True, cfg=cfg)
        assert list(test_data.keys()) == ["2024-12-08"]

        # Train split works with allow_test=False
        train_data = load_crypto_split(raw_dir, split="train", allow_test=False, cfg=cfg)
        assert list(train_data.keys()) == ["2024-12-01"]

        # Misconfigured overlapping train/test dates also triggers PermissionError
        bad_cfg = {
            "crypto": {
                "symbol": "BTCUSDT",
                "train_dates": ["2024-12-01", "2024-12-08"],
                "test_dates": ["2024-12-08"],
            }
        }
        with pytest.raises(PermissionError):
            load_crypto_split(raw_dir, split="train", allow_test=False, cfg=bad_cfg)

        with pytest.raises(ValueError):
            load_crypto_split(raw_dir, split="val", allow_test=False, cfg=cfg)


class TestCalibration:
    def test_calibrate_synthetic_recovers_decay_and_impact(self) -> None:
        trades = _make_synthetic_trades(n=3000, impact_ticks_per_unit=4.0, seed=7)
        depth = _make_synthetic_depth(n_snapshots=30, alpha_true=0.35)

        params, diag = calibrate_simulator_params(trades, depth, tick_size=0.1, n_levels=20)

        assert isinstance(params, SimulatorParams)
        assert params.simulated is True
        assert params.disclosure == DEFAULT_DISCLOSURE
        assert len(params.initial_level_qty) == 20
        assert all(q > 0 for q in params.initial_level_qty)
        assert params.base_spread_ticks >= 1
        assert abs(params.alpha - 0.35) < 0.05
        assert params.impact_coef > 2.5

        # Equilibrium depth q_k == lambda_k / theta
        expected_q = (
            params.lambda0 * np.exp(-params.alpha * np.arange(params.n_levels)) / params.theta
        )
        np.testing.assert_allclose(params.initial_level_qty, expected_q, rtol=1e-9)

        # Required diagnostics keys
        required_keys = {
            "depth_profile_mape",
            "depth_profile_mae",
            "trade_rate_per_sec",
            "impact_r2",
            "impact_mae_ticks",
            "n_trades_used",
            "n_depth_rows_used",
            "simulated",
            "disclosure",
        }
        assert required_keys.issubset(diag.keys())
        assert diag["simulated"] is True
        assert diag["depth_profile_mape"] < 0.02
        assert diag["impact_r2"] > 0.7
        assert diag["n_trades_used"] == 3000
        assert diag["n_depth_rows_used"] == depth.height

    def test_run_calibration_uses_train_only_and_writes_report(self, tmp_path: Path) -> None:
        # Deliberately omit test-date files: if run_calibration touched test dates, it would crash!
        raw_dir = _write_temp_crypto_dataset(tmp_path, ["2024-12-01", "2024-12-02"])
        cfg = {
            "crypto": {
                "symbol": "BTCUSDT",
                "tick_size": 0.1,
                "train_dates": ["2024-12-01", "2024-12-02"],
                "test_dates": ["2024-12-08", "2024-12-09"],
                "simulator": {"n_levels": 15},
            }
        }
        report_path = tmp_path / "reports" / "sim_calibration.json"
        params, report = run_calibration(raw_dir, report_path=report_path, cfg=cfg)

        assert params.n_levels == 15
        assert report_path.exists()
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
        assert loaded["simulated"] is True
        assert loaded["data_range"] == "2024-12-01..2024-12-02"
        assert "git_commit" in loaded and isinstance(loaded["git_commit"], str)
        assert "config_hash" in loaded and len(loaded["config_hash"]) == 12
        assert report["train_dates"] == ["2024-12-01", "2024-12-02"]

    @pytest.mark.skipif(
        not (REAL_TRAIN_TRADES.exists() and REAL_TRAIN_DEPTH.exists()),
        reason="Real Binance 2024-12-01 train parquet not present",
    )
    def test_calibrate_on_real_2024_12_01_train_slice(self) -> None:
        trades = clean_aggtrades(load_aggtrades(RAW_CRYPTO_DIR, "BTCUSDT", "2024-12-01")).head(
            50_000
        )
        depth = load_bookdepth(RAW_CRYPTO_DIR, "BTCUSDT", "2024-12-01")

        params, diag = calibrate_simulator_params(trades, depth, tick_size=0.1, n_levels=20)
        assert params.simulated is True
        assert 0.05 <= params.alpha <= 1.5
        assert params.lambda0 > 0
        assert params.theta > 0
        assert params.impact_coef > 0
        assert diag["depth_profile_mape"] < 0.25
        assert diag["impact_r2"] > 0.05
        assert diag["trade_rate_per_sec"] > 1.0


class TestHybridLOBSimulator:
    def test_schema_determinism_monotonicity_and_trade_fidelity(self) -> None:
        trades = _make_synthetic_trades(n=500, seed=42)
        depth = _make_synthetic_depth(n_snapshots=10)
        params, _ = calibrate_simulator_params(trades, depth, tick_size=0.1, n_levels=10)

        ev1 = generate_lob_events(trades, params, seed=42)
        ev2 = generate_lob_events(trades, params, seed=42)
        ev3 = generate_lob_events(trades, params, seed=99)

        # Exact dtype and non-empty
        assert ev1.dtype == LOB_EVENT_DTYPE
        assert ev1.ndim == 1
        assert len(ev1) > len(trades) + 2 * params.n_levels

        # Bit-for-bit determinism for fixed seed
        assert np.array_equal(ev1, ev2)
        # Different seed alters simulated background events
        assert not np.array_equal(ev1, ev3)

        # Starts with EVENT_SNAPSHOT_RESET (sets bid k=0) followed by remaining 2*n_levels - 1 initial EVENT_LIMIT_ADD
        assert ev1["event_type"][0] == EVENT_SNAPSHOT_RESET
        assert ev1["side"][0] == SIDE_BID
        assert np.isclose(ev1["qty"][0], params.initial_level_qty[0])
        assert np.all(ev1["event_type"][1 : 2 * params.n_levels] == EVENT_LIMIT_ADD)

        # Strict invariants across entire stream
        assert np.all(np.diff(ev1["ts_ns"]) >= 0)
        assert np.all(np.isfinite(ev1["qty"])) and np.all(ev1["qty"] > 0.0)
        assert np.all(ev1["price_tick"] > 0)
        assert np.all((ev1["side"] == SIDE_BID) | (ev1["side"] == SIDE_ASK))
        valid_types = {
            EVENT_SNAPSHOT_RESET,
            EVENT_LIMIT_ADD,
            EVENT_LIMIT_CANCEL,
            EVENT_TRADE_MARKET,
        }
        assert set(np.unique(ev1["event_type"]).tolist()).issubset(valid_types)

        # Exact real trade replay fidelity
        trade_events = ev1[ev1["event_type"] == EVENT_TRADE_MARKET]
        assert len(trade_events) == trades.height
        np.testing.assert_array_equal(
            trade_events["ts_ns"], trades["ts_ms"].to_numpy() * 1_000_000
        )
        np.testing.assert_allclose(trade_events["qty"], trades["qty"].to_numpy(), rtol=0, atol=0)
        expected_sides = np.where(
            trades["is_buyer_maker"].to_numpy(), SIDE_ASK, SIDE_BID
        ).astype(np.int8)
        np.testing.assert_array_equal(trade_events["side"], expected_sides)
        expected_ticks = np.rint(trades["price"].to_numpy() / params.tick_size).astype(np.int64)
        np.testing.assert_array_equal(trade_events["price_tick"], expected_ticks)

        # Seed-3 must still replay the exact same real trades!
        trade_events_3 = ev3[ev3["event_type"] == EVENT_TRADE_MARKET]
        assert np.array_equal(trade_events, trade_events_3)

    def test_book_never_crosses_on_replay(self) -> None:
        trades = _make_synthetic_trades(n=300, impact_ticks_per_unit=15.0, seed=55)
        params = SimulatorParams(
            tick_size=0.1,
            n_levels=10,
            lambda0=1.2,
            alpha=0.3,
            theta=0.4,
            base_spread_ticks=1,
            mean_trade_rate_per_sec=10.0,
            mean_trade_qty=0.2,
        )
        events = generate_lob_events(trades, params, seed=42)

        bids: dict[int, float] = {}
        asks: dict[int, float] = {}
        for row in events:
            et = int(row["event_type"])
            sd = int(row["side"])
            pt = int(row["price_tick"])
            qt = float(row["qty"])
            if et == EVENT_SNAPSHOT_RESET:
                bids.clear()
                asks.clear()
                if qt > 1e-12:
                    book = bids if sd == SIDE_BID else asks
                    book[pt] = qt
            elif et == EVENT_LIMIT_ADD:
                book = bids if sd == SIDE_BID else asks
                book[pt] = book.get(pt, 0.0) + qt
            elif et == EVENT_LIMIT_CANCEL:
                book = bids if sd == SIDE_BID else asks
                new_q = book.get(pt, 0.0) - qt
                assert new_q >= -1e-7, f"Over-cancelled resting qty at tick {pt}: {new_q}"
                if new_q <= 1e-12:
                    book.pop(pt, None)
                else:
                    book[pt] = new_q
            elif et == EVENT_TRADE_MARKET:
                # Matches lob_engine contract: sweep resting depth up to trade price_tick `pt`
                book = asks if sd == SIDE_BID else bids
                rem = qt
                for tk in sorted(book.keys(), reverse=bool(sd == int(SIDE_ASK))):
                    if rem <= 1e-12:
                        break
                    if sd == SIDE_BID and tk > pt:
                        break
                    if sd == SIDE_ASK and tk < pt:
                        break
                    avail = book[tk]
                    take = min(avail, rem)
                    rem -= take
                    if avail - take <= 1e-12:
                        book.pop(tk, None)
                    else:
                        book[tk] = avail - take
            if bids and asks:
                assert max(bids.keys()) < min(asks.keys()), (
                    f"Crossed book: best_bid={max(bids.keys())}, best_ask={min(asks.keys())}"
                )

    def test_edge_cases_empty_max_trades_and_low_price(self) -> None:
        params = SimulatorParams(tick_size=0.1, n_levels=10, lambda0=1.0, alpha=0.3, theta=0.5)
        empty_df = pl.DataFrame(schema=CRYPTO_TRADES_SCHEMA)
        assert len(generate_lob_events(empty_df, params)) == 0

        trades = _make_synthetic_trades(n=50, base_price=0.4, impact_ticks_per_unit=0.0, seed=1)
        assert len(generate_lob_events(trades, params, max_trades=0)) == 0

        ev = generate_lob_events(trades, params, max_trades=20, seed=42)
        assert ev.dtype == LOB_EVENT_DTYPE
        assert np.all(ev["price_tick"] > 0)
        assert np.sum(ev["event_type"] == EVENT_TRADE_MARKET) == 20

    def test_slice_trade_window(self) -> None:
        trades = _make_synthetic_trades(n=100, start_ts_ms=1_000_000, dt_ms=1000)
        w = slice_trade_window(trades, start_ts_ms=1_010_000, duration_sec=20)
        validate_polars_schema(w, CRYPTO_TRADES_SCHEMA)
        assert w.height == 20
        assert int(w["ts_ms"][0]) == 1_010_000
        assert int(w["ts_ms"][-1]) == 1_029_000

        with pytest.raises(ValueError):
            slice_trade_window(trades, start_ts_ms=1_000_000, duration_sec=0)

    def test_generation_speed_200k_events_under_2s(self) -> None:
        if REAL_TRAIN_TRADES.exists() and REAL_TRAIN_DEPTH.exists():
            trades = clean_aggtrades(
                load_aggtrades(RAW_CRYPTO_DIR, "BTCUSDT", "2024-12-01")
            ).head(40_000)
            depth = load_bookdepth(RAW_CRYPTO_DIR, "BTCUSDT", "2024-12-01")
            params, _ = calibrate_simulator_params(trades.head(10_000), depth)
        else:
            trades = _make_synthetic_trades(n=40_000, dt_ms=120, seed=42)
            depth = _make_synthetic_depth(n_snapshots=10)
            params, _ = calibrate_simulator_params(trades.head(5_000), depth)

        # Warm up Numba JIT on tiny slice
        _ = generate_lob_events(trades.head(20), params, seed=42)

        t0 = time.perf_counter()
        events = generate_lob_events(trades, params, seed=42)
        elapsed = time.perf_counter() - t0

        assert len(events) >= 200_000, f"Expected >= 200k events, got {len(events)}"
        assert elapsed < 2.0, f"Event generation too slow: {len(events)} events in {elapsed:.3f}s"
