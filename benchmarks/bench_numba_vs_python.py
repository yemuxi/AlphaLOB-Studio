"""Benchmark Numba @njit vs pure Python L2 LOB matching engine with bit-exact parity check.

Measures:
- Cold JIT compile / cache-load + first execution latency (`numba_cold_ms`) in a fresh subprocess.
- Warm post-JIT Numba execution time median across repeats (`numba_warm_ms_median`).
- Pure Python reference execution time median (`python_ms_median`).
- Asserts 100% bit-exact fill and order-status parity between Numba and Python.

SIMULATION DISCLOSURE:
- L2 book events are simulated and calibrated on real Binance train-split `aggTrades` & `bookDepth`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alphalob.config import compute_config_hash, get_git_commit, load_yaml
from alphalob.data.calibrate import (
    DEFAULT_DISCLOSURE,
    SimulatorParams,
    calibrate_simulator_params,
)
from alphalob.data.crypto import clean_aggtrades, load_aggtrades, load_bookdepth
from alphalob.engine.latency import generate_latency_ns
from alphalob.engine.lob_engine import (
    STRAT_ORDER_DTYPE,
    run_matching_numba,
    run_matching_python,
)
from alphalob.schema import (
    CRYPTO_TRADES_SCHEMA,
    ORDER_TYPE_CANCEL,
    ORDER_TYPE_LIMIT,
    ORDER_TYPE_MARKET,
    SIDE_ASK,
    SIDE_BID,
)
from alphalob.sim.lob_sim import generate_lob_events


def _load_bench_defaults() -> tuple[int, int, str, float, float, float]:
    try:
        cfg = load_yaml("exec")
        b = cfg.get("benchmarks", {})
        e = cfg.get("engine", {})
        return (
            int(b.get("numba_vs_python_events", 200_000)),
            int(b.get("numba_vs_python_repeats", 3)),
            str(e.get("default_queue_model", "prob_power")),
            float(e.get("queue_power_alpha", 2.0)),
            float(e.get("tick_size", 0.1)),
            float(e.get("order_latency_ms", 5.0)),
        )
    except Exception:
        return 200_000, 3, "prob_power", 2.0, 0.1, 5.0


def _generate_synthetic_trades(n_trades: int, seed: int = 42) -> pl.DataFrame:
    """Deterministic synthetic BTCUSDT-like trades conforming to CRYPTO_TRADES_SCHEMA."""
    rng = np.random.default_rng(int(seed))
    dt_ms = rng.integers(5, 80, size=n_trades, dtype=np.int64)
    ts_ms = np.int64(1_733_011_200_000) + np.cumsum(dt_ms)
    steps = rng.choice([-0.2, -0.1, 0.0, 0.1, 0.2], size=n_trades, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    prices = np.round(96_000.0 + np.cumsum(steps), 1)
    qtys = np.clip(rng.exponential(scale=0.15, size=n_trades), 0.001, 5.0)
    is_bm = rng.random(size=n_trades) < 0.5
    return pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "price": prices,
            "qty": qtys,
            "is_buyer_maker": is_bm,
        },
        schema=CRYPTO_TRADES_SCHEMA,
    )


def build_benchmark_events_and_orders(
    n_events: int,
    n_orders: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str, str]:
    """Generate calibrated L2 event stream (train date only) and mixed strategy orders."""
    if n_events < 100:
        raise ValueError(f"--events must be >= 100, got {n_events}")

    data_cfg = load_yaml("data")
    crypto_cfg = data_cfg.get("crypto", {})
    symbol = str(crypto_cfg.get("symbol", "BTCUSDT"))
    tick_size = float(crypto_cfg.get("tick_size", 0.1))
    n_levels = int(crypto_cfg.get("simulator", {}).get("n_levels", 20))
    train_dates = [str(d) for d in crypto_cfg.get("train_dates", [])]
    first_train_date = train_dates[0] if train_dates else ""
    raw_dir = PROJECT_ROOT / str(crypto_cfg.get("raw_dir", "data/raw/crypto"))

    trades_df: pl.DataFrame | None = None
    params: SimulatorParams | None = None
    data_range = "synthetic_trades (simulated L2)"

    if first_train_date:
        trades_path = raw_dir / "aggTrades" / symbol / f"{first_train_date}.parquet"
        depth_path = raw_dir / "bookDepth" / symbol / f"{first_train_date}.parquet"
        if trades_path.exists():
            trades_df = clean_aggtrades(load_aggtrades(raw_dir, symbol, first_train_date))
            if depth_path.exists():
                depth_df = load_bookdepth(raw_dir, symbol, first_train_date)
                params, _ = calibrate_simulator_params(
                    trades_df=trades_df.head(min(trades_df.height, 100_000)),
                    depth_df=depth_df,
                    tick_size=tick_size,
                    n_levels=n_levels,
                )
            data_range = f"{first_train_date} (Binance {symbol} train, simulated L2)"

    if params is None:
        params = SimulatorParams(tick_size=tick_size, n_levels=n_levels)

    if trades_df is None or trades_df.height == 0:
        n_synth = max(4_000, int(n_events // 3))
        trades_df = _generate_synthetic_trades(n_trades=n_synth, seed=seed)

    # Generate at least n_events by scaling max_trades cleanly
    max_trades = min(trades_df.height, max(2_000, int(n_events // 4)))
    events = generate_lob_events(trades_df, params, seed=seed, max_trades=max_trades)
    while len(events) < n_events and max_trades < trades_df.height:
        max_trades = min(trades_df.height, max_trades * 2)
        events = generate_lob_events(trades_df, params, seed=seed, max_trades=max_trades)

    if len(events) < n_events:
        # Fallback synthetic extension if trades file was tiny
        extra_trades = _generate_synthetic_trades(
            n_trades=max(4_000, n_events // 2), seed=seed + 1
        )
        events = generate_lob_events(extra_trades, params, seed=seed)

    events = np.ascontiguousarray(events[:n_events])

    # Build n_orders mixed limit / market / cancel strategy orders
    rng = np.random.default_rng(int(seed))
    orders = np.zeros(int(n_orders), dtype=STRAT_ORDER_DTYPE)
    lo_idx = min(50, max(1, n_events // 20))
    hi_idx = max(lo_idx + 1, n_events - 50)
    ev_indices = np.sort(rng.integers(lo_idx, hi_idx, size=int(n_orders)))

    submitted_limit_ids: list[int] = []
    for i in range(int(n_orders)):
        oid = i + 1
        ev_i = int(ev_indices[i])
        ts_ns = int(events[ev_i]["ts_ns"])
        ref_tick = int(events[ev_i]["price_tick"])
        side = SIDE_BID if (i % 2 == 0) else SIDE_ASK
        u = float(rng.random())

        if u < 0.20 and submitted_limit_ids:
            # Cancel a previously placed limit order
            target_idx = int(rng.integers(0, len(submitted_limit_ids)))
            target_oid = submitted_limit_ids.pop(target_idx)
            orders[i]["order_id"] = oid
            orders[i]["submit_ts_ns"] = ts_ns
            orders[i]["order_type"] = ORDER_TYPE_CANCEL
            orders[i]["side"] = side
            orders[i]["price_tick"] = 0
            orders[i]["qty"] = 0.0
            orders[i]["target_order_id"] = target_oid
        elif u < 0.40:
            # Market order
            orders[i]["order_id"] = oid
            orders[i]["submit_ts_ns"] = ts_ns
            orders[i]["order_type"] = ORDER_TYPE_MARKET
            orders[i]["side"] = side
            orders[i]["price_tick"] = 0
            orders[i]["qty"] = float(rng.uniform(0.05, 0.50))
            orders[i]["target_order_id"] = 0
        else:
            # Limit order (mostly passive near touch, occasionally crossing)
            offset = int(rng.choice([-2, -1, 0, 1, 2], p=[0.25, 0.30, 0.25, 0.15, 0.05]))
            price_tick = max(1, ref_tick + (offset if side == SIDE_BID else -offset))
            orders[i]["order_id"] = oid
            orders[i]["submit_ts_ns"] = ts_ns
            orders[i]["order_type"] = ORDER_TYPE_LIMIT
            orders[i]["side"] = side
            orders[i]["price_tick"] = price_tick
            orders[i]["qty"] = float(rng.uniform(0.05, 0.50))
            orders[i]["target_order_id"] = 0
            submitted_limit_ids.append(oid)

    _, _, _, _, _, default_lat_ms = _load_bench_defaults()
    order_lat_ns = np.asarray(
        generate_latency_ns(base_ms=default_lat_ms, jitter_ms=1.0, seed=seed, size=int(n_orders)),
        dtype=np.int64,
    )
    return events, orders, order_lat_ns, tick_size, data_range, params.disclosure


def _run_cold_worker(
    events_npy: Path,
    orders_npy: Path,
    lat_npy: Path,
    tick_size: float,
    queue_model: str,
    queue_alpha: float,
    result_json: Path,
) -> None:
    """Measure cold JIT compile / cache-load + first execution latency in a fresh interpreter."""
    events = np.load(events_npy)
    orders = np.load(orders_npy)
    order_lat_ns = np.load(lat_npy)

    t0 = time.perf_counter()
    fills, _ = run_matching_numba(
        events=events,
        strat_orders=orders,
        tick_size=tick_size,
        queue_model_id=queue_model,
        queue_power_alpha=queue_alpha,
        order_latency_ns=order_lat_ns,
        feed_latency_ns=5_000_000,
    )
    cold_ms = (time.perf_counter() - t0) * 1000.0
    result_json.write_text(
        json.dumps({"numba_cold_ms": float(cold_ms), "n_fills": int(len(fills))}),
        encoding="utf-8",
    )


def _measure_cold_jit_ms(
    events: np.ndarray,
    orders: np.ndarray,
    order_lat_ns: np.ndarray,
    tick_size: float,
    queue_model: str,
    queue_alpha: float,
) -> float:
    with tempfile.TemporaryDirectory(prefix="alphalob_bench_nb_") as tmp:
        work = Path(tmp)
        ev_p = work / "events.npy"
        or_p = work / "orders.npy"
        lt_p = work / "lat.npy"
        res_p = work / "cold.json"
        np.save(ev_p, events)
        np.save(or_p, orders)
        np.save(lt_p, order_lat_ns)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_cold-worker",
            "--_events",
            str(ev_p),
            "--_orders",
            str(or_p),
            "--_lat",
            str(lt_p),
            "--_tick-size",
            str(tick_size),
            "--_queue-model",
            str(queue_model),
            "--_queue-alpha",
            str(queue_alpha),
            "--_result",
            str(res_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Cold Numba worker failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = json.loads(res_p.read_text(encoding="utf-8"))
        return float(payload["numba_cold_ms"])


def run_benchmark(
    n_events: int | None = None,
    repeats: int | None = None,
    n_orders: int = 1000,
    output_path: Path | str = "reports/bench_numba_vs_python.json",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Numba vs pure-Python matching engine benchmark with strict bit-exact parity check."""
    def_events, def_repeats, queue_model, queue_alpha, _, _ = _load_bench_defaults()
    target_events = def_events if n_events is None else int(n_events)
    n_rep = def_repeats if repeats is None else int(repeats)
    if n_rep < 1:
        raise ValueError(f"repeats must be >= 1, got {n_rep}")

    events, orders, order_lat_ns, tick_size, data_range, disclosure = (
        build_benchmark_events_and_orders(
            n_events=target_events,
            n_orders=int(n_orders),
            seed=int(seed),
        )
    )

    # 1. Measure cold JIT compile / cache load in a fresh subprocess
    numba_cold_ms = _measure_cold_jit_ms(
        events=events,
        orders=orders,
        order_lat_ns=order_lat_ns,
        tick_size=tick_size,
        queue_model=queue_model,
        queue_alpha=queue_alpha,
    )

    # 2. Warm-up Numba kernel in current process (excluded from warm timings)
    fills_nb_ref, status_nb_ref = run_matching_numba(
        events=events,
        strat_orders=orders,
        tick_size=tick_size,
        queue_model_id=queue_model,
        queue_power_alpha=queue_alpha,
        order_latency_ns=order_lat_ns,
        feed_latency_ns=5_000_000,
    )

    # 3. Timed warm post-JIT Numba repeats
    nb_times_ms: list[float] = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fills_nb, status_nb = run_matching_numba(
            events=events,
            strat_orders=orders,
            tick_size=tick_size,
            queue_model_id=queue_model,
            queue_power_alpha=queue_alpha,
            order_latency_ns=order_lat_ns,
            feed_latency_ns=5_000_000,
        )
        nb_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert np.array_equal(fills_nb, fills_nb_ref), "Numba run is non-deterministic in fills"
        assert np.array_equal(status_nb, status_nb_ref), "Numba run is non-deterministic in status"

    # 4. Timed pure Python repeats & bit-exact parity check
    py_times_ms: list[float] = []
    fills_py_ref: np.ndarray | None = None
    status_py_ref: np.ndarray | None = None
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fills_py, status_py = run_matching_python(
            events=events,
            strat_orders=orders,
            tick_size=tick_size,
            queue_model_id=queue_model,
            queue_power_alpha=queue_alpha,
            order_latency_ns=order_lat_ns,
            feed_latency_ns=5_000_000,
        )
        py_times_ms.append((time.perf_counter() - t0) * 1000.0)
        fills_py_ref = fills_py
        status_py_ref = status_py

    assert fills_py_ref is not None and status_py_ref is not None
    fills_match = bool(np.array_equal(fills_nb_ref, fills_py_ref))
    status_match = bool(np.array_equal(status_nb_ref, status_py_ref))
    if not (fills_match and status_match):
        raise AssertionError(
            f"Bit-exact parity failed between Numba and Python "
            f"(fills_match={fills_match}, status_match={status_match}, "
            f"n_fills_nb={len(fills_nb_ref)}, n_fills_py={len(fills_py_ref)})."
        )

    nb_warm_ms = float(np.median(nb_times_ms))
    py_ms = float(np.median(py_times_ms))
    speedup = float(py_ms / max(nb_warm_ms, 1e-9))
    ticks_per_sec_wan = float((len(events) / max(nb_warm_ms / 1000.0, 1e-9)) / 10_000.0)

    report: dict[str, Any] = {
        "speedup": speedup,
        "ticks_per_sec_wan": ticks_per_sec_wan,
        "numba_cold_ms": float(numba_cold_ms),
        "numba_warm_ms_median": nb_warm_ms,
        "python_ms_median": py_ms,
        "numba_warm_times_ms": nb_times_ms,
        "python_times_ms": py_times_ms,
        "n_events": int(len(events)),
        "n_orders": int(len(orders)),
        "n_fills": int(len(fills_nb_ref)),
        "repeats": n_rep,
        "queue_model": queue_model,
        "bit_exact_parity": True,
        "simulated": True,
        "disclosure": disclosure or DEFAULT_DISCLOSURE,
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
        "data_range": data_range,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    def_events, def_repeats, _, _, _, _ = _load_bench_defaults()
    parser = argparse.ArgumentParser(
        description="Benchmark Numba @njit vs pure Python L2 LOB matching engine."
    )
    parser.add_argument("--events", type=int, default=def_events, help="L2 event stream length.")
    parser.add_argument("--repeats", type=int, default=def_repeats, help="Timed repeats.")
    parser.add_argument("--n-orders", type=int, default=1000, help="Mixed strategy order count.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "bench_numba_vs_python.json"),
        help="Output JSON report path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    # Internal cold-worker flags
    parser.add_argument("--_cold-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_events", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_orders", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_lat", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_tick-size", type=float, default=0.1, help=argparse.SUPPRESS)
    parser.add_argument("--_queue-model", type=str, default="prob_power", help=argparse.SUPPRESS)
    parser.add_argument("--_queue-alpha", type=float, default=2.0, help=argparse.SUPPRESS)
    parser.add_argument("--_result", type=str, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args._cold_worker:
        _run_cold_worker(
            events_npy=Path(args._events),
            orders_npy=Path(args._orders),
            lat_npy=Path(args._lat),
            tick_size=float(args._tick_size),
            queue_model=str(args._queue_model),
            queue_alpha=float(args._queue_alpha),
            result_json=Path(args._result),
        )
        return

    report = run_benchmark(
        n_events=args.events,
        repeats=args.repeats,
        n_orders=args.n_orders,
        output_path=args.output,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
