"""Wave 0 Independent Acceptance & Contract Verification Suite (Verifier-0).

Covers:
1. Required package imports
2. PyTorch CUDA / GPU execution check
3. Numba @njit compilation and exact numerical + structured-array parity
4. CVXPY convex portfolio optimization (QP + L1 + power(1.5) via CLARABEL; QP + L1 via OSQP)
5. alphalob.schema & alphalob.config contracts, anti-leakage config checks, and conftest fixtures
6. Governance files and download scripts existence & syntax compilation (py_compile)
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib
import py_compile
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# 1. Required Package Imports
# ---------------------------------------------------------------------------

REQUIRED_PACKAGES = [
    "polars",
    "pyarrow",
    "numba",
    "numpy",
    "scipy",
    "pandas",
    "torch",
    "lightgbm",
    "cvxpy",
    "clarabel",
    "osqp",
    "streamlit",
    "plotly",
    "pytest",
    "hypothesis",
    "psutil",
    "baostock",
    "akshare",
    "yaml",
    "alphalob",
]


@pytest.mark.parametrize("pkg_name", REQUIRED_PACKAGES)
def test_required_package_imports(pkg_name: str) -> None:
    mod = importlib.import_module(pkg_name)
    assert mod is not None, f"Failed to import {pkg_name}"


# ---------------------------------------------------------------------------
# 2. GPU / PyTorch CUDA Check
# ---------------------------------------------------------------------------


def test_pytorch_cuda_check() -> None:
    import torch

    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU-fallback"
    print(f"[GPU CHECK] torch={torch.__version__} cuda_available={cuda_avail} device={device_name}")

    # Verify numerical tensor execution works on active device
    device = torch.device("cuda:0" if cuda_avail else "cpu")
    torch.manual_seed(42)
    a_cpu = torch.randn(64, 64, dtype=torch.float32)
    b_cpu = torch.randn(64, 64, dtype=torch.float32)
    ref = a_cpu @ b_cpu

    a_dev = a_cpu.to(device)
    b_dev = b_cpu.to(device)
    out = (a_dev @ b_dev).cpu()
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), "Device matmul diverged from CPU reference"

    if cuda_avail:
        assert torch.cuda.device_count() >= 1
        assert len(device_name) > 0


# ---------------------------------------------------------------------------
# 3. Numba @njit Smoke & Structured-Dtype Test
# ---------------------------------------------------------------------------


def test_numba_njit_numeric_and_lob_dtype(sample_lob_events: np.ndarray) -> None:
    from numba import njit

    @njit
    def weighted_prefix_sum(x: np.ndarray, w: np.ndarray) -> float:
        acc = 0.0
        for i in range(x.shape[0]):
            acc += x[i] * w[i]
        return acc

    @njit
    def summarize_lob_events(events: np.ndarray) -> tuple[float, float, np.int64]:
        bid_qty = 0.0
        ask_qty = 0.0
        max_ts = np.int64(0)
        for i in range(events.shape[0]):
            ev = events[i]
            if ev["ts_ns"] > max_ts:
                max_ts = ev["ts_ns"]
            if ev["side"] == 1:
                bid_qty += ev["qty"]
            elif ev["side"] == -1:
                ask_qty += ev["qty"]
        return bid_qty, ask_qty, max_ts

    x = np.arange(1.0, 1001.0, dtype=np.float64)
    w = np.linspace(0.5, 2.5, 1000, dtype=np.float64)
    got = weighted_prefix_sum(x, w)
    expected = float(np.dot(x, w))
    assert np.isclose(got, expected, rtol=1e-12, atol=1e-12), f"Expected {expected}, got {got}"

    # Verify @njit compiles and executes directly over frozen LOB_EVENT_DTYPE structured array
    bid_q, ask_q, max_ts = summarize_lob_events(sample_lob_events)
    ref_bid = float(sample_lob_events["qty"][sample_lob_events["side"] == 1].sum())
    ref_ask = float(sample_lob_events["qty"][sample_lob_events["side"] == -1].sum())
    ref_ts = int(sample_lob_events["ts_ns"].max())
    assert np.isclose(bid_q, ref_bid, rtol=1e-12, atol=1e-12)
    assert np.isclose(ask_q, ref_ask, rtol=1e-12, atol=1e-12)
    assert int(max_ts) == ref_ts


# ---------------------------------------------------------------------------
# 4. CVXPY Portfolio Optimization Smoke (Quadratic + L1 + power(1.5))
# ---------------------------------------------------------------------------


def test_cvxpy_portfolio_clarabel_quadratic_l1_power15() -> None:
    import cvxpy as cp

    rng = np.random.default_rng(42)
    n = 12
    alpha = rng.normal(0.002, 0.01, size=n)
    factor_loadings = rng.normal(0.0, 0.05, size=(n, 3))
    cov = factor_loadings @ factor_loadings.T + np.diag(rng.uniform(0.01, 0.04, size=n))
    cov = 0.5 * (cov + cov.T)  # enforce exact symmetry

    w_prev = np.full(n, 1.0 / n)
    w_bench = np.full(n, 1.0 / n)

    # Industry indicator matrix (3 industries of 4 stocks each)
    ind_mat = np.zeros((3, n))
    for k in range(3):
        ind_mat[k, k * 4 : (k + 1) * 4] = 1.0

    w = cp.Variable(n)
    dw = w - w_prev
    gamma = 2.0
    kappa = 0.003
    c_impact = 0.01

    # Convex portfolio objective: -alpha^T w + 0.5*gamma*w^T Sigma w + kappa*||dw||_1 + c*sum(|dw|^1.5)
    objective = cp.Minimize(
        -alpha @ w
        + 0.5 * gamma * cp.quad_form(w, cp.psd_wrap(cov))
        + kappa * cp.norm1(dw)
        + c_impact * cp.sum(cp.power(cp.abs(dw), 1.5))
    )
    constraints = [
        cp.sum(w) == 1.0,
        w >= 0.0,
        w <= 0.25,
        0.5 * cp.norm1(dw) <= 0.30,
        cp.abs(ind_mat @ (w - w_bench)) <= 0.05,
    ]
    prob = cp.Problem(objective, constraints)
    assert prob.is_dcp(), "Portfolio problem with power(1.5) must be DCP-compliant"

    prob.solve(solver=cp.CLARABEL)
    assert prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE), f"CLARABEL failed: {prob.status}"
    w_opt = np.asarray(w.value, dtype=np.float64)
    assert np.all(np.isfinite(w_opt))
    assert abs(float(w_opt.sum()) - 1.0) < 1e-5
    assert float(w_opt.min()) >= -1e-5
    assert float(w_opt.max()) <= 0.25 + 1e-5
    assert 0.5 * float(np.abs(w_opt - w_prev).sum()) <= 0.30 + 1e-5
    assert float(np.max(np.abs(ind_mat @ (w_opt - w_bench)))) <= 0.05 + 1e-5


def test_cvxpy_portfolio_osqp_quadratic_l1() -> None:
    import cvxpy as cp

    rng = np.random.default_rng(7)
    n = 10
    alpha = rng.normal(0.001, 0.01, size=n)
    a = rng.normal(0.0, 0.05, size=(n, 4))
    cov = a @ a.T + np.eye(n) * 0.02
    w_prev = np.full(n, 1.0 / n)

    w = cp.Variable(n)
    t_abs = cp.Variable(n, nonneg=True)
    objective = cp.Minimize(-alpha @ w + 1.0 * cp.quad_form(w, cp.psd_wrap(cov)) + 0.003 * cp.sum(t_abs))
    constraints = [
        cp.sum(w) == 1.0,
        w >= 0.0,
        w <= 0.25,
        t_abs >= w - w_prev,
        t_abs >= -(w - w_prev),
        0.5 * cp.sum(t_abs) <= 0.30,
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP)
    assert prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE), f"OSQP failed: {prob.status}"
    w_opt = np.asarray(w.value, dtype=np.float64)
    assert abs(float(w_opt.sum()) - 1.0) < 1e-4
    assert float(w_opt.min()) >= -1e-4
    assert float(w_opt.max()) <= 0.25 + 1e-4


# ---------------------------------------------------------------------------
# 5. alphalob.config & alphalob.schema & conftest fixtures
# ---------------------------------------------------------------------------


def test_load_all_configs_and_hash_determinism() -> None:
    from alphalob.config import compute_config_hash, get_git_commit, load_all_configs, load_yaml

    all_cfg = load_all_configs()
    expected_keys = {"data", "factors", "models", "portfolio", "exec"}
    assert expected_keys.issubset(set(all_cfg.keys())), f"Missing config keys: {expected_keys - set(all_cfg.keys())}"
    assert set(all_cfg.keys()) == expected_keys, f"Unexpected config files: {set(all_cfg.keys()) - expected_keys}"

    for key in expected_keys:
        assert isinstance(all_cfg[key], dict) and len(all_cfg[key]) > 0, f"Empty config: {key}"
        assert load_yaml(key) == all_cfg[key]
        assert load_yaml(f"{key}.yaml") == all_cfg[key]

    with pytest.raises(FileNotFoundError):
        load_yaml("nonexistent_config_xyz")

    h1 = compute_config_hash()
    h2 = compute_config_hash()
    h3 = compute_config_hash(all_cfg)
    assert h1 == h2 == h3
    assert re.fullmatch(r"[0-9a-f]{12}", h1), f"Invalid config hash format: {h1}"

    # Key order invariance
    reversed_cfg = {k: all_cfg[k] for k in reversed(list(all_cfg.keys()))}
    assert compute_config_hash(reversed_cfg) == h1

    # Mutation sensitivity
    mutated = {k: dict(v) for k, v in all_cfg.items()}
    mutated["factors"] = dict(mutated["factors"], seed=999999)
    assert compute_config_hash(mutated) != h1

    commit = get_git_commit()
    assert isinstance(commit, str) and len(commit) > 0


def test_config_anti_leakage_splits_and_disclosures() -> None:
    from alphalob.config import load_yaml

    data_cfg = load_yaml("data")
    splits = data_cfg["splits"]
    train_start = dt.date.fromisoformat(splits["train_start"])
    train_end = dt.date.fromisoformat(splits["train_end"])
    val_start = dt.date.fromisoformat(splits["val_start"])
    val_end = dt.date.fromisoformat(splits["val_end"])
    test_start = dt.date.fromisoformat(splits["test_start"])
    test_end = dt.date.fromisoformat(splits["test_end"])

    assert train_start < train_end < val_start <= val_end < test_start <= test_end
    assert splits["label_horizon_days"] > 0
    assert splits["embargo_days"] >= splits["label_horizon_days"]

    crypto = data_cfg["crypto"]
    train_dates = [dt.date.fromisoformat(d) for d in crypto["train_dates"]]
    test_dates = [dt.date.fromisoformat(d) for d in crypto["test_dates"]]
    assert len(train_dates) > 0 and len(test_dates) > 0
    assert set(train_dates).isdisjoint(set(test_dates)), "Crypto train and test dates overlap!"
    assert max(train_dates) < min(test_dates), "Crypto train dates must strictly precede test dates"
    assert crypto["simulator"]["simulated"] is True


def test_validate_polars_schema_catches_all_violations() -> None:
    from alphalob.schema import cast_polars_schema, validate_polars_schema

    expected = {"a": pl.Int64, "b": pl.Float64, "c": pl.Utf8, "d": pl.Boolean}
    valid_df = pl.DataFrame(
        {
            "a": pl.Series([1, 2], dtype=pl.Int64),
            "b": pl.Series([1.5, 2.5], dtype=pl.Float64),
            "c": pl.Series(["x", "y"], dtype=pl.Utf8),
            "d": pl.Series([True, False], dtype=pl.Boolean),
        }
    )
    validate_polars_schema(valid_df, expected)

    # 1. Missing column
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_polars_schema(valid_df.drop("b"), expected)

    # 2. Extra column (strict default)
    extra_df = valid_df.with_columns(pl.lit(0).alias("extra_col"))
    with pytest.raises(ValueError, match="Unexpected extra columns"):
        validate_polars_schema(extra_df, expected)

    # 3. Extra column allowed explicitly
    validate_polars_schema(extra_df, expected, allow_extra=True)

    # 4. Wrong dtype (Float32 instead of Float64)
    wrong_dtype_df = valid_df.with_columns(pl.col("b").cast(pl.Float32))
    with pytest.raises(TypeError, match="dtype mismatch"):
        validate_polars_schema(wrong_dtype_df, expected)

    # 5. Wrong dtype (Int32 instead of Int64)
    wrong_int_df = valid_df.with_columns(pl.col("a").cast(pl.Int32))
    with pytest.raises(TypeError, match="dtype mismatch"):
        validate_polars_schema(wrong_int_df, expected)

    # 6. cast_polars_schema selects & casts cleanly
    recast = cast_polars_schema(extra_df.with_columns(pl.col("b").cast(pl.Float32)), expected, select_only=True)
    validate_polars_schema(recast, expected)
    assert recast.columns == list(expected.keys())

    recast_keep = cast_polars_schema(extra_df.with_columns(pl.col("b").cast(pl.Float32)), expected, select_only=False)
    assert "extra_col" in recast_keep.columns
    validate_polars_schema(recast_keep, expected, allow_extra=True)


def test_schema_constants_dtypes_and_provenance() -> None:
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
        QUEUE_MODEL_PROPORTIONAL,
        QUEUE_MODEL_RISK_AVERSE,
        SIDE_ASK,
        SIDE_BID,
        MetricProvenance,
    )

    event_vals = [EVENT_SNAPSHOT_RESET, EVENT_LIMIT_ADD, EVENT_LIMIT_CANCEL, EVENT_TRADE_MARKET, EVENT_LEVEL_SET]
    assert len(set(int(v) for v in event_vals)) == len(event_vals)
    assert all(isinstance(v, np.int8) for v in event_vals)

    assert SIDE_BID == np.int8(1) and SIDE_ASK == np.int8(-1)
    assert len({int(QUEUE_MODEL_RISK_AVERSE), int(QUEUE_MODEL_PROPORTIONAL), int(QUEUE_MODEL_PROB_POWER)}) == 3
    assert len({int(ORDER_TYPE_LIMIT), int(ORDER_TYPE_MARKET), int(ORDER_TYPE_CANCEL)}) == 3
    order_statuses = [
        ORDER_STATUS_NEW,
        ORDER_STATUS_ACTIVE,
        ORDER_STATUS_PARTIAL,
        ORDER_STATUS_FILLED,
        ORDER_STATUS_CANCELLED,
        ORDER_STATUS_REJECTED,
    ]
    assert len(set(int(s) for s in order_statuses)) == 6

    assert LOB_EVENT_DTYPE.names == ("ts_ns", "event_type", "side", "price_tick", "qty")
    assert LOB_EVENT_DTYPE["ts_ns"] == np.int64
    assert LOB_EVENT_DTYPE["event_type"] == np.int8
    assert LOB_EVENT_DTYPE["side"] == np.int8
    assert LOB_EVENT_DTYPE["price_tick"] == np.int64
    assert LOB_EVENT_DTYPE["qty"] == np.float64

    assert FILL_RECORD_DTYPE.names == ("ts_ns", "order_id", "side", "price_tick", "qty", "is_maker")
    assert FILL_RECORD_DTYPE["is_maker"] == np.int8

    mp = MetricProvenance(
        value=0.05,
        source_file="reports/test.parquet",
        git_commit="abc1234",
        config_hash="0123456789ab",
        data_range="2023-01-01..2023-12-31",
        n_trials=5,
        provisional=True,
        simulated=False,
    )
    d = mp.to_dict()
    assert d["value"] == 0.05
    assert d["n_trials"] == 5
    assert "extra" not in d
    with pytest.raises(Exception):
        mp.value = 0.99  # type: ignore[misc]


def test_conftest_fixtures_strict_schema_and_invariants(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
    sample_ashare_min5: pl.DataFrame,
    sample_lob_events: np.ndarray,
) -> None:
    from alphalob.schema import (
        ASHARE_DAILY_SCHEMA,
        ASHARE_MIN5_SCHEMA,
        ASHARE_UNIVERSE_SCHEMA,
        LOB_EVENT_DTYPE,
        validate_polars_schema,
    )

    # 1. sample_ashare_daily
    validate_polars_schema(sample_ashare_daily, ASHARE_DAILY_SCHEMA)
    assert sample_ashare_daily.height == 20 * 160
    assert sample_ashare_daily.null_count().to_numpy().sum() == 0
    # Price & adjustment invariants
    adj_diff = (sample_ashare_daily["adj_close"] - sample_ashare_daily["close"] * sample_ashare_daily["adj_factor"]).abs().max()
    assert float(adj_diff) < 1e-9
    assert (sample_ashare_daily["high"] >= sample_ashare_daily["low"]).all()
    assert (sample_ashare_daily["high"] >= sample_ashare_daily["close"]).all()
    assert (sample_ashare_daily["low"] <= sample_ashare_daily["close"]).all()
    assert (sample_ashare_daily["vwap"] >= sample_ashare_daily["low"] - 1e-9).all()
    assert (sample_ashare_daily["vwap"] <= sample_ashare_daily["high"] + 1e-9).all()
    # Edge cases present in fixture for downstream tests
    assert sample_ashare_daily["is_st"].any()
    assert sample_ashare_daily["is_suspended"].any()
    assert sample_ashare_daily["is_one_word_up"].any()
    assert sample_ashare_daily["is_one_word_down"].any()

    # 2. sample_ashare_universe
    validate_polars_schema(sample_ashare_universe, ASHARE_UNIVERSE_SCHEMA)
    assert sample_ashare_universe.height == sample_ashare_daily.height
    assert sample_ashare_universe.null_count().to_numpy().sum() == 0
    daily_wt_sum = sample_ashare_universe.group_by("date").agg(pl.col("bench_weight").sum().alias("wsum"))
    assert ((daily_wt_sum["wsum"] - 1.0).abs() < 1e-9).all()

    # 3. sample_ashare_min5
    validate_polars_schema(sample_ashare_min5, ASHARE_MIN5_SCHEMA)
    assert sample_ashare_min5.height == 5 * 10 * 48
    assert sample_ashare_min5.null_count().to_numpy().sum() == 0
    assert sample_ashare_min5.schema["datetime"] == pl.Datetime("ms")
    assert (sample_ashare_min5["high"] >= sample_ashare_min5["low"]).all()

    # 4. sample_lob_events
    assert isinstance(sample_lob_events, np.ndarray)
    assert sample_lob_events.dtype == LOB_EVENT_DTYPE
    assert sample_lob_events.shape[0] > 0
    assert np.all(np.diff(sample_lob_events["ts_ns"]) >= 0), "LOB event timestamps must be monotonic"
    assert set(int(x) for x in sample_lob_events["event_type"]).issubset({0, 1, 2, 3, 4})
    assert set(int(x) for x in sample_lob_events["side"]).issubset({-1, 1})
    assert np.all(np.isfinite(sample_lob_events["qty"])) and np.all(sample_lob_events["qty"] > 0.0)


# ---------------------------------------------------------------------------
# 6. Governance Docs & Download Scripts Existence + Syntax + Offline Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "AGENTS.md",
        "PROGRESS.md",
        "scripts/download_ashare.py",
        "scripts/download_crypto.py",
    ],
)
def test_required_files_exist_and_nonempty(rel_path: str) -> None:
    p = PROJECT_ROOT / rel_path
    assert p.is_file(), f"Missing required file: {p}"
    assert p.stat().st_size > 0, f"Required file is empty: {p}"


@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/download_ashare.py",
        "scripts/download_crypto.py",
    ],
)
def test_download_scripts_compile_and_parse(rel_path: str) -> None:
    p = PROJECT_ROOT / rel_path
    py_compile.compile(str(p), doraise=True)
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))
    assert isinstance(tree, ast.Module)


def test_download_crypto_offline_parsers_match_frozen_schemas() -> None:
    import sys

    from alphalob.schema import CRYPTO_DEPTH_SCHEMA, CRYPTO_TRADES_SCHEMA, validate_polars_schema

    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import download_crypto

    # Headered aggTrades sample
    agg_csv_header = (
        b"agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
        b"1,95000.1,0.5,10,11,1733011200100,true\n"
        b"2,95000.2,1.2,12,12,1733011200050,false\n"
    )
    df_t1 = download_crypto.parse_aggtrades_csv(agg_csv_header)
    validate_polars_schema(df_t1, CRYPTO_TRADES_SCHEMA)
    assert df_t1["ts_ms"].to_list() == [1733011200050, 1733011200100]
    assert df_t1["is_buyer_maker"].to_list() == [False, True]

    # Headerless aggTrades sample
    agg_csv_no_header = (
        b"1,95000.1,0.5,10,11,1733011200100,True\n"
        b"2,95000.2,1.2,12,12,1733011200200,False\n"
    )
    df_t2 = download_crypto.parse_aggtrades_csv(agg_csv_no_header)
    validate_polars_schema(df_t2, CRYPTO_TRADES_SCHEMA)
    assert df_t2["is_buyer_maker"].to_list() == [True, False]

    # bookDepth sample (ISO string timestamps)
    depth_csv = (
        b"timestamp,percentage,depth,notional\n"
        b"2024-12-01 00:00:00,-1,12.5,1187500.0\n"
        b"2024-12-01 00:00:00,1,10.2,969000.0\n"
    )
    df_d = download_crypto.parse_bookdepth_csv(depth_csv)
    validate_polars_schema(df_d, CRYPTO_DEPTH_SCHEMA)
    assert df_d.height == 2
    assert df_d["ts_ms"].null_count() == 0
