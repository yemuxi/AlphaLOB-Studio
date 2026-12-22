"""Independent Adversarial Acceptance Tests for Weekly 5-Day Rebalance & Validation-Only Kappa Search.

Verifies commit 83d9644:
1. Weekly rebalance zero-turnover holding invariant, cash/share conservation, trailing MTM
   continuation through `end_date`, and strict cost reduction vs daily rebalance.
2. Edge-case semantics of `end_date` (date/datetime/ISO str, non-shrinking floor) and
   sparse benchmark carry-forward when `universe_df=None`.
3. Strict zero test-period leakage on validation-only `kappa` grid search:
   bit-for-bit invariance of `val_kappa_search.json`, `selected_kappa`, `models_bundle.pkl`,
   and `pipeline_manifest.json` (modulo timestamp) when test rows (`>= 2024-01-01`) are
   corrupted by +-1e9 OR completely absent.
4. Strict frozen `selected_kappa` consumption in `scripts/final_eval.py` without re-searching,
   including a sentinel-value tamper test proving `models_bundle.pkl` overrides config default.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from alphalob.backtest.ashare_bt import AShareBacktester, EQUITY_CURVE_SCHEMA
from alphalob.backtest.attribution import run_full_backtest_and_attribution
from alphalob.config import load_yaml
from alphalob.portfolio.optimizer import optimize_portfolio_series
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    CRYPTO_DEPTH_SCHEMA,
    CRYPTO_TRADES_SCHEMA,
    PORTFOLIO_WEIGHT_SCHEMA,
    PREDICTION_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)
import scripts.final_eval as final_eval_mod
import scripts.run_pipeline as run_pipeline_mod
from scripts.run_pipeline import run_pipeline


# ---------------------------------------------------------------------------
# Independent Synthetic Fixture Builders
# ---------------------------------------------------------------------------


def _build_weekly_fixture(
    n_stocks: int = 45,
    warmup_days: int = 25,
    eval_days: int = 35,
    seed: int = 202605,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[dt.date], list[dt.date]]:
    """Build an independent 45-stock multi-industry fixture with 25 warmup + 35 eval trading days."""
    rng = np.random.default_rng(seed)
    n_total = warmup_days + eval_days

    dates: list[dt.date] = []
    cur = dt.date(2023, 1, 3)
    while len(dates) < n_total:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    eval_dates = dates[warmup_days:]
    assert len(eval_dates) == eval_days

    industries = ["Bank", "Tech", "Consumer", "Pharma", "Industrial", "Energy"]
    daily_rows: list[dict[str, Any]] = []
    univ_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    # Generate distinct stock paths and strong time-varying alpha so rebalances are non-trivial
    for s_idx in range(n_stocks):
        code = f"sh.60{s_idx:04d}" if s_idx < 25 else f"sz.00{s_idx:04d}"
        ind = industries[s_idx % len(industries)]
        price = float(rng.uniform(12.0, 60.0))
        float_shares = float(rng.uniform(8e8, 3e9))

        for d_idx, d in enumerate(dates):
            pre_close = price
            ret = float(np.clip(rng.normal(0.0004, 0.019), -0.095, 0.095))
            close = max(1.0, round(pre_close * (1.0 + ret), 4))
            open_p = max(1.0, round(pre_close * (1.0 + float(rng.normal(0.0, 0.004))), 4))
            high = round(max(open_p, close) * 1.012, 4)
            low = max(0.5, round(min(open_p, close) * 0.988, 4))
            vwap = round((open_p + high + low + close) / 4.0, 4)

            # Inject one suspension on a non-rebalance holding day to test suspension + holding
            is_susp = s_idx == 3 and d_idx == (warmup_days + 3)
            if is_susp:
                open_p = high = low = close = vwap = pre_close
                turn = 0.0
                vol = 0.0
                amt = 0.0
            else:
                turn = float(rng.uniform(0.008, 0.035))
                vol = float_shares * turn
                amt = vol * vwap

            daily_rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "pre_close": pre_close,
                    "vwap": vwap,
                    "adj_factor": 1.0,
                    "adj_open": open_p,
                    "adj_high": high,
                    "adj_low": low,
                    "adj_close": close,
                    "adj_vwap": vwap,
                    "volume": vol,
                    "amount": amt,
                    "turn": turn,
                    "float_mktcap": close * float_shares,
                    "pe_ttm": float(rng.uniform(10.0, 35.0)),
                    "pb_mrq": float(rng.uniform(0.9, 4.5)),
                    "industry": ind,
                    "is_st": False,
                    "is_suspended": is_susp,
                    "is_limit_up": False,
                    "is_limit_down": False,
                    "is_one_word_up": False,
                    "is_one_word_down": False,
                    "is_anomaly": False,
                }
            )
            univ_rows.append(
                {
                    "date": d,
                    "code": code,
                    "in_hs300": s_idx < 25,
                    "in_zz500": s_idx >= 25,
                    "bench_weight": 1.0 / n_stocks,
                }
            )
            if d_idx >= warmup_days:
                # Strong rotating alpha signal across days & stocks so daily and weekly both trade
                phase = 0.4 * (d_idx - warmup_days) + 0.3 * s_idx
                alpha_val = 0.04 * math.sin(phase) + float(rng.normal(0.0, 0.025))
                pred_rows.append(
                    {
                        "date": d,
                        "code": code,
                        "model": "ensemble_all",
                        "split": "val",
                        "pred": alpha_val,
                        "label": float(rng.normal(0.0, 0.02)),
                    }
                )
            price = close

    daily_df = cast_polars_schema(pl.DataFrame(daily_rows), ASHARE_DAILY_SCHEMA).sort(
        ["date", "code"]
    )
    universe_df = cast_polars_schema(pl.DataFrame(univ_rows), ASHARE_UNIVERSE_SCHEMA).sort(
        ["date", "code"]
    )
    pred_df = cast_polars_schema(pl.DataFrame(pred_rows), PREDICTION_SCHEMA).sort(
        ["date", "code"]
    )
    return daily_df, universe_df, pred_df, dates, eval_dates


def _write_raw_ashare_dataset(
    raw_dir: Path,
    data_cfg: dict[str, Any],
    *,
    include_test: bool = True,
    corrupt_test: bool = False,
    seed: int = 42,
) -> None:
    """Write realistic raw A-share parquets (train + val + optional clean/corrupted test)."""
    rng = np.random.default_rng(seed)
    splits = data_cfg["splits"]
    train_end = dt.date.fromisoformat(str(splits["train_end"]))
    val_start = dt.date.fromisoformat(str(splits["val_start"]))
    val_end = dt.date.fromisoformat(str(splits["val_end"]))
    test_start = dt.date.fromisoformat(str(splits["test_start"]))
    test_end = dt.date.fromisoformat(str(splits["test_end"]))

    train_dates: list[dt.date] = []
    cur = train_end
    while len(train_dates) < 140:
        if cur.weekday() < 5:
            train_dates.append(cur)
        cur -= dt.timedelta(days=1)
    train_dates.reverse()

    val_dates: list[dt.date] = []
    cur = val_start
    while cur <= val_end and len(val_dates) < 55:
        if cur.weekday() < 5:
            val_dates.append(cur)
        cur += dt.timedelta(days=1)

    test_dates: list[dt.date] = []
    cur = test_start
    while cur <= test_end and len(test_dates) < 45:
        if cur.weekday() < 5:
            test_dates.append(cur)
        cur += dt.timedelta(days=1)

    all_dates = train_dates + val_dates + (test_dates if include_test else [])
    n_stocks = 30
    codes = [f"sh.{600000 + i:06d}" for i in range(n_stocks)]
    industries = [f"IND_{i % 5}" for i in range(n_stocks)]

    daily_rows: list[dict[str, Any]] = []
    for idx, code in enumerate(codes):
        # Draw train+val returns deterministically first so test inclusion never shifts RNG
        tv_len = len(train_dates) + len(val_dates)
        tv_rets = rng.normal(0.0003, 0.018, size=tv_len)
        tv_turns = np.clip(rng.lognormal(-4.0, 0.5, size=tv_len), 0.001, 0.25)
        tv_o_noise = rng.normal(0.0, 0.004, size=tv_len)
        tv_h_noise = np.abs(rng.normal(0.0, 0.008, size=tv_len))
        tv_l_noise = np.abs(rng.normal(0.0, 0.008, size=tv_len))
        base_mcap = float(rng.uniform(5e9, 8e10))
        pb = float(rng.uniform(0.8, 5.0))

        # Separate RNG for test rows so train+val series are bit-for-bit identical across modes
        test_rng = np.random.default_rng(seed + 10_000 + idx)
        te_len = len(test_dates)
        te_rets = test_rng.normal(0.0002, 0.018, size=te_len)
        te_turns = np.clip(test_rng.lognormal(-4.0, 0.5, size=te_len), 0.001, 0.25)
        te_o_noise = test_rng.normal(0.0, 0.004, size=te_len)
        te_h_noise = np.abs(test_rng.normal(0.0, 0.008, size=te_len))
        te_l_noise = np.abs(test_rng.normal(0.0, 0.008, size=te_len))

        rets = np.concatenate([tv_rets, te_rets]) if include_test else tv_rets
        turns = np.concatenate([tv_turns, te_turns]) if include_test else tv_turns
        o_noise = np.concatenate([tv_o_noise, te_o_noise]) if include_test else tv_o_noise
        h_noise = np.concatenate([tv_h_noise, te_h_noise]) if include_test else tv_h_noise
        l_noise = np.concatenate([tv_l_noise, te_l_noise]) if include_test else tv_l_noise

        closes = 10.0 * np.exp(np.cumsum(rets))

        for t, d in enumerate(all_dates):
            c = float(closes[t])
            pc = float(closes[t - 1]) if t > 0 else c
            o = float(c * (1.0 + o_noise[t]))
            h = float(max(o, c) * (1.0 + h_noise[t]))
            lo = float(min(o, c) * (1.0 - l_noise[t]))
            mcap = base_mcap * (c / 10.0)
            vol = float(max(1e4, (mcap / max(c, 0.1)) * turns[t]))
            vwap = float((o + h + lo + c) / 4.0)
            amt = vol * vwap
            turn_pct = float(turns[t] * 100.0)  # BaoStock percent format
            pe = 15.0
            pb_v = pb

            if corrupt_test and d >= test_start:
                sign = 1.0 if (idx + t) % 2 == 0 else -1.0
                c = c + 1e9 if sign > 0 else abs(c + 1e9)
                o = o + 1e9
                h = h + 1e9
                lo = max(1.0, lo + 5e8)
                pc = pc + 1e9
                vol = vol + 1e9
                amt = amt + 1e9
                turn_pct = 1e9
                pe = sign * 1e9
                pb_v = sign * 1e9

            daily_rows.append(
                {
                    "date": d.isoformat(),
                    "code": code,
                    "open": f"{o:.6f}",
                    "high": f"{h:.6f}",
                    "low": f"{lo:.6f}",
                    "close": f"{c:.6f}",
                    "preclose": f"{pc:.6f}",
                    "volume": f"{vol:.4f}",
                    "amount": f"{amt:.4f}",
                    "turn": f"{turn_pct:.6f}",
                    "tradestatus": "1",
                    "peTTM": f"{pe:.4f}",
                    "pbMRQ": f"{pb_v:.4f}",
                    "isST": "0",
                }
            )

    daily_dir = raw_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(daily_rows).write_parquet(daily_dir / "synthetic_all.parquet")

    # Industry table
    ind_df = pl.DataFrame(
        {"code": codes, "industry": industries}
    )
    ind_df.write_parquet(raw_dir / "industry.parquet")

    # Point-in-time constituent snapshots (earliest date <= train_dates[0])
    const_rows: list[dict[str, Any]] = []
    for c in codes:
        const_rows.append(
            {
                "query_date": train_dates[0].isoformat(),
                "code": c,
                "index_name": "hs300",
            }
        )
    if corrupt_test and include_test:
        # Adversarial constituent overhaul inside test period (must never affect train/val)
        for c in codes[:3]:
            const_rows.append(
                {
                    "query_date": test_dates[0].isoformat(),
                    "code": c,
                    "index_name": "zz500",
                }
            )
    pl.DataFrame(const_rows).write_parquet(raw_dir / "constituents.parquet")


def _write_corrupted_crypto_test_files(raw_crypto_dir: Path, data_cfg: dict[str, Any]) -> None:
    """Place +-1e9 corrupted Crypto test-date parquets to verify run_pipeline never touches them."""
    symbol = str(data_cfg["crypto"].get("symbol", "BTCUSDT"))
    t_dir = raw_crypto_dir / "aggTrades" / symbol
    d_dir = raw_crypto_dir / "bookDepth" / symbol
    t_dir.mkdir(parents=True, exist_ok=True)
    d_dir.mkdir(parents=True, exist_ok=True)

    for d_str in data_cfg["crypto"].get("test_dates", []):
        base_ms = int(dt.datetime.fromisoformat(f"{d_str}T00:00:00+00:00").timestamp() * 1000)
        pl.DataFrame(
            {
                "ts_ms": [base_ms, base_ms + 1000],
                "price": [1e9, -1e9],
                "qty": [1e9, 1e9],
                "is_buyer_maker": [True, False],
            },
            schema=CRYPTO_TRADES_SCHEMA,
        ).write_parquet(t_dir / f"{d_str}.parquet")
        pl.DataFrame(
            {
                "ts_ms": [base_ms, base_ms],
                "percentage": [-1.0, 1.0],
                "depth": [1e9, 1e9],
                "notional": [1e9, 1e9],
            },
            schema=CRYPTO_DEPTH_SCHEMA,
        ).write_parquet(d_dir / f"{d_str}.parquet")


# ---------------------------------------------------------------------------
# TEST 1: Weekly Rebalance Zero-Turnover Holding Invariant & MTM Continuation
# ---------------------------------------------------------------------------


def test_w5_weekly_rebalance_zero_turnover_holding_and_mtm_invariants() -> None:
    """Verify weekly rebalance holds with exact 0 turnover/cost, MTM through end_date, lower cost than daily."""
    base_cfg = load_yaml("portfolio")
    assert int(base_cfg["backtest"]["rebalance_freq_days"]) == 5

    daily_df, universe_df, pred_df, _, eval_dates = _build_weekly_fixture(
        n_stocks=45, warmup_days=25, eval_days=35, seed=202605
    )
    last_date = eval_dates[-1]

    # Use a moderate kappa so both weekly & daily trade meaningfully on rotating alpha
    weekly_cfg = copy.deepcopy(base_cfg)
    weekly_cfg["portfolio"]["turnover_penalty_kappa"] = 0.02
    weekly_cfg["backtest"]["rebalance_freq_days"] = 5

    daily_cfg = copy.deepcopy(weekly_cfg)
    daily_cfg["backtest"]["rebalance_freq_days"] = 1

    # 1. Optimize weekly & daily portfolios
    w_weekly = optimize_portfolio_series(
        pred_df=pred_df, daily_df=daily_df, universe_df=universe_df, cfg=weekly_cfg
    )
    w_daily = optimize_portfolio_series(
        pred_df=pred_df, daily_df=daily_df, universe_df=universe_df, cfg=daily_cfg
    )
    validate_polars_schema(w_weekly, PORTFOLIO_WEIGHT_SCHEMA)
    validate_polars_schema(w_daily, PORTFOLIO_WEIGHT_SCHEMA)

    expected_weekly_signals = eval_dates[::5]  # 7 signals: offsets 0, 5, 10, 15, 20, 25, 30
    assert len(expected_weekly_signals) == 7
    assert sorted(w_weekly["date"].unique().to_list()) == expected_weekly_signals
    assert sorted(w_daily["date"].unique().to_list()) == eval_dates

    # 2. Run backtester with end_date=last_date
    bt_weekly = AShareBacktester.from_config(weekly_cfg, initial_capital=1e8)
    bt_daily = AShareBacktester.from_config(daily_cfg, initial_capital=1e8)

    eq_w, rw_w, sum_w = bt_weekly.run(
        w_weekly, daily_df, universe_df=universe_df, end_date=last_date
    )
    eq_d, rw_d, sum_d = bt_daily.run(
        w_daily, daily_df, universe_df=universe_df, end_date=last_date
    )
    validate_polars_schema(eq_w, EQUITY_CURVE_SCHEMA)
    validate_polars_schema(rw_w, PORTFOLIO_WEIGHT_SCHEMA)
    validate_polars_schema(rw_d, PORTFOLIO_WEIGHT_SCHEMA)

    # Full daily MTM coverage from eval_dates[1] through last_date (34 execution/MTM days)
    expected_exec_dates = eval_dates[1:]
    assert eq_w["date"].to_list() == expected_exec_dates
    assert eq_w["date"][-1] == last_date
    assert eq_w.height == eq_d.height == 34
    assert sorted(rw_w["date"].unique().to_list()) == expected_exec_dates

    # Map each weekly signal date t -> execution date t+1
    eval_idx_map = {d: i for i, d in enumerate(eval_dates)}
    weekly_exec_dates = {eval_dates[eval_idx_map[d] + 1] for d in expected_weekly_signals}
    last_rebal_exec_date = max(weekly_exec_dates)
    assert last_rebal_exec_date == eval_dates[31]  # Leaves 3 trailing MTM days (32, 33, 34)

    # 3. Every non-rebalance day has EXACT 0.0 turnover, cost_drag, cost_cny, notionals, & frozen cash
    hold_rows = eq_w.filter(~pl.col("date").is_in(list(weekly_exec_dates)))
    rebal_rows = eq_w.filter(pl.col("date").is_in(list(weekly_exec_dates)))
    assert rebal_rows.height == 7
    assert hold_rows.height == 27  # 34 - 7

    for zero_col in (
        "turnover",
        "cost_drag",
        "cost_cny",
        "commission_cny",
        "stamp_duty_cny",
        "slippage_cny",
        "buy_notional",
        "sell_notional",
    ):
        vals = hold_rows[zero_col].to_numpy()
        assert np.all(vals == 0.0), f"Non-zero {zero_col} found on holding days: {vals}"

    # Verify exact cash invariance on every holding day + exact cash-flow conservation on ALL days
    eq_dicts = eq_w.to_dicts()
    prev_cash = bt_weekly.initial_capital
    for row in eq_dicts:
        # NAV conservation on every single row
        assert math.isclose(
            row["nav"], row["cash"] + row["holdings_value"], rel_tol=0.0, abs_tol=1e-6
        )
        assert row["cash"] >= 0.0
        # Exact cash-flow conservation
        expected_cash = prev_cash + row["sell_notional"] - row["buy_notional"] - row["cost_cny"]
        assert math.isclose(row["cash"], expected_cash, rel_tol=0.0, abs_tol=1e-3), (
            f"Cash conservation mismatch on {row['date']}: {row['cash']} vs {expected_cash}"
        )
        if row["date"] not in weekly_exec_dates:
            assert row["cash"] == prev_cash, (
                f"Cash mutated on non-rebalance day {row['date']}: {prev_cash} -> {row['cash']}"
            )
        prev_cash = row["cash"]

    # Verify share quantities stay strictly unchanged across non-rebalance holding transitions
    price_lookup = {
        (r["date"], r["code"]): float(r["adj_close"])
        for r in daily_df.select(["date", "code", "adj_close"]).iter_rows(named=True)
    }
    susp_lookup = {
        (r["date"], r["code"]): bool(r["is_suspended"])
        for r in daily_df.select(["date", "code", "is_suspended"]).iter_rows(named=True)
    }
    nav_by_date = {r["date"]: float(r["nav"]) for r in eq_dicts}
    rw_by_date: dict[dt.date, dict[str, float]] = {}
    for (d_val,), grp in rw_w.group_by(["date"], maintain_order=False):
        rw_by_date[d_val] = {
            c: float(w)
            for c, w in zip(grp["code"].to_list(), grp["weight"].to_list(), strict=False)
            if float(w) > 1e-12
        }

    for i in range(1, len(expected_exec_dates)):
        d_prev = expected_exec_dates[i - 1]
        d_curr = expected_exec_dates[i]
        if d_curr in weekly_exec_dates:
            continue
        prev_codes = set(rw_by_date[d_prev].keys())
        curr_codes = set(rw_by_date[d_curr].keys())
        assert prev_codes == curr_codes, f"Held positions changed on holding day {d_curr}"
        for code in prev_codes:
            if susp_lookup.get((d_prev, code), False) or susp_lookup.get((d_curr, code), False):
                continue
            q_prev = rw_by_date[d_prev][code] * nav_by_date[d_prev] / price_lookup[(d_prev, code)]
            q_curr = rw_by_date[d_curr][code] * nav_by_date[d_curr] / price_lookup[(d_curr, code)]
            assert math.isclose(q_curr, q_prev, rel_tol=1e-9, abs_tol=1e-6), (
                f"Share qty drifted on holding day {d_curr} for {code}: {q_prev} -> {q_curr}"
            )

    # 4. Trailing MTM days after final weekly rebalance actively mark to market
    trailing_rows = eq_w.filter(pl.col("date") > last_rebal_exec_date)
    assert trailing_rows.height == 3
    assert float(trailing_rows["port_ret"].abs().sum()) > 1e-4
    assert float(trailing_rows["bench_ret"].abs().sum()) > 1e-4
    assert np.all(trailing_rows["turnover"].to_numpy() == 0.0)
    assert np.all(trailing_rows["cost_drag"].to_numpy() == 0.0)

    # 5. Summary audit fields & weekly vs daily cost reduction
    assert sum_w["max_nav_conservation_error"] == 0.0
    assert sum_w["execution_audit"]["max_nav_conservation_error"] == 0.0
    assert sum_w["min_cash"] >= 0.0
    assert sum_w["execution_audit"]["min_cash"] >= 0.0
    assert sum_w["rebalance_days"] == 7
    assert sum_w["execution_audit"]["rebalance_days"] == 7
    assert sum_d["rebalance_days"] == 34

    assert sum_w["total_cost_drag"] > 0.0
    assert sum_w["total_cost_drag"] < sum_d["total_cost_drag"]
    assert sum_w["total_cost_cny"] < sum_d["total_cost_cny"]
    assert sum_w["avg_daily_turnover"] < sum_d["avg_daily_turnover"]
    assert sum_w["avg_rebalance_turnover"] > sum_w["avg_daily_turnover"]

    # 6. Full backtest & attribution wrapper forwards end_date to main BT + cost sensitivity
    full_res = run_full_backtest_and_attribution(
        target_weights_df=w_weekly,
        daily_df=daily_df,
        universe_df=universe_df,
        pred_df=pred_df,
        cfg=weekly_cfg,
        initial_capital=1e8,
        end_date=last_date,
    )
    assert full_res["equity_df"]["date"][-1] == last_date
    assert np.array_equal(full_res["equity_df"]["nav"].to_numpy(), eq_w["nav"].to_numpy())
    cs_df = full_res["cost_sensitivity_df"]
    assert cs_df["n_days"].to_list() == [eq_w.height] * cs_df.height
    drags = cs_df["total_cost_drag"].to_list()
    assert drags[0] < drags[1] < drags[2], f"Expected strictly increasing cost drags: {drags}"


# ---------------------------------------------------------------------------
# TEST 2: end_date Edge Cases & Sparse Benchmark Carry-Forward
# ---------------------------------------------------------------------------


def test_w5_backtest_end_date_types_and_sparse_benchmark_fallback() -> None:
    """Verify end_date type handling, non-shrinking floor, and sparse bench_weight carry-forward."""
    base_cfg = load_yaml("portfolio")
    weekly_cfg = copy.deepcopy(base_cfg)
    weekly_cfg["portfolio"]["turnover_penalty_kappa"] = 0.02
    weekly_cfg["backtest"]["rebalance_freq_days"] = 5

    daily_df, universe_df, pred_df, _, eval_dates = _build_weekly_fixture(
        n_stocks=45, warmup_days=25, eval_days=35, seed=202606
    )
    last_date = eval_dates[-1]
    w_weekly = optimize_portfolio_series(
        pred_df=pred_df, daily_df=daily_df, universe_df=universe_df, cfg=weekly_cfg
    )

    bt = AShareBacktester.from_config(weekly_cfg, initial_capital=1e8)

    # Identical output for dt.date, dt.datetime, and ISO str
    eq_date, _, _ = bt.run(w_weekly, daily_df, universe_df=universe_df, end_date=last_date)
    eq_dt, _, _ = bt.run(
        w_weekly,
        daily_df,
        universe_df=universe_df,
        end_date=dt.datetime(last_date.year, last_date.month, last_date.day, 15, 0),
    )
    eq_str, _, _ = bt.run(
        w_weekly, daily_df, universe_df=universe_df, end_date=last_date.isoformat()
    )
    assert np.array_equal(eq_date["nav"].to_numpy(), eq_dt["nav"].to_numpy())
    assert np.array_equal(eq_date["nav"].to_numpy(), eq_str["nav"].to_numpy())

    # Earlier end_date must NEVER shrink below final signal's execution date
    early_end = eval_dates[10]
    eq_default, _, _ = bt.run(w_weekly, daily_df, universe_df=universe_df, end_date=None)
    eq_early, _, _ = bt.run(w_weekly, daily_df, universe_df=universe_df, end_date=early_end)
    assert eq_early["date"].to_list() == eq_default["date"].to_list()
    assert eq_early["date"][-1] == eval_dates[31]

    # Sparse fallback (universe_df=None) must carry forward bench_weight cleanly on holding & trailing days
    eq_sparse, rw_sparse, sum_sparse = bt.run(
        w_weekly, daily_df, universe_df=None, end_date=last_date
    )
    assert eq_sparse["date"][-1] == last_date
    assert sum_sparse["max_nav_conservation_error"] == 0.0
    # Holding & trailing days must have non-zero bench_ret (equal to universe_df since weights are equal)
    assert np.allclose(
        eq_sparse["bench_ret"].to_numpy(), eq_date["bench_ret"].to_numpy(), atol=1e-12
    )
    validate_polars_schema(rw_sparse, PORTFOLIO_WEIGHT_SCHEMA)


# ---------------------------------------------------------------------------
# TEST 3: Strict Zero-Leakage on Validation-Only `kappa` Search (Bit-Exact!)
# ---------------------------------------------------------------------------


def _assert_models_bundle_bit_exact(bundle_a: dict[str, Any], bundle_b: dict[str, Any], label: str) -> None:
    """Assert two deserialized models_bundle dicts are 100% bit-for-bit identical.

    Compares every non-PyTorch entry by exact pickle bytes (with explicit booster,
    hyperparameter, validation-IC, and raw IEEE-754 prediction checks for
    `base_rl_lgbm` under `n_jobs=1`), and compares `base_rl_gru` both on all
    non-module attributes (exact pickle bytes) and every parameter/buffer tensor
    (exact raw IEEE-754 bytes), avoiding PyTorch's C++ storage pointer ID in pickle.
    """
    assert set(bundle_a.keys()) == set(bundle_b.keys()), f"Key mismatch ({label})"
    for k in sorted(bundle_a.keys()):
        if k == "base_rl_lgbm":
            la, lb = bundle_a[k], bundle_b[k]
            assert la.n_jobs == lb.n_jobs == 1, (
                f"Expected single-threaded LightGBM (n_jobs=1) for bit-exact determinism ({label})"
            )
            assert la.best_params_ == lb.best_params_, (
                f"base_rl_lgbm.best_params_ differed ({label})"
            )
            assert (
                (math.isnan(la.best_val_ic_) and math.isnan(lb.best_val_ic_))
                or la.best_val_ic_ == lb.best_val_ic_
            ), f"base_rl_lgbm.best_val_ic_ differed ({label})"
            assert pickle.dumps(la.grid_results_) == pickle.dumps(lb.grid_results_), (
                f"base_rl_lgbm.grid_results_ differed ({label})"
            )
            assert (la.model_ is None) == (lb.model_ is None)
            if la.model_ is not None and lb.model_ is not None:
                assert la.model_.booster_.model_to_string() == lb.model_.booster_.model_to_string(), (
                    f"base_rl_lgbm booster model_to_string() differed ({label})"
                )
                probe_x = np.random.default_rng(12345).normal(size=(32, la.n_features_in_))
                pred_a = la.predict(probe_x)
                pred_b = lb.predict(probe_x)
                assert pred_a.tobytes() == pred_b.tobytes(), (
                    f"base_rl_lgbm predictions raw IEEE-754 bytes differed ({label})"
                )
            assert pickle.dumps(la) == pickle.dumps(lb), (
                f"models_bundle[{k!r}] raw pickle bytes differed ({label})"
            )
        elif k != "base_rl_gru":
            assert pickle.dumps(bundle_a[k]) == pickle.dumps(bundle_b[k]), (
                f"models_bundle[{k!r}] raw pickle bytes differed ({label})"
            )
        else:
            ga, gb = bundle_a[k], bundle_b[k]
            attrs_a = {ak: av for ak, av in ga.__dict__.items() if ak != "model_"}
            attrs_b = {bk: bv for bk, bv in gb.__dict__.items() if bk != "model_"}
            assert pickle.dumps(attrs_a) == pickle.dumps(attrs_b), (
                f"base_rl_gru non-model attributes differed ({label})"
            )
            assert (ga.model_ is None) == (gb.model_ is None)
            if ga.model_ is not None and gb.model_ is not None:
                sd_a = ga.model_.state_dict()
                sd_b = gb.model_.state_dict()
                assert list(sd_a.keys()) == list(sd_b.keys())
                for tk in sd_a:
                    ta = sd_a[tk].detach().cpu().numpy()
                    tb = sd_b[tk].detach().cpu().numpy()
                    assert ta.shape == tb.shape and ta.dtype == tb.dtype
                    assert ta.tobytes() == tb.tobytes(), (
                        f"base_rl_gru tensor {tk!r} raw bytes differed ({label})"
                    )


def test_w5_val_only_kappa_search_strict_zero_test_leakage_bit_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupting ALL test rows (>= 2024-01-01) by +-1e9 OR deleting them must leave pipeline artifacts bit-identical."""
    # Force single-threaded LightGBM (`n_jobs=1`) in this bit-exact test so multi-core
    # OpenMP L2 validation metric reductions on Linux x64 are strictly associative/deterministic.
    orig_load_yaml = run_pipeline_mod.load_yaml

    def _single_thread_models_load_yaml(name: str) -> dict[str, Any]:
        cfg = orig_load_yaml(name)
        if name in ("models", "models.yaml"):
            cfg = copy.deepcopy(cfg)
            cfg.setdefault("lightgbm", {})["n_jobs"] = 1
        return cfg

    monkeypatch.setattr(run_pipeline_mod, "load_yaml", _single_thread_models_load_yaml)

    data_cfg = load_yaml("data")
    test_start = dt.date.fromisoformat(str(data_cfg["splits"]["test_start"]))
    val_start = dt.date.fromisoformat(str(data_cfg["splits"]["val_start"]))
    val_end = dt.date.fromisoformat(str(data_cfg["splits"]["val_end"]))

    modes = [
        ("clean_with_test", True, False),
        ("corrupt_test_1e9", True, True),
        ("absent_test", False, False),
    ]
    outputs: dict[str, dict[str, Any]] = {}

    for name, include_test, corrupt_test in modes:
        root = tmp_path / name
        data_dir = root / "data"
        art_dir = root / "artifacts"
        rep_dir = root / "reports"

        _write_raw_ashare_dataset(
            data_dir / "raw" / "ashare",
            data_cfg,
            include_test=include_test,
            corrupt_test=corrupt_test,
            seed=42,
        )
        if corrupt_test:
            _write_corrupted_crypto_test_files(data_dir / "raw" / "crypto", data_cfg)

        manifest = run_pipeline(
            profile="mvp",
            fast_smoke=True,
            seed=42,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            reports_dir=rep_dir,
            skip_akshare=True,
            force_cpu=True,
        )

        # Sanity-check processed daily actually contains test rows in clean & corrupt modes
        proc_daily = pl.read_parquet(data_dir / "processed" / "ashare" / "daily.parquet")
        test_rows = proc_daily.filter(pl.col("date") >= test_start)
        if include_test:
            assert test_rows.height > 0
            if corrupt_test:
                assert float(test_rows["close"].max()) > 1e8  # type: ignore[arg-type]
        else:
            assert test_rows.height == 0

        kappa_bytes = (rep_dir / "val_kappa_search.json").read_bytes()
        ablation_bytes = (rep_dir / "ablation_val.csv").read_bytes()
        pool_val_bytes = (rep_dir / "factor_pool_val.parquet").read_bytes()
        with (art_dir / "models_bundle.pkl").open("rb") as fh:
            models_bundle = pickle.load(fh)
        manifest_obj = json.loads((art_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
        manifest_no_ts = {k: v for k, v in manifest_obj.items() if k != "generated_at_utc"}

        kappa_obj = json.loads(kappa_bytes.decode("utf-8"))
        vr_start_s, vr_end_s = str(kappa_obj["val_range"]).split("..")
        assert val_start <= dt.date.fromisoformat(vr_start_s) <= dt.date.fromisoformat(vr_end_s) <= val_end < test_start

        outputs[name] = {
            "kappa_bytes": kappa_bytes,
            "kappa_obj": kappa_obj,
            "ablation_bytes": ablation_bytes,
            "pool_val_bytes": pool_val_bytes,
            "models_bundle": models_bundle,
            "manifest_no_ts": manifest_no_ts,
            "selected_kappa": float(manifest["selected_kappa"]),
        }

    ref = outputs["clean_with_test"]
    for other_name in ("corrupt_test_1e9", "absent_test"):
        oth = outputs[other_name]
        assert oth["kappa_bytes"] == ref["kappa_bytes"], (
            f"val_kappa_search.json differed between clean_with_test and {other_name}!"
        )
        assert oth["ablation_bytes"] == ref["ablation_bytes"], (
            f"ablation_val.csv differed between clean_with_test and {other_name}!"
        )
        assert oth["pool_val_bytes"] == ref["pool_val_bytes"], (
            f"factor_pool_val.parquet differed between clean_with_test and {other_name}!"
        )
        assert oth["selected_kappa"] == ref["selected_kappa"], (
            f"selected_kappa differed between clean_with_test and {other_name}!"
        )
        _assert_models_bundle_bit_exact(
            ref["models_bundle"], oth["models_bundle"], label=f"clean_with_test vs {other_name}"
        )
        assert oth["manifest_no_ts"] == ref["manifest_no_ts"], (
            f"pipeline_manifest.json differed between clean_with_test and {other_name}!"
        )


# ---------------------------------------------------------------------------
# TEST 4: `final_eval` Strictly Consumes Frozen `selected_kappa` Without Re-Search
# ---------------------------------------------------------------------------


def test_w5_final_eval_strictly_consumes_frozen_kappa_without_re_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify final_eval consumes frozen selected_kappa once (no re-search) & respects sentinel override."""
    data_cfg = load_yaml("data")
    portfolio_cfg = load_yaml("portfolio")
    expected_freq = int(portfolio_cfg["backtest"]["rebalance_freq_days"])
    assert expected_freq == 5

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"

    _write_raw_ashare_dataset(
        data_dir / "raw" / "ashare",
        data_cfg,
        include_test=True,
        corrupt_test=False,
        seed=42,
    )

    pipe_manifest = run_pipeline(
        profile="mvp",
        fast_smoke=True,
        seed=42,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        reports_dir=rep_dir,
        skip_akshare=True,
        force_cpu=True,
    )
    frozen_kappa = float(pipe_manifest["selected_kappa"])

    # Spy on optimize_portfolio_series to verify exact call count == 1 and exact kappa/freq passed
    call_log: list[tuple[float, int]] = []
    orig_opt = final_eval_mod.optimize_portfolio_series

    def _spy_opt(*args: Any, **kwargs: Any) -> pl.DataFrame:
        cfg_arg = kwargs.get("cfg")
        assert cfg_arg is not None
        call_log.append(
            (
                float(cfg_arg["portfolio"]["turnover_penalty_kappa"]),
                int(cfg_arg["backtest"]["rebalance_freq_days"]),
            )
        )
        return orig_opt(*args, **kwargs)

    monkeypatch.setattr(final_eval_mod, "optimize_portfolio_series", _spy_opt)

    final_manifest = final_eval_mod.run_final_eval(
        profile="mvp",
        fast_smoke=True,
        seed=42,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        reports_dir=rep_dir,
    )

    # Strictly single call — zero kappa grid search during final_eval!
    assert call_log == [(frozen_kappa, expected_freq)]
    assert float(final_manifest["selected_kappa"]) == frozen_kappa
    assert int(final_manifest["rebalance_freq_days"]) == expected_freq

    bt_summary = json.loads((rep_dir / "backtest_summary.json").read_text(encoding="utf-8"))
    assert float(bt_summary["selected_kappa"]) == frozen_kappa
    assert int(bt_summary["rebalance_freq_days"]) == expected_freq
    # Weekly rebalance days must be strictly fewer than total test MTM days
    exec_audit = bt_summary["execution_audit"]
    assert 0 < int(exec_audit["rebalance_days"]) < int(bt_summary["n_days"])
    assert float(exec_audit["max_nav_conservation_error"]) == 0.0
    assert float(exec_audit["min_cash"]) >= 0.0

    # Trailing MTM check: equity_curve.parquet reaches max(test_dates)
    eq_df = pl.read_parquet(rep_dir / "equity_curve.parquet")
    test_end_actual = dt.date.fromisoformat(final_manifest["ashare_test_range"].split("..")[1])
    assert eq_df["date"][-1] == test_end_actual

    # Adversarial sentinel test: replace selected_kappa in a copied models_bundle.pkl with 0.777
    # (not in kappa_grid and not configs/portfolio.yaml default 0.15) to prove final_eval
    # strictly obeys models_bundle.pkl rather than config default or re-searching!
    sentinel_kappa = 0.777
    art_dir_2 = tmp_path / "artifacts_sentinel"
    rep_dir_2 = tmp_path / "reports_sentinel"
    shutil.copytree(art_dir, art_dir_2)
    bundle_path_2 = art_dir_2 / "models_bundle.pkl"
    with bundle_path_2.open("rb") as fh:
        bundle_2 = pickle.load(fh)
    bundle_2["selected_kappa"] = sentinel_kappa
    with bundle_path_2.open("wb") as fh:
        pickle.dump(bundle_2, fh)

    call_log.clear()
    final_manifest_2 = final_eval_mod.run_final_eval(
        profile="mvp",
        fast_smoke=True,
        seed=42,
        data_dir=data_dir,
        artifacts_dir=art_dir_2,
        reports_dir=rep_dir_2,
    )

    assert call_log == [(sentinel_kappa, expected_freq)]
    assert float(final_manifest_2["selected_kappa"]) == sentinel_kappa
    assert int(final_manifest_2["rebalance_freq_days"]) == expected_freq

    bt_summary_2 = json.loads((rep_dir_2 / "backtest_summary.json").read_text(encoding="utf-8"))
    assert float(bt_summary_2["selected_kappa"]) == sentinel_kappa
    assert int(bt_summary_2["rebalance_freq_days"]) == expected_freq
    # Higher sentinel kappa (0.777 vs lower frozen kappa) must not increase avg daily turnover
    if sentinel_kappa > frozen_kappa:
        assert float(bt_summary_2["avg_daily_turnover"]) <= float(bt_summary["avg_daily_turnover"]) + 1e-6
