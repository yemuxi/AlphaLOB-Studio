"""Comprehensive unit tests for A-share backtester, performance, Barra attribution & IC."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from alphalob.analytics.barra import (
    BARRA_DISCLOSURE,
    STYLE_FACTORS,
    build_cne_style_exposures,
    run_barra_attribution,
)
from alphalob.analytics.ic import (
    compute_ic_decay,
    compute_ic_series,
    compute_quantile_backtest,
    summarize_ic,
)
from alphalob.analytics.perf import compute_performance_metrics
from alphalob.backtest.ashare_bt import AShareBacktester, run_cost_sensitivity
from alphalob.backtest.attribution import run_full_backtest_and_attribution
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    PORTFOLIO_WEIGHT_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)


def _make_mini_daily(
    n_days: int = 10,
    codes: tuple[str, ...] = ("sh.600001", "sh.600002"),
    base_price: float = 10.0,
    daily_amount: float = 1e9,
    overrides: dict[tuple[int, str], dict] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, list[dt.date]]:
    """Build a small deterministic A-share daily + universe panel for targeted rule tests."""
    dates: list[dt.date] = []
    cur = dt.date(2023, 1, 3)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    overrides = overrides or {}
    rows: list[dict] = []
    uni_rows: list[dict] = []
    for d_idx, d in enumerate(dates):
        for s_idx, code in enumerate(codes):
            px = base_price * (1.0 + 0.002 * d_idx + 0.001 * s_idx)
            row = {
                "date": d,
                "code": code,
                "open": px,
                "high": px * 1.01,
                "low": px * 0.99,
                "close": px,
                "pre_close": px,
                "vwap": px,
                "adj_factor": 1.0,
                "adj_open": px,
                "adj_high": px * 1.01,
                "adj_low": px * 0.99,
                "adj_close": px,
                "adj_vwap": px,
                "volume": daily_amount / px,
                "amount": daily_amount,
                "turn": 0.01,
                "float_mktcap": 1e10,
                "pe_ttm": 15.0,
                "pb_mrq": 2.0,
                "industry": "Bank" if s_idx % 2 == 0 else "Tech",
                "is_st": False,
                "is_suspended": False,
                "is_limit_up": False,
                "is_limit_down": False,
                "is_one_word_up": False,
                "is_one_word_down": False,
                "is_anomaly": False,
            }
            ov = overrides.get((d_idx, code))
            if ov:
                row.update(ov)
            rows.append(row)
            uni_rows.append(
                {
                    "date": d,
                    "code": code,
                    "in_hs300": True,
                    "in_zz500": False,
                    "bench_weight": 1.0 / len(codes),
                }
            )

    daily_df = cast_polars_schema(pl.DataFrame(rows), ASHARE_DAILY_SCHEMA)
    uni_df = cast_polars_schema(pl.DataFrame(uni_rows), ASHARE_UNIVERSE_SCHEMA)
    return daily_df, uni_df, dates


def _build_rotating_weights(
    daily_df: pl.DataFrame,
    universe_df: pl.DataFrame,
    start_idx: int = 20,
    end_idx: int = 120,
) -> pl.DataFrame:
    """Create deterministic daily rotating long-only target weights for testing."""
    dates = sorted(daily_df["date"].unique().to_list())[start_idx:end_idx]
    codes = sorted(daily_df["code"].unique().to_list())
    n = len(codes)
    rows: list[dict] = []
    for d_i, d in enumerate(dates):
        # Rotate emphasis across stocks every day to generate real turnover
        active_slice = [(d_i + k) % n for k in range(8)]
        w_map = {codes[idx]: 1.0 / len(active_slice) for idx in active_slice}
        for code in codes:
            rows.append({"date": d, "code": code, "weight": w_map.get(code, 0.0)})
    w_df = pl.DataFrame(rows)
    w_df = w_df.join(
        universe_df.select(["date", "code", "bench_weight"]),
        on=["date", "code"],
        how="left",
    ).with_columns(pl.col("bench_weight").fill_null(0.0))
    return cast_polars_schema(w_df, PORTFOLIO_WEIGHT_SCHEMA)


# ---------------------------------------------------------------------------
# 1. A-Share Microstructure Rules Tests
# ---------------------------------------------------------------------------


def test_t_plus_1_blocks_same_day_sell_and_allows_next_day() -> None:
    """Shares bought on day t are tracked in bought_today_shares and cannot be sold until t+1."""
    bt = AShareBacktester(cost_bps_two_side=30.0, enforce_t_plus_1=True, initial_capital=1e6)
    state = bt.create_initial_state()

    # Buy 1000 shares on day t
    buy_res = bt.execute_order(state, "sh.600001", side=1, qty=1000.0, exec_price=10.0)
    assert buy_res["executed_qty"] == pytest.approx(1000.0)
    assert state.shares["sh.600001"] == pytest.approx(1000.0)
    assert state.bought_today_shares["sh.600001"] == pytest.approx(1000.0)
    assert state.sellable_shares.get("sh.600001", 0.0) == pytest.approx(0.0)

    # Attempt to sell on the SAME day t -> must be blocked by T+1
    sell_same_day = bt.execute_order(state, "sh.600001", side=-1, qty=1000.0, exec_price=10.5)
    assert sell_same_day["executed_qty"] == pytest.approx(0.0)
    assert sell_same_day["blocked_reason"] == "t_plus_1"
    assert state.n_blocked_t_plus_1 == 1
    assert state.n_blocked_sells == 1
    assert state.shares["sh.600001"] == pytest.approx(1000.0)

    # Advance to day t+1 -> bought_today_shares roll over into sellable_shares
    state.rollover_day()
    assert state.sellable_shares["sh.600001"] == pytest.approx(1000.0)
    assert state.bought_today_shares.get("sh.600001", 0.0) == pytest.approx(0.0)

    # Sell on day t+1 succeeds
    sell_next_day = bt.execute_order(state, "sh.600001", side=-1, qty=1000.0, exec_price=10.5)
    assert sell_next_day["executed_qty"] == pytest.approx(1000.0)
    assert sell_next_day["blocked_reason"] is None
    assert state.shares.get("sh.600001", 0.0) == pytest.approx(0.0)

    # Verify with enforce_t_plus_1=False, same-day sell is allowed
    bt_no_t1 = AShareBacktester(cost_bps_two_side=30.0, enforce_t_plus_1=False, initial_capital=1e6)
    st2 = bt_no_t1.create_initial_state()
    bt_no_t1.execute_order(st2, "sh.600001", side=1, qty=500.0, exec_price=10.0)
    res2 = bt_no_t1.execute_order(st2, "sh.600001", side=-1, qty=500.0, exec_price=10.0)
    assert res2["executed_qty"] == pytest.approx(500.0)
    assert st2.n_blocked_t_plus_1 == 0


def test_one_word_limit_up_blocks_buy_and_limit_down_blocks_sell() -> None:
    """Locked limit-up blocks buys (allows sells); locked limit-down blocks sells (allows buys)."""
    overrides = {
        # Day 1: sh.600001 is one-word limit up -> buy from day 0 signal MUST be blocked
        (1, "sh.600001"): {
            "is_limit_up": True,
            "is_one_word_up": True,
            "open": 11.0,
            "high": 11.0,
            "low": 11.0,
            "close": 11.0,
            "vwap": 11.0,
            "adj_close": 11.0,
            "adj_vwap": 11.0,
        },
        # Day 2: sh.600002 is locked limit-down (is_limit_down & open==low) -> sell blocked
        (2, "sh.600002"): {
            "is_limit_down": True,
            "is_one_word_down": False,  # Test the (is_limit_down & open == low) fallback rule
            "open": 9.0,
            "high": 9.5,
            "low": 9.0,
            "close": 9.0,
            "vwap": 9.0,
            "adj_close": 9.0,
            "adj_vwap": 9.0,
        },
    }
    daily_df, uni_df, dates = _make_mini_daily(n_days=5, overrides=overrides)

    # Day 0 signal -> Day 1 exec: try to buy 50% sh.600001 (blocked!) & 50% sh.600002 (succeeds)
    # Day 1 signal -> Day 2 exec: try to sell sh.600002 to 0% (blocked by limit-down!) & buy sh.600001
    # Day 2 signal -> Day 3 exec: sell sh.600002 to 0% (succeeds now)
    w_rows = [
        {"date": dates[0], "code": "sh.600001", "weight": 0.5},
        {"date": dates[0], "code": "sh.600002", "weight": 0.5},
        {"date": dates[1], "code": "sh.600001", "weight": 0.5},
        {"date": dates[1], "code": "sh.600002", "weight": 0.0},
        {"date": dates[2], "code": "sh.600001", "weight": 0.5},
        {"date": dates[2], "code": "sh.600002", "weight": 0.0},
    ]
    w_df = pl.DataFrame(w_rows)

    bt = AShareBacktester(cost_bps_two_side=30.0, initial_capital=1e7)
    eq_df, real_w, summary = bt.run(w_df, daily_df, uni_df)

    assert summary["n_blocked_limit_up"] == 1
    assert summary["n_blocked_limit_down"] == 1
    assert summary["n_blocked_buys"] == 1
    assert summary["n_blocked_sells"] == 1

    # On Day 1 (dates[1]), sh.600001 realized weight must be 0.0 (buy was blocked)
    w_d1 = real_w.filter((pl.col("date") == dates[1]) & (pl.col("code") == "sh.600001"))["weight"][0]
    assert w_d1 == pytest.approx(0.0)

    # On Day 2 (dates[2]), sh.600002 realized weight must remain > 0.3 (sell was blocked)
    w_d2 = real_w.filter((pl.col("date") == dates[2]) & (pl.col("code") == "sh.600002"))["weight"][0]
    assert w_d2 > 0.3

    # On Day 3 (dates[3]), sh.600002 sell succeeds -> weight drops to 0.0
    w_d3 = real_w.filter((pl.col("date") == dates[3]) & (pl.col("code") == "sh.600002"))["weight"][0]
    assert w_d3 == pytest.approx(0.0)

    assert eq_df.height == 3


def test_suspension_blocks_both_buy_and_sell_and_freezes_shares() -> None:
    """Suspended stock blocks both buy and sell and marks at last known close price."""
    overrides = {
        # Day 2: sh.600001 suspended (we hold it and try to sell -> blocked)
        #        sh.600002 suspended (we don't hold it and try to buy -> blocked)
        (2, "sh.600001"): {"is_suspended": True, "volume": 0.0, "amount": 0.0},
        (2, "sh.600002"): {"is_suspended": True, "volume": 0.0, "amount": 0.0},
    }
    daily_df, uni_df, dates = _make_mini_daily(n_days=5, overrides=overrides)
    w_rows = [
        # Day 0 -> Day 1: buy 100% sh.600001
        {"date": dates[0], "code": "sh.600001", "weight": 0.8},
        {"date": dates[0], "code": "sh.600002", "weight": 0.0},
        # Day 1 -> Day 2 (both suspended!): try to sell sh.600001 and buy sh.600002
        {"date": dates[1], "code": "sh.600001", "weight": 0.0},
        {"date": dates[1], "code": "sh.600002", "weight": 0.8},
        # Day 2 -> Day 3 (resumed): sell sh.600001 and buy sh.600002
        {"date": dates[2], "code": "sh.600001", "weight": 0.0},
        {"date": dates[2], "code": "sh.600002", "weight": 0.8},
    ]
    w_df = pl.DataFrame(w_rows)

    bt = AShareBacktester(cost_bps_two_side=30.0, initial_capital=1e7)
    eq_df, real_w, summary = bt.run(w_df, daily_df, uni_df)

    assert summary["n_blocked_suspended"] == 2
    assert summary["n_blocked_buys"] == 1
    assert summary["n_blocked_sells"] == 1

    # On Day 2 (dates[2]), zero turnover and zero cost because both trades were suspended
    day2 = eq_df.filter(pl.col("date") == dates[2])
    assert float(day2["buy_notional"][0]) == pytest.approx(0.0)
    assert float(day2["sell_notional"][0]) == pytest.approx(0.0)
    assert float(day2["cost_cny"][0]) == pytest.approx(0.0)

    # Holdings and NAV remain strictly frozen at Day 1 mark price on Day 2 (zero phantom PnL)
    day1 = eq_df.filter(pl.col("date") == dates[1])
    assert float(day2["holdings_value"][0]) == pytest.approx(float(day1["holdings_value"][0]), abs=1e-9)
    assert float(day2["nav"][0]) == pytest.approx(float(day1["nav"][0]), abs=1e-9)
    assert float(day2["port_ret"][0]) == pytest.approx(0.0, abs=1e-12)
    w1_d2 = real_w.filter((pl.col("date") == dates[2]) & (pl.col("code") == "sh.600001"))["weight"][0]
    w2_d2 = real_w.filter((pl.col("date") == dates[2]) & (pl.col("code") == "sh.600002"))["weight"][0]
    assert w1_d2 > 0.7
    assert w2_d2 == pytest.approx(0.0)


def test_suspended_stock_freezes_mark_price_against_phantom_pnl() -> None:
    """Regression D1: suspended bar with +40% adj_close MUST NOT generate phantom PnL."""
    overrides = {
        (1, "sh.600001"): {
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "vwap": 10.0,
            "adj_close": 10.0,
            "adj_vwap": 10.0,
        },
        # Day 2 suspended with +40% changed adj_close (14.0) — must stay frozen at 10.0!
        (2, "sh.600001"): {
            "is_suspended": True,
            "volume": 0.0,
            "amount": 0.0,
            "close": 14.0,
            "vwap": 14.0,
            "adj_close": 14.0,
            "adj_vwap": 14.0,
        },
        # Day 3 resumes trading at 14.0 -> gap recognized only upon resumption
        (3, "sh.600001"): {
            "is_suspended": False,
            "open": 14.0,
            "high": 14.0,
            "low": 14.0,
            "close": 14.0,
            "vwap": 14.0,
            "adj_close": 14.0,
            "adj_vwap": 14.0,
        },
    }
    daily_df, uni_df, dates = _make_mini_daily(n_days=5, overrides=overrides)
    w_df = pl.DataFrame(
        [
            {"date": dates[0], "code": "sh.600001", "weight": 0.5},
            {"date": dates[1], "code": "sh.600001", "weight": 0.0},  # Sell attempt blocked on Day 2
            {"date": dates[2], "code": "sh.600001", "weight": 0.5},  # Hold through Day 3 resumption
        ]
    )

    bt = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e7)
    eq_df, _, summary = bt.run(w_df, daily_df, uni_df)

    d1 = eq_df.filter(pl.col("date") == dates[1])
    d2 = eq_df.filter(pl.col("date") == dates[2])
    d3 = eq_df.filter(pl.col("date") == dates[3])

    assert summary["n_blocked_suspended"] == 1
    assert summary["n_blocked_sells"] == 1
    assert float(d1["holdings_value"][0]) == pytest.approx(5_000_000.0, abs=1e-6)
    # Day 2 (suspended): holdings and NAV remain strictly frozen at 5M / 10M, zero return
    assert float(d2["holdings_value"][0]) == pytest.approx(5_000_000.0, abs=1e-6)
    assert float(d2["nav"][0]) == pytest.approx(10_000_000.0, abs=1e-6)
    assert float(d2["port_ret"][0]) == pytest.approx(0.0, abs=1e-12)
    # Day 3 (resumed at 14.0): 500k shares worth 7M -> NAV rises to 12M
    assert float(d3["nav"][0]) == pytest.approx(12_000_000.0, abs=1e-6)


def test_liquidity_participation_cap_and_split_unit_consistency() -> None:
    """Single-stock daily traded notional <= 5% * daily_amount even across adj_factor != 1."""
    # Day 1 has adj_factor = 2.0 (stock split) and small daily_amount = 1e6 CNY
    overrides = {
        (1, "sh.600001"): {
            "adj_factor": 2.0,
            "vwap": 5.0,
            "close": 5.0,
            "adj_vwap": 10.0,
            "adj_close": 10.0,
            "volume": 200_000.0,
            "amount": 1_000_000.0,  # 5% cap = 50,000 CNY
        },
    }
    daily_df, uni_df, dates = _make_mini_daily(n_days=4, overrides=overrides)
    w_rows = [
        {"date": dates[0], "code": "sh.600001", "weight": 0.5},  # Wants 50M CNY >> 50k cap!
        {"date": dates[0], "code": "sh.600002", "weight": 0.0},
    ]
    w_df = pl.DataFrame(w_rows)

    bt = AShareBacktester(
        cost_bps_two_side=30.0,
        max_participation_of_amount=0.05,
        initial_capital=1e8,
    )
    eq_df, _, summary = bt.run(w_df, daily_df, uni_df)

    assert summary["n_liquidity_clipped"] == 1
    assert summary["max_realized_participation"] <= 0.05 + 1e-12
    assert float(eq_df["buy_notional"][0]) == pytest.approx(50_000.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Cash, NAV, Cost Conservation & Timing Verification
# ---------------------------------------------------------------------------


def test_exact_cash_nav_cost_conservation_and_roundtrip_reconciliation(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Verify nav == cash + holdings_value (< 1e-6), cash >= -1e-6, exact 30bps round-trip."""
    w_df = _build_rotating_weights(sample_ashare_daily, sample_ashare_universe, 10, 100)
    bt = AShareBacktester(
        cost_bps_two_side=30.0,
        commission_one_side_bps=2.5,
        stamp_duty_sell_bps=5.0,
        max_participation_of_amount=0.05,
        initial_capital=1e8,
    )
    eq_df, real_w, summary = bt.run(w_df, sample_ashare_daily, sample_ashare_universe)

    validate_polars_schema(real_w, PORTFOLIO_WEIGHT_SCHEMA)
    assert eq_df.height > 80

    # Exact NAV conservation and non-negative cash on every single day
    nav_diff = (eq_df["nav"] - (eq_df["cash"] + eq_df["holdings_value"])).abs().max()
    assert float(nav_diff) < 1e-6
    assert summary["max_nav_conservation_error"] < 1e-6
    assert float(eq_df["cash"].min()) >= -1e-6
    assert summary["min_cash"] >= -1e-6
    assert summary["max_realized_participation"] <= 0.05 + 1e-12

    # Cost component sum identity
    cost_sum_diff = (
        eq_df["cost_cny"]
        - (eq_df["commission_cny"] + eq_df["stamp_duty_cny"] + eq_df["slippage_cny"])
    ).abs().max()
    assert float(cost_sum_diff) < 1e-6

    # Round-trip cost reconciliation: buy N + sell N == 30.0 bps * N
    detail = bt.compute_trade_cost_breakdown(buy_notional=1e6, sell_notional=1e6)
    assert detail["effective_two_side_bps"] == pytest.approx(30.0, abs=1e-12)
    assert detail["total_cost"] == pytest.approx(3000.0, abs=1e-9)
    assert detail["commission"] == pytest.approx(500.0, abs=1e-9)
    assert detail["stamp_duty"] == pytest.approx(500.0, abs=1e-9)
    assert detail["slippage"] == pytest.approx(2000.0, abs=1e-9)


def test_next_day_vwap_execution_timing_no_same_day_fill() -> None:
    """Signal on day 0 must execute on day 1 at adj_vwap (NOT day 0 close)."""
    overrides = {
        (1, "sh.600001"): {
            "vwap": 10.0,
            "adj_vwap": 10.0,
            "close": 12.0,
            "adj_close": 12.0,  # +20% intraday from VWAP to close on execution day
        },
    }
    daily_df, uni_df, dates = _make_mini_daily(n_days=4, overrides=overrides)
    w_df = pl.DataFrame([{"date": dates[0], "code": "sh.600001", "weight": 0.5}])

    bt = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e6)
    eq_df, _, _ = bt.run(w_df, daily_df, uni_df)

    # First row of equity_df MUST be dates[1] (next trading day), NOT dates[0]
    assert eq_df["date"][0] == dates[1]
    # Bought 500k at adj_vwap=10.0 -> 50,000 shares -> marked at adj_close=12.0 -> 600k + 500k cash = 1.1M
    assert float(eq_df["nav"][0]) == pytest.approx(1_100_000.0, rel=1e-9)
    assert float(eq_df["port_ret"][0]) == pytest.approx(0.10, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Cost Sensitivity Monotonicity Test
# ---------------------------------------------------------------------------


def test_cost_sensitivity_monotonicity(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Higher cost bps (10 < 30 < 50) must monotonically reduce NAV, ann_return, oos_ann_excess."""
    w_df = _build_rotating_weights(sample_ashare_daily, sample_ashare_universe, 10, 100)
    sens_df = run_cost_sensitivity(
        target_weights_df=w_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        cost_levels_bps=(10.0, 30.0, 50.0),
    )

    assert sens_df["cost_bps_two_side"].to_list() == [10.0, 30.0, 50.0]
    final_navs = sens_df["final_nav"].to_list()
    ann_rets = sens_df["ann_return"].to_list()
    excess_rets = sens_df["oos_ann_excess"].to_list()
    cost_drags = sens_df["total_cost_drag"].to_list()

    assert final_navs[0] > final_navs[1] > final_navs[2]
    assert ann_rets[0] > ann_rets[1] > ann_rets[2]
    assert excess_rets[0] > excess_rets[1] > excess_rets[2]
    assert cost_drags[0] < cost_drags[1] < cost_drags[2]


# ---------------------------------------------------------------------------
# 4. Zero Look-Ahead Perturbation Tests (Backtest & Barra)
# ---------------------------------------------------------------------------


def test_zero_lookahead_perturbation_backtest_and_barra(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Perturbing daily_df & weights strictly AFTER t_cut must NOT change outputs for date <= t_cut."""
    all_dates = sorted(sample_ashare_daily["date"].unique().to_list())
    t_cut = all_dates[70]

    w_df = _build_rotating_weights(sample_ashare_daily, sample_ashare_universe, 10, 120)

    # Perturb prices, amounts, flags, and weights strictly AFTER t_cut
    perturbed_daily = sample_ashare_daily.with_columns(
        [
            pl.when(pl.col("date") > t_cut)
            .then(pl.col("adj_close") * 3.7)
            .otherwise(pl.col("adj_close"))
            .alias("adj_close"),
            pl.when(pl.col("date") > t_cut)
            .then(pl.col("adj_vwap") * 2.9)
            .otherwise(pl.col("adj_vwap"))
            .alias("adj_vwap"),
            pl.when(pl.col("date") > t_cut)
            .then(pl.col("float_mktcap") * 5.0)
            .otherwise(pl.col("float_mktcap"))
            .alias("float_mktcap"),
            pl.when(pl.col("date") > t_cut)
            .then(pl.col("turn") * 4.0)
            .otherwise(pl.col("turn"))
            .alias("turn"),
        ]
    )
    perturbed_weights = w_df.with_columns(
        pl.when(pl.col("date") > t_cut)
        .then(0.05)
        .otherwise(pl.col("weight"))
        .alias("weight")
    )

    bt = AShareBacktester(cost_bps_two_side=30.0)
    eq_base, rw_base, _ = bt.run(w_df, sample_ashare_daily, sample_ashare_universe)
    eq_pert, rw_pert, _ = bt.run(perturbed_weights, perturbed_daily, sample_ashare_universe)

    eq_base_pre = eq_base.filter(pl.col("date") <= t_cut)
    eq_pert_pre = eq_pert.filter(pl.col("date") <= t_cut)
    assert eq_base_pre.height == eq_pert_pre.height > 50

    for col in ("nav", "cash", "holdings_value", "port_ret", "bench_ret", "excess_ret", "cost_cny"):
        diff = float((eq_base_pre[col] - eq_pert_pre[col]).abs().max())
        assert diff < 1e-12, f"Look-ahead detected in backtest column '{col}': max diff={diff}"

    # Verify Barra style exposures and attribution are strictly causal up to t_cut
    exp_base = build_cne_style_exposures(sample_ashare_daily).filter(pl.col("date") <= t_cut)
    exp_pert = build_cne_style_exposures(perturbed_daily).filter(pl.col("date") <= t_cut)
    for f in STYLE_FACTORS:
        diff = float((exp_base[f] - exp_pert[f]).abs().max())
        assert diff < 1e-12, f"Look-ahead detected in style factor '{f}': max diff={diff}"

    attr_base, _ = run_barra_attribution(rw_base, sample_ashare_daily)
    attr_pert, _ = run_barra_attribution(rw_pert, perturbed_daily)
    ab_pre = attr_base.filter(pl.col("date") <= t_cut)
    ap_pre = attr_pert.filter(pl.col("date") <= t_cut)
    assert ab_pre.height == ap_pre.height > 40
    for col in ("total_active_ret", "style_total_contrib", "industry_contrib", "specific_alpha"):
        diff = float((ab_pre[col] - ap_pre[col]).abs().max())
        assert diff < 1e-12, f"Look-ahead detected in Barra column '{col}': max diff={diff}"


# ---------------------------------------------------------------------------
# 5. Barra Attribution Exact Identity & Disclosure Tests
# ---------------------------------------------------------------------------


def test_barra_exact_additive_identity_and_disclosure(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """sum(style) + industry + specific_alpha == total_active_ret (< 1e-10) every day."""
    w_df = _build_rotating_weights(sample_ashare_daily, sample_ashare_universe, 25, 130)
    daily_attr, summary = run_barra_attribution(w_df, sample_ashare_daily)

    assert daily_attr.height > 90
    assert summary["disclosure"] == BARRA_DISCLOSURE
    assert summary["disclosure"] == "Barra-style attribution using self-constructed CNE-like style factors"
    assert summary["max_daily_identity_error"] < 1e-10
    assert summary["cum_identity_error"] < 1e-10

    # Verify directly from individual style columns + industry + specific_alpha
    style_sum_expr = sum(pl.col(f"{f}_contrib") for f in STYLE_FACTORS)
    reconstructed = (
        daily_attr.with_columns(
            (
                style_sum_expr
                + pl.col("industry_contrib")
                + pl.col("specific_alpha")
                - pl.col("total_active_ret")
            )
            .abs()
            .alias("_check_err")
        )["_check_err"]
        .max()
    )
    assert float(reconstructed) < 1e-10


# ---------------------------------------------------------------------------
# 6. IC, IC Decay, 5-Quintile Monotonicity & Performance Analytics Tests
# ---------------------------------------------------------------------------


def test_ic_decay_and_quintile_monotonicity() -> None:
    """Verify IC series, decaying IC across horizons (1,5,10,20), and 5-quintile monotonicity."""
    rng = np.random.default_rng(7)
    n_days = 120
    n_stocks = 50
    start = dt.date(2023, 1, 3)
    dates: list[dt.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    codes = [f"sh.60{i:04d}" for i in range(n_stocks)]
    # Generate i.i.d. alpha signal where 1-day forward return (entry_delay=1) responds to today's signal,
    # so IC(h=1) is strongest and cumulative forward-return IC decays monotonically as ~1/sqrt(h).
    signals = rng.normal(0.0, 1.0, size=(n_days, n_stocks))
    prices = np.full((n_days, n_stocks), 20.0, dtype=np.float64)
    for t in range(1, n_days):
        sig_drive = signals[t - 2] if t >= 2 else np.zeros(n_stocks)
        ret_t = 0.008 * sig_drive + rng.normal(0.0, 0.006, size=n_stocks)
        prices[t] = prices[t - 1] * (1.0 + ret_t)

    rows: list[dict] = []
    for t, d in enumerate(dates):
        for s, c in enumerate(codes):
            lbl = (prices[t + 2, s] / prices[t + 1, s] - 1.0) if t + 2 < n_days else None
            rows.append(
                {
                    "date": d,
                    "code": c,
                    "pred": float(signals[t, s]),
                    "label": float(lbl) if lbl is not None else None,
                    "adj_vwap": float(prices[t, s]),
                }
            )
    panel_df = pl.DataFrame(rows)

    # 1. IC series & summary
    ic_df = compute_ic_series(panel_df)
    ic_stats = summarize_ic(ic_df)
    assert ic_stats["n_days"] == n_days - 2
    assert ic_stats["mean_rankic"] > 0.50
    assert ic_stats["icir"] > 3.0
    assert ic_stats["t_stat"] > 20.0
    assert ic_stats["positive_ratio"] > 0.95

    # 2. IC decay across horizons=(1, 5, 10, 20)
    decay_df = compute_ic_decay(panel_df, horizons=(1, 5, 10, 20), entry_delay=1)
    assert decay_df["horizon"].to_list() == [1, 5, 10, 20]
    ics = decay_df["mean_rankic"].to_list()
    assert ics[0] == pytest.approx(ic_stats["mean_rankic"], abs=1e-12)
    assert ics[0] > ics[1] > ics[2] > ics[3] > 0.0

    # 3. 5-quintile monotonicity
    q_daily, q_summary = compute_quantile_backtest(panel_df, n_quantiles=5)
    assert q_summary["label"].to_list() == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    q_means = q_summary["mean_ret"].to_list()
    assert q_means == sorted(q_means)  # Strictly monotonic Q1 < Q2 < Q3 < Q4 < Q5
    assert float(q_summary["monotonicity_spearman"][0]) == pytest.approx(1.0)
    assert float(q_summary["ls_cum_nav"][0]) > 1.50
    assert q_daily.height == n_days - 2


def test_performance_metrics_all_keys_and_analytical_values() -> None:
    """Verify compute_performance_metrics returns all 13 keys with exact analytical values."""
    # 4-day deterministic return stream
    dates = [dt.date(2023, 1, 3) + dt.timedelta(days=i) for i in range(4)]
    port_rets = [0.02, -0.05, 0.03, 0.01]
    bench_rets = [0.01, -0.02, 0.01, 0.00]
    ex_rets = [p - b for p, b in zip(port_rets, bench_rets, strict=True)]
    eq = pl.DataFrame(
        {
            "date": dates,
            "port_ret": port_rets,
            "bench_ret": bench_rets,
            "excess_ret": ex_rets,
            "turnover": [0.10, 0.20, 0.15, 0.05],
            "cost_drag": [0.0003, 0.0006, 0.00045, 0.00015],
        }
    )
    m = compute_performance_metrics(eq, annualization=252)
    expected_keys = {
        "ann_return",
        "bench_ann_return",
        "oos_ann_excess",
        "tracking_error",
        "oos_ir",
        "sharpe",
        "oos_max_dd",
        "excess_max_dd",
        "calmar",
        "win_rate",
        "avg_daily_turnover",
        "total_cost_drag",
        "n_days",
    }
    assert set(m.keys()) == expected_keys
    assert m["n_days"] == 4
    assert m["oos_max_dd"] == pytest.approx(0.05, rel=1e-9)
    assert m["win_rate"] == pytest.approx(0.75, rel=1e-9)
    assert m["avg_daily_turnover"] == pytest.approx(0.125, rel=1e-9)
    assert m["total_cost_drag"] == pytest.approx(0.0015, rel=1e-9)
    assert m["oos_ir"] > 0.0


# ---------------------------------------------------------------------------
# 7. End-to-End Integration Test (run_full_backtest_and_attribution)
# ---------------------------------------------------------------------------


def test_run_full_backtest_and_attribution_end_to_end(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Integration test tying backtest, perf, cost sensitivity, Barra & IC with portfolio.yaml."""
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "portfolio.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    w_df = _build_rotating_weights(sample_ashare_daily, sample_ashare_universe, 20, 110)

    # Synthetic prediction panel matching PREDICTION_SCHEMA
    pred_df = (
        sample_ashare_daily.select(["date", "code", "adj_vwap"])
        .sort(["code", "date"])
        .with_columns(
            [
                pl.lit("ensemble").alias("model"),
                pl.lit("val").alias("split"),
                (pl.col("adj_vwap").shift(-6).over("code") / pl.col("adj_vwap").shift(-1).over("code") - 1.0)
                .alias("label"),
            ]
        )
        .with_columns((pl.col("label") * 0.5).alias("pred"))
        .drop_nulls()
        .select(["date", "code", "model", "split", "pred", "label"])
    )

    res = run_full_backtest_and_attribution(
        target_weights_df=w_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        pred_df=pred_df,
        cfg=cfg,
    )

    assert res["equity_df"].height > 80
    validate_polars_schema(res["realized_weights_df"], PORTFOLIO_WEIGHT_SCHEMA)
    assert res["barra_summary"]["max_daily_identity_error"] < 1e-10
    assert res["barra_summary"]["disclosure"] == BARRA_DISCLOSURE
    assert res["cost_sensitivity_df"]["cost_bps_two_side"].to_list() == [10.0, 30.0, 50.0]
    assert res["ic_summary"] is not None and res["ic_summary"]["mean_rankic"] > 0.5
    assert res["ic_decay_df"] is not None and res["ic_decay_df"]["horizon"].to_list() == [1, 5, 10, 20]
    assert res["quantile_summary_df"] is not None and res["quantile_summary_df"].height == 5


# ---------------------------------------------------------------------------
# 8. Weekly Sparse Rebalance & end_date Mark-to-Market Continuation Tests
# ---------------------------------------------------------------------------


def test_weekly_sparse_rebalance_with_end_date_mtm_and_zero_holding_cost(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Weekly sparse target weights (freq=5) with end_date hold with 0 trades/cost and full MTM."""
    all_dates = sorted(sample_ashare_daily["date"].unique().to_list())
    start_idx = 10
    end_idx = 65  # 55 trading days of execution (indices 11..65)
    end_date = all_dates[end_idx]

    # Daily signals on indices 10..64 -> daily execution covers indices 11..65 (exact match to end_date)
    daily_w_df = _build_rotating_weights(
        sample_ashare_daily, sample_ashare_universe, start_idx=start_idx, end_idx=end_idx
    )

    # Weekly sparse target weights (every 5 trading days: indices 10, 15, ..., 60 -> 11 signals).
    # Final weekly signal is index 60 (executes on index 61), leaving 4 trailing MTM days (62..65).
    weekly_signal_dates = all_dates[start_idx:end_idx:5]
    assert weekly_signal_dates[-1] == all_dates[60]
    weekly_exec_dates = {all_dates[all_dates.index(d) + 1] for d in weekly_signal_dates}
    weekly_w_df = daily_w_df.filter(pl.col("date").is_in(weekly_signal_dates))

    bt = AShareBacktester(cost_bps_two_side=30.0, initial_capital=1e8)
    eq_weekly, rw_weekly, sum_weekly = bt.run(
        weekly_w_df, sample_ashare_daily, sample_ashare_universe, end_date=end_date
    )
    eq_daily, _, sum_daily = bt.run(
        daily_w_df, sample_ashare_daily, sample_ashare_universe, end_date=end_date
    )
    # Backward compatibility: end_date=None stops on final signal's execution date (index 61)
    eq_default, _, _ = bt.run(weekly_w_df, sample_ashare_daily, sample_ashare_universe)
    assert eq_default["date"][-1] == all_dates[61]

    # Full daily MTM coverage from first_exec_idx (11) through end_date (65)
    expected_exec_dates = all_dates[start_idx + 1 : end_idx + 1]
    assert eq_weekly["date"].to_list() == expected_exec_dates
    assert eq_weekly["date"][-1] == end_date
    assert eq_weekly.height == eq_daily.height == len(expected_exec_dates)
    validate_polars_schema(rw_weekly, PORTFOLIO_WEIGHT_SCHEMA)
    assert sorted(rw_weekly["date"].unique().to_list()) == expected_exec_dates

    # Verify exact NAV conservation and non-negative cash
    assert sum_weekly["max_nav_conservation_error"] == pytest.approx(0.0, abs=1e-12)
    nav_err = float((eq_weekly["nav"] - (eq_weekly["cash"] + eq_weekly["holdings_value"])).abs().max())
    assert nav_err < 1e-6
    assert sum_weekly["min_cash"] >= -1e-6

    # Verify 0 trades, 0 turnover, 0 cost, unchanged cash & unchanged shares on every holding day
    rebal_rows = eq_weekly.filter(pl.col("date").is_in(list(weekly_exec_dates)))
    hold_rows = eq_weekly.filter(~pl.col("date").is_in(list(weekly_exec_dates)))
    assert rebal_rows.height == len(weekly_signal_dates) == 11
    assert hold_rows.height == eq_weekly.height - rebal_rows.height == 44

    assert float(hold_rows["buy_notional"].abs().max()) == 0.0
    assert float(hold_rows["sell_notional"].abs().max()) == 0.0
    assert float(hold_rows["turnover"].abs().max()) == 0.0
    assert float(hold_rows["cost_cny"].abs().max()) == 0.0
    assert float(hold_rows["cost_drag"].abs().max()) == 0.0
    assert int(hold_rows["n_blocked_buys"].sum()) == 0
    assert int(hold_rows["n_blocked_sells"].sum()) == 0
    assert int(hold_rows["n_liquidity_clipped"].sum()) == 0

    # Trailing days after final rebalance (indices 62..65) actively mark to market
    trailing_rows = eq_weekly.filter(pl.col("date") > all_dates[61])
    assert trailing_rows.height == 4
    assert float(trailing_rows["port_ret"].abs().sum()) > 0.0
    assert float(trailing_rows["bench_ret"].abs().sum()) > 0.0

    # Verify cash and implied share quantities stay strictly unchanged across every non-rebalance day
    eq_records = eq_weekly.to_dicts()
    px_map = {
        (row["date"], row["code"]): float(row["adj_close"])
        for row in sample_ashare_daily.select(["date", "code", "adj_close"]).to_dicts()
    }
    rw_by_date: dict[dt.date, dict[str, float]] = {}
    for row in rw_weekly.to_dicts():
        rw_by_date.setdefault(row["date"], {})[row["code"]] = float(row["weight"])

    for prev_rec, cur_rec in zip(eq_records[:-1], eq_records[1:], strict=True):
        if cur_rec["date"] not in weekly_exec_dates:
            assert cur_rec["cash"] == pytest.approx(prev_rec["cash"], abs=1e-9)
            prev_w = rw_by_date[prev_rec["date"]]
            cur_w = rw_by_date[cur_rec["date"]]
            for code in set(prev_w.keys()) | set(cur_w.keys()):
                w_p = prev_w.get(code, 0.0)
                w_c = cur_w.get(code, 0.0)
                if w_p > 1e-12 or w_c > 1e-12:
                    px_p = px_map[(prev_rec["date"], code)]
                    px_c = px_map[(cur_rec["date"], code)]
                    sh_p = w_p * prev_rec["nav"] / px_p
                    sh_c = w_c * cur_rec["nav"] / px_c
                    assert sh_c == pytest.approx(sh_p, rel=1e-9, abs=1e-6)

    # Verify execution_audit reports rebalance_days & avg_rebalance_turnover cleanly
    audit = sum_weekly["execution_audit"]
    assert audit["rebalance_days"] == 11
    assert sum_weekly["rebalance_days"] == 11
    assert audit["avg_daily_turnover"] == pytest.approx(sum_weekly["avg_daily_turnover"], abs=1e-12)
    assert audit["avg_rebalance_turnover"] > audit["avg_daily_turnover"] > 0.0
    expected_rebal_to = float(rebal_rows["turnover"].mean())
    assert audit["avg_rebalance_turnover"] == pytest.approx(expected_rebal_to, rel=1e-12)
    assert audit["avg_rebalance_turnover"] == pytest.approx(
        sum_weekly["avg_daily_turnover"] * eq_weekly.height / 11.0, rel=1e-12
    )

    # Weekly rebalancing has strictly lower total cost drag and daily turnover than daily rebalancing
    assert sum_weekly["total_cost_drag"] < sum_daily["total_cost_drag"]
    assert sum_weekly["total_cost_cny"] < sum_daily["total_cost_cny"]
    assert sum_weekly["avg_daily_turnover"] < sum_daily["avg_daily_turnover"]

    # Verify run_cost_sensitivity and run_full_backtest_and_attribution forward end_date cleanly
    sens_weekly = run_cost_sensitivity(
        target_weights_df=weekly_w_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        cost_levels_bps=(10.0, 30.0, 50.0),
        end_date=end_date,
    )
    assert sens_weekly["n_days"].to_list() == [eq_weekly.height] * 3
    assert sens_weekly["final_nav"][0] > sens_weekly["final_nav"][1] > sens_weekly["final_nav"][2]

    full_res = run_full_backtest_and_attribution(
        target_weights_df=weekly_w_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        end_date=end_date,
    )
    assert full_res["equity_df"]["date"][-1] == end_date
    assert full_res["equity_df"].height == eq_weekly.height
    assert full_res["cost_sensitivity_df"]["n_days"].to_list() == [eq_weekly.height] * 3
    assert full_res["backtest_summary"]["execution_audit"]["rebalance_days"] == 11
