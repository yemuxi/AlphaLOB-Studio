"""Shared pytest fixtures for AlphaLOB-Studio unit and acceptance tests."""

from __future__ import annotations

import datetime as dt
import numpy as np
import polars as pl
import pytest

from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_MIN5_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    EVENT_LIMIT_ADD,
    EVENT_LIMIT_CANCEL,
    EVENT_SNAPSHOT_RESET,
    EVENT_TRADE_MARKET,
    LOB_EVENT_DTYPE,
    SIDE_ASK,
    SIDE_BID,
    cast_polars_schema,
)


@pytest.fixture(scope="session")
def sample_ashare_daily() -> pl.DataFrame:
    """Deterministic 20-stock x 160-trading-day synthetic A-share daily panel matching ASHARE_DAILY_SCHEMA."""
    rng = np.random.default_rng(42)
    n_days = 160
    n_stocks = 20
    start_date = dt.date(2022, 1, 4)
    dates: list[dt.date] = []
    cur = start_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    industries = ["Bank", "Tech", "Consumer", "Pharma", "Industrial"]
    rows: list[dict] = []

    for s_idx in range(n_stocks):
        code = f"sh.60{s_idx:04d}" if s_idx < 10 else f"sz.00{s_idx:04d}"
        ind = industries[s_idx % len(industries)]
        is_st = s_idx == 19
        price = float(rng.uniform(8.0, 60.0))
        adj_factor = 1.0
        float_shares = float(rng.uniform(2e8, 2e9))
        for d_idx, d in enumerate(dates):
            pre_close = price
            # Occasional corporate action (causal backward factor jump)
            if d_idx == 80 and s_idx % 4 == 0:
                split_ratio = 1.2
                price = round(price / split_ratio, 2)
                adj_factor *= split_ratio

            ret = float(rng.normal(0.0003, 0.02))
            limit_pct = 0.05 if is_st else 0.10
            ret = float(np.clip(ret, -limit_pct, limit_pct))
            close = round(pre_close * (1.0 + ret), 2)
            open_p = round(pre_close * (1.0 + float(rng.normal(0.0, 0.006))), 2)
            high = round(max(open_p, close) * (1.0 + abs(float(rng.normal(0.0, 0.008)))), 2)
            low = round(min(open_p, close) * (1.0 - abs(float(rng.normal(0.0, 0.008)))), 2)
            low = max(low, 0.01)

            is_susp = (s_idx == 5 and d_idx in (40, 41))
            is_one_up = (s_idx == 3 and d_idx == 60)
            is_one_down = (s_idx == 4 and d_idx == 65)

            if is_one_up:
                up_px = round(pre_close * (1.0 + limit_pct), 2)
                open_p = high = low = close = up_px
            elif is_one_down:
                dn_px = round(pre_close * (1.0 - limit_pct), 2)
                open_p = high = low = close = dn_px

            if is_susp:
                volume = 0.0
                amount = 0.0
                turn = 0.0
                open_p = high = low = close = pre_close
            else:
                turn = float(rng.uniform(0.003, 0.04))
                volume = float_shares * turn
                vwap = float(np.clip(0.5 * (high + low), low, high))
                amount = volume * vwap

            vwap = float(np.clip(amount / volume, low, high)) if volume > 0 else close
            limit_up_px = pre_close * (1.0 + limit_pct)
            limit_dn_px = pre_close * (1.0 - limit_pct)
            is_lu = close >= limit_up_px * (1.0 - 0.002) and not is_susp
            is_ld = close <= limit_dn_px * (1.0 + 0.002) and not is_susp

            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "pre_close": pre_close,
                    "vwap": vwap,
                    "adj_factor": adj_factor,
                    "adj_open": open_p * adj_factor,
                    "adj_high": high * adj_factor,
                    "adj_low": low * adj_factor,
                    "adj_close": close * adj_factor,
                    "adj_vwap": vwap * adj_factor,
                    "volume": volume,
                    "amount": amount,
                    "turn": turn,
                    "float_mktcap": close * float_shares,
                    "pe_ttm": float(rng.uniform(8.0, 45.0)),
                    "pb_mrq": float(rng.uniform(0.7, 6.0)),
                    "industry": ind,
                    "is_st": is_st,
                    "is_suspended": is_susp,
                    "is_limit_up": is_lu,
                    "is_limit_down": is_ld,
                    "is_one_word_up": is_lu and (high == low),
                    "is_one_word_down": is_ld and (high == low),
                    "is_anomaly": False,
                }
            )
            price = close

    df = pl.DataFrame(rows)
    return cast_polars_schema(df, ASHARE_DAILY_SCHEMA)


@pytest.fixture(scope="session")
def sample_ashare_universe(sample_ashare_daily: pl.DataFrame) -> pl.DataFrame:
    """Matching universe fixture for sample_ashare_daily."""
    df = (
        sample_ashare_daily.select(["date", "code", "float_mktcap"])
        .with_columns(
            pl.col("code").str.starts_with("sh.").alias("in_hs300"),
            pl.col("code").str.starts_with("sz.").alias("in_zz500"),
            (pl.col("float_mktcap") / pl.col("float_mktcap").sum().over("date")).alias("bench_weight"),
        )
        .select(["date", "code", "in_hs300", "in_zz500", "bench_weight"])
    )
    return cast_polars_schema(df, ASHARE_UNIVERSE_SCHEMA)


@pytest.fixture(scope="session")
def sample_ashare_min5(sample_ashare_daily: pl.DataFrame) -> pl.DataFrame:
    """Deterministic 5-minute fixture for first 5 stocks x 10 days (48 bars/day)."""
    rng = np.random.default_rng(123)
    codes = sorted(sample_ashare_daily["code"].unique().to_list())[:5]
    dates = sorted(sample_ashare_daily["date"].unique().to_list())[:10]
    rows: list[dict] = []
    for code in codes:
        px = 20.0
        for d in dates:
            # 09:35..11:30 (24 bars) + 13:05..15:00 (24 bars)
            bar_times = []
            t = dt.datetime.combine(d, dt.time(9, 35))
            for _ in range(24):
                bar_times.append(t)
                t += dt.timedelta(minutes=5)
            t = dt.datetime.combine(d, dt.time(13, 5))
            for _ in range(24):
                bar_times.append(t)
                t += dt.timedelta(minutes=5)
            for bt in bar_times:
                o = px
                c = round(o * (1.0 + float(rng.normal(0.0, 0.003))), 3)
                h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.001))))
                l = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.001))))
                v = float(rng.uniform(1e4, 5e5))
                rows.append(
                    {
                        "datetime": bt,
                        "date": d,
                        "code": code,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": v,
                        "amount": v * c,
                        "is_anomaly": False,
                    }
                )
                px = c
    df = pl.DataFrame(rows)
    return cast_polars_schema(df, ASHARE_MIN5_SCHEMA)


@pytest.fixture(scope="session")
def sample_lob_events() -> np.ndarray:
    """Small deterministic L2 event stream adhering to LOB_EVENT_DTYPE."""
    events = np.zeros(12, dtype=LOB_EVENT_DTYPE)
    # Initial snapshot at tick 10000 (bid) and 10001 (ask)
    events[0] = (1_000_000_000, EVENT_SNAPSHOT_RESET, SIDE_BID, 10000, 10.0)
    events[1] = (1_000_000_000, EVENT_LIMIT_ADD, SIDE_BID, 9999, 15.0)
    events[2] = (1_000_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 10001, 10.0)
    events[3] = (1_000_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 10002, 20.0)
    # Subsequent adds, cancels, and market trades
    events[4] = (1_010_000_000, EVENT_LIMIT_ADD, SIDE_BID, 10000, 5.0)
    events[5] = (1_020_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 10000, 8.0)  # seller hits bid 10000
    events[6] = (1_030_000_000, EVENT_LIMIT_CANCEL, SIDE_BID, 10000, 3.0)
    events[7] = (1_040_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 10000, 6.0)
    events[8] = (1_050_000_000, EVENT_TRADE_MARKET, SIDE_BID, 10001, 12.0)  # buyer lifts ask 10001 & spills to 10002
    events[9] = (1_060_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 10001, 8.0)
    events[10] = (1_070_000_000, EVENT_LIMIT_CANCEL, SIDE_ASK, 10002, 5.0)
    events[11] = (1_080_000_000, EVENT_TRADE_MARKET, SIDE_BID, 10001, 4.0)
    return events
