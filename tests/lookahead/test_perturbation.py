"""Reusable future-data perturbation (zero look-ahead bias) test suite.

Enforces AGENTS.md Section 3.4:
- Modifying, randomizing, or truncating any rows strictly after cutoff date `t`
  MUST NOT change ANY output column on rows `<= t` (bit-for-bit identical).
- Provides `assert_panel_factor_no_lookahead(...)` for Wave 2+ factor verification.
- Automatically discovers and tests every factor in `alphalob.factors.registry`
  once Wave 2 lands.
"""

from __future__ import annotations

import datetime as dt
import importlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from alphalob.data.ashare import build_universe
from alphalob.data.clean import clean_ashare_daily, clean_ashare_min5

RAW_ASHARE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "ashare"


# ---------------------------------------------------------------------------
# Generic reusable perturbation helper for Wave 1+ / Wave 2+ factors
# ---------------------------------------------------------------------------


def _perturb_future_panel_rows(
    df: pl.DataFrame,
    cutoff_date: dt.date,
    *,
    seed: int = 2026,
    key_cols: Sequence[str] = ("date", "code"),
) -> pl.DataFrame:
    """Return a clone of `df` with all non-key columns randomized on rows `date > cutoff_date`."""
    if "date" not in df.columns:
        raise ValueError("Input panel must contain a 'date' column.")

    rng = np.random.default_rng(seed)
    key_set = set(key_cols)

    # Split strictly by date so rows <= cutoff_date are untouched bit-for-bit
    past = df.filter(pl.col("date") <= cutoff_date)
    future = df.filter(pl.col("date") > cutoff_date)
    if future.height == 0:
        raise ValueError(
            f"No rows with date > {cutoff_date} to perturb; choose an earlier cutoff_date."
        )

    n = future.height
    updates: list[pl.Series] = []

    # Generate coherent randomized OHLCV first if present so factor formulas stay well-defined
    has_ohlc = all(c in future.columns for c in ("open", "high", "low", "close"))
    if has_ohlc and all(
        future.schema[c] in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)
        for c in ("open", "high", "low", "close")
    ):
        rand_open = rng.uniform(5.0, 250.0, size=n)
        rand_close = rand_open * rng.uniform(0.92, 1.08, size=n)
        rand_high = np.maximum(rand_open, rand_close) * rng.uniform(1.0, 1.04, size=n)
        rand_low = np.minimum(rand_open, rand_close) * rng.uniform(0.96, 1.0, size=n)
        rand_af = rng.uniform(0.5, 8.0, size=n)
        rand_vwap = np.clip(0.5 * (rand_high + rand_low), rand_low, rand_high)
        ohlc_map: dict[str, np.ndarray] = {
            "open": rand_open,
            "high": rand_high,
            "low": rand_low,
            "close": rand_close,
            "pre_close": rand_open * rng.uniform(0.95, 1.05, size=n),
            "vwap": rand_vwap,
            "adj_factor": rand_af,
            "adj_open": rand_open * rand_af,
            "adj_high": rand_high * rand_af,
            "adj_low": rand_low * rand_af,
            "adj_close": rand_close * rand_af,
            "adj_vwap": rand_vwap * rand_af,
        }
    else:
        ohlc_map = {}

    for col, dtype in future.schema.items():
        if col in key_set:
            continue
        if col in ohlc_map:
            updates.append(pl.Series(col, ohlc_map[col]).cast(dtype))
        elif dtype in (pl.Float64, pl.Float32):
            vals = rng.uniform(1.0, 1e6, size=n)
            if col == "turn":
                vals = rng.uniform(0.001, 0.20, size=n)
            elif col == "float_mktcap":
                vals = rng.uniform(1e8, 5e11, size=n)
            updates.append(pl.Series(col, vals).cast(dtype))
        elif dtype in (pl.Int64, pl.Int32, pl.Int16, pl.Int8):
            updates.append(pl.Series(col, rng.integers(1, 1000, size=n)).cast(dtype))
        elif dtype == pl.Boolean:
            updates.append(pl.Series(col, rng.integers(0, 2, size=n).astype(bool)))
        elif dtype in (pl.Utf8, pl.String):
            # Preserve string numeric format when perturbing raw BaoStock columns
            if col in ("open", "high", "low", "close", "preclose", "pre_close"):
                vals = [f"{v:.2f}" for v in rng.uniform(5.0, 200.0, size=n)]
            elif col in ("volume", "amount"):
                vals = [f"{v:.0f}" for v in rng.uniform(1e4, 1e9, size=n)]
            elif col == "turn":
                vals = [f"{v:.4f}" for v in rng.uniform(0.05, 15.0, size=n)]
            elif col in ("peTTM", "pbMRQ", "pctChg"):
                vals = [f"{v:.4f}" for v in rng.uniform(-10.0, 80.0, size=n)]
            elif col in ("tradestatus", "isST"):
                vals = [str(int(v)) for v in rng.integers(0, 2, size=n)]
            else:
                vals = [f"PERT_{i % 7}" for i in range(n)]
            updates.append(pl.Series(col, vals, dtype=dtype))

    future_pert = future.with_columns(updates)
    return pl.concat([past, future_pert], how="vertical")


def assert_panel_factor_no_lookahead(
    compute_fn: Callable[[pl.DataFrame], pl.DataFrame],
    df: pl.DataFrame,
    cutoff_date: dt.date,
    cols: Sequence[str] | None = None,
    *,
    seed: int = 2026,
    key_cols: Sequence[str] = ("date", "code"),
    also_check_truncation: bool = True,
) -> None:
    """Assert that `compute_fn` has strictly zero look-ahead bias at `cutoff_date`.

    Runs `compute_fn` on:
    1. The full input panel `df`,
    2. A panel where ALL non-key columns on `date > cutoff_date` are randomized,
    3. Optionally, a panel truncated strictly to `date <= cutoff_date`.

    Asserts that all columns in `cols` (or all columns when `cols is None`) on rows
    `date <= cutoff_date` are bit-for-bit identical across all runs.
    """
    base_full = compute_fn(df.clone())
    if cols is None:
        check_cols = list(base_full.columns)
    else:
        missing = [c for c in cols if c not in base_full.columns]
        if missing:
            raise KeyError(f"Expected output columns missing from compute_fn result: {missing}")
        check_cols = list(dict.fromkeys([*key_cols, *cols]))

    sort_keys = [c for c in key_cols if c in check_cols]

    base_slice = (
        base_full.filter(pl.col("date") <= cutoff_date)
        .select(check_cols)
        .sort(sort_keys)
    )
    if base_slice.height == 0:
        raise ValueError(f"Output has 0 rows for date <= {cutoff_date}.")

    # 1. Perturbation test: mutate all rows strictly after cutoff_date
    perturbed_df = _perturb_future_panel_rows(
        df, cutoff_date, seed=seed, key_cols=key_cols
    )
    pert_full = compute_fn(perturbed_df)
    pert_slice = (
        pert_full.filter(pl.col("date") <= cutoff_date)
        .select(check_cols)
        .sort(sort_keys)
    )
    assert_frame_equal(
        base_slice,
        pert_slice,
        check_exact=True,
        check_dtypes=True,
        check_column_order=True,
    )

    # 2. Truncation test: drop all rows strictly after cutoff_date
    if also_check_truncation:
        trunc_full = compute_fn(df.filter(pl.col("date") <= cutoff_date))
        trunc_slice = (
            trunc_full.filter(pl.col("date") <= cutoff_date)
            .select(check_cols)
            .sort(sort_keys)
        )
        assert_frame_equal(
            base_slice,
            trunc_slice,
            check_exact=True,
            check_dtypes=True,
            check_column_order=True,
        )


# ---------------------------------------------------------------------------
# Synthetic raw BaoStock fixtures for adversarial perturbation testing
# ---------------------------------------------------------------------------


def _make_multi_stock_raw_daily_and_adj() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create a multi-stock raw BaoStock panel spanning 2019-2021 with splits, ST, suspensions."""
    rng = np.random.default_rng(77)
    codes = ["sh.600000", "sz.000001", "sz.300001", "sh.688001"]
    dates: list[dt.date] = []
    d = dt.date(2020, 7, 1)
    while len(dates) < 60:
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(days=1)

    daily_rows: list[dict[str, str]] = []
    adj_rows: list[dict[str, str]] = []

    for s_idx, code in enumerate(codes):
        px = 12.0 + s_idx * 8.0
        back_factor = 4.5 + s_idx * 1.2
        for d_idx, cur_date in enumerate(dates):
            pre_close = px
            # Corporate action BEFORE cutoff (day 15) and AFTER cutoff (day 45)
            if d_idx in (15, 45):
                split_mult = 1.15 if d_idx == 15 else 1.50
                pre_close = round(px / split_mult, 2)
                back_factor *= split_mult
                adj_rows.append(
                    {
                        "code": code,
                        "dividOperateDate": cur_date.isoformat(),
                        "foreAdjustFactor": f"{back_factor / 10.0:.6f}",
                        "backAdjustFactor": f"{back_factor:.6f}",
                        "adjustFactor": f"{back_factor:.6f}",
                    }
                )

            is_susp = (s_idx == 1 and d_idx in (10, 11, 40)) or (s_idx == 2 and d_idx == 25)
            ret = float(rng.normal(0.001, 0.025))
            ret = float(np.clip(ret, -0.095, 0.095))
            if is_susp:
                o = h = l = c = pre_close
                vol = "0"
                amt = "0.0"
                turn = ""
                ts = "0"
            else:
                c = round(pre_close * (1.0 + ret), 2)
                o = round(pre_close * (1.0 + float(rng.normal(0.0, 0.005))), 2)
                h = round(max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.01)))), 2)
                l = round(min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.01)))), 2)
                l = max(l, 0.01)
                turn_pct = float(rng.uniform(0.2, 6.0))
                shares = 5e8 + s_idx * 1e8
                v_num = shares * (turn_pct / 100.0)
                vol = f"{v_num:.0f}"
                amt = f"{v_num * 0.5 * (h + l):.2f}"
                turn = f"{turn_pct:.6f}"
                ts = "1"

            daily_rows.append(
                {
                    "date": cur_date.isoformat(),
                    "code": code,
                    "open": f"{o:.2f}",
                    "high": f"{h:.2f}",
                    "low": f"{l:.2f}",
                    "close": f"{c:.2f}",
                    "preclose": f"{pre_close:.2f}",
                    "volume": vol,
                    "amount": amt,
                    "adjustflag": "3",
                    "turn": turn,
                    "tradestatus": ts,
                    "pctChg": f"{(c / pre_close - 1.0) * 100.0:.4f}",
                    "peTTM": f"{float(rng.uniform(5.0, 50.0)):.4f}",
                    "pbMRQ": f"{float(rng.uniform(0.8, 8.0)):.4f}",
                    "isST": "1" if (s_idx == 1 and d_idx >= 35) else "0",
                }
            )
            px = c

    return pl.DataFrame(daily_rows), pl.DataFrame(adj_rows)


# ---------------------------------------------------------------------------
# 1. Perturbation tests for `clean_ashare_daily`
# ---------------------------------------------------------------------------


class TestCleanAshareDailyNoLookahead:
    def test_clean_ashare_daily_future_mutation_and_backadjust_perturbation(self) -> None:
        raw_daily, raw_adj = _make_multi_stock_raw_daily_and_adj()
        all_dates = sorted(
            dt.date.fromisoformat(s) for s in raw_daily["date"].unique().to_list()
        )
        cutoff = all_dates[29]  # midpoint (contains pre-cutoff ex-div & post-cutoff ex-div)
        cutoff_str = cutoff.isoformat()

        ind_df = pl.DataFrame(
            {
                "updateDate": ["2020-01-01"] * 4,
                "code": ["sh.600000", "sz.000001", "sz.300001", "sh.688001"],
                "industry": ["Bank", "Bank", "Tech", "Semi"],
            }
        )

        base_df, _ = clean_ashare_daily(raw_daily, raw_adj=raw_adj, industry_df=ind_df)
        base_le = base_df.filter(pl.col("date") <= cutoff).sort(["date", "code"])
        assert base_le.height > 0

        # Mutate ALL rows strictly after cutoff in raw_daily (prices, volume, amount, turn, etc.)
        rng = np.random.default_rng(999)
        past_raw = raw_daily.filter(pl.col("date") <= cutoff_str)
        future_raw = raw_daily.filter(pl.col("date") > cutoff_str)
        n = future_raw.height
        assert n > 0

        rand_open = rng.uniform(1.0, 500.0, size=n)
        rand_close = rand_open * rng.uniform(0.80, 1.25, size=n)
        rand_high = np.maximum(rand_open, rand_close) * rng.uniform(1.0, 1.05, size=n)
        rand_low = np.minimum(rand_open, rand_close) * rng.uniform(0.95, 1.0, size=n)
        future_mut = future_raw.with_columns(
            pl.Series("open", [f"{v:.2f}" for v in rand_open]),
            pl.Series("high", [f"{v:.2f}" for v in rand_high]),
            pl.Series("low", [f"{v:.2f}" for v in rand_low]),
            pl.Series("close", [f"{v:.2f}" for v in rand_close]),
            pl.Series("preclose", [f"{v:.2f}" for v in rng.uniform(1.0, 500.0, size=n)]),
            pl.Series("volume", [f"{v:.0f}" for v in rng.uniform(0.0, 5e9, size=n)]),
            pl.Series("amount", [f"{v:.2f}" for v in rng.uniform(0.0, 5e11, size=n)]),
            pl.Series("turn", [f"{v:.4f}" for v in rng.uniform(0.01, 40.0, size=n)]),
            pl.Series("tradestatus", [str(int(v)) for v in rng.integers(0, 2, size=n)]),
            pl.Series("peTTM", [f"{v:.4f}" for v in rng.uniform(-50.0, 300.0, size=n)]),
            pl.Series("pbMRQ", [f"{v:.4f}" for v in rng.uniform(0.1, 30.0, size=n)]),
            pl.Series("isST", [str(int(v)) for v in rng.integers(0, 2, size=n)]),
        )
        raw_daily_mut = pl.concat([past_raw, future_mut], how="vertical")

        # Mutate ALL backAdjustFactor / adjustFactor / foreAdjustFactor strictly after cutoff
        # AND inject extra future corporate actions after cutoff
        past_adj = raw_adj.filter(pl.col("dividOperateDate") <= cutoff_str)
        future_adj = raw_adj.filter(pl.col("dividOperateDate") > cutoff_str)
        m = future_adj.height
        assert m > 0
        future_adj_mut = future_adj.with_columns(
            pl.Series("foreAdjustFactor", [f"{v:.6f}" for v in rng.uniform(0.01, 5.0, size=m)]),
            pl.Series("backAdjustFactor", [f"{v:.6f}" for v in rng.uniform(50.0, 999.0, size=m)]),
            pl.Series("adjustFactor", [f"{v:.6f}" for v in rng.uniform(50.0, 999.0, size=m)]),
        )
        extra_future_adj = pl.DataFrame(
            {
                "code": ["sh.600000", "sz.300001"],
                "dividOperateDate": [all_dates[40].isoformat(), all_dates[55].isoformat()],
                "foreAdjustFactor": ["0.001000", "0.002000"],
                "backAdjustFactor": ["1234.567890", "9876.543210"],
                "adjustFactor": ["1234.567890", "9876.543210"],
            }
        )
        raw_adj_mut = pl.concat([past_adj, future_adj_mut, extra_future_adj], how="vertical")

        mut_df, _ = clean_ashare_daily(raw_daily_mut, raw_adj=raw_adj_mut, industry_df=ind_df)
        mut_le = mut_df.filter(pl.col("date") <= cutoff).sort(["date", "code"])

        # Bit-for-bit exact equality across EVERY column on rows <= cutoff
        assert_frame_equal(base_le, mut_le, check_exact=True, check_dtypes=True)

        # Also check strict truncation (dropping all rows > cutoff in both daily & adj)
        trunc_df, _ = clean_ashare_daily(past_raw, raw_adj=past_adj, industry_df=ind_df)
        trunc_le = trunc_df.sort(["date", "code"])
        assert_frame_equal(base_le, trunc_le, check_exact=True, check_dtypes=True)

    def test_clean_ashare_daily_real_training_data_perturbation(self) -> None:
        """Perturbation test on real BaoStock training-period parquets (<= 2022-12-31 ONLY)."""
        daily_dir = RAW_ASHARE_DIR / "daily"
        if not daily_dir.exists():
            pytest.skip("Real BaoStock raw daily directory not present.")
        files = sorted(daily_dir.glob("*.parquet"))[:4]
        if not files:
            pytest.skip("No raw BaoStock daily parquets present.")

        # STRICTLY training period <= 2022-12-31 (never read 2024+ test period!)
        train_end = "2022-12-31"
        cutoff = dt.date(2019, 12, 31)
        cutoff_str = cutoff.isoformat()

        raw_daily = pl.concat(
            [pl.scan_parquet(p).filter(pl.col("date") <= train_end).collect() for p in files],
            how="vertical_relaxed",
        )
        adj_frames = []
        for p in files:
            ap = RAW_ASHARE_DIR / "adjust" / p.name
            if ap.exists():
                af = pl.scan_parquet(ap).filter(pl.col("dividOperateDate") <= train_end).collect()
                if af.height > 0:
                    adj_frames.append(af)
        raw_adj = pl.concat(adj_frames, how="vertical_relaxed") if adj_frames else None

        base_df, _ = clean_ashare_daily(raw_daily, raw_adj=raw_adj)
        base_le = base_df.filter(pl.col("date") <= cutoff).sort(["date", "code"])

        # Mutate 2020-2022 rows + backAdjustFactor
        past_daily = raw_daily.filter(pl.col("date") <= cutoff_str)
        future_daily = raw_daily.filter(pl.col("date") > cutoff_str)
        assert past_daily.height > 0 and future_daily.height > 0

        rng = np.random.default_rng(2025)
        n = future_daily.height
        future_daily_mut = future_daily.with_columns(
            pl.Series("open", [f"{v:.2f}" for v in rng.uniform(5.0, 300.0, size=n)]),
            pl.Series("high", [f"{v:.2f}" for v in rng.uniform(5.0, 300.0, size=n)]),
            pl.Series("low", [f"{v:.2f}" for v in rng.uniform(5.0, 300.0, size=n)]),
            pl.Series("close", [f"{v:.2f}" for v in rng.uniform(5.0, 300.0, size=n)]),
            pl.Series("volume", [f"{v:.0f}" for v in rng.uniform(1e5, 1e9, size=n)]),
            pl.Series("amount", [f"{v:.2f}" for v in rng.uniform(1e6, 1e11, size=n)]),
            pl.Series("turn", [f"{v:.4f}" for v in rng.uniform(0.1, 25.0, size=n)]),
        )
        raw_daily_mut = pl.concat([past_daily, future_daily_mut], how="vertical")

        raw_adj_mut = None
        if raw_adj is not None:
            past_adj = raw_adj.filter(pl.col("dividOperateDate") <= cutoff_str)
            future_adj = raw_adj.filter(pl.col("dividOperateDate") > cutoff_str)
            if future_adj.height > 0:
                m = future_adj.height
                future_adj_mut = future_adj.with_columns(
                    pl.Series(
                        "backAdjustFactor",
                        [f"{v:.6f}" for v in rng.uniform(100.0, 5000.0, size=m)],
                    ),
                    pl.Series(
                        "adjustFactor",
                        [f"{v:.6f}" for v in rng.uniform(100.0, 5000.0, size=m)],
                    ),
                )
                raw_adj_mut = pl.concat([past_adj, future_adj_mut], how="vertical")
            else:
                raw_adj_mut = past_adj

        mut_df, _ = clean_ashare_daily(raw_daily_mut, raw_adj=raw_adj_mut)
        mut_le = mut_df.filter(pl.col("date") <= cutoff).sort(["date", "code"])
        assert_frame_equal(base_le, mut_le, check_exact=True, check_dtypes=True)


# ---------------------------------------------------------------------------
# 2. Perturbation tests for `build_universe` and `clean_ashare_min5`
# ---------------------------------------------------------------------------


class TestBuildUniverseAndMin5NoLookahead:
    def test_build_universe_future_constituent_snapshot_perturbation(self) -> None:
        cutoff = dt.date(2020, 6, 30)
        dates = [
            dt.date(2019, 12, 20),  # before first snapshot
            dt.date(2020, 1, 15),   # on snapshot 1
            dt.date(2020, 4, 10),   # after snapshot 1, before cutoff
            dt.date(2020, 6, 30),   # exactly cutoff
            dt.date(2020, 7, 15),   # after cutoff (snapshot 2)
            dt.date(2020, 10, 15),  # after cutoff
        ]
        codes = ["sh.600000", "sh.600001", "sz.000001", "sz.300001"]
        daily_rows = [
            {"date": d, "code": c, "float_mktcap": float((i + 1) * 1e9 + (j + 1) * 1e8)}
            for i, d in enumerate(dates)
            for j, c in enumerate(codes)
        ]
        daily_df = pl.DataFrame(daily_rows)

        const_base = pl.DataFrame(
            {
                "query_date": [
                    "2020-01-15",
                    "2020-01-15",
                    "2020-07-15",
                    "2020-07-15",
                ],
                "code": ["sh.600000", "sz.000001", "sh.600001", "sz.300001"],
                "index_name": ["hs300", "zz500", "hs300", "zz500"],
            }
        )

        univ_base = build_universe(const_base, daily_df)
        base_le = univ_base.filter(pl.col("date") <= cutoff).sort(["date", "code"])

        # Mutate & add completely different future constituent snapshots (> cutoff)
        # AND mutate future daily float_mktcap (> cutoff)
        const_mut = pl.DataFrame(
            {
                "query_date": [
                    "2020-01-15",
                    "2020-01-15",
                    "2020-07-01",  # newly added snapshot right after cutoff!
                    "2020-07-01",
                    "2020-07-15",  # completely flipped memberships
                    "2020-09-01",  # another future snapshot
                ],
                "code": [
                    "sh.600000",
                    "sz.000001",
                    "sz.300001",
                    "sh.600001",
                    "sh.600000",
                    "sz.000001",
                ],
                "index_name": ["hs300", "zz500", "hs300", "zz500", "zz500", "hs300"],
            }
        )
        daily_mut = daily_df.with_columns(
            pl.when(pl.col("date") > cutoff)
            .then(pl.col("float_mktcap") * 99.0)
            .otherwise(pl.col("float_mktcap"))
            .alias("float_mktcap")
        )

        univ_mut = build_universe(const_mut, daily_mut)
        mut_le = univ_mut.filter(pl.col("date") <= cutoff).sort(["date", "code"])

        # Bit-for-bit identical in_hs300, in_zz500, bench_weight for dates <= cutoff
        assert_frame_equal(base_le, mut_le, check_exact=True, check_dtypes=True)

        # Also check strict truncation (no future snapshots, no future daily rows)
        const_trunc = const_base.filter(pl.col("query_date") <= cutoff.isoformat())
        daily_trunc = daily_df.filter(pl.col("date") <= cutoff)
        univ_trunc = build_universe(const_trunc, daily_trunc).sort(["date", "code"])
        assert_frame_equal(base_le, univ_trunc, check_exact=True, check_dtypes=True)

    def test_clean_ashare_min5_future_perturbation(self) -> None:
        raw_min5 = pl.DataFrame(
            {
                "date": [
                    "2022-01-04",
                    "2022-01-04",
                    "2022-01-04",
                    "2022-01-05",
                    "2022-01-05",
                ],
                "time": [
                    "20220104093500000",
                    "20220104094000000",
                    "20220104094500000",
                    "20220105093500000",
                    "20220105094000000",
                ],
                "code": ["sh.600000"] * 5,
                "open": ["10.0", "10.1", "10.2", "10.3", "10.4"],
                "high": ["10.2", "10.3", "10.4", "10.5", "10.6"],
                "low": ["9.9", "10.0", "10.1", "10.2", "10.3"],
                "close": ["10.1", "10.2", "10.3", "10.4", "10.5"],
                "volume": ["1000", "1200", "1300", "1400", "1500"],
                "amount": ["10100", "12240", "13390", "14560", "15750"],
            }
        )
        cutoff = dt.date(2022, 1, 4)
        base_out, _ = clean_ashare_min5(raw_min5)
        base_le = base_out.filter(pl.col("date") <= cutoff).sort(["datetime", "code"])

        raw_mut = raw_min5.with_columns(
            pl.when(pl.col("date") > "2022-01-04")
            .then(pl.lit("999.99"))
            .otherwise(pl.col("close"))
            .alias("close"),
            pl.when(pl.col("date") > "2022-01-04")
            .then(pl.lit("0.0"))
            .otherwise(pl.col("low"))
            .alias("low"),
        )
        mut_out, _ = clean_ashare_min5(raw_mut)
        mut_le = mut_out.filter(pl.col("date") <= cutoff).sort(["datetime", "code"])
        assert_frame_equal(base_le, mut_le, check_exact=True, check_dtypes=True)


# ---------------------------------------------------------------------------
# 3. Self-verification of `assert_panel_factor_no_lookahead` helper
# ---------------------------------------------------------------------------


class TestPerturbationHelperSelfCheck:
    def test_helper_passes_on_strictly_causal_factor(
        self, sample_ashare_daily: pl.DataFrame
    ) -> None:
        dates = sorted(sample_ashare_daily["date"].unique().to_list())
        cutoff = dates[len(dates) // 2]

        def causal_factor(df: pl.DataFrame) -> pl.DataFrame:
            return (
                df.sort(["code", "date"])
                .with_columns(
                    (
                        pl.col("adj_close") / pl.col("adj_close").shift(5).over("code") - 1.0
                    ).alias("ret_5d")
                )
                .with_columns(
                    (
                        (pl.col("ret_5d") - pl.col("ret_5d").mean().over("date"))
                        / pl.col("ret_5d").std().over("date")
                    ).alias("cs_zscore_ret_5d")
                )
            )

        assert_panel_factor_no_lookahead(
            causal_factor,
            sample_ashare_daily,
            cutoff_date=cutoff,
            cols=["ret_5d", "cs_zscore_ret_5d"],
        )

    def test_helper_catches_forward_shift_leakage(
        self, sample_ashare_daily: pl.DataFrame
    ) -> None:
        dates = sorted(sample_ashare_daily["date"].unique().to_list())
        cutoff = dates[len(dates) // 2]

        def leaky_shift_factor(df: pl.DataFrame) -> pl.DataFrame:
            return df.sort(["code", "date"]).with_columns(
                (pl.col("adj_close").shift(-1).over("code") / pl.col("adj_close") - 1.0).alias(
                    "leaky_fwd_ret"
                )
            )

        with pytest.raises(AssertionError):
            assert_panel_factor_no_lookahead(
                leaky_shift_factor,
                sample_ashare_daily,
                cutoff_date=cutoff,
                cols=["leaky_fwd_ret"],
            )

    def test_helper_catches_global_full_sample_normalization_leakage(
        self, sample_ashare_daily: pl.DataFrame
    ) -> None:
        dates = sorted(sample_ashare_daily["date"].unique().to_list())
        cutoff = dates[len(dates) // 2]

        def leaky_global_norm(df: pl.DataFrame) -> pl.DataFrame:
            # Classic subtle leak: standardizing across entire time series instead of per-date
            return df.with_columns(
                (
                    (pl.col("adj_close") - pl.col("adj_close").mean().over("code"))
                    / pl.col("adj_close").std().over("code")
                ).alias("leaky_global_z")
            )

        with pytest.raises(AssertionError):
            assert_panel_factor_no_lookahead(
                leaky_global_norm,
                sample_ashare_daily,
                cutoff_date=cutoff,
                cols=["leaky_global_z"],
            )


# ---------------------------------------------------------------------------
# 4. Automatic Wave 2+ hook for `alphalob.factors.registry`
# ---------------------------------------------------------------------------


def _discover_registered_factors() -> list[tuple[str, Callable[[pl.DataFrame], pl.DataFrame]]]:
    """Discover registered factor callables from `alphalob.factors.registry` if implemented."""
    try:
        reg_mod = importlib.import_module("alphalob.factors.registry")
    except ModuleNotFoundError:
        return []

    discovered: list[tuple[str, Callable[[pl.DataFrame], pl.DataFrame]]] = []

    def _wrap_factor_obj(name: str, obj: Any) -> Callable[[pl.DataFrame], pl.DataFrame]:
        if hasattr(obj, "compute") and callable(obj.compute):
            fn = obj.compute
        elif callable(obj):
            fn = obj
        else:
            raise TypeError(f"Registered factor '{name}' is neither callable nor has .compute()")

        def _runner(df: pl.DataFrame) -> pl.DataFrame:
            res = fn(df)
            if isinstance(res, pl.Series):
                return df.select(["date", "code"]).with_columns(res.alias(name))
            if isinstance(res, pl.Expr):
                return df.sort(["code", "date"]).with_columns(res.alias(name))
            return res

        return _runner

    # Support common registry APIs cleanly
    if hasattr(reg_mod, "list_factors") and hasattr(reg_mod, "get_factor"):
        for name in reg_mod.list_factors():
            discovered.append((str(name), _wrap_factor_obj(str(name), reg_mod.get_factor(name))))
    elif hasattr(reg_mod, "FACTOR_REGISTRY") and isinstance(reg_mod.FACTOR_REGISTRY, dict):
        for name, obj in reg_mod.FACTOR_REGISTRY.items():
            discovered.append((str(name), _wrap_factor_obj(str(name), obj)))
    elif hasattr(reg_mod, "REGISTRY") and isinstance(reg_mod.REGISTRY, dict):
        for name, obj in reg_mod.REGISTRY.items():
            discovered.append((str(name), _wrap_factor_obj(str(name), obj)))

    return discovered


def test_all_registered_factors_zero_lookahead(sample_ashare_daily: pl.DataFrame) -> None:
    """Automatic anti-lookahead gate for EVERY factor registered in `alphalob.factors.registry`.

    Gracefully skips during Wave 1 when `alphalob.factors.registry` does not exist yet;
    once Wave 2 lands, automatically enforces strict perturbation invariance on every factor.
    """
    try:
        importlib.import_module("alphalob.factors.registry")
    except ModuleNotFoundError:
        pytest.skip("Wave 2 alphalob.factors.registry not implemented yet.")

    factors = _discover_registered_factors()
    assert factors, "alphalob.factors.registry exists but exposes zero registered factors!"

    dates = sorted(sample_ashare_daily["date"].unique().to_list())
    cutoff = dates[len(dates) // 2]

    for name, compute_fn in factors:
        out_probe = compute_fn(sample_ashare_daily.clone())
        # Identify newly computed factor column(s)
        input_cols = set(sample_ashare_daily.columns)
        new_cols = [c for c in out_probe.columns if c not in input_cols]
        target_cols = new_cols if new_cols else ([name] if name in out_probe.columns else None)
        assert_panel_factor_no_lookahead(
            compute_fn,
            sample_ashare_daily,
            cutoff_date=cutoff,
            cols=target_cols,
        )
