"""Independent black-box & edge-case acceptance tests for Wave 1 (W1-M1 A-share Data).

Written independently of Builder unit tests to verify:
1. Board-aware price limits (ChiNext pre/post 2020-08-24, STAR, ST, Main board,
   tolerance boundaries, one-word vs non-one-word, suspended suppression).
2. Strictly causal `float_mktcap` (forward-fill only, never backward-fill, multi-stock isolation).
3. 5-min anomaly detection (>20% intraday jumps, bad OHLC, NO false positives across overnight gaps).
4. Real BaoStock training-period (<= 2022-12-31 ONLY) end-to-end integration via `process_ashare_dataset`.
5. Test-period lock in `load_ashare_split` (PermissionError on test without allow_test=True,
   strict date isolation for train/val/test).
6. `compare_close_series` boundary accuracy at 0.001 tolerance, mismatched dates, pass_ratio thresholds.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest

from alphalob.config import load_yaml
from alphalob.data.ashare import (
    build_universe,
    compare_close_series,
    load_ashare_split,
    process_ashare_dataset,
)
from alphalob.data.clean import (
    clean_ashare_daily,
    clean_ashare_min5,
    compute_float_mktcap,
    detect_limit_up_down,
    detect_min5_anomalies,
)
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_MIN5_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    validate_polars_schema,
)

RAW_ASHARE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "ashare"


# ---------------------------------------------------------------------------
# 1. Board-aware price limits & one-word detection
# ---------------------------------------------------------------------------


class TestBoardAwarePriceLimitsAcceptance:
    def test_chinext_reform_date_boundary_and_star_st_main_limits(self) -> None:
        rows = [
            # ChiNext BEFORE 2020-08-24 -> 10% limit
            ("2020-08-21", "sz.300001", 10.0, 10.5, 11.0, 10.2, 11.0, False, False),   # +10% -> UP
            ("2020-08-21", "sz.300001", 10.0, 9.5, 9.8, 9.0, 9.0, False, False),       # -10% -> DOWN
            ("2020-08-21", "sz.300001", 10.0, 10.5, 10.9, 10.1, 10.9, False, False),   # +9%  -> NONE
            # ChiNext ON 2020-08-24 -> 20% limit
            ("2020-08-24", "sz.300001", 10.0, 10.5, 11.0, 10.2, 11.0, False, False),   # +10% -> NONE
            ("2020-08-24", "sz.300001", 10.0, 9.5, 9.8, 9.0, 9.0, False, False),       # -10% -> NONE
            ("2020-08-24", "sz.300001", 10.0, 11.5, 12.0, 11.1, 12.0, False, False),   # +20% -> UP
            ("2020-08-24", "sz.300001", 10.0, 8.5, 8.8, 8.0, 8.0, False, False),       # -20% -> DOWN
            # ChiNext AFTER 2020-08-24 (sz.301* prefix too) -> 20% limit
            ("2021-06-15", "sz.301001", 10.0, 12.0, 12.0, 12.0, 12.0, False, False),   # +20% one-word UP
            # STAR sh.688001 (both pre and post 2020-08-24) -> 20% limit
            ("2020-01-10", "sh.688001", 10.0, 10.8, 11.5, 10.5, 11.5, False, False),   # +15% -> NONE
            ("2020-01-10", "sh.688001", 10.0, 11.0, 12.0, 10.9, 12.0, False, False),   # +20% -> UP
            ("2020-09-01", "sh.688001", 10.0, 8.0, 8.0, 8.0, 8.0, False, False),       # -20% one-word DOWN
            # ST stock -> 5% limit
            ("2020-09-01", "sh.600123", 10.0, 10.5, 10.5, 10.5, 10.5, True, False),    # +5% one-word UP
            ("2020-09-01", "sh.600123", 10.0, 9.6, 9.7, 9.5, 9.5, True, False),        # -5% non-one-word DOWN
            ("2020-09-01", "sh.600123", 10.0, 10.2, 10.4, 10.1, 10.4, True, False),    # +4% -> NONE
            # Main board -> 10% limit
            ("2020-09-01", "sh.600000", 10.0, 11.0, 11.0, 11.0, 11.0, False, False),   # +10% one-word UP
            ("2020-09-01", "sz.000001", 10.0, 10.2, 11.0, 10.1, 11.0, False, False),   # +10% non-one-word UP
            ("2020-09-01", "sz.000001", 10.0, 9.5, 9.6, 9.0, 9.0, False, False),       # -10% non-one-word DOWN
            ("2020-09-01", "sz.000001", 10.0, 9.0, 9.0, 9.0, 9.0, False, False),       # -10% one-word DOWN
            # Flat bar at 0% -> NOT limit up/down or one-word
            ("2020-09-01", "sh.600000", 10.0, 10.0, 10.0, 10.0, 10.0, False, False),
            # Suspended day with +25% jump and flat bar -> MUST NOT trigger any limit flag!
            ("2020-09-01", "sh.600000", 10.0, 12.5, 12.5, 12.5, 12.5, False, True),
            # Suspended day with -25% drop and flat bar -> MUST NOT trigger any limit flag!
            ("2020-09-01", "sh.600000", 10.0, 7.5, 7.5, 7.5, 7.5, False, True),
        ]
        df = pl.DataFrame(
            {
                "date": [dt.date.fromisoformat(r[0]) for r in rows],
                "code": [r[1] for r in rows],
                "pre_close": [r[2] for r in rows],
                "open": [r[3] for r in rows],
                "high": [r[4] for r in rows],
                "low": [r[5] for r in rows],
                "close": [r[6] for r in rows],
                "is_st": [r[7] for r in rows],
                "is_suspended": [r[8] for r in rows],
            }
        )
        out = detect_limit_up_down(df)

        assert out["is_limit_up"].to_list() == [
            True, False, False,
            False, False, True, False,
            True,
            False, True, False,
            True, False, False,
            True, True, False, False,
            False, False, False,
        ]
        assert out["is_limit_down"].to_list() == [
            False, True, False,
            False, False, False, True,
            False,
            False, False, True,
            False, True, False,
            False, False, True, True,
            False, False, False,
        ]
        assert out["is_one_word_up"].to_list() == [
            False, False, False,
            False, False, False, False,
            True,
            False, False, False,
            True, False, False,
            True, False, False, False,
            False, False, False,
        ]
        assert out["is_one_word_down"].to_list() == [
            False, False, False,
            False, False, False, False,
            False,
            False, False, True,
            False, False, False,
            False, False, False, True,
            False, False, False,
        ]

    def test_limit_tolerance_boundaries_and_missing_pre_close(self) -> None:
        # Default limit_tolerance = 0.002 from configs/data.yaml
        df = pl.DataFrame(
            {
                "date": [dt.date(2021, 5, 10)] * 8,
                "code": [
                    "sh.600000",  # main +9.81% -> True
                    "sh.600000",  # main +9.79% -> False
                    "sh.600000",  # main -9.81% -> True
                    "sh.600000",  # main -9.79% -> False
                    "sh.688001",  # STAR +19.81% -> True
                    "sh.688001",  # STAR +19.79% -> False
                    "sh.600123",  # ST +4.81% -> True
                    "sh.600000",  # null pre_close -> False
                ],
                "pre_close": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, None],
                "open": [105.0, 105.0, 95.0, 95.0, 115.0, 115.0, 102.0, 110.0],
                "high": [109.81, 109.79, 95.0, 95.0, 119.81, 119.79, 104.81, 110.0],
                "low": [105.0, 105.0, 90.19, 90.21, 115.0, 115.0, 102.0, 110.0],
                "close": [109.81, 109.79, 90.19, 90.21, 119.81, 119.79, 104.81, 110.0],
                "is_st": [False, False, False, False, False, False, True, False],
                "is_suspended": [False] * 8,
            }
        )
        out = detect_limit_up_down(df)
        assert out["is_limit_up"].to_list() == [True, False, False, False, True, False, True, False]
        assert out["is_limit_down"].to_list() == [False, False, True, False, False, False, False, False]

        # Custom tolerance overrides default
        tight = detect_limit_up_down(df, cleaning_cfg={"limit_tolerance": 0.001})
        assert tight["is_limit_up"].to_list() == [False] * 8
        assert tight["is_limit_down"].to_list() == [False] * 8


# ---------------------------------------------------------------------------
# 2. Causal `float_mktcap` (forward-fill only, NEVER backward-fill)
# ---------------------------------------------------------------------------


class TestCausalFloatMktcapAcceptance:
    def test_suspended_days_forward_fill_only_never_backward_fill(self) -> None:
        df = pl.DataFrame(
            {
                "date": [
                    "2021-01-04",  # Day 0: stock A suspended from start -> MUST remain None!
                    "2021-01-05",  # Day 1: stock A trades -> float_shares = 1e6 / 0.02 = 5e7
                    "2021-01-06",  # Day 2: stock A suspended (vol=0, turn=0) -> ffill 5e7
                    "2021-01-07",  # Day 3: stock A still suspended -> ffill 5e7
                    "2021-01-08",  # Day 4: stock A share unlock -> float_shares = 4e6 / 0.02 = 2e8
                    # Second stock B to verify cross-stock isolation
                    "2021-01-04",  # Day 0: stock B suspended from start -> MUST remain None!
                    "2021-01-05",  # Day 1: stock B trades -> float_shares = 3e6 / 0.01 = 3e8
                ],
                "code": [
                    "sh.600000",
                    "sh.600000",
                    "sh.600000",
                    "sh.600000",
                    "sh.600000",
                    "sz.000001",
                    "sz.000001",
                ],
                "close": ["10.0", "10.0", "11.0", "12.0", "15.0", "20.0", "20.0"],
                "volume": ["0", "1000000", "0", "0", "4000000", "0", "3000000"],
                "turn": ["0", "2.0", "0", "", "2.0", "", "1.0"],
            }
        )
        out = compute_float_mktcap(df).sort(["code", "date"])

        a = out.filter(pl.col("code") == "sh.600000")["float_mktcap"].to_list()
        # Day 0 MUST be None (no backward fill from Day 1!)
        assert a[0] is None
        # Day 1: 10.0 * 5e7 = 5e8
        assert a[1] == pytest.approx(5e8, rel=1e-12)
        # Days 2 & 3 (suspended): MUST use Day 1's 5e7 (NOT Day 4's 2e8!)
        assert a[2] == pytest.approx(11.0 * 5e7, rel=1e-12)
        assert a[3] == pytest.approx(12.0 * 5e7, rel=1e-12)
        # Day 4: 15.0 * 2e8 = 3e9
        assert a[4] == pytest.approx(3e9, rel=1e-12)

        # Stock B Day 0 MUST NOT inherit Stock A's float_shares!
        b = out.filter(pl.col("code") == "sz.000001")["float_mktcap"].to_list()
        assert b[0] is None
        assert b[1] == pytest.approx(20.0 * 3e8, rel=1e-12)


# ---------------------------------------------------------------------------
# 3. 5-min anomaly detection
# ---------------------------------------------------------------------------


class TestMin5AnomalyAcceptance:
    def test_intraday_jumps_bad_ohlc_and_overnight_gap_not_flagged(self) -> None:
        raw_min5 = pl.DataFrame(
            {
                "date": [
                    "2022-03-01",
                    "2022-03-01",
                    "2022-03-01",
                    "2022-03-01",
                    "2022-03-01",
                    "2022-03-01",
                    "2022-03-01",
                    # Next day: +45% overnight gap -> MUST NOT be flagged!
                    "2022-03-02",
                    "2022-03-02",
                    # Different stock on same date with 5x higher price -> MUST NOT be flagged!
                    "2022-03-01",
                ],
                "time": [
                    "20220301093500000",  # Normal bar 0 (close 10.0)
                    "20220301094000000",  # +19% move (11.9) -> OK (<= 20%)
                    "20220301094500000",  # +25% move (14.875) -> ANOMALY (> 20%)
                    "20220301095000000",  # -25% drop (11.15) -> ANOMALY (> 20%)
                    "20220301095500000",  # high < low -> ANOMALY
                    "20220301100000000",  # non-positive open -> ANOMALY
                    "20220301150000000",  # normal closing bar (close 10.0)
                    "20220302093500000",  # overnight +45% gap (close 14.5) -> OK!
                    "20220302094000000",  # normal follow-up bar (close 14.6) -> OK!
                    "20220301093500000",  # different stock sz.000001 (close 50.0) -> OK!
                ],
                "code": ["sh.600000"] * 9 + ["sz.000001"],
                "open": ["10.0", "10.0", "12.0", "14.8", "11.1", "-1.0", "10.0", "14.4", "14.5", "50.0"],
                "high": ["10.1", "12.0", "15.0", "14.9", "10.9", "11.2", "10.1", "14.6", "14.7", "50.5"],
                "low": ["9.9", "10.0", "11.9", "11.1", "11.2", "10.9", "9.9", "14.3", "14.4", "49.5"],
                "close": ["10.0", "11.9", "14.875", "11.15", "11.0", "11.0", "10.0", "14.5", "14.6", "50.0"],
                "volume": ["1000"] * 10,
                "amount": ["10000"] * 10,
            }
        )
        # Shuffle input rows to verify sorting invariance
        shuffled = raw_min5.reverse()
        cleaned, stats = clean_ashare_min5(shuffled)
        validate_polars_schema(cleaned, ASHARE_MIN5_SCHEMA)

        s1 = cleaned.filter(pl.col("code") == "sh.600000").sort("datetime")
        assert s1["is_anomaly"].to_list() == [
            False,  # 09:35 normal
            False,  # 09:40 +19% <= 20%
            True,   # 09:45 +25% > 20%
            True,   # 09:50 -25% > 20%
            True,   # 09:55 high < low
            True,   # 10:00 open <= 0
            False,  # 15:00 -9.09% normal
            False,  # next day 09:35 +45% overnight gap -> NOT anomaly!
            False,  # next day 09:40 normal
        ]
        s2 = cleaned.filter(pl.col("code") == "sz.000001")
        assert s2["is_anomaly"].to_list() == [False]
        assert stats["anomaly_count"] == 4

    def test_detect_min5_anomalies_flags_nan_and_zero_prices(self) -> None:
        df = pl.DataFrame(
            {
                "datetime": [
                    dt.datetime(2022, 3, 1, 9, 35),
                    dt.datetime(2022, 3, 1, 9, 40),
                    dt.datetime(2022, 3, 1, 9, 45),
                ],
                "date": [dt.date(2022, 3, 1)] * 3,
                "code": ["sh.600000"] * 3,
                "open": [10.0, float("nan"), 10.0],
                "high": [10.1, 10.1, 10.1],
                "low": [9.9, 9.9, 0.0],
                "close": [10.0, 10.0, 10.0],
            }
        )
        out = detect_min5_anomalies(df)
        assert out["is_anomaly"].to_list() == [False, True, True]


# ---------------------------------------------------------------------------
# 4. Real BaoStock training-period (<= 2022-12-31 ONLY) integration test
# ---------------------------------------------------------------------------


class TestRealBaoStockTrainingIntegration:
    def test_process_ashare_dataset_on_real_training_parquets(self, tmp_path: Path) -> None:
        daily_dir = RAW_ASHARE_DIR / "daily"
        if not daily_dir.exists():
            pytest.skip("data/raw/ashare/daily not present.")
        real_files = sorted(daily_dir.glob("*.parquet"))[:5]
        if not real_files:
            pytest.skip("No real BaoStock daily parquets available.")

        # STRICTLY training period <= 2022-12-31 (never read or touch 2024+ test period!)
        train_cutoff = "2022-12-31"
        raw_tmp = tmp_path / "raw"
        proc_tmp = tmp_path / "processed"
        report_tmp = tmp_path / "data_quality.json"
        (raw_tmp / "daily").mkdir(parents=True)
        (raw_tmp / "adjust").mkdir(parents=True)

        for p in real_files:
            pl.scan_parquet(p).filter(pl.col("date") <= train_cutoff).collect().write_parquet(
                raw_tmp / "daily" / p.name
            )
            adj_p = RAW_ASHARE_DIR / "adjust" / p.name
            if adj_p.exists():
                pl.scan_parquet(adj_p).filter(
                    pl.col("dividOperateDate") <= train_cutoff
                ).collect().write_parquet(raw_tmp / "adjust" / p.name)

        const_p = RAW_ASHARE_DIR / "constituents.parquet"
        if const_p.exists():
            pl.scan_parquet(const_p).filter(
                pl.col("query_date") <= train_cutoff
            ).collect().write_parquet(raw_tmp / "constituents.parquet")

        ind_p = RAW_ASHARE_DIR / "industry.parquet"
        if ind_p.exists():
            pl.read_parquet(ind_p).write_parquet(raw_tmp / "industry.parquet")

        report = process_ashare_dataset(raw_tmp, proc_tmp, report_path=report_tmp)

        assert (proc_tmp / "daily.parquet").exists()
        assert (proc_tmp / "universe.parquet").exists()
        assert report_tmp.exists()

        daily = pl.read_parquet(proc_tmp / "daily.parquet")
        universe = pl.read_parquet(proc_tmp / "universe.parquet")
        validate_polars_schema(daily, ASHARE_DAILY_SCHEMA)
        validate_polars_schema(universe, ASHARE_UNIVERSE_SCHEMA)

        # Training period boundary enforced
        assert daily.height > 0
        assert daily["date"].max() <= dt.date(2022, 12, 31)

        # Core cleaning invariants on real BaoStock data
        first_af = daily.sort(["code", "date"]).group_by("code").first()["adj_factor"]
        assert (first_af == 1.0).all(), "Every stock must start with adj_factor == 1.0"
        assert daily.filter(
            pl.col("is_suspended") & (pl.col("is_limit_up") | pl.col("is_limit_down"))
        ).height == 0
        assert daily.filter(
            (pl.col("is_one_word_up") & ~pl.col("is_limit_up"))
            | (pl.col("is_one_word_down") & ~pl.col("is_limit_down"))
        ).height == 0
        assert daily.filter(
            (~pl.col("is_anomaly"))
            & ((pl.col("vwap") < pl.col("low") - 1e-9) | (pl.col("vwap") > pl.col("high") + 1e-9))
        ).height == 0

        # Adjusted returns match true ex-div returns (close / pre_close - 1) closely
        ret_check = (
            daily.sort(["code", "date"])
            .with_columns(
                (pl.col("adj_close") / pl.col("adj_close").shift(1).over("code") - 1.0).alias(
                    "_adj_ret"
                ),
                (pl.col("close") / pl.col("pre_close") - 1.0).alias("_pre_ret"),
            )
            .filter(pl.col("_adj_ret").is_not_null() & pl.col("_pre_ret").is_not_null())
            .with_columns((pl.col("_adj_ret") - pl.col("_pre_ret")).abs().alias("_diff"))
        )
        assert float(ret_check["_diff"].max()) < 1e-4  # type: ignore[arg-type]

        # Universe weight conservation per date
        per_day = universe.group_by("date").agg(
            pl.col("bench_weight").sum().alias("wsum"),
            (pl.col("in_hs300") | pl.col("in_zz500")).sum().alias("n_act"),
        )
        active_days = per_day.filter(pl.col("n_act") > 0)
        assert active_days.filter((pl.col("wsum") - 1.0).abs() > 1e-9).height == 0
        inactive_days = per_day.filter(pl.col("n_act") == 0)
        assert inactive_days.filter(pl.col("wsum").abs() > 1e-12).height == 0

        # Quality report JSON matches written files
        saved = json.loads(report_tmp.read_text(encoding="utf-8"))
        assert saved["daily"]["n_rows"] == daily.height
        assert saved["daily"]["n_stocks"] == daily["code"].n_unique()
        assert saved["universe"]["n_rows"] == universe.height
        assert "git_commit" in saved and "config_hash" in saved
        assert report["daily"]["n_rows"] == saved["daily"]["n_rows"]


# ---------------------------------------------------------------------------
# 5. Test-period lock (`load_ashare_split`)
# ---------------------------------------------------------------------------


class TestSplitLockAcceptance:
    def test_test_period_lock_and_exact_split_boundaries(self, tmp_path: Path) -> None:
        # PermissionError MUST trigger even before checking file existence
        with pytest.raises(PermissionError):
            load_ashare_split(tmp_path / "nonexistent_dir", split="test", allow_test=False)
        with pytest.raises(PermissionError):
            load_ashare_split(tmp_path / "nonexistent_dir", split="test")

        # Build panel with exact boundary dates around every split
        boundary_dates = [
            "2014-12-31",  # before train_start
            "2015-01-01",  # train_start
            "2022-12-31",  # train_end
            "2023-01-01",  # val_start
            "2023-12-31",  # val_end
            "2024-01-01",  # test_start
            "2025-12-31",  # test_end
            "2026-01-01",  # after test_end
        ]
        n = len(boundary_dates)
        raw_daily = pl.DataFrame(
            {
                "date": boundary_dates,
                "code": ["sh.600000"] * n,
                "open": ["10.0"] * n,
                "high": ["10.5"] * n,
                "low": ["9.5"] * n,
                "close": ["10.2"] * n,
                "preclose": ["10.0"] * n,
                "volume": ["1000000"] * n,
                "amount": ["10200000"] * n,
                "turn": ["1.0"] * n,
                "tradestatus": ["1"] * n,
                "peTTM": ["8.0"] * n,
                "pbMRQ": ["1.2"] * n,
                "isST": ["0"] * n,
            }
        )
        cleaned, _ = clean_ashare_daily(raw_daily)
        cleaned.write_parquet(tmp_path / "daily.parquet")

        train_df = load_ashare_split(tmp_path, split="train")
        assert train_df["date"].to_list() == [dt.date(2015, 1, 1), dt.date(2022, 12, 31)]
        assert train_df["date"].max() <= dt.date(2022, 12, 31)

        val_df = load_ashare_split(tmp_path, split="val")
        assert val_df["date"].to_list() == [dt.date(2023, 1, 1), dt.date(2023, 12, 31)]
        assert all(d.year == 2023 for d in val_df["date"].to_list())

        with pytest.raises(PermissionError):
            load_ashare_split(tmp_path, split="test", allow_test=False)

        test_df = load_ashare_split(tmp_path, split="test", allow_test=True)
        assert test_df["date"].to_list() == [dt.date(2024, 1, 1), dt.date(2025, 12, 31)]

        with pytest.raises(ValueError):
            load_ashare_split(tmp_path, split="oos")

        with pytest.raises(FileNotFoundError):
            load_ashare_split(tmp_path / "missing", split="train")


# ---------------------------------------------------------------------------
# 6. `compare_close_series` boundary checks
# ---------------------------------------------------------------------------


class TestCompareCloseSeriesAcceptance:
    def test_exact_tolerance_boundary_and_mismatched_dates(self) -> None:
        # Exact rel_diff = |1000 - 1001| / 1000 = 0.001 (PASS)
        # Exact rel_diff = |1000 - 999| / 1000 = 0.001 (PASS)
        # Just over: |1000 - 1001.001| / 1000 = 0.001001 > 0.001 (FAIL)
        # Just under: |1000 - 998.999| / 1000 = 0.001001 > 0.001 (FAIL)
        # Unmatched date (2022-01-10 in bs only, 2022-01-11 in ak only) -> excluded
        bs_df = pl.DataFrame(
            {
                "date": [
                    dt.date(2022, 1, 4),
                    dt.date(2022, 1, 5),
                    dt.date(2022, 1, 6),
                    dt.date(2022, 1, 7),
                    dt.date(2022, 1, 10),
                ],
                "code": ["sh.600000"] * 5,
                "close": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            }
        )
        ak_df = pl.DataFrame(
            {
                "日期": [
                    "2022-01-04",
                    "2022-01-05",
                    "2022-01-06",
                    "2022-01-07",
                    "2022-01-11",
                ],
                "code": ["600000"] * 5,
                "收盘": [1001.0, 999.0, 1001.001, 998.999, 1000.0],
            }
        )
        res = compare_close_series(bs_df, ak_df, max_rel_diff=0.001)
        assert res["n_compared"] == 4
        assert res["n_pass"] == 2
        assert res["pass_ratio"] == pytest.approx(0.5)
        assert res["max_observed_rel_diff"] == pytest.approx(0.001001, rel=1e-9)

        # Completely disjoint dates -> n_compared == 0
        ak_disjoint = pl.DataFrame(
            {
                "日期": ["2022-02-01"],
                "code": ["600000"],
                "收盘": [1000.0],
            }
        )
        empty_res = compare_close_series(bs_df, ak_disjoint, max_rel_diff=0.001)
        assert empty_res["n_compared"] == 0
        assert empty_res["n_pass"] == 0
        assert empty_res["pass_ratio"] == 0.0
        assert empty_res["max_observed_rel_diff"] is None

    def test_pass_ratio_threshold_below_vs_above_config_min(self) -> None:
        min_pass_ratio = float(load_yaml("data")["ashare"]["cross_check_min_pass_ratio"])
        assert min_pass_ratio == pytest.approx(0.99)

        dates = [dt.date(2022, 1, 1) + dt.timedelta(days=i) for i in range(100)]
        bs_df = pl.DataFrame(
            {
                "date": dates,
                "code": ["sh.600000"] * 100,
                "close": [100.0] * 100,
            }
        )

        # 99 exact + 1 outlier -> pass_ratio == 0.99 (>= min_pass_ratio)
        ak_99 = pl.DataFrame(
            {
                "date": dates,
                "code": ["600000"] * 100,
                "close": [100.0] * 99 + [101.0],
            }
        )
        res_99 = compare_close_series(bs_df, ak_99, max_rel_diff=0.001)
        assert res_99["n_compared"] == 100
        assert res_99["n_pass"] == 99
        assert res_99["pass_ratio"] >= min_pass_ratio

        # 98 exact + 2 outliers -> pass_ratio == 0.98 (< min_pass_ratio)
        ak_98 = pl.DataFrame(
            {
                "date": dates,
                "code": ["600000"] * 100,
                "close": [100.0] * 98 + [101.0, 99.0],
            }
        )
        res_98 = compare_close_series(bs_df, ak_98, max_rel_diff=0.001)
        assert res_98["n_compared"] == 100
        assert res_98["n_pass"] == 98
        assert res_98["pass_ratio"] < min_pass_ratio
